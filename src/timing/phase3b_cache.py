"""Build and audit Phase 3B caches, including train-only preprocessing."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import hashlib
import json
import multiprocessing
from pathlib import Path
import statistics
import time

import numpy as np
from scipy.stats import spearmanr
import torch

from . import phase3a_cache as prior_cache
from .layout_cache import load_cached_layout
from .phase3b_data import PRIOR, ROOT, csv_rows, read_json
from .phase3a_data import write_csv, write_json
from .routing_context import add_context_arguments, make_context
from .runtime import Profile, read_manifest, setup, sha256

CACHE = ROOT / "cache"
PAIRS = (("route", "route"), ("place", "route"))


def link(source, dirpath):
    target = dirpath / source.name
    if not target.exists():
        target.symlink_to(source.resolve(strict=True))
    if not target.samefile(source):
        raise ValueError(f"Cache does not match Phase 3A asset: {target}")


def reuse_layouts(ids):
    directory = CACHE / "layouts"
    directory.mkdir(parents=True, exist_ok=True)
    for kind in ("train", "val_test"):
        evidence = read_json(PRIOR / f"cache/layouts_{kind}.json")
        for item in evidence["entries"]:
            if item["sample_id"] in ids:
                link(Path(item["path"]), directory)


def reuse_conditioner(rows):
    directory = CACHE / "conditioner"
    directory.mkdir(parents=True, exist_ok=True)
    evidence = read_json(PRIOR / "cache/conditioner_summary.json")
    settings = evidence["configuration"]
    existing = 0
    for row in rows:
        sample = row["sample_id"]
        if sample not in evidence["input_sha256"]:
            continue
        if row["routing_feature_release_sha256"] != evidence["input_sha256"][sample]:
            raise ValueError(f"Prior raster differs for {sample}")
        key = (sample, settings["checkpoint_sha256"][:16], settings["preprocess_tag"])
        name = hashlib.sha256(json.dumps(key).encode()).hexdigest() + ".pt"
        link(PRIOR / "cache/conditioner" / name, directory)
        existing += 1
    return existing


def work(task):
    row, stage, reused = task
    prior_cache.CACHE = CACHE
    record = prior_cache.work((row, stage, "route"))
    record["reused_phase3a"] = reused
    record["base_design"] = row["base_design"]
    return record


def build_layouts(manifest_names, group, workers):
    started = time.monotonic()
    rows = read_manifest([ROOT / f"{name}_manifest.csv" for name in manifest_names])
    if group == "held_out":
        reused = {x["sample_id"] for x in csv_rows(ROOT / "test_manifest.csv")} | {
            x["sample_id"] for x in csv_rows(ROOT / "val_manifest.csv")}
    else:
        reused = {r["sample_id"] for r in rows if r["base_design"] == "zero-riscy"}
    reuse_layouts(reused)
    tasks = [(row, stage, row["sample_id"] in reused) for row in rows
             for stage, _ in (PAIRS if group == "train" or row["sample_id"] in reused or group == "riscy" else PAIRS[:1])]
    with ProcessPoolExecutor(max_workers=workers, initializer=prior_cache.init_worker,
                             mp_context=multiprocessing.get_context("spawn")) as pool:
        entries = []
        for record in pool.map(work, tasks):
            entries.append(record)
            print(record["sample_id"], record["graph_stage"], round(record["prepare_seconds"], 2), flush=True)
    size = sum(e["bytes"] for e in entries)
    new_size = sum(e["bytes"] for e in entries if not e["reused_phase3a"])
    staged = CACHE / "layouts_riscy.json"
    staged_seconds = read_json(staged)["wall_seconds"] if group == "train" and staged.is_file() else 0
    write_json(CACHE / f"layouts_{group}.json", {
        "staged_riscy_wall_seconds": staged_seconds, "layouts": len(rows), "entries": entries, "bytes": size, "new_bytes": new_size,
        "reused_entries": sum(e["reused_phase3a"] for e in entries),
        "cache_open_ms_p50": 1000 * statistics.median(e["cache_open_seconds"] for e in entries),
        "cache_open_ms_p90": 1000 * float(np.quantile([e["cache_open_seconds"] for e in entries], .9)),
        "cache_full_read_and_hash_MiB_per_second": size / 2**20 /
            sum(e["cache_full_read_and_hash_seconds"] for e in entries),
        "wall_seconds": time.monotonic() - started,
    })


def coordinate(rows):
    records = []
    for row in rows:
        if row["base_design"] not in {"RISCY", "RISCY-FPU"}:
            continue
        layout = load_cached_layout(row, "keep", "mask", "route", "route", CACHE / "layouts")
        graph = layout.graph
        # The decoded graph already contains only unique endpoint pins, in compact order.
        xy = graph.context_xy.numpy()
        finite = np.isfinite(xy).all(1)
        positioned = finite & ((graph.nodes.numpy()[:, :4] != 0).any(1) | (xy != 0).any(1))
        xy = xy[positioned]
        pixels = np.floor(xy * 256).astype(np.int32)
        clipped = ((pixels < 0) | (pixels >= 256)).any(1)
        raster = np.load(row["routing_feature_path"], allow_pickle=False)
        if raster.shape != (256, 256, 11) or raster.dtype != np.float32 or not np.isfinite(raster).all():
            raise ValueError(f"{layout.sample_id}: unexpected N14 feature data")
        candidates = []
        for transpose, flip_x, flip_y in product((False, True), repeat=3):
            x, y = pixels.clip(0, 255).T
            if flip_x:
                x = 255 - x
            if flip_y:
                y = 255 - y
            if transpose:
                x, y = y, x
            pins = np.bincount(x * 256 + y, minlength=256**2)
            scores = [float(spearmanr(pins, raster[..., col].ravel()).statistic) for col in (2, 5)]
            mean = float(np.mean(scores))
            candidates.append({"axis_order": "yx" if transpose else "xy", "flip_x": flip_x, "flip_y": flip_y,
                               "pin_rudy_spearman": scores[0] if np.isfinite(scores[0]) else None,
                               "cell_density_spearman": scores[1] if np.isfinite(scores[1]) else None,
                               "mean_spearman": mean if np.isfinite(mean) else None})
        ranked = sorted(candidates, key=lambda r: r["mean_spearman"] if r["mean_spearman"] is not None else -2,
                        reverse=True)
        records.append({"sample_id": row["sample_id"], "family": row["base_design"], "split": row["split"],
                        "observed_bbox_um": layout.context_frame.bbox_um,
                        "unique_positioned_endpoints": len(xy), "excluded_endpoints": int((~positioned).sum()),
                        "outside": int(((xy < 0) | (xy > 1)).any(1).sum()), "clipped": int(clipped.sum()),
                        "orientations": candidates, "best": ranked[0], "runner_up": ranked[1]})
    if Counter(r["family"] for r in records) != {"RISCY": 85, "RISCY-FPU": 85}:
        raise ValueError("Coordinate audit did not cover every new training layout")
    write_json(ROOT / "coordinate_audit.json", {"layouts": records, "model_frame": "observed_physical_xy",
               "protocol": "Rank eight transforms by mean Spearman correlation of unique route-pin density with raster channels 2 (pin RUDY) and 5 (cell density)."})


def stage_stats(rows):
    stage_fit = {}
    for stage, _ in PAIRS:
        positive, distances, fans = [], [], []
        for row in rows:
            layout = load_cached_layout(row, "keep", "mask", stage, "route", CACHE / "layouts")
            mask = layout.label_mask.numpy()
            valid_labels = layout.labels_ns.numpy()[mask]
            if (valid_labels < 0).any():
                raise ValueError(f"{layout.sample_id}: negative supervision")
            positive.append(valid_labels[valid_labels > 0])
            valid_arcs = mask.any(1)
            distances.append(layout.arc_features.numpy()[valid_arcs, 4])
            fans.append(layout.arc_features.numpy()[valid_arcs, 6])
        stage_fit[stage] = {
            "target_transform": {"kind": "log1p", "scale_ns": float(np.median(np.concatenate(positive)))},
            "thresholds": {"quantile": 0.9, "long_wire_um": float(np.quantile(np.concatenate(distances), .9)),
                           "high_fanout": float(np.quantile(np.concatenate(fans), .9))},
            "positive_scalar_labels": sum(map(len, positive)), "supervised_arcs": sum(map(len, distances)),
        }
    write_json(ROOT / "train_preprocessing.json", {"training_layouts": len(rows),
               "manifest_sha256": sha256(ROOT / "train_manifest.csv"), "stages": stage_fit})
    coverage = []
    for key in ("train", "held_out"):
        entries = read_json(CACHE / f"layouts_{key}.json")["entries"]
        primary_ids = {r["sample_id"] for r in csv_rows(ROOT / "test_manifest.csv")}
        for e in entries:
            split = "test_all58_extra" if e["split"] == "test" and e["sample_id"] not in primary_ids else e["split"]
            coverage.append({"split": split, "sample_id": e["sample_id"], "base_design": e["base_design"],
                             **e["coverage"]})
    fields = sorted({k for r in coverage for k in r})
    write_csv(ROOT / "stage_coverage.csv", [{k: r.get(k, "") for k in fields} for r in coverage])


def build_conditioner(args):
    started = time.monotonic()
    rows = read_manifest([ROOT / f"{name}_manifest.csv" for name in ("train", "val", "test_all58")])
    device = setup(42, "cuda")
    profile = Profile(device)
    reused = reuse_conditioner(rows)
    context = make_context(args, "conditioner", rows, device, profile)
    config = context.config
    if config["checkpoint_sha256"] != prior_cache.CHECKPOINT_SHA or config["weight_source"] != "ema.cond":
        raise ValueError("Unexpected N14 EMA checkpoint")
    for row in rows:
        layout = load_cached_layout(row, "keep", "mask", "route", "route", CACHE / "layouts")
        context.prepare(row, layout)
        print(f"conditioner {row['split']} {layout.sample_id}", flush=True)
    first_pass = profile.summary()
    context.profile = Profile(device)
    for row in rows:
        layout = load_cached_layout(row, "keep", "mask", "route", "route", CACHE / "layouts")
        context.prepare(row, layout)
    second_pass = context.profile.summary()
    write_json(CACHE / "conditioner_summary.json", {
        **context.report(), "layout_count": len(rows), "reused": reused, "new": len(rows) - reused,
        "first_pass": first_pass, "readback": second_pass, "wall_seconds": time.monotonic() - started,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("train", "riscy", "held_out", "preprocess", "coordinates", "conditioner"))
    parser.add_argument("--workers", type=int, default=8)
    add_context_arguments(parser)
    args = parser.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    manifests = {"train": ("train",), "riscy": ("riscy_train",), "held_out": ("val", "test_all58")}
    if args.task in manifests:
        build_layouts(manifests[args.task], args.task, args.workers)
    elif args.task == "conditioner":
        build_conditioner(args)
    else:
        rows = read_manifest(ROOT / "train_manifest.csv")
        if args.task == "preprocess":
            stage_stats(rows)
        else:
            coordinate(rows)


if __name__ == "__main__":
    main()
