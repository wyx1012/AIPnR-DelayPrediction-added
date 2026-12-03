"""Build route graph and frozen conditioner caches, and audit the raster frame."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
from itertools import product
import json
import multiprocessing
from pathlib import Path
import statistics
import time
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
from scipy.stats import spearmanr
import torch

from .export_maps import DEFAULT_GEN_CACHE, LDM, cache_metadata, cache_path, read_entry
from .layout_cache import load_cached_layout
from .phase3a_cache import CHECKPOINT_SHA, init_worker
from .phase3_all_n14_data import (ROOT, CACHE, CONDITIONER_CACHE, GEN_CACHE, LAYOUT_CACHE,
                                LEGACY, MANIFESTS, NEW, PHASE3B, manifest_path, read_json, write_json)
from .routing_context import make_context
from .runtime import Profile, read_manifest, setup



def link(source, directory):
    if not source.is_file():
        raise FileNotFoundError(source)
    target = directory / source.name
    if not target.is_symlink() and not target.exists():
        target.symlink_to(source.absolute())
    if not target.is_symlink() or not target.samefile(source):
        raise ValueError(f"Expected a read-only link to {source}: {target}")


def layout_rows():
    return read_manifest(MANIFESTS)


def reuse_layouts(rows):
    layout_entries = {r["sample_id"]: r for r in read_json(PHASE3B / "cache/layouts_held_out.json")["entries"]
                      if r["graph_stage"] == r["label_stage"] == "route"}
    for row in rows:
        if row["base_design"] in LEGACY:
            link(Path(layout_entries[row["sample_id"]]["path"]), LAYOUT_CACHE)


def npz_shape(path, array):
    with ZipFile(path) as archive, archive.open(f"{array}.npy") as stream:
        version = np.lib.format.read_magic(stream)
        if version == (1, 0):
            shape, _, _ = np.lib.format.read_array_header_1_0(stream)
        elif version in ((2, 0), (3, 0)):
            shape, _, _ = np.lib.format.read_array_header_2_0(stream)
        else:
            raise ValueError(f"Unexpected nodes NPY version: {version}")
    return shape


def orientation(row, layout):
    graph = layout.graph
    xy = graph.context_xy.numpy()
    finite = np.isfinite(xy).all(1)
    positioned = finite & ((graph.nodes.numpy()[:, :4] != 0).any(1) | (xy != 0).any(1))
    xy = xy[positioned]
    pixels = np.floor(xy * 256).astype(np.int32)
    raster = np.load(row["routing_feature_path"], allow_pickle=False)
    if raster.shape != (256, 256, 11) or raster.dtype != np.float32 or not np.isfinite(raster).all():
        raise ValueError(f"{layout.sample_id}: malformed N14 raster")
    base_x, base_y = pixels.clip(0, 255).T
    candidates = []
    for transpose, flip_x, flip_y in product((False, True), repeat=3):
        x = 255 - base_x if flip_x else base_x
        y = 255 - base_y if flip_y else base_y
        if transpose:
            x, y = y, x
        density = np.bincount(x * 256 + y, minlength=256**2)
        rudy, cell = [float(spearmanr(density, raster[..., channel].ravel()).statistic)
                      for channel in (2, 5)]
        if not np.isfinite([rudy, cell]).all():
            raise ValueError(f"{layout.sample_id}: undefined orientation correlations")
        candidates.append({"axis_order": "yx" if transpose else "xy", "flip_x": flip_x, "flip_y": flip_y,
                           "pin_rudy_spearman": rudy, "cell_density_spearman": cell,
                           "mean_spearman": (rudy + cell) / 2})
    ranked = sorted(candidates, key=lambda result: result["mean_spearman"], reverse=True)
    return {"sample_id": layout.sample_id, "family": row["base_design"], "split": row["split"],
            "observed_bbox_um": layout.context_frame.bbox_um,
            "unique_positioned_endpoints": len(xy), "excluded_endpoints": int((~positioned).sum()),
            "outside": int(((xy < 0) | (xy > 1)).any(1).sum()),
            "clipped": int(((pixels < 0) | (pixels >= 256)).any(1).sum()),
            "orientations": candidates, "xy_no_flip": candidates[0], "best": ranked[0], "runner_up": ranked[1],
            "xy_no_flip_margin": candidates[0]["mean_spearman"] -
                max(record["mean_spearman"] for record in candidates[1:])}


def decode(row):
    started = time.monotonic()
    layout = load_cached_layout(row, "keep", "mask", "route", "route", LAYOUT_CACHE)
    reused = row["base_design"] in LEGACY
    if reused != layout.cache_path.is_symlink():
        raise ValueError(f"{layout.sample_id}: wrong decoded cache provenance")
    shape = {"arcs": len(layout.labels_ns), "compact_nodes": len(layout.node_ids),
             "published_nodes": npz_shape(row["timing_route_nodes_path"], "nodes")[0]}
    evidence = {"sample_id": layout.sample_id, "family": row["base_design"], **shape,
                "bytes": layout.cache_path.stat().st_size, "path": str(layout.cache_path),
                "reused_phase3b": reused, "decode_seconds": time.monotonic() - started,
                "stage_coverage": layout.metadata["stage_coverage"]}
    return evidence, None if reused else orientation(row, layout)


def build_layouts(family, workers):
    started = time.monotonic()
    rows = read_manifest(manifest_path(family))
    LAYOUT_CACHE.mkdir(parents=True, exist_ok=True)
    reuse_layouts(rows)
    entries, coordinates = [], []
    with ProcessPoolExecutor(max_workers=workers, initializer=init_worker,
                             mp_context=multiprocessing.get_context("spawn")) as pool:
        for entry, coordinate in pool.map(decode, rows):
            entries.append(entry)
            if coordinate:
                coordinates.append(coordinate)
            print(f"{entry['sample_id']} {entry['arcs']} arcs, {entry['compact_nodes']} nodes, "
                  f"{entry['decode_seconds']:.2f}s", flush=True)
    sizes = ("arcs", "compact_nodes", "published_nodes", "bytes")
    peaks = {key: max(entries, key=lambda entry: entry[key]) for key in sizes}
    summary = {"family": family, "layouts": len(entries), "reused": sum(e["reused_phase3b"] for e in entries),
               "peak": {key: {"count": peaks[key][key], "sample_id": peaks[key]["sample_id"]} for key in sizes},
               "cache_bytes": sum(e["bytes"] for e in entries), "workers": workers,
               "wall_seconds": time.monotonic() - started,
               "entries": entries}
    write_json(CACHE / f"{family}_layouts.json", summary)
    if coordinates:
        write_json(CACHE / f"{family}_coordinates.json", coordinates)


def finish_layouts():
    families = (*LEGACY, *NEW)
    layouts = {family: read_json(CACHE / f"{family}_layouts.json") for family in families}
    records = [record for family in NEW for record in read_json(CACHE / f"{family}_coordinates.json")]
    if {record["sample_id"] for record in records} != {
            entry["sample_id"] for family in NEW for entry in layouts[family]["entries"]}:
        raise ValueError("Coordinate audit did not cover the new route cohort")
    summary = {}
    for family in NEW:
        subset = [record for record in records if record["family"] == family]
        alternative = [r["sample_id"] for r in subset if r["xy_no_flip_margin"] < 0]
        summary[family] = {"layouts": len(subset), "xy_no_flip_wins": len(subset) - len(alternative),
                           "alternative_winners": alternative,
                           **{field: sum(r[field] for r in subset)
                              for field in ("unique_positioned_endpoints", "excluded_endpoints", "outside", "clipped")},
                           **{f"median_{field}": statistics.median(r["xy_no_flip"][field] for r in subset)
                              for field in ("pin_rudy_spearman", "cell_density_spearman", "mean_spearman")},
                           "minimum_xy_margin": min(r["xy_no_flip_margin"] for r in subset)}
    write_json(ROOT / "coordinate_audit.json", {"model_frame": "observed_physical_xy", "summary": summary,
               "protocol": "Rank all eight transforms of binned unique positioned route endpoints by mean "
                           "Spearman correlation with pin RUDY (channel 2) and cell density (channel 5). "
                           "Clipping uses floor(xy*256), including the exact upper boundary.",
               "layouts": records})
    write_json(CACHE / "layout_summary.json", layouts)


def reuse_conditioner(rows):
    prior = read_json(PHASE3B / "cache/conditioner_summary.json")
    config = prior["configuration"]
    for row in rows:
        if row["routing_feature_release_sha256"] != prior["input_sha256"][row["sample_id"]]:
            raise ValueError(f"{row['sample_id']}: legacy conditioner raster identity mismatch")
        key = (row["sample_id"], config["checkpoint_sha256"][:16], config["preprocess_tag"])
        name = hashlib.sha256(json.dumps(key).encode()).hexdigest() + ".pt"
        link(PHASE3B / "cache/conditioner" / name, CONDITIONER_CACHE)


def build_conditioner():
    started = time.monotonic()
    rows = layout_rows()
    legacy = [row for row in rows if row["base_design"] in LEGACY]
    CONDITIONER_CACHE.mkdir(parents=True, exist_ok=True)
    reuse_conditioner(legacy)
    device = setup(42, "cuda")
    profile = Profile(device)
    args = SimpleNamespace(context_scales="c64,c32,c16", context_points=None, context_checkpoint=LDM,
                           context_cache_dir=CONDITIONER_CACHE, shuffle_context=None)
    context = make_context(args, "conditioner", rows, device, profile)
    if context.config["checkpoint_sha256"] != CHECKPOINT_SHA or context.config["weight_source"] != "ema.cond":
        raise ValueError("Unexpected frozen N14 conditioner provenance")
    for row in rows:
        with torch.no_grad():
            layout = load_cached_layout(row, "keep", "mask", "route", "route", LAYOUT_CACHE)
            if not layout.cache_path.is_file():
                raise FileNotFoundError(layout.cache_path)
            sampler = context.prepare(row, layout)
            if not all(torch.isfinite(tensor).all().item() for tensor in sampler.maps.values()):
                raise ValueError(f"{row['sample_id']}: nonfinite frozen N14 conditioner map")
        print(f"conditioner {row['sample_id']}", flush=True)
    files = context.cache_files
    links = sum(Path(name).is_symlink() for name in files)
    if len(files) != len(rows) or links != len(legacy):
        raise ValueError("Frozen conditioner cache inventory is incomplete")
    write_json(CACHE / "conditioner_summary.json", {
        **context.report(), "layouts": len(rows), "reused": links, "new": len(rows) - links,
        "profile": profile.summary(), "wall_seconds": time.monotonic() - started,
    })


def reuse_generated():
    prior = read_json(DEFAULT_GEN_CACHE / "gen_cong_summary.json")
    GEN_CACHE.mkdir(parents=True, exist_ok=True)
    for row in layout_rows():
        if row["base_design"] not in LEGACY:
            continue
        sample, checksum = row["sample_id"], row["routing_feature_release_sha256"]
        meta = cache_metadata(sample, checksum, prior["ldm_ckpt_sha256"], prior["vae_sha256"])
        source = cache_path(DEFAULT_GEN_CACHE, meta)
        if prior["entries"][sample]["file"] != source.name:
            raise ValueError(f"{sample}: prior generated map name does not match provenance")
        read_entry(source, meta)
        link(source, GEN_CACHE)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("layouts", "finish-layouts", "conditioner", "reuse-gen"))
    parser.add_argument("--family", choices=(*LEGACY, *NEW))
    parser.add_argument("--workers", type=int)
    args = parser.parse_args()
    if args.action == "layouts":
        if not args.family or (args.workers is not None and args.workers < 1):
            parser.error("layouts requires --family and a positive worker count")
        # nvdla-large's compressed pin dictionaries are roughly twice the size of the other new families.
        default_workers = {"nvdla-large": 3, "openc910-1": 6}.get(args.family, 4)
        build_layouts(args.family, args.workers or default_workers)
    elif args.action == "finish-layouts":
        finish_layouts()
    elif args.action == "conditioner":
        build_conditioner()
    else:
        reuse_generated()


if __name__ == "__main__":
    main()
