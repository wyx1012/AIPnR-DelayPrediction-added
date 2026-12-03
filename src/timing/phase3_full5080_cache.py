"""Build mmap layout and frozen conditioner caches for the full N14 cohort."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing
from pathlib import Path
import statistics
import time
from types import SimpleNamespace

from .layout_cache import load_cached_layout
from .phase3a_cache import CHECKPOINT_SHA, init_worker
from .phase3_all_n14_cache import orientation
from .phase3_full5080_data import ALL, COUNTS, HELD_OUT, ROOT, archive, link, prior, stem
from .routing_context import make_context
from .runtime import Profile, read_manifest, setup

CACHE = ROOT / "cache"
LAYOUTS = CACHE / "layouts"
CONDITIONER = CACHE / "conditioner"
OLD = prior.ROOT / "cache"
ALL_CACHE = ALL / "cache"
CHECKPOINT = Path("reproduction/test_eval/checkpoints/n14_cong_control/ldm_Cong_control_best_gen.pt")


def held_out_rows():
    rows = {}
    for name in HELD_OUT:
        for row in read_manifest(ROOT / name):
            previous = rows.setdefault(row["sample_id"], row)
            if previous != row:
                raise ValueError(f"Conflicting held-out manifest entries: {row['sample_id']}")
    return list(rows.values())


def layout_sources():
    sources = {}
    for name in ("layouts_train", "layouts_held_out"):
        for entry in prior.read_json(OLD / f"{name}.json")["entries"]:
            if entry["graph_stage"] == entry["label_stage"] == "route":
                sources[entry["sample_id"]] = Path(entry["path"])
    for family in prior.read_json(ALL_CACHE / "layout_summary.json").values():
        for entry in family["entries"]:
            sources.setdefault(entry["sample_id"], Path(entry["path"]))
    return sources


def open_layout(row):
    return load_cached_layout(row, "keep", "mask", "route", "route", LAYOUTS)


def decode(task):
    row, reused = task
    try:
        layout = open_layout(row)
    except Exception as error:
        raise RuntimeError(f"Cannot decode {row['sample_id']} from its published timing file set") from error
    path = layout.cache_path
    if path.is_symlink() != reused:
        raise ValueError(f"Cache provenance differs for {row['sample_id']}: {path}")
    if not layout.context_frame or layout.context_frame.axes != "xy" or (
            layout.context_frame.flip_x or layout.context_frame.flip_y):
        raise ValueError(f"Unexpected graph frame for {layout.sample_id}")
    entry = dict(sample_id=layout.sample_id, bytes=path.stat().st_size, file=path.name,
                 split=row["split"], family=row["base_design"], reused=reused,
                 graph_arcs=len(layout.labels_ns), supervised_arcs=layout.metadata["stage_coverage"]["supervised_arcs"])
    return entry, None if reused else orientation(row, layout)


def stats(records):
    wins = sum(r["xy_no_flip_margin"] >= 0 for r in records)
    pins = sum(r["unique_positioned_endpoints"] for r in records)
    outside = sum(r["outside"] for r in records)
    clipped = sum(r["clipped"] for r in records)
    return dict(layouts=len(records), wins=wins, strict_wins=sum(r["xy_no_flip_margin"] > 0 for r in records),
                win_rate=wins / len(records), positioned_pins=pins, outside=outside, clipped=clipped,
                outside_rate=outside / pins, clipped_rate=clipped / pins,
                excluded_endpoints=sum(r["excluded_endpoints"] for r in records),
                median_rudy_pin_spearman=statistics.median(r["xy_no_flip"]["pin_rudy_spearman"] for r in records),
                median_cell_density_spearman=statistics.median(r["xy_no_flip"]["cell_density_spearman"] for r in records))


def await_file(path, exit_file):
    while not path.is_file():
        if exit_file.is_file():
            raise RuntimeError(f"{path} absent after {exit_file} returned {exit_file.read_text().strip()}")
        time.sleep(3)


def layout_cache(workers):
    started = time.monotonic()
    LAYOUTS.mkdir(parents=True, exist_ok=True)
    sources = layout_sources()
    held_out = held_out_rows()
    if any(row["sample_id"] not in sources for row in held_out):
        raise ValueError("Missing reusable held-out layouts")
    entries, coordinates = [], []
    with ProcessPoolExecutor(workers, initializer=init_worker, mp_context=multiprocessing.get_context("spawn")) as pool:
        def process(rows):
            tasks = []
            for row in rows:
                source = sources.get(row["sample_id"])
                if source:
                    link(source, LAYOUTS / source.name)
                tasks.append((row, bool(source)))
            family_entries = []
            for i, (entry, coordinate) in enumerate(pool.map(decode, tasks, chunksize=1), 1):
                family_entries.append(entry)
                if coordinate:
                    coordinates.append(coordinate)
                if i % 100 == 0 or i == len(tasks):
                    print(f"layouts {entry['split']} {entry['family']} {i}/{len(tasks)}", flush=True)
            entries.extend(family_entries)
            return family_entries
        process(held_out)
        for family in ("zero-riscy", "RISCY-FPU", "RISCY"):
            phase = stem(family)
            manifest = ROOT / f"{phase}_verified_train_manifest.csv"
            await_file(manifest, ROOT / f"source_{phase}.exit")
            result = process(read_manifest(manifest))
            archive.write_json(CACHE / f"layouts_{phase}.json", result)
    usable = sum(prior.read_json(ROOT / f"{stem(f)}_source_validation.json")["verified_layouts"] for f in COUNTS)
    if len(coordinates) != usable - 256 or len(entries) != usable + len(held_out):
        raise ValueError("Incomplete layout cache")
    archive.write_json(ROOT / "coordinate_audit.json", {
        "protocol": "Eight orientation transforms of unique positioned route pin density against released raster channels 2 and 5, ranked by mean Spearman correlation.",
        "overall": stats(coordinates),
        "families": {family: stats([r for r in coordinates if r["family"] == family]) for family in COUNTS},
        "layouts": coordinates})
    archive.write_json(CACHE / "layout_summary.json", inventory(entries, started))


def inventory(entries, started):
    if len({r["file"] for r in entries}) != len(entries):
        raise ValueError("Cache files are not unique")
    return dict(entries=entries, layouts=len(entries), reused=sum(r["reused"] for r in entries),
                bytes=sum(r["bytes"] for r in entries),
                newly_written_bytes=sum(r["bytes"] for r in entries if not r["reused"]),
                seconds=time.monotonic() - started)


def context_args(scales, memory=False):
    return SimpleNamespace(context_checkpoint=CHECKPOINT, context_cache_dir=CONDITIONER,
                           context_scales=scales, context_points=None, shuffle_context=None,
                           cache_context_in_memory=memory)


def conditioner_cache():
    started = time.monotonic()
    CONDITIONER.mkdir(parents=True, exist_ok=True)
    device = setup(42, "cuda")
    profile = Profile(device)
    held_out = held_out_rows()
    context = make_context(context_args("c64"), "conditioner", held_out, device, profile)
    config = context.config
    if config["checkpoint_sha256"] != CHECKPOINT_SHA or config["weight_source"] != "ema.cond":
        raise ValueError("Unexpected N14 EMA conditioner")
    sources = [(directory, prior.read_json(directory / "conditioner_summary.json"))
               for directory in (OLD, ALL_CACHE)]
    for _, summary in sources:
        for key in ("checkpoint_sha256", "preprocess_tag", "weight_source"):
            if config[key] != summary["configuration"][key]:
                raise ValueError(f"Previous conditioner cache has different {key}")
    all_ids = sources[1][1]["input_sha256"]
    all_held_out = read_manifest([ROOT / name for name in
                                  ("val_all_families_manifest.csv", "test_all_families_manifest.csv")])
    if len(all_held_out) != 184 or set(all_ids) != {r["sample_id"] for r in all_held_out}:
        raise ValueError("All-families cache inventory differs from 79 val + 105 test")
    entries = []

    def process(rows):
        for i, row in enumerate(rows, 1):
            sample = row["sample_id"]
            key = (sample, CHECKPOINT_SHA[:16], config["preprocess_tag"])
            name = hashlib.sha256(json.dumps(key).encode()).hexdigest() + ".pt"
            target = CONDITIONER / name
            reused = False
            for directory, summary in sources:
                if sample in summary["input_sha256"]:
                    if row["routing_feature_release_sha256"] != summary["input_sha256"][sample]:
                        raise ValueError(f"Previous cache raster SHA differs for {sample}")
                    link(directory / "conditioner" / name, target)
                    reused = True
                    break
            sampler = context.prepare(row, open_layout(row))
            if not sampler.maps["c64"].isfinite().all().item() or target.is_symlink() != reused:
                raise ValueError(f"Invalid conditioner cache for {sample}")
            entries.append(dict(sample_id=sample, bytes=target.stat().st_size, file=name,
                                reused=reused, split=row["split"], family=row["base_design"]))
            if i % 100 == 0 or i == len(rows):
                print(f"conditioner {row['split']} {row['base_design']} {i}/{len(rows)}", flush=True)

    # Layout cache preparation publishes each train family atomically.
    first = stem(next(iter(COUNTS)))
    await_file(CACHE / f"layouts_{first}.json", ROOT / "layout.exit")
    process(held_out)
    for family in ("zero-riscy", "RISCY-FPU", "RISCY"):
        phase = stem(family)
        await_file(CACHE / f"layouts_{phase}.json", ROOT / "layout.exit")
        process(read_manifest(ROOT / f"{phase}_verified_train_manifest.csv"))
    usable = sum(prior.read_json(ROOT / f"{stem(f)}_source_validation.json")["verified_layouts"] for f in COUNTS)
    if len(entries) != usable + len(held_out) or sum(not row["reused"] for row in entries) != usable - 256:
        raise ValueError("Incomplete conditioner cache")
    archive.write_json(CACHE / "conditioner_summary.json", {
        **inventory(entries, started), "all_families_held_out_entries": len(all_ids),
        "configuration": config, "profile": profile.summary()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("layouts", "conditioner"))
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    if args.task == "layouts":
        layout_cache(args.workers)
    else:
        conditioner_cache()


if __name__ == "__main__":
    main()
