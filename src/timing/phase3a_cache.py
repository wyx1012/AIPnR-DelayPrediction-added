"""Prebuild aligned layout and frozen conditioner caches for a fixed cohort."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import multiprocessing
from pathlib import Path
import statistics
import time

import numpy as np
import torch

from .layout_cache import TENSORS, load_cached_layout
from .phase3a_download import RUN
from .routing_context import add_context_arguments, make_context
from .runtime import Profile, read_manifest, setup, write_json

CHECKPOINT_SHA = "fd7e1d47d709a7f43fd1f66862e477b72b5aabd320e6109b5c243b7e404cbdad"
CACHE = RUN / "cache"
PAIRS = (("route", "route"), ("place", "route"))


def work(args):
    row, stage, target = args
    started = time.perf_counter()
    layout = load_cached_layout(row, "keep", "mask", stage, target, CACHE / "layouts")
    build = time.perf_counter() - started
    started = time.perf_counter()
    again = load_cached_layout(row, "keep", "mask", stage, target, CACHE / "layouts")
    open_time = time.perf_counter() - started
    started = time.perf_counter()
    digest = hashlib.sha256()
    for name in TENSORS:
        tensor = getattr(again.graph, name)
        if tensor is not None:
            digest.update(memoryview(tensor.numpy()).cast("B"))
    digest.update(memoryview(again.edge_index.numpy()).cast("B"))
    touch_time = time.perf_counter() - started
    return {"sample_id": row["sample_id"], "split": row["split"], "graph_stage": stage, "label_stage": target,
            "prepare_seconds": build, "cache_open_seconds": open_time, "cache_full_read_and_hash_seconds": touch_time,
            "path": str(layout.cache_path), "bytes": layout.cache_path.stat().st_size, "tensors_sha256": digest.hexdigest(),
            "coverage": layout.metadata["stage_coverage"], "context_grid": layout.metadata["context_grid"]}


def init_worker():
    torch.set_num_threads(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", nargs="+", choices=("train", "val", "test"), required=True)
    parser.add_argument("--layout_workers", type=int, default=6)
    parser.add_argument("--phase", choices=("layout", "conditioner"), required=True)
    add_context_arguments(parser)
    args = parser.parse_args()
    rows = read_manifest([RUN / f"{split}_manifest.csv" for split in args.splits])
    started = time.perf_counter()
    if args.phase == "layout":
        entries = []
        with ProcessPoolExecutor(max_workers=args.layout_workers, initializer=init_worker,
                                 mp_context=multiprocessing.get_context("spawn")) as pool:
            for entry in pool.map(work, ((row, stage, target) for row in rows for stage, target in PAIRS)):
                entries.append(entry)
                print(entry["sample_id"], entry["graph_stage"], round(entry["prepare_seconds"], 2), flush=True)
        seconds = sum(e["cache_full_read_and_hash_seconds"] for e in entries)
        size = sum(e["bytes"] for e in entries)
        record = {"layouts": len(rows), "entries": entries, "bytes": size,
                  "cache_open_ms_p50": 1000 * statistics.median(e["cache_open_seconds"] for e in entries),
                  "cache_open_ms_p90": 1000 * float(np.quantile([e["cache_open_seconds"] for e in entries], .9)),
                  "cache_full_read_and_hash_MiB_per_second": size / 2**20 / seconds,
                  "wall_seconds": time.perf_counter() - started}
        write_json(CACHE / f"layouts_{'_'.join(args.splits)}.json", record)
    else:
        device = setup(42, "cuda")
        profile = Profile(device)
        context = make_context(args, "conditioner", rows, device, profile)
        if context.config["checkpoint_sha256"] != CHECKPOINT_SHA:
            raise ValueError("N14 congestion conditioner does not match pinned SHA-256")
        for row in rows:
            layout = load_cached_layout(row, "keep", "mask", "route", "route", CACHE / "layouts")
            context.prepare(row, layout)
            print(f"conditioner {row['split']} {layout.sample_id}", flush=True)
        first_pass = profile.summary()
        reader_profile = Profile(device)
        context.profile = reader_profile
        for row in rows:
            layout = load_cached_layout(row, "keep", "mask", "route", "route", CACHE / "layouts")
            context.prepare(row, layout)
        readback = reader_profile.summary()
        record = {**context.report(), "layouts": len(rows), "first_pass": first_pass, "readback": readback,
                  "readback_MiB_per_second": context.report()["cache_bytes"] / 2**20 /
                  readback["stages"]["conditioner_cache_load"]["wall_seconds"],
                  "wall_seconds": time.perf_counter() - started}
        write_json(CACHE / "conditioner_summary.json", record)


if __name__ == "__main__":
    main()
