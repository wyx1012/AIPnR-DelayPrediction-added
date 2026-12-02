"""Audit orientation on the fixed cohort and verify physical GPU attribution."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from .layout_cache import load_cached_layout
from .phase3a_download import RUN
from .runtime import read_manifest, sha256, write_json


def gpu_audit():
    root = RUN / "runs"
    with (root / "gpu_identities.csv").open() as handle:
        cards = {int(row[0].strip()): row[1].strip() for row in csv.reader(handle)}
    jobs = {}
    with (root / "jobs.tsv").open() as handle:
        for row in csv.reader(handle, delimiter="\t"):
            if "CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1" not in row[2]:
                raise ValueError(f"Missing GPU binding for {row[1]}")
            jobs[int(row[0])] = {"log": row[1], "observations": 0, "gpu_uuids": set(), "peak_mib": 0}
    with (root / "gpu_snapshot_times.txt").open() as handle:
        snapshots = sum(1 for line in handle if line.strip())
    if not snapshots or not jobs or not (root / "gpu_compute.csv").is_file():
        raise ValueError("GPU monitor produced no evidence")
    gpu0_other = gpu0_ours = 0
    with (root / "gpu_compute.csv").open() as handle:
        for stamp, uuid, pid, memory, name in csv.reader(handle, skipinitialspace=True):
            job = jobs.get(int(pid))
            if uuid == cards[0]:
                gpu0_ours += job is not None
                gpu0_other += job is None
            if job is not None:
                job["observations"] += 1
                job["gpu_uuids"].add(uuid)
                job["peak_mib"] = max(job["peak_mib"], int(memory))
    if gpu0_ours or any(job["gpu_uuids"] != {cards[1]} for job in jobs.values()):
        raise ValueError("At least one CUDA job was unobserved or ran on an unexpected GPU")
    for job in jobs.values():
        job["gpu_uuids"] = sorted(job["gpu_uuids"])
    value = {"snapshots": snapshots, "gpu0_ours": gpu0_ours, "gpu0_other": gpu0_other,
             "gpu1_uuid": cards[1], "gpu0_uuid": cards[0], "jobs": jobs,
             "peak_job_memory_mib": max(r["peak_mib"] for r in jobs.values())}
    write_json(RUN / "gpu_audit.json", value)
    print(f"GPU audit: {len(jobs)} jobs, {snapshots} snapshots, GPU 0 own records={gpu0_ours}", flush=True)


def frames():
    rows = read_manifest([RUN / f"{name}_manifest.csv" for name in ("train", "val", "test")])
    records = []
    for row in rows:
        layout = load_cached_layout(row, "keep", "mask", "route", "route", RUN / "cache/layouts")
        graph = layout.graph
        xy = graph.context_xy.numpy()
        # The frame check uses unique graph endpoints, with missing pins excluded.
        finite = (graph.nodes[:, :4].numpy() != 0).any(1) | (xy != 0).any(1)
        xy = xy[finite]
        pixels = np.floor(xy * 256).astype(np.int32)
        raw = np.load(row["routing_feature_path"], allow_pickle=False)
        candidates = []
        for transpose, flip_x, flip_y in product((False, True), repeat=3):
            x, y = pixels.clip(0, 255).T
            if flip_x:
                x = 255 - x
            if flip_y:
                y = 255 - y
            if transpose:
                x, y = y, x
            pin = np.bincount(x * 256 + y, minlength=256 * 256)
            values = [float(spearmanr(pin, raw[..., col].ravel()).statistic) for col in (2, 5)]
            score = float(np.mean(values))
            candidates.append({"axis_order": "yx" if transpose else "xy", "flip_x": flip_x, "flip_y": flip_y,
                               "pin_rudy_spearman": values[0] if np.isfinite(values[0]) else None,
                               "cell_density_spearman": values[1] if np.isfinite(values[1]) else None,
                               "mean_spearman": score if np.isfinite(score) else None})
        ranked = sorted(candidates, key=lambda r: r["mean_spearman"] if r["mean_spearman"] is not None else -2,
                        reverse=True)
        records.append({"sample_id": row["sample_id"], "split": row["split"], "published_bbox_um": layout.context_frame.bbox_um,
                        "unique_positioned_endpoints": len(xy), "excluded_pins": int((~finite).sum()),
                        "outside": int(((xy < 0) | (xy > 1)).any(1).sum()), "xy_no_flips": candidates[0],
                        "best": ranked[0], "runner_up": ranked[1]})
    write_json(RUN / "coordinate_audit.json", {"layouts": records,
               "protocol": "Rank all eight transforms by pin-RUDY and cell-density Spearman on unique graph endpoints. "
                           "This is a correlation check in the observed pin-box frame."})


def inputs():
    paths = [RUN / f"{name}_manifest.csv" for name in ("train", "val", "test")]
    rows = read_manifest(paths)
    parts = ["pin_positions", *(f"{s}_{key}" for s in ("place", "cts", "route") for key in ("nodes", "net_edges"))]

    def read(row):
        records = [(f"timing_{part}_path", f"timing_{part}_sha256", f"timing_{part}_bytes") for part in parts]
        records.append(("routing_feature_path", "routing_feature_release_sha256", "routing_feature_bytes"))
        byte_count = 0
        for path_key, hash_key, bytes_key in records:
            path = Path(row[path_key])
            size = int(row[bytes_key])
            if path.stat().st_size != size or sha256(path) != row[hash_key]:
                raise ValueError(f"Manifest checksum or size mismatch: {path}")
            byte_count += size
        return byte_count

    with ThreadPoolExecutor(max_workers=6) as pool:
        total = sum(pool.map(read, rows))
    output = {"layouts": len(rows), "timing_npz_files": len(rows) * len(parts),
              "raster_files": len(rows), "verified_bytes": total,
              "manifest_sha256": {path.name: sha256(path) for path in paths}}
    write_json(RUN / "input_sha256_audit.json", output)
    print(output, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("gpu", "frames", "inputs"))
    args = parser.parse_args()
    {"gpu": gpu_audit, "frames": frames, "inputs": inputs}[args.kind]()


if __name__ == "__main__":
    main()
