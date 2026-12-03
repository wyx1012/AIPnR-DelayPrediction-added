"""Shared run configuration, deterministic device setup and layout selection."""

from contextlib import contextmanager
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import time

import numpy as np
import torch

from .dataset import component_split

MODELS = ("geometry_mlp", "graph_only", "raw_raster", "conditioner")
TRANSFORMS = ("raw", "log1p")
ZERO_POLICIES = ("keep", "mask_all_zero")


def sha256(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else _digest(handle)


def _digest(handle):
    result = hashlib.sha256()
    for block in iter(lambda: handle.read(1 << 20), b""):
        result.update(block)
    return result.hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def setup(seed, device_name, warn_only=False):
    device = torch.device(device_name)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if device.type == "cuda":
        if (os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID"
                or os.environ.get("CUDA_VISIBLE_DEVICES") != "1"):
            raise RuntimeError("On gpu03 set CUDA_DEVICE_ORDER=PCI_BUS_ID and CUDA_VISIBLE_DEVICES=1")
        if device.index not in (None, 0) or torch.cuda.device_count() != 1:
            raise RuntimeError("The only visible CUDA device must be logical cuda:0 (physical GPU 1)")
        torch.cuda.set_device(0)
        torch.cuda.reset_peak_memory_stats(device)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=warn_only)
    return device


def phase3b_read_only(path):
    root = Path("reproduction/timing/phase3_multifamily").resolve()
    return Path(path).resolve().is_relative_to(root)


def read_manifest(path):
    paths = (path,) if isinstance(path, (str, Path)) else path
    rows = []
    for item in paths:
        with Path(item).open(newline="", encoding="utf-8") as handle:
            rows.extend(row for row in csv.DictReader(handle) if row["timing_status"] == "complete")
    if len({(row["node"], row["sample_id"]) for row in rows}) != len(rows):
        raise ValueError("Manifest contains duplicate complete sample IDs")
    return rows


def select_rows(rows, split, smoke_sample=None):
    selected = [row for row in rows if (row["sample_id"] == smoke_sample if smoke_sample
                                       else row["split"] == split)]
    if not selected or (smoke_sample and len(selected) != 1):
        raise ValueError(f"Expected complete timing triplets for {smoke_sample or split}")
    if smoke_sample and (selected[0]["split"] != "train" or split not in ("train", "val")):
        raise ValueError("Smoke mode partitions a single original training layout into train/val arcs")
    return selected


def arc_selection(layout, split, smoke, seed):
    if smoke is None:
        return np.arange(len(layout.labels_ns)), None
    train, val, count = component_split(layout, seed, smoke["train_groups"], smoke["val_groups"])
    return (train if split == "train" else val), {
        "single_layout": layout.sample_id, "component_count": count,
        "train_arcs": len(train), "val_arcs": len(val),
        "full_arcs": len(layout.labels_ns), "omitted_arcs": len(layout.labels_ns) - len(train) - len(val),
        "train_drivers": int(torch.unique(layout.edge_index[0, train]).numel()),
        "val_drivers": int(torch.unique(layout.edge_index[0, val]).numel()),
        "shared_pins": 0, "shared_drivers": 0,
        "train_arc_indices_sha256": hashlib.sha256(train.astype("<i8").tobytes()).hexdigest(),
        "val_arc_indices_sha256": hashlib.sha256(val.astype("<i8").tobytes()).hexdigest(),
        "method": "seeded permutation of weak components, disjoint driver groups and endpoints",
    }


class Profile:
    """Accumulate synchronized wall time and stage-specific CUDA allocator peaks."""

    def __init__(self, device):
        self.device = device
        self.cuda = device.type == "cuda"
        self.stages = {}
        self.peak_allocated = self.peak_reserved = 0

    def collect_peak(self):
        allocated = torch.cuda.max_memory_allocated(self.device)
        reserved = torch.cuda.max_memory_reserved(self.device)
        self.peak_allocated = max(self.peak_allocated, allocated)
        self.peak_reserved = max(self.peak_reserved, reserved)
        return allocated, reserved

    @contextmanager
    def measure(self, stage):
        if self.cuda:
            torch.cuda.synchronize(self.device)
            self.collect_peak()
            torch.cuda.reset_peak_memory_stats(self.device)
        started = time.perf_counter()
        try:
            yield
        finally:
            if self.cuda:
                torch.cuda.synchronize(self.device)
            stats = self.stages.setdefault(stage, {"calls": 0, "wall_seconds": 0.0})
            stats["calls"] += 1
            stats["wall_seconds"] += time.perf_counter() - started
            if self.cuda:
                allocated, reserved = self.collect_peak()
                for key, current in (("peak_cuda_allocated_bytes", allocated),
                                     ("peak_cuda_reserved_bytes", reserved)):
                    stats[key] = max(stats.get(key, 0), current)

    def summary(self):
        stats = cuda_stats(self.device)
        if self.cuda:
            self.collect_peak()
            stats.update(peak_cuda_allocated_bytes=self.peak_allocated,
                         peak_cuda_reserved_bytes=self.peak_reserved)
        return {**stats, "stages": self.stages}


def cuda_stats(device):
    if device.type != "cuda":
        return {}
    torch.cuda.synchronize(device)
    return {"gpu": torch.cuda.get_device_name(device),
            "cuda_logical_device": 0, "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
            "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device),
            "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(device)}
