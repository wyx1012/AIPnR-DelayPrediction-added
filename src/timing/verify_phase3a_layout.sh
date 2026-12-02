#!/usr/bin/env bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
.venv-gpu03/bin/python - <<'PY'
import csv
import json
from pathlib import Path
import time
import numpy as np
import torch
from src.timing.dataset import load_layout
from src.timing.layout_cache import load_cached_layout
from src.timing.stages import match_stages

root = Path("reproduction/timing/phase3_zero_riscy")
with (root / "val_manifest.csv").open() as f:
    row = next(csv.DictReader(f))
results = {}
for graph, target in (("route", "route"), ("place", "route")):
    start = time.perf_counter()
    original = load_layout(row, "keep", "mask", graph, target)
    old = time.perf_counter() - start
    start = time.perf_counter()
    cached = load_cached_layout(row, "keep", "mask", graph, target, root / "cache/layouts")
    new = time.perf_counter() - start
    indices = np.arange(len(original.labels_ns))
    basic = original.batch(indices, "cpu", with_context=True)
    fast = cached.batch(indices, "cpu", with_context=True)
    torch.testing.assert_close(original.edge_index, cached.edge_index, rtol=0, atol=0)
    assert original.metadata == cached.metadata
    for attr in ("nodes", "edge_index", "arcs", "labels", "mask", "context_xy"):
        torch.testing.assert_close(getattr(basic, attr), getattr(fast, attr),
                                   rtol=0, atol=0, equal_nan=True)
    results[graph] = dict(sample=row["sample_id"], arcs=len(indices), old_decode_seconds=old,
                          cache_open_seconds=new, exact_cpu_batch_match=True)

source = np.array(["driver", "sink", "unused"])
target = np.array(["route_only", "sink", "driver"])
graph_edges = np.array([[0, 2], [1, 1]])
label_edges = np.array([[0, 2], [1, 1]])
a, b = match_stages(source, graph_edges, target, label_edges, "sanity")
assert a.tolist() == [0] and b.tolist() == [1]
try:
    match_stages(source, graph_edges, target, label_edges[:, [1, 1]], "sanity")
except ValueError:
    results["named_edge_match_and_duplicate_guard"] = True
else:
    raise AssertionError("Duplicate named target arc was accepted")
(root / "cache/layout_equivalence.json").write_text(json.dumps(results, indent=2) + "\n")
print(results)
PY
