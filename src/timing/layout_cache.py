"""Versioned CPU tensor cache for aligned timing layouts."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch

from .dataset import GraphBatch, load_layout
from .runtime import phase3b_read_only, sha256
from .stages import stage_paths

SCHEMA = 1
TENSORS = ("nodes", "edge_index", "arcs", "labels", "mask", "context_xy")


def add_layout_cache_argument(parser):
    parser.add_argument("--layout_cache_dir", type=Path,
                        help="Persistent decoded-layout cache (with memory-mapped reads)")


def file_identity(path):
    source = Path(path)
    info = source.stat()
    return [str(source.resolve()), info.st_size, info.st_mtime_ns, info.st_ino]


@dataclass
class CachedLayout:
    sample_id: str
    edge_index: torch.Tensor
    node_ids: torch.Tensor
    graph: GraphBatch
    metadata: dict
    input_sha256: dict
    cache_path: Path

    @property
    def labels_ns(self):
        return self.graph.labels

    @property
    def arc_features(self):
        return self.graph.arcs

    @property
    def label_mask(self):
        return self.graph.mask

    @property
    def context_frame(self):
        if "context_grid" in self.metadata:
            from .routing_context import GridFrame
            return GridFrame(**self.metadata["context_grid"])
        return None

    def batch(self, indices, device, with_context=False):
        graph = self.graph
        if with_context and graph.context_xy is None:
            raise ValueError(f"{self.sample_id}: missing context grid frame")
        indices = np.asarray(indices, dtype=np.int64)
        if len(indices) == len(graph.arcs) and np.array_equal(indices, np.arange(len(indices))):
            return GraphBatch(graph.nodes.to(device), graph.edge_index.to(device),
                              graph.arcs.to(device), graph.labels.to(device), graph.mask.to(device),
                              graph.context_xy.to(device) if with_context else None)
        endpoints = graph.edge_index[:, indices].numpy()
        pins, local = np.unique(endpoints, return_inverse=True)
        return GraphBatch(graph.nodes[pins].to(device), torch.from_numpy(local.reshape(2, -1)).to(device),
                          graph.arcs[indices].to(device), graph.labels[indices].to(device),
                          graph.mask[indices].to(device),
                          graph.context_xy[pins].to(device) if with_context else None)


def load_cached_layout(row, zero_policy, missing_positions, graph_stage, label_stage,
                       cache_dir=None):
    if cache_dir is None:
        return load_layout(row, zero_policy, missing_positions, graph_stage, label_stage)
    paths = stage_paths(row, graph_stage, label_stage) if graph_stage else {
        part: row[f"timing_{part}_path"] for part in ("nodes", "net_edges")}
    paths["pin_positions"] = row["timing_pin_positions_path"]
    signature = {"schema": SCHEMA, "source": {key: file_identity(path) for key, path in paths.items()},
                 "row": row, "graph_stage": graph_stage, "label_stage": label_stage,
                 "missing_positions": missing_positions, "zero_policy": zero_policy}
    key = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()
    cache = cache_dir / f"{key}.pt"
    if not cache.is_file():
        if phase3b_read_only(cache_dir):
            raise FileNotFoundError(f"{cache}: missing read-only Phase 3B layout cache entry")
        cache_dir.mkdir(parents=True, exist_ok=True)
        layout = load_layout(row, zero_policy, missing_positions, graph_stage, label_stage, lean=True)
        graph = layout.batch(np.arange(len(layout.labels_ns)), "cpu", layout.context_frame is not None)
        source_hashes = {path: sha256(path) for path in set(paths.values())}
        for part, path in paths.items():
            source_part = part
            if part.startswith("graph_"):
                source_part = graph_stage + part[len("graph"):]
            elif part.startswith("label_"):
                source_part = label_stage + part[len("label"):]
            expected = row.get(f"timing_{source_part}_sha256")
            if expected and expected != source_hashes[path]:
                raise ValueError(f"{path}: extracted archive member SHA-256 differs from manifest")
            if file_identity(path) != signature["source"][part]:
                raise ValueError(f"{path}: source changed during decode")
        entry = {"signature": signature, "graph": {name: getattr(graph, name) for name in TENSORS},
                 "node_ids": torch.unique(layout.edge_index), "original_edge_index": layout.edge_index,
                 "metadata": layout.metadata,
                 "input_sha256": {part: source_hashes[path] for part, path in paths.items()}}
        with NamedTemporaryFile(dir=cache_dir, suffix=".pt", delete=False) as handle:
            temporary = Path(handle.name)
        try:
            torch.save(entry, temporary)
            temporary.replace(cache)
        finally:
            temporary.unlink(missing_ok=True)
    entry = torch.load(cache, map_location="cpu", weights_only=True, mmap=True)
    if entry["signature"] != signature:
        raise ValueError(f"{cache}: decoded layout cache identity mismatch")
    return CachedLayout(row["sample_id"], entry["original_edge_index"], entry["node_ids"],
                        GraphBatch(**entry["graph"]), entry["metadata"], entry["input_sha256"], cache)
