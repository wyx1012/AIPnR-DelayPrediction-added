"""Load a published pin graph and construct label-free geometric features."""

from dataclasses import dataclass
from typing import TYPE_CHECKING
import json
import re

import numpy as np
import torch

from .stages import arc_keys, duplicate_pairs, match_stages, stage_paths

if TYPE_CHECKING:
    from .routing_context import GridFrame

CHANNELS = ("early_rise", "late_rise", "early_fall", "late_fall")
NODE_FEATURES = ("x", "y", "width", "height", "in_degree", "out_degree",
                 "is_driver", "is_sink", "is_top_level", "clock_name_hint", "reset_name_hint")
ARC_FEATURES = ("dx", "dy", "abs_dx", "abs_dy", "manhattan_um", "euclidean_um",
                "driver_fanout", "log_fanout", "net_hpwl_um")
CLOCK = re.compile(r"(?:clk|clock)(?:in|out|[0-9]+)?", re.I)
RESET = re.compile(r"(?:rst|reset)(?:n|_n|b|_b|[0-9]+)?", re.I)


@dataclass
class Layout:
    """Arc order and pin indices are the order in upstream NPZ arrays."""

    sample_id: str
    pin_names: np.ndarray
    instances: np.ndarray
    terminals: np.ndarray
    xy_um: np.ndarray
    grid_xy: np.ndarray
    position_mask: np.ndarray
    node_features: torch.Tensor
    edge_index: torch.Tensor
    arc_features: torch.Tensor
    labels_ns: torch.Tensor
    label_mask: torch.Tensor
    metadata: dict
    context_frame: 'GridFrame | None' = None

    def batch(self, indices, device, with_context=False):
        """Induce an edge subgraph with compact node indices and original arc IDs."""
        indices = np.asarray(indices, dtype=np.int64)
        endpoints = self.edge_index[:, indices].numpy()
        pin_ids, local = np.unique(endpoints, return_inverse=True)
        context_xy = None
        if with_context:
            if self.context_frame is None:
                raise ValueError(f"{self.sample_id}: missing context grid frame")
            xy = self.grid_xy if self.context_frame.source == "gcell" else self.xy_um
            unit = self.context_frame.unit_xy(xy[pin_ids])
            # Missing geometry is masked by load_layout. Use finite placeholders for those pins.
            unit[~self.position_mask[pin_ids]] = 0
            context_xy = torch.as_tensor(unit, dtype=torch.float32, device=device)
        return GraphBatch(
            self.node_features[pin_ids].to(device),
            torch.from_numpy(local.reshape(2, -1)).to(device),
            self.arc_features[indices].to(device),
            self.labels_ns[indices].to(device),
            self.label_mask[indices].to(device),
            context_xy,
        )


@dataclass
class GraphBatch:
    nodes: torch.Tensor
    edge_index: torch.Tensor
    arcs: torch.Tensor
    labels: torch.Tensor
    mask: torch.Tensor
    context_xy: torch.Tensor | None = None


def read_edges(path):
    with np.load(path, allow_pickle=False) as data:
        values = data["net_edges"]
    if values.ndim != 2 or values.shape[1] != 6 or values.dtype != np.float64:
        raise ValueError(f"{path}: expected float64 [E, 6], found {values.shape} {values.dtype}")
    endpoints = values[:, :2]
    if not (np.isfinite(endpoints).all() and (endpoints >= 0).all()
            and (endpoints < 2**63).all() and (endpoints == np.floor(endpoints)).all()):
        raise ValueError(f"{path}: invalid non-integer or nonfinite driver/sink index")
    with np.errstate(over="ignore"):
        return endpoints.astype(np.int64).T.copy(), values[:, 2:].astype(np.float32)


def normalize_pin(name):
    return str(name).replace("\\", "")


def read_positions(path, names, missing, unordered_physical=False):
    # Only load pickle-bearing pin dictionaries from the trusted dataset release.
    with np.load(path, allow_pickle=True) as data:
        positions = data["pin_positions"].item()
    if not isinstance(positions, dict):
        raise ValueError(f"{path}: pin_positions must be a dictionary")
    normalized = {}
    for key, value in positions.items():
        name = normalize_pin(key)
        if name in normalized:
            raise ValueError(f"{path}: duplicate normalized pin position {name}")
        normalized[name] = value
    # Preserve unknown coordinates as NaN in the public pin table.
    boxes = np.full((len(names), 8), np.nan)
    for index, name in enumerate(names):
        box = normalized.get(name)
        if box is not None:
            value = np.asarray(box, dtype=np.float64)
            if (value.shape != (8,) or not np.isfinite(value).all()
                    or (value[4:6] > value[6:8]).any()
                    or (value[4:] < 0).any() or (value[4:] != np.floor(value[4:])).any()):
                raise ValueError(f"{path}: invalid physical/GCell box for {name}")
            if (value[:2] > value[2:4]).any():
                if not unordered_physical:
                    raise ValueError(f"{path}: inverted physical box for {name}")
                corners = value[:4].reshape(2, 2)
                value = np.r_[corners.min(axis=0), corners.max(axis=0), value[4:]]
            boxes[index] = value
    valid = np.isfinite(boxes[:, 0])
    if not valid.all() and missing == "error":
        raise ValueError(f"{path}: missing positions for {(~valid).sum()} pins, "
                         f"including {names[~valid][:5].tolist()}")
    if not valid.any():
        raise ValueError(f"{path}: zero matching pin positions")
    return boxes, valid, normalized.values()


def read_positions_bulk(path, names, missing, unordered_physical):
    """Decode trusted dictionaries with vectorized coordinate validation."""
    with np.load(path, allow_pickle=True) as data:
        positions = data["pin_positions"].item()
    if not isinstance(positions, dict):
        raise ValueError(f"{path}: pin_positions must be a dictionary")
    index = {normalize_pin(key): i for i, key in enumerate(positions)}
    if len(index) != len(positions):
        raise ValueError(f"{path}: duplicate normalized pin position")
    frame = np.asarray(list(positions.values()), dtype=np.float64)
    del positions
    if frame.ndim != 2 or frame.shape[1] != 8:
        raise ValueError(f"{path}: expected eight coordinates per pin")
    ids = np.fromiter((index.get(name, -1) for name in names), dtype=np.int64, count=len(names))
    has_pos = ids >= 0
    if not has_pos.any() or (missing == "error" and not has_pos.all()):
        raise ValueError(f"{path}: missing coordinates for {(~has_pos).sum()} pins")
    boxes = frame[ids]
    boxes[~has_pos] = np.nan
    valid = boxes[has_pos]
    if (not np.isfinite(valid).all() or (valid[:, 4:6] > valid[:, 6:8]).any()
            or (valid[:, 4:] < 0).any() or (valid[:, 4:] != np.floor(valid[:, 4:])).any()):
        raise ValueError(f"{path}: invalid physical/GCell box")
    inverted = (boxes[:, :2] > boxes[:, 2:4]).any(1)
    if inverted.any():
        if not unordered_physical:
            raise ValueError(f"{path}: inverted physical box")
        low, high = boxes[inverted, :2], boxes[inverted, 2:4]
        boxes[inverted, :2] = np.minimum(low, high)
        boxes[inverted, 2:4] = np.maximum(low, high)
    return boxes, has_pos, frame


def read_graph(nodes_path, edges_path, sample, lean=False):
    with np.load(nodes_path, allow_pickle=False) as data:
        names = data["nodes"]
    if names.ndim != 1 or names.dtype.kind not in "US":
        raise ValueError(f"{sample}: expected a 1D string node array")
    names = np.asarray([normalize_pin(x) for x in names.astype(str, copy=False)],
                       dtype=object if lean else None)
    if len(set(names)) != len(names):
        raise ValueError(f"{sample}: duplicate normalized node name")
    edges, labels = read_edges(edges_path)
    if edges.size and edges.max() >= len(names):
        raise ValueError(f"{sample}: driver/sink index exceeds node table")
    return names, edges, labels


def load_layout(row, zero_policy="keep", missing_positions="error",
                graph_stage=None, label_stage=None, *, lean=False):
    if zero_policy not in ("keep", "mask_all_zero"):
        raise ValueError(f"Unknown zero policy {zero_policy}")
    if missing_positions not in ("error", "mask"):
        raise ValueError(f"Unknown missing position policy {missing_positions}")
    staged = graph_stage is not None or label_stage is not None
    paths = (stage_paths(row, graph_stage, label_stage) if staged else
             {f"graph_{part}": row[f"timing_{part}_path"] for part in ("nodes", "net_edges")})
    sample = row["sample_id"]
    names, edge_index, labels = read_graph(paths["graph_nodes"], paths["graph_net_edges"], sample, lean)
    paired = np.ones(len(labels), dtype=bool)
    label_count = len(labels)
    named_duplicates = None
    if staged:
        if graph_stage != label_stage:
            target_names, target_edges, target_labels = read_graph(
                paths["label_nodes"], paths["label_net_edges"], sample, lean)
            graph_idx, label_idx = match_stages(names, edge_index, target_names, target_edges, sample)
            del target_names, target_edges
            paired[:] = False
            paired[graph_idx] = True
            labels[:] = np.nan
            labels[graph_idx] = target_labels[label_idx]
            label_count = len(target_labels)
            named_duplicates = 0  # match_stages rejects ambiguous names or pairs
        else:
            named_duplicates = duplicate_pairs(edge_index[0] * len(names) + edge_index[1])
        missing_positions = "mask"
    # The audited N14 release includes reversed physical corners on some pins.
    # Sorting the two corners per axis preserves the center and fixes unsigned size.
    unordered_physical = row.get("node", "").lower() == "n14"
    reader = read_positions_bulk if lean else read_positions
    boxes, has_pos, all_boxes = reader(row["timing_pin_positions_path"], names,
                                      missing_positions, unordered_physical)

    xy = (boxes[:, :2] + boxes[:, 2:4]) / 2
    grid_xy = (boxes[:, 4:6] + boxes[:, 6:8]) / 2
    declared_bbox = row.get("grid_bbox")
    declared_shape = row.get("grid_shape")
    # Use all published boxes to fit the observed frame, including pins outside the graph.
    frame = all_boxes if lean else np.asarray(list(all_boxes), dtype=np.float64)
    corners = frame[:, :4].reshape(-1, 2, 2)
    low, high = (corners.min(1), corners.max(1)) if unordered_physical else (corners[:, 0], corners[:, 1])
    bbox = np.asarray(json.loads(declared_bbox)) if declared_bbox else np.r_[low.min(0), high.max(0)]
    span = bbox[2:] - bbox[:2]
    if bbox.shape != (4,) or not np.isfinite(bbox).all() or (span <= 0).any():
        raise ValueError(f"{row['sample_id']}: invalid physical grid bbox {bbox}")
    grid_shape = (np.asarray(json.loads(declared_shape)) if declared_shape
                  else frame[:, 6:8].max(0).astype(int) + 1)
    if (grid_shape.shape != (2,) or (grid_shape <= 0).any()
            or (grid_shape != np.floor(grid_shape)).any()):
        raise ValueError(f"{row['sample_id']}: invalid GCell dimensions {grid_shape}")
    if (boxes[has_pos, 6:8] >= grid_shape).any():
        raise ValueError(f"{row['sample_id']}: published pin GCell box outside declared dimensions")

    src, dst = edge_index
    count = len(names)
    in_degree = np.bincount(dst, minlength=count)
    out_degree = np.bincount(src, minlength=count)
    parts = [name.rpartition("/") for name in names]
    instances = None if lean else np.asarray([instance for instance, _, _ in parts])
    terminals = None if lean else np.asarray([terminal for _, _, terminal in parts])
    roles = np.array([(not separator, bool(CLOCK.fullmatch(pin)), bool(RESET.fullmatch(pin)))
                      for _, separator, pin in parts], dtype=np.float32)
    del parts
    position = np.column_stack(((xy - bbox[:2]) / span, (boxes[:, 2:4] - boxes[:, :2]) / span))
    position[~has_pos] = 0
    nodes = np.column_stack((position, in_degree, out_degree, out_degree > 0,
                             in_degree > 0, roles)).astype(np.float32)

    fanout = out_degree[src]
    endpoint_valid = has_pos[src] & has_pos[dst]
    # HPWL is defined over driver and every sink center of the driver group.
    # If any sink location is missing, invalidate the entire group's geometry.
    group_missing = np.bincount(src[~endpoint_valid], minlength=count) > 0
    geometry_valid = endpoint_valid & ~group_missing[src]
    lo, hi = xy.copy(), xy.copy()
    np.minimum.at(lo, src[endpoint_valid], xy[dst[endpoint_valid]])
    np.maximum.at(hi, src[endpoint_valid], xy[dst[endpoint_valid]])
    hpwl = (hi[src] - lo[src]).sum(1)
    delta = xy[dst] - xy[src]
    valid_delta = endpoint_valid if staged else geometry_valid
    delta[~valid_delta] = 0
    hpwl[~geometry_valid] = 0
    absolute = np.abs(delta)
    arcs = np.column_stack((delta, absolute, absolute.sum(1), np.linalg.norm(delta, axis=1),
                            fanout, np.log1p(fanout), hpwl)).astype(np.float32)

    mask = np.isfinite(labels) & valid_delta[:, None]
    coverage = None
    if staged:
        graph_count = len(labels)
        matched_count = int(paired.sum())
        coverage = {
            "graph_stage": graph_stage, "label_stage": label_stage,
            "graph_arcs": graph_count, "label_arcs": label_count,
            "matched_arcs": matched_count, "graph_only_arcs": graph_count - matched_count,
            "label_only_arcs": label_count - matched_count,
            "missing_pos_arcs": int((~endpoint_valid).sum()),
            "matched_missing_pos_arcs": int((paired & ~endpoint_valid).sum()),
            "duplicate_graph_named_pairs": named_duplicates,
            "duplicate_label_named_pairs": named_duplicates,
        }
        if (graph_stage, label_stage) == ("place", "route"):
            coverage.update(place_arcs=graph_count, route_arcs=label_count,
                            place_only_arcs=graph_count - matched_count,
                            route_only_arcs=label_count - matched_count)
    if zero_policy == "mask_all_zero":
        mask[(labels == 0).all(1)] = False
    metadata = {
        "feature_stage": row["feature_stage"], "label_stage": row.get("label_stage", "unknown"),
        "source_revision": row.get("source_revision") or "unknown",
        "label_source": row.get("label_source", "CircuitNet SDF net_edges[:,2:]"),
        "analysis_type": row.get("analysis_type", "early_late_and_rise_fall"),
        "corner": row.get("corner", "unspecified_PVT"), "delay_unit": "ns",
        "transition_order": list(CHANNELS), "net_id": "driver pin index proxy",
        "missing_pin_positions": int((~has_pos).sum()),
        "geometry_invalid_arcs": int((~geometry_valid).sum()),
        "published_inverted_physical_boxes": int((corners[:, 0] > corners[:, 1]).any(1).sum()),
        "grid": {
            "bbox_um": bbox.tolist(), "gcell_shape_xy": grid_shape.tolist(),
            "bbox_source": row.get("grid_bbox_source") or "observed_pin_bbox",
            "shape_source": row.get("grid_shape_source") or "observed_gcell_max_plus_one",
            "gcell_origin_xy": [0, 0], "raster_axis_order": "xy", "flip_y": False,
            "normalized_grid_formula": "2 * (gcell_center_xy + 0.5) / gcell_shape_xy - 1",
            "align_corners": False,
        },
    }
    if coverage is not None:
        metadata.update(feature_stage=f"post_{graph_stage}_graph_shared_pin_positions",
                        label_stage=f"post_{label_stage}", stage_coverage=coverage,
                        stage_input_paths={**paths, "pin_positions": row["timing_pin_positions_path"]},
                        hpwl_unavailable_arcs=int((~geometry_valid).sum()))
        coverage["supervised_arcs"] = int(mask.any(1).sum())
    context_frame = None
    if row.get("context_grid"):
        from .routing_context import GridFrame

        if row["context_grid"] == "observed_physical_xy":
            context_frame = GridFrame(source="physical", axes="xy", bbox_um=bbox.tolist(),
                                      evidence="Observed pin bbox, preflight XY orientation carried forward")
        else:
            context_frame = GridFrame(**json.loads(row["context_grid"]))
        metadata["context_grid"] = vars(context_frame)
    return Layout(row["sample_id"], names, instances, terminals, xy, grid_xy, has_pos,
                  torch.from_numpy(nodes), torch.from_numpy(edge_index), torch.from_numpy(arcs),
                  torch.from_numpy(labels), torch.from_numpy(mask), metadata, context_frame)


@dataclass(frozen=True)
class TargetTransform:
    kind: str
    scale_ns: float = 1.0

    def __post_init__(self):
        if self.kind not in ("raw", "log1p") or not np.isfinite(self.scale_ns) or self.scale_ns <= 0:
            raise ValueError(f"Invalid transform: {self.kind}, scale {self.scale_ns}")

    def forward(self, value):
        if self.kind == "raw":
            return value
        if torch.any(value < 0):
            raise ValueError("log1p requires nonnegative valid delay labels")
        return torch.log1p(value / self.scale_ns)

    def inverse(self, value):
        return self.scale_ns * torch.expm1(value) if self.kind == "log1p" else value


def component_split(layout, seed, train_groups, val_groups):
    """Randomly choose disjoint weak pin-graph components without cutting any net."""
    src, dst = layout.edge_index.numpy()
    parents = list(range(len(layout.pin_names)))

    def root(pin):
        while parents[pin] != pin:
            parents[pin] = parents[parents[pin]]
            pin = parents[pin]
        return pin

    for driver, sink in zip(src.tolist(), dst.tolist()):
        parent, child = root(driver), root(sink)
        parents[child] = parent
    groups = np.asarray([root(pin) for pin in src.tolist()])
    keys = np.unique(groups)
    if min(train_groups, val_groups) <= 0 or train_groups + val_groups > len(keys):
        raise ValueError(f"Need {train_groups + val_groups} components, have {len(keys)}")
    keys = np.random.default_rng(seed).permutation(keys)
    train = np.flatnonzero(np.isin(groups, keys[:train_groups]))
    val = np.flatnonzero(np.isin(groups, keys[train_groups:train_groups + val_groups]))
    if np.intersect1d(layout.edge_index[:, train], layout.edge_index[:, val]).size:
        raise RuntimeError("Smoke graph split shares a pin")
    return train, val, len(keys)
