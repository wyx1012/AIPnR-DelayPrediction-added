"""Stage-aware manifest paths and deterministic directed arc matching."""

import argparse
import hashlib

import numpy as np

GRAPH_STAGES = ("route", "cts", "place")
LABEL_STAGES = ("route", "cts")


def add_stage_arguments(parser):
    parser.add_argument("--graph_stage", choices=GRAPH_STAGES, help="Timing graph stage")
    parser.add_argument("--label_stage", choices=LABEL_STAGES, help="Delay supervision stage")


def stage_paths(row, graph_stage, label_stage):
    """Resolve explicit stage columns, including staged single-pair manifests."""
    if graph_stage not in GRAPH_STAGES or label_stage not in LABEL_STAGES:
        raise ValueError("Select both graph_stage and label_stage")
    result = {}
    for role, stage in (("graph", graph_stage), ("label", label_stage)):
        for part in ("nodes", "net_edges"):
            path = row.get(f"timing_{stage}_{part}_path")
            if not path and row.get(f"{role}_stage") == stage:
                path = row.get(f"timing_{role}_{part}_path")
            if not path and row.get("graph_stage") == stage:
                path = row.get(f"timing_{part}_path")
            if not path:
                raise ValueError(f"{row['sample_id']}: missing {stage}/{part}")
            result[f"{role}_{part}"] = path
    return result


def arc_keys(names, edges, other_names=None):
    """Encode ordered pin IDs without allocating string pairs for each arc."""
    vocabulary = np.union1d(names, other_names) if other_names is not None else np.sort(names)
    at = np.searchsorted(vocabulary, names)
    return at[edges[0]] * len(vocabulary) + at[edges[1]]


def duplicate_pairs(keys):
    return len(keys) - len(np.unique(keys))


def match_stages(names, edges, label_names, label_edges, sample):
    # Use the graph pin IDs for the shared vocabulary. Assign unique IDs
    # beyond that range to pins found only on the label side.
    vocabulary = {name: i for i, name in enumerate(names)}
    label_ids = np.fromiter((vocabulary.get(name, len(names) + i) for i, name in enumerate(label_names)),
                            dtype=np.int64, count=len(label_names))
    width = len(names) + len(label_names)
    graph = edges[0] * width + edges[1]
    label = label_ids[label_edges[0]] * width + label_ids[label_edges[1]]
    duplicates = (duplicate_pairs(graph), duplicate_pairs(label))
    if any(duplicates):
        raise ValueError(f"{sample}: ambiguous normalized directed pairs (graph, label): {duplicates}")
    _, graph_idx, label_idx = np.intersect1d(graph, label, assume_unique=True, return_indices=True)
    return graph_idx, label_idx


def manifest_fingerprint(paths, hash_file):
    digests = [hash_file(path) for path in paths]
    if len(digests) == 1:
        return digests[0]
    return hashlib.sha256("\n".join(digests).encode("ascii")).hexdigest()
