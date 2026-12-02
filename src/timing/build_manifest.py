"""Join CLDRoute's fixed splits to local CircuitNet timing assets by exact basename."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path, PurePosixPath
import re

from .stages import add_stage_arguments

COMPONENTS = ("nodes", "net_edges", "pin_positions")
SPLITS = ("train", "val", "test")
N28 = re.compile(r"\d+-(.+)-\d+-c[^-]+-u[^-]+-m[^-]+-p[^-]+-f[^-]+")
FIELDS = (
    "sample_id", "base_design", "node", "split", "split_row", "routing_feature_path",
    "timing_graph_path", "feature_stage", "grid_bbox", "grid_shape",
    "grid_bbox_source", "grid_shape_source", "source_revision",
    "routing_source_revision", "routing_feature_published_path",
    "routing_feature_release_sha256", "split_original_feature_path",
    "split_original_label_path", "timing_nodes_path", "timing_net_edges_path",
    "timing_pin_positions_path", "timing_status", "missing_reason", "delay_unit",
    "analysis_type", "corner", "transition_order", "label_stage", "label_source",
)
STAGED_FIELDS = (
    "graph_stage", "context_grid",
    "timing_graph_nodes_path", "timing_graph_net_edges_path",
    "timing_label_nodes_path", "timing_label_net_edges_path",
)


def read_splits(directory, node):
    """Yield unique, exactly aligned feature/label IDs in split file order."""
    seen = set()
    for split in SPLITS:
        path = directory / f"{node.lower()}_{split}.csv"
        with path.open(newline="", encoding="utf-8-sig") as handle:
            for line, fields in enumerate(csv.reader(handle), 1):
                if len(fields) != 2:
                    raise ValueError(f"{path}:{line}: expected two paths")
                feature, label = fields
                sample = PurePosixPath(feature).stem
                if sample != PurePosixPath(label).stem or sample in seen:
                    raise ValueError(f"{path}:{line}: mismatched or duplicate ID {sample}")
                seen.add(sample)
                if node == "N28":
                    match = N28.fullmatch(sample)
                    if match is None:
                        raise ValueError(f"{path}:{line}: unrecognized N28 ID {sample}")
                    design = match.group(1)
                else:
                    design, sep, variant = sample.partition("_freq_")
                    if not sep or not design or not variant:
                        raise ValueError(f"{path}:{line}: unrecognized N14 ID {sample}")
                yield dict(sample_id=sample, base_design=design, node=node, split=split,
                           split_row=line, split_original_feature_path=feature,
                           split_original_label_path=label)


def index_routing_release(path, node, task):
    if path is None:
        return "", {}
    release = json.loads(path.read_text(encoding="utf-8"))
    prefix = f"{node.lower()}/{task}/feature/"
    return release["sha"], {
        PurePosixPath(row["rfilename"]).stem: row for row in release["siblings"]
        if row["rfilename"].startswith(prefix) and row["rfilename"].endswith(".npy")
    }


def index_local(root, extension):
    if root is None:
        return {}
    if not root.is_dir():
        raise ValueError(f"Asset directory does not exist: {root}")
    index = {}
    for path in sorted(root.rglob(f"*{extension}")):
        key = path.parent.name if path.name == "input.npy" else path.stem
        if key in index:
            raise ValueError(f"Ambiguous local ID {key}: {index[key]} and {path}")
        index[key] = str(path.resolve())
    return index


def write_csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def staged_asset(root, sample, part, stage=None):
    if stage:
        candidates = (root / stage / part / f"{sample}.npz",
                      root / sample / stage / f"{part}.npz")
    else:
        candidates = (root / part / f"{sample}.npz", root / sample / f"{part}.npz")
    present = [path.resolve() for path in candidates if path.is_file()]
    if len(present) > 1:
        raise ValueError(f"{sample}: ambiguous {stage}/{part}: {present}")
    return str(present[0]) if present else ""


def make_manifest(args):
    from .dataset import CHANNELS, load_layout, read_edges

    routing_revision, published = index_routing_release(
        args.dataset_repo, args.node, args.routing_task
    )
    timing = {}
    staged = args.graph_stage is not None
    if staged:
        if not args.timing_root.is_dir():
            raise ValueError(f"No staged input root at {args.timing_root}")
    else:
        for part in COMPONENTS:
            direct = args.timing_root / part
            nested = args.timing_root / "timing_features_post_route" / part
            if direct.is_dir() and nested.is_dir():
                raise ValueError(f"Two input roots for {part}: {direct} and {nested}")
            directory = nested if nested.is_dir() else direct
            timing[part] = index_local(directory, ".npz") if directory.is_dir() else {}
        if not any(timing.values()):
            raise ValueError(f"No timing components found under {args.timing_root}")
    routing = index_local(args.feature_dir, ".npy")
    coordinates = {}
    if args.coordinate_checks:
        coordinates = {x["sample_id"]: x for x in json.loads(
            args.coordinate_checks.read_text(encoding="utf-8"))}

    summaries = {split: Counter() for split in SPLITS}
    families = {split: set() for split in SPLITS}
    complete_families = {split: set() for split in SPLITS}
    rows = []
    for row in read_splits(args.splits_dir, args.node):
        sample = row["sample_id"]
        split = row["split"]
        stats = summaries[split]
        target = {}
        if staged:
            paths = {part: staged_asset(args.timing_root, sample, part,
                                        None if part == "pin_positions" else args.graph_stage)
                     for part in COMPONENTS}
            target = {part: staged_asset(args.timing_root, sample, part, args.label_stage)
                      for part in ("nodes", "net_edges")}
        else:
            paths = {part: timing[part].get(sample, "") for part in COMPONENTS}
        complete = all(paths.values()) and all(target.values())
        has_asset = any(paths.values()) or any(target.values())
        missing = [part for part in COMPONENTS if not paths[part]]
        missing.extend(f"label_{part}" for part, path in target.items() if not path)
        release = published.get(sample, {})
        local = routing.get(sample, "")
        coords = coordinates.get(sample, {})
        context_grid = coords.get("context_grid", {})
        bbox = coords.get("def_die_um") or context_grid.get("bbox_um")
        grid_shape = coords.get("gcell_def_dims") or coords.get("raw_grid_max_plus_one")
        row.update(
            routing_feature_path=local, timing_graph_path=str(args.timing_root.resolve()) if complete else "",
            feature_stage=(f"post_{args.graph_stage}_graph_shared_pin_positions" if staged
                           else args.feature_stage) if has_asset else "",
            grid_bbox=json.dumps(bbox) if bbox is not None else "",
            grid_shape=json.dumps([int(x) for x in grid_shape]) if grid_shape is not None else "",
            grid_bbox_source=("route_DEF_die" if coords.get("def_die_um") else
                              "observed_pin_bbox" if bbox is not None else ""),
            grid_shape_source=("route_DEF" if coords.get("gcell_def_dims")
                               else "observed_gcell_max_plus_one" if grid_shape else ""),
            source_revision=args.source_revision if has_asset else "",
            routing_source_revision=routing_revision if release else "",
            routing_feature_published_path=release.get("rfilename", ""),
            routing_feature_release_sha256=(release.get("lfs") or {}).get("sha256", ""),
            timing_status="complete" if complete else "partial" if has_asset else "absent",
            missing_reason=";".join(missing),
            delay_unit="ns" if paths["net_edges"] else "",
            analysis_type="early_late_and_rise_fall" if paths["net_edges"] else "",
            corner="unspecified_PVT" if paths["net_edges"] else "",
            transition_order=";".join(CHANNELS) if paths["net_edges"] else "",
            label_stage=(args.label_stage if target.get("net_edges") else "") if staged
                        else args.legacy_label_stage if paths["net_edges"] else "",
            label_source="CircuitNet SDF net_edges[:,2:]" if paths["net_edges"] else "",
            **{f"timing_{part}_path": path for part, path in paths.items()},
        )
        if staged:
            row.update(graph_stage=args.graph_stage, context_grid=json.dumps(context_grid) if context_grid else "",
                       **{f"timing_graph_{part}_path": paths[part] for part in ("nodes", "net_edges")},
                       **{f"timing_label_{part}_path": path for part, path in target.items()})
        rows.append(row)
        stats["split_layouts"] += 1
        families[split].add(row["base_design"])
        stats["timing_any"] += has_asset
        stats["nodes_and_edges"] += bool(paths["nodes"] and paths["net_edges"])
        stats["complete_triplets"] += complete
        stats["routing_local"] += bool(local)
        stats["routing_published"] += bool(release)
        stats["timing_and_routing_local"] += complete and bool(local)
        stats["timing_and_routing_published"] += complete and bool(release)
        for part in COMPONENTS:
            stats[f"missing_{part}"] += not paths[part]
        if complete:
            complete_families[split].add(row["base_design"])
        if args.inspect_arcs and paths["nodes"] and paths["net_edges"]:
            _, labels = read_edges(paths["net_edges"])
            from numpy import isfinite
            stats["numerically_valid_arcs_nodes_and_edges"] += int(isfinite(labels).all(axis=1).sum())
        if args.inspect_arcs and complete:
            layout = load_layout(row, missing_positions="mask", graph_stage=args.graph_stage,
                                 label_stage=args.label_stage)
            stats["valid_arcs_complete_triplets"] += int(layout.label_mask.all(1).sum())

    coverage_fields = (
        "split", "split_layouts", "design_families", "complete_design_families",
        "timing_any", "nodes_and_edges", "complete_triplets", "routing_local",
        "routing_published", "timing_and_routing_local", "timing_and_routing_published",
        "missing_nodes", "missing_net_edges", "missing_pin_positions",
        "numerically_valid_arcs_nodes_and_edges", "valid_arcs_complete_triplets",
    )
    coverage = []
    for split, stats in summaries.items():
        stats.update(design_families=len(families[split]),
                     complete_design_families=len(complete_families[split]))
        coverage.append({"split": split, **{
            field: ("" if field.endswith(("nodes_and_edges", "complete_triplets"))
                    and field.startswith(("numerically_valid_", "valid_")) and not args.inspect_arcs
                    else stats[field])
            for field in coverage_fields[1:]
        }})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "layout_manifest.csv", FIELDS + (STAGED_FIELDS if staged else ()), rows)
    write_csv(args.output_dir / "coverage_by_split.csv", coverage_fields, coverage)
    unmatched = sorted(set().union(*(set(x) for x in timing.values())) -
                       {row["sample_id"] for row in rows})
    if unmatched:
        print("Timing IDs outside the selected split CSVs:", ", ".join(unmatched))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits-dir", type=Path, default=Path("data/splits"))
    parser.add_argument("--node", choices=("N14", "N28"), default="N28")
    parser.add_argument("--timing-root", type=Path, required=True)
    parser.add_argument("--feature-dir", type=Path)
    parser.add_argument("--dataset-repo", type=Path)
    parser.add_argument("--routing-task", choices=("congestion", "DRC"), default="congestion")
    parser.add_argument("--coordinate-checks", type=Path)
    parser.add_argument("--source-revision", default="unknown")
    parser.add_argument("--feature-stage", default="post_route_timing_graph")
    parser.add_argument("--label-stage", dest="legacy_label_stage", default="post_route")
    add_stage_arguments(parser)
    parser.add_argument("--inspect-arcs", action="store_true")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if bool(args.graph_stage) != bool(args.label_stage):
        parser.error("Select both --graph_stage and --label_stage")
    make_manifest(args)


if __name__ == "__main__":
    main()
