"""Inventory the fixed N14 pilot archives and audit paired graph/raster geometry."""

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
import itertools
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import tarfile
from urllib.parse import quote

import numpy as np
from scipy.stats import spearmanr

from .build_manifest import COMPONENTS, index_routing_release, read_splits, write_csv
from .dataset import CHANNELS, normalize_pin
from .runtime import sha256, write_json

REVISION = "df74f33e302f927bf0548dc0d7936ca43b634f2a"
ROUTING_REVISION = "baf74afb63b8a0e82d378bf859be6ddab0bac596"
DESIGN = "Vortex-small"
STAGES = ("place", "cts", "route")
STAGED_PARTS = tuple(f"{stage}_{part}" for stage in STAGES for part in ("nodes", "net_edges"))
MEMBER_KEYS = ("pin_positions", *STAGED_PARTS)
CHANNEL_INDEX = {"macro_region": 0, "RUDY_pin": 2, "cell_density": 5}
ARCHIVE_FILES = {
    "Vortex-small.tar.gz": (3084153830, "265e400442d99d180e195eb72f784b1597de0b6d1bb306a248ec716cf0aedd13"),
    "graph_information.tar.gz": (364749722, "a9dad48874ca9fabb55eb47fa61bf5d2123987848bad53de895c92b27e81c73f"),
}


@contextmanager
def archive_stream(path):
    with subprocess.Popen(["pigz", "-dc", str(path)], stdout=subprocess.PIPE) as command:
        with tarfile.open(fileobj=command.stdout, mode="r|", bufsize=1024 * 1024) as archive:
            yield archive
        while command.stdout.read(1024 * 1024):
            pass
        if command.wait():
            raise RuntimeError(f"Decompression failed for {path}")


def inventory(path, inspect_graph=False):
    rows = []
    headers = {}
    with archive_stream(path) as archive:
        for member in archive:
            p = PurePosixPath(member.name)
            folder = "/".join(p.parts[:-1])
            row = {"member": member.name, "type": "dir" if member.isdir() else "file" if member.isfile() else "other",
                   "folder": folder, "suffix": p.suffix, "bytes": member.size}
            rows.append(row)
            if inspect_graph and DESIGN in p.name and p.suffix == ".npy" and member.isfile():
                with archive.extractfile(member) as stream:
                    version = np.lib.format.read_magic(stream)
                    reader = {1: np.lib.format.read_array_header_1_0, 2: np.lib.format.read_array_header_2_0}[version[0]]
                    shape, fortran, dtype = reader(stream)
                headers[member.name] = {"shape": list(shape), "dtype": str(dtype), "fortran": fortran}
    regular = [row for row in rows if row["type"] == "file"]
    summary = {"total_members": len(rows), "types": dict(Counter(row["type"] for row in rows)),
               "files_per_folder": dict(Counter(row["folder"] for row in regular)),
               "file_extensions": dict(Counter(row["suffix"] for row in regular)),
               "directories": [row["member"] for row in rows if row["type"] == "dir"],
               "explicit_stage_members": [row["member"] for row in rows
                   if any(token in row["member"].lower()
                          for token in ("placement", "post_cts", "post_route", ".sdf", "/place/", "/cts/", "/route/"))]}
    if inspect_graph:
        summary["vortex_small_npy_headers"] = headers
    return rows, summary


def release_value(index, sample, key):
    row = index.get(sample, {})
    return row.get("lfs", {}).get("sha256", "") if key == "sha256" else row.get(key, "")


def index_samples(inventory_rows, all_val, congestion, drc):
    parts = defaultdict(dict)
    for entry in inventory_rows:
        path = PurePosixPath(entry["member"])
        if entry["type"] != "file" or path.suffix != ".npz" or path.parent.name not in COMPONENTS:
            continue
        part = path.parent.name
        if part != "pin_positions":
            stage = path.parent.parent.name
            if stage not in STAGES:
                raise ValueError(f"Unrecognized timing stage {path}")
            part = f"{stage}_{part}"
        if part in parts[path.stem]:
            raise ValueError(f"Ambiguous {part} entries for {path.stem}; inspect stage folders")
        parts[path.stem][part] = entry["member"]
    domain = lambda values: {name for name in values if name.startswith(f"{DESIGN}_freq_")}
    ids = set(parts) | set(all_val) | domain(congestion) | domain(drc)
    records = []
    for sample in sorted(ids):
        split = all_val.get(sample, {})
        found = parts.get(sample, {})
        records.append({
            "sample_id": sample, "base_design": DESIGN, "node": "N14",
            "filler_insertion_suffix": sample.rsplit("_fi_", 1)[-1],
            "pin_positions_stage": "unresolved_shared_member",
            "split": split.get("split", ""), "split_row": split.get("split_row", ""),
            "split_original_feature_path": split.get("split_original_feature_path", ""),
            "split_original_label_path": split.get("split_original_label_path", ""),
            **{f"{part}_member": found.get(part, "") for part in MEMBER_KEYS},
            **{f"{stage}_triplet_complete": all(part in found for part in
                  ("pin_positions", f"{stage}_nodes", f"{stage}_net_edges")) for stage in STAGES},
            "triplet_complete": all(part in found for part in MEMBER_KEYS),
            "congestion_feature": release_value(congestion, sample, "rfilename"),
            "congestion_sha256": release_value(congestion, sample, "sha256"),
            "drc_feature": release_value(drc, sample, "rfilename"),
            "drc_sha256": release_value(drc, sample, "sha256"),
        })
    return records


def intersections(rows):
    def summarize(rows):
        groups = {"split_val": lambda r: r["split"] == "val",
                  "published_congestion": lambda r: bool(r["congestion_feature"]),
                  "published_drc": lambda r: bool(r["drc_feature"]),
                  **{part: (lambda r, part=part: bool(r[f"{part}_member"])) for part in MEMBER_KEYS},
                  **{f"{stage}_triplet_complete": (lambda r, stage=stage: r[f"{stage}_triplet_complete"])
                      for stage in STAGES},
                  "archive_any": lambda r: any(r[f"{part}_member"] for part in MEMBER_KEYS),
                  "triplet_complete": lambda r: r["triplet_complete"]}
        result = {}
        for name, predicate in groups.items():
            selected = [r for r in rows if predicate(r)]
            result[name] = {"total": len(selected), **{other: sum(check(r) for r in selected)
                              for other, check in groups.items() if other != name},
                            "val_and_congestion": sum(groups["split_val"](r) and groups["published_congestion"](r)
                                                      for r in selected),
                            "val_and_drc": sum(groups["split_val"](r) and groups["published_drc"](r)
                                               for r in selected),
                            "val_and_both_rasters": sum(groups["split_val"](r) and groups["published_drc"](r)
                                                       and groups["published_congestion"](r) for r in selected)}
        return result
    return {"all": summarize(rows), "by_filler_suffix": {
        suffix: summarize([r for r in rows if r["filler_insertion_suffix"] == suffix])
        for suffix in sorted({r["filler_insertion_suffix"] for r in rows})}}


def select_pilots(rows):
    eligible = {r["sample_id"]: r for r in rows
                if r["triplet_complete"] and r["split"] == "val" and r["congestion_feature"]}
    if len(eligible) < 3:
        raise ValueError(f"Expected three matched validation layouts, found {len(eligible)}")
    paired = next((sample for sample in eligible if sample.endswith("_ar")
                   and sample[:-2] + "ap" in eligible), None)
    if paired:
        stems = [paired, paired[:-2] + "ap"]
        other = next((sample for sample in eligible
                      if sample.split("_freq_")[1].split("_")[0] != paired.split("_freq_")[1].split("_")[0]
                      and sample.endswith("_ar")), None)
        stems.append(other or next(sample for sample in eligible if sample not in stems))
    else:
        stems = list(eligible)[:3]
    return [eligible[sample] for sample in stems]


def extract_pilots(path, root, selected):
    destinations = {}
    for row in selected:
        directory = root / "layouts" / row["sample_id"]
        directory.mkdir(parents=True, exist_ok=True)
        destinations[row["pin_positions_member"]] = directory / "pin_positions.npz"
        for stage in STAGES:
            (directory / stage).mkdir(exist_ok=True)
            for part in ("nodes", "net_edges"):
                destinations[row[f"{stage}_{part}_member"]] = directory / stage / f"{part}.npz"
    with archive_stream(path) as archive:
        for member in archive:
            target = destinations.pop(member.name, None)
            if target is None:
                continue
            if not member.isfile():
                raise ValueError(f"Expected regular archive member {member.name}")
            with archive.extractfile(member) as source, target.open("wb") as out:
                shutil.copyfileobj(source, out)
    assert not destinations, destinations


def fetch_raster(root, row, release):
    endpoint = os.environ["HF_ENDPOINT"]
    member = row["congestion_feature"]
    target = root / "layouts" / row["sample_id"] / "input.npy"
    url = f"{endpoint}/datasets/kiranthorat/CLDRoute-dataset/resolve/{ROUTING_REVISION}/{quote(member)}"
    expected = release[row["sample_id"]]
    if not target.is_file():
        partial = target.with_suffix(".npy.part")
        subprocess.run(["curl", "-fLsS", "--retry", "3", "--connect-timeout", "10", "--max-time", "90",
                        url, "-o", str(partial)], check=True)
        assert partial.stat().st_size == expected["size"] and sha256(partial) == row["congestion_sha256"], url
        partial.replace(target)
    assert target.stat().st_size == expected["size"] and sha256(target) == row["congestion_sha256"]
    return target, url


def axis_scores(normalized, raster):
    valid = np.isfinite(normalized).all(1)
    outside = valid & ((normalized < 0) | (normalized > 1)).any(1)
    units = normalized[valid]
    grid = np.floor(units * 256).astype(np.int64)
    scores = []
    for transpose, fx, fy in itertools.product((False, True), repeat=3):
        coords = grid.copy()
        if fx:
            coords[:, 0] = 255 - coords[:, 0]
        if fy:
            coords[:, 1] = 255 - coords[:, 1]
        if transpose:
            coords = coords[:, ::-1]
        clipped = ((coords < 0) | (coords >= 256)).any(1)
        ii, jj = np.clip(coords, 0, 255).T
        counts = np.zeros((256, 256), dtype=np.int64)
        np.add.at(counts, (ii, jj), 1)
        density = np.log1p(counts).ravel()
        row = {"axes": "yx" if transpose else "xy", "flip_x": fx, "flip_y": fy,
               "nonfinite_pins_excluded": int((~valid).sum()), "out_of_bounds_pins": int(outside.sum()),
               "clipped_pins": int(clipped.sum()), "nonempty_pixels": int(np.count_nonzero(counts)),
               "channels": {}}
        for name, ix in CHANNEL_INDEX.items():
            values = raster[..., ix].ravel()
            comparable = np.std(values) > 0 and np.std(density) > 0
            if comparable:
                n = len(values) // 10
                a = np.argsort(density, kind="stable")[-n:]
                b = np.argsort(values, kind="stable")[-n:]
                common = len(np.intersect1d(a, b))
                row["channels"][name] = {"pearson": float(np.corrcoef(density, values)[0, 1]),
                                         "spearman": float(spearmanr(density, values).statistic),
                                         "hotspot_iou": common / (2 * n - common)}
            else:
                row["channels"][name] = {"pearson": None, "spearman": None, "hotspot_iou": None}
        scores.append(row)
    return scores


def inspect_layout(root, row, raster_path, raster_url, stage="route"):
    sample = row["sample_id"]
    directory = root / "layouts" / sample
    files = {key: (directory if key == "pin_positions" else directory / stage) / f"{key}.npz"
             for key in COMPONENTS}
    with np.load(files["nodes"], allow_pickle=False) as data:
        names = data["nodes"]
        node_keys = data.files
    with np.load(files["net_edges"], allow_pickle=False) as data:
        edges = data["net_edges"]
        edge_keys = data.files
    # The fixed revision and complete archive digest were verified before extracting.
    with np.load(files["pin_positions"], allow_pickle=True) as data:
        raw_pins = data["pin_positions"]
        pins = raw_pins.item()
        pin_keys = data.files
    names_normalized = [normalize_pin(name) for name in names.astype(str)]
    lookup = {normalize_pin(name): value for name, value in pins.items()}
    boxes = np.asarray(list(lookup.values()), dtype=np.float64)
    assert boxes.shape == (len(pins), 8) and len(pins) == len(lookup), sample
    assert edges.ndim == 2 and edges.shape[1] == 6 and names.ndim == 1, sample
    missing = np.asarray([name not in lookup for name in names_normalized])
    endpoints, delays = edges[:, :2], edges[:, 2:]
    invalid = (~np.isfinite(endpoints) | (endpoints != np.floor(endpoints))
               | (endpoints < 0) | (endpoints >= len(names)))
    valid_edges = endpoints[~invalid.any(1)].astype(np.int64)
    physically_inverted = (boxes[:, :2] > boxes[:, 2:4]).any(1)
    grid_inverted = (boxes[:, 4:6] > boxes[:, 6:8]).any(1)
    gcell = (boxes[:, 4:6] + boxes[:, 6:8]) / 2
    xy = (boxes[:, :2] + boxes[:, 2:4]) / 2
    shape = np.nanmax(boxes[:, 6:8], axis=0).astype(int) + 1
    physical_min, physical_max = np.nanmin(boxes[:, :2], axis=0), np.nanmax(boxes[:, 2:4], axis=0)
    finite_range = []
    for col in delays.T:
        finite = col[np.isfinite(col)]
        finite_range.append([float(finite.min()), float(finite.max())])
    statistics = {
        "sample_id": sample, "graph_archive_stage": stage, "npz_files": {k: {"path": str(v), "sha256": sha256(v)} for k, v in files.items()},
        "node_keys": node_keys, "nodes_shape": list(names.shape), "nodes_dtype": str(names.dtype),
        "node_examples": names[:4].astype(str).tolist(), "duplicate_normalized_nodes": len(names) - len(set(names_normalized)),
        "net_edge_keys": edge_keys, "net_edges_shape": list(edges.shape), "net_edges_dtype": str(edges.dtype),
        "net_edge_examples": edges[:3].tolist(), "self_loops": int((valid_edges[:, 0] == valid_edges[:, 1]).sum()),
        "invalid_index_arcs": int(invalid.any(1).sum()), "nonfinite_indices": int((~np.isfinite(endpoints)).sum()),
        "edges_missing_pin_coords": int(missing[valid_edges].any(1).sum()), "missing_node_positions": int(missing.sum()),
        "label_column_order": list(CHANNELS), "unit_documented": "ns",
        "zero_labels_by_column": (delays == 0).sum(0).tolist(),
        "zero_label_ratio_by_column": (delays == 0).mean(0).tolist(),
        "all_zero_arcs": int((delays == 0).all(1).sum()), "all_zero_arc_ratio": float((delays == 0).all(1).mean()),
        "negative_labels_by_column": (delays < 0).sum(0).tolist(),
        "nan_labels_by_column": np.isnan(delays).sum(0).tolist(),
        "infinite_labels_by_column": np.isinf(delays).sum(0).tolist(), "finite_labels_range_by_column": finite_range,
        "pin_position_keys": pin_keys, "pin_array_shape": list(raw_pins.shape), "pin_array_dtype": str(raw_pins.dtype),
        "pin_dictionary_count": len(pins), "pin_value_shape": list(boxes.shape[1:]),
        "pin_example_name": next(iter(pins)), "pin_example_values": boxes[0].tolist(),
        "pin_boxes_nonfinite": int((~np.isfinite(boxes)).any(1).sum()),
        "physical_boxes_inverted": int(physically_inverted.sum()), "gcell_boxes_inverted": int(grid_inverted.sum()),
        "negative_gcell_boxes": int((boxes[:, 4:] < 0).any(1).sum()),
        "gcell_bbox_index_min": np.nanmin(boxes[:, 4:6], axis=0).tolist(),
        "gcell_bbox_index_max": np.nanmax(boxes[:, 6:8], axis=0).tolist(),
        "physical_observed_bbox_um": [*physical_min.tolist(), *physical_max.tolist()],
        "gcell_observed_shape_xy": shape.tolist(),
        "gcell_to_physical_um_linear_fit": [
            np.polyfit(gcell[:, i], xy[:, i], 1).tolist()
            if np.isfinite(gcell[:, i]).all() and np.isfinite(xy[:, i]).all() and np.ptp(gcell[:, i]) > 0
            else None for i in range(2)
        ],
    }
    if stage == "route":
        raster = np.load(raster_path, allow_pickle=False)
        assert raster.shape == (256, 256, 11) and np.isfinite(raster).all(), sample
        primary = axis_scores((gcell + 0.5) / shape, raster)
        physical = axis_scores((xy - physical_min) / (physical_max - physical_min), raster)

        def rank(orientation):
            scores = [orientation["channels"][key]["spearman"] for key in ("RUDY_pin", "cell_density")
                      if orientation["channels"][key]["spearman"] is not None]
            return np.mean(scores) if scores else -np.inf

        best_grid, best_physical = max(primary, key=rank), max(physical, key=rank)
        source = "gcell" if np.all(shape > 1) and rank(best_grid) > rank(best_physical) else "physical"
        best = best_grid if source == "gcell" else best_physical
        statistics.update({
                "raster": {"url": raster_url, "path": str(raster_path), "sha256": sha256(raster_path),
                           "shape": list(raster.shape), "dtype": str(raster.dtype),
                           "channel_indices": CHANNEL_INDEX, "channel_range": [[float(a.min()), float(a.max())]
                                                                               for a in np.moveaxis(raster, 2, 0)]},
                "orientation_selection": "highest mean of RUDY_pin and cell_density Spearman correlation",
                "gcell_orientations": primary, "physical_observed_bbox_orientations": physical,
                "gcell_variable_axes": (np.ptp(gcell, axis=0) > 0).tolist(),
            "gcell_best": best_grid, "physical_observed_bbox_best": best_physical,
            "selected_projection_source": source, "selected_orientation": best,
        })
    return statistics, set(names_normalized), {
        (names_normalized[u], names_normalized[v]) for u, v in valid_edges
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    summaries = {}
    for name, (size, expected) in ARCHIVE_FILES.items():
        path = root / name
        assert path.stat().st_size == size and sha256(path) == expected, path
        raw, contents = inventory(path, name.startswith("graph_information"))
        write_csv(root / f"{path.name}_members.csv", raw[0].keys(), raw)
        summaries[name] = {"bytes": size, "lfs_sha256": expected, **contents}
        if name.startswith(DESIGN):
            timing = raw

    source = Path("reproduction/gpu03-2026-12-01/dataset-repo.json")
    cr, congestion = index_routing_release(source, "N14", "congestion")
    dr, drc = index_routing_release(source, "N14", "DRC")
    assert cr == dr == ROUTING_REVISION
    val = {row["sample_id"]: row for row in read_splits(Path("data/splits"), "N14")
           if row["split"] == "val" and row["base_design"] == DESIGN}
    assert len(val) == 96
    rows = index_samples(timing, val, congestion, drc)
    write_csv(root / "vortex_small_manifest.csv", rows[0].keys(), rows)
    selected = select_pilots(rows)
    write_json(root / "archive_summary.json", {"timing_revision": REVISION, "routing_revision": cr,
               "archives": summaries, "exact_intersections": intersections(rows),
               "selected_pilots": [row["sample_id"] for row in selected]})
    extract_pilots(root / "Vortex-small.tar.gz", root, selected)
    stats, matched = [], {}
    layouts = []
    stage_checks = {}
    for row in selected:
        raster, url = fetch_raster(root, row, congestion)
        audit, names, endpoints = inspect_layout(root, row, raster, url)
        matched[row["sample_id"][:-2]] = [*matched.get(row["sample_id"][:-2], []),
                                         (row["sample_id"], names, endpoints)]
        comparisons = {}
        for stage in ("place", "cts"):
            earlier, stage_nodes, stage_endpoints = inspect_layout(root, row, raster, url, stage)
            earlier["comparison_to_route"] = {
                "nodes_shared": len(names & stage_nodes), "nodes_added_at_route": len(names - stage_nodes),
                "nodes_absent_at_route": len(stage_nodes - names),
                "driver_sink_pairs_shared": len(endpoints & stage_endpoints),
                "driver_sink_pairs_added_at_route": len(endpoints - stage_endpoints),
                "driver_sink_pairs_absent_at_route": len(stage_endpoints - endpoints),
            }
            comparisons[stage] = earlier
        stage_checks[row["sample_id"]] = comparisons
        stats.append(audit)
        best = audit["selected_orientation"]
        source = audit["selected_projection_source"]
        coords = {"shape_xy": audit["gcell_observed_shape_xy"]} if source == "gcell" else {
            "bbox_um": audit["physical_observed_bbox_um"]}
        if best["channels"]["RUDY_pin"]["spearman"] is None:
            continue
        layouts.append({
            **{k: row[k] for k in ("sample_id", "base_design", "node", "split", "split_row")},
            "feature_stage": "post_route_graph_shared_pin_positions", "label_stage": "post_route",
            "source_revision": REVISION, "routing_source_revision": cr, "timing_status": "complete",
            "routing_feature_path": str(raster), "routing_feature_release_sha256": row["congestion_sha256"],
            "routing_feature_published_path": row["congestion_feature"],
            **{f"timing_{k}_path": v["path"] for k, v in audit["npz_files"].items()},
            "grid_bbox": json.dumps(audit["physical_observed_bbox_um"]),
            "grid_bbox_source": "observed_pin_bbox",
            "grid_shape": json.dumps(audit["gcell_observed_shape_xy"]),
            "grid_shape_source": "observed_gcell_max_plus_one",
            "context_grid": json.dumps({"source": source, **coords,
                                        "evidence": str(root / "layout_coordinate_audit.json"),
                                        **{k: best[k] for k in ("axes", "flip_x", "flip_y")}}),
        })
    pairs = []
    for values in matched.values():
        if len(values) != 2:
            continue
        (a, a_nodes, a_arcs), (b, b_nodes, b_arcs) = values
        pairs.append({"sample_ids": [a, b], "same_variant_different_filler_insertion": True,
                      "nodes_a": len(a_nodes), "nodes_b": len(b_nodes), "nodes_both": len(a_nodes & b_nodes),
                      "driver_sink_pairs_a": len(a_arcs), "driver_sink_pairs_b": len(b_arcs),
                      "driver_sink_pairs_both": len(a_arcs & b_arcs)})
    write_json(root / "layout_coordinate_audit.json", {"layouts": stats, "same_variant_pairs": pairs, "stages_compared_to_route": stage_checks})
    write_csv(root / "vortex_small_pilot_manifest.csv", layouts[0].keys(), layouts)


if __name__ == "__main__":
    main()

