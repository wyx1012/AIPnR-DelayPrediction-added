"""Audit staged pin graphs and raster alignment for the six preflight layouts."""

from itertools import combinations, product
import csv
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion, distance_transform_edt
from scipy.stats import spearmanr

from .build_manifest import write_csv
from .dataset import normalize_pin
from .phase3_inventory import PARTS, STAGES
from .phase3_metadata import ROOT, WORK
from .runtime import sha256, write_json
from .stages import arc_keys

CHANNELS = {"macro_region": 0, "RUDY_pin": 2, "cell_density": 5, "macro_boundary_distance": 6}


def distribution(array):
    return dict(pixels=int(array.size), mean=float(array.mean()) if array.size else None,
                nonempty_fraction=float((array > 0).mean()) if array.size else None)


def pearson_spearman(a, b):
    if a.size < 2 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return {"pearson": None, "spearman": None}
    return {"pearson": float(np.corrcoef(a, b)[0, 1]), "spearman": float(spearmanr(a, b).statistic)}


def alignment(xy, bbox, raster):
    normalized = (xy - bbox[:2]) / (bbox[2:] - bbox[:2])
    finite = np.isfinite(normalized).all(1)
    unit = normalized[finite]
    outside = ((unit < 0) | (unit > 1)).any(1)
    bins = np.floor(unit * 256).astype(np.int64)
    clipped = ((bins < 0) | (bins >= 256)).any(1)
    bins = bins.clip(0, 255)
    macro = raster[..., 0] > 0.5
    interior = binary_erosion(macro, iterations=2, border_value=1)
    inner_border = macro & ~interior
    outer_ring = binary_dilation(macro, iterations=3) & ~macro
    background = ~macro & ~outer_ring
    regions = dict(inside=macro, outside=~macro, inside_eroded=interior,
                   inside_border=inner_border, outside_ring=outer_ring, outside_far=background)
    distances = distance_transform_edt(~macro) if macro.any() else np.zeros(macro.shape)
    rows, counts_by_orientation = [], []
    for transpose, fx, fy in product((False, True), repeat=3):
        indices = bins.copy()
        if fx:
            indices[:, 0] = 255 - indices[:, 0]
        if fy:
            indices[:, 1] = 255 - indices[:, 1]
        if transpose:
            indices = indices[:, ::-1]
        counts = np.zeros((256, 256), dtype=np.int64)
        np.add.at(counts, tuple(indices.T), 1)
        counts_by_orientation.append(counts)
        density = np.log1p(counts)
        row = dict(axes="yx" if transpose else "xy", flip_x=fx, flip_y=fy,
                   nonfinite_pins_excluded=int((~finite).sum()), out_of_frame=int(outside.sum()),
                   clipped_pins=int(clipped.sum()), nonempty_tiles=int(np.count_nonzero(counts)),
                   channels={}, regions={})
        n = counts.size // 10
        pin_hot = np.argsort(-density.ravel(), kind="stable")[:n]
        for name, ix in CHANNELS.items():
            channel = raster[..., ix]
            stats = pearson_spearman(density.ravel(), channel.ravel())
            iou = None
            if stats["spearman"] is not None:
                hot = np.argsort(-channel.ravel(), kind="stable")[:n]
                common = np.intersect1d(pin_hot, hot).size
                iou = common / (2 * n - common)
            row["channels"][name] = dict(**stats, top_decile_iou=iou)
        for name, region in regions.items():
            row["regions"][name] = {
                "pin_count": int(counts[region].sum()), **distribution(counts[region]),
                "RUDY_pin_spearman": pearson_spearman(density[region], raster[..., 2][region])["spearman"],
                "cell_density_spearman": pearson_spearman(density[region], raster[..., 5][region])["spearman"],
            }
        row["macro_boundary_vs_outside_distance"] = pearson_spearman(
            distances[~macro], raster[..., 6][~macro])
        rows.append(row)

    def score(row):
        result = [row["channels"][name]["spearman"] for name in ("RUDY_pin", "cell_density")]
        return float(np.mean(result)) if all(x is not None for x in result) else -np.inf

    ordered = sorted(range(len(rows)), key=lambda i: score(rows[i]), reverse=True)
    best = ordered[0]
    return dict(orientations=rows, selected=rows[best], best_score=score(rows[best]),
                next_score=score(rows[ordered[1]]), macro_pixels=int(macro.sum())), counts_by_orientation[best]


def draw_overlay(sample, raster, counts, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 5, figsize=(16.7, 3.9), layout="constrained")
    items = (("Route pins per tile", np.log1p(counts), "magma"),
             ("Macro region", raster[..., 0], "gray"),
             ("Pin RUDY", raster[..., 2], "viridis"),
             ("Cell density", raster[..., 5], "viridis"),
             ("Macro boundary distance", raster[..., 6], "cividis"))
    macro = raster[..., 0] > 0.5
    for axis, (title, image, cmap) in zip(axes, items):
        display = axis.imshow(image.T, origin="lower", cmap=cmap, interpolation="nearest")
        if 0 < macro.sum() < macro.size:
            axis.contour(macro.T, levels=[0.5], colors=["#21d3d4"], linewidths=1.0)
        if title == "Macro region":
            x, y = np.nonzero(counts)
            axis.scatter(x, y, s=0.7, color="orange", alpha=0.32, linewidths=0)
        axis.set(title=title, xlabel="Raster X", ylabel="Raster Y")
        fig.colorbar(display, ax=axis, shrink=0.69)
    fig.suptitle(sample + "  |  cyan: released macro edge")
    fig.savefig(output, dpi=135)
    plt.close(fig)


def inspect(row):
    sample = row["sample_id"]
    directory = ROOT / "layouts" / sample
    with np.load(directory / "pin_positions.npz", allow_pickle=True) as data:
        value = data["pin_positions"]
        positions = {normalize_pin(k): v for k, v in value.item().items()}
        if len(positions) != len(value.item()):
            raise ValueError(f"Duplicate normalized pins for {sample}")
        pin_format = dict(dtype=str(value.dtype), shape=list(value.shape), npz_keys=data.files)
    boxes = np.asarray(list(positions.values()), dtype=np.float64)
    if boxes.shape != (len(positions), 8) or not np.isfinite(boxes).all():
        raise ValueError(f"Invalid pin box shape/values for {sample}")
    corners = boxes[:, :4].reshape(-1, 2, 2)
    bbox = np.r_[corners.min((0, 1)), corners.max((0, 1))]
    pin_format.update(count=len(positions), box_shape=list(boxes.shape[1:]),
                      sample_box=boxes[0].tolist(), reversed_physical_boxes=int((corners[:, 0] > corners[:, 1]).any(1).sum()),
                      nonzero_gcell_fields=int(np.count_nonzero(boxes[:, 4:])), bbox_um=bbox.tolist())
    names, edges, stats, has_position = {}, {}, {}, {}
    for stage in STAGES:
        with np.load(directory / stage / "nodes.npz", allow_pickle=False) as data:
            raw_names = data["nodes"]
        names[stage] = np.asarray([normalize_pin(k) for k in raw_names])
        with np.load(directory / stage / "net_edges.npz", allow_pickle=False) as data:
            raw_edges = data["net_edges"]
        idx, delays = raw_edges[:, :2], raw_edges[:, 2:]
        invalid = (~np.isfinite(idx) | (idx != np.floor(idx)) | (idx < 0) | (idx >= len(raw_names))).any(1)
        if invalid.any():
            raise ValueError(f"Invalid endpoint indices in {sample}/{stage}: {int(invalid.sum())}")
        pairs = idx.astype(np.int64).T.copy()
        edges[stage] = pairs
        present = np.fromiter((name in positions for name in names[stage]), bool, len(raw_names))
        has_position[stage] = present
        ordered = np.unique(arc_keys(names[stage], pairs))
        stats[stage] = dict(nodes=len(raw_names), nodes_dtype=str(raw_names.dtype),
                            duplicate_nodes=len(raw_names)-len(set(names[stage])),
                            net_edges_shape=list(raw_edges.shape), net_edges_dtype=str(raw_edges.dtype),
                            missing_pins=int((~present).sum()), missing_endpoint_arcs=int((~present[pairs]).any(0).sum()),
                            invalid_endpoints=int(invalid.sum()), self_loops=int((pairs[0] == pairs[1]).sum()),
                            duplicate_pairs=len(delays)-len(ordered), zero_delay_fraction=(delays == 0).mean(0).tolist(),
                            all_zero_arc_fraction=float((delays == 0).all(1).mean()),
                            finite_ranges=[[float(c[np.isfinite(c)].min()), float(c[np.isfinite(c)].max())]
                                           for c in delays.T],
                            negative_labels=(delays < 0).sum(0).tolist(), nan_labels=np.isnan(delays).sum(0).tolist(),
                            infinite_labels=np.isinf(delays).sum(0).tolist())
    overlaps = {}
    for a, b in combinations(STAGES, 2):
        akeys = arc_keys(names[a], edges[a], names[b])
        bkeys = arc_keys(names[b], edges[b], names[a])
        common, ai, _ = np.intersect1d(akeys, bkeys, return_indices=True)
        available = has_position[a][edges[a][:, ai]].all(0)
        ua, ub = len(np.unique(akeys)), len(np.unique(bkeys))
        overlaps[f"{a}_to_{b}"] = dict(matched=len(common), graph_only=ua-len(common), label_only=ub-len(common),
                                       matched_missing_endpoint_arcs=int((~available).sum()))
    raster = np.load(row["routing_feature_path"], allow_pickle=False)
    assert raster.shape == (256, 256, 11) and raster.dtype == np.float32
    assert sha256(row["routing_feature_path"]) == row["routing_feature_release_sha256"]
    route_pin_ids = np.unique(edges["route"])
    route_pin_boxes = np.asarray([positions.get(names["route"][i], [np.nan] * 8) for i in route_pin_ids])
    centers = (route_pin_boxes[:, :2] + route_pin_boxes[:, 2:4]) / 2
    orientation, counts = alignment(centers, bbox, raster)
    overlay = None
    if row["split"] == "test":
        overlay = ROOT / "overlays" / f"{sample}.png"
        overlay.parent.mkdir(exist_ok=True)
        draw_overlay(sample, raster, counts, overlay)
    best = orientation["selected"]
    row.update(timing_status="complete", feature_stage="post_route_graph_shared_pin_positions", label_stage="post_route",
               grid_bbox=json.dumps(bbox.tolist()), grid_bbox_source="observed_pin_bbox",
               context_grid=json.dumps(dict(source="physical", bbox_um=bbox.tolist(),
                                            axes=best["axes"], flip_x=best["flip_x"], flip_y=best["flip_y"],
                                            evidence=str((ROOT / "phase3_coordinate_audit.json").resolve()))),
               timing_pin_positions_path=str((directory / "pin_positions.npz").resolve()))
    for stage, part in product(STAGES, PARTS):
        row[f"timing_{stage}_{part}_path"] = str((directory / stage / f"{part}.npz").resolve())
        if stage == "route":
            row[f"timing_{part}_path"] = row[f"timing_{stage}_{part}_path"]
    return dict(sample_id=sample, split=row["split"], pin_format=pin_format, stages=stats,
                overlaps=overlaps, raster_shape=list(raster.shape), raster_dtype=str(raster.dtype),
                macro_boundary_max=float(raster[..., 6].max()), overlay=str(overlay) if overlay else None,
                alignment=orientation)


def main():
    with (ROOT / "vortex_small_pilot_manifest.csv").open() as handle:
        vortex = list(csv.DictReader(handle))
    with (ROOT / "nvdla_small_manifest.csv").open() as handle:
        nvdla = [dict(sample_id=r["sample_id"], base_design=r["base_design"], node=r["node"],
                      split=r["split"], split_row=r["split_row"], source_revision=r["source_revision"],
                      routing_source_revision=r["routing_source_revision"],
                      routing_feature_path=r["congestion_feature_local"],
                      routing_feature_release_sha256=r["congestion_feature_sha256"],
                      routing_feature_published_path=r["congestion_feature_hf"])
                 for r in csv.DictReader(handle) if r["pilot"] == "True"]
    if len(vortex) != 3 or len(nvdla) != 3:
        raise ValueError("Expected three complete layouts per design")
    audits = []
    for rows, name in ((vortex, "vortex"), (nvdla, "nvdla")):
        for row in rows:
            audit = inspect(row)
            audits.append(audit)
            print(row["sample_id"], audit["overlaps"], flush=True)
        write_csv(WORK / f"{name}_pilots.csv", rows[0].keys(), rows)
    write_json(ROOT / "phase3_coordinate_audit.json", audits)


def redraw_overlays():
    audit = {a["sample_id"]: a for a in json.loads((ROOT / "phase3_coordinate_audit.json").read_text())}
    with (WORK / "nvdla_pilots.csv").open() as handle:
        for row in csv.DictReader(handle):
            sample = row["sample_id"]
            directory = ROOT / "layouts" / sample
            with np.load(directory / "pin_positions.npz", allow_pickle=True) as data:
                positions = {normalize_pin(k): v for k, v in data["pin_positions"].item().items()}
            with np.load(directory / "route/nodes.npz") as data:
                names = data["nodes"]
            with np.load(directory / "route/net_edges.npz") as data:
                ids = np.unique(data["net_edges"][:, :2].astype(np.int64))
            boxes = np.asarray([positions.get(normalize_pin(names[i]), [np.nan] * 8) for i in ids])
            xy = (boxes[:, :2] + boxes[:, 2:4]) / 2
            bbox = np.asarray(audit[sample]["pin_format"]["bbox_um"])
            unit = (xy - bbox[:2]) / (bbox[2:] - bbox[:2])
            bins = np.floor(256 * unit[np.isfinite(unit).all(1)]).astype(np.int64).clip(0, 255)
            best = audit[sample]["alignment"]["selected"]
            for axis, flip in enumerate((best["flip_x"], best["flip_y"])):
                if flip:
                    bins[:, axis] = 255 - bins[:, axis]
            if best["axes"] == "yx":
                bins = bins[:, ::-1]
            counts = np.zeros((256, 256), dtype=np.int64)
            np.add.at(counts, tuple(bins.T), 1)
            raster = np.load(row["routing_feature_path"], allow_pickle=False)
            draw_overlay(sample, raster, counts, Path(audit[sample]["overlay"]))


if __name__ == "__main__":
    import sys

    if sys.argv[1:] == ["--redraw-overlays"]:
        redraw_overlays()
    else:
        main()
