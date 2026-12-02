"""Independent checks of the Phase 3 exports, stage mapping and GPU attribution."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from .dataset import load_layout
from .phase3_metadata import WORK
from .runtime import write_json
from .verify import COLUMNS, KEYS, compare
from .verify_phase2_runs import audit_gpu

SCOPES = ("overall", *COLUMNS, "long_wire", "high_fanout")
COUNT_KEYS = ("valid_labels", "top1_hits", "top1_k")


def scores(y, p, hits, k):
    if len(y):
        residuals = p - y
        sse = np.square(residuals).sum()
        sst = np.square(y - y.mean()).sum()
        mae = np.abs(residuals).mean()
        r2 = float(1-sse/sst) if len(y) >= 2 and sst > 0 else None
        rmse = float(np.sqrt(sse / len(y)))
    else:
        mae = r2 = rmse = None
    return dict(mae_ns=mae, mae_ps=mae * 1000 if mae is not None else None,
                rmse_ns=rmse, r2=r2, top1_recall=hits/k if k else None,
                valid_labels=len(y), top1_hits=hits, top1_k=k)


def route_source(row, stage):
    with np.load(row[f"timing_{stage}_nodes_path"]) as data:
        names = [str(n).replace(chr(92), "") for n in data["nodes"]]
    with np.load(row[f"timing_{stage}_net_edges_path"]) as data:
        raw = data["net_edges"]
    pins = raw[:, :2].astype(np.int64)
    return names, pins, raw[:, 2:].astype(np.float32).astype(np.float64)


def source_expectations(row, stage):
    names, endpoints, ys = route_source(row, stage)
    with np.load(row["timing_pin_positions_path"], allow_pickle=True) as data:
        position_names = {str(n).replace(chr(92), "") for n in data["pin_positions"].item()}
    position_valid = np.fromiter((n in position_names for n in names), dtype=bool, count=len(names))
    position_arcs = position_valid[endpoints].all(1)
    if stage != "route":
        target_names, target_ends, target_values = route_source(row, "route")
        index = {(target_names[src], target_names[dst]): k for k, (src, dst) in enumerate(target_ends)}
        if len(index) != len(target_ends):
            raise ValueError("Duplicate directed names in independent route source")
        backing_indices = np.fromiter((index.get((names[src], names[dst]), -1) for src, dst in endpoints),
                                      dtype=np.int64, count=len(endpoints))
        matched = backing_indices >= 0
        ys[:] = np.nan
        ys[matched] = target_values[backing_indices[matched]]
    return endpoints, ys, np.isfinite(ys) & position_arcs[:, None]


def calculate_scope(table, scope, thresholds):
    col = [COLUMNS.index(scope)] if scope in COLUMNS else range(4)
    if scope == "long_wire":
        table = table.loc[table["manhattan_um"] >= thresholds["long_wire_um"]]
    if scope == "high_fanout":
        table = table.loc[table["driver_fanout"] >= thresholds["high_fanout"]]
    true = table[[f"y_true_{i}" for i in col]].to_numpy()
    pred = table[[f"y_pred_{i}" for i in col]].to_numpy()
    mask_str = np.asarray(table["label_mask"], dtype="S4").view("S1").reshape(-1, 4)
    mask = mask_str[:, col] == b"1"
    eligible = mask.any(1)
    counts = mask.sum(1)[eligible]
    ids = table["arc_idx"].to_numpy()[eligible]
    # np.lexsort compares the original arc index when scores are tied.
    rank_y = np.lexsort((ids, -np.where(mask, true, 0).sum(1)[eligible] / counts))
    rank_p = np.lexsort((ids, -np.where(mask, pred, 0).sum(1)[eligible] / counts))
    k = (len(counts) + 99) // 100
    hits = len(set(ids[rank_y[:k]]) & set(ids[rank_p[:k]]))
    return true[mask], pred[mask], hits, k, len(counts)


def verify_metrics(run, manifest, expected_by_layout):
    record = json.loads((run / "timing_summary.json").read_text())
    thresholds = record["hard_subsets"]["train_quantiles_inclusive"]
    predictions = pd.read_csv(run / "per_arc_predictions.csv.gz", dtype={"label_mask": str},
                              float_precision="round_trip")
    layouts = dict(tuple(predictions.groupby("sample_id", sort=False)))
    assert set(layouts) == set(manifest)
    assert record["layout_count"] == len(layouts) == 3
    for sample, table in layouts.items():
        endpoint, truth, source_mask = expected_by_layout[sample]
        mask = np.asarray(table["label_mask"], dtype="S4").view("S1").reshape(-1, 4) == b"1"
        assert table["label_mask"].str.fullmatch("[01]{4}").all()
        np.testing.assert_array_equal(table["arc_idx"].to_numpy(), np.arange(len(endpoint)))
        np.testing.assert_array_equal(table[["src_pin_id", "dst_pin_id"]].to_numpy(), endpoint)
        np.testing.assert_array_equal(table[[f"y_true_{i}" for i in range(4)]].to_numpy(), truth)
        np.testing.assert_array_equal(mask, source_mask)
        assert np.isfinite(table[[f"y_pred_{i}" for i in range(4)]].to_numpy()).all()
    with (run / "per_layout_metrics.csv").open(newline="") as handle:
        recorded = {(r["sample_id"], r["scope"]): r for r in csv.DictReader(handle)}
    max_error = 0.0
    for scope in SCOPES:
        summary = record["metrics"][scope]
        values, pooled_y, pooled_p = [], [], []
        total_hits = total_k = 0
        for sample, table in layouts.items():
            y, p, hits, k, eligible = calculate_scope(table, scope, thresholds)
            actual = scores(y, p, hits, k)
            for key, value in {**actual, "eligible_arcs": eligible}.items():
                error = compare(value, recorded[sample, scope][key] or None)
                max_error = max(max_error, error)
            values.append(actual)
            pooled_y.append(y)
            pooled_p.append(p)
            total_hits += hits
            total_k += k
        micro = scores(np.concatenate(pooled_y), np.concatenate(pooled_p), total_hits, total_k)
        for key in (*KEYS, *COUNT_KEYS):
            max_error = max(max_error, compare(micro[key], summary["micro"][key]))
        for key in KEYS:
            defined = [v[key] for v in values if v[key] is not None]
            macro = float(np.mean(defined)) if defined else None
            max_error = max(max_error, compare(macro, summary["macro_per_layout"][key]))
            assert len(defined) == summary["macro_defined_layouts_per_metric"][key]
    assert len(recorded) == len(layouts) * len(SCOPES)
    return dict(layouts=len(layouts), arcs=len(predictions), scopes=len(SCOPES),
                source_endpoints_targets_masks_exact=True, max_absolute_error=max_error)


def verify_stage_probe():
    with TemporaryDirectory(dir=WORK, prefix="synthetic-stage-") as temporary:
        root = Path(temporary)
        row = dict(sample_id="synthetic", node="N14", feature_stage="placement")
        place = ["drv", "pin" + chr(92) + "[0]", "missing", "place_only"]
        route = ["missing", "route_only", "pin[0]", "drv"]
        place_edges = [[0, 3, 99, 99, 99, 99], [0, 2, 99, 99, 99, 99], [0, 1, 99, 99, 99, 99]]
        route_edges = [[3, 2, 1, 2, 3, 4], [3, 0, 5, 6, 7, 8], [3, 1, 1, 1, 1, 1]]
        for stage, names, edges in (("place", place, place_edges), ("route", route, route_edges)):
            for part, values in (("nodes", names), ("net_edges", np.asarray(edges, dtype=np.float64))):
                path = root / f"{stage}_{part}.npz"
                np.savez(path, **{part: values})
                row[f"timing_{stage}_{part}_path"] = str(path)
        positions = root / "pin_positions.npz"
        np.savez(positions, pin_positions={"drv": [0]*8, "pin[0]": [1, 1, 1, 1, 0, 0, 0, 0],
                 "place_only": [2, 2, 2, 2, 0, 0, 0, 0], "route_only": [3, 3, 3, 3, 0, 0, 0, 0]})
        row["timing_pin_positions_path"] = str(positions)
        current = load_layout(row, graph_stage="place", label_stage="route")
        np.testing.assert_array_equal(current.labels_ns[2], [1, 2, 3, 4])
        np.testing.assert_array_equal(current.labels_ns[1], [5, 6, 7, 8])
        assert current.labels_ns[0].isnan().all()
        np.testing.assert_array_equal(current.label_mask.all(1), [False, False, True])
        summary = current.metadata["stage_coverage"]
        assert [summary[key] for key in ("matched_arcs", "matched_missing_pos_arcs", "place_only_arcs",
                                        "route_only_arcs", "supervised_arcs")] == [2, 1, 1, 1, 1]
        assert current.arc_features[2, 4] > 0 and current.arc_features[2, 8] == 0
        np.savez(row["timing_route_net_edges_path"], net_edges=np.asarray(route_edges + [route_edges[0]], dtype=np.float64))
        ordered = load_layout(row, graph_stage="route", label_stage="route")
        np.testing.assert_array_equal(ordered.labels_ns[[0, 3]], [[1, 2, 3, 4], [1, 2, 3, 4]])
        assert ordered.metadata["stage_coverage"]["duplicate_graph_named_pairs"] == 1
        try:
            load_layout(row, graph_stage="place", label_stage="route")
        except ValueError as exc:
            assert "ambiguous normalized directed pairs" in str(exc)
        else:
            raise AssertionError("Cross-stage duplicate should fail")
    return dict(reordered_normalized_keys=True, masked_matched_arc_missing_coordinates=True,
                same_stage_reads_by_edge_index=True, cross_stage_duplicate_rejected=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe-only", action="store_true")
    args = parser.parse_args()
    checks = {"synthetic_stage_probe": verify_stage_probe()}
    if args.probe_only:
        write_json(WORK / "stage_probe.json", checks)
        return
    root = (WORK / "gpu1").resolve()
    with (WORK / "nvdla_pilots.csv").open() as handle:
        heldout = {r["sample_id"]: r for r in csv.DictReader(handle)}
    with (WORK / "vortex_pilots.csv").open() as handle:
        training = {r["sample_id"]: r for r in csv.DictReader(handle)}
    assert not (set(training) & set(heldout))
    checks["runs"] = {}
    for mode, stage, models, epochs in (("same", "route", ("graph_only", "raw_raster", "conditioner"), 15),
                                         ("cross", "place", ("graph_only", "conditioner"), 2)):
        expected = {sample: source_expectations(row, stage) for sample, row in heldout.items()}
        for model in models:
            run = root / mode / model
            metadata = json.loads((run / "train/run_metadata.json").read_text())
            history = pd.read_csv(run / "train/loss_history.csv")
            assert len(history) == epochs and metadata["optimizer_steps"] == epochs * 3
            assert np.isfinite(history["train_loss"]).all() and history["val_loss"].isna().all()
            assert set(r["sample_id"] for r in metadata["train_inputs"]) == set(training)
            assert all(r["layout"]["stage_coverage"]["graph_stage"] == stage for r in metadata["train_inputs"])
            assert metadata["hyperparameters"]["train_split"] == "val"
            result = verify_metrics(run / "test", heldout, expected)
            checks["runs"][f"{mode}/{model}"] = result
            print(mode, model, result, flush=True)
    checks["nvidia_smi"] = audit_gpu(root)
    assert len(checks["nvidia_smi"]["gpu1_jobs"]) == 10
    result = subprocess.run(["git", "diff", "--exit-code", "HEAD", "--"], check=True, capture_output=True)
    checks["git_diff_exit_code"] = result.returncode
    checks["timing_source_sha256"] = {p.name: sha256(p.read_bytes()).hexdigest() for p in
                                      sorted(Path("src/timing").glob("*")) if p.is_file()}
    write_json(WORK / "verification.json", checks)


if __name__ == "__main__":
    main()
