"""Verify original-unit regression metrics independently from the prediction export."""

import argparse
from collections import defaultdict
import csv
import gzip
import json
import math
from pathlib import Path


COLUMNS = ("early_rise", "late_rise", "early_fall", "late_fall")
KEYS = ("mae_ns", "mae_ps", "rmse_ns", "r2", "top1_recall")
TOLERANCE = 1e-6


def compare(expected, actual):
    if expected is None or actual is None:
        if expected is not actual:
            raise AssertionError((expected, actual))
        return 0.0
    difference = abs(float(expected) - float(actual))
    if difference > TOLERANCE:
        raise AssertionError(f"{expected} != {actual} (difference {difference})")
    return difference


def layout_scores(rows, scope, thresholds):
    channels = (COLUMNS.index(scope),) if scope in COLUMNS else range(4)
    values = []
    ranking = []
    for row in rows:
        if scope == "long_wire" and float(row["manhattan_um"]) < thresholds["long_wire_um"]:
            continue
        if scope == "high_fanout" and int(row["driver_fanout"]) < thresholds["high_fanout"]:
            continue
        pairs = [(float(row[f"y_true_{i}"]), float(row[f"y_pred_{i}"]))
                 for i in channels if row["label_mask"][i] == "1"]
        if pairs:
            values.extend(pairs)
            ranking.append((int(row["arc_idx"]), math.fsum(v[0] for v in pairs) / len(pairs),
                            math.fsum(v[1] for v in pairs) / len(pairs)))
    k = (len(ranking) + 99) // 100
    actual = {r[0] for r in sorted(ranking, key=lambda r: (-r[1], r[0]))[:k]}
    predicted = {r[0] for r in sorted(ranking, key=lambda r: (-r[2], r[0]))[:k]}
    return values, len(actual & predicted), k, len(ranking)


def calculate(values, hits, k):
    n = len(values)
    mae = rmse = r2 = None
    if n:
        absolute = math.fsum(abs(t - p) for t, p in values)
        squared = math.fsum((t - p)**2 for t, p in values)
        center = math.fsum(t for t, _ in values) / n
        spread = math.fsum((t - center)**2 for t, _ in values)
        mae = absolute / n
        rmse = math.sqrt(squared / n)
        r2 = 1 - squared / spread if n >= 2 and spread > 0 else None
    return {"mae_ns": mae, "mae_ps": 1000 * mae if mae is not None else None,
            "rmse_ns": rmse, "r2": r2, "top1_recall": hits / k if k else None,
            "valid_labels": n, "top1_hits": hits, "top1_k": k}


def verify_metrics(run):
    summary = json.loads((run / "timing_summary.json").read_text(encoding="utf-8"))
    thresholds = summary["hard_subsets"]["train_quantiles_inclusive"]
    by_layout = defaultdict(list)
    seen = set()
    with gzip.open(run / "per_arc_predictions.csv.gz", "rt", newline="") as handle:
        for row in csv.DictReader(handle):
            key = (row["sample_id"], row["arc_idx"])
            if key in seen or len(row["label_mask"]) != 4 or set(row["label_mask"]) - {"0", "1"}:
                raise AssertionError(f"Invalid export record {key}")
            seen.add(key)
            by_layout[row["sample_id"]].append(row)
    with (run / "per_layout_metrics.csv").open(newline="", encoding="utf-8") as handle:
        from_csv = {(row["sample_id"], row["scope"]): row for row in csv.DictReader(handle)}
    max_difference = 0.0
    for scope, expected in summary["metrics"].items():
        merged = []
        hits_sum = k_sum = 0
        per_layout = []
        for sample, predictions in by_layout.items():
            values, hits, k, eligible = layout_scores(predictions, scope, thresholds)
            computed = calculate(values, hits, k)
            recorded = from_csv[(sample, scope)]
            for key, value in {**computed, "eligible_arcs": eligible}.items():
                max_difference = max(max_difference, compare(value, recorded[key] or None))
            merged.extend(values)
            hits_sum += hits
            k_sum += k
            per_layout.append(computed)
        pooled = calculate(merged, hits_sum, k_sum)
        for key, value in pooled.items():
            max_difference = max(max_difference, compare(value, expected["micro"][key]))
        for key in KEYS:
            values = [item[key] for item in per_layout if item[key] is not None]
            value = math.fsum(values) / len(values) if values else None
            max_difference = max(max_difference, compare(value, expected["macro_per_layout"][key]))
            assert len(values) == expected["macro_defined_layouts_per_metric"][key]
    assert len(from_csv) == len(by_layout) * len(summary["metrics"])
    assert len(by_layout) == summary["layout_count"]
    return {"arcs": len(seen), "scopes": len(summary["metrics"]),
            "max_absolute_error": max_difference}


def verify_data(manifest, sample):
    import numpy as np
    import torch

    from .dataset import TargetTransform, component_split, load_layout
    from .model import GeometryMLP, GraphTimingNet
    from .runtime import read_manifest, setup

    setup(42, "cpu")
    row = next(row for row in read_manifest(manifest) if row["sample_id"] == sample)
    try:
        load_layout(row, missing_positions="error")
    except ValueError as err:
        assert "missing positions for 4 pins" in str(err)
    else:
        raise AssertionError("Strict missing position policy should fail on the pilot")
    keep = load_layout(row, zero_policy="keep", missing_positions="mask")
    masked = load_layout(row, zero_policy="mask_all_zero", missing_positions="mask")
    zero_arcs = (keep.labels_ns == 0).all(1)
    assert len(keep.labels_ns) == 124047 and keep.label_mask.all()
    assert zero_arcs.any() and not masked.label_mask[zero_arcs].any()
    assert torch.equal(masked.label_mask[~zero_arcs], keep.label_mask[~zero_arcs])
    assert all("\\" not in pin for pin in keep.pin_names)
    src, dst = keep.edge_index.numpy()
    assert int((~keep.position_mask).sum()) == 4
    np.testing.assert_allclose(keep.arc_features[:, :2], keep.xy_um[dst] - keep.xy_um[src], atol=1e-5)
    np.testing.assert_array_equal(keep.arc_features[:, 6], np.bincount(src)[src])
    driver = src[np.argmax(keep.arc_features[:, 6].numpy())]
    members = src == driver
    points = np.vstack((keep.xy_um[driver], keep.xy_um[dst[members]]))
    np.testing.assert_allclose(keep.arc_features[members, 8], np.ptp(points, axis=0).sum(), atol=1e-5)
    train, val, components = component_split(keep, 42, 6000, 2000)
    first, second, _ = component_split(keep, 42, 6000, 2000)
    assert np.array_equal(train, first) and np.array_equal(val, second)
    assert not np.intersect1d(src[train], src[val]).size
    assert not np.intersect1d(keep.edge_index[:, train], keep.edge_index[:, val]).size
    positive = keep.labels_ns[train]
    scale = float(np.median(positive[positive > 0].numpy()))
    for transform in (TargetTransform("raw"), TargetTransform("log1p", scale)):
        torch.testing.assert_close(transform.inverse(transform.forward(positive)), positive,
                                   atol=1e-7, rtol=1e-6)
    batch = keep.batch(train[:128], "cpu")
    for model in (GeometryMLP(context_dim=3), GraphTimingNet(context_dim=3)):
        context = torch.zeros(len(batch.arcs), 3)
        out = model(batch.nodes, batch.edge_index, batch.arcs, context)
        assert out.shape == (len(batch.arcs), 4) and torch.isfinite(out).all()
        out.square().mean().backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    return {"full_arcs": len(src), "all_zero_arcs": int(zero_arcs.sum()),
            "missing_pins": 4, "components": components, "train_arcs": len(train),
            "val_arcs": len(val), "verified_disjoint_endpoints_and_drivers": True,
            "train_log_scale_ns": scale, "context_hook_forward_backward": "passed"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--smoke-sample", required=True)
    args = parser.parse_args()
    result = {"absolute_tolerance": TOLERANCE, "data_contract": verify_data(args.manifest, args.smoke_sample),
              "runs": {}}
    for model in ("geometry_mlp", "graph_only"):
        for transform in ("raw", "log1p"):
            key = f"{model}_{transform}"
            path = args.run_root / key
            replay = args.run_root / "determinism" / key
            metrics = verify_metrics(path)
            metadata = json.loads((path / "run_metadata.json").read_text(encoding="utf-8"))
            with (path / "loss_history.csv").open(newline="", encoding="utf-8") as handle:
                history = list(csv.DictReader(handle))
            decrease = 1 - float(history[-1]["train_loss"]) / float(history[0]["train_loss"])
            assert metadata["optimizer_steps"] == 80 and decrease > 0.5
            assert (path / "loss_history.csv").read_bytes() == (replay / "loss_history.csv").read_bytes()
            originals = path / "per_arc_predictions.csv.gz"
            copies = replay / "per_arc_predictions.csv.gz"
            assert gzip.decompress(originals.read_bytes()) == gzip.decompress(copies.read_bytes())
            metrics.update(train_loss_reduction=decrease, replay_loss_history_identical=True,
                           replay_per_arc_predictions_identical=True, finite_steps=80)
            result["runs"][key] = metrics
    (args.run_root / "verification.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
