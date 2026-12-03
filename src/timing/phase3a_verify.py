"""Independently verify Phase 3A NPZ exports and the single-layout gzip comparison."""

import argparse
import csv
import gzip
import hashlib
import json
import math
import time

import numpy as np

from .phase3a_download import RUN

COLUMNS = ("early_rise", "late_rise", "early_fall", "late_fall")
VALS = ("mae_ns", "mae_ps", "rmse_ns", "rmse_ps", "r2", "top1_recall")
RUNS = ("route/A", "route/B", "route/C", "route/D_c64", "route/D_all",
        "route/D_shuffled", "place/B", "place/D_all")
FIELDS = ("arc_idx", "src_pin_id", "dst_pin_id", "manhattan_um", "driver_fanout",
          "y_true", "y_pred", "label_mask")


MICRO_TOTALS = ("valid_labels", "abs_error", "squared_error", "truth_sum", "truth_squared_sum",
                "top1_hits", "top1_k")


def stats(truth, pred, mask, indices):
    actual, estimated = truth[mask], pred[mask]
    residual = estimated - actual
    has_any = mask.any(axis=1)
    if has_any.any():
        n = mask[has_any].sum(axis=1)
        yt = np.where(mask, truth, 0)[has_any].sum(axis=1) / n
        yp = np.where(mask, pred, 0)[has_any].sum(axis=1) / n
        ids = indices[has_any]
        k = (len(yt) + 99) // 100
        hits = np.isin(ids[np.lexsort((ids, -yt))[:k]],
                       ids[np.lexsort((ids, -yp))[:k]]).sum()
    else:
        k = hits = 0
    values = (len(actual), np.abs(residual).sum(), np.square(residual).sum(),
              actual.sum(), np.square(actual).sum(), hits, k)
    return np.asarray(values, dtype=np.float64), int(has_any.sum())


def metrics(values):
    n, abs_err, squared, y_sum, y_squared, hits, k = values.tolist()
    mae = abs_err / n if n else None
    rmse = math.sqrt(squared / n) if n else None
    variance = y_squared - y_sum**2 / n if n else 0
    var_defined = n > 1 and variance > (y_squared * 1e-14)
    return {"valid_labels": int(n), "top1_hits": int(hits), "top1_k": int(k),
            "mae_ns": mae, "mae_ps": mae * 1000 if n else None,
            "rmse_ns": rmse, "rmse_ps": rmse * 1000 if n else None,
            "r2": 1 - squared / variance if var_defined else None,
            "top1_recall": hits / k if k else None}


def scopes(distance, fanout, truth, mask, thresholds):
    rows = np.full(len(distance), True)
    yield "overall", rows, slice(None)
    for col, channel in enumerate(COLUMNS):
        yield channel, rows, slice(col, col + 1)
    yield "long_wire", distance >= thresholds["long_wire_um"], slice(None)
    yield "high_fanout", fanout >= thresholds["high_fanout"], slice(None)
    yield "positive_delay", np.max(np.where(mask, truth, -np.inf), axis=1) > 0, slice(None)
    zero = np.count_nonzero(truth, axis=1) == 0
    yield "all_zero", zero, slice(None)
    yield "mask_all_zero", ~zero, slice(None)


def compare(expected, observed):
    if isinstance(observed, str):
        observed = float(observed) if observed else None
    if expected is None or observed is None:
        if expected is not observed:
            raise ValueError(f"Undefined metric mismatch: {expected} versus {observed}")
        return 0.0
    if abs(expected - observed) > 1e-6:
        raise ValueError(f"Metric differed by more than 1e-6: {expected} versus {observed}")
    return abs(expected - observed)


def verify_run(directory, reference, test, *, check_source=True, include_micro_totals=False):
    started = time.monotonic()
    summary = json.loads((directory / "timing_summary.json").read_text())
    thresholds = summary["hard_subsets"]["train_quantiles_inclusive"]
    with (directory / "per_layout_metrics.csv").open() as handle:
        reported = {(r["sample_id"], r["scope"]): r for r in csv.DictReader(handle)}
    with (directory / "prediction_index.csv").open() as handle:
        index = list(csv.DictReader(handle))
    if [r["sample_id"] for r in index] != list(test):
        raise ValueError(f"{directory}: predictions differ from fixed test manifest")
    aggregate = {}
    per_scope = {}
    maximum = 0.0
    arcs = 0
    for entry in index:
        with np.load(directory / entry["file"], allow_pickle=False) as data:
            sample = str(data["sample_id"])
            arrays = {name: data[name] for name in FIELDS}
        arc, src, dst, distance, fanout, actual, pred, mask = (arrays[field] for field in FIELDS)
        if (sample != entry["sample_id"] or len(arc) != int(entry["arcs"])
                or not np.array_equal(arc, np.arange(len(arc)))
                or actual.shape != pred.shape or pred.shape != mask.shape or pred.shape != (len(arc), 4)
                or not np.isfinite(pred).all() or not np.isfinite(actual[mask]).all()):
            raise ValueError(f"{directory}: malformed NPZ for {sample}")
        arcs += len(arc)
        if check_source and sample not in reference:
            graph = summary["graph_stage"]
            with np.load(test[sample][f"timing_{graph}_net_edges_path"], allow_pickle=False) as source:
                raw = source["net_edges"]
            if not np.array_equal(raw[:, 0], src) or not np.array_equal(raw[:, 1], dst):
                raise ValueError(f"{sample}: endpoints differ from source graph")
            if graph == summary["label_stage"] and not np.array_equal(raw[:, 2:].astype(np.float32), actual,
                                                                      equal_nan=True):
                raise ValueError(f"{sample}: labels differ from source graph")
        signatures = {field: hashlib.sha256(np.ascontiguousarray(data).tobytes()).hexdigest()
                      for field, data in arrays.items() if field != "y_pred"}
        if reference.setdefault(sample, signatures) != signatures:
            raise ValueError(f"{sample}: compared runs have differing arcs, targets or masks")
        actual, pred = actual.astype(np.float64), pred.astype(np.float64)
        for name, rows, cols in scopes(distance, fanout, actual, mask, thresholds):
            local, eligible = stats(actual[rows, cols], pred[rows, cols], mask[rows, cols], arc[rows])
            aggregate.setdefault(name, np.zeros(7))
            aggregate[name] += local
            measured = metrics(local)
            check = reported[sample, name]
            maximum = max(maximum, compare(eligible, check["eligible_arcs"]),
                          *(compare(value, check[key]) for key, value in measured.items()))
            per_scope.setdefault(name, []).append(measured)
    for name, value in aggregate.items():
        reported_scope = summary["metrics"][name]
        maximum = max(maximum, *(compare(v, reported_scope["micro"][k]) for k, v in metrics(value).items()))
        for key in VALS:
            defined = [row[key] for row in per_scope[name] if row[key] is not None]
            maximum = max(maximum, compare(len(defined), reported_scope["macro_defined_layouts_per_metric"][key]),
                          compare(float(np.mean(defined)) if defined else None, reported_scope["macro_per_layout"][key]))
    result = {"arcs": arcs, "valid_labels": int(aggregate["overall"][0]), "max_abs_metric_diff": maximum,
              "verification_seconds": time.monotonic() - started}
    if include_micro_totals:
        result["micro_totals"] = {scope: dict(zip(MICRO_TOTALS, totals.tolist()))
                                  for scope, totals in aggregate.items()}
    return result


def pilot(root):
    npz_path = root / "npz/predictions/0000.npz"
    gz_path = root / "csv_gz/per_arc_predictions.csv.gz"
    with np.load(npz_path, allow_pickle=False) as data, gzip.open(gz_path, "rt") as handle:
        sample = str(data["sample_id"])
        fields = {name: data[name] for name in FIELDS}
        csv_rows = csv.DictReader(handle)
        max_error = 0.0
        for i, row in enumerate(csv_rows):
            if row["sample_id"] != sample:
                raise ValueError("Pilot sample ID differs between formats")
            for field in ("arc_idx", "src_pin_id", "dst_pin_id", "driver_fanout"):
                if int(row[field]) != fields[field][i]:
                    raise ValueError(f"Pilot export identity mismatch: {field}")
            if [char == "1" for char in row["label_mask"]] != fields["label_mask"][i].tolist():
                raise ValueError("Pilot export mask differs")
            max_error = max(max_error, compare(float(fields["manhattan_um"][i]), float(row["manhattan_um"])))
            for field in ("y_true", "y_pred"):
                for col in range(4):
                    left, right = float(fields[field][i, col]), float(row[f"{field}_{col}"])
                    if not (math.isnan(left) and math.isnan(right)):
                        max_error = max(max_error, compare(left, right))
        if i + 1 != len(fields["arc_idx"]):
            raise ValueError("Pilot row count differs")
    npz = json.loads((root / "npz/timing_summary.json").read_text())
    gz = json.loads((root / "csv_gz/timing_summary.json").read_text())
    for scope in npz["metrics"]:
        for kind in ("micro", "macro_per_layout"):
            for key, value in npz["metrics"][scope][kind].items():
                compare(value, gz["metrics"][scope][kind][key])
    return {"sample_id": sample, "arcs": i + 1, "max_abs_diff": max_error,
            "npz_seconds": npz["export_wall_seconds"], "csv_gz_seconds": gz["export_wall_seconds"],
            "speedup": gz["export_wall_seconds"] / npz["export_wall_seconds"],
            "npz_bytes": npz_path.stat().st_size, "csv_gz_bytes": gz_path.stat().st_size}


def output_identity(directory):
    paths = [directory / name for name in ("timing_summary.json", "per_layout_metrics.csv", "prediction_index.csv")]
    with paths[-1].open() as handle:
        paths.extend(directory / row["file"] for row in csv.DictReader(handle))
    return {str(path.relative_to(directory)): [st.st_ino, st.st_size, st.st_mtime_ns]
            for path in paths for st in (path.stat(),)}


def run_record(name, reference, test, allow_reuse):
    run = RUN / "runs" / name
    directory = run / "test"
    evidence = run / "verification.json"
    identity = output_identity(directory)
    if allow_reuse and evidence.is_file():
        payload = json.loads(evidence.read_text())
        if payload.get("output_identity") == identity:
            for sample, signatures in payload["arc_signatures"].items():
                if reference.setdefault(sample, signatures) != signatures:
                    raise ValueError(f"{sample}: compared runs have differing arcs, targets or masks")
            return payload["runs"][name]
    signatures = {}
    result = verify_run(directory, signatures, test)
    if output_identity(directory) != identity:
        raise ValueError(f"{name}: predictions or metric files changed during verification")
    for sample, checksums in signatures.items():
        if reference.setdefault(sample, checksums) != checksums:
            raise ValueError(f"{sample}: compared runs have differing arcs, targets or masks")
    if not allow_reuse:
        temporary = evidence.with_name("verification.writing")
        temporary.write_text(json.dumps({"runs": {name: result}, "output_identity": identity,
                                         "arc_signatures": signatures}, indent=2) + "\n")
        temporary.replace(evidence)
    return result


def verify_benchmark_contract():
    common = ("seed", "epochs", "width", "layers", "lr", "batch_edges", "loss", "target_transform",
              "hard_quantile", "zero_policy", "export_format", "shuffle_layouts", "manifest")
    expected = dict(seed=42, epochs=15, width=64, layers=2, lr=0.001, batch_edges=32768, loss="huber",
                    target_transform="log1p", hard_quantile=0.9, zero_policy="keep", export_format="npz",
                    shuffle_layouts=True)
    configs, thresholds = {}, {}
    for name in RUNS:
        if name == "route/D_shuffled":
            continue
        directory = RUN / "runs" / name
        with (directory / "train/run_metadata.json").open() as handle:
            train = json.load(handle)
        with (directory / "test/timing_summary.json").open() as handle:
            test = json.load(handle)
        with (directory / "train/loss_history.csv").open() as handle:
            history = list(csv.DictReader(handle))
        params = train["hyperparameters"]
        if any(params[k] != x for k, x in expected.items()) or params["no_validation"] or params["train_split"] != "train":
            raise ValueError(f"{name}: training differs from the registered protocol")
        if len(history) != 15 or train["optimizer_steps"] != 15 * 96 or (train["train_layouts"], train["val_layouts"]) != (96, 48):
            raise ValueError(f"{name}: wrong epoch or cohort budget")
        best = min(history, key=lambda e: float(e["val_loss"]))
        if (int(best["epoch"]) != train["best_epoch"] or float(best["val_loss"]) != train["best_val_loss"]
                or train["best_epoch"] != test["checkpoint_epoch"] or train["checkpoint_sha256"] != test["checkpoint_sha256"]
                or train["manifest_sha256"] != test["manifest_sha256"] or test["split"] != "test"
                or test["export_format"] != "npz" or test["layout_count"] != 35):
            raise ValueError(f"{name}: evaluation did not use the validation-selected checkpoint")
        configs[name] = {k: params[k] for k in common}
        stage = name.split("/")[0]
        transformed = train["target_transform"], train["thresholds"]
        if thresholds.setdefault(stage, transformed) != transformed:
            raise ValueError(f"{name}: stage-specific train-fitted preprocessing differs across models")
    if not all(config == configs["route/A"] for config in configs.values()):
        raise ValueError("A–D training settings differed")
    aligned = json.loads((RUN / "runs/route/D_all/test/timing_summary.json").read_text())
    shuffled = json.loads((RUN / "runs/route/D_shuffled/test/timing_summary.json").read_text())
    if (any(aligned[k] != shuffled[k] for k in ("checkpoint_sha256", "manifest_sha256", "checkpoint_epoch"))
            or aligned["context"]["configuration"]["shuffle"] or not shuffled["context"]["configuration"]["shuffle"]):
        raise ValueError("The aligned and shuffled evaluations must differ only by the context roll")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--run", choices=RUNS)
    args = parser.parse_args()
    started = time.monotonic()
    if args.pilot:
        payload = pilot(RUN / "export_pilot")
        target = RUN / "export_pilot/verification.json"
    else:
        if not args.run:
            verify_benchmark_contract()
        with (RUN / "test_manifest.csv").open() as handle:
            test = {r["sample_id"]: r for r in csv.DictReader(handle)}
        references = {"route": {}, "place": {}}
        chosen = [args.run] if args.run else RUNS
        payload = {"runs": {}, "common_protocol_verified": not bool(args.run)}
        for name in chosen:
            result = run_record(name, references[name.split("/")[0]], test, not bool(args.run))
            payload["runs"][name] = result
            print(name, result, flush=True)
        target = RUN / "runs" / args.run / "verification.json" if args.run else RUN / "verification.json"
    payload["wall_seconds"] = time.monotonic() - started
    if not args.run:
        target.write_text(json.dumps(payload, indent=2) + "\n")
    print(payload, flush=True)


if __name__ == "__main__":
    main()
