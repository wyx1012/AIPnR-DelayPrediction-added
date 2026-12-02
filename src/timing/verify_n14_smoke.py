"""Run a one-update training and held-out arc metric check on an N14 pilot layout."""

import argparse
import csv
import gzip
from pathlib import Path
from types import SimpleNamespace
import time

import numpy as np
import torch

from .build_manifest import write_csv
from .dataset import load_layout
from .evaluate import METRICS, Metrics, export_arcs, predict, report_scopes
from .model import make_model
from .routing_context import add_context_arguments, make_context
from .runtime import Profile, arc_selection, read_manifest, setup, write_json
from .train import fit_preprocessing, run_layout
from .verify import verify_metrics


def smoke_model(out, model_name, args, row, layout, train, val, partition, device):
    setup(42, str(device))
    profile = Profile(device)
    options = SimpleNamespace(**vars(args))
    if model_name == "raw_raster":
        options.context_checkpoint = None
        options.context_scales = "raw"
    else:
        options.context_scales = "c64,c32,c16"
    started = time.perf_counter()
    context = make_context(options, model_name, [row], device, profile)
    sampler = context.prepare(row, layout)
    model = make_model(model_name, width=32, layers=2, context_dim=context.dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    train_graph = layout.batch(train, device, with_context=True)
    labels = train_graph.labels[train_graph.mask]
    transform_kind = "log1p" if (labels >= 0).all() and (labels > 0).any() else "raw"
    transform, thresholds, _, _ = fit_preprocessing([(row, layout, train, partition)], transform_kind, 0.9)
    before = [parameter.detach().clone() for parameter in model.parameters()]
    loss, count = run_layout(model, train_graph, transform, "huber", 4096, optimizer, sampler, profile)
    max_update = max(float((parameter.detach() - initial).abs().max())
                     for parameter, initial in zip(model.parameters(), before))
    assert np.isfinite(loss) and count > 0 and np.isfinite(max_update) and max_update > 0
    model.eval()
    val_graph = layout.batch(val, device, with_context=True)
    prediction = predict(model, val_graph, transform, 4096, sampler, profile).astype(np.float64)
    assert np.isfinite(prediction).all()
    truth = layout.labels_ns[val].numpy().astype(np.float64)
    arcs = layout.arc_features[val].numpy().astype(np.float64)
    mask = layout.label_mask[val].numpy()
    out.mkdir()
    with gzip.open(out / "per_arc_predictions.csv.gz", "wt", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["sample_id", "arc_idx", "src_pin_id", "dst_pin_id", "net_id",
                         "manhattan_um", "driver_fanout", *[f"y_true_{i}" for i in range(4)],
                         *[f"y_pred_{i}" for i in range(4)], "label_mask"])
        export_arcs(writer, layout.sample_id, val, layout.edge_index[:, val].numpy(), arcs, truth, prediction, mask)
    rows, scores = [], {}
    for scope, rows_mask, columns in report_scopes(arcs, thresholds):
        selected = (truth[rows_mask, columns], prediction[rows_mask, columns],
                    mask[rows_mask, columns], val[rows_mask])
        metrics = Metrics()
        metrics.add(*selected)
        micro = metrics.values()
        rows.append({"sample_id": layout.sample_id, "scope": scope,
                     "eligible_arcs": int(selected[2].any(1).sum()), **micro})
        scores[scope] = {"micro": micro, "macro_per_layout": {k: micro[k] for k in METRICS},
                         "macro_defined_layouts_per_metric": {k: int(micro[k] is not None) for k in METRICS}}
    write_csv(out / "per_layout_metrics.csv", rows[0].keys(), rows)
    record = {"model": model_name, "sample_id": layout.sample_id, "layout_count": 1,
              "original_split": row["split"], "feature_stage": row["feature_stage"],
              "scope": "diagnostic_disjoint_arc_split_within_existing_validation_layout",
              "metrics": scores, "hard_subsets": {"train_quantiles_inclusive": thresholds},
              "partition": partition, "target_transform": vars(transform),
              "train_loss": loss / count, "train_valid_labels": count, "max_parameter_update": max_update,
              "context": context.report(), "wall_seconds": time.perf_counter() - started, **profile.summary()}
    write_json(out / "timing_summary.json", record)
    record["export_verification"] = verify_metrics(out)
    write_json(out / "timing_summary.json", record)
    return {"train_loss": record["train_loss"], "val": scores["overall"]["micro"],
            "export_verification": record["export_verification"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    add_context_arguments(parser)
    args = parser.parse_args()
    device = setup(42, args.device)
    row, = read_manifest(args.manifest)
    layout = load_layout(row, "keep", "mask")
    split = {"train_groups": 2000, "val_groups": 500}
    train, partition = arc_selection(layout, "train", split, 42)
    val, _ = arc_selection(layout, "val", split, 42)
    results = {}
    for model in ("raw_raster", "conditioner"):
        results[model] = smoke_model(args.output_dir / model, model, args, row, layout,
                                     train, val, partition, device)
    write_json(args.output_dir / "forward_backward_verification.json", results)


if __name__ == "__main__":
    main()

