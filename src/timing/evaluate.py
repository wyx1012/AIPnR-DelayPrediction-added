"""Evaluate a checkpoint in nanoseconds and export each selected arc."""

import argparse
from contextlib import nullcontext
from dataclasses import dataclass
import csv
import gzip
import os
import math
from pathlib import Path
import shlex
import sys
import time

import numpy as np
import torch

from .build_manifest import COMPONENTS, write_csv
from .dataset import CHANNELS, TargetTransform
from .layout_cache import add_layout_cache_argument, load_cached_layout
from .model import make_model
from .stages import add_stage_arguments, manifest_fingerprint
from .routing_context import add_context_arguments, make_context
from .runtime import (MODELS, TRANSFORMS, ZERO_POLICIES, Profile, arc_selection,
                      read_manifest, select_rows, setup, sha256, write_json)

METRICS = ("mae_ns", "mae_ps", "rmse_ns", "rmse_ps", "r2", "top1_recall")
EXPORT_FORMATS = ("npz", "csv_gz", "none")
CSV_HEADER = ["sample_id", "arc_idx", "src_pin_id", "dst_pin_id", "net_id", "manhattan_um",
              "driver_fanout", *[f"y_true_{i}" for i in range(4)], *[f"y_pred_{i}" for i in range(4)],
              "label_mask"]


def add_export_argument(parser):
    parser.add_argument("--export_format", choices=EXPORT_FORMATS, default="npz")


def top_arc_ids(ids, scores, k):
    boundary = np.partition(scores, len(scores) - k)[len(scores) - k]
    above = ids[scores > boundary]
    ties = ids[scores == boundary]
    needed = k - len(above)
    return np.concatenate((above, np.partition(ties, needed - 1)[:needed]))


@dataclass
class Metrics:
    count: int = 0
    abs_error: float = 0
    squared_error: float = 0
    truth_mean: float = 0
    truth_m2: float = 0
    top_hits: int = 0
    top_k: int = 0

    def add(self, truth, pred, mask, arc_ids):
        y = truth[mask]
        p = pred[mask]
        n = len(y)
        if not n:
            return
        error = p - y
        self.abs_error += float(np.abs(error).sum())
        self.squared_error += float(error @ error)
        mean = float(y.mean())
        delta = mean - self.truth_mean
        merged = self.count + n
        self.truth_m2 += float(((y - mean) ** 2).sum()) + delta**2 * self.count * n / merged
        self.truth_mean += delta * n / merged
        self.count = merged

        counts = mask.sum(1)
        rows = counts > 0
        true_scores = np.where(mask, truth, 0).sum(1)[rows] / counts[rows]
        pred_scores = np.where(mask, pred, 0).sum(1)[rows] / counts[rows]
        ids = arc_ids[rows]
        k = math.ceil(len(ids) / 100)
        top_true = top_arc_ids(ids, true_scores, k)
        top_pred = top_arc_ids(ids, pred_scores, k)
        self.top_hits += int(np.intersect1d(top_true, top_pred).size)
        self.top_k += k

    def merge(self, other):
        if other.count:
            merged = self.count + other.count
            delta = other.truth_mean - self.truth_mean
            self.truth_m2 += other.truth_m2 + delta**2 * self.count * other.count / merged
            self.truth_mean += delta * other.count / merged
            self.count = merged
            self.abs_error += other.abs_error
            self.squared_error += other.squared_error
            self.top_hits += other.top_hits
            self.top_k += other.top_k

    def values(self):
        mae = self.abs_error / self.count if self.count else None
        rmse = math.sqrt(self.squared_error / self.count) if self.count else None
        return {
            "valid_labels": self.count, "top1_hits": self.top_hits, "top1_k": self.top_k,
            "mae_ns": mae, "mae_ps": 1000 * mae if mae is not None else None,
            "rmse_ns": rmse, "rmse_ps": 1000 * rmse if rmse is not None else None,
            "r2": 1 - self.squared_error / self.truth_m2 if self.count > 1 and self.truth_m2 > 0 else None,
            "top1_recall": self.top_hits / self.top_k if self.top_k else None,
        }


def report_scopes(arcs, thresholds, truth=None, mask=None):
    all_rows = np.ones(len(arcs), dtype=bool)
    yield "overall", all_rows, slice(None)
    for i, name in enumerate(CHANNELS):
        yield name, all_rows, slice(i, i + 1)
    yield "long_wire", arcs[:, 4] >= thresholds["long_wire_um"], slice(None)
    yield "high_fanout", arcs[:, 6] >= thresholds["high_fanout"], slice(None)
    if truth is not None:
        positive = ((truth > 0) & mask).any(1)
        all_zero = mask.any(1) & (truth == 0).all(1)
        yield "positive_delay", positive, slice(None)
        yield "all_zero", all_zero, slice(None)
        yield "mask_all_zero", ~all_zero, slice(None)


def export_npz(path, name, indices, endpoints, arcs, true, pred, mask):
    temporary = path.with_suffix(".writing")
    # np.savez stores contiguous float32/int32/bool payloads with no per-row conversion.
    with temporary.open("wb") as handle:
        np.savez(handle, sample_id=np.asarray(name), arc_idx=indices.astype(np.int32),
                 src_pin_id=endpoints[0].astype(np.int32), dst_pin_id=endpoints[1].astype(np.int32),
                 manhattan_um=arcs[:, 4].astype(np.float32), driver_fanout=arcs[:, 6].astype(np.int32),
                 y_true=true.astype(np.float32, copy=False), y_pred=pred.astype(np.float32, copy=False),
                 label_mask=mask.astype(bool, copy=False))
    os.replace(temporary, path)


def export_arcs(writer, name, indices, endpoints, arcs, true, pred, mask):
    for i, arc_idx in enumerate(indices):
        label_mask = "".join(str(int(x)) for x in mask[i])
        src, dst = endpoints[:, i]
        writer.writerow([name, arc_idx, src, dst, src, arcs[i, 4], int(arcs[i, 6]),
                         *true[i], *pred[i], label_mask])


@torch.inference_mode()
def predict(model, graph, transform, chunk_size, sampler=None, profile=None):
    measure = profile.measure if profile is not None else lambda _: nullcontext()
    with measure("graph_forward"):
        states = model.encode(graph.nodes, graph.edge_index, graph.arcs)
    parts = []
    for start in range(0, len(graph.arcs), chunk_size):
        selection = slice(start, start + chunk_size)
        edges = graph.edge_index[:, selection]
        context = None
        if sampler is not None:
            with measure("arc_context_sample"):
                context = sampler.sample(graph.context_xy[edges[0]], graph.context_xy[edges[1]])
        with measure("graph_forward"):
            output = model.decode(states, edges, graph.arcs[selection], context)
        parts.append(transform.inverse(output).cpu().numpy())
    return np.concatenate(parts)


def main():
    started = time.perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, action="append", required=True,
                        help="Repeat for the disjoint manifests bound to the checkpoint")
    parser.add_argument("--evaluation-manifest", type=Path, action="append",
                        help="Explicit held-out cohort for a full checkpoint; repeat for disjoint cohorts")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "val", "test"), default="val")
    parser.add_argument("--sample_id", help="Evaluate a single layout from the requested split")
    parser.add_argument("--model", choices=MODELS, help="Optional checkpoint consistency check")
    parser.add_argument("--target_transform", choices=TRANSFORMS, help="Optional checkpoint consistency check")
    parser.add_argument("--zero_policy", choices=ZERO_POLICIES, help="Optional checkpoint consistency check")
    parser.add_argument("--seed", type=int, help="Optional checkpoint consistency check")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch_edges", type=int, default=4096)
    parser.add_argument("--context_proj_dim", type=int, help="Optional checkpoint consistency check")
    parser.add_argument("--conditioner_lr", type=float, help="Optional checkpoint consistency check")
    add_context_arguments(parser)
    add_stage_arguments(parser)
    add_layout_cache_argument(parser)
    add_export_argument(parser)
    args = parser.parse_args()
    if args.batch_edges <= 0:
        parser.error("--batch_edges must be positive")
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    conditioner_state = ckpt.get("conditioner_state_dict")
    finetune = conditioner_state is not None
    if ckpt.get("finetune_conditioner", finetune) != finetune:
        raise ValueError("Checkpoint fine-tuning flag does not match its saved conditioner state")
    if args.finetune_conditioner and not finetune:
        parser.error("--finetune_conditioner requires a checkpoint with saved conditioner weights")
    for name, expected in (("model", ckpt["model_args"]["name"]),
                           ("target_transform", ckpt["target_transform"]["kind"]),
                           ("zero_policy", ckpt["zero_policy"]), ("seed", ckpt["seed"]),
                           ("graph_stage", ckpt.get("graph_stage")),
                           ("label_stage", ckpt.get("label_stage")),
                           ("context_proj_dim", ckpt["model_args"].get("context_proj_dim", 0)),
                           ("conditioner_lr", ckpt.get("conditioner_lr", 1e-4))):
        given = getattr(args, name)
        if given is not None and given != expected:
            parser.error(f"--{name} differs from checkpoint ({expected})")
    if manifest_fingerprint(args.manifest, sha256) != ckpt["manifest_sha256"]:
        raise ValueError("Evaluation manifest differs from the training manifest")
    device = setup(ckpt["seed"], args.device, warn_only=False)
    model = make_model(**ckpt["model_args"])
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    transform = TargetTransform(**ckpt["target_transform"])
    thresholds = ckpt["thresholds"]
    smoke = ckpt["smoke"]
    evaluation_provenance = {}
    if args.evaluation_manifest:
        if smoke or args.split == "train":
            parser.error("--evaluation-manifest requires a full checkpoint and a held-out split")
        evaluation_provenance["evaluation_manifest_sha256"] = {
            str(path): sha256(path) for path in args.evaluation_manifest}
    selected = select_rows(read_manifest(args.evaluation_manifest or args.manifest), args.split,
                           smoke["sample"] if smoke else None)
    if args.sample_id:
        selected = [row for row in selected if row["sample_id"] == args.sample_id]
        if len(selected) != 1:
            parser.error("--sample_id must belong to the requested evaluation split")
    profile = Profile(device)
    name = ckpt["model_args"]["name"]
    context = make_context(args, name, selected, device, profile, ckpt.get("context"), conditioner_state)
    if context is not None:
        context.train(False)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    layouts, coverage, stages, evaluators = [], [], set(), {}
    arc_path = args.output_dir / "per_arc_predictions.csv.gz"
    predictions_dir = args.output_dir / "predictions"
    prediction_index = []
    export_seconds = 0.0
    if args.export_format == "npz":
        predictions_dir.mkdir(exist_ok=True)
    csv_handle = (gzip.open(arc_path, "wt", encoding="utf-8", newline="")
                  if args.export_format == "csv_gz" else nullcontext())
    with csv_handle as handle:
        writer = csv.writer(handle) if handle is not None else None
        if writer is not None:
            writer.writerow(CSV_HEADER)
        for i, row in enumerate(selected):
            if smoke:
                current = {part: sha256(row[f"timing_{part}_path"]) for part in COMPONENTS}
                if current != ckpt["smoke_input_sha256"]:
                    raise ValueError("Smoke layout assets differ from training")
            with profile.measure("layout_load"):
                layout = load_cached_layout(row, ckpt["zero_policy"], ckpt["missing_positions"],
                                            ckpt.get("graph_stage"), ckpt.get("label_stage"),
                                            args.layout_cache_dir)
            if "stage_coverage" in layout.metadata:
                coverage.append(dict(sample_id=layout.sample_id, **layout.metadata["stage_coverage"]))
            indices, audit = arc_selection(layout, args.split, smoke, ckpt["seed"])
            if smoke and audit != ckpt["partition"]:
                raise ValueError("Arc partition differs from checkpoint")
            if not len(indices):
                raise ValueError(f"{layout.sample_id}: no edges to evaluate")
            with torch.no_grad():
                sampler = context.prepare(row, layout) if context is not None else None
            if context is not None and smoke and context.inputs[layout.sample_id] != ckpt["smoke_raster_sha256"]:
                raise ValueError("Smoke routing raster differs from training")
            with profile.measure("layout_to_device"):
                graph = layout.batch(indices, device, with_context=sampler is not None)
            prediction = predict(model, graph, transform, args.batch_edges, sampler, profile)
            if not np.isfinite(prediction).all():
                raise FloatingPointError(f"{layout.sample_id}: nonfinite prediction in ns")
            truth = layout.labels_ns[indices].numpy()
            mask = layout.label_mask[indices].numpy()
            arcs = layout.arc_features[indices].numpy()
            if args.export_format != "none":
                export_started = time.perf_counter()
                endpoints = layout.edge_index[:, indices].numpy()
                if writer is not None:
                    export_arcs(writer, layout.sample_id, indices, endpoints, arcs.astype(np.float64),
                                truth.astype(np.float64), prediction.astype(np.float64), mask)
                    if i == len(selected) - 1:
                        handle.close()
                else:
                    filename = f"{i:04d}.npz"
                    export_npz(predictions_dir / filename, layout.sample_id, indices, endpoints,
                               arcs, truth, prediction, mask)
                    prediction_index.append({"sample_id": layout.sample_id, "file": f"predictions/{filename}",
                                             "arcs": len(indices)})
                export_seconds += time.perf_counter() - export_started
            truth, prediction = truth.astype(np.float64), prediction.astype(np.float64)
            stages.add(layout.metadata["feature_stage"])
            for scope, selected_rows, columns in report_scopes(arcs, thresholds, truth, mask):
                values = (truth[selected_rows, columns], prediction[selected_rows, columns],
                          mask[selected_rows, columns], indices[selected_rows])
                local = Metrics()
                local.add(*values)
                evaluators.setdefault(scope, Metrics()).merge(local)
                layouts.append({"sample_id": layout.sample_id, "scope": scope,
                                "eligible_arcs": int(values[2].any(1).sum()), **local.values()})

    if prediction_index:
        write_csv(args.output_dir / "prediction_index.csv", prediction_index[0].keys(), prediction_index)
    if not evaluators["overall"].count:
        raise ValueError("No valid supervised labels in this evaluation split")
    scopes = {}
    for scope, evaluator in evaluators.items():
        same = [layout for layout in layouts if layout["scope"] == scope]
        macro = {}
        defined = {}
        for key in METRICS:
            values = [layout[key] for layout in same if layout[key] is not None]
            macro[key] = float(np.mean(values)) if values else None
            defined[key] = len(values)
        scopes[scope] = {"micro": evaluator.values(), "macro_per_layout": macro,
                         "macro_defined_layouts_per_metric": defined}
    device_stats = profile.summary()
    write_csv(args.output_dir / "per_layout_metrics.csv", layouts[0].keys(), layouts)
    if coverage:
        write_csv(args.output_dir / "evaluation_stage_coverage.csv", coverage[0].keys(), coverage)
    summary = {
        "graph_stage": ckpt.get("graph_stage"), "label_stage": ckpt.get("label_stage"),
        "checkpoint_sha256": sha256(args.checkpoint), "checkpoint_epoch": ckpt["epoch"],
        "manifest_sha256": ckpt["manifest_sha256"], "seed": ckpt["seed"], **evaluation_provenance,
        "command": shlex.join([sys.executable, "-m", "src.timing.evaluate", *sys.argv[1:]]),
        "model": ckpt["model_args"]["name"], "target_transform": ckpt["target_transform"],
        "context_proj_dim": ckpt["model_args"].get("context_proj_dim", 0),
        "context_scale_dims": ckpt["model_args"].get("context_scale_dims"),
        "finetune_conditioner": finetune,
        "zero_policy": ckpt["zero_policy"], "partition": ckpt["partition"], "split": args.split,
        "scope": "single_layout_pipeline_smoke" if smoke else "fixed_layout_split",
        "layout_count": len(selected), "feature_stages": sorted(stages),
        "delay_unit": "ns", "mae_ps_definition": "1000 * mae_ns", "columns": list(CHANNELS),
        "average_definition": "micro pools valid scalar labels, macro equally weights layouts with defined metric",
        "r2_definition": "1 - SSE/SST with truth as reference; null if fewer than two labels or constant truth",
        "top1_definition": "Per layout and scope, ceil(eligible arcs / 100) ranked by mean across valid columns, ties by ascending original arc index; micro sums hits and k",
        "hard_subsets": {"train_quantiles_inclusive": thresholds},
        "context": context.report() if context else None,
        "export_format": args.export_format, "export_wall_seconds": export_seconds,
        "per_arc_predictions": {"npz": "prediction_index.csv", "csv_gz": arc_path.name, "none": None}[args.export_format],
        "label_mask_encoding": {"npz": "bool array in target column order",
                                "csv_gz": "Four 0/1 characters in target column order",
                                "none": None}[args.export_format],
        "delay_strata": "positive_delay has any valid positive column; all_zero has valid labels and an all-zero target vector; mask_all_zero excludes that vector from the same predictions",
        "metrics": scopes, "eval_wall_seconds": time.perf_counter() - started, **device_stats,
    }
    write_json(args.output_dir / "timing_summary.json", summary)


if __name__ == "__main__":
    main()
