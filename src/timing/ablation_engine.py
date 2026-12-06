"""Unified training & evaluation engine for Phase 3 boundary ablations.

Supports:
  1. Spatial channel stripping (`raw_place`, `cond_nogr_mask`, `place_cnn`) alongside `none`, `raw_full`, `cond_full`.
  2. Train-fitted fanout clamping (`--clamp-fanout`) and two-stage zero/positive gate (`--zero-gate`).
  3. Matched `(place, route)` early-STA `d_place` engineering baseline and `asinh` residual learning (`--residual-place-base`).
"""

import argparse
from dataclasses import dataclass, replace
import hashlib
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile
import time

import numpy as np
import torch
from torch.nn import functional as F

from .ablation_models import AblationTimingModel, ResidualTransform
from .build_manifest import write_csv
from .dataset import TargetTransform, load_layout, read_graph
from .evaluate import Metrics, export_npz, report_scopes
from .layout_cache import GraphBatch, file_identity, load_cached_layout
from .routing_context import (
    ArcSpatialSampler, CONGESTION_DROP, ConditionerExtractor, GridFrame, POOL_FEATURES,
    congestion_input,
)
from .runtime import read_manifest, select_rows, setup, sha256, write_json
from .stages import match_stages


def zero_gr_egr(raw: torch.Tensor) -> torch.Tensor:
    """Zero out the final 4 global/early-routing channels (GR_util_H/V, eGR_overflow_H/V)."""
    masked = raw.clone()
    masked[:, -4:] = 0.0
    return masked


def select_place_channels(raw: torch.Tensor, node: str) -> torch.Tensor:
    """Slice strict placement-only channels from congestion_input output."""
    if node == "n14":
        return raw[:, :7].contiguous()
    if node == "n28":
        return raw[:, :6].contiguous()
    raise ValueError(f"Unknown node={node!r}")


@dataclass
class ResidualLayout:
    sample_id: str
    graph: GraphBatch
    base_labels: torch.Tensor
    metadata: dict
    context_frame: GridFrame | None

    @property
    def labels_ns(self):
        return self.graph.labels

    @property
    def arc_features(self):
        return self.graph.arcs

    @property
    def label_mask(self):
        return self.graph.mask

    @property
    def edge_index(self):
        return self.graph.edge_index


def load_place_route_layout(row: dict, zero_policy: str, missing_positions: str, cache_dir: Path | None) -> ResidualLayout:
    """Load place-stage graph + place d_base + route y_true aligned on the matched directed arc intersection."""
    paths = {
        "place_nodes": row["timing_place_nodes_path"],
        "place_net_edges": row["timing_place_net_edges_path"],
        "route_nodes": row["timing_route_nodes_path"],
        "route_net_edges": row["timing_route_net_edges_path"],
        "pin_positions": row["timing_pin_positions_path"],
    }
    sig = None
    cpath = None
    if cache_dir is not None:
        sig = {"schema": "res_pr_v1", "source": {k: file_identity(v) for k, v in paths.items()},
               "row_id": row["sample_id"], "zero_policy": zero_policy, "missing_positions": missing_positions}
        key = hashlib.sha256(json.dumps(sig, sort_keys=True).encode()).hexdigest()
        cpath = cache_dir / f"{key}.pt"
        if cpath.is_file():
            entry = torch.load(cpath, map_location="cpu", weights_only=True, mmap=True)
            if entry["sig"] == sig:
                g = entry["graph"]
                gb = GraphBatch(g["nodes"], g["edge_index"], g["arcs"], g["labels"], g["mask"], g["context_xy"])
                frame = GridFrame(**entry["metadata"]["context_grid"]) if "context_grid" in entry["metadata"] else None
                return ResidualLayout(row["sample_id"], gb, entry["base_labels"], entry["metadata"], frame)

    lay = load_layout(row, zero_policy=zero_policy, missing_positions=missing_positions,
                      graph_stage="place", label_stage="route", lean=True)
    pn, pe, pl = read_graph(paths["place_nodes"], paths["place_net_edges"], row["sample_id"], lean=True)
    rn, re, _ = read_graph(paths["route_nodes"], paths["route_net_edges"], row["sample_id"], lean=True)
    p_idx, _ = match_stages(pn, pe, rn, re, row["sample_id"])
    base_arr = np.full((len(lay.labels_ns), 4), np.nan, dtype=np.float32)
    base_arr[p_idx] = pl[p_idx]
    base_t = torch.from_numpy(base_arr)
    mask = lay.label_mask & torch.isfinite(base_t)
    gb = lay.batch(np.arange(len(lay.labels_ns)), "cpu", with_context=lay.context_frame is not None)
    gb = GraphBatch(gb.nodes, gb.edge_index, gb.arcs, gb.labels, mask, gb.context_xy)
    if cache_dir is not None and cpath is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        entry = {
            "sig": sig,
            "graph": {
                "nodes": gb.nodes, "edge_index": gb.edge_index, "arcs": gb.arcs,
                "labels": gb.labels, "mask": gb.mask, "context_xy": gb.context_xy,
            },
            "base_labels": base_t,
            "metadata": lay.metadata,
        }
        with NamedTemporaryFile(dir=cache_dir, suffix=".pt", delete=False) as fh:
            tmp = Path(fh.name)
        try:
            torch.save(entry, tmp)
            tmp.replace(cpath)
        finally:
            tmp.unlink(missing_ok=True)
    return ResidualLayout(row["sample_id"], gb, base_t, lay.metadata, lay.context_frame)


class AblationContextManager:
    """Provides spatial feature maps per layout for any spatial mode cleanly."""

    def __init__(self, mode: str, node: str, cond_ckpt: Path | None, cond_cache_dir: Path | None,
                 device: torch.device, keep_in_memory: bool = False):
        self.mode = mode
        self.node = node
        self.device = device
        self.drop_channels = CONGESTION_DROP[node]
        self.raw_full_ch = 11 - len(self.drop_channels)
        self.place_ch = 7 if node == "n14" else 6
        self.cond_cache_dir = cond_cache_dir
        self.keep_in_memory = keep_in_memory and (mode != "place_cnn")
        self.mem_cache = {}
        self.extractor = None
        self.ckpt_sha = None
        if mode in ("cond_full", "cond_nogr_mask"):
            if cond_ckpt is None:
                raise ValueError(f"--context-checkpoint required for spatial mode {mode}")
            self.ckpt_sha = sha256(cond_ckpt)
            self.extractor = ConditionerExtractor(cond_ckpt, node, device, live=False)

        if mode == "none":
            self.scale_dims = []
        elif mode == "raw_full":
            self.scale_dims = [("raw", POOL_FEATURES * self.raw_full_ch)]
        elif mode == "raw_place":
            self.scale_dims = [("raw", POOL_FEATURES * self.place_ch)]
        elif mode == "cond_full":
            self.scale_dims = [("raw", POOL_FEATURES * self.raw_full_ch), ("c64", POOL_FEATURES * 128)]
        elif mode in ("cond_nogr_mask", "place_cnn"):
            self.scale_dims = [("raw", POOL_FEATURES * self.place_ch), ("c64", POOL_FEATURES * 128)]
        else:
            raise ValueError(f"Unsupported spatial mode {mode!r}")
        self.dim = sum(d for _, d in self.scale_dims)

    def _load_full_c64_from_cache(self, row: dict) -> torch.Tensor | None:
        if self.cond_cache_dir is None:
            return None
        key = (row["sample_id"], self.ckpt_sha[:16], f"{self.node}-cong-latentdataset-fp32-keep-order-v1")
        filename = hashlib.sha256(json.dumps(key).encode()).hexdigest() + ".pt"
        cpath = self.cond_cache_dir / filename
        if not cpath.is_file():
            return None
        entry = torch.load(cpath, map_location="cpu", weights_only=True)
        if entry["metadata"]["key"] != list(key) or entry["metadata"]["checkpoint_sha256"] != self.ckpt_sha:
            return None
        return entry["maps"]["c64"].to(self.device)

    def prepare(self, row: dict, frame: GridFrame, spatial_encoder=None, training: bool = False) -> ArcSpatialSampler | None:
        if self.mode == "none":
            return None
        sid = row["sample_id"]
        if self.keep_in_memory and sid in self.mem_cache:
            return ArcSpatialSampler(self.mem_cache[sid], frame, points=7)

        rpath = Path(row["routing_feature_path"])
        if self.mode == "cond_full":
            c64 = self._load_full_c64_from_cache(row)
            raw_full = congestion_input(rpath, self.drop_channels).to(self.device)
            if c64 is None:
                with torch.no_grad():
                    c64 = self.extractor.extract(raw_full)["c64"]
            chosen = {"raw": raw_full, "c64": c64}
        elif self.mode == "raw_full":
            chosen = {"raw": congestion_input(rpath, self.drop_channels).to(self.device)}
        elif self.mode == "raw_place":
            raw_full = congestion_input(rpath, self.drop_channels).to(self.device)
            chosen = {"raw": select_place_channels(raw_full, self.node)}
        elif self.mode == "cond_nogr_mask":
            raw_full = congestion_input(rpath, self.drop_channels).to(self.device)
            masked = zero_gr_egr(raw_full)
            with torch.no_grad():
                c64 = self.extractor.extract(masked)["c64"]
            chosen = {"raw": select_place_channels(raw_full, self.node), "c64": c64}
        elif self.mode == "place_cnn":
            raw_full = congestion_input(rpath, self.drop_channels).to(self.device)
            raw_place = select_place_channels(raw_full, self.node)
            with torch.set_grad_enabled(training):
                c64 = spatial_encoder(raw_place)
            chosen = {"raw": raw_place, "c64": c64}
        else:
            raise ValueError(self.mode)

        if self.keep_in_memory:
            self.mem_cache[sid] = chosen
        return ArcSpatialSampler(chosen, frame, points=7)


def _apply_zero_mask_in_memory(lay, zero_policy: str):
    if zero_policy != "mask_all_zero":
        return lay
    # Apply mask_all_zero in-memory so we reuse existing "keep" layout caches without duplicating 160 GiB.
    az = (lay.labels_ns == 0).all(dim=1)
    if az.any():
        mask = lay.graph.mask.clone()
        mask[az] = False
        gb = GraphBatch(lay.graph.nodes, lay.graph.edge_index, lay.graph.arcs,
                        lay.graph.labels, mask, lay.graph.context_xy)
        if isinstance(lay, ResidualLayout):
            return ResidualLayout(lay.sample_id, gb, lay.base_labels, lay.metadata, lay.context_frame)
        from dataclasses import replace as dc_replace
        return dc_replace(lay, graph=gb)
    return lay


def iter_layouts(rows, args, apply_zero_policy: bool = True):
    zp = args.zero_policy if apply_zero_policy else "keep"
    for row in rows:
        if args.residual_place_base or args.sta_place_baseline or (args.graph_stage == "place" and args.label_stage == "route" and args.residual_cache_dir is not None):
            lay = load_place_route_layout(row, "keep", args.missing_positions, args.residual_cache_dir)
        else:
            lay = load_cached_layout(row, "keep", args.missing_positions,
                                     args.graph_stage, args.label_stage, args.layout_cache_dir)
        yield row, _apply_zero_mask_in_memory(lay, zp)


def fit_ablation_preprocessing(rows, args):
    max_fanout = 0
    max_abs_dx = max_abs_dy = max_manh = max_euc = max_hpwl = 0.0
    distances, fanouts = [], []
    pos_vals, res_vals = [], []
    rng = np.random.default_rng(args.seed + 7919)

    for _, lay in iter_layouts(rows, args):
        mask = lay.label_mask.numpy()
        arcs = lay.arc_features.numpy()
        valid_rows = mask.any(1)
        if not valid_rows.any():
            continue
        max_fanout = max(max_fanout, int(arcs[:, 6].max()))
        max_abs_dx = max(max_abs_dx, float(arcs[:, 2].max()))
        max_abs_dy = max(max_abs_dy, float(arcs[:, 3].max()))
        max_manh = max(max_manh, float(arcs[:, 4].max()))
        max_euc = max(max_euc, float(arcs[:, 5].max()))
        max_hpwl = max(max_hpwl, float(arcs[:, 8].max()))
        d_arr = arcs[valid_rows, 4].astype(np.float32)
        f_arr = arcs[valid_rows, 6].astype(np.float32)
        if len(rows) > 400 and len(d_arr) > 2000:
            pick = rng.choice(len(d_arr), size=2000, replace=False)
            distances.append(d_arr[pick])
            fanouts.append(f_arr[pick])
        else:
            distances.append(d_arr)
            fanouts.append(f_arr)

        y = lay.labels_ns.numpy()[mask]
        if args.residual_place_base:
            b = lay.base_labels.numpy()[mask]
            adiff = np.abs(y - b)
            if len(rows) > 400 and len(adiff) > 4000:
                adiff = adiff[rng.choice(len(adiff), size=4000, replace=False)]
            res_vals.append(adiff.astype(np.float32))
        elif args.target_transform == "log1p":
            ypos = y[y > 0]
            if len(rows) > 400 and len(ypos) > 4000:
                ypos = ypos[rng.choice(len(ypos), size=4000, replace=False)]
            pos_vals.append(ypos.astype(np.float32))

    thresholds = {
        "quantile": args.hard_quantile,
        "long_wire_um": float(np.quantile(np.concatenate(distances), args.hard_quantile)),
        "high_fanout": float(np.quantile(np.concatenate(fanouts), args.hard_quantile)),
        "train_max_fanout": int(max_fanout),
        "train_geom_bounds": {
            "max_abs_dx": max_abs_dx,
            "max_abs_dy": max_abs_dy,
            "max_manhattan_um": max_manh,
            "max_euclidean_um": max_euc,
            "max_hpwl_um": max_hpwl,
        },
    }
    if args.residual_place_base:
        adiffs = np.concatenate(res_vals)
        scale_res = max(float(np.percentile(adiffs, 75)), 1e-4)
        transform_meta = {"kind": "residual_asinh", "scale_ns": scale_res}
    else:
        scale_ns = float(np.median(np.concatenate(pos_vals))) if args.target_transform == "log1p" else 1.0
        transform_meta = {"kind": args.target_transform, "scale_ns": scale_ns}
    return transform_meta, thresholds


def build_transform(transform_meta: dict):
    if transform_meta["kind"] == "residual_asinh":
        return ResidualTransform(scale_ns=transform_meta["scale_ns"])
    return TargetTransform(transform_meta["kind"], transform_meta["scale_ns"])


def run_layout_ablation(model: AblationTimingModel, batch: GraphBatch, base_labels: torch.Tensor | None,
                        transform, args, optimizer=None, sampler: ArcSpatialSampler | None = None):
    count = int(batch.mask.sum())
    if count == 0:
        return 0.0, 0
    is_pos_arc = (batch.labels > 0).any(dim=1)
    arc_valid = batch.mask.any(dim=1)
    arc_count = int(arc_valid.sum())
    pos_count = int((batch.mask & is_pos_arc[:, None]).sum())
    loss_fn = F.huber_loss if args.loss == "huber" else F.l1_loss
    training = optimizer is not None
    if training:
        optimizer.zero_grad(set_to_none=True)

    with torch.set_grad_enabled(training):
        states = model.encode(batch.nodes, batch.edge_index, batch.arcs)
        encoder_grad = training and states.requires_grad
        decoder_states = states.detach().requires_grad_() if encoder_grad else states

        live_maps = {k: v for k, v in sampler.maps.items() if v.requires_grad} if (training and sampler is not None) else {}
        if live_maps:
            leaf_maps = {k: v.detach().requires_grad_() for k, v in live_maps.items()}
            sampler_use = replace(sampler, maps={**sampler.maps, **leaf_maps})
        else:
            sampler_use = sampler

        total_metric_loss = 0.0
        for start in range(0, len(batch.arcs), args.batch_edges):
            sec = slice(start, start + args.batch_edges)
            mask = batch.mask[sec]
            if not mask.any():
                continue
            edges = batch.edge_index[:, sec]
            ctx = sampler_use.sample(batch.context_xy[edges[0]], batch.context_xy[edges[1]], requires_grad=bool(live_maps)) if sampler_use is not None else None
            delay_out, gate_logit = model.decode(decoder_states, edges, batch.arcs[sec], ctx)

            if args.residual_place_base:
                bsec = base_labels[sec]
                truth_z = transform.forward(batch.labels[sec][mask], bsec[mask])
                loss_chunk = loss_fn(delay_out[mask], truth_z, reduction="sum")
                metric_add = float(loss_chunk.detach())
                step_loss = loss_chunk / count
            elif args.zero_gate:
                m_arc = mask.any(dim=1)
                is_pos_sec = is_pos_arc[sec]
                pos_m = mask & is_pos_sec[:, None]
                step_loss = delay_out.new_zeros(())
                if m_arc.any():
                    g_loss = args.gate_weight * F.binary_cross_entropy_with_logits(
                        gate_logit[m_arc, 0], is_pos_sec[m_arc].float(), reduction="sum"
                    ) / arc_count
                    step_loss = step_loss + g_loss
                if pos_m.any() and pos_count > 0:
                    d_loss = loss_fn(delay_out[pos_m], transform.forward(batch.labels[sec][pos_m]), reduction="sum") / pos_count
                    step_loss = step_loss + d_loss
                with torch.no_grad():
                    p_pos = torch.sigmoid(gate_logit)
                    pred_ns = p_pos * transform.inverse(delay_out).clamp_min(0.0)
                    metric_add = float(loss_fn(transform.forward(pred_ns[mask]), transform.forward(batch.labels[sec][mask]), reduction="sum"))
            else:
                truth_z = transform.forward(batch.labels[sec][mask])
                loss_chunk = loss_fn(delay_out[mask], truth_z, reduction="sum")
                metric_add = float(loss_chunk.detach())
                step_loss = loss_chunk / count

            total_metric_loss += metric_add
            if training:
                step_loss.backward()

        if training:
            if encoder_grad:
                states.backward(decoder_states.grad)
            if live_maps:
                map_grads = [leaf_maps[k].grad for k in live_maps]
                torch.autograd.backward(list(live_maps.values()), map_grads)
            params = [p for g in optimizer.param_groups for p in g["params"] if p.grad is not None]
            if not params or not torch.stack([torch.isfinite(p.grad).all() for p in params]).all():
                raise FloatingPointError("Missing or nonfinite gradients")
            if live_maps or args.zero_gate:
                torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            optimizer.step()
    return total_metric_loss, count


@torch.inference_mode()
def predict_layout_ns(model: AblationTimingModel | None, lay, base_labels: torch.Tensor | None,
                      transform, sampler: ArcSpatialSampler | None, args, device: torch.device) -> np.ndarray:
    if args.sta_place_baseline:
        return base_labels.numpy().astype(np.float64)
    batch = lay.batch(np.arange(len(lay.labels_ns)), device, with_context=sampler is not None) if hasattr(lay, "batch") else GraphBatch(
        lay.graph.nodes.to(device), lay.graph.edge_index.to(device), lay.graph.arcs.to(device),
        lay.graph.labels.to(device), lay.graph.mask.to(device),
        lay.graph.context_xy.to(device) if sampler is not None else None,
    )
    bl_dev = base_labels.to(device) if (args.residual_place_base and base_labels is not None) else None
    states = model.encode(batch.nodes, batch.edge_index, batch.arcs)
    parts = []
    for start in range(0, len(batch.arcs), args.batch_edges):
        sec = slice(start, start + args.batch_edges)
        edges = batch.edge_index[:, sec]
        ctx = sampler.sample(batch.context_xy[edges[0]], batch.context_xy[edges[1]]) if sampler is not None else None
        delay_out, gate_logit = model.decode(states, edges, batch.arcs[sec], ctx)
        if args.residual_place_base:
            pred_ns = transform.inverse(delay_out, bl_dev[sec])
        elif args.zero_gate:
            pred_ns = torch.sigmoid(gate_logit) * transform.inverse(delay_out).clamp_min(0.0)
        else:
            pred_ns = transform.inverse(delay_out)
        parts.append(pred_ns.cpu().numpy().astype(np.float64))
    return np.concatenate(parts, axis=0)


def run_eval_split(rows, model, ctx_mgr, transform_meta, thresholds, args, device, out_dir: Path):
    transform = build_transform(transform_meta)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.export_format == "npz":
        (out_dir / "predictions").mkdir(exist_ok=True)
    evaluators = {}
    layouts_csv = []
    pred_index = []
    t0 = time.perf_counter()

    # Evaluate on unmasked labels so overall, positive_delay, all_zero, AND mask_all_zero scopes are all computed.
    for i, (row, lay) in enumerate(iter_layouts(rows, args, apply_zero_policy=False)):
        with torch.no_grad():
            sampler = ctx_mgr.prepare(row, lay.context_frame, getattr(model, "spatial_encoder", None), training=False) if ctx_mgr else None
        base_labels = getattr(lay, "base_labels", None)
        pred_ns = predict_layout_ns(model, lay, base_labels, transform, sampler, args, device)
        if not np.isfinite(pred_ns[lay.label_mask.numpy()]).all():
            raise FloatingPointError(f"{lay.sample_id}: nonfinite valid predictions")
        truth = lay.labels_ns.numpy().astype(np.float64)
        mask = lay.label_mask.numpy()
        arcs = lay.arc_features.numpy()
        indices = np.arange(len(arcs), dtype=np.int64)
        if args.export_format == "npz":
            fname = f"{i:04d}.npz"
            export_npz(out_dir / "predictions" / fname, lay.sample_id, indices,
                       lay.edge_index.numpy(), arcs, truth, pred_ns, mask)
            pred_index.append({"sample_id": lay.sample_id, "file": f"predictions/{fname}", "arcs": len(indices)})

        for scope, sel_rows, cols in report_scopes(arcs, thresholds, truth, mask):
            vals = (truth[sel_rows, cols], pred_ns[sel_rows, cols], mask[sel_rows, cols], indices[sel_rows])
            loc = Metrics()
            loc.add(*vals)
            evaluators.setdefault(scope, Metrics()).merge(loc)
            layouts_csv.append({
                "sample_id": lay.sample_id, "scope": scope,
                "eligible_arcs": int(vals[2].any(1).sum()), **loc.values()
            })

    if pred_index:
        write_csv(out_dir / "prediction_index.csv", pred_index[0].keys(), pred_index)
    write_csv(out_dir / "per_layout_metrics.csv", layouts_csv[0].keys(), layouts_csv)
    scopes = {}
    for scope, ev in evaluators.items():
        same = [r for r in layouts_csv if r["scope"] == scope]
        macro = {}
        for k in ("mae_ns", "mae_ps", "rmse_ns", "rmse_ps", "r2", "top1_recall"):
            xs = [r[k] for r in same if r[k] is not None]
            macro[k] = float(np.mean(xs)) if xs else None
        scopes[scope] = {"micro": ev.values(), "macro_per_layout": macro}

    summary = {
        "split": rows[0]["split"], "layout_count": len(rows),
        "backbone": args.backbone, "spatial_mode": args.spatial_mode,
        "clamp_fanout": args.clamp_fanout, "zero_gate": args.zero_gate,
        "zero_policy": args.zero_policy, "residual_place_base": args.residual_place_base,
        "sta_place_baseline": args.sta_place_baseline,
        "seed": args.seed, "target_transform": transform_meta, "thresholds": thresholds,
        "metrics": scopes, "eval_wall_seconds": time.perf_counter() - t0,
    }
    write_json(out_dir / "timing_summary.json", summary)
    return summary


def train_and_eval(args):
    need_warn_only = (args.spatial_mode == "place_cnn")
    device = setup(args.seed, args.device, warn_only=need_warn_only)
    tr_rows = select_rows(read_manifest(args.manifest), "train")
    va_rows = select_rows(read_manifest(args.manifest), "val")
    node = tr_rows[0]["node"].lower()

    t_start = time.perf_counter()
    if args.sta_place_baseline:
        transform_meta, thresholds = fit_ablation_preprocessing(tr_rows, args)
        for em in args.eval_manifest:
            erows = [r for r in read_manifest(em) if r["split"] in ("val", "test")]
            ename = Path(em).stem.replace("_manifest", "")
            ev_dir = args.output_dir / "eval" / ename
            if (ev_dir / "timing_summary.json").is_file():
                continue
            run_eval_split(erows, None, None, transform_meta, thresholds, args, device, ev_dir)
        return

    args.output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = args.output_dir / "checkpoint.pt"
    if ckpt_path.is_file() and (args.output_dir / "run_metadata.json").is_file():
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        transform_meta = ckpt["target_transform"]
        thresholds = ckpt["thresholds"]
        model_kwargs = ckpt["model_kwargs"]
        ctx_mgr = AblationContextManager(args.spatial_mode, node, args.context_checkpoint,
                                         args.context_cache_dir, device, args.cache_context_in_memory)
        model = AblationTimingModel(**model_kwargs).to(device)
        model.load_state_dict(ckpt["state_dict"])
    else:
        transform_meta, thresholds = fit_ablation_preprocessing(tr_rows, args)
        transform = build_transform(transform_meta)
        ctx_mgr = AblationContextManager(args.spatial_mode, node, args.context_checkpoint,
                                         args.context_cache_dir, device, args.cache_context_in_memory)
        proj_dim = 64 if args.spatial_mode in ("cond_full", "cond_nogr_mask", "place_cnn") else 0
        place_in_ch = (7 if node == "n14" else 6) if args.spatial_mode == "place_cnn" else 0
        max_fo = thresholds["train_max_fanout"] if args.clamp_fanout else None
        geom_bounds = thresholds["train_geom_bounds"] if args.clamp_geom else None
        model_kwargs = dict(
            backbone_name=args.backbone, width=args.width, layers=args.layers,
            context_dim=ctx_mgr.dim, context_proj_dim=proj_dim,
            context_scale_dims=ctx_mgr.scale_dims if proj_dim > 0 else None,
            max_fanout=max_fo, geom_bounds=geom_bounds, zero_gate=args.zero_gate,
            place_cnn_in_ch=place_in_ch, place_cnn_out_ch=128,
        )
        model = AblationTimingModel(**model_kwargs).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

        tr_cached = list(iter_layouts(tr_rows, args)) if args.cache_layouts else None
        va_cached = list(iter_layouts(va_rows, args)) if args.cache_layouts else None

        best_val = math.inf
        best_epoch = 0
        history = []
        rng = np.random.default_rng(args.seed)

        for epoch in range(1, args.epochs + 1):
            t_ep = time.monotonic()
            order = rng.permutation(len(tr_rows))
            model.train(True)
            tr_loss, tr_cnt = 0.0, 0
            stream = ([tr_cached[i] for i in order] if tr_cached is not None else iter_layouts([tr_rows[i] for i in order], args))
            for row, lay in stream:
                sampler = ctx_mgr.prepare(row, lay.context_frame, getattr(model, "spatial_encoder", None), training=True)
                base_t = getattr(lay, "base_labels", None)
                base_dev = base_t.to(device) if base_t is not None else None
                batch = lay.batch(np.arange(len(lay.labels_ns)), device, with_context=sampler is not None) if hasattr(lay, "batch") else GraphBatch(
                    lay.graph.nodes.to(device), lay.graph.edge_index.to(device), lay.graph.arcs.to(device),
                    lay.graph.labels.to(device), lay.graph.mask.to(device),
                    lay.graph.context_xy.to(device) if sampler is not None else None,
                )
                v, c = run_layout_ablation(model, batch, base_dev, transform, args, optimizer, sampler)
                tr_loss += v
                tr_cnt += c

            model.train(False)
            va_loss, va_cnt = 0.0, 0
            vstream = va_cached if va_cached is not None else iter_layouts(va_rows, args)
            with torch.no_grad():
                for row, lay in vstream:
                    sampler = ctx_mgr.prepare(row, lay.context_frame, getattr(model, "spatial_encoder", None), training=False)
                    base_t = getattr(lay, "base_labels", None)
                    base_dev = base_t.to(device) if base_t is not None else None
                    batch = lay.batch(np.arange(len(lay.labels_ns)), device, with_context=sampler is not None) if hasattr(lay, "batch") else GraphBatch(
                        lay.graph.nodes.to(device), lay.graph.edge_index.to(device), lay.graph.arcs.to(device),
                        lay.graph.labels.to(device), lay.graph.mask.to(device),
                        lay.graph.context_xy.to(device) if sampler is not None else None,
                    )
                    v, c = run_layout_ablation(model, batch, base_dev, transform, args, None, sampler)
                    va_loss += v
                    va_cnt += c

            tr_avg = tr_loss / tr_cnt
            va_avg = va_loss / va_cnt
            history.append({"epoch": epoch, "train_loss": tr_avg, "val_loss": va_avg, "epoch_sec": time.monotonic() - t_ep})
            if va_avg < best_val:
                best_val = va_avg
                best_epoch = epoch
                torch.save({
                    "model_kwargs": model_kwargs, "state_dict": model.state_dict(),
                    "target_transform": transform_meta, "thresholds": thresholds,
                    "epoch": epoch, "seed": args.seed, "zero_policy": args.zero_policy,
                    "graph_stage": args.graph_stage, "label_stage": args.label_stage,
                    "spatial_mode": args.spatial_mode, "clamp_fanout": args.clamp_fanout,
                    "zero_gate": args.zero_gate, "residual_place_base": args.residual_place_base,
                }, ckpt_path)
            print(f"epoch={epoch:02d} train={tr_avg:.6f} val={va_avg:.6f} ({time.monotonic()-t_ep:.1f}s)", flush=True)

        write_csv(args.output_dir / "loss_history.csv", history[0].keys(), history)
        write_json(args.output_dir / "run_metadata.json", {
            "seed": args.seed, "backbone": args.backbone, "spatial_mode": args.spatial_mode,
            "clamp_fanout": args.clamp_fanout, "zero_gate": args.zero_gate, "zero_policy": args.zero_policy,
            "residual_place_base": args.residual_place_base, "best_epoch": best_epoch, "best_val_loss": best_val,
            "model_kwargs": model_kwargs, "target_transform": transform_meta, "thresholds": thresholds,
            "model_parameters": sum(p.numel() for p in model.parameters()),
            "train_layouts": len(tr_rows), "val_layouts": len(va_rows),
            "wall_seconds": time.perf_counter() - t_start,
        })
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        model.load_state_dict(ckpt["state_dict"])

    model.eval()
    for em in args.eval_manifest:
        erows = [r for r in read_manifest(em) if r["split"] in ("val", "test")]
        ename = Path(em).stem.replace("_manifest", "")
        ev_dir = args.output_dir / "eval" / ename
        if (ev_dir / "timing_summary.json").is_file():
            print(f"[SKIP EVAL] {ev_dir}", flush=True)
            continue
        run_eval_split(erows, model, ctx_mgr, transform_meta, thresholds, args, device, ev_dir)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=Path, action="append", required=True)
    p.add_argument("--eval-manifest", type=Path, action="append", default=[])
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--backbone", choices=("geometry_mlp", "graph_only", "raw_raster", "conditioner"), required=True)
    p.add_argument("--spatial-mode", choices=("none", "raw_full", "raw_place", "cond_full", "cond_nogr_mask", "place_cnn"), default="none")
    p.add_argument("--context-checkpoint", type=Path, default=None)
    p.add_argument("--context-cache-dir", type=Path, default=None)
    p.add_argument("--layout-cache-dir", type=Path, default=None)
    p.add_argument("--residual-cache-dir", type=Path, default=None)
    p.add_argument("--cache-layouts", action="store_true")
    p.add_argument("--cache-context-in-memory", action="store_true")
    p.add_argument("--clamp-fanout", action="store_true")
    p.add_argument("--clamp-geom", action="store_true")
    p.add_argument("--zero-gate", action="store_true")
    p.add_argument("--gate-weight", type=float, default=0.25)
    p.add_argument("--residual-place-base", action="store_true")
    p.add_argument("--sta-place-baseline", action="store_true")
    p.add_argument("--target-transform", choices=("raw", "log1p"), default="log1p")
    p.add_argument("--zero-policy", choices=("keep", "mask_all_zero"), default="keep")
    p.add_argument("--missing-positions", choices=("error", "mask"), default="mask")
    p.add_argument("--graph-stage", default=None)
    p.add_argument("--label-stage", default=None)
    p.add_argument("--loss", choices=("huber", "l1"), default="huber")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--batch-edges", type=int, default=32768)
    p.add_argument("--hard-quantile", type=float, default=0.9)
    p.add_argument("--export-format", choices=("none", "npz"), default="none")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    if args.residual_place_base or args.sta_place_baseline:
        args.graph_stage = "place"
        args.label_stage = "route"
    train_and_eval(args)


if __name__ == "__main__":
    main()
