"""Milestone 3 (Step A1 + Unified Path Calibration): Hop-stratified Path-level & Edge-level Split Conformal CQR."""

from __future__ import annotations

import argparse
from pathlib import Path
import json
import math
import time

import numpy as np
import torch

from .ablation_models import ResidualTransform
from .dataset import TargetTransform
from .hetero_dag_model import load_or_build_topology
from .layout_cache import load_cached_layout
from .phase4_uncertainty import (
    QuantileGraphTimingNet,
    Z_80,
    extract_top_paths_from_layout,
    predict_quantiles_z,
)
from .routing_context import POOL_FEATURES
from .runtime import read_manifest, select_rows, setup, sha256, write_json
from .unified_timing import (
    UnifiedContextManager,
    UnifiedTimingModel,
    compute_net_bbox,
    create_unified_model,
    layout_d_base,
    sample_arc_spatial_tokens,
)

HOP_BUCKETS = (("3-6", 3, 6), ("7-12", 7, 12), ("13+", 13, 999))


def bucket_for_hops(h: int) -> str:
    for name, lo, hi in HOP_BUCKETS:
        if lo <= h <= hi:
            return name
    return "13+"


def _path_mc_interval(
    q10_e_z: np.ndarray,
    q50_e_z: np.ndarray,
    q90_e_z: np.ndarray,
    inv_fn,
    rng: np.random.Generator,
    rho: float = 0.05,
    n_mc: int = 512,
) -> tuple[float, float, float, float]:
    """Return (mc_p10_ps, mc_p50_ps, mc_p90_ps, linear_sum_width_ps) along a path."""
    sig_lo = np.maximum((q50_e_z - q10_e_z) / Z_80, 1e-4)
    sig_hi = np.maximum((q90_e_z - q50_e_z) / Z_80, 1e-4)
    z_lat = rng.standard_normal((n_mc, 1))
    u_corr = math.sqrt(rho) * z_lat + math.sqrt(1.0 - rho) * rng.standard_normal((n_mc, len(q50_e_z)))
    z_draw = q50_e_z[None, :] + np.where(u_corr >= 0, u_corr * sig_hi[None, :], u_corr * sig_lo[None, :])
    d_draw = inv_fn(z_draw)
    p_sums = d_draw.sum(axis=1) * 1000.0
    mc_p10, mc_p50, mc_p90 = np.quantile(p_sums, [0.1, 0.5, 0.9])
    # Deterministic linear sum bounds in ns->ps provide robust scale-aware denominator
    lin_lo = inv_fn(q10_e_z).sum() * 1000.0
    lin_hi = inv_fn(q90_e_z).sum() * 1000.0
    w_scale = max(float(mc_p90 - mc_p10), float(lin_hi - lin_lo) * 0.35, 10.0)
    return float(mc_p10), float(mc_p50), float(mc_p90), w_scale


@torch.inference_mode()
def predict_unified_quantiles(
    model: UnifiedTimingModel,
    lay,
    topo,
    row: dict,
    fit_meta: dict,
    ctx_mgr: UnifiedContextManager,
    device: torch.device,
    batch_edges: int = 32768,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (qz [E,4,3], d_base_ns [E,4])."""
    scale_res = float(fit_meta["scale_res"])
    d_base_np = layout_d_base(lay, topo, fit_meta)
    d_base_t = torch.from_numpy(d_base_np).to(device)
    base_z = torch.asinh(d_base_t / scale_res)
    batch = lay.batch(np.arange(len(lay.labels_ns)), device, with_context=(ctx_mgr.spatial_mode != "none"))
    td = topo.to(device)
    smaps = ctx_mgr.prepare(row, place_cnn=model.place_cnn, training=False)
    net_bbox = compute_net_bbox(batch.context_xy, batch.edge_index) if smaps else None
    states = model.encode(batch.nodes, batch.edge_index, batch.arcs, td)
    parts = []
    for start in range(0, len(batch.arcs), batch_edges):
        sec = slice(start, start + batch_edges)
        e_sec = batch.edge_index[:, sec]
        toks = (
            sample_arc_spatial_tokens(
                smaps, lay.context_frame, batch.context_xy[e_sec[0]], batch.context_xy[e_sec[1]],
                net_bbox[e_sec[0]], requires_grad=False,
            )
            if smaps else {}
        )
        parts.append(model.decode(states, e_sec, batch.arcs[sec], toks, base_z[sec]).cpu().numpy())
    return np.concatenate(parts, axis=0), d_base_np


def collect_edge_and_path_records(
    rows: list[dict],
    predict_fn,
    layout_cache_dir: Path,
    max_paths_per_layout: int = 120,
    max_path_layouts: int = 48,
    seed: int = 42,
    rho_fallback: float = 0.05,
):
    """Collect edge CQR scores/variances and extracted real path tuples across layouts."""
    rng = np.random.default_rng(seed)
    edge_scores_all, edge_scores_pos = [], []
    layout_means, var_between = [], []
    path_records = []

    for li, row in enumerate(rows):
        lay = load_cached_layout(row, "keep", "mask", "route", "route", layout_cache_dir)
        qz, y_z, q_raw_ns, inv_edge_fn = predict_fn(row, lay)
        mask = lay.label_mask.numpy()
        y_ns = lay.labels_ns.numpy().astype(np.float64)

        s_all = np.maximum(qz[..., 0][mask] - y_z[mask], y_z[mask] - qz[..., 2][mask])
        if len(s_all) > 20000:
            s_all = s_all[rng.choice(len(s_all), size=20000, replace=False)]
        edge_scores_all.append(s_all)

        pos_m = mask & (y_ns > 0)
        if pos_m.any():
            s_p = np.maximum(qz[..., 0][pos_m] - y_z[pos_m], y_z[pos_m] - qz[..., 2][pos_m])
            if len(s_p) > 20000:
                s_p = s_p[rng.choice(len(s_p), size=20000, replace=False)]
            edge_scores_pos.append(s_p)

            sig_lo = np.maximum((qz[..., 1] - qz[..., 0]) / Z_80, 1e-4)
            sig_hi = np.maximum((qz[..., 2] - qz[..., 1]) / Z_80, 1e-4)
            err = y_z - qz[..., 1]
            z_std = np.where(err >= 0, err / sig_hi, err / sig_lo)[pos_m]
            if len(z_std) > 100:
                z_std = np.clip(z_std, -6.0, 6.0)
                layout_means.append(float(z_std.mean()))
                var_between.append(float(z_std.var()))

        if li < max_path_layouts:
            paths = extract_top_paths_from_layout(
                row["timing_route_nodes_path"], row["timing_route_net_edges_path"],
                max_paths=max_paths_per_layout, min_hops=3,
            )
            for arc_list in paths:
                if not mask[arc_list].all():
                    continue
                a_idx = np.asarray(arc_list, dtype=np.int64)
                ch_idx = np.argmax(y_ns[a_idx], axis=1)
                true_sum_ps = float(y_ns[a_idx, ch_idx].sum()) * 1000.0
                q10_e = qz[a_idx, ch_idx, 0]
                q50_e = qz[a_idx, ch_idx, 1]
                q90_e = qz[a_idx, ch_idx, 2]
                path_records.append((
                    row["sample_id"],
                    len(a_idx),
                    true_sum_ps,
                    q10_e, q50_e, q90_e,
                    inv_edge_fn(a_idx, ch_idx),
                ))

    mean_var_within = float(np.mean(var_between)) if var_between else 1.0
    var_layout_mean = float(np.var(layout_means)) if len(layout_means) > 1 else 0.1
    rho = float(np.clip(var_layout_mean / max(mean_var_within, 1e-6), rho_fallback, 0.85))
    return edge_scores_all, edge_scores_pos, rho, path_records


def fit_split_cqr(
    edge_scores_all: list[np.ndarray],
    edge_scores_pos: list[np.ndarray],
    rho: float,
    path_records: list,
    seed: int = 42,
    alpha: float = 0.20,
) -> dict:
    """Calibrate edge Split CQR offsets + hop-bucketed scale-normalized Path Split CQR factors."""
    rng = np.random.default_rng(seed + 13)
    sa = np.concatenate(edge_scores_all)
    qa = min((1.0 - alpha) * (1.0 + 1.0 / len(sa)), 0.9999)
    delta_all = float(np.quantile(sa, qa))

    sp = np.concatenate(edge_scores_pos)
    qp = min((1.0 - alpha) * (1.0 + 1.0 / len(sp)), 0.9999)
    delta_pos = float(np.quantile(sp, qp))

    # Normalized nonconformity scores on MC path bounds per hop bucket
    bucket_scores_scale = {name: [] for name, _, _ in HOP_BUCKETS}
    bucket_scores_add = {name: [] for name, _, _ in HOP_BUCKETS}
    all_scale_scores = []

    for _, hops, true_ps, q10_e, q50_e, q90_e, inv_fn in path_records:
        mc10, mc50, mc90, w_scale = _path_mc_interval(
            q10_e - delta_pos, q50_e, q90_e + delta_pos, inv_fn, rng, rho=rho,
        )
        s_add = max(mc10 - true_ps, true_ps - mc90)
        s_scale = s_add / w_scale
        b = bucket_for_hops(hops)
        bucket_scores_add[b].append(s_add)
        bucket_scores_scale[b].append(s_scale)
        all_scale_scores.append(s_scale)

    global_q = min((1.0 - alpha) * (1.0 + 1.0 / max(len(all_scale_scores), 1)), 0.9999)
    global_alpha_scale = max(0.0, float(np.quantile(all_scale_scores, global_q))) if all_scale_scores else 0.0

    bucket_cal = {}
    for name, _, _ in HOP_BUCKETS:
        sc = bucket_scores_scale[name]
        ad = bucket_scores_add[name]
        if len(sc) >= 20:
            q_b = min((1.0 - alpha) * (1.0 + 1.0 / len(sc)), 0.9999)
            bucket_cal[name] = {
                "count": len(sc),
                "alpha_scale": max(0.0, float(np.quantile(sc, q_b))),
                "delta_add_ps": max(0.0, float(np.quantile(ad, q_b))),
            }
        else:
            bucket_cal[name] = {
                "count": len(sc),
                "alpha_scale": global_alpha_scale,
                "delta_add_ps": max(0.0, float(np.quantile(ad, min((1.0 - alpha) * (1.0 + 1.0 / max(len(ad), 1)), 0.9999)))) if ad else 0.0,
            }

    return {
        "cqr_delta_all_z": delta_all,
        "cqr_delta_pos_z": delta_pos,
        "empirical_rho_layout": rho,
        "path_global_alpha_scale": global_alpha_scale,
        "path_buckets": bucket_cal,
    }


def evaluate_path_cqr_rows(
    rows: list[dict],
    predict_fn,
    calib: dict,
    layout_cache_dir: Path,
    max_paths_per_layout: int = 120,
    max_path_layouts: int = 10,
    seed: int = 42,
) -> dict:
    """Evaluate edge 80% CI (raw & CQR) + hop-bucketed Path-level Split CQR (scale-normalized & additive)."""
    rng = np.random.default_rng(seed + 101)
    delta_all = calib["cqr_delta_all_z"]
    delta_pos = calib["cqr_delta_pos_z"]
    rho = calib["empirical_rho_layout"]

    cov_raw = cov_cal = cov_pos_raw = cov_pos_cal = tot_n = tot_pos = 0
    w_cal_sum = w_pos_cal_sum = 0.0
    top1_cal_hit = top1_tot = 0

    b_stats = {
        name: {"n": 0, "mc_hit": 0, "scale_hit": 0, "add_hit": 0, "mc_w": 0.0, "scale_w": 0.0, "add_w": 0.0}
        for name, _, _ in HOP_BUCKETS
    }
    ov_path = {"n": 0, "mc_hit": 0, "scale_hit": 0, "add_hit": 0, "mc_w": 0.0, "scale_w": 0.0, "add_w": 0.0}

    for li, row in enumerate(rows):
        lay = load_cached_layout(row, "keep", "mask", "route", "route", layout_cache_dir)
        qz, y_z, q_raw_ns, inv_edge_fn = predict_fn(row, lay)
        mask = lay.label_mask.numpy()
        y_ns = lay.labels_ns.numpy().astype(np.float64)

        # Edge-level CQR evaluation
        q10_c = inv_edge_fn(None, None)(qz[..., 0] - delta_all)
        q90_c = inv_edge_fn(None, None)(qz[..., 2] + delta_all)
        yv = y_ns[mask]
        cov_raw += int(((yv >= q_raw_ns[..., 0][mask] - 1e-7) & (yv <= q_raw_ns[..., 2][mask] + 1e-7)).sum())
        cov_cal += int(((yv >= q10_c[mask] - 1e-7) & (yv <= q90_c[mask] + 1e-7)).sum())
        w_cal_sum += float((q90_c[mask] - q10_c[mask]).sum())
        tot_n += len(yv)

        # Top-1% arc coverage
        rc = mask.sum(1)
        vr = rc > 0
        ta = np.where(mask, y_ns, 0.0).sum(1)[vr] / rc[vr]
        k = max(1, math.ceil(len(ta) / 100))
        top_idx = np.flatnonzero(vr)[np.argpartition(ta, len(ta) - k)[-k:]]
        tm = mask[top_idx]
        top1_cal_hit += int(((y_ns[top_idx][tm] >= q10_c[top_idx][tm] - 1e-7) & (y_ns[top_idx][tm] <= q90_c[top_idx][tm] + 1e-7)).sum())
        top1_tot += int(tm.sum())

        pm = mask & (y_ns > 0)
        if pm.any():
            p10_c = inv_edge_fn(None, None)(qz[..., 0] - delta_pos)[pm]
            p90_c = inv_edge_fn(None, None)(qz[..., 2] + delta_pos)[pm]
            yp = y_ns[pm]
            cov_pos_raw += int(((yp >= q_raw_ns[..., 0][pm] - 1e-7) & (yp <= q_raw_ns[..., 2][pm] + 1e-7)).sum())
            cov_pos_cal += int(((yp >= p10_c - 1e-7) & (yp <= p90_c + 1e-7)).sum())
            w_pos_cal_sum += float((p90_c - p10_c).sum())
            tot_pos += len(yp)

        if li < max_path_layouts:
            paths = extract_top_paths_from_layout(
                row["timing_route_nodes_path"], row["timing_route_net_edges_path"],
                max_paths=max_paths_per_layout, min_hops=3,
            )
            for arc_list in paths:
                if not mask[arc_list].all():
                    continue
                a_idx = np.asarray(arc_list, dtype=np.int64)
                ch_idx = np.argmax(y_ns[a_idx], axis=1)
                true_ps = float(y_ns[a_idx, ch_idx].sum()) * 1000.0
                mc10, mc50, mc90, w_scale = _path_mc_interval(
                    qz[a_idx, ch_idx, 0] - delta_pos, qz[a_idx, ch_idx, 1], qz[a_idx, ch_idx, 2] + delta_pos,
                    inv_edge_fn(a_idx, ch_idx), rng, rho=rho,
                )
                b = bucket_for_hops(len(a_idx))
                alpha_b = calib["path_buckets"][b]["alpha_scale"]
                delta_b = calib["path_buckets"][b]["delta_add_ps"]

                sc_lo = max(0.0, mc10 - alpha_b * w_scale)
                sc_hi = mc90 + alpha_b * w_scale
                ad_lo = max(0.0, mc10 - delta_b)
                ad_hi = mc90 + delta_b

                hit_mc = int((true_ps >= mc10 - 1e-4) and (true_ps <= mc90 + 1e-4))
                hit_sc = int((true_ps >= sc_lo - 1e-4) and (true_ps <= sc_hi + 1e-4))
                hit_ad = int((true_ps >= ad_lo - 1e-4) and (true_ps <= ad_hi + 1e-4))

                for dct in (b_stats[b], ov_path):
                    dct["n"] += 1
                    dct["mc_hit"] += hit_mc
                    dct["scale_hit"] += hit_sc
                    dct["add_hit"] += hit_ad
                    dct["mc_w"] += mc90 - mc10
                    dct["scale_w"] += sc_hi - sc_lo
                    dct["add_w"] += ad_hi - ad_lo

    def _fmt(d):
        n = max(d["n"], 1)
        return {
            "count": d["n"],
            "mc_uncal_cov_80": d["mc_hit"] / n,
            "mc_uncal_width_ps": d["mc_w"] / n,
            "path_scale_cqr_cov_80": d["scale_hit"] / n,
            "path_scale_cqr_width_ps": d["scale_w"] / n,
            "path_add_cqr_cov_80": d["add_hit"] / n,
            "path_add_cqr_width_ps": d["add_w"] / n,
        }

    return {
        "layouts": len(rows),
        "edge_raw_cov_80": cov_raw / max(tot_n, 1),
        "edge_cal_cov_80": cov_cal / max(tot_n, 1),
        "edge_cal_width_ps": 1000.0 * w_cal_sum / max(tot_n, 1),
        "pos_raw_cov_80": cov_pos_raw / max(tot_pos, 1),
        "pos_cal_cov_80": cov_pos_cal / max(tot_pos, 1),
        "pos_cal_width_ps": 1000.0 * w_pos_cal_sum / max(tot_pos, 1),
        "top1_cal_cov_80": top1_cal_hit / max(top1_tot, 1),
        "path_overall": _fmt(ov_path),
        "path_buckets": {k: _fmt(v) for k, v in b_stats.items()},
    }


def make_p4_predictor(ckpt_path: Path, args, device: torch.device):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    transform = TargetTransform(**ckpt["target_transform"])
    model = QuantileGraphTimingNet(**ckpt["model_kwargs"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    cond_ckpt_sha = sha256(args.context_checkpoint)
    gen_meta = None
    if args.gen_cache_dir is not None and len(ckpt["model_kwargs"]["context_scale_dims"]) == 3:
        gs = json.loads((args.gen_cache_dir / "gen_cong_summary.json").read_text())
        gen_meta = {k: gs[k] for k in ("sampler_tag", "ldm_ckpt_sha256", "vae_sha256")}

    def _pred(row, lay):
        qz = predict_quantiles_z(
            model, lay, row, cond_ckpt_sha, args.context_cache_dir, args.gen_cache_dir, gen_meta, device, args.batch_edges,
        )
        y_z = np.log1p(np.clip(lay.labels_ns.numpy(), 0.0, None) / transform.scale_ns)
        q_raw = np.clip(transform.scale_ns * np.expm1(np.clip(qz, -8.0, 12.0)), 0.0, None)

        def _inv_factory(a_idx, ch_idx):
            def _inv(z_arr):
                return np.clip(transform.scale_ns * np.expm1(np.clip(z_arr, -8.0, 12.0)), 0.0, None)
            return _inv

        return qz, y_z, q_raw, _inv_factory

    return _pred


def make_unified_predictor(ckpt_path: Path, args, device: torch.device):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    fit_meta = ckpt["fit_meta"]
    scale_res = float(fit_meta["scale_res"])
    saved_args = ckpt["args"]
    node = saved_args.get("node", "n14")
    spatial_mode = saved_args.get("spatial_mode", "cond_gen")
    ctx_mgr = UnifiedContextManager(
        spatial_mode, node, args.context_checkpoint, args.context_cache_dir,
        args.gen_cache_dir, None, device, keep_in_memory=False,
    )
    place_cnn_ch = (7 if node == "n14" else 6) if spatial_mode == "place_cnn" else None
    model_version = ckpt.get("model_version", saved_args.get("model_version", "v1"))
    model = create_unified_model(
        model_version,
        width=int(saved_args.get("width", 64)),
        layers=int(saved_args.get("layers", 2)),
        scale_channels=ctx_mgr.scale_channels,
        max_fanout=fit_meta["max_fanout"],
        geom_bounds=fit_meta["geom_bounds"],
        place_cnn_ch=place_cnn_ch,
        use_wave_sweep=not bool(saved_args.get("no_wave_sweep", False)),
        attn_dim=int(saved_args.get("attn_dim", 48)),
        use_vnode_gate=bool(saved_args.get("vnode_gate", False)),
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    def _pred(row, lay):
        topo = load_or_build_topology(row, lay, args.topo_cache_dir, stage="route")
        qz, d_base_np = predict_unified_quantiles(model, lay, topo, row, fit_meta, ctx_mgr, device, args.batch_edges)
        y_z = np.arcsinh((lay.labels_ns.numpy() - d_base_np) / scale_res)
        q_raw = np.clip(d_base_np[..., None] + scale_res * np.sinh(np.clip(qz, -9.0, 9.0)), 0.0, None)

        def _inv_factory(a_idx, ch_idx):
            if a_idx is None:
                def _inv_all(z_arr):
                    return np.clip(d_base_np + scale_res * np.sinh(np.clip(z_arr, -9.0, 9.0)), 0.0, None)
                return _inv_all
            db = d_base_np[a_idx, ch_idx][None, :]

            def _inv_path(z_arr):
                return np.clip(db + scale_res * np.sinh(np.clip(z_arr, -9.0, 9.0)), 0.0, None)

            return _inv_path

        return qz, y_z, q_raw, _inv_factory

    return _pred


def main():
    p = argparse.ArgumentParser(description="Path-level + Edge-level Split Conformal CQR Calibration & Eval")
    p.add_argument("--model-kind", choices=("p4", "unified"), required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--val-manifest", type=Path, required=True)
    p.add_argument("--eval-manifest", type=Path, action="append", required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--layout-cache-dir", type=Path, required=True)
    p.add_argument("--context-cache-dir", type=Path, required=True)
    p.add_argument("--context-checkpoint", type=Path, required=True)
    p.add_argument("--gen-cache-dir", type=Path)
    p.add_argument("--topo-cache-dir", type=Path)
    p.add_argument("--max-paths-per-layout", type=int, default=120)
    p.add_argument("--max-path-layouts-eval", type=int, default=10)
    p.add_argument("--few-shot-cal-layouts", type=int, default=3)
    p.add_argument("--batch-edges", type=int, default=32768)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    device = setup(args.seed, "cuda:0" if torch.cuda.is_available() else "cpu")
    va_rows = read_manifest(args.val_manifest)
    pred_fn = (
        make_p4_predictor(args.checkpoint, args, device)
        if args.model_kind == "p4" else make_unified_predictor(args.checkpoint, args, device)
    )

    # Strict leave-half-out within Vortex-small for unbiased Vortex-small path eval,
    # and full Vortex-small calibration for the 4 unseen test families!
    half = max(1, len(va_rows) // 2)
    cal_half_rows = va_rows[:half]
    e_all_h, e_pos_h, rho_h, p_recs_h = collect_edge_and_path_records(
        cal_half_rows, pred_fn, args.layout_cache_dir, args.max_paths_per_layout, len(cal_half_rows), args.seed,
    )
    calib_half = fit_split_cqr(e_all_h, e_pos_h, rho_h, p_recs_h, seed=args.seed)

    e_all, e_pos, rho_full, p_recs_full = collect_edge_and_path_records(
        va_rows, pred_fn, args.layout_cache_dir, args.max_paths_per_layout, len(va_rows), args.seed,
    )
    calib_full = fit_split_cqr(e_all, e_pos, rho_full, p_recs_full, seed=args.seed)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir / "calibration_paths.json", {"full_val": calib_full, "half_val_for_vortex_small": calib_half})

    cal_ids = {r["sample_id"] for r in cal_half_rows}
    results = {}
    for mp in args.eval_manifest:
        erows = read_manifest(mp)
        fam = mp.stem
        if fam == "Vortex-small":
            cal_use = calib_half
            rows_use = [r for r in erows if r["sample_id"] not in cal_ids]
        else:
            cal_use = calib_full
            rows_use = erows
        res = evaluate_path_cqr_rows(
            rows_use, pred_fn, cal_use, args.layout_cache_dir,
            args.max_paths_per_layout, args.max_path_layouts_eval, args.seed,
        )
        # Optional few-shot (3 layouts) target-domain Path CQR check for domain shift robustness
        if args.few_shot_cal_layouts > 0 and len(rows_use) > args.few_shot_cal_layouts + 3:
            fs_cal = rows_use[: args.few_shot_cal_layouts]
            fs_eval = rows_use[args.few_shot_cal_layouts :]
            fa, fp, frho, fpr = collect_edge_and_path_records(
                fs_cal, pred_fn, args.layout_cache_dir, args.max_paths_per_layout, len(fs_cal), args.seed,
            )
            fs_calib = fit_split_cqr(fa, fp, frho, fpr, seed=args.seed)
            fs_res = evaluate_path_cqr_rows(
                fs_eval, pred_fn, fs_calib, args.layout_cache_dir,
                args.max_paths_per_layout, args.max_path_layouts_eval, args.seed,
            )
            res["few_shot_3"] = fs_res["path_overall"]
            res["few_shot_3_buckets"] = fs_res["path_buckets"]

        results[fam] = res
        po = res["path_overall"]
        fs_str = (
            f" | fewShot3={100*res['few_shot_3']['path_scale_cqr_cov_80']:.1f}%"
            if "few_shot_3" in res else ""
        )
        print(
            f"[PATH-CQR {fam}] edge_cov={100*res['edge_cal_cov_80']:.1f}% "
            f"pos_cov={100*res['pos_cal_cov_80']:.1f}% top1_cov={100*res['top1_cal_cov_80']:.1f}% | "
            f"path_uncal={100*po['mc_uncal_cov_80']:.1f}% -> "
            f"scaleCQR={100*po['path_scale_cqr_cov_80']:.1f}% (w={po['path_scale_cqr_width_ps']:.1f}ps)"
            f"{fs_str}",
            flush=True,
        )
    write_json(args.output_dir / "path_cqr_summary.json", results)


if __name__ == "__main__":
    main()
