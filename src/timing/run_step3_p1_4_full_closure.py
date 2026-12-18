#!/usr/bin/env python3
"""Step 3 P1-4 & P1-3 Post-Processing:
1. Export per-layout `.npz` predictions under `torch.inference_mode()` for all 8 Full-5069
   external baseline checkpoints (`CircuitNet2GNN / TimingGCN / PreRoutGNN` across `{none, cond_full, cond_gen}`).
2. Run untruncated (all test layouts, no `[:10]` cap) Topology-Based Endpoint Timing Estimation
   (§8.1, both `cell_proxy=True` 14nm FO4 & `cell_proxy=False` wire-only) plus Endpoint Ranking
   Regret Curves (`K in {1%, 2%, 5%, 10%}`) across Full-5069 (Unified-V2 3 seeds + 8 external baselines)
   and N14 80/20 (`Unified-V2` completed runs).
3. Run layout-level paired Bootstrap (2000 resamples) CIs for P1-3 (`+cond_full / +cond_gen vs none`
   and `cond_gen vs cond_full`) on both edge metrics and §8.1 endpoint timing metrics.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
import pathlib
import subprocess
import time
from types import SimpleNamespace

import numpy as np
from scipy.stats import spearmanr
import torch

ROOT = pathlib.Path("/home/yxwang1/AIPnR/CLDRoute")
P5 = ROOT / "reproduction/timing/phase5_unified"

LAYOUT_N14 = ROOT / "reproduction/timing/phase3_full5080/cache/layouts"
COND_N14 = ROOT / "reproduction/timing/phase3_full5080/cache/conditioner"
GEN_N14 = ROOT / "reproduction/timing/phase4_uncertainty/cache/gen_cong"
TOPO_N14 = P5 / "cache/topo_n14"
CKPT_N14 = ROOT / "reproduction/test_eval/checkpoints/n14_cong_control/ldm_Cong_control_best_gen.pt"

MDIR = ROOT / "reproduction/timing/phase3_full5080/manifests"
ALL_FAMS = ["Vortex-small", "Vortex-large", "nvdla-small", "nvdla-large", "openc910-1"]
UNSEEN_3 = ["nvdla-small", "nvdla-large", "openc910-1"]
BASE_5069 = P5 / "step3_p0_2_full5069_baselines"
V2_5069 = P5 / "n14_5069_unified_v2"
DIR_8020 = P5 / "n14_8020"
TE_8020 = P5 / "splits_8020/test_8020.csv"

OUT_CLOSURE = P5 / "step3_p1_4_full_closure"
OUT_BOOT = P5 / "step3_p1_3_bootstrap"

BASELINE_ARMS = [
    ("circuitnet_gnn", "none"),
    ("circuitnet_gnn", "cond_full"),
    ("circuitnet_gnn", "cond_gen"),
    ("timing_gcn", "none"),
    ("timing_gcn", "cond_full"),
    ("timing_gcn", "cond_gen"),
    ("prerout_gnn", "none"),
    ("prerout_gnn", "cond_full"),
]


def _git_clean():
    subprocess.run(["git", "diff", "--exit-code", "HEAD", "--"], cwd=ROOT, check=True)


def _write_csv(path: pathlib.Path, fieldnames: list[str], rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.csv")
    with tmp.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def export_baselines(families: list[str], skip_nvdla_large: bool = False):
    from .dataset import TargetTransform
    from .evaluate import Metrics
    from .external_baselines import BaselineTimingWrapper
    from .hetero_dag_model import load_or_build_topology
    from .layout_cache import load_cached_layout
    from .runtime import read_manifest, setup
    from .unified_timing import UnifiedContextManager, compute_net_bbox, sample_arc_spatial_tokens

    device = setup(42, "cuda:0" if torch.cuda.is_available() else "cpu")
    fams = [f for f in families if not (skip_nvdla_large and f == "nvdla-large")]

    for arch, smode in BASELINE_ARMS:
        arm_dir = BASE_5069 / f"s42_{arch}_{smode}"
        ckpt_p = arm_dir / "checkpoint_best.pt"
        meta_p = arm_dir / "meta.json"
        if not (ckpt_p.is_file() and meta_p.is_file()):
            print(f"[SKIP] Missing checkpoint/meta for {arm_dir.name}", flush=True)
            continue

        # Check which families need prediction_index.csv exported
        need_fams = []
        for fam in fams:
            eval_dir = arm_dir / "eval" / fam
            idx_p = eval_dir / "prediction_index.csv"
            if idx_p.is_file():
                erows = read_manifest(MDIR / f"{fam}.csv")
                with idx_p.open(newline="", encoding="utf-8") as fh:
                    n_done = sum(1 for _ in csv.DictReader(fh))
                if n_done >= len(erows):
                    continue
            need_fams.append(fam)
        if not need_fams:
            print(f"[SKIP] All exports present for {arm_dir.name}", flush=True)
            continue

        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        transform = TargetTransform("log1p", float(meta["scale_ns"]))
        ckpt_arg = CKPT_N14 if smode in ("cond_full", "cond_gen") else None
        gen_arg = GEN_N14 if smode == "cond_gen" else None
        ctx = UnifiedContextManager(smode, "n14", ckpt_arg, COND_N14, gen_arg, None, device, keep_in_memory=False)
        model = BaselineTimingWrapper(
            arch, 64, ctx.scale_channels, meta["max_fanout"], meta["geom_bounds"], None
        ).to(device)
        ck = torch.load(ckpt_p, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        model.eval()
        args_ns = SimpleNamespace(
            arch=arch, spatial_mode=smode, width=64, batch_edges=32768,
            layout_cache_dir=LAYOUT_N14, topo_cache_dir=TOPO_N14,
            context_cache_dir=COND_N14, gen_cache_dir=gen_arg, context_checkpoint=ckpt_arg,
        )

        for fam in need_fams:
            erows = read_manifest(MDIR / f"{fam}.csv")
            eval_dir = arm_dir / "eval" / fam
            pred_dir = eval_dir / "predictions"
            pred_dir.mkdir(parents=True, exist_ok=True)
            idx_rows = []
            m_check = Metrics()
            oom_hit = False
            t0 = time.monotonic()
            try:
                with torch.inference_mode():
                    for row in erows:
                        sid = row["sample_id"]
                        lay = load_cached_layout(row, "keep", "mask", "route", "route", args_ns.layout_cache_dir)
                        topo = load_or_build_topology(row, lay, args_ns.topo_cache_dir, stage="route")
                        batch = lay.batch(np.arange(len(lay.labels_ns)), device, with_context=(ctx.spatial_mode != "none"))
                        td = topo.to(device)
                        smaps = ctx.prepare(row, place_cnn=model.place_cnn, training=False)
                        net_bbox = compute_net_bbox(batch.context_xy, batch.edge_index) if smaps else None
                        states = model.encode(batch.nodes, batch.edge_index, batch.arcs, td)

                        parts = []
                        for s in range(0, len(batch.arcs), args_ns.batch_edges):
                            sec = slice(s, s + args_ns.batch_edges)
                            es = batch.edge_index[:, sec]
                            toks = (
                                sample_arc_spatial_tokens(
                                    smaps, lay.context_frame, batch.context_xy[es[0]], batch.context_xy[es[1]],
                                    net_bbox[es[0]], requires_grad=False,
                                )
                                if smaps else {}
                            )
                            parts.append(model.decode(states, es, batch.arcs[sec], toks).cpu().numpy())
                        pz = np.concatenate(parts, axis=0)
                        pred_ns = np.clip(transform.scale_ns * np.expm1(np.clip(pz, -8.0, 12.0)), 0.0, None).astype(np.float32)
                        truth = lay.labels_ns.numpy().astype(np.float32)
                        mask = lay.label_mask.numpy().astype(bool)

                        m_check.add(truth, pred_ns, mask, np.arange(len(truth), dtype=np.int64))
                        out_npz = pred_dir / f"{sid}.npz"
                        np.savez(out_npz, y_pred=pred_ns, y_true=truth, label_mask=mask)
                        idx_rows.append({"sample_id": sid, "file": f"predictions/{sid}.npz"})

                        is_large = len(truth) > 500_000
                        del lay, topo, batch, td, smaps, states, pz, pred_ns
                        if is_large:
                            gc.collect()
                            if device.type == "cuda":
                                torch.cuda.empty_cache()
            except torch.cuda.OutOfMemoryError:
                oom_hit = True
                print(f"[OOM_SKIP] {arm_dir.name}/{fam} exceeded GPU VRAM; deferring {fam}", flush=True)
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                continue

            if not oom_hit and len(idx_rows) == len(erows):
                _write_csv(eval_dir / "prediction_index.csv", ["sample_id", "file"], idx_rows)
                ov = m_check.values()
                ref_p = eval_dir / "timing_summary.json"
                ref_note = ""
                if ref_p.is_file():
                    rs = json.loads(ref_p.read_text(encoding="utf-8"))["scopes"]["overall"]
                    diff = abs(float(ov["mae_ps"]) - float(rs["mae_ps"]))
                    ref_note = f" ref_diff={diff:.4f}ps"
                print(
                    f"[EXPORTED] {arm_dir.name}/{fam}: {len(idx_rows)} layouts, "
                    f"MAE={ov['mae_ps']:.3f}ps R2={ov['r2']:.4f}{ref_note} ({time.monotonic()-t0:.1f}s)",
                    flush=True,
                )

        del model, ctx, ck
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()


def _closure_specs(include_8020: bool = True) -> tuple[list[tuple[str, str, pathlib.Path]], list[tuple[str, pathlib.Path]]]:
    """Return list of (model_label, cohort_name, eval_parent_dir) and family manifests."""
    specs = []
    for arch, smode in BASELINE_ARMS:
        od = BASE_5069 / f"s42_{arch}_{smode}" / "eval"
        if od.is_dir():
            specs.append((f"{arch}_{smode}_s42", "full5069", od))
    for seed in (42, 43, 44):
        for smode in ("cond_full", "cond_gen"):
            od = V2_5069 / f"s{seed}_v2_{smode}" / "eval"
            if od.is_dir():
                specs.append((f"unified_v2_{smode}_s{seed}", "full5069", od))

    if include_8020:
        for seed in (42, 43, 44):
            for smode in ("none", "cond_full", "cond_gen"):
                od = DIR_8020 / f"unified_v2_{smode}_s{seed}" / "eval"
                if (od / "test_8020/prediction_index.csv").is_file():
                    specs.append((f"unified_v2_{smode}_s{seed}", "n14_8020", od))
    return specs, [(f, MDIR / f"{f}.csv") for f in ALL_FAMS]


def run_full_closure():
    from .phase4_closure import build_dag_topology, propagate_arrival, trace_critical_arcs
    from .runtime import read_manifest

    specs, fam_manifests = _closure_specs(include_8020=True)
    full5069_specs = [(m, c, d) for m, c, d in specs if c == "full5069"]
    n14_8020_specs = [(m, c, d) for m, c, d in specs if c == "n14_8020"]

    per_layout_rows = []
    regret_rows = []
    k_fracs = (0.01, 0.02, 0.05, 0.10)

    def _eval_cohort(cohort_name: str, fam_list: list[tuple[str, pathlib.Path]], model_specs):
        # Load all prediction indexes once
        model_indexes: dict[tuple[str, str], dict[str, pathlib.Path]] = {}
        for fam, _ in fam_list:
            for mlabel, _, eval_root in model_specs:
                idx_p = eval_root / fam / "prediction_index.csv"
                if idx_p.is_file():
                    with idx_p.open(newline="", encoding="utf-8") as fh:
                        model_indexes[(mlabel, fam)] = {
                            r["sample_id"]: eval_root / fam / r["file"] for r in csv.DictReader(fh)
                        }

        for fam, mp in fam_list:
            rows = [r for r in read_manifest(mp) if r["split"] in ("val", "test")]
            avail_models = [m for m, _, _ in model_specs if (m, fam) in model_indexes]
            if not avail_models:
                continue
            print(f"[CLOSURE_FAM] cohort={cohort_name} family={fam} layouts={len(rows)} models={len(avail_models)}", flush=True)
            t_fam = time.monotonic()

            for r in rows:
                sid = r["sample_id"]
                num_nodes, sources, sinks, waves = build_dag_topology(
                    r["timing_route_nodes_path"], r["timing_route_net_edges_path"]
                )
                # Find any model holding ground-truth npz
                ref_m = next((m for m in avail_models if sid in model_indexes[(m, fam)]), None)
                if ref_m is None:
                    continue
                z0 = np.load(model_indexes[(ref_m, fam)][sid])
                mask0 = z0["label_mask"]
                y_true_ns = np.where(mask0, z0["y_true"], 0.0).max(1).astype(np.float64)

                # Precompute Oracle for both cell_proxy=False and cell_proxy=True
                oracles = {}
                for cp in (False, True):
                    rs_o, t_arr, t_pp, t_pe = propagate_arrival(num_nodes, sources, sinks, waves, y_true_ns, cell_proxy=cp)
                    if len(t_arr) < 50:
                        oracles[cp] = None
                        continue
                    t_clk_ns = float(np.percentile(t_arr, 95))
                    t_slack = t_clk_ns - t_arr
                    o_wns = float(min(0.0, t_slack.min())) * 1000.0
                    o_tns = float(np.minimum(0.0, t_slack).sum()) * 1000.0
                    o_viol = t_slack < 0.0
                    o_crit = trace_critical_arcs(rs_o, t_slack, t_pp, t_pe, top_frac=0.05)
                    # Precompute oracle worst endpoint indices for each K in regret curve
                    o_order = np.argsort(t_arr)[::-1]
                    top_sets = {}
                    top_means = {}
                    for kf in k_fracs:
                        kk = max(1, int(math.ceil(kf * len(t_arr))))
                        idx_k = o_order[:kk]
                        top_sets[kf] = set(idx_k.tolist())
                        top_means[kf] = float(t_arr[idx_k].mean())
                    oracles[cp] = (t_arr, t_clk_ns, o_wns, o_tns, o_viol, o_crit, top_sets, top_means, float(t_arr.max()))

                for mlabel in avail_models:
                    npz_p = model_indexes[(mlabel, fam)].get(sid)
                    if npz_p is None or not npz_p.is_file():
                        continue
                    zm = np.load(npz_p)
                    mmask = zm["label_mask"]
                    y_pred_ns = np.clip(np.where(mmask, zm["y_pred"], 0.0).max(1).astype(np.float64), 0.0, None)

                    for cp in (False, True):
                        orc = oracles[cp]
                        if orc is None:
                            continue
                        t_arr, t_clk_ns, o_wns, o_tns, o_viol, o_crit, top_sets, top_means, o_max_arr = orc
                        rs_p, p_arr, p_pp, p_pe = propagate_arrival(num_nodes, sources, sinks, waves, y_pred_ns, cell_proxy=cp)
                        if len(p_arr) != len(t_arr):
                            continue
                        p_slack = t_clk_ns - p_arr
                        p_wns = float(min(0.0, p_slack.min())) * 1000.0
                        p_tns = float(np.minimum(0.0, p_slack).sum()) * 1000.0
                        p_viol = p_slack < 0.0

                        tp = int((p_viol & o_viol).sum())
                        fp = int((p_viol & ~o_viol).sum())
                        fn = int((~p_viol & o_viol).sum())
                        prec = tp / max(1, tp + fp)
                        rec = tp / max(1, tp + fn)
                        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

                        p_crit = trace_critical_arcs(rs_p, p_slack, p_pp, p_pe, top_frac=0.05)
                        crit_jacc = len(p_crit & o_crit) / max(1, len(p_crit | o_crit))

                        sim_delays = y_true_ns.copy()
                        if p_crit:
                            idx_flag = np.fromiter(p_crit, dtype=np.int64)
                            sim_delays[idx_flag] *= 0.75
                        _, s_arr, _, _ = propagate_arrival(num_nodes, sources, sinks, waves, sim_delays, cell_proxy=cp)
                        s_slack = t_clk_ns - s_arr
                        s_wns = float(min(0.0, s_slack.min())) * 1000.0
                        s_tns = float(np.minimum(0.0, s_slack).sum()) * 1000.0

                        err_ps = (p_arr - t_arr) * 1000.0
                        sst = float(((t_arr * 1000.0 - t_arr.mean() * 1000.0) ** 2).sum())
                        r2 = 1.0 - float((err_ps ** 2).sum()) / max(1e-9, sst)
                        rho = float(spearmanr(p_arr, t_arr).statistic) if np.ptp(t_arr) > 0 else None

                        # Endpoint ranking & regret metrics
                        p_order = np.argsort(p_arr)[::-1]
                        top1_regret_ps = (o_max_arr - float(t_arr[p_order[0]])) * 1000.0
                        k5 = max(1, int(math.ceil(0.05 * len(t_arr))))
                        p_top5 = p_order[:k5]
                        top5_regret_ps = (top_means[0.05] - float(t_arr[p_top5].mean())) * 1000.0
                        top5_rec = 100.0 * len(set(p_top5.tolist()) & top_sets[0.05]) / len(top_sets[0.05])

                        per_layout_rows.append({
                            "cohort": cohort_name, "family": fam, "model": mlabel,
                            "cell_proxy": int(cp), "sample_id": sid, "endpoints": len(t_arr),
                            "arr_mae_ps": float(np.abs(err_ps).mean()),
                            "arr_r2": r2, "arr_spearman": rho,
                            "wns_abs_err_ps": abs(p_wns - o_wns),
                            "tns_rel_err": abs(p_tns - o_tns) / max(1.0, abs(o_tns)),
                            "viol_precision": prec, "viol_recall": rec, "viol_f1": f1,
                            "crit_arc_jaccard": crit_jacc,
                            "wns_gain_pct": (s_wns - o_wns) / max(1e-6, abs(o_wns)) * 100.0,
                            "tns_gain_pct": (s_tns - o_tns) / max(1e-6, abs(o_tns)) * 100.0,
                            "top1_ep_regret_ps": top1_regret_ps,
                            "top5pct_ep_regret_ps": top5_regret_ps,
                            "top5pct_ep_recall_pct": top5_rec,
                        })

                        for kf in k_fracs:
                            kk = max(1, int(math.ceil(kf * len(t_arr))))
                            pk = p_order[:kk]
                            regret_rows.append({
                                "cohort": cohort_name, "family": fam, "model": mlabel,
                                "cell_proxy": int(cp), "sample_id": sid,
                                "k_pct": int(round(kf * 100)),
                                "ep_recall_pct": 100.0 * len(set(pk.tolist()) & top_sets[kf]) / len(top_sets[kf]),
                                "ep_mean_regret_ps": (top_means[kf] - float(t_arr[pk].mean())) * 1000.0,
                            })

            print(f"[CLOSURE_FAM_DONE] {cohort_name}/{fam} ({time.monotonic()-t_fam:.1f}s)", flush=True)

    _eval_cohort("full5069", fam_manifests, full5069_specs)
    _eval_cohort("n14_8020", [("test_8020", TE_8020)], n14_8020_specs)

    OUT_CLOSURE.mkdir(parents=True, exist_ok=True)
    if per_layout_rows:
        _write_csv(OUT_CLOSURE / "p1_4_full_closure_per_layout.csv", list(per_layout_rows[0].keys()), per_layout_rows)

        # Aggregate per (cohort, cell_proxy, model, family)
        metric_keys = [
            "arr_mae_ps", "arr_r2", "arr_spearman", "wns_abs_err_ps", "tns_rel_err",
            "viol_precision", "viol_recall", "viol_f1", "crit_arc_jaccard",
            "wns_gain_pct", "tns_gain_pct", "top1_ep_regret_ps", "top5pct_ep_regret_ps", "top5pct_ep_recall_pct",
        ]
        summary_rows = []
        groups = sorted({(r["cohort"], r["cell_proxy"], r["model"], r["family"]) for r in per_layout_rows})
        for cohort, cp, mlabel, fam in groups:
            sub = [r for r in per_layout_rows if (r["cohort"], r["cell_proxy"], r["model"], r["family"]) == (cohort, cp, mlabel, fam)]
            row = {"cohort": cohort, "cell_proxy": cp, "model": mlabel, "family": fam, "layouts": len(sub)}
            for k in metric_keys:
                vals = [r[k] for r in sub if r[k] is not None]
                row[k] = float(np.mean(vals)) if vals else None
            summary_rows.append(row)

        # Also macro averages across All-5 and Unseen-3 for full5069
        models_5069 = sorted({r["model"] for r in summary_rows if r["cohort"] == "full5069"})
        for cp in (0, 1):
            for mlabel in models_5069:
                for scope_name, fam_set in (("MACRO_ALL5", set(ALL_FAMS)), ("MACRO_UNSEEN3", set(UNSEEN_3))):
                    sub = [r for r in summary_rows if r["cohort"] == "full5069" and r["cell_proxy"] == cp and r["model"] == mlabel and r["family"] in fam_set]
                    if len(sub) < len(fam_set):
                        continue
                    row = {"cohort": "full5069", "cell_proxy": cp, "model": mlabel, "family": scope_name, "layouts": sum(r["layouts"] for r in sub)}
                    for k in metric_keys:
                        vals = [r[k] for r in sub if r[k] is not None]
                        row[k] = float(np.mean(vals)) if vals else None
                    summary_rows.append(row)

        _write_csv(OUT_CLOSURE / "p1_4_full_closure_summary.csv", list(summary_rows[0].keys()), summary_rows)

    if regret_rows:
        r_sum = []
        r_groups = sorted({(r["cohort"], r["cell_proxy"], r["model"], r["family"], r["k_pct"]) for r in regret_rows})
        for cohort, cp, mlabel, fam, kp in r_groups:
            sub = [r for r in regret_rows if (r["cohort"], r["cell_proxy"], r["model"], r["family"], r["k_pct"]) == (cohort, cp, mlabel, fam, kp)]
            r_sum.append({
                "cohort": cohort, "cell_proxy": cp, "model": mlabel, "family": fam, "k_pct": kp,
                "layouts": len(sub),
                "ep_recall_pct": float(np.mean([r["ep_recall_pct"] for r in sub])),
                "ep_mean_regret_ps": float(np.mean([r["ep_mean_regret_ps"] for r in sub])),
            })
        _write_csv(OUT_CLOSURE / "p1_4_regret_curve_summary.csv", list(r_sum[0].keys()), r_sum)
    print(f"STEP3_P1_4_FULL_CLOSURE_COMPLETE rows={len(per_layout_rows)}", flush=True)


def _layout_edge_metrics(npz_p: pathlib.Path, layout_row: dict) -> dict | None:
    from .evaluate import Metrics

    if not npz_p.is_file():
        return None
    z = np.load(npz_p)
    y_true = z["y_true"]
    y_pred = z["y_pred"]
    mask = z["label_mask"]
    valid = mask.any(1)
    if not valid.any():
        return None
    m = Metrics()
    m.add(y_true, y_pred, mask, np.arange(len(y_true), dtype=np.int64))
    ov = m.values()
    az_rows = (np.where(mask, y_true, 0.0) == 0).all(1) & valid
    az_mae = float(np.abs(y_pred[az_rows][mask[az_rows]] - y_true[az_rows][mask[az_rows]]).mean() * 1000.0) if az_rows.any() else 0.0
    return {
        "mae_ps": float(ov["mae_ps"]),
        "r2": float(ov["r2"]),
        "top1_pct": 100.0 * float(ov["top1_recall"]),
        "az_mae_ps": az_mae,
    }


def _paired_bootstrap(a_vals: np.ndarray, b_vals: np.ndarray, n_boot: int = 2000, seed: int = 2026):
    """Return mean(b - a), 95% CI [lo, hi], win_count/total, and two-sided bootstrap p-value."""
    diff = b_vals - a_vals
    n = len(diff)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    # Two-sided sign/mean p-value
    p_pos = float((means >= 0).mean())
    p_neg = float((means <= 0).mean())
    p_val = 2.0 * min(p_pos, p_neg)
    return float(diff.mean()), float(lo), float(hi), float(min(1.0, p_val))


def run_bootstrap():
    from .runtime import read_manifest

    OUT_BOOT.mkdir(parents=True, exist_ok=True)
    # 1. Edge-level paired bootstrap on Full-5069 baselines (+cond_full/cond_gen vs none) & Unified-V2 (cond_gen vs cond_full)
    # 2. Plus 80/20 Unified-V2 paired bootstrap (+cond_full / +cond_gen vs none across completed seeds)
    # 3. Plus §8.1 endpoint paired bootstrap from p1_4_full_closure_per_layout.csv!
    boot_rows = []

    pairs_5069 = [
        ("circuitnet_gnn", "none", "cond_full", 42),
        ("circuitnet_gnn", "none", "cond_gen", 42),
        ("timing_gcn", "none", "cond_full", 42),
        ("timing_gcn", "none", "cond_gen", 42),
        ("prerout_gnn", "none", "cond_full", 42),
    ]
    for arch, ma, mb, seed in pairs_5069:
        dir_a = BASE_5069 / f"s{seed}_{arch}_{ma}" / "eval"
        dir_b = BASE_5069 / f"s{seed}_{arch}_{mb}" / "eval"
        all_a, all_b = [], []
        for fam in ALL_FAMS:
            ia_p = dir_a / fam / "prediction_index.csv"
            ib_p = dir_b / fam / "prediction_index.csv"
            if not (ia_p.is_file() and ib_p.is_file()):
                continue
            ia = {r["sample_id"]: dir_a / fam / r["file"] for r in csv.DictReader(ia_p.open(encoding="utf-8"))}
            ib = {r["sample_id"]: dir_b / fam / r["file"] for r in csv.DictReader(ib_p.open(encoding="utf-8"))}
            sids = sorted(set(ia) & set(ib))
            fa_list, fb_list = [], []
            for sid in sids:
                ea = _layout_edge_metrics(ia[sid], {})
                eb = _layout_edge_metrics(ib[sid], {})
                if ea and eb:
                    fa_list.append(ea); fb_list.append(eb)
            if not fa_list:
                continue
            all_a.extend(fa_list); all_b.extend(fb_list)
            for metric, better in (("mae_ps", "low"), ("r2", "high"), ("top1_pct", "high")):
                va = np.array([x[metric] for x in fa_list], dtype=np.float64)
                vb = np.array([x[metric] for x in fb_list], dtype=np.float64)
                dm, lo, hi, pv = _paired_bootstrap(va, vb)
                wins = int((vb < va).sum() if better == "low" else (vb > va).sum())
                boot_rows.append({
                    "cohort": "full5069", "comparison": f"{arch}: {mb} vs {ma} (s{seed})",
                    "family": fam, "metric": metric, "n_layouts": len(va),
                    "mean_a": float(va.mean()), "mean_b": float(vb.mean()),
                    "delta_b_minus_a": dm, "ci95_lo": lo, "ci95_hi": hi,
                    "wins_b_over_a": f"{wins}/{len(va)}", "p_boot": pv,
                })
        if all_a:
            for metric, better in (("mae_ps", "low"), ("r2", "high"), ("top1_pct", "high")):
                va = np.array([x[metric] for x in all_a], dtype=np.float64)
                vb = np.array([x[metric] for x in all_b], dtype=np.float64)
                dm, lo, hi, pv = _paired_bootstrap(va, vb)
                wins = int((vb < va).sum() if better == "low" else (vb > va).sum())
                boot_rows.append({
                    "cohort": "full5069", "comparison": f"{arch}: {mb} vs {ma} (s{seed})",
                    "family": "POOLED_ALL", "metric": metric, "n_layouts": len(va),
                    "mean_a": float(va.mean()), "mean_b": float(vb.mean()),
                    "delta_b_minus_a": dm, "ci95_lo": lo, "ci95_hi": hi,
                    "wins_b_over_a": f"{wins}/{len(va)}", "p_boot": pv,
                })

    # 80/20 Unified-V2 paired bootstrap across completed seeds
    for seed in (42, 43, 44):
        d_none = DIR_8020 / f"unified_v2_none_s{seed}/eval/test_8020"
        d_full = DIR_8020 / f"unified_v2_cond_full_s{seed}/eval/test_8020"
        d_gen = DIR_8020 / f"unified_v2_cond_gen_s{seed}/eval/test_8020"
        for name_a, da, name_b, db in (("none", d_none, "cond_full", d_full), ("none", d_none, "cond_gen", d_gen), ("cond_full", d_full, "cond_gen", d_gen)):
            if not ((da / "prediction_index.csv").is_file() and (db / "prediction_index.csv").is_file()):
                continue
            ia = {r["sample_id"]: da / r["file"] for r in csv.DictReader((da / "prediction_index.csv").open(encoding="utf-8"))}
            ib = {r["sample_id"]: db / r["file"] for r in csv.DictReader((db / "prediction_index.csv").open(encoding="utf-8"))}
            sids = sorted(set(ia) & set(ib))
            fa_list, fb_list = [], []
            for sid in sids:
                ea = _layout_edge_metrics(ia[sid], {})
                eb = _layout_edge_metrics(ib[sid], {})
                if ea and eb:
                    fa_list.append(ea); fb_list.append(eb)
            for metric, better in (("mae_ps", "low"), ("r2", "high"), ("top1_pct", "high")):
                va = np.array([x[metric] for x in fa_list], dtype=np.float64)
                vb = np.array([x[metric] for x in fb_list], dtype=np.float64)
                dm, lo, hi, pv = _paired_bootstrap(va, vb)
                wins = int((vb < va).sum() if better == "low" else (vb > va).sum())
                boot_rows.append({
                    "cohort": "n14_8020", "comparison": f"unified_v2: {name_b} vs {name_a} (s{seed})",
                    "family": "test_8020", "metric": metric, "n_layouts": len(va),
                    "mean_a": float(va.mean()), "mean_b": float(vb.mean()),
                    "delta_b_minus_a": dm, "ci95_lo": lo, "ci95_hi": hi,
                    "wins_b_over_a": f"{wins}/{len(va)}", "p_boot": pv,
                })

    # Downstream §8.1 endpoint paired bootstrap if p1_4_full_closure_per_layout.csv exists
    pl_p = OUT_CLOSURE / "p1_4_full_closure_per_layout.csv"
    if pl_p.is_file():
        with pl_p.open(encoding="utf-8") as fh:
            cl_rows = list(csv.DictReader(fh))
        for arch, ma, mb, seed in pairs_5069:
            ma_l = f"{arch}_{ma}_s{seed}"
            mb_l = f"{arch}_{mb}_s{seed}"
            for cp in ("1", "0"):
                sub_a = {(r["family"], r["sample_id"]): r for r in cl_rows if r["cohort"] == "full5069" and r["cell_proxy"] == cp and r["model"] == ma_l}
                sub_b = {(r["family"], r["sample_id"]): r for r in cl_rows if r["cohort"] == "full5069" and r["cell_proxy"] == cp and r["model"] == mb_l}
                keys = sorted(set(sub_a) & set(sub_b))
                if not keys:
                    continue
                for metric, better in (("arr_mae_ps", "low"), ("arr_r2", "high"), ("viol_f1", "high"), ("crit_arc_jaccard", "high"), ("top5pct_ep_regret_ps", "low")):
                    va = np.array([float(sub_a[k][metric]) for k in keys], dtype=np.float64)
                    vb = np.array([float(sub_b[k][metric]) for k in keys], dtype=np.float64)
                    dm, lo, hi, pv = _paired_bootstrap(va, vb)
                    wins = int((vb < va).sum() if better == "low" else (vb > va).sum())
                    boot_rows.append({
                        "cohort": f"full5069_closure_cp{cp}", "comparison": f"{arch}: {mb} vs {ma} (s{seed})",
                        "family": "POOLED_ALL", "metric": metric, "n_layouts": len(va),
                        "mean_a": float(va.mean()), "mean_b": float(vb.mean()),
                        "delta_b_minus_a": dm, "ci95_lo": lo, "ci95_hi": hi,
                        "wins_b_over_a": f"{wins}/{len(va)}", "p_boot": pv,
                    })

    if boot_rows:
        _write_csv(OUT_BOOT / "p1_3_paired_bootstrap_summary.csv", list(boot_rows[0].keys()), boot_rows)
    print(f"STEP3_P1_3_BOOTSTRAP_COMPLETE rows={len(boot_rows)}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--export-baselines", action="store_true")
    p.add_argument("--skip-nvdla-large", action="store_true")
    p.add_argument("--run-closure", action="store_true")
    p.add_argument("--run-bootstrap", action="store_true")
    args = p.parse_args()

    _git_clean()
    if args.export_baselines:
        export_baselines(ALL_FAMS, skip_nvdla_large=args.skip_nvdla_large)
    if args.run_closure:
        run_full_closure()
    if args.run_bootstrap:
        run_bootstrap()
    _git_clean()
    print("STEP3_P1_4_AND_BOOTSTRAP_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
