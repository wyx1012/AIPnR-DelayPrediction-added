#!/usr/bin/env python3
"""P1: Multi-FO4 cell-delay sensitivity (0.0x, 0.5x, 1.0x, 2.0x) & Top-K / NDCG@5% ranking test.

Reuses already-exported .npz predictions across all 105 N14 Unseen-3 layouts (pure CPU, 0 GPU VRAM).
Does NOT modify tracked CLDRoute source files.
"""

from __future__ import annotations

import csv
import math
import os
import pathlib
import statistics
import time

import numpy as np
from scipy.stats import spearmanr

from src.timing.phase4_closure import build_dag_topology, trace_critical_arcs
from src.timing.runtime import read_manifest

ROOT = pathlib.Path(os.environ.get("DIFFTIMING_ROOT", pathlib.Path(__file__).resolve().parents[2]))
P5 = ROOT / "reproduction/timing/phase5_unified"
OUT = P5 / "step6_iccad_closure"
MDIR = ROOT / "reproduction/timing/phase3_full5080/manifests"
UNSEEN3 = ["nvdla-small", "nvdla-large", "openc910-1"]
FO4_SCALES = (0.0, 0.5, 1.0, 2.0)

MODEL_SPECS = [
    ("circuitnet_gnn_none_s42", P5 / "step3_p0_2_full5069_baselines/s42_circuitnet_gnn_none/eval"),
    ("circuitnet_gnn_none_s43", P5 / "step3_p0_2_full5069_baselines/s43_circuitnet_gnn_none/eval"),
    ("circuitnet_gnn_none_s44", P5 / "step3_p0_2_full5069_baselines/s44_circuitnet_gnn_none/eval"),
    ("circuitnet_gnn_cond_full_s42", P5 / "step3_p0_2_full5069_baselines/s42_circuitnet_gnn_cond_full/eval"),
    ("circuitnet_gnn_cond_full_s43", P5 / "step3_p0_2_full5069_baselines/s43_circuitnet_gnn_cond_full/eval"),
    ("circuitnet_gnn_cond_full_s44", P5 / "step3_p0_2_full5069_baselines/s44_circuitnet_gnn_cond_full/eval"),
    ("prerout_gnn_none_s42", P5 / "step3_p0_2_full5069_baselines/s42_prerout_gnn_none/eval"),
    ("prerout_gnn_none_s43", P5 / "step3_p0_2_full5069_baselines/s43_prerout_gnn_none/eval"),
    ("prerout_gnn_none_s44", P5 / "step3_p0_2_full5069_baselines/s44_prerout_gnn_none/eval"),
    ("prerout_gnn_cond_full_s42", P5 / "step3_p0_2_full5069_baselines/s42_prerout_gnn_cond_full/eval"),
    ("prerout_gnn_cond_full_s43", P5 / "step3_p0_2_full5069_baselines/s43_prerout_gnn_cond_full/eval"),
    ("prerout_gnn_cond_full_s44", P5 / "step3_p0_2_full5069_baselines/s44_prerout_gnn_cond_full/eval"),
    ("timing_gcn_none_s42", P5 / "step3_p0_2_full5069_baselines/s42_timing_gcn_none/eval"),
    ("timing_gcn_none_s43", P5 / "step3_p0_2_full5069_baselines/s43_timing_gcn_none/eval"),
    ("timing_gcn_none_s44", P5 / "step3_p0_2_full5069_baselines/s44_timing_gcn_none/eval"),
    ("timing_gcn_cond_full_s42", P5 / "step3_p0_2_full5069_baselines/s42_timing_gcn_cond_full/eval"),
    ("timing_gcn_cond_full_s43", P5 / "step3_p0_2_full5069_baselines/s43_timing_gcn_cond_full/eval"),
    ("timing_gcn_cond_full_s44", P5 / "step3_p0_2_full5069_baselines/s44_timing_gcn_cond_full/eval"),
    ("unified_v2_cond_full_s42", P5 / "n14_5069_unified_v2/s42_v2_cond_full/eval"),
    ("unified_v2_cond_full_s43", P5 / "n14_5069_unified_v2/s43_v2_cond_full/eval"),
    ("unified_v2_cond_full_s44", P5 / "n14_5069_unified_v2/s44_v2_cond_full/eval"),
    ("unified_v2_cond_gen_s42", P5 / "n14_5069_unified_v2/s42_v2_cond_gen/eval"),
    ("unified_v2_cond_gen_s43", P5 / "n14_5069_unified_v2/s43_v2_cond_gen/eval"),
    ("unified_v2_cond_gen_s44", P5 / "n14_5069_unified_v2/s44_v2_cond_gen/eval"),
]


def propagate_scaled(num_nodes: int, sources: np.ndarray, sinks: np.ndarray, waves: list,
                     arc_delays_ns: np.ndarray, fo4_scale: float):
    arr = np.full(num_nodes, -1.0, dtype=np.float64)
    arr[sources] = 0.0
    prev_edge = np.full(num_nodes, -1, dtype=np.int64)
    prev_pin = np.full(num_nodes, -1, dtype=np.int64)
    for net_wave, cell_wave in waves:
        for u, v, e_idx in net_wave:
            cand = arr[u] + float(arc_delays_ns[e_idx])
            if cand > arr[v]:
                arr[v] = cand
                prev_edge[v] = e_idx
                prev_pin[v] = u
        for u, v, fo in cell_wave:
            cd = fo4_scale * (0.015 + 0.006 * math.log1p(fo))
            cand = arr[u] + cd
            if cand > arr[v]:
                arr[v] = cand
                prev_edge[v] = -2
                prev_pin[v] = u
    sink_arr = arr[sinks]
    reached = sink_arr >= 0.0
    return sinks[reached], sink_arr[reached], prev_pin, prev_edge


def ndcg_at_k(true_arr: np.ndarray, pred_order: np.ndarray, k: int) -> float:
    rel = np.maximum(true_arr - true_arr.min(), 0.0)
    discounts = 1.0 / np.log2(np.arange(2, k + 2, dtype=np.float64))
    dcg = float(np.sum(rel[pred_order[:k]] * discounts))
    ideal = np.sort(rel)[::-1][:k]
    idcg = float(np.sum(ideal * discounts))
    return (dcg / idcg) if idcg > 0 else 0.0


def main():
    t_all = time.monotonic()
    print(f"[P1_FO4_START {time.strftime('%Y-%m-%d %H:%M:%S')}] scales={FO4_SCALES} models={len(MODEL_SPECS)}", flush=True)

    indexes = {}
    for mlabel, eroot in MODEL_SPECS:
        for fam in UNSEEN3:
            idx_p = eroot / fam / "prediction_index.csv"
            if idx_p.is_file():
                with idx_p.open(newline="", encoding="utf-8") as fh:
                    indexes[(mlabel, fam)] = {r["sample_id"]: eroot / fam / r["file"] for r in csv.DictReader(fh)}

    per_layout = []
    for fam in UNSEEN3:
        rows = read_manifest(MDIR / f"{fam}.csv")
        avail = [m for m, _ in MODEL_SPECS if (m, fam) in indexes]
        print(f"[FO4_FAM] {fam}: layouts={len(rows)} models={len(avail)}", flush=True)
        t_fam = time.monotonic()

        for r in rows:
            sid = r["sample_id"]
            num_nodes, sources, sinks, waves = build_dag_topology(
                r["timing_route_nodes_path"], r["timing_route_net_edges_path"]
            )
            ref_m = next((m for m in avail if sid in indexes[(m, fam)]), None)
            if ref_m is None:
                continue
            z0 = np.load(indexes[(ref_m, fam)][sid])
            y_true_ns = np.where(z0["label_mask"], z0["y_true"], 0.0).max(1).astype(np.float64)

            oracles = {}
            for fs in FO4_SCALES:
                rs_o, t_arr, t_pp, t_pe = propagate_scaled(num_nodes, sources, sinks, waves, y_true_ns, fs)
                if len(t_arr) < 50:
                    oracles[fs] = None
                    continue
                t_clk = float(np.percentile(t_arr, 95))
                t_slack = t_clk - t_arr
                o_viol = t_slack < 0.0
                o_crit = trace_critical_arcs(rs_o, t_slack, t_pp, t_pe, top_frac=0.05)
                o_ord = np.argsort(t_arr)[::-1]
                n_ep = len(t_arr)
                sets = {kf: set(o_ord[:max(1, int(math.ceil(kf * n_ep)))].tolist()) for kf in (0.01, 0.05, 0.10)}
                k5 = max(1, int(math.ceil(0.05 * n_ep)))
                o_top5_mean = float(t_arr[o_ord[:k5]].mean())
                oracles[fs] = (t_arr, t_clk, o_viol, o_crit, sets, o_top5_mean, k5)

            for mlabel in avail:
                npz_p = indexes[(mlabel, fam)].get(sid)
                if npz_p is None or not npz_p.is_file():
                    continue
                zm = np.load(npz_p)
                y_pred_ns = np.clip(np.where(zm["label_mask"], zm["y_pred"], 0.0).max(1).astype(np.float64), 0.0, None)
                for fs in FO4_SCALES:
                    orc = oracles[fs]
                    if orc is None:
                        continue
                    t_arr, t_clk, o_viol, o_crit, sets, o_top5_mean, k5 = orc
                    rs_p, p_arr, p_pp, p_pe = propagate_scaled(num_nodes, sources, sinks, waves, y_pred_ns, fs)
                    if len(p_arr) != len(t_arr):
                        continue
                    p_slack = t_clk - p_arr
                    p_viol = p_slack < 0.0
                    tp = int((p_viol & o_viol).sum())
                    fp = int((p_viol & ~o_viol).sum())
                    fn = int((~p_viol & o_viol).sum())
                    prec = tp / max(1, tp + fp)
                    rec = tp / max(1, tp + fn)
                    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

                    p_crit = trace_critical_arcs(rs_p, p_slack, p_pp, p_pe, top_frac=0.05)
                    jacc = len(p_crit & o_crit) / max(1, len(p_crit | o_crit))

                    err_ps = (p_arr - t_arr) * 1000.0
                    sst = float(((t_arr * 1000.0 - t_arr.mean() * 1000.0) ** 2).sum())
                    r2 = 1.0 - float((err_ps ** 2).sum()) / max(1e-9, sst)
                    rho = float(spearmanr(p_arr, t_arr).statistic) if np.ptp(t_arr) > 0 else float("nan")

                    p_ord = np.argsort(p_arr)[::-1]
                    n_ep = len(t_arr)
                    r1 = 100.0 * len(set(p_ord[:max(1, int(math.ceil(0.01 * n_ep)))].tolist()) & sets[0.01]) / len(sets[0.01])
                    r5 = 100.0 * len(set(p_ord[:k5].tolist()) & sets[0.05]) / len(sets[0.05])
                    r10 = 100.0 * len(set(p_ord[:max(1, int(math.ceil(0.10 * n_ep)))].tolist()) & sets[0.10]) / len(sets[0.10])
                    reg5 = (o_top5_mean - float(t_arr[p_ord[:k5]].mean())) * 1000.0
                    ndcg5 = ndcg_at_k(t_arr, p_ord, k5)

                    per_layout.append({
                        "fo4_scale": fs, "model": mlabel, "family": fam, "sample_id": sid,
                        "arr_mae_ps": float(np.abs(err_ps).mean()), "arr_r2": r2, "arr_spearman": rho,
                        "viol_f1": f1, "crit_arc_jaccard": jacc,
                        "top1pct_recall_pct": r1, "top5pct_recall_pct": r5, "top10pct_recall_pct": r10,
                        "top5pct_regret_ps": reg5, "ndcg_at_5pct": ndcg5,
                    })
        print(f"[FO4_FAM_DONE] {fam} ({time.monotonic()-t_fam:.1f}s)", flush=True)

    p_csv = OUT / "p1_fo4_sensitivity_per_layout.csv"
    with p_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(per_layout[0].keys()))
        w.writeheader()
        w.writerows(per_layout)

    mkeys = ("arr_mae_ps", "arr_r2", "arr_spearman", "viol_f1", "crit_arc_jaccard",
             "top1pct_recall_pct", "top5pct_recall_pct", "top10pct_recall_pct", "top5pct_regret_ps", "ndcg_at_5pct")
    summary = []
    for fs in FO4_SCALES:
        for mlabel, _ in MODEL_SPECS:
            fam_means = {}
            for fam in UNSEEN3:
                sub = [x for x in per_layout if x["fo4_scale"] == fs and x["model"] == mlabel and x["family"] == fam]
                if not sub:
                    continue
                rec = {"fo4_scale": fs, "model": mlabel, "family": fam, "layouts": len(sub)}
                for k in mkeys:
                    vals = [x[k] for x in sub if math.isfinite(x[k])]
                    rec[k] = round(statistics.mean(vals), 4) if vals else ""
                summary.append(rec)
                fam_means[fam] = rec
            if len(fam_means) == 3:
                mac = {"fo4_scale": fs, "model": mlabel, "family": "MACRO_UNSEEN3", "layouts": sum(fam_means[f]["layouts"] for f in UNSEEN3)}
                for k in mkeys:
                    vals = [fam_means[f][k] for f in UNSEEN3 if fam_means[f][k] != ""]
                    mac[k] = round(statistics.mean(vals), 4) if vals else ""
                summary.append(mac)

    s_csv = OUT / "p1_fo4_sensitivity_summary.csv"
    with s_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)
    print(f"[P1_FO4_ALL_DONE {time.strftime('%Y-%m-%d %H:%M:%S')}] ({time.monotonic()-t_all:.1f}s) rows={len(per_layout)} -> {s_csv}", flush=True)


if __name__ == "__main__":
    main()
