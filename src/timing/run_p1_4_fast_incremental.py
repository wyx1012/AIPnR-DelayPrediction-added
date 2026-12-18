#!/usr/bin/env python3
"""Fast 8-worker incremental P1-4 closure (reusing verified full5069 rows) + parallel bootstrap."""

from __future__ import annotations

import concurrent.futures
import csv
import math
import pathlib
import subprocess
import time

import numpy as np
from scipy.stats import spearmanr

from . import run_step3_p1_4_full_closure as p14
from .phase4_closure import build_dag_topology, propagate_arrival, trace_critical_arcs
from .runtime import read_manifest

ROOT = p14.ROOT
OUT_CLOSURE = p14.OUT_CLOSURE
OUT_BOOT = p14.OUT_BOOT

METRIC_KEYS = [
    "arr_mae_ps", "arr_r2", "arr_spearman", "wns_abs_err_ps", "tns_rel_err",
    "viol_precision", "viol_recall", "viol_f1", "crit_arc_jaccard",
    "wns_gain_pct", "tns_gain_pct", "top1_ep_regret_ps", "top5pct_ep_regret_ps", "top5pct_ep_recall_pct",
]


def _eval_8020_layout(task):
    row, fam, specs_list = task
    sid = row["sample_id"]
    nodes_p = row.get("timing_route_nodes_path") or row["timing_nodes_path"]
    edges_p = row.get("timing_route_net_edges_path") or row["timing_net_edges_path"]

    # Build model -> npz path for this layout
    model_npz = {}
    for mlabel, _, eval_parent in specs_list:
        idx_p = eval_parent / fam / "prediction_index.csv"
        if not idx_p.is_file():
            continue
        with idx_p.open(newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                if r["sample_id"] == sid:
                    model_npz[mlabel] = eval_parent / fam / r["file"]
                    break
    if not model_npz:
        return [], []

    num_nodes, sources, sinks, waves = build_dag_topology(nodes_p, edges_p)
    first_npz = next(iter(model_npz.values()))
    if not first_npz.is_file():
        return [], []
    z0 = np.load(first_npz)
    mask0 = z0["label_mask"]
    y_true_ns = np.clip(np.where(mask0, z0["y_true"], 0.0).max(1).astype(np.float64), 0.0, None)

    oracles = {}
    k_fracs = (0.01, 0.05, 0.10, 0.20)
    for cp in (False, True):
        _, t_arr, _, _ = propagate_arrival(num_nodes, sources, sinks, waves, y_true_ns, cell_proxy=cp)
        if len(t_arr) == 0:
            oracles[cp] = None
            continue
        t_clk_ns = float(np.percentile(t_arr, 90))
        o_slack = t_clk_ns - t_arr
        o_wns = float(min(0.0, o_slack.min())) * 1000.0
        o_tns = float(np.minimum(0.0, o_slack).sum()) * 1000.0
        o_viol = o_slack < 0.0
        rs_o, _, o_pp, o_pe = propagate_arrival(num_nodes, sources, sinks, waves, y_true_ns, cell_proxy=cp)
        o_crit = trace_critical_arcs(rs_o, o_slack, o_pp, o_pe, top_frac=0.05)
        o_order = np.argsort(t_arr)[::-1]
        top_sets, top_means = {}, {}
        for kf in k_fracs:
            kk = max(1, int(math.ceil(kf * len(t_arr))))
            idx_k = o_order[:kk]
            top_sets[kf] = set(idx_k.tolist())
            top_means[kf] = float(t_arr[idx_k].mean())
        oracles[cp] = (t_arr, t_clk_ns, o_wns, o_tns, o_viol, o_crit, top_sets, top_means, float(t_arr.max()))

    pl_out, reg_out = [], []
    for mlabel, npz_p in model_npz.items():
        if not npz_p.is_file():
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

            p_order = np.argsort(p_arr)[::-1]
            top1_regret_ps = (o_max_arr - float(t_arr[p_order[0]])) * 1000.0
            k5 = max(1, int(math.ceil(0.05 * len(t_arr))))
            p_top5 = p_order[:k5]
            top5_regret_ps = (top_means[0.05] - float(t_arr[p_top5].mean())) * 1000.0
            top5_rec = 100.0 * len(set(p_top5.tolist()) & top_sets[0.05]) / len(top_sets[0.05])

            pl_out.append({
                "cohort": "n14_8020", "family": fam, "model": mlabel,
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
                reg_out.append({
                    "cohort": "n14_8020", "family": fam, "model": mlabel,
                    "cell_proxy": int(cp), "sample_id": sid,
                    "k_pct": int(round(kf * 100)),
                    "ep_recall_pct": 100.0 * len(set(pk.tolist()) & top_sets[kf]) / len(top_sets[kf]),
                    "ep_mean_regret_ps": (top_means[kf] - float(t_arr[pk].mean())) * 1000.0,
                })
    return pl_out, reg_out


def main():
    p14._git_clean()
    t0 = time.monotonic()

    # Load verified full5069 rows from backup/existing CSVs
    pl_p = OUT_CLOSURE / "p1_4_full_closure_per_layout.csv"
    reg_p = OUT_CLOSURE / "p1_4_regret_curve_summary.csv"
    pl_bak = OUT_CLOSURE / "p1_4_full_closure_per_layout.csv.bak"
    reg_bak = OUT_CLOSURE / "p1_4_regret_curve_summary.csv.bak"
    src_pl = pl_bak if pl_bak.is_file() else pl_p
    src_reg = reg_bak if reg_bak.is_file() else reg_p

    existing_full5069_pl = []
    with src_pl.open(newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["cohort"] != "full5069":
                continue
            conv = {
                "cohort": r["cohort"], "family": r["family"], "model": r["model"],
                "cell_proxy": int(r["cell_proxy"]), "sample_id": r["sample_id"],
                "endpoints": int(r["endpoints"]),
            }
            for k in METRIC_KEYS:
                conv[k] = float(r[k]) if r[k] not in ("", "None", None) else None
            existing_full5069_pl.append(conv)

    existing_full5069_reg = []
    with src_reg.open(newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["cohort"] != "full5069":
                continue
            existing_full5069_reg.append({
                "cohort": r["cohort"], "cell_proxy": int(r["cell_proxy"]),
                "model": r["model"], "family": r["family"],
                "k_pct": int(r["k_pct"]), "layouts": int(r["layouts"]),
                "ep_recall_pct": float(r["ep_recall_pct"]),
                "ep_mean_regret_ps": float(r["ep_mean_regret_ps"]),
            })

    assert len(existing_full5069_pl) == 5152, f"unexpected full5069 pl count: {len(existing_full5069_pl)}"
    assert len(existing_full5069_reg) == 560, f"unexpected full5069 reg count: {len(existing_full5069_reg)}"
    print(f"[INC_LOAD] preserved full5069 pl={len(existing_full5069_pl)} reg_sum={len(existing_full5069_reg)}", flush=True)

    specs, _ = p14._closure_specs(include_8020=True)
    n14_specs = [(m, c, d) for m, c, d in specs if c == "n14_8020"]
    print(f"[INC_8020_MODELS] count={len(n14_specs)}: {[m for m,_,_ in n14_specs]}", flush=True)

    rows_8020 = [r for r in read_manifest(p14.TE_8020) if r["split"] in ("val", "test")]
    tasks = [(r, "test_8020", n14_specs) for r in rows_8020]

    new_pl, new_reg = [], []
    with concurrent.futures.ProcessPoolExecutor(max_workers=8) as ex:
        for i, (pl_r, reg_r) in enumerate(ex.map(_eval_8020_layout, tasks), 1):
            new_pl.extend(pl_r)
            new_reg.extend(reg_r)
            if i % 16 == 0 or i == len(tasks):
                print(f"[INC_8020_PROGRESS] {i}/{len(tasks)} layouts ({time.monotonic()-t0:.1f}s)", flush=True)

    all_pl = existing_full5069_pl + new_pl
    p14._write_csv(pl_p, list(all_pl[0].keys()), all_pl)

    # Re-aggregate full closure summary cleanly
    summary_rows = []
    groups = sorted({(r["cohort"], r["cell_proxy"], r["model"], r["family"]) for r in all_pl})
    for cohort, cp, mlabel, fam in groups:
        sub = [r for r in all_pl if (r["cohort"], r["cell_proxy"], r["model"], r["family"]) == (cohort, cp, mlabel, fam)]
        row = {"cohort": cohort, "cell_proxy": cp, "model": mlabel, "family": fam, "layouts": len(sub)}
        for k in METRIC_KEYS:
            vals = [r[k] for r in sub if r[k] is not None]
            row[k] = float(np.mean(vals)) if vals else None
        summary_rows.append(row)

    models_5069 = sorted({r["model"] for r in summary_rows if r["cohort"] == "full5069"})
    for cp in (0, 1):
        for mlabel in models_5069:
            for scope_name, fam_set in (("MACRO_ALL5", set(p14.ALL_FAMS)), ("MACRO_UNSEEN3", set(p14.UNSEEN_3))):
                sub = [r for r in summary_rows if r["cohort"] == "full5069" and r["cell_proxy"] == cp and r["model"] == mlabel and r["family"] in fam_set]
                if len(sub) < len(fam_set):
                    continue
                row = {"cohort": "full5069", "cell_proxy": cp, "model": mlabel, "family": scope_name, "layouts": sum(r["layouts"] for r in sub)}
                for k in METRIC_KEYS:
                    vals = [r[k] for r in sub if r[k] is not None]
                    row[k] = float(np.mean(vals)) if vals else None
                summary_rows.append(row)

    p14._write_csv(OUT_CLOSURE / "p1_4_full_closure_summary.csv", list(summary_rows[0].keys()), summary_rows)

    r_sum_8020 = []
    r_groups = sorted({(r["cohort"], r["cell_proxy"], r["model"], r["family"], r["k_pct"]) for r in new_reg})
    for cohort, cp, mlabel, fam, kp in r_groups:
        sub = [r for r in new_reg if (r["cohort"], r["cell_proxy"], r["model"], r["family"], r["k_pct"]) == (cohort, cp, mlabel, fam, kp)]
        r_sum_8020.append({
            "cohort": cohort, "cell_proxy": cp, "model": mlabel, "family": fam, "k_pct": kp,
            "layouts": len(sub),
            "ep_recall_pct": float(np.mean([r["ep_recall_pct"] for r in sub])),
            "ep_mean_regret_ps": float(np.mean([r["ep_mean_regret_ps"] for r in sub])),
        })
    all_reg_sum = sorted(existing_full5069_reg + r_sum_8020, key=lambda r: (r["cohort"], r["cell_proxy"], r["model"], r["family"], r["k_pct"]))
    p14._write_csv(reg_p, list(all_reg_sum[0].keys()), all_reg_sum)
    print(f"[INC_CLOSURE_DONE] total_pl={len(all_pl)} ({time.monotonic()-t0:.1f}s)", flush=True)

    # Now run full Paired Bootstrap (fast, reads npz + closure csv)
    p14.run_bootstrap()
    p14._git_clean()
    print(f"FAST_INC_P1_4_AND_BOOTSTRAP_COMPLETE ({time.monotonic()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()