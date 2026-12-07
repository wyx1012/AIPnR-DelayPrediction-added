#!/usr/bin/env python3
"""Aggregate all Phase 5 (Plan B) JSON and CSV summaries into clean CSVs + summary JSON."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import statistics


N14_FAMS = ("Vortex-small", "Vortex-large", "nvdla-small", "nvdla-large", "openc910-1")
N28_FAMS = ("RISCY-a", "RISCY-FPU-a", "zero-riscy-a")


def _load_json(p: Path) -> dict | None:
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


def _extract_scopes(summary: dict) -> dict:
    sc = summary.get("scopes", {})
    ov = sc.get("overall", {})
    lw = sc.get("long_wire", {})
    hf = sc.get("high_fanout", {})
    pos = sc.get("positive_delay", {})
    az = sc.get("all_zero", {})
    eq = summary.get("edge_q_raw") or {}
    return {
        "mae_ps": ov.get("mae_ps"),
        "rmse_ps": ov.get("rmse_ps"),
        "r2": ov.get("r2"),
        "top1_pct": 100.0 * ov["top1_recall"] if ov.get("top1_recall") is not None else None,
        "lw_r2": lw.get("r2"),
        "lw_top1_pct": 100.0 * lw["top1_recall"] if lw.get("top1_recall") is not None else None,
        "hf_r2": hf.get("r2"),
        "pos_r2": pos.get("r2"),
        "pos_top1_pct": 100.0 * pos["top1_recall"] if pos.get("top1_recall") is not None else None,
        "az_mae_ps": az.get("mae_ps"),
        "log1p_r2": summary.get("log1p_r2"),
        "raw_cov80_pct": 100.0 * eq["cov_80_all"] if eq.get("cov_80_all") is not None else None,
        "raw_width_ps": eq.get("width_ps_all"),
    }


def collect_n14_256(p5: Path) -> list[dict]:
    rows = []
    unified_runs = [
        ("Unified_HeteroDAG", "none", 42, p5 / "n14_256_unified/s42_none"),
        ("Unified_HeteroDAG", "cond_gen", 42, p5 / "n14_256_unified/s42_cond_gen"),
        ("Unified_HeteroDAG", "cond_gen", 43, p5 / "n14_256_unified/s43_cond_gen"),
        ("Unified_HeteroDAG", "cond_gen", 44, p5 / "n14_256_unified/s44_cond_gen"),
        ("Unified_HeteroDAG", "cond_full", 42, p5 / "n14_256_unified/s42_cond_full"),
    ]
    for model, smode, seed, rdir in unified_runs:
        for fam in N14_FAMS:
            d = _load_json(rdir / "eval" / fam / "timing_summary.json")
            if d is not None:
                rows.append({"suite": "n14_256", "model": model, "spatial_mode": smode, "seed": seed, "target": fam, **_extract_scopes(d)})

    for arch in ("circuitnet_gnn", "timing_gcn", "prerout_gnn"):
        for smode in ("none", "cond_gen"):
            rdir = p5 / "n14_256_baselines" / f"{arch}_{smode}_s42"
            for fam in N14_FAMS:
                d = _load_json(rdir / "eval" / fam / "timing_summary.json")
                if d is not None:
                    rows.append({"suite": "n14_256", "model": arch, "spatial_mode": smode, "seed": 42, "target": fam, **_extract_scopes(d)})
    return rows


def collect_n14_8020(p5: Path) -> list[dict]:
    rows = []
    for model in ("unified", "circuitnet_gnn", "timing_gcn", "prerout_gnn"):
        for smode in ("none", "cond_gen"):
            rdir = p5 / "n14_8020" / f"{model}_{smode}_s42"
            d = _load_json(rdir / "eval/test_8020/timing_summary.json")
            if d is not None:
                rows.append({"suite": "n14_8020", "model": model, "spatial_mode": smode, "seed": 42, "target": "test_8020", **_extract_scopes(d)})
    return rows


def collect_n28_lofo(p5: Path) -> list[dict]:
    rows = []
    specs = [
        ("unified", "none"),
        ("unified", "cond_nogr_mask"),
        ("unified", "cond_full"),
        ("timing_gcn", "none"),
        ("timing_gcn", "cond_full"),
        ("prerout_gnn", "none"),
        ("prerout_gnn", "cond_full"),
    ]
    for fam in N28_FAMS:
        for model, smode in specs:
            rdir = p5 / "n28_lofo" / fam / f"{model}_{smode}_s42"
            d = _load_json(rdir / "eval/place_test/timing_summary.json")
            if d is not None:
                rows.append({"suite": "n28_lofo", "model": model, "spatial_mode": smode, "seed": 42, "target": fam, **_extract_scopes(d)})
    return rows


def collect_path_cqr(p5: Path) -> list[dict]:
    rows = []
    for label, sub in (("Unified_s42", "unified_path_cqr"), ("P4_CD_quantile_gen_v2", "p4_path_cqr_v2")):
        d = _load_json(p5 / sub / "path_cqr_summary.json")
        if not d:
            continue
        for fam, fd in d.items():
            po = fd.get("path_overall", {})
            fs = fd.get("few_shot_3") or {}
            rows.append({
                "model": label,
                "family": fam,
                "edge_raw_cov_pct": 100.0 * fd["edge_raw_cov_80"],
                "edge_cal_cov_pct": 100.0 * fd["edge_cal_cov_80"],
                "edge_cal_width_ps": fd["edge_cal_width_ps"],
                "pos_cal_cov_pct": 100.0 * fd["pos_cal_cov_80"],
                "path_uncal_cov_pct": 100.0 * po["mc_uncal_cov_80"],
                "path_scale_cov_pct": 100.0 * po["path_scale_cqr_cov_80"],
                "path_scale_w_ps": po["path_scale_cqr_width_ps"],
                "path_add_cov_pct": 100.0 * po["path_add_cqr_cov_80"],
                "path_add_w_ps": po["path_add_cqr_width_ps"],
                "few_shot_3_scale_pct": 100.0 * fs["path_scale_cqr_cov_80"] if fs else None,
                "few_shot_3_add_pct": 100.0 * fs["path_add_cqr_cov_80"] if fs else None,
                "few_shot_3_scale_w_ps": fs.get("path_scale_cqr_width_ps") if fs else None,
            })
    return rows


def collect_closure(p5: Path) -> list[dict]:
    rows = []
    for fam in N14_FAMS:
        for mode, fname in (("wire_only", "closure_summary_wire_only.csv"), ("cell_proxy", "closure_summary_cell_proxy.csv")):
            cp = p5 / "closure_unified" / fam / fname
            if not cp.is_file():
                continue
            with cp.open(newline="", encoding="utf-8") as fh:
                for r in csv.DictReader(fh):
                    rows.append({"family": fam, "mode": mode, **r})
    return rows


def compute_summary_stats(n14_rows: list[dict], n28_rows: list[dict]) -> dict:
    # 3-seed Unified_HeteroDAG cond_gen on N14
    u3 = {}
    for fam in N14_FAMS:
        sub = [r for r in n14_rows if r["model"] == "Unified_HeteroDAG" and r["spatial_mode"] == "cond_gen" and r["target"] == fam]
        if sub:
            u3[fam] = {
                metric: {
                    "mean": statistics.mean(r[metric] for r in sub),
                    "std": statistics.stdev(r[metric] for r in sub) if len(sub) > 1 else 0.0,
                    "n": len(sub),
                }
                for metric in ("mae_ps", "r2", "top1_pct", "az_mae_ps", "raw_cov80_pct")
            }

    # 3-fold mean on N28 LOFO
    n28_avg = {}
    for model, smode in (
        ("unified", "none"), ("unified", "cond_nogr_mask"), ("unified", "cond_full"),
        ("timing_gcn", "none"), ("timing_gcn", "cond_full"),
        ("prerout_gnn", "none"), ("prerout_gnn", "cond_full"),
    ):
        sub = [r for r in n28_rows if r["model"] == model and r["spatial_mode"] == smode]
        if sub:
            n28_avg[f"{model}/{smode}"] = {
                metric: statistics.mean(r[metric] for r in sub)
                for metric in ("mae_ps", "r2", "top1_pct", "az_mae_ps", "lw_r2")
            }
    return {"n14_unified_3seed": u3, "n28_3fold_mean": n28_avg}


def _write_csv(path: Path, rows: list[dict]):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main():
    p = argparse.ArgumentParser(description="Aggregate Phase 5 Plan B experiment summaries.")
    p.add_argument("--phase5-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    args = p.parse_args()

    n14 = collect_n14_256(args.phase5_dir)
    n8020 = collect_n14_8020(args.phase5_dir)
    n28 = collect_n28_lofo(args.phase5_dir)
    cqr = collect_path_cqr(args.phase5_dir)
    clos = collect_closure(args.phase5_dir)
    stats = compute_summary_stats(n14, n28)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(args.out_dir / "n14_256_metrics.csv", n14)
    _write_csv(args.out_dir / "n14_8020_metrics.csv", n8020)
    _write_csv(args.out_dir / "n28_lofo_metrics.csv", n28)
    _write_csv(args.out_dir / "path_cqr_metrics.csv", cqr)
    _write_csv(args.out_dir / "closure_metrics.csv", clos)
    (args.out_dir / "phase5_aggregate_stats.json").write_text(
        json.dumps(stats, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )
    print(
        f"Aggregated: n14_256={len(n14)}, n14_8020={len(n8020)}, n28_lofo={len(n28)}, "
        f"path_cqr={len(cqr)}, closure={len(clos)} -> {args.out_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
