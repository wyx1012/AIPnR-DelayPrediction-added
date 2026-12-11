#!/usr/bin/env python3
"""Step 2A (P0-5): 2x2 Factorial Ablation on Unified-V2 isolating gen_mean vs gen_var.

Runs strictly matched Unified-V2 (--model-version v2 --vnode-gate --w-tail 2.0 --smooth-beta 0.25)
on N14 256-cohort across:
  - G0_cond_full : raw + c64 only (no gen branch/params)
  - G0_matched   : raw + c64 + zeroed gen [0, 0] (parameter-matched null control)
  - G1_mean_only : raw + c64 + [gen_mean, 0]
  - G2_var_only  : raw + c64 + [0, gen_var]
  - G3_both      : raw + c64 + [gen_mean, gen_var]

Also computes overall & Top-1% Tail PICP/MPIW and runs Path-CQR for every arm, then
writes reproduction/timing/phase5_unified/step2_gen_2x2/gen_factorial_summary.csv.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import pathlib
import sys
import time
import numpy as np
import torch

ROOT = pathlib.Path("/home/yxwang1/AIPnR/CLDRoute")
P5 = ROOT / "reproduction/timing/phase5_unified"
LAYOUT_N14 = ROOT / "reproduction/timing/phase3_full5080/cache/layouts"
COND_N14 = ROOT / "reproduction/timing/phase3_full5080/cache/conditioner"
GEN_N14 = ROOT / "reproduction/timing/phase4_uncertainty/cache/gen_cong"
TOPO_N14 = P5 / "cache/topo_n14"
PATH_N14 = P5 / "cache/paths_n14"
CKPT_N14 = ROOT / "reproduction/test_eval/checkpoints/n14_cong_control/ldm_Cong_control_best_gen.pt"

TR256 = ROOT / "reproduction/timing/phase3_multifamily/train_manifest.csv"
VA256 = ROOT / "reproduction/timing/phase3_multifamily/val_manifest.csv"
MDIR = ROOT / "reproduction/timing/phase3_full5080/manifests"
ALL_FAMS = ["Vortex-small", "Vortex-large", "nvdla-small", "nvdla-large", "openc910-1"]
SMALL_FAMS = ["Vortex-small", "Vortex-large", "nvdla-small", "openc910-1"]
LARGE_FAMS = ["nvdla-large"]
OUT_ROOT = P5 / "step2_gen_2x2"


def install_gen_mask(variant: str):
    """Monkey-patch UnifiedContextManager._load_gen in-memory (never touches disk cache)."""
    if variant in ("G0_cond_full", "G3_both"):
        return
    from .unified_timing import UnifiedContextManager
    orig_load_gen = UnifiedContextManager._load_gen

    def masked_load_gen(self, row: dict) -> torch.Tensor:
        g = orig_load_gen(self, row).clone()
        # g shape: [1, 2, H, W] where ch 0 = gen_mean, ch 1 = gen_var
        if variant == "G0_matched":
            g.zero_()
        elif variant == "G1_mean_only":
            g[:, 1].zero_()
        elif variant == "G2_var_only":
            g[:, 0].zero_()
        else:
            raise ValueError(f"Unknown gen variant: {variant}")
        return g

    UnifiedContextManager._load_gen = masked_load_gen


def eval_tail_picp_from_exports(eval_dir: pathlib.Path) -> dict:
    """Compute uncalibrated overall and Top-1% high-delay tail PICP & MPIW across exported NPZs."""
    idx_path = eval_dir / "prediction_index.csv"
    if not idx_path.is_file():
        return {}
    with idx_path.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    all_hit = all_cnt = 0
    all_w = 0.0
    tail_hit = tail_cnt = 0
    tail_w = 0.0
    for r in rows:
        z = np.load(eval_dir / r["file"])
        yt = z["y_true"]
        q10 = z["q10"]
        q90 = z["q90"]
        m = z["label_mask"]
        inside = (yt >= q10) & (yt <= q90)
        width = q90 - q10
        all_hit += int(inside[m].sum())
        all_cnt += int(m.sum())
        all_w += float(width[m].sum())

        counts = m.sum(1)
        valid_e = counts > 0
        if valid_e.any():
            scores = np.where(m, yt, 0.0).sum(1)[valid_e] / counts[valid_e]
            k = max(1, math.ceil(len(scores) / 100))
            thresh = np.partition(scores, len(scores) - k)[len(scores) - k]
            tail_rows = np.zeros(len(yt), dtype=bool)
            tail_rows[np.flatnonzero(valid_e)[scores >= thresh]] = True
            tm = m & tail_rows[:, None]
            tail_hit += int(inside[tm].sum())
            tail_cnt += int(tm.sum())
            tail_w += float(width[tm].sum())
    return {
        "raw_picp_all_pct": 100.0 * all_hit / max(all_cnt, 1),
        "raw_mpiw_all_ps": 1000.0 * all_w / max(all_cnt, 1),
        "raw_tail_picp_pct": 100.0 * tail_hit / max(tail_cnt, 1),
        "raw_tail_mpiw_ps": 1000.0 * tail_w / max(tail_cnt, 1),
    }


def run_worker(variant: str, seed: int, role: str = "full"):
    install_gen_mask(variant)
    from . import unified_timing, path_cqr

    out_dir = OUT_ROOT / f"s{seed}_{variant}"
    smode = "cond_full" if variant == "G0_cond_full" else "cond_gen"
    all_eval_flags = []
    for f in ALL_FAMS:
        all_eval_flags.extend(["--eval-manifest", str(MDIR / f"{f}.csv")])

    target_fams = SMALL_FAMS if role == "train_small" else LARGE_FAMS if role == "eval_large" else ALL_FAMS
    missing_fams = [
        f for f in target_fams
        if not ((out_dir / "eval" / f / "timing_summary.json").is_file()
                and (out_dir / "eval" / f / "prediction_index.csv").is_file())
    ]

    trained_done = (out_dir / "checkpoint_best.pt").is_file() and (out_dir / "train_history.json").is_file()
    if role == "eval_large" and not trained_done:
        raise RuntimeError(f"eval_large called before training finished in {out_dir}")

    if missing_fams:
        ev_flags = []
        for f in missing_fams:
            ev_flags.extend(["--eval-manifest", str(MDIR / f"{f}.csv")])
        argv = [
            "unified_timing",
            "--model-version", "v2", "--vnode-gate",
            "--manifest", str(TR256), "--manifest", str(VA256),
            *ev_flags, "--output-dir", str(out_dir),
            "--spatial-mode", smode, "--residual-mode", "elmore",
            "--context-checkpoint", str(CKPT_N14),
            "--layout-cache-dir", str(LAYOUT_N14),
            "--context-cache-dir", str(COND_N14),
            "--topo-cache-dir", str(TOPO_N14),
            "--path-cache-dir", str(PATH_N14),
            "--epochs", "15", "--width", "64", "--layers", "2", "--batch-edges", "32768",
            "--lr", "0.001", "--w-tail", "2.0", "--smooth-beta", "0.25", "--seed", str(seed),
            "--export-predictions",
        ]
        if role == "full":
            argv.append("--cache-context-in-memory")
        if smode == "cond_gen":
            argv.extend(["--gen-cache-dir", str(GEN_N14)])
        if trained_done:
            argv.append("--eval-only")
        args_ut = unified_timing.build_parser().parse_args(argv[1:])
        unified_timing.setup(args_ut.seed, "cuda:0" if torch.cuda.is_available() else "cpu")
        unified_timing.train_and_eval(args_ut)

    if role in ("full", "eval_large"):
        cqr_dir = OUT_ROOT / f"s{seed}_{variant}_path_cqr"
        if not (cqr_dir / "path_cqr_summary.json").is_file():
            argv_cqr = [
                "path_cqr",
                "--model-kind", "unified",
                "--checkpoint", str(out_dir / "checkpoint_best.pt"),
                "--val-manifest", str(VA256), *all_eval_flags,
                "--output-dir", str(cqr_dir),
                "--layout-cache-dir", str(LAYOUT_N14),
                "--context-cache-dir", str(COND_N14),
                "--context-checkpoint", str(CKPT_N14),
                "--topo-cache-dir", str(TOPO_N14),
                "--max-path-layouts-eval", "10", "--few-shot-cal-layouts", "3",
            ]
            if smode == "cond_gen":
                argv_cqr.extend(["--gen-cache-dir", str(GEN_N14)])
            sys.argv = argv_cqr
            path_cqr.main()

        if all((out_dir / "eval" / f / "prediction_index.csv").is_file() for f in ALL_FAMS):
            tail_stats = {f: eval_tail_picp_from_exports(out_dir / "eval" / f) for f in ALL_FAMS}
            tmp_t = out_dir / "tail_picp_summary.tmp.json"
            tmp_t.write_text(json.dumps(tail_stats, indent=2), encoding="utf-8")
            tmp_t.replace(out_dir / "tail_picp_summary.json")


def aggregate_all(variants: list[str], seeds: list[int]):
    rows = []
    for seed in seeds:
        for var in variants:
            out_dir = OUT_ROOT / f"s{seed}_{var}"
            tail_file = out_dir / "tail_picp_summary.json"
            tail_data = json.loads(tail_file.read_text(encoding="utf-8")) if tail_file.is_file() else {}
            cqr_file = OUT_ROOT / f"s{seed}_{var}_path_cqr" / "path_cqr_summary.json"
            cqr_data = json.loads(cqr_file.read_text(encoding="utf-8")) if cqr_file.is_file() else {}
            for fam in ALL_FAMS:
                ts_file = out_dir / "eval" / fam / "timing_summary.json"
                if not ts_file.is_file():
                    continue
                ts = json.loads(ts_file.read_text(encoding="utf-8"))
                ov = ts["scopes"]["overall"]
                az = ts["scopes"]["all_zero"]
                lw = ts["scopes"]["long_wire"]
                eq = ts.get("edge_q_raw") or {}
                td = tail_data.get(fam, {})
                cd = cqr_data.get(fam, {}) if isinstance(cqr_data, dict) else {}
                po = cd.get("path_overall", {}) if isinstance(cd, dict) else {}
                fs3 = cd.get("few_shot_3", {}) if isinstance(cd, dict) else {}
                rows.append({
                    "seed": seed, "variant": var, "family": fam,
                    "mae_ps": ov["mae_ps"], "rmse_ps": ov["rmse_ps"], "r2": ov["r2"],
                    "top1_pct": 100.0 * ov["top1_recall"],
                    "lw_r2": lw["r2"], "az_mae_ps": az["mae_ps"],
                    "raw_cov80_pct": 100.0 * eq["cov_80_all"] if eq.get("cov_80_all") is not None else None,
                    "raw_width_ps": eq.get("width_ps_all"),
                    "tail_picp_pct": td.get("raw_tail_picp_pct"),
                    "tail_mpiw_ps": td.get("raw_tail_mpiw_ps"),
                    "cqr_edge_cov_pct": 100.0 * cd["edge_cal_cov_80"] if cd.get("edge_cal_cov_80") is not None else None,
                    "cqr_top1_cov_pct": 100.0 * cd["top1_cal_cov_80"] if cd.get("top1_cal_cov_80") is not None else None,
                    "cqr_edge_width_ps": cd.get("edge_cal_width_ps"),
                    "path_cqr_cov_pct": 100.0 * po["path_scale_cqr_cov_80"] if po.get("path_scale_cqr_cov_80") is not None else None,
                    "path_cqr_width_ps": po.get("path_scale_cqr_width_ps"),
                    "path_fs3_cov_pct": 100.0 * fs3["path_scale_cqr_cov_80"] if fs3.get("path_scale_cqr_cov_80") is not None else None,
                })
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    if rows:
        csv_path = OUT_ROOT / "gen_factorial_summary.csv"
        tmp_csv = OUT_ROOT / "gen_factorial_summary.tmp.csv"
        with tmp_csv.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        tmp_csv.replace(csv_path)
        print(f"AGGREGATED {len(rows)} rows -> {csv_path}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--worker", action="store_true", help="Run a single (variant, seed) arm inside current process")
    p.add_argument("--role", choices=("full", "train_small", "eval_large"), default="full")
    p.add_argument("--mode", choices=("full", "train_small", "watch_large"), default="full")
    p.add_argument("--variant", default="G0_cond_full")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    args = p.parse_args()

    variants = ["G0_cond_full", "G0_matched", "G1_mean_only", "G2_var_only", "G3_both"]
    if args.worker:
        run_worker(args.variant, args.seed, role=args.role)
        return

    import os, subprocess
    py = str(ROOT / ".venv-gpu03/bin/python")
    t0 = time.monotonic()

    if args.mode == "watch_large":
        done_arms = set()
        total = len(args.seeds) * len(variants)
        while len(done_arms) < total:
            did_work = False
            for seed in args.seeds:
                for var in variants:
                    key = (seed, var)
                    if key in done_arms:
                        continue
                    out_dir = OUT_ROOT / f"s{seed}_{var}"
                    cqr_done = (OUT_ROOT / f"s{seed}_{var}_path_cqr" / "path_cqr_summary.json").is_file()
                    all_fams_done = all(
                        (out_dir / "eval" / f / "timing_summary.json").is_file()
                        and (out_dir / "eval" / f / "prediction_index.csv").is_file()
                        for f in ALL_FAMS
                    )
                    tail_done = (out_dir / "tail_picp_summary.json").is_file()
                    if all_fams_done and cqr_done and tail_done:
                        done_arms.add(key)
                        continue
                    trained_done = (out_dir / "checkpoint_best.pt").is_file() and (out_dir / "train_history.json").is_file()
                    small_done = all(
                        (out_dir / "eval" / f / "timing_summary.json").is_file()
                        and (out_dir / "eval" / f / "prediction_index.csv").is_file()
                        for f in SMALL_FAMS
                    )
                    if not (trained_done and small_done):
                        continue
                    subprocess.run(["git", "diff", "--exit-code", "HEAD", "--"], cwd=ROOT, check=True)
                    log_p = out_dir / "eval_large.log"
                    print(f"[WATCH_LARGE LAUNCH {time.strftime('%Y-%m-%d %H:%M:%S')}] s{seed}_{var}", flush=True)
                    env = os.environ.copy()
                    env["PYTHONPATH"] = str(ROOT)
                    env["PYTHONUNBUFFERED"] = "1"
                    cmd = [py, "-m", "src.timing.run_step2_v2_gen2x2", "--worker", "--role", "eval_large", "--variant", var, "--seed", str(seed)]
                    with log_p.open("w", encoding="utf-8") as fh:
                        rc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=fh, stderr=subprocess.STDOUT).returncode
                    if rc != 0:
                        raise RuntimeError(f"eval_large failed s{seed}_{var} rc={rc}")
                    aggregate_all(variants, args.seeds)
                    done_arms.add(key)
                    did_work = True
                    print(f"[WATCH_LARGE DONE {time.strftime('%Y-%m-%d %H:%M:%S')}] s{seed}_{var} ({len(done_arms)}/{total})", flush=True)
            if len(done_arms) < total and not did_work:
                time.sleep(30)
        print(f"STEP2A_EVAL_LARGE_COMPLETE in {time.monotonic() - t0:.1f}s", flush=True)
        return

    role = "train_small" if args.mode == "train_small" else "full"
    for seed in args.seeds:
        for var in variants:
            out_dir = OUT_ROOT / f"s{seed}_{var}"
            target_fams = SMALL_FAMS if role == "train_small" else ALL_FAMS
            already = (
                all((out_dir / "eval" / f / "timing_summary.json").is_file() for f in target_fams)
                and (role == "train_small" or (OUT_ROOT / f"s{seed}_{var}_path_cqr" / "path_cqr_summary.json").is_file())
            )
            if already:
                continue
            subprocess.run(["git", "diff", "--exit-code", "HEAD", "--"], cwd=ROOT, check=True)
            log_p = out_dir / "controller.log"
            log_p.parent.mkdir(parents=True, exist_ok=True)
            print(f"[LAUNCH {time.strftime('%Y-%m-%d %H:%M:%S')}] mode={args.mode} seed={seed} variant={var}", flush=True)
            env = os.environ.copy()
            env["PYTHONPATH"] = str(ROOT)
            env["PYTHONUNBUFFERED"] = "1"
            cmd = [py, "-m", "src.timing.run_step2_v2_gen2x2", "--worker", "--role", role, "--variant", var, "--seed", str(seed)]
            with log_p.open("a", encoding="utf-8") as fh:
                rc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=fh, stderr=subprocess.STDOUT).returncode
            if rc != 0:
                raise RuntimeError(f"Failed s{seed}_{var} rc={rc}")
            aggregate_all(variants, args.seeds)
            print(f"[DONE   {time.strftime('%Y-%m-%d %H:%M:%S')}] seed={seed} variant={var}", flush=True)
    print(f"STEP2A_GEN_2X2_COMPLETE in {time.monotonic() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
