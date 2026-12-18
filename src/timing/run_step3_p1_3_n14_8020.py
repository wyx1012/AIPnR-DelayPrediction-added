#!/usr/bin/env python3
"""Step 3 P1-3: N14 80/20 Multi-Seed (42, 43, 44) Unified-V2 Completion Queue.

Completes missing runs in `phase5_unified/n14_8020/` under identical Unified-V2
hyperparameters (`--model-version v2 --vnode-gate --epochs 12 --width 64 --layers 2
--batch-edges 32768 --lr 0.001 --w-tail 2.0 --smooth-beta 0.25`):
  - Already done: `unified_v2_none_s42`, `unified_v2_cond_gen_s42`
  - Queued here (s42 cond_full first, then seeds 43 & 44 across {cond_full, cond_gen, none})

Also calls `sync_gpu04_nvdla_large()` between runs so GPU04 Full-5069 baselines get
evaluated cleanly on `nvdla-large`.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import pathlib
import subprocess
import time

ROOT = pathlib.Path("/home/yxwang1/AIPnR/CLDRoute")
PY = str(ROOT / ".venv-gpu03/bin/python")
P5 = ROOT / "reproduction/timing/phase5_unified"

SPLITS = P5 / "splits_8020"
TR_8020 = SPLITS / "train_8020.csv"
VA_8020 = SPLITS / "val_8020.csv"
TE_8020 = SPLITS / "test_8020.csv"

LAYOUT_N14 = ROOT / "reproduction/timing/phase3_full5080/cache/layouts"
COND_N14 = ROOT / "reproduction/timing/phase3_full5080/cache/conditioner"
GEN_N14 = ROOT / "reproduction/timing/phase4_uncertainty/cache/gen_cong"
TOPO_N14 = P5 / "cache/topo_n14"
PATH_N14 = P5 / "cache/paths_n14"
CKPT_N14 = ROOT / "reproduction/test_eval/checkpoints/n14_cong_control/ldm_Cong_control_best_gen.pt"

OUT_8020 = P5 / "n14_8020"


def _git_clean():
    subprocess.run(["git", "diff", "--exit-code", "HEAD", "--"], cwd=ROOT, check=True)


def run_cmd(cmd: list[str], log_p: pathlib.Path, label: str):
    log_p.parent.mkdir(parents=True, exist_ok=True)
    _git_clean()
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT)
    env["PYTHONUNBUFFERED"] = "1"
    t0 = time.monotonic()
    print(f"[LAUNCH {time.strftime('%Y-%m-%d %H:%M:%S')}] {label}", flush=True)
    with log_p.open("w", encoding="utf-8") as fh:
        rc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=fh, stderr=subprocess.STDOUT).returncode
    _git_clean()
    if rc != 0:
        raise RuntimeError(f"Failed {label} rc={rc}:\n{log_p.read_text(errors='replace')[-1500:]}")
    print(f"[DONE   {time.strftime('%Y-%m-%d %H:%M:%S')}] {label} ({time.monotonic()-t0:.1f}s)", flush=True)


def run_8020(seeds: list[int]):
    from .run_step3_gpu03 import sync_gpu04_nvdla_large

    modes = ("cond_full", "cond_gen", "none")
    for seed in seeds:
        for smode in modes:
            sync_gpu04_nvdla_large()
            out_dir = OUT_8020 / f"unified_v2_{smode}_s{seed}"
            tf = out_dir / "eval/test_8020/timing_summary.json"
            if tf.is_file():
                continue

            cmd = [
                PY, "-m", "src.timing.unified_timing",
                "--model-version", "v2", "--vnode-gate",
                "--manifest", str(TR_8020), "--manifest", str(VA_8020),
                "--eval-manifest", str(TE_8020),
                "--output-dir", str(out_dir),
                "--spatial-mode", smode, "--residual-mode", "elmore",
                "--layout-cache-dir", str(LAYOUT_N14),
                "--topo-cache-dir", str(TOPO_N14),
                "--path-cache-dir", str(PATH_N14),
                "--epochs", "12", "--width", "64", "--layers", "2",
                "--batch-edges", "32768", "--lr", "0.001",
                "--w-tail", "2.0", "--smooth-beta", "0.25",
                "--seed", str(seed), "--export-predictions",
            ]
            if smode in ("cond_full", "cond_gen"):
                cmd.extend(["--context-checkpoint", str(CKPT_N14), "--context-cache-dir", str(COND_N14)])
            if smode == "cond_gen":
                cmd.extend(["--gen-cache-dir", str(GEN_N14)])
            if (out_dir / "checkpoint_best.pt").is_file() and (out_dir / "train_history.json").is_file():
                cmd.append("--eval-only")

            run_cmd(cmd, out_dir / "run.log", f"P1-3 N14-8020 unified_v2 {smode} s{seed}")
            aggregate_8020(seeds)

    sync_gpu04_nvdla_large()
    aggregate_8020(seeds)


def aggregate_8020(seeds: list[int]):
    rows = []
    for seed in seeds:
        for smode in ("none", "cond_full", "cond_gen"):
            tf = OUT_8020 / f"unified_v2_{smode}_s{seed}/eval/test_8020/timing_summary.json"
            if not tf.is_file():
                continue
            ts = json.loads(tf.read_text(encoding="utf-8"))
            ov = ts["scopes"]["overall"]
            pos = ts["scopes"]["positive_delay"]
            az = ts["scopes"]["all_zero"]
            lw = ts["scopes"]["long_wire"]
            eq = ts.get("edge_q_raw") or {}
            rows.append({
                "seed": seed,
                "spatial_mode": smode,
                "mae_ps": ov["mae_ps"],
                "rmse_ps": ov["rmse_ps"],
                "r2": ov["r2"],
                "top1_pct": 100.0 * ov["top1_recall"],
                "pos_r2": pos["r2"],
                "lw_r2": lw["r2"],
                "az_mae_ps": az["mae_ps"],
                "raw_cov80_pct": 100.0 * eq["cov_80_all"] if eq.get("cov_80_all") is not None else None,
                "raw_width_ps": eq.get("width_ps_all"),
            })
    if rows:
        cp = OUT_8020 / "n14_8020_v2_3seed_summary.csv"
        tmp = OUT_8020 / "n14_8020_v2_3seed_summary.tmp.csv"
        with tmp.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        tmp.replace(cp)
        print(f"AGGREGATED P1-3 80/20 {len(rows)} rows -> {cp}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    args = p.parse_args()
    run_8020(args.seeds)
    print("STEP3_P1_3_N14_8020_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
