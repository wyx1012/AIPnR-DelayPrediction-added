#!/usr/bin/env python3
"""Step 3 GPU03 Queue (RTX PRO 6000 96 GiB, strictly CUDA_VISIBLE_DEVICES=1):

Maintains zero overlap with GPU04 by owning:
  1. Watcher helper (`sync_gpu04_nvdla_large`): whenever GPU04 finishes a Full-5069
     baseline arm (`checkpoint_best.pt` + `meta.json` + 4 SMALL_FAMS), runs `nvdla-large`
     eval cleanly on GPU03 (96 GiB) and refreshes `full5069_baselines_summary.csv`.
  2. P1-2 (`step3_p1_2_v2_ablation`): Architectural net-increment ablation on N14 256
     across 3 seeds (42, 43, 44) under LOCKED `--spatial-mode cond_full --w-tail 2.0 --smooth-beta 0.25`:
       - A0_v1               : `--model-version v1`
       - A1_v2_nowave_nogate : `--model-version v2 --no-wave-sweep`
       - A2_v2_nogate        : `--model-version v2`
       (A3_v2_gated reference is already completed in Step 2A `G0_cond_full` and Step 2B `v2_cld_cond_full`.)
  3. P0-2 (`n14_5069_unified_v2`): Unified-V2 Full-5069 fair multi-seed & `cond_full` vs `cond_gen`:
       - s42_v2_cond_full, s43_v2_cond_full, s43_v2_cond_gen, s44_v2_cond_full, s44_v2_cond_gen
       (s42_v2_cond_gen already exists.)
  4. Finish `PreRoutGNN Full-5069` if still queued or run `nvdla-large` evals cleanly.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import pathlib
import subprocess
import time
from types import SimpleNamespace
import torch

ROOT = pathlib.Path("/home/yxwang1/AIPnR/CLDRoute")
PY = str(ROOT / ".venv-gpu03/bin/python")
P5 = ROOT / "reproduction/timing/phase5_unified"

LAYOUT_N14 = ROOT / "reproduction/timing/phase3_full5080/cache/layouts"
COND_N14 = ROOT / "reproduction/timing/phase3_full5080/cache/conditioner"
GEN_N14 = ROOT / "reproduction/timing/phase4_uncertainty/cache/gen_cong"
TOPO_N14 = P5 / "cache/topo_n14"
PATH_N14 = P5 / "cache/paths_n14"
CKPT_N14 = ROOT / "reproduction/test_eval/checkpoints/n14_cong_control/ldm_Cong_control_best_gen.pt"

TR256 = ROOT / "reproduction/timing/phase3_multifamily/train_manifest.csv"
VA256 = ROOT / "reproduction/timing/phase3_multifamily/val_manifest.csv"
TR5069 = ROOT / "reproduction/timing/phase3_full5080/train_verified_manifest.csv"
VA5069 = ROOT / "reproduction/timing/phase3_full5080/val_manifest.csv"
MDIR = ROOT / "reproduction/timing/phase3_full5080/manifests"

SMALL_FAMS = ["Vortex-small", "Vortex-large", "nvdla-small", "openc910-1"]
ALL_FAMS = ["Vortex-small", "Vortex-large", "nvdla-small", "nvdla-large", "openc910-1"]

OUT_P1_2 = P5 / "step3_p1_2_v2_ablation"
OUT_5069_BASE = P5 / "step3_p0_2_full5069_baselines"
OUT_5069_V2 = P5 / "n14_5069_unified_v2"


def sync_gpu04_nvdla_large():
    """Run `nvdla-large` evaluation for any completed Full-5069 baseline trained on GPU04."""
    if not OUT_5069_BASE.is_dir():
        return
    from .external_baselines import BaselineTimingWrapper, evaluate_baseline, read_manifest, setup
    from .unified_timing import UnifiedContextManager
    from .run_step3_gpu04 import aggregate_full5069

    rows_nl = read_manifest(MDIR / "nvdla-large.csv")
    did_any = False
    for arm_dir in sorted(OUT_5069_BASE.glob("s*")):
        if not arm_dir.is_dir():
            continue
        ckpt_p = arm_dir / "checkpoint_best.pt"
        meta_p = arm_dir / "meta.json"
        hist_p = arm_dir / "train_history.json"
        nl_json = arm_dir / "eval" / "nvdla-large" / "timing_summary.json"
        small_done = all((arm_dir / "eval" / f / "timing_summary.json").is_file() for f in SMALL_FAMS)
        if not (ckpt_p.is_file() and meta_p.is_file() and hist_p.is_file() and small_done) or nl_json.is_file():
            continue

        # Parse s42_timing_gcn_cond_full -> arch, smode
        parts = arm_dir.name.split("_")
        # s42_timing_gcn_none / s42_timing_gcn_cond_full / s42_prerout_gnn_cond_full
        arch = f"{parts[1]}_{parts[2]}"
        smode = "_".join(parts[3:])
        print(f"[SYNC_NL] Evaluating nvdla-large for {arm_dir.name} (arch={arch}, smode={smode})", flush=True)
        device = setup(42, "cuda:0" if torch.cuda.is_available() else "cpu")
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        ckpt_arg = CKPT_N14 if smode in ("cond_full", "cond_gen") else None
        gen_arg = GEN_N14 if smode == "cond_gen" else None
        ctx = UnifiedContextManager(smode, "n14", ckpt_arg, COND_N14, gen_arg, None, device, keep_in_memory=False)
        model = BaselineTimingWrapper(arch, 64, ctx.scale_channels, meta["max_fanout"], meta["geom_bounds"], None).to(device)
        ck = torch.load(ckpt_p, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        args_ns = SimpleNamespace(
            arch=arch, spatial_mode=smode, width=64, batch_edges=32768,
            layout_cache_dir=LAYOUT_N14, topo_cache_dir=TOPO_N14,
            context_cache_dir=COND_N14, gen_cache_dir=gen_arg, context_checkpoint=ckpt_arg,
        )
        evaluate_baseline(model, rows_nl, meta, ctx, args_ns, device, out_dir=arm_dir / "eval" / "nvdla-large")
        del model, ctx, ck
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        did_any = True
    if did_any:
        aggregate_full5069(seed=42)


def run_cmd(cmd: list[str], log_p: pathlib.Path, label: str):
    log_p.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "diff", "--exit-code", "HEAD", "--"], cwd=ROOT, check=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT)
    env["PYTHONUNBUFFERED"] = "1"
    t0 = time.monotonic()
    print(f"[LAUNCH {time.strftime('%Y-%m-%d %H:%M:%S')}] {label}", flush=True)
    with log_p.open("w", encoding="utf-8") as fh:
        rc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=fh, stderr=subprocess.STDOUT).returncode
    subprocess.run(["git", "diff", "--exit-code", "HEAD", "--"], cwd=ROOT, check=True)
    if rc != 0:
        raise RuntimeError(f"Failed {label} rc={rc}:\n{log_p.read_text(errors='replace')[-1500:]}")
    print(f"[DONE   {time.strftime('%Y-%m-%d %H:%M:%S')}] {label} ({time.monotonic()-t0:.1f}s)", flush=True)


def run_p1_2_v2_ablation(seeds: list[int]):
    """P1-2: Unified-V2 net architectural increments on N14 256 under identical cond_full & loss."""
    OUT_P1_2.mkdir(parents=True, exist_ok=True)
    eval_flags = []
    for f in ALL_FAMS:
        eval_flags.extend(["--eval-manifest", str(MDIR / f"{f}.csv")])

    variants = [
        ("A0_v1", "v1", []),
        ("A1_v2_nowave_nogate", "v2", ["--no-wave-sweep"]),
        ("A2_v2_nogate", "v2", []),
    ]

    for seed in seeds:
        for vname, mver, extra_flags in variants:
            sync_gpu04_nvdla_large()
            out_dir = OUT_P1_2 / f"s{seed}_{vname}"
            if all((out_dir / "eval" / f / "timing_summary.json").is_file() for f in ALL_FAMS):
                continue
            cmd = [
                PY, "-m", "src.timing.unified_timing",
                "--model-version", mver, *extra_flags,
                "--manifest", str(TR256), "--manifest", str(VA256),
                *eval_flags, "--output-dir", str(out_dir),
                "--spatial-mode", "cond_full", "--residual-mode", "elmore",
                "--context-checkpoint", str(CKPT_N14),
                "--layout-cache-dir", str(LAYOUT_N14),
                "--context-cache-dir", str(COND_N14),
                "--topo-cache-dir", str(TOPO_N14),
                "--path-cache-dir", str(PATH_N14),
                "--cache-context-in-memory",
                "--epochs", "15", "--width", "64", "--layers", "2", "--batch-edges", "32768",
                "--lr", "0.001", "--w-tail", "2.0", "--smooth-beta", "0.25", "--seed", str(seed),
            ]
            if (out_dir / "checkpoint_best.pt").is_file() and (out_dir / "train_history.json").is_file():
                cmd.append("--eval-only")
            run_cmd(cmd, out_dir / "run.log", f"P1-2 s{seed} {vname}")
            aggregate_p1_2(seeds)

    aggregate_p1_2(seeds)


def aggregate_p1_2(seeds: list[int]):
    rows = []
    # Include the three new variants plus the existing A3_v2_gated runs from Step 2A (G0_cond_full)
    sources = [
        ("A0_v1", lambda s: OUT_P1_2 / f"s{s}_A0_v1"),
        ("A1_v2_nowave_nogate", lambda s: OUT_P1_2 / f"s{s}_A1_v2_nowave_nogate"),
        ("A2_v2_nogate", lambda s: OUT_P1_2 / f"s{s}_A2_v2_nogate"),
        ("A3_v2_gated", lambda s: P5 / "step2_gen_2x2" / f"s{s}_G0_cond_full"),
    ]
    for seed in seeds:
        for vname, fn in sources:
            od = fn(seed)
            for fam in ALL_FAMS:
                tf = od / "eval" / fam / "timing_summary.json"
                if not tf.is_file():
                    continue
                ts = json.loads(tf.read_text(encoding="utf-8"))
                ov = ts["scopes"]["overall"]
                az = ts["scopes"]["all_zero"]
                lw = ts["scopes"]["long_wire"]
                eq = ts.get("edge_q_raw") or {}
                rows.append({
                    "seed": seed, "variant": vname, "family": fam,
                    "mae_ps": ov["mae_ps"], "rmse_ps": ov["rmse_ps"], "r2": ov["r2"],
                    "top1_pct": 100.0 * ov["top1_recall"], "lw_r2": lw["r2"], "az_mae_ps": az["mae_ps"],
                    "raw_cov80_pct": 100.0 * eq["cov_80_all"] if eq.get("cov_80_all") is not None else None,
                    "raw_width_ps": eq.get("width_ps_all"),
                })
    if rows:
        cp = OUT_P1_2 / "v2_component_ablation_summary.csv"
        tmp = OUT_P1_2 / "v2_component_ablation_summary.tmp.csv"
        with tmp.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        tmp.replace(cp)
        print(f"AGGREGATED P1-2 {len(rows)} rows -> {cp}", flush=True)


def run_unified_v2_full5069():
    """P0-2: Unified-V2 Full-5069 fair cond_full vs cond_gen & multi-seed (42, 43, 44)."""
    OUT_5069_V2.mkdir(parents=True, exist_ok=True)
    eval_flags = []
    for f in ALL_FAMS:
        eval_flags.extend(["--eval-manifest", str(MDIR / f"{f}.csv")])

    # Order puts s42_cond_full FIRST so we immediately get V2 Full-5069 cond_full vs cond_gen!
    arms = [
        (42, "cond_full"),
        (43, "cond_full"),
        (43, "cond_gen"),
        (44, "cond_full"),
        (44, "cond_gen"),
    ]
    for seed, smode in arms:
        sync_gpu04_nvdla_large()
        out_dir = OUT_5069_V2 / f"s{seed}_v2_{smode}"
        if all((out_dir / "eval" / f / "timing_summary.json").is_file() for f in ALL_FAMS):
            continue
        cmd = [
            PY, "-m", "src.timing.unified_timing",
            "--model-version", "v2", "--vnode-gate",
            "--manifest", str(TR5069), "--manifest", str(VA5069),
            *eval_flags, "--output-dir", str(out_dir),
            "--spatial-mode", smode, "--residual-mode", "elmore",
            "--context-checkpoint", str(CKPT_N14),
            "--layout-cache-dir", str(LAYOUT_N14),
            "--context-cache-dir", str(COND_N14),
            "--topo-cache-dir", str(TOPO_N14),
            "--path-cache-dir", str(PATH_N14),
            "--cache-context-in-memory",
            "--epochs", "12", "--width", "64", "--layers", "2", "--batch-edges", "32768",
            "--lr", "0.001", "--w-tail", "2.0", "--smooth-beta", "0.25", "--seed", str(seed),
            "--export-predictions",
        ]
        if smode == "cond_gen":
            cmd.extend(["--gen-cache-dir", str(GEN_N14)])
        if (out_dir / "checkpoint_best.pt").is_file() and (out_dir / "train_history.json").is_file():
            cmd.append("--eval-only")
        run_cmd(cmd, out_dir / "run.log", f"Unified-V2 Full-5069 {smode} s{seed}")
        aggregate_v2_5069()

    sync_gpu04_nvdla_large()
    aggregate_v2_5069()


def aggregate_v2_5069():
    rows = []
    for seed in (42, 43, 44):
        for smode in ("cond_full", "cond_gen"):
            od = OUT_5069_V2 / f"s{seed}_v2_{smode}"
            if not od.is_dir():
                continue
            for fam in ALL_FAMS:
                tf = od / "eval" / fam / "timing_summary.json"
                if not tf.is_file():
                    continue
                ts = json.loads(tf.read_text(encoding="utf-8"))
                ov = ts["scopes"]["overall"]
                az = ts["scopes"]["all_zero"]
                lw = ts["scopes"]["long_wire"]
                eq = ts.get("edge_q_raw") or {}
                rows.append({
                    "seed": seed, "spatial_mode": smode, "family": fam,
                    "mae_ps": ov["mae_ps"], "rmse_ps": ov["rmse_ps"], "r2": ov["r2"],
                    "top1_pct": 100.0 * ov["top1_recall"], "lw_r2": lw["r2"], "az_mae_ps": az["mae_ps"],
                    "raw_cov80_pct": 100.0 * eq["cov_80_all"] if eq.get("cov_80_all") is not None else None,
                    "raw_width_ps": eq.get("width_ps_all"),
                })
    if rows:
        cp = OUT_5069_V2 / "v2_full5069_summary.csv"
        tmp = OUT_5069_V2 / "v2_full5069_summary.tmp.csv"
        with tmp.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        tmp.replace(cp)
        print(f"AGGREGATED V2-5069 {len(rows)} rows -> {cp}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument("--skip-p1-2", action="store_true")
    p.add_argument("--skip-v2-5069", action="store_true")
    args = p.parse_args()
    if not args.skip_p1_2:
        run_p1_2_v2_ablation(args.seeds)
    if not args.skip_v2_5069:
        run_unified_v2_full5069()
    print("STEP3_GPU03_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
