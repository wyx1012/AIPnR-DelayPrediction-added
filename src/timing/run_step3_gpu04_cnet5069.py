#!/usr/bin/env python3
"""Step 3 GPU04 Extra Queue: Complete Full-5069 CircuitNet2GNN (`none, cond_full, cond_gen`)
so ALL THREE external paper baselines (CircuitNet2GNN, TimingGCN, PreRoutGNN) have 100% fair
5,069-layout comparisons against Unified-V2.

Trains & evaluates SMALL_FAMS (Vortex-small, Vortex-large, nvdla-small, openc910-1) on GPU04
(<12 GiB), leaving `nvdla-large` evaluation for GPU03 (96 GiB) via `--eval-nvdla-large` or
post-sync.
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
CKPT_N14 = ROOT / "reproduction/test_eval/checkpoints/n14_cong_control/ldm_Cong_control_best_gen.pt"

TR5069 = ROOT / "reproduction/timing/phase3_full5080/train_verified_manifest.csv"
VA5069 = ROOT / "reproduction/timing/phase3_full5080/val_manifest.csv"
MDIR = ROOT / "reproduction/timing/phase3_full5080/manifests"

SMALL_FAMS = ["Vortex-small", "Vortex-large", "nvdla-small", "openc910-1"]
ALL_FAMS = ["Vortex-small", "Vortex-large", "nvdla-small", "nvdla-large", "openc910-1"]
OUT_5069 = P5 / "step3_p0_2_full5069_baselines"


def _git_clean():
    subprocess.run(["git", "diff", "--exit-code", "HEAD", "--"], cwd=ROOT, check=True)


def run_cnet(epochs: int = 12, seed: int = 42):
    OUT_5069.mkdir(parents=True, exist_ok=True)
    eval_flags = []
    for f in SMALL_FAMS:
        eval_flags.extend(["--eval-manifest", str(MDIR / f"{f}.csv")])

    for smode in ("none", "cond_full", "cond_gen"):
        out_dir = OUT_5069 / f"s{seed}_circuitnet_gnn_{smode}"
        if all((out_dir / "eval" / f / "timing_summary.json").is_file() for f in SMALL_FAMS):
            print(f"[SKIP] {out_dir.name} already complete", flush=True)
            continue

        _git_clean()
        cmd = [
            PY, "-m", "src.timing.external_baselines",
            "--arch", "circuitnet_gnn", "--spatial-mode", smode,
            "--manifest", str(TR5069), "--manifest", str(VA5069),
            *eval_flags, "--output-dir", str(out_dir),
            "--layout-cache-dir", str(LAYOUT_N14),
            "--topo-cache-dir", str(TOPO_N14),
            "--epochs", str(epochs), "--width", "64", "--batch-edges", "32768",
            "--lr", "0.001", "--seed", str(seed),
        ]
        if smode in ("cond_full", "cond_gen"):
            cmd.extend(["--context-checkpoint", str(CKPT_N14), "--context-cache-dir", str(COND_N14)])
        if smode == "cond_gen":
            cmd.extend(["--gen-cache-dir", str(GEN_N14)])

        out_dir.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        env["PYTHONPATH"] = str(ROOT)
        env["PYTHONUNBUFFERED"] = "1"
        t0 = time.monotonic()
        print(f"[LAUNCH {time.strftime('%Y-%m-%d %H:%M:%S')}] Full-5069 circuitnet_gnn/{smode} s{seed}", flush=True)
        with (out_dir / "run.log").open("w", encoding="utf-8") as fh:
            rc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=fh, stderr=subprocess.STDOUT).returncode
        _git_clean()
        if rc != 0:
            raise RuntimeError(f"Failed circuitnet_gnn/{smode} rc={rc}:\n{(out_dir / 'run.log').read_text(errors='replace')[-1500:]}")
        print(f"[DONE   {time.strftime('%Y-%m-%d %H:%M:%S')}] Full-5069 circuitnet_gnn/{smode} ({time.monotonic()-t0:.1f}s)", flush=True)
        aggregate_all(seed=seed)

    aggregate_all(seed=seed)
    print("STEP3_GPU04_CNET5069_COMPLETE", flush=True)


def eval_nvdla_large(seed: int = 42):
    from .external_baselines import BaselineTimingWrapper, evaluate_baseline, read_manifest, setup
    from .unified_timing import UnifiedContextManager

    rows_nl = read_manifest(MDIR / "nvdla-large.csv")
    for smode in ("none", "cond_full", "cond_gen"):
        arm_dir = OUT_5069 / f"s{seed}_circuitnet_gnn_{smode}"
        ckpt_p = arm_dir / "checkpoint_best.pt"
        meta_p = arm_dir / "meta.json"
        nl_json = arm_dir / "eval" / "nvdla-large" / "timing_summary.json"
        if not (ckpt_p.is_file() and meta_p.is_file()) or nl_json.is_file():
            continue
        print(f"[NL] Evaluating nvdla-large for {arm_dir.name}", flush=True)
        device = setup(42, "cuda:0" if torch.cuda.is_available() else "cpu")
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        ckpt_arg = CKPT_N14 if smode in ("cond_full", "cond_gen") else None
        gen_arg = GEN_N14 if smode == "cond_gen" else None
        ctx = UnifiedContextManager(smode, "n14", ckpt_arg, COND_N14, gen_arg, None, device, keep_in_memory=False)
        model = BaselineTimingWrapper("circuitnet_gnn", 64, ctx.scale_channels, meta["max_fanout"], meta["geom_bounds"], None).to(device)
        ck = torch.load(ckpt_p, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        args_ns = SimpleNamespace(
            arch="circuitnet_gnn", spatial_mode=smode, width=64, batch_edges=32768,
            layout_cache_dir=LAYOUT_N14, topo_cache_dir=TOPO_N14,
            context_cache_dir=COND_N14, gen_cache_dir=gen_arg, context_checkpoint=ckpt_arg,
        )
        evaluate_baseline(model, rows_nl, meta, ctx, args_ns, device, out_dir=arm_dir / "eval" / "nvdla-large")
        del model, ctx, ck
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    aggregate_all(seed=seed)


def aggregate_all(seed: int = 42):
    rows = []
    for arch in ("circuitnet_gnn", "timing_gcn", "prerout_gnn"):
        for smode in ("none", "cond_full", "cond_gen"):
            od = OUT_5069 / f"s{seed}_{arch}_{smode}"
            if not od.is_dir():
                continue
            for fam in ALL_FAMS:
                tf = od / "eval" / fam / "timing_summary.json"
                if not tf.is_file():
                    continue
                ts = json.loads(tf.read_text(encoding="utf-8"))
                sc = ts.get("scopes") or ts.get("metrics") or {}
                ov = sc["overall"].get("micro", sc["overall"])
                az = sc["all_zero"].get("micro", sc["all_zero"])
                lw = sc["long_wire"].get("micro", sc["long_wire"])
                rows.append({
                    "seed": seed, "arch": arch, "spatial_mode": smode, "family": fam,
                    "mae_ps": ov["mae_ps"], "rmse_ps": ov["rmse_ps"], "r2": ov["r2"],
                    "log1p_r2": ts.get("log1p_r2"),
                    "top1_pct": 100.0 * ov["top1_recall"],
                    "lw_r2": lw["r2"], "az_mae_ps": az["mae_ps"],
                })
    if rows:
        cp = OUT_5069 / "full5069_all3baselines_summary.csv"
        tmp = OUT_5069 / "full5069_all3baselines_summary.tmp.csv"
        with tmp.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        tmp.replace(cp)
        print(f"AGGREGATED ALL3 {len(rows)} rows -> {cp}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--eval-nvdla-large", action="store_true")
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    if args.eval_nvdla_large:
        eval_nvdla_large(seed=args.seed)
    else:
        run_cnet(epochs=args.epochs, seed=args.seed)


if __name__ == "__main__":
    main()
