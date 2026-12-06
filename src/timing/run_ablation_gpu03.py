#!/usr/bin/env python3
"""GPU03 ablation queue (PRO6000 GPU 1, 96 GiB):
Track 2: N14 5,069-layout all_zero extrapolation cure & Group A extreme-fanout clamping (3 seeds: 42, 43, 44).
"""
import json
import os
import pathlib
import subprocess
import time

ROOT = pathlib.Path("/home/yxwang1/AIPnR/CLDRoute")
PY = str(ROOT / ".venv-gpu03/bin/python")
OUT5080 = ROOT / "reproduction/timing/phase3_full5080"
ABL_OUT = ROOT / "reproduction/timing/phase3_full5080_ablation"
LAYOUT_CACHE = OUT5080 / "cache/layouts"
COND_CACHE = OUT5080 / "cache/conditioner"
COND_CKPT = ROOT / "reproduction/test_eval/checkpoints/n14_cong_control/ldm_Cong_control_best_gen.pt"
TR_CSV = OUT5080 / "train_verified_manifest.csv"
VA_CSV = OUT5080 / "val_manifest.csv"
MDIR = OUT5080 / "manifests"
ALL_FAMS = ["Vortex-small", "Vortex-large", "nvdla-small", "nvdla-large", "openc910-1"]


def run_monitored(mon_dir: pathlib.Path, job_name: str, engine_args: list[str]):
    subprocess.run(["git", "diff", "--exit-code", "HEAD", "--"], cwd=ROOT, check=True)
    out_dir = mon_dir.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "run.log"
    full_cmd = [PY, "-m", "src.timing.ablation_engine", *engine_args]
    env = os.environ.copy()
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = "1"
    print(f"[LAUNCH {time.strftime('%Y-%m-%d %H:%M:%S')}] {job_name}", flush=True)
    t0 = time.monotonic()
    with log_path.open("w", encoding="utf-8") as fh:
        rc = subprocess.run(full_cmd, cwd=ROOT, env=env, stdout=fh, stderr=subprocess.STDOUT).returncode
    subprocess.run(["git", "diff", "--exit-code", "HEAD", "--"], cwd=ROOT, check=True)
    if rc != 0:
        raise RuntimeError(f"Job {job_name} failed with exit code {rc}:\n{log_path.read_text(errors='replace')[-1500:]}")
    print(f"[DONE {job_name}] {time.monotonic()-t0:.1f}s (gpu1-only enforced)", flush=True)


def run_experiment(name: str, seed: int, backbone: str, spatial_mode: str, extra: list[str]):
    out_dir = ABL_OUT / f"runs/{seed}" / name
    if all((out_dir / "eval" / fam / "timing_summary.json").is_file() for fam in ALL_FAMS):
        print(f"[SKIP] s{seed}/{name}", flush=True)
        return
    eval_flags = []
    for fam in ALL_FAMS:
        eval_flags.extend(["--eval-manifest", str(MDIR / f"{fam}.csv")])
    args = [
        "--manifest", str(TR_CSV), "--manifest", str(VA_CSV),
        *eval_flags, "--output-dir", str(out_dir),
        "--backbone", backbone, "--spatial-mode", spatial_mode,
        "--layout-cache-dir", str(LAYOUT_CACHE),
        "--context-cache-dir", str(COND_CACHE),
        "--graph-stage", "route", "--label-stage", "route",
        "--seed", str(seed), "--epochs", "15", "--width", "64", "--layers", "2",
        "--batch-edges", "32768", "--lr", "0.001",
        *extra,
    ]
    if spatial_mode == "cond_full":
        args.extend(["--context-checkpoint", str(COND_CKPT)])
    run_monitored(out_dir / "monitor", f"{name}_s{seed}", args)


def main():
    t0 = time.monotonic()
    # 1. Seed 43 Diagnostic Suite on 5,069 layouts (worst spiking seed in Stage 2):
    #    Test Group A (unclamped vs clamped), CD_c64_proj clamp_fanout, clamp_fanout+zero_gate, mask_all_zero+clamp_fanout.
    run_experiment("A_5069_unclamped", 43, "geometry_mlp", "none", [])
    run_experiment("A_5069_clamped", 43, "geometry_mlp", "none", ["--clamp-fanout"])
    run_experiment("CD_c64_proj_clamp", 43, "conditioner", "cond_full", ["--clamp-fanout"])
    run_experiment("CD_c64_proj_clamp_gate", 43, "conditioner", "cond_full", ["--clamp-fanout", "--zero-gate"])
    run_experiment("CD_c64_proj_mask_az_clamp", 43, "conditioner", "cond_full", ["--clamp-fanout", "--zero-policy", "mask_all_zero"])

    # 2. Expand clamp_fanout + zero_gate to B and C on seed 43, plus full 3-seed (42, 43, 44) across B, C, CD_c64_proj
    for s in (43, 42, 44):
        run_experiment("B_clamp_gate", s, "graph_only", "none", ["--clamp-fanout", "--zero-gate"])
        run_experiment("C_clamp_gate", s, "raw_raster", "raw_full", ["--clamp-fanout", "--zero-gate"])
        run_experiment("CD_c64_proj_clamp_gate", s, "conditioner", "cond_full", ["--clamp-fanout", "--zero-gate"])
    print(f"GPU03_5069_ABLATIONS_COMPLETE in {time.monotonic()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
