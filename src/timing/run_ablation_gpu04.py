#!/usr/bin/env python3
"""GPU04 ablation queue (RTX 4090 GPU 1, 24 GiB):
1. N28 753-layout DEF-place LOFO channel stripping (`raw_place`, `cond_nogr_mask`, `place_cnn`, seed=42).
2. N14 256-cohort 3-seed (42, 43, 44) Group A fanout-clamp, Track 1 channel-stripping, and Track 3 residual STA.
Note: evaluates N14 smaller 4 families on gpu04 (<=16 GiB VRAM); nvdla-large (>24 GiB) is evaluated on gpu03.
"""
import csv
import json
import os
import pathlib
import subprocess
import time

ROOT = pathlib.Path("/home/yxwang1/AIPnR/CLDRoute")
PY = str(ROOT / ".venv-gpu03/bin/python")

N28_DIR = ROOT / "reproduction/timing/n28_757"
N28_OUT = ROOT / "reproduction/timing/phase3_boundary_ablation/n28_place_channels"
N28_CKPT = ROOT / "reproduction/test_eval/checkpoints/n28_cong_control/ldm_Cong_control_best_gen.pt"

N14_TR256 = ROOT / "reproduction/timing/phase3_multifamily/train_manifest.csv"
N14_VA = ROOT / "reproduction/timing/phase3_multifamily/val_manifest.csv"
N14_LAYOUT_CACHE = ROOT / "reproduction/timing/phase3_full5080/cache/layouts"
N14_COND_CACHE = ROOT / "reproduction/timing/phase3_full5080/cache/conditioner"
N14_COND_CKPT = ROOT / "reproduction/test_eval/checkpoints/n14_cong_control/ldm_Cong_control_best_gen.pt"
N14_EVAL_FAMS_24G = ["Vortex-small", "Vortex-large", "nvdla-small", "openc910-1"]
N14_MDIR = ROOT / "reproduction/timing/phase3_full5080/manifests"

SEEDS = (42, 43, 44)


def run_job(cmd: list[str], log_path: pathlib.Path, label: str):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "diff", "--exit-code", "HEAD", "--"], cwd=ROOT, check=True)
    env = os.environ.copy()
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = "1"
    t0 = time.monotonic()
    print(f"[LAUNCH {time.strftime('%H:%M:%S')}] {label}", flush=True)
    with log_path.open("w", encoding="utf-8") as fh:
        rc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=fh, stderr=subprocess.STDOUT).returncode
    dt = time.monotonic() - t0
    subprocess.run(["git", "diff", "--exit-code", "HEAD", "--"], cwd=ROOT, check=True)
    if rc != 0:
        raise RuntimeError(f"{label} failed (rc={rc}) after {dt:.1f}s:\n{log_path.read_text(errors='replace')[-1500:]}")
    print(f"[DONE   {time.strftime('%H:%M:%S')}] {label} ({dt:.1f}s)", flush=True)


def all_evals_done(out_dir: pathlib.Path, eval_names: list[str]) -> bool:
    return all((out_dir / "eval" / n / "timing_summary.json").is_file() for n in eval_names)


def run_n28_channel_stripping():
    fams = ("RISCY-a", "RISCY-FPU-a", "zero-riscy-a")
    arms = [
        ("C_place_only", "raw_raster", "raw_place", []),
        ("CD_c64_proj_nogr_mask", "conditioner", "cond_nogr_mask", ["--context-checkpoint", str(N28_CKPT)]),
        ("PlaceCNN_c64_proj", "conditioner", "place_cnn", []),
    ]
    for fam in fams:
        tr = N28_DIR / "folds" / fam / "place_train.csv"
        va = N28_DIR / "folds" / fam / "place_val.csv"
        te = N28_DIR / "folds" / fam / "place_test.csv"
        for arm, bb, smode, extra in arms:
            out_dir = N28_OUT / "runs/42" / fam / arm
            if all_evals_done(out_dir, ["place_test"]) and (out_dir / "eval/place_test/prediction_index.csv").is_file():
                print(f"[SKIP N28] {fam}/{arm}", flush=True)
                continue
            cmd = [
                PY, "-m", "src.timing.ablation_engine",
                "--manifest", str(tr), "--manifest", str(va),
                "--eval-manifest", str(te),
                "--output-dir", str(out_dir),
                "--backbone", bb, "--spatial-mode", smode,
                "--layout-cache-dir", str(N28_DIR / "cache/layouts"),
                "--context-cache-dir", str(N28_DIR / "cache/conditioner"),
                "--cache-context-in-memory",
                "--graph-stage", "route", "--label-stage", "route",
                "--seed", "42", "--epochs", "15", "--width", "64", "--layers", "2",
                "--batch-edges", "32768", "--lr", "0.001", "--export-format", "npz",
                *extra,
            ]
            run_job(cmd, out_dir / "run.log", f"N28 DEF-place {fam}/{arm}")


def run_n14_256_ablations():
    eval_flags = []
    for fam in N14_EVAL_FAMS_24G:
        eval_flags.extend(["--eval-manifest", str(N14_MDIR / f"{fam}.csv")])

    # 1. Group A fanout-clamping ablation (256-cohort, 3 seeds)
    ga_root = ROOT / "reproduction/timing/phase3_boundary_ablation/n14_group_a"
    for arm, clamp in [("A_unclamped", []), ("A_clamped", ["--clamp-fanout"])]:
        for s in SEEDS:
            out_dir = ga_root / f"runs/{s}" / arm
            if all_evals_done(out_dir, N14_EVAL_FAMS_24G):
                print(f"[SKIP GroupA] s{s}/{arm}", flush=True)
                continue
            cmd = [
                PY, "-m", "src.timing.ablation_engine",
                "--manifest", str(N14_TR256), "--manifest", str(N14_VA),
                *eval_flags, "--output-dir", str(out_dir),
                "--backbone", "geometry_mlp", "--spatial-mode", "none",
                "--layout-cache-dir", str(N14_LAYOUT_CACHE),
                "--graph-stage", "route", "--label-stage", "route",
                "--seed", str(s), "--epochs", "15", "--width", "64", "--layers", "2",
                "--batch-edges", "32768", "--lr", "0.001",
                *clamp,
            ]
            run_job(cmd, out_dir / "run.log", f"GroupA {arm} s{s}")

    # 2. Track 1 N14 channel-stripping (256-cohort, 3 seeds)
    t1_root = ROOT / "reproduction/timing/phase3_boundary_ablation/n14_place_channels"
    t1_arms = [
        ("C_place_only", "raw_raster", "raw_place", []),
        ("CD_c64_proj_nogr_mask", "conditioner", "cond_nogr_mask", ["--context-checkpoint", str(N14_COND_CKPT)]),
        ("PlaceCNN_c64_proj", "conditioner", "place_cnn", []),
    ]
    for arm, bb, smode, extra in t1_arms:
        for s in SEEDS:
            out_dir = t1_root / f"runs/{s}" / arm
            if all_evals_done(out_dir, N14_EVAL_FAMS_24G):
                print(f"[SKIP N14-T1] s{s}/{arm}", flush=True)
                continue
            cmd = [
                PY, "-m", "src.timing.ablation_engine",
                "--manifest", str(N14_TR256), "--manifest", str(N14_VA),
                *eval_flags, "--output-dir", str(out_dir),
                "--backbone", bb, "--spatial-mode", smode,
                "--layout-cache-dir", str(N14_LAYOUT_CACHE),
                "--context-cache-dir", str(N14_COND_CACHE),
                "--cache-context-in-memory",
                "--graph-stage", "route", "--label-stage", "route",
                "--seed", str(s), "--epochs", "15", "--width", "64", "--layers", "2",
                "--batch-edges", "32768", "--lr", "0.001",
                *extra,
            ]
            run_job(cmd, out_dir / "run.log", f"N14-T1 {arm} s{s}")

    # 3. Track 3 Early STA d_place + Residual (d_route - d_place) on 256-cohort matched place->route arcs
    t3_root = ROOT / "reproduction/timing/phase3_residual_sta"
    res_cache = t3_root / "cache/layouts"
    sta_dir = t3_root / "runs/STA_d_place"
    if not all_evals_done(sta_dir, N14_EVAL_FAMS_24G):
        cmd = [
            PY, "-m", "src.timing.ablation_engine",
            "--manifest", str(N14_TR256), "--manifest", str(N14_VA),
            *eval_flags, "--output-dir", str(sta_dir),
            "--backbone", "graph_only", "--spatial-mode", "none",
            "--residual-cache-dir", str(res_cache),
            "--sta-place-baseline", "--seed", "42",
        ]
        run_job(cmd, sta_dir / "run.log", "N14-T3 STA_d_place baseline")

    t3_arms = [
        ("B_direct", "graph_only", "none", []),
        ("B_residual", "graph_only", "none", ["--residual-place-base"]),
        ("C_direct", "raw_raster", "raw_full", []),
        ("C_residual", "raw_raster", "raw_full", ["--residual-place-base"]),
        ("CD_c64_proj_direct", "conditioner", "cond_full", ["--context-checkpoint", str(N14_COND_CKPT)]),
        ("CD_c64_proj_residual", "conditioner", "cond_full", ["--context-checkpoint", str(N14_COND_CKPT), "--residual-place-base"]),
    ]
    for arm, bb, smode, extra in t3_arms:
        for s in SEEDS:
            out_dir = t3_root / f"runs/{s}" / arm
            if all_evals_done(out_dir, N14_EVAL_FAMS_24G):
                print(f"[SKIP N14-T3] s{s}/{arm}", flush=True)
                continue
            is_res = "--residual-place-base" in extra
            cmd = [
                PY, "-m", "src.timing.ablation_engine",
                "--manifest", str(N14_TR256), "--manifest", str(N14_VA),
                *eval_flags, "--output-dir", str(out_dir),
                "--backbone", bb, "--spatial-mode", smode,
                "--residual-cache-dir", str(res_cache),
                "--context-cache-dir", str(N14_COND_CACHE),
                "--cache-context-in-memory",
                "--graph-stage", "place", "--label-stage", "route",
                "--seed", str(s), "--epochs", "15", "--width", "64", "--layers", "2",
                "--batch-edges", "32768", "--lr", "0.001",
                *(extra if is_res else extra),
            ]
            run_job(cmd, out_dir / "run.log", f"N14-T3 {arm} s{s}")


def main():
    t0 = time.monotonic()
    run_n28_channel_stripping()
    run_n14_256_ablations()
    print(f"GPU04_ABLATIONS_COMPLETE in {time.monotonic() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
