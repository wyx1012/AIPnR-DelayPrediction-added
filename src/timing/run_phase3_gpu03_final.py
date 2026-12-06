#!/usr/bin/env python3
"""GPU03 final Phase 3 queue (PRO6000 GPU 1, 96 GiB):
1. Evaluate nvdla-large (>24 GiB) on all 34 gpu04-trained N14 Phase 3 checkpoints (GroupA, T1, T3).
2. Run 5,069 decisive geometry+fanout clamping cure: A_5069_clamp_geom (s43), CD_c64_proj_clamp_geom (s43/42/44),
   and CD_c64_proj_clamp (s42/44).
"""
import os
import pathlib
import subprocess
import time

ROOT = pathlib.Path("/home/yxwang1/AIPnR/CLDRoute")
PY = str(ROOT / ".venv-gpu03/bin/python")

OUT5080 = ROOT / "reproduction/timing/phase3_full5080"
ABL_OUT = ROOT / "reproduction/timing/phase3_full5080_ablation"
LAYOUT_5080 = OUT5080 / "cache/layouts"
COND_5080 = OUT5080 / "cache/conditioner"
COND_CKPT = ROOT / "reproduction/test_eval/checkpoints/n14_cong_control/ldm_Cong_control_best_gen.pt"
TR5069 = OUT5080 / "train_verified_manifest.csv"
VA5080 = OUT5080 / "val_manifest.csv"
MDIR = OUT5080 / "manifests"
ALL_FAMS = ["Vortex-small", "Vortex-large", "nvdla-small", "nvdla-large", "openc910-1"]

TR256 = ROOT / "reproduction/timing/phase3_multifamily/train_manifest.csv"
VA256 = ROOT / "reproduction/timing/phase3_multifamily/val_manifest.csv"
NVDLA_L_CSV = MDIR / "nvdla-large.csv"
SEEDS = (42, 43, 44)


def run_job(cmd: list[str], log_path: pathlib.Path, label: str):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "diff", "--exit-code", "HEAD", "--"], cwd=ROOT, check=True)
    env = os.environ.copy()
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = "1"
    t0 = time.monotonic()
    print(f"[LAUNCH {time.strftime('%Y-%m-%d %H:%M:%S')}] {label}", flush=True)
    with log_path.open("w", encoding="utf-8") as fh:
        rc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=fh, stderr=subprocess.STDOUT).returncode
    subprocess.run(["git", "diff", "--exit-code", "HEAD", "--"], cwd=ROOT, check=True)
    dt = time.monotonic() - t0
    if rc != 0:
        raise RuntimeError(f"{label} failed (rc={rc}) after {dt:.1f}s:\n{log_path.read_text(errors='replace')[-1500:]}")
    print(f"[DONE   {time.strftime('%Y-%m-%d %H:%M:%S')}] {label} ({dt:.1f}s)", flush=True)


def run_nvdla_large_evals():
    # 1. Group A (6 runs)
    ga_root = ROOT / "reproduction/timing/phase3_boundary_ablation/n14_group_a"
    for arm, clamp in [("A_unclamped", []), ("A_clamped", ["--clamp-fanout"])]:
        for s in SEEDS:
            out_dir = ga_root / f"runs/{s}" / arm
            if (out_dir / "eval/nvdla-large/timing_summary.json").is_file():
                print(f"[SKIP NL-GA] s{s}/{arm}", flush=True)
                continue
            cmd = [
                PY, "-m", "src.timing.ablation_engine",
                "--manifest", str(TR256), "--manifest", str(VA256),
                "--eval-manifest", str(NVDLA_L_CSV), "--output-dir", str(out_dir),
                "--backbone", "geometry_mlp", "--spatial-mode", "none",
                "--layout-cache-dir", str(LAYOUT_5080),
                "--graph-stage", "route", "--label-stage", "route",
                "--seed", str(s), *clamp,
            ]
            run_job(cmd, out_dir / "eval_nvdla_large.log", f"NL GroupA {arm} s{s}")

    # 2. Track 1 N14 channel-stripping (9 runs)
    t1_root = ROOT / "reproduction/timing/phase3_boundary_ablation/n14_place_channels"
    t1_arms = [
        ("C_place_only", "raw_raster", "raw_place", []),
        ("CD_c64_proj_nogr_mask", "conditioner", "cond_nogr_mask", ["--context-checkpoint", str(COND_CKPT)]),
        ("PlaceCNN_c64_proj", "conditioner", "place_cnn", []),
    ]
    for arm, bb, smode, extra in t1_arms:
        for s in SEEDS:
            out_dir = t1_root / f"runs/{s}" / arm
            if (out_dir / "eval/nvdla-large/timing_summary.json").is_file():
                print(f"[SKIP NL-T1] s{s}/{arm}", flush=True)
                continue
            cmd = [
                PY, "-m", "src.timing.ablation_engine",
                "--manifest", str(TR256), "--manifest", str(VA256),
                "--eval-manifest", str(NVDLA_L_CSV), "--output-dir", str(out_dir),
                "--backbone", bb, "--spatial-mode", smode,
                "--layout-cache-dir", str(LAYOUT_5080),
                "--context-cache-dir", str(COND_5080),
                "--graph-stage", "route", "--label-stage", "route",
                "--seed", str(s), *extra,
            ]
            run_job(cmd, out_dir / "eval_nvdla_large.log", f"NL N14-T1 {arm} s{s}")

    # 3. Track 3 Residual STA + Direct (STA_d_place + 18 runs) using 23/24 valid place-stage nvdla-large layouts
    t3_root = ROOT / "reproduction/timing/phase3_residual_sta"
    res_cache = t3_root / "cache/layouts"
    nvdla_l_t3_csv = t3_root / "manifests/nvdla-large.csv"
    sta_dir = t3_root / "runs/STA_d_place"
    if not (sta_dir / "eval/nvdla-large/timing_summary.json").is_file():
        cmd = [
            PY, "-m", "src.timing.ablation_engine",
            "--manifest", str(TR256), "--manifest", str(VA256),
            "--eval-manifest", str(nvdla_l_t3_csv), "--output-dir", str(sta_dir),
            "--backbone", "graph_only", "--spatial-mode", "none",
            "--residual-cache-dir", str(res_cache),
            "--sta-place-baseline", "--seed", "42",
        ]
        run_job(cmd, sta_dir / "eval_nvdla_large.log", "NL N14-T3 STA_d_place")

    t3_arms = [
        ("B_direct", "graph_only", "none", []),
        ("B_residual", "graph_only", "none", ["--residual-place-base"]),
        ("C_direct", "raw_raster", "raw_full", []),
        ("C_residual", "raw_raster", "raw_full", ["--residual-place-base"]),
        ("CD_c64_proj_direct", "conditioner", "cond_full", ["--context-checkpoint", str(COND_CKPT)]),
        ("CD_c64_proj_residual", "conditioner", "cond_full", ["--context-checkpoint", str(COND_CKPT), "--residual-place-base"]),
    ]
    for arm, bb, smode, extra in t3_arms:
        for s in SEEDS:
            out_dir = t3_root / f"runs/{s}" / arm
            if (out_dir / "eval/nvdla-large/timing_summary.json").is_file():
                print(f"[SKIP NL-T3] s{s}/{arm}", flush=True)
                continue
            cmd = [
                PY, "-m", "src.timing.ablation_engine",
                "--manifest", str(TR256), "--manifest", str(VA256),
                "--eval-manifest", str(nvdla_l_t3_csv), "--output-dir", str(out_dir),
                "--backbone", bb, "--spatial-mode", smode,
                "--residual-cache-dir", str(res_cache),
                "--context-cache-dir", str(COND_5080),
                "--graph-stage", "place", "--label-stage", "route",
                "--seed", str(s), *extra,
            ]
            run_job(cmd, out_dir / "eval_nvdla_large.log", f"NL N14-T3 {arm} s{s}")


def run_5069_geom_cure():
    eval_flags = []
    for fam in ALL_FAMS:
        eval_flags.extend(["--eval-manifest", str(MDIR / f"{fam}.csv")])

    jobs = [
        ("A_5069_clamp_geom", 43, "geometry_mlp", "none", ["--clamp-fanout", "--clamp-geom"]),
        ("CD_c64_proj_clamp_geom", 43, "conditioner", "cond_full", ["--clamp-fanout", "--clamp-geom"]),
        ("CD_c64_proj_clamp", 42, "conditioner", "cond_full", ["--clamp-fanout"]),
        ("CD_c64_proj_clamp", 44, "conditioner", "cond_full", ["--clamp-fanout"]),
        ("CD_c64_proj_clamp_geom", 42, "conditioner", "cond_full", ["--clamp-fanout", "--clamp-geom"]),
        ("CD_c64_proj_clamp_geom", 44, "conditioner", "cond_full", ["--clamp-fanout", "--clamp-geom"]),
    ]
    for name, seed, bb, smode, extra in jobs:
        out_dir = ABL_OUT / f"runs/{seed}" / name
        if all((out_dir / "eval" / f / "timing_summary.json").is_file() for f in ALL_FAMS):
            print(f"[SKIP 5069] s{seed}/{name}", flush=True)
            continue
        cmd = [
            PY, "-m", "src.timing.ablation_engine",
            "--manifest", str(TR5069), "--manifest", str(VA5080),
            *eval_flags, "--output-dir", str(out_dir),
            "--backbone", bb, "--spatial-mode", smode,
            "--layout-cache-dir", str(LAYOUT_5080),
            "--context-cache-dir", str(COND_5080),
            "--graph-stage", "route", "--label-stage", "route",
            "--seed", str(seed), "--epochs", "15", "--width", "64", "--layers", "2",
            "--batch-edges", "32768", "--lr", "0.001",
            *extra,
        ]
        if smode == "cond_full":
            cmd.extend(["--context-checkpoint", str(COND_CKPT)])
        run_job(cmd, out_dir / "run.log", f"5069 {name} s{seed}")


def main():
    t0 = time.monotonic()
    run_nvdla_large_evals()
    run_5069_geom_cure()
    print(f"GPU03_PHASE3_FINAL_COMPLETE in {time.monotonic()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
