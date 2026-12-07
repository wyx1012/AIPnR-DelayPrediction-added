#!/usr/bin/env python3
"""GPU03 Phase 5 Queue Part 2 (PRO6000 96 GiB, GPU 1):
Runs SOTA orthogonal baseline matrix + CircuitNet 2.0 80/20 split sequentially after Part 1!
"""
import os
import pathlib
import subprocess
import time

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
MDIR = ROOT / "reproduction/timing/phase3_full5080/manifests"
ALL_FAMS = ["Vortex-small", "Vortex-large", "nvdla-small", "nvdla-large", "openc910-1"]
SP_8020 = P5 / "splits_8020"


def run_job(cmd: list[str], log_path: pathlib.Path, label: str):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "diff", "--exit-code", "HEAD", "--"], cwd=ROOT, check=True)
    env = os.environ.copy()
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = "1"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env["PYTHONPATH"] = str(ROOT)
    env["PYTHONUNBUFFERED"] = "1"
    t0 = time.monotonic()
    print(f"[LAUNCH {time.strftime('%Y-%m-%d %H:%M:%S')}] {label}", flush=True)
    with log_path.open("w", encoding="utf-8") as fh:
        rc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=fh, stderr=subprocess.STDOUT).returncode
    subprocess.run(["git", "diff", "--exit-code", "HEAD", "--"], cwd=ROOT, check=True)
    dt = time.monotonic() - t0
    if rc != 0:
        raise RuntimeError(f"{label} failed (rc={rc}) after {dt:.1f}s:\n{log_path.read_text(errors='replace')[-1500:]}")
    print(f"[DONE   {time.strftime('%Y-%m-%d %H:%M:%S')}] {label} ({dt:.1f}s)", flush=True)


def evals_done(out_dir: pathlib.Path, names: list[str]) -> bool:
    return all((out_dir / "eval" / n / "timing_summary.json").is_file() for n in names)


def run_baseline_n14(arch: str, spatial_mode: str, seed: int = 42):
    out_dir = P5 / "n14_256_baselines" / f"{arch}_{spatial_mode}_s{seed}"
    if evals_done(out_dir, ALL_FAMS):
        print(f"[SKIP] baseline/{out_dir.name}", flush=True)
        return
    eval_flags = []
    for f in ALL_FAMS:
        eval_flags.extend(["--eval-manifest", str(MDIR / f"{f}.csv")])
    cmd = [
        PY, "-u", "-m", "src.timing.external_baselines",
        "--arch", arch, "--spatial-mode", spatial_mode,
        "--manifest", str(TR256), "--manifest", str(VA256),
        *eval_flags, "--output-dir", str(out_dir),
        "--layout-cache-dir", str(LAYOUT_N14),
        "--context-cache-dir", str(COND_N14),
        "--gen-cache-dir", str(GEN_N14),
        "--topo-cache-dir", str(TOPO_N14),
        "--cache-context-in-memory",
        "--epochs", "15", "--width", "64", "--batch-edges", "32768", "--lr", "0.001", "--seed", str(seed),
    ]
    if spatial_mode in ("cond_gen", "cond_full"):
        cmd.extend(["--context-checkpoint", str(CKPT_N14)])
    run_job(cmd, out_dir / "run.log", f"Baseline N14 {arch}/{spatial_mode} s{seed}")


def run_8020_entry(kind: str, arch: str, spatial_mode: str, seed: int = 42):
    label = f"{kind if kind == 'unified' else arch}_{spatial_mode}_s{seed}"
    out_dir = P5 / "n14_8020" / label
    if evals_done(out_dir, ["test_8020"]):
        print(f"[SKIP] 8020/{label}", flush=True)
        return
    common = [
        "--manifest", str(SP_8020 / "train_8020.csv"),
        "--manifest", str(SP_8020 / "val_8020.csv"),
        "--eval-manifest", str(SP_8020 / "test_8020.csv"),
        "--output-dir", str(out_dir),
        "--spatial-mode", spatial_mode,
        "--layout-cache-dir", str(LAYOUT_N14),
        "--context-cache-dir", str(COND_N14),
        "--gen-cache-dir", str(GEN_N14),
        "--topo-cache-dir", str(TOPO_N14),
        "--cache-context-in-memory",
        "--epochs", "15", "--width", "64", "--batch-edges", "32768", "--lr", "0.001", "--seed", str(seed),
    ]
    if spatial_mode in ("cond_gen", "cond_full"):
        common.extend(["--context-checkpoint", str(CKPT_N14)])
    if kind == "unified":
        cmd = [
            PY, "-u", "-m", "src.timing.unified_timing", *common,
            "--residual-mode", "elmore", "--path-cache-dir", str(PATH_N14), "--layers", "2",
        ]
    else:
        cmd = [PY, "-u", "-m", "src.timing.external_baselines", "--arch", arch, *common]
    run_job(cmd, out_dir / "run.log", f"80/20 {label}")


def main():
    t0 = time.monotonic()
    for arch in ("circuitnet_gnn", "timing_gcn", "prerout_gnn"):
        for smode in ("none", "cond_gen"):
            run_baseline_n14(arch, smode, seed=42)
    for kind, arch in (("unified", "unified"), ("baseline", "circuitnet_gnn"), ("baseline", "timing_gcn"), ("baseline", "prerout_gnn")):
        for smode in ("none", "cond_gen"):
            run_8020_entry(kind, arch, smode, seed=42)
    print(f"GPU03_PART2_PHASE5_COMPLETE in {time.monotonic()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
