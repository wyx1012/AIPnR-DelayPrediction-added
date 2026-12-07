#!/usr/bin/env python3
"""GPU04 Phase 5 Queue (RTX 4090 24 GiB, GPU 1):
N28 753 DEF-Place 3-Fold LOFO (RISCY-a, RISCY-FPU-a, zero-riscy-a):
1. UnifiedTimingModel (none, cond_nogr_mask, cond_full) with NNLS Elmore + HeteroDAG.
2. External SOTA Baselines {TimingGCN, PreRoutGNN} x {none, cond_full} orthogonal comparison.
"""
import os
import pathlib
import subprocess
import time

ROOT = pathlib.Path("/home/yxwang1/AIPnR/CLDRoute")
PY = str(ROOT / ".venv-gpu03/bin/python")

P5 = ROOT / "reproduction/timing/phase5_unified"
N28_DIR = ROOT / "reproduction/timing/n28_757"
LAYOUT_N28 = N28_DIR / "cache/layouts"
COND_N28 = N28_DIR / "cache/conditioner"
TOPO_N28 = P5 / "cache/topo_n28"
PATH_N28 = P5 / "cache/paths_n28"
CKPT_N28 = ROOT / "reproduction/test_eval/checkpoints/n28_cong_control/ldm_Cong_control_best_gen.pt"
FAMS = ("RISCY-a", "RISCY-FPU-a", "zero-riscy-a")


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


def done(out_dir: pathlib.Path) -> bool:
    return (out_dir / "eval/place_test/timing_summary.json").is_file()


def run_n28_unified(fam: str, smode: str, seed: int = 42):
    out_dir = P5 / "n28_lofo" / fam / f"unified_{smode}_s{seed}"
    if done(out_dir):
        print(f"[SKIP] {fam}/unified_{smode}", flush=True)
        return
    tr = N28_DIR / "folds" / fam / "place_train.csv"
    va = N28_DIR / "folds" / fam / "place_val.csv"
    te = N28_DIR / "folds" / fam / "place_test.csv"
    cmd = [
        PY, "-m", "src.timing.unified_timing",
        "--manifest", str(tr), "--manifest", str(va), "--eval-manifest", str(te),
        "--output-dir", str(out_dir),
        "--spatial-mode", smode, "--residual-mode", "elmore",
        "--layout-cache-dir", str(LAYOUT_N28),
        "--context-cache-dir", str(COND_N28),
        "--topo-cache-dir", str(TOPO_N28),
        "--path-cache-dir", str(PATH_N28),
        "--cache-context-in-memory",
        "--epochs", "10", "--width", "64", "--layers", "2", "--batch-edges", "32768", "--lr", "0.001", "--seed", str(seed),
    ]
    if smode in ("cond_nogr_mask", "cond_full"):
        cmd.extend(["--context-checkpoint", str(CKPT_N28)])
    if (out_dir / "checkpoint_best.pt").is_file() and (out_dir / "train_history.json").is_file():
        cmd.append("--eval-only")
    run_job(cmd, out_dir / "run.log", f"N28 {fam} unified/{smode}")


def run_n28_baseline(fam: str, arch: str, smode: str, seed: int = 42):
    out_dir = P5 / "n28_lofo" / fam / f"{arch}_{smode}_s{seed}"
    if done(out_dir):
        print(f"[SKIP] {fam}/{arch}_{smode}", flush=True)
        return
    tr = N28_DIR / "folds" / fam / "place_train.csv"
    va = N28_DIR / "folds" / fam / "place_val.csv"
    te = N28_DIR / "folds" / fam / "place_test.csv"
    cmd = [
        PY, "-m", "src.timing.external_baselines",
        "--arch", arch, "--spatial-mode", smode,
        "--manifest", str(tr), "--manifest", str(va), "--eval-manifest", str(te),
        "--output-dir", str(out_dir),
        "--layout-cache-dir", str(LAYOUT_N28),
        "--context-cache-dir", str(COND_N28),
        "--topo-cache-dir", str(TOPO_N28),
        "--cache-context-in-memory",
        "--epochs", "10", "--width", "64", "--batch-edges", "32768", "--lr", "0.001", "--seed", str(seed),
    ]
    if smode in ("cond_nogr_mask", "cond_full"):
        cmd.extend(["--context-checkpoint", str(CKPT_N28)])
    run_job(cmd, out_dir / "run.log", f"N28 {fam} {arch}/{smode}")


def main():
    t0 = time.monotonic()
    for fam in FAMS:
        run_n28_unified(fam, "cond_nogr_mask", seed=42)
        run_n28_unified(fam, "cond_full", seed=42)
        run_n28_unified(fam, "none", seed=42)
    for fam in FAMS:
        for arch in ("timing_gcn", "prerout_gnn"):
            for smode in ("none", "cond_full"):
                run_n28_baseline(fam, arch, smode, seed=42)
    print(f"GPU04_PHASE5_COMPLETE in {time.monotonic()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
