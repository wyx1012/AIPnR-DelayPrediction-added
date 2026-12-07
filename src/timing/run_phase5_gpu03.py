#!/usr/bin/env python3
"""GPU03 Phase 5 Queue (PRO6000 96 GiB, GPU 1):
1. UnifiedTimingModel (HeteroDAG + NNLS Elmore + CrossAttn + GenVar Quantiles) on N14 256-cohort (3 seeds: 42, 43, 44).
2. Unified spatial ablations (none, cond_full) on N14 256-cohort (seed 42).
3. Orthogonal SOTA matrix {CircuitNet2GNN, TimingGCN, PreRoutGNN} x {none, cond_gen} on N14 256-cohort -> 5 families.
4. CircuitNet 2.0 80/20 split matrix {CircuitNet2GNN, TimingGCN, PreRoutGNN, Unified} x {none, cond_gen}.
5. Path-level Split CQR (CD_quantile_gen & Unified s42) + §8.1 Endpoint Closure re-eval on Unified s42.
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


def run_unified_n14(name: str, seed: int, spatial_mode: str, export: bool = False):
    out_dir = P5 / "n14_256_unified" / f"s{seed}_{name}"
    if evals_done(out_dir, ALL_FAMS) and (not export or (out_dir / "eval/nvdla-large/prediction_index.csv").is_file()):
        print(f"[SKIP] unified/{out_dir.name}", flush=True)
        return
    eval_flags = []
    for f in ALL_FAMS:
        eval_flags.extend(["--eval-manifest", str(MDIR / f"{f}.csv")])
    cmd = [
        PY, "-m", "src.timing.unified_timing",
        "--manifest", str(TR256), "--manifest", str(VA256),
        *eval_flags, "--output-dir", str(out_dir),
        "--spatial-mode", spatial_mode, "--residual-mode", "elmore",
        "--layout-cache-dir", str(LAYOUT_N14),
        "--context-cache-dir", str(COND_N14),
        "--gen-cache-dir", str(GEN_N14),
        "--topo-cache-dir", str(TOPO_N14),
        "--path-cache-dir", str(PATH_N14),
        "--cache-context-in-memory",
        "--epochs", "15", "--width", "64", "--layers", "2", "--batch-edges", "32768", "--lr", "0.001",
        "--seed", str(seed),
    ]
    if spatial_mode in ("cond_gen", "cond_full"):
        cmd.extend(["--context-checkpoint", str(CKPT_N14)])
    if export:
        cmd.append("--export-predictions")
    if (out_dir / "checkpoint_best.pt").is_file() and (out_dir / "train_history.json").is_file():
        cmd.append("--eval-only")
    run_job(cmd, out_dir / "run.log", f"Unified N14 {name} s{seed}")


def run_baseline_n14(arch: str, spatial_mode: str, seed: int = 42):
    out_dir = P5 / "n14_256_baselines" / f"{arch}_{spatial_mode}_s{seed}"
    if evals_done(out_dir, ALL_FAMS):
        print(f"[SKIP] baseline/{out_dir.name}", flush=True)
        return
    eval_flags = []
    for f in ALL_FAMS:
        eval_flags.extend(["--eval-manifest", str(MDIR / f"{f}.csv")])
    cmd = [
        PY, "-m", "src.timing.external_baselines",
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
        "--epochs", "12", "--width", "64", "--batch-edges", "32768", "--lr", "0.001", "--seed", str(seed),
    ]
    if spatial_mode in ("cond_gen", "cond_full"):
        common.extend(["--context-checkpoint", str(CKPT_N14)])
    if kind == "unified":
        cmd = [
            PY, "-m", "src.timing.unified_timing", *common,
            "--residual-mode", "elmore", "--path-cache-dir", str(PATH_N14), "--layers", "2",
        ]
    else:
        cmd = [PY, "-m", "src.timing.external_baselines", "--arch", arch, *common]
    run_job(cmd, out_dir / "run.log", f"80/20 {label}")


def run_path_cqr_and_closure():
    eval_flags = []
    for f in ALL_FAMS:
        eval_flags.extend(["--eval-manifest", str(MDIR / f"{f}.csv")])

    # 1. Path CQR on Unified s42_cond_gen (plus few-shot 3 layouts check)
    u_ckpt = P5 / "n14_256_unified/s42_cond_gen/checkpoint_best.pt"
    u_cqr_dir = P5 / "unified_path_cqr"
    if not (u_cqr_dir / "path_cqr_summary.json").is_file():
        cmd = [
            PY, "-m", "src.timing.path_cqr",
            "--model-kind", "unified", "--checkpoint", str(u_ckpt),
            "--val-manifest", str(VA256), *eval_flags,
            "--output-dir", str(u_cqr_dir),
            "--layout-cache-dir", str(LAYOUT_N14),
            "--context-cache-dir", str(COND_N14),
            "--context-checkpoint", str(CKPT_N14),
            "--gen-cache-dir", str(GEN_N14),
            "--topo-cache-dir", str(TOPO_N14),
            "--max-path-layouts-eval", "10", "--few-shot-cal-layouts", "3",
        ]
        run_job(cmd, u_cqr_dir / "run.log", "Path-CQR Unified s42")

    # 2. Updated Path CQR on Phase 4 CD_quantile_gen (with few-shot 3 & non-negative floor)
    p4_ckpt = ROOT / "reproduction/timing/phase4_uncertainty/CD_quantile_gen/checkpoint.pt"
    p4_cqr_dir = P5 / "p4_path_cqr_v2"
    if not (p4_cqr_dir / "path_cqr_summary.json").is_file():
        cmd = [
            PY, "-m", "src.timing.path_cqr",
            "--model-kind", "p4", "--checkpoint", str(p4_ckpt),
            "--val-manifest", str(VA256), *eval_flags,
            "--output-dir", str(p4_cqr_dir),
            "--layout-cache-dir", str(LAYOUT_N14),
            "--context-cache-dir", str(COND_N14),
            "--context-checkpoint", str(CKPT_N14),
            "--gen-cache-dir", str(GEN_N14),
            "--max-path-layouts-eval", "10", "--few-shot-cal-layouts", "3",
        ]
        run_job(cmd, p4_cqr_dir / "run.log", "Path-CQR P4 CD_quantile_gen v2")

    # 3. §8.1 Endpoint Closure re-eval comparing B, CD_c64_proj, and Unified s42 across all 5 families
    clos_root = P5 / "closure_unified"
    for fam in ALL_FAMS:
        f_out = clos_root / fam
        if (f_out / "closure_summary_cell_proxy.csv").is_file() and (f_out / "closure_summary_wire_only.csv").is_file():
            print(f"[SKIP] closure/{fam}", flush=True)
            continue
        cmd = [
            PY, "-m", "src.timing.phase4_closure",
            "--family-manifest", str(MDIR / f"{fam}.csv"),
            "--export-spec", f"B={ROOT / 'reproduction/timing/phase3_full5080/runs/42/route/B/eval' / fam}",
            "--export-spec", f"CD_c64_proj={ROOT / 'reproduction/timing/phase3_full5080/runs/42/route/CD_c64_proj/eval' / fam}",
            "--export-spec", f"Unified_HeteroDAG={P5 / 'n14_256_unified/s42_cond_gen/eval' / fam}",
            "--output-dir", str(f_out),
        ]
        run_job(cmd, f_out / "run.log", f"§8.1 Closure {fam}")


def main():
    t0 = time.monotonic()
    # Step 1: Main Unified 3 seeds + spatial ablations on N14 256-cohort
    run_unified_n14("cond_gen", 42, "cond_gen", export=True)
    run_unified_n14("none", 42, "none", export=False)
    run_unified_n14("cond_full", 42, "cond_full", export=False)
    for s in (43, 44):
        run_unified_n14("cond_gen", s, "cond_gen", export=False)

    # Step 2: Path-CQR & §8.1 Closure immediately after s42 Unified finishes!
    run_path_cqr_and_closure()

    # Step 3: Orthogonal SOTA matrix on N14 256-cohort
    for arch in ("circuitnet_gnn", "timing_gcn", "prerout_gnn"):
        for smode in ("none", "cond_gen"):
            run_baseline_n14(arch, smode, seed=42)

    # Step 4: CircuitNet 2.0 80/20 split matrix
    for kind, arch in (
        ("unified", "unified"),
        ("baseline", "circuitnet_gnn"),
        ("baseline", "timing_gcn"),
        ("baseline", "prerout_gnn"),
    ):
        for smode in ("none", "cond_gen"):
            run_8020_entry(kind, arch, smode, seed=42)

    print(f"GPU03_GPU1_PHASE5_COMPLETE in {time.monotonic()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
