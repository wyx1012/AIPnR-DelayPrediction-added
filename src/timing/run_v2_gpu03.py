#!/usr/bin/env python3
"""GPU03 Unified-V2 Controller (RTX PRO 6000 96 GiB, strictly GPU 1 per runtime guard):
Supports `--phase`:
  - prep     : Parallel topo/path build + GPU 1 DDIM gen_cong completion for all 5,069 N14 layouts
  - short    : CircuitNet 80/20 (none, cond_gen) + N14 256-cohort (cond_gen) + Path-CQR on Unified-V2 256
  - full5069 : N14 Full 5,069-layout Unified-V2 (cond_gen) + 5-family eval + Path-CQR + §8.1 Closure
  - all      : prep -> short -> full5069
"""
import argparse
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
TR5069 = ROOT / "reproduction/timing/phase3_full5080/train_verified_manifest.csv"
VA5069 = ROOT / "reproduction/timing/phase3_full5080/val_manifest.csv"
MDIR = ROOT / "reproduction/timing/phase3_full5080/manifests"
ALL_FAMS = ["Vortex-small", "Vortex-large", "nvdla-small", "nvdla-large", "openc910-1"]
SP_8020 = P5 / "splits_8020"


def run_job(cmd: list[str], log_path: pathlib.Path, label: str, gpu_id: str = "1"):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "diff", "--exit-code", "HEAD", "--"], cwd=ROOT, check=True)
    env = os.environ.copy()
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = gpu_id
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env["PYTHONPATH"] = str(ROOT)
    env["PYTHONUNBUFFERED"] = "1"
    t0 = time.monotonic()
    print(f"[LAUNCH {time.strftime('%Y-%m-%d %H:%M:%S')} GPU{gpu_id}] {label}", flush=True)
    with log_path.open("w", encoding="utf-8") as fh:
        rc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=fh, stderr=subprocess.STDOUT).returncode
    subprocess.run(["git", "diff", "--exit-code", "HEAD", "--"], cwd=ROOT, check=True)
    dt = time.monotonic() - t0
    if rc != 0:
        raise RuntimeError(f"{label} failed (rc={rc}) after {dt:.1f}s:\n{log_path.read_text(errors='replace')[-1500:]}")
    print(f"[DONE   {time.strftime('%Y-%m-%d %H:%M:%S')} GPU{gpu_id}] {label} ({dt:.1f}s)", flush=True)


def evals_done(out_dir: pathlib.Path, names: list[str]) -> bool:
    return all((out_dir / "eval" / n / "timing_summary.json").is_file() for n in names)


def run_prep():
    """Complete topo/path caches on CPU and DDIM gen_cong caches on GPU 1."""
    t0 = time.monotonic()
    subprocess.run(["git", "diff", "--exit-code", "HEAD", "--"], cwd=ROOT, check=True)
    prep_log_dir = P5 / "v2_prep_logs"
    prep_log_dir.mkdir(parents=True, exist_ok=True)

    env1 = os.environ.copy()
    env1["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env1["CUDA_VISIBLE_DEVICES"] = "1"
    env1["PYTHONPATH"] = str(ROOT)
    env1["PYTHONUNBUFFERED"] = "1"

    base_flags = [
        "--manifest", str(TR5069), "--manifest", str(VA5069),
        "--layout-cache-dir", str(LAYOUT_N14),
        "--topo-cache-dir", str(TOPO_N14),
        "--path-cache-dir", str(PATH_N14),
        "--gen-cache-dir", str(GEN_N14),
    ]
    p_topo = subprocess.Popen(
        [PY, "-m", "src.timing.prepare_v2_5069_caches", "--mode", "topo", "--workers", "12", *base_flags],
        cwd=ROOT, env=env1, stdout=(prep_log_dir / "topo.log").open("w", encoding="utf-8"), stderr=subprocess.STDOUT,
    )
    p_g1 = subprocess.Popen(
        [PY, "-m", "src.timing.prepare_v2_5069_caches", "--mode", "gen", "--batch-size", "32", "--shard-idx", "0", "--num-shards", "1", *base_flags],
        cwd=ROOT, env=env1, stdout=(prep_log_dir / "gen_all.log").open("w", encoding="utf-8"), stderr=subprocess.STDOUT,
    )
    rcs = [p_topo.wait(), p_g1.wait()]
    if any(r != 0 for r in rcs):
        raise RuntimeError(f"Prep failed rcs={rcs}; check {prep_log_dir}")
    print(f"V2_PREP_COMPLETE in {time.monotonic()-t0:.1f}s", flush=True)


def run_n14_256():
    """GPU 1: N14 256-cohort Unified-V2 (cond_gen) + Path-CQR."""
    gpu_id = "1"
    eval_flags = []
    for f in ALL_FAMS:
        eval_flags.extend(["--eval-manifest", str(MDIR / f"{f}.csv")])

    # N14 256-cohort Unified-V2 (directly compares architecture gain vs Unified-V1 s42_cond_gen)
    out256 = P5 / "n14_256_unified" / "s42_v2_cond_gen"
    if not (evals_done(out256, ALL_FAMS) and (out256 / "eval/nvdla-large/prediction_index.csv").is_file()):
        cmd = [
            PY, "-m", "src.timing.unified_timing",
            "--model-version", "v2",
            "--manifest", str(TR256), "--manifest", str(VA256),
            *eval_flags, "--output-dir", str(out256),
            "--spatial-mode", "cond_gen", "--residual-mode", "elmore",
            "--context-checkpoint", str(CKPT_N14),
            "--layout-cache-dir", str(LAYOUT_N14),
            "--context-cache-dir", str(COND_N14),
            "--gen-cache-dir", str(GEN_N14),
            "--topo-cache-dir", str(TOPO_N14),
            "--path-cache-dir", str(PATH_N14),
            "--cache-context-in-memory",
            "--epochs", "15", "--width", "64", "--layers", "2", "--batch-edges", "32768",
            "--lr", "0.001", "--w-tail", "1.0", "--smooth-beta", "0.5", "--seed", "42",
            "--export-predictions",
        ]
        if (out256 / "checkpoint_best.pt").is_file() and (out256 / "train_history.json").is_file():
            cmd.append("--eval-only")
        run_job(cmd, out256 / "run.log", "Unified-V2 N14 256 cond_gen s42", gpu_id=gpu_id)

    cqr256 = P5 / "unified_v2_256_path_cqr"
    if not (cqr256 / "path_cqr_summary.json").is_file():
        cmd = [
            PY, "-m", "src.timing.path_cqr",
            "--model-kind", "unified", "--checkpoint", str(out256 / "checkpoint_best.pt"),
            "--val-manifest", str(VA256), *eval_flags,
            "--output-dir", str(cqr256),
            "--layout-cache-dir", str(LAYOUT_N14),
            "--context-cache-dir", str(COND_N14),
            "--context-checkpoint", str(CKPT_N14),
            "--gen-cache-dir", str(GEN_N14),
            "--topo-cache-dir", str(TOPO_N14),
            "--max-path-layouts-eval", "10", "--few-shot-cal-layouts", "3",
        ]
        run_job(cmd, cqr256 / "run.log", "Path-CQR Unified-V2 256", gpu_id=gpu_id)


def run_8020():
    """GPU 1: CircuitNet 80/20 Unified-V2 (cond_gen, none)."""
    gpu_id = "1"
    for smode in ("cond_gen", "none"):
        label = f"unified_v2_{smode}_s42"
        out_dir = P5 / "n14_8020" / label
        if evals_done(out_dir, ["test_8020"]):
            print(f"[SKIP] 8020/{label}", flush=True)
            continue
        cmd = [
            PY, "-m", "src.timing.unified_timing",
            "--model-version", "v2", "--vnode-gate",
            "--manifest", str(SP_8020 / "train_8020.csv"),
            "--manifest", str(SP_8020 / "val_8020.csv"),
            "--eval-manifest", str(SP_8020 / "test_8020.csv"),
            "--output-dir", str(out_dir),
            "--spatial-mode", smode, "--residual-mode", "elmore",
            "--layout-cache-dir", str(LAYOUT_N14),
            "--context-cache-dir", str(COND_N14),
            "--gen-cache-dir", str(GEN_N14),
            "--topo-cache-dir", str(TOPO_N14),
            "--path-cache-dir", str(PATH_N14),
            "--epochs", "12", "--width", "64", "--layers", "2", "--batch-edges", "32768",
            "--lr", "0.001", "--w-tail", "2.0", "--smooth-beta", "0.25", "--seed", "42",
        ]
        if smode in ("cond_gen", "cond_full"):
            cmd.extend(["--context-checkpoint", str(CKPT_N14)])
        if (out_dir / "checkpoint_best.pt").is_file() and (out_dir / "train_history.json").is_file():
            cmd.append("--eval-only")
        run_job(cmd, out_dir / "run.log", f"80/20 {label}", gpu_id=gpu_id)


def run_short_suite():
    run_n14_256()
    run_8020()
    print("GPU03_SHORT_V2_COMPLETE", flush=True)


def run_gpu1_full5069():
    """GPU 1: N14 Full 5,069-layout Unified-V2 cond_gen + 5-family eval + Path-CQR + §8.1 Closure."""
    gpu_id = "1"
    out_5069 = P5 / "n14_5069_unified_v2" / "s42_v2_cond_gen"
    eval_flags = []
    for f in ALL_FAMS:
        eval_flags.extend(["--eval-manifest", str(MDIR / f"{f}.csv")])
    if not (evals_done(out_5069, ALL_FAMS) and (out_5069 / "eval/nvdla-large/prediction_index.csv").is_file()):
        cmd = [
            PY, "-m", "src.timing.unified_timing",
            "--model-version", "v2", "--vnode-gate",
            "--manifest", str(TR5069), "--manifest", str(VA5069),
            *eval_flags, "--output-dir", str(out_5069),
            "--spatial-mode", "cond_gen", "--residual-mode", "elmore",
            "--context-checkpoint", str(CKPT_N14),
            "--layout-cache-dir", str(LAYOUT_N14),
            "--context-cache-dir", str(COND_N14),
            "--gen-cache-dir", str(GEN_N14),
            "--topo-cache-dir", str(TOPO_N14),
            "--path-cache-dir", str(PATH_N14),
            "--cache-context-in-memory",
            "--epochs", "12", "--width", "64", "--layers", "2", "--batch-edges", "32768",
            "--lr", "0.001", "--w-tail", "2.0", "--smooth-beta", "0.25", "--seed", "42",
            "--export-predictions",
        ]
        if (out_5069 / "checkpoint_best.pt").is_file() and (out_5069 / "train_history.json").is_file():
            cmd.append("--eval-only")
        run_job(cmd, out_5069 / "run.log", "Unified-V2 N14 Full-5069 cond_gen s42", gpu_id=gpu_id)

    # Path-CQR on Full-5069 Unified-V2
    cqr5069 = P5 / "unified_v2_5069_path_cqr"
    if not (cqr5069 / "path_cqr_summary.json").is_file():
        cmd = [
            PY, "-m", "src.timing.path_cqr",
            "--model-kind", "unified", "--checkpoint", str(out_5069 / "checkpoint_best.pt"),
            "--val-manifest", str(VA5069), *eval_flags,
            "--output-dir", str(cqr5069),
            "--layout-cache-dir", str(LAYOUT_N14),
            "--context-cache-dir", str(COND_N14),
            "--context-checkpoint", str(CKPT_N14),
            "--gen-cache-dir", str(GEN_N14),
            "--topo-cache-dir", str(TOPO_N14),
            "--max-path-layouts-eval", "10", "--few-shot-cal-layouts", "3",
        ]
        run_job(cmd, cqr5069 / "run.log", "Path-CQR Unified-V2 Full-5069", gpu_id=gpu_id)

    # §8.1 Endpoint Closure re-eval including Unified_V2_5069 alongside B, CD_c64_proj, Unified_V1
    clos_root = P5 / "closure_unified_v2"
    for fam in ALL_FAMS:
        f_out = clos_root / fam
        if (f_out / "closure_summary_cell_proxy.csv").is_file() and (f_out / "closure_summary_wire_only.csv").is_file():
            print(f"[SKIP] closure_v2/{fam}", flush=True)
            continue
        cmd = [
            PY, "-m", "src.timing.phase4_closure",
            "--family-manifest", str(MDIR / f"{fam}.csv"),
            "--export-spec", f"CD_c64_proj={ROOT / 'reproduction/timing/phase3_full5080/runs/42/route/CD_c64_proj/eval' / fam}",
            "--export-spec", f"Unified_V1_256={P5 / 'n14_256_unified/s42_cond_gen/eval' / fam}",
            "--export-spec", f"Unified_V2_5069={out_5069 / 'eval' / fam}",
            "--output-dir", str(f_out),
        ]
        run_job(cmd, f_out / "run.log", f"§8.1 Closure V2 {fam}", gpu_id=gpu_id)
    print("GPU03_GPU1_V2_COMPLETE", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--phase", choices=("prep", "n14_256", "8020", "short", "full5069", "all"), required=True)
    args = p.parse_args()
    if args.phase in ("prep", "all"):
        run_prep()
    if args.phase in ("n14_256", "all"):
        run_n14_256()
    if args.phase == "8020":
        run_8020()
    if args.phase == "short":
        run_short_suite()
    if args.phase in ("full5069", "all"):
        run_gpu1_full5069()
    if args.phase == "all":
        run_8020()


if __name__ == "__main__":
    main()
