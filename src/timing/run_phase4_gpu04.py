#!/usr/bin/env python3
"""GPU04 Phase 4 queue (RTX 4090 GPU 1, 24 GiB + CPU):
1. §8.1 Endpoint closure & 25%-relief optimization proxy across all 5 N14 families (CPU, phase3_full5080 exports).
2. §8.3 Quantile delay uncertainty + CQR calibration (CD_quantile & CD_quantile_gen on 256-cohort, 4 families <=16 GiB; nvdla-large eval later on gpu03).
3. §8.2 256x256 Timing Risk Map (5,069 train + 48 val + 5 eval families: TimingVAE, DetRiskUNet, TimingControlNet DDIM-50).
"""
import os
import pathlib
import shutil
import subprocess
import time

ROOT = pathlib.Path("/home/yxwang1/AIPnR/CLDRoute")
PY = str(ROOT / ".venv-gpu03/bin/python")

OUT5080 = ROOT / "reproduction/timing/phase3_full5080"
MDIR = OUT5080 / "manifests"
ALL_FAMS = ["Vortex-small", "Vortex-large", "nvdla-small", "nvdla-large", "openc910-1"]
FAMS_24G = ["Vortex-small", "Vortex-large", "nvdla-small", "openc910-1"]

TR256 = ROOT / "reproduction/timing/phase3_multifamily/train_manifest.csv"
VA256 = ROOT / "reproduction/timing/phase3_multifamily/val_manifest.csv"
LAYOUT_CACHE = OUT5080 / "cache/layouts"
COND_CACHE = OUT5080 / "cache/conditioner"
COND_CKPT = ROOT / "reproduction/test_eval/checkpoints/n14_cong_control/ldm_Cong_control_best_gen.pt"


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


def run_closure():
    cl_root = ROOT / "reproduction/timing/phase4_closure"
    s2_eval = OUT5080 / "runs/42/route"
    for fam in ALL_FAMS:
        out_dir = cl_root / fam
        if (out_dir / "closure_summary_cell_proxy.csv").is_file() and (out_dir / "closure_summary_wire_only.csv").is_file():
            print(f"[SKIP Closure] {fam}", flush=True)
            continue
        cmd = [
            PY, "-m", "src.timing.phase4_closure",
            "--family-manifest", str(MDIR / f"{fam}.csv"),
            "--export-spec", f"B={s2_eval / 'B/eval' / fam}",
            "--export-spec", f"C={s2_eval / 'C/eval' / fam}",
            "--export-spec", f"CD_c64_proj={s2_eval / 'CD_c64_proj/eval' / fam}",
            "--output-dir", str(out_dir),
        ]
        run_job(cmd, out_dir / "run.log", f"Phase4-Closure {fam}")


def prepare_merged_gen_cache() -> pathlib.Path:
    merged = ROOT / "reproduction/timing/phase4_uncertainty/cache/gen_cong"
    merged.mkdir(parents=True, exist_ok=True)
    src1 = ROOT / "reproduction/timing/phase3_fusion_ext/cache/gen_cong"
    src2 = ROOT / "reproduction/timing/phase3_all_n14_families/cache/gen_cong"
    shutil.copy2(src1 / "gen_cong_summary.json", merged / "gen_cong_summary.json")
    for src in (src1, src2):
        for pt in src.glob("*.pt"):
            dst = merged / pt.name
            if not dst.exists():
                dst.symlink_to(pt)
    print(f"[INFO] merged gen_cong entries: {len(list(merged.glob('*.pt')))}", flush=True)
    return merged


def run_uncertainty():
    unc_root = ROOT / "reproduction/timing/phase4_uncertainty"
    merged_gen = prepare_merged_gen_cache()
    eval_flags = []
    for fam in FAMS_24G:
        eval_flags.extend(["--eval-manifest", str(MDIR / f"{fam}.csv")])

    for name, extra in [
        ("CD_quantile", []),
        ("CD_quantile_gen", ["--gen-cache-dir", str(merged_gen)]),
    ]:
        out_dir = unc_root / name
        if (out_dir / "uncertainty_summary.json").is_file():
            print(f"[SKIP Uncertainty] {name}", flush=True)
            continue
        cmd = [
            PY, "-m", "src.timing.phase4_uncertainty",
            "--train-manifest", str(TR256), "--val-manifest", str(VA256),
            *eval_flags, "--output-dir", str(out_dir),
            "--layout-cache-dir", str(LAYOUT_CACHE),
            "--context-cache-dir", str(COND_CACHE),
            "--context-checkpoint", str(COND_CKPT),
            "--epochs", "15", "--seed", "42", "--width", "64", "--layers", "2",
            "--batch-edges", "32768", "--lr", "0.001",
            *extra,
        ]
        run_job(cmd, out_dir / "run.log", f"Phase4-Uncertainty {name}")


def run_risk_map():
    rm_root = ROOT / "reproduction/timing/phase4_risk_map"
    if (rm_root / "risk_map_comparison.json").is_file():
        print("[SKIP RiskMap]", flush=True)
        return
    eval_flags = []
    for fam in ALL_FAMS:
        eval_flags.extend(["--eval-manifest", str(MDIR / f"{fam}.csv")])
    cmd = [
        PY, "-m", "src.timing.phase4_risk_map",
        "--train-manifest", str(OUT5080 / "train_verified_manifest.csv"),
        "--val-manifest", str(OUT5080 / "val_manifest.csv"),
        *eval_flags,
        "--layout-cache-dir", str(LAYOUT_CACHE),
        "--output-dir", str(rm_root),
        "--vae-epochs", "40", "--det-epochs", "20", "--ldm-epochs", "35", "--seed", "42",
    ]
    run_job(cmd, rm_root / "run.log", "Phase4-RiskMap 5253")


def main():
    t0 = time.monotonic()
    run_closure()
    run_uncertainty()
    run_risk_map()
    print(f"GPU04_PHASE4_COMPLETE in {time.monotonic()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
