#!/usr/bin/env python3
"""P2-1: N14 Strictly-Nested Low-Data-Efficiency Curve (256 -> 512 -> 1024 -> 2048 -> 5069).

Compares 4 spatial representation routes on fixed `Unified-V2 (--vnode-gate)` backbone:
  1. none          : Pure netlist graph baseline (no spatial context)
  2. place_cnn     : End-to-end 2D PlacementSpatialEncoder CNN trained from scratch
  3. sup_cond      : Frozen SupervisedConditioner c64 (non-diffusion congestion pretraining)
  4. cld_cond_full : Frozen CLDRoute c64 (conditional latent diffusion pretraining)

Runs through `src.timing.run_p1_3_budgeted_gpu03` (`--max-cpu-gb 0.0` by default on 24 GiB GPUs
when train <= RISCY so `cat`-free inference handles 6.46M-node `nvdla-large` eval cleanly < 23.1 GiB).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import pathlib
import random
import subprocess
import time

ROOT = pathlib.Path("/home/yxwang1/AIPnR/CLDRoute")
PY = str(ROOT / ".venv-gpu03/bin/python")
P5 = ROOT / "reproduction/timing/phase5_unified"
LAYOUT_N14 = ROOT / "reproduction/timing/phase3_full5080/cache/layouts"
COND_CLD_N14 = ROOT / "reproduction/timing/phase3_full5080/cache/conditioner"
TOPO_N14 = P5 / "cache/topo_n14"
PATH_N14 = P5 / "cache/paths_n14"
CKPT_CLD_N14 = ROOT / "reproduction/test_eval/checkpoints/n14_cong_control/ldm_Cong_control_best_gen.pt"

TR256 = ROOT / "reproduction/timing/phase3_multifamily/train_manifest.csv"
VA5069 = ROOT / "reproduction/timing/phase3_full5080/val_manifest.csv"
TR5069 = ROOT / "reproduction/timing/phase3_full5080/train_verified_manifest.csv"
MDIR = ROOT / "reproduction/timing/phase3_full5080/manifests"

SUP_CKPT = P5 / "step2_supervised_cond/ckpt/sup_Cong_control_best.pt"
SUP_COND_CACHE = P5 / "step2_supervised_cond/cond_cache"

ALL_FAMS = ["Vortex-small", "Vortex-large", "nvdla-small", "nvdla-large", "openc910-1"]
UNSEEN4 = ["Vortex-large", "nvdla-small", "nvdla-large", "openc910-1"]
UNSEEN3 = ["nvdla-small", "nvdla-large", "openc910-1"]
SCALES = [256, 512, 1024, 2048, 5069]
MODES = ["none", "place_cnn", "sup_cond", "cld_cond_full"]

OUT_ROOT = P5 / "step4_p2_1_data_efficiency"
SPLIT_DIR = OUT_ROOT / "splits"
REUSE_5069_CLD = P5 / "n14_5069_unified_v2/s42_v2_cond_full"


def build_nested_manifests() -> dict[int, pathlib.Path]:
    """Build deterministically nested train manifests 256 ⊂ 512 ⊂ 1024 ⊂ 2048 ⊂ 5069."""
    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    with TR256.open(encoding="utf-8") as fh:
        r256 = list(csv.DictReader(fh))
        fieldnames = list(r256[0].keys())
    with TR5069.open(encoding="utf-8") as fh:
        r5069 = list(csv.DictReader(fh))

    s256 = {r["sample_id"] for r in r256}
    s5069 = {r["sample_id"] for r in r5069}
    if not s256.issubset(s5069):
        raise ValueError(f"TR256 not subset of TR5069: extra={sorted(s256 - s5069)[:5]}")

    by_fam: dict[str, list[dict]] = {}
    for r in r5069:
        if r["sample_id"] in s256:
            continue
        fam = r.get("base_design") or r["sample_id"].split("_freq_")[0]
        by_fam.setdefault(fam, []).append(r)

    rng = random.Random(20261215)
    fams = sorted(by_fam.keys())
    for fam in fams:
        by_fam[fam].sort(key=lambda r: r["sample_id"])
        rng.shuffle(by_fam[fam])

    # Interleave remaining samples round-robin across training families so every nested prefix is balanced
    rem_ordered: list[dict] = []
    idx = 0
    while True:
        added = False
        for fam in fams:
            lst = by_fam[fam]
            if idx < len(lst):
                rem_ordered.append(lst[idx])
                added = True
        if not added:
            break
        idx += 1

    full_nested = list(r256) + rem_ordered
    assert len(full_nested) == len(r5069), (len(full_nested), len(r5069))

    out_paths: dict[int, pathlib.Path] = {}
    prev_ids: set[str] = set()
    for n in SCALES:
        sub = full_nested[:n]
        cur_ids = {r["sample_id"] for r in sub}
        assert len(cur_ids) == n and prev_ids.issubset(cur_ids)
        prev_ids = cur_ids
        p = SPLIT_DIR / f"train_{n}.csv"
        tmp = SPLIT_DIR / f"train_{n}.tmp.csv"
        with tmp.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(sub)
        tmp.replace(p)
        out_paths[n] = p
    return out_paths


def evals_done(out_dir: pathlib.Path) -> bool:
    return all((out_dir / "eval" / f / "timing_summary.json").is_file() for f in ALL_FAMS)


def resolve_arm_dir(scale: int, mode: str, seed: int, epochs: int) -> tuple[pathlib.Path, bool]:
    """Return (dir_path, is_reused_full5069)."""
    own = OUT_ROOT / f"runs/s{seed}_n{scale}_{mode}"
    if evals_done(own):
        return own, False
    if scale == 5069 and mode == "cld_cond_full" and seed == 42 and epochs == 12 and evals_done(REUSE_5069_CLD):
        return REUSE_5069_CLD, True
    return own, False


def aggregate_results(scales: list[int], modes: list[str], seed: int, epochs: int):
    per_fam_rows: list[dict] = []
    macro_rows: list[dict] = []

    for scale in scales:
        for mode in modes:
            od, reused = resolve_arm_dir(scale, mode, seed, epochs)
            if not evals_done(od):
                continue
            fam_map: dict[str, dict] = {}
            for fam in ALL_FAMS:
                tf = od / "eval" / fam / "timing_summary.json"
                ts = json.loads(tf.read_text(encoding="utf-8"))
                sc = ts.get("scopes") or ts.get("metrics") or {}
                ov = sc["overall"].get("micro", sc["overall"])
                az = sc["all_zero"].get("micro", sc["all_zero"])
                lw = sc["long_wire"].get("micro", sc["long_wire"])
                eq = ts.get("edge_q_raw") or {}
                rec = {
                    "scale": scale,
                    "mode": mode,
                    "seed": seed,
                    "family": fam,
                    "mae_ps": float(ov["mae_ps"]),
                    "rmse_ps": float(ov["rmse_ps"]),
                    "r2": float(ov["r2"]),
                    "top1_pct": 100.0 * float(ov["top1_recall"]),
                    "lw_r2": float(lw["r2"]),
                    "az_mae_ps": float(az["mae_ps"]),
                    "raw_cov80_pct": 100.0 * float(eq.get("cov_80_all", 0.0)),
                    "raw_width_ps": float(eq.get("width_ps_all", 0.0)),
                    "source": "reused_p0_2_s42_v2_cond_full" if reused else f"p2_1_ep{epochs}",
                }
                per_fam_rows.append(rec)
                fam_map[fam] = rec

            for cohort, fam_list in (("Unseen-4", UNSEEN4), ("Unseen-3", UNSEEN3), ("All-5", ALL_FAMS)):
                n_f = float(len(fam_list))
                macro_rows.append({
                    "scale": scale,
                    "mode": mode,
                    "seed": seed,
                    "cohort": cohort,
                    "mae_ps": sum(fam_map[f]["mae_ps"] for f in fam_list) / n_f,
                    "rmse_ps": sum(fam_map[f]["rmse_ps"] for f in fam_list) / n_f,
                    "r2": sum(fam_map[f]["r2"] for f in fam_list) / n_f,
                    "top1_pct": sum(fam_map[f]["top1_pct"] for f in fam_list) / n_f,
                    "lw_r2": sum(fam_map[f]["lw_r2"] for f in fam_list) / n_f,
                    "az_mae_ps": sum(fam_map[f]["az_mae_ps"] for f in fam_list) / n_f,
                    "source": fam_map[ALL_FAMS[0]]["source"],
                })

    if per_fam_rows:
        fp = OUT_ROOT / "p2_1_data_efficiency_per_family.csv"
        with fp.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(per_fam_rows[0].keys()))
            w.writeheader()
            w.writerows(per_fam_rows)
        mp = OUT_ROOT / "p2_1_data_efficiency_macro.csv"
        with mp.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(macro_rows[0].keys()))
            w.writeheader()
            w.writerows(macro_rows)
        print(f"[AGGREGATED] per_fam={len(per_fam_rows)} macro={len(macro_rows)} -> {mp}", flush=True)


def run_cell(train_csv: pathlib.Path, scale: int, mode: str, seed: int, epochs: int, max_cpu_gb: float):
    od, reused = resolve_arm_dir(scale, mode, seed, epochs)
    if evals_done(od):
        tag = "REUSED" if reused else "SKIP_DONE"
        print(f"[{tag}] scale={scale} mode={mode} seed={seed} -> {od}", flush=True)
        return

    subprocess.run(["git", "diff", "--exit-code", "HEAD", "--"], cwd=ROOT, check=True)
    od.mkdir(parents=True, exist_ok=True)
    eval_flags: list[str] = []
    for fam in ALL_FAMS:
        eval_flags.extend(["--eval-manifest", str(MDIR / f"{fam}.csv")])

    cmd = [
        PY, "-u", "-m", "src.timing.run_p1_3_budgeted_gpu03",
        "--max-cpu-gb", str(max_cpu_gb),
        "--model-version", "v2", "--vnode-gate",
        "--manifest", str(train_csv), "--manifest", str(VA5069),
        *eval_flags, "--output-dir", str(od),
        "--residual-mode", "elmore",
        "--layout-cache-dir", str(LAYOUT_N14),
        "--topo-cache-dir", str(TOPO_N14),
        "--path-cache-dir", str(PATH_N14),
        "--epochs", str(epochs), "--width", "64", "--layers", "2",
        "--batch-edges", "32768", "--lr", "0.001",
        "--w-tail", "2.0", "--smooth-beta", "0.25", "--seed", str(seed),
    ]
    if mode == "none":
        cmd.extend(["--spatial-mode", "none"])
    elif mode == "place_cnn":
        cmd.extend(["--spatial-mode", "place_cnn"])
    elif mode == "sup_cond":
        SUP_COND_CACHE.mkdir(parents=True, exist_ok=True)
        cmd.extend([
            "--spatial-mode", "cond_full",
            "--context-checkpoint", str(SUP_CKPT),
            "--context-cache-dir", str(SUP_COND_CACHE),
        ])
    elif mode == "cld_cond_full":
        cmd.extend([
            "--spatial-mode", "cond_full",
            "--context-checkpoint", str(CKPT_CLD_N14),
            "--context-cache-dir", str(COND_CLD_N14),
        ])
    else:
        raise ValueError(mode)

    if (od / "checkpoint_best.pt").is_file() and (od / "train_history.json").is_file():
        cmd.append("--eval-only")

    env = os.environ.copy()
    env.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    env["PYTHONPATH"] = str(ROOT)
    env["PYTHONUNBUFFERED"] = "1"

    log_p = od / "run.log"
    print(f"[LAUNCH {time.strftime('%Y-%m-%d %H:%M:%S')}] scale={scale} mode={mode} seed={seed}", flush=True)
    with log_p.open("w", encoding="utf-8") as fh:
        rc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=fh, stderr=subprocess.STDOUT).returncode
    if rc != 0:
        tail = log_p.read_text(errors="replace")[-1500:]
        raise RuntimeError(f"Failed scale={scale} mode={mode} rc={rc}:\n{tail}")
    print(f"[DONE   {time.strftime('%Y-%m-%d %H:%M:%S')}] scale={scale} mode={mode} seed={seed}", flush=True)


def main():
    p = argparse.ArgumentParser(description="P2-1 N14 Data-Efficiency Curve Runner")
    p.add_argument("--scales", type=int, nargs="+", default=SCALES)
    p.add_argument("--modes", type=str, nargs="+", default=MODES)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--max-cpu-gb", type=float, default=0.0)
    p.add_argument("--build-only", action="store_true")
    p.add_argument("--aggregate-only", action="store_true")
    args = p.parse_args()

    split_paths = build_nested_manifests()
    if args.build_only:
        for n, sp in split_paths.items():
            print(f"[SPLIT] N={n} -> {sp}", flush=True)
        return

    if not args.aggregate_only:
        for scale in args.scales:
            for mode in args.modes:
                run_cell(split_paths[scale], scale, mode, args.seed, args.epochs, args.max_cpu_gb)
                aggregate_results(SCALES, MODES, args.seed, args.epochs)

    aggregate_results(SCALES, MODES, args.seed, args.epochs)
    print("P2_1_RUN_FINISHED", flush=True)


if __name__ == "__main__":
    main()
