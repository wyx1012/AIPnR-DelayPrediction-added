#!/usr/bin/env python3
"""Stage 2 Option 1 controller on gpu03 GPU 1: seed=42 B, C, CD_c64_proj on 5,069 layouts + 5-family 184-layout eval."""
import csv
import fcntl
import json
import pathlib
import subprocess
import time

ROOT = pathlib.Path("/home/yxwang1/AIPnR/CLDRoute")
OUT_ROOT = ROOT / "reproduction/timing/phase3_full5080"
PY = str(ROOT / ".venv-gpu03/bin/python")
TRAIN_MANIFEST = OUT_ROOT / "train_verified_manifest.csv"
VAL_MANIFEST = OUT_ROOT / "val_manifest.csv"
LAYOUT_CACHE = OUT_ROOT / "cache/layouts"
COND_CACHE = OUT_ROOT / "cache/conditioner"
COND_CKPT = pathlib.Path("/home/yxwang1/AIPnR/CLDRoute/reproduction/test_eval/checkpoints/n14_cong_control/ldm_Cong_control_best_gen.pt")

ARMS = [
    ("B", ["--model", "graph_only"]),
    ("C", ["--model", "raw_raster", "--context_cache_dir", str(COND_CACHE), "--cache_context_in_memory"]),
    ("CD_c64_proj", [
        "--model", "conditioner", "--context_scales", "raw,c64", "--context_proj_dim", "64",
        "--context_checkpoint", str(COND_CKPT),
        "--context_cache_dir", str(COND_CACHE), "--cache_context_in_memory",
    ]),
]


def check_diff():
    subprocess.run(["git", "diff", "--exit-code", "HEAD", "--"], cwd=ROOT, check=True)


def run_monitored(mon_dir: pathlib.Path, job_name: str, spec: dict):
    check_diff()
    mon_dir.mkdir(parents=True, exist_ok=True)
    spec_path = mon_dir / f"{job_name}_spec.json"
    spec_path.write_text(json.dumps(spec, indent=2))
    full_cmd = [PY, "-m", "src.timing.phase3_full5080_monitor", "--gpu", "--files", str(mon_dir), job_name,
                PY, "-m", "src.timing.phase3_full5080_stage2_worker", str(spec_path)]
    print(f"[LAUNCH {time.strftime('%Y-%m-%d %H:%M:%S')}] {job_name}", flush=True)
    t0 = time.monotonic()
    rc = subprocess.run(full_cmd, cwd=ROOT).returncode
    check_diff()
    if rc != 0:
        raise RuntimeError(f"Job {job_name} failed with exit code {rc}")
    mon = json.loads((mon_dir / f"{job_name}_monitor.json").read_text())
    if mon["gpu0_compute_observations"] != 0:
        raise RuntimeError(f"GPU 0 violation in {job_name}: {mon}")
    print(f"[DONE {job_name}] {time.monotonic() - t0:.1f}s, peak_gpu1={mon['peak_gpu1_memory_mib']} MiB, peak_rss={mon['peak_main_hwm_bytes']/1e9:.2f} GB, gpu0_obs=0", flush=True)


def prepare_family_eval_manifests() -> list[tuple[str, str, pathlib.Path]]:
    mdir = OUT_ROOT / "manifests"
    mdir.mkdir(parents=True, exist_ok=True)
    specs = [
        ("Vortex-small", "val", OUT_ROOT / "val_all_families_manifest.csv"),
        ("Vortex-large", "val", OUT_ROOT / "val_all_families_manifest.csv"),
        ("nvdla-small", "test", OUT_ROOT / "test_all_families_manifest.csv"),
        ("nvdla-large", "test", OUT_ROOT / "test_all_families_manifest.csv"),
        ("openc910-1", "test", OUT_ROOT / "test_all_families_manifest.csv"),
    ]
    out = []
    for fam, split, src_csv in specs:
        dst = mdir / f"{fam}.csv"
        if not dst.exists():
            with src_csv.open(newline="", encoding="utf-8") as fh:
                reader = csv.DictReader(fh)
                rows = [r for r in reader if r["base_design"] == fam]
                fields = reader.fieldnames
            with dst.open("w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)
        out.append((fam, split, dst))
    return out


def summarize():
    eval_fams = ["Vortex-small", "Vortex-large", "nvdla-small", "nvdla-large", "openc910-1"]
    csv_rows = []
    for arm, _ in ARMS:
        tdir = OUT_ROOT / "runs/42/route" / arm / "train"
        meta = json.loads((tdir / "run_metadata.json").read_text())
        for fam in eval_fams:
            ts = json.loads((OUT_ROOT / "runs/42/route" / arm / "eval" / fam / "timing_summary.json").read_text())
            m = ts["metrics"]
            csv_rows.append({
                "seed": 42, "model": arm, "family": fam, "split": ts["split"],
                "layouts": ts["layout_count"], "best_epoch": meta["best_epoch"],
                "overall_mae_ps": m["overall"]["micro"]["mae_ps"],
                "overall_rmse_ps": m["overall"]["micro"]["rmse_ps"],
                "overall_r2": m["overall"]["micro"]["r2"],
                "overall_top1": m["overall"]["micro"]["top1_recall"],
                "macro_mae_ps": m["overall"]["macro_per_layout"]["mae_ps"],
                "macro_r2": m["overall"]["macro_per_layout"]["r2"],
                "macro_top1": m["overall"]["macro_per_layout"]["top1_recall"],
                "long_wire_mae_ps": m["long_wire"]["micro"]["mae_ps"],
                "long_wire_r2": m["long_wire"]["micro"]["r2"],
                "long_wire_top1": m["long_wire"]["micro"]["top1_recall"],
                "high_fanout_mae_ps": m["high_fanout"]["micro"]["mae_ps"],
                "high_fanout_r2": m["high_fanout"]["micro"]["r2"],
                "high_fanout_top1": m["high_fanout"]["micro"]["top1_recall"],
                "positive_delay_r2": m["positive_delay"]["micro"]["r2"],
                "eval_wall_seconds": ts["eval_wall_seconds"],
            })
    sum_csv = OUT_ROOT / "stage2_seed42_summary.csv"
    with sum_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)
    (OUT_ROOT / "stage2_seed42_summary.json").write_text(json.dumps(csv_rows, indent=2))
    print(f"Wrote {sum_csv} ({len(csv_rows)} rows)", flush=True)


def main():
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    with (OUT_ROOT / "stage2.lock").open("a") as lockf:
        fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
        eval_specs = prepare_family_eval_manifests()
        for arm, arm_flags in ARMS:
            arm_root = OUT_ROOT / "runs/42/route" / arm
            tr_dir = arm_root / "train"
            mon_dir = arm_root / "monitors"
            ckpt = tr_dir / "checkpoint.pt"
            meta_p = tr_dir / "run_metadata.json"
            done_train = False
            if ckpt.is_file() and meta_p.is_file():
                hist = list(csv.DictReader((tr_dir / "loss_history.csv").open())) if (tr_dir / "loss_history.csv").is_file() else []
                if len(hist) >= 15:
                    done_train = True
                    print(f"[SKIP TRAIN] {arm} already has 15 epochs", flush=True)
            if not done_train:
                run_monitored(mon_dir, f"train_{arm}_s42", {
                    "kind": "train",
                    "prep_out": f"42/route/{arm}/train/preprocessing.json",
                    "args": [
                        "--manifest", str(TRAIN_MANIFEST), "--manifest", str(VAL_MANIFEST),
                        "--train-split", "train", "--output-dir", str(tr_dir),
                        "--device", "cuda", "--seed", "42", "--epochs", "15",
                        "--width", "64", "--layers", "2", "--batch_edges", "32768",
                        "--lr", "0.001", "--loss", "huber", "--target_transform", "log1p",
                        "--zero_policy", "keep", "--missing-positions", "mask", "--shuffle-layouts",
                        "--graph_stage", "route", "--label_stage", "route",
                        "--layout_cache_dir", str(LAYOUT_CACHE),
                        *arm_flags,
                    ],
                })

            for fam, split, fam_csv in eval_specs:
                ev_dir = arm_root / "eval" / fam
                if (ev_dir / "timing_summary.json").is_file():
                    print(f"[SKIP EVAL] {arm}/{fam} already done", flush=True)
                    continue
                run_monitored(mon_dir, f"eval_{arm}_{fam}_s42", {
                    "kind": "eval",
                    "args": [
                        "--manifest", str(TRAIN_MANIFEST), "--manifest", str(VAL_MANIFEST), "--evaluation-manifest", str(fam_csv),
                        "--checkpoint", str(ckpt), "--output-dir", str(ev_dir),
                        "--split", split, "--batch_edges", "32768", "--export_format", "npz",
                        "--layout_cache_dir", str(LAYOUT_CACHE), "--context_cache_dir", str(COND_CACHE),
                        "--device", "cuda",
                    ],
                })
        summarize()
        print("STAGE2_OPTION1_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
