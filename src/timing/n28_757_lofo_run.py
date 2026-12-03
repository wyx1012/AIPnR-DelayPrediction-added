#!/usr/bin/env python3
"""Run 3-fold N28 753-layout LOFO x 2 stages (post_route vs place) x 3 models (B, C, CD_c64_proj) on gpu04 dual RTX 4090s."""
import csv
import json
import os
import pathlib
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .evaluate import Metrics

ROOT = pathlib.Path("/home/yxwang1/AIPnR/CLDRoute")
PY = str(ROOT / ".venv-gpu03/bin/python")
N28_DIR = ROOT / "reproduction/timing/n28_757"
FOLDS_DIR = N28_DIR / "folds"
LAYOUT_CACHE = N28_DIR / "cache/layouts"
COND_CACHE = N28_DIR / "cache/conditioner"
COND_CKPT = ROOT / "reproduction/test_eval/checkpoints/n28_cong_control/ldm_Cong_control_best_gen.pt"
RUNS_DIR = N28_DIR / "runs/42"

FAMILIES = ("RISCY-a", "RISCY-FPU-a", "zero-riscy-a")
ARMS = [
    ("B", ["--model", "graph_only"]),
    ("C", ["--model", "raw_raster", "--context_cache_dir", str(COND_CACHE), "--cache_context_in_memory"]),
    ("CD_c64_proj", [
        "--model", "conditioner", "--context_scales", "raw,c64", "--context_proj_dim", "64",
        "--context_checkpoint", str(COND_CKPT),
        "--context_cache_dir", str(COND_CACHE), "--cache_context_in_memory",
    ]),
]


def run_cmd(cmd: list[str], env: dict[str, str], log_path: pathlib.Path, label: str):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    print(f"[LAUNCH {time.strftime('%H:%M:%S')}] {label}", flush=True)
    with log_path.open("w", encoding="utf-8") as fh:
        rc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=fh, stderr=subprocess.STDOUT).returncode
    dt = time.monotonic() - t0
    if rc != 0:
        tail = log_path.read_text(errors="replace")[-1500:]
        raise RuntimeError(f"{label} failed (rc={rc}) after {dt:.1f}s:\n{tail}")
    print(f"[DONE   {time.strftime('%H:%M:%S')}] {label} ({dt:.1f}s)", flush=True)


def run_stage_queue(stage: str, gpu_id: int):
    env = os.environ.copy()
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    for fam in FAMILIES:
        tr_csv = FOLDS_DIR / fam / f"{stage}_train.csv"
        va_csv = FOLDS_DIR / fam / f"{stage}_val.csv"
        te_csv = FOLDS_DIR / fam / f"{stage}_test.csv"
        for arm, arm_flags in ARMS:
            arm_dir = RUNS_DIR / fam / stage / arm
            tr_dir = arm_dir / "train"
            ev_dir = arm_dir / "eval"
            ckpt = tr_dir / "checkpoint.pt"
            meta_p = tr_dir / "run_metadata.json"
            hist_p = tr_dir / "loss_history.csv"
            done_tr = False
            if ckpt.is_file() and meta_p.is_file() and hist_p.is_file():
                with hist_p.open(newline="", encoding="utf-8") as fh:
                    if sum(1 for _ in csv.DictReader(fh)) >= 15:
                        done_tr = True
            if done_tr:
                print(f"[SKIP TRAIN] {fam}/{stage}/{arm}", flush=True)
            else:
                cmd = [
                    PY, "-m", "src.timing.train",
                    "--manifest", str(tr_csv), "--manifest", str(va_csv),
                    "--train-split", "train", "--output-dir", str(tr_dir),
                    "--device", "cuda", "--seed", "42", "--epochs", "15",
                    "--width", "64", "--layers", "2", "--batch_edges", "32768",
                    "--lr", "0.001", "--loss", "huber", "--target_transform", "log1p",
                    "--zero_policy", "keep", "--missing-positions", "mask", "--shuffle-layouts",
                    "--cache-layouts", "--graph_stage", "route", "--label_stage", "route",
                    "--layout_cache_dir", str(LAYOUT_CACHE),
                    *arm_flags,
                ]
                run_cmd(cmd, env, arm_dir / "train.log", f"GPU{gpu_id} train {fam}/{stage}/{arm}")

            if (ev_dir / "timing_summary.json").is_file() and (ev_dir / "prediction_index.csv").is_file():
                print(f"[SKIP EVAL]  {fam}/{stage}/{arm}", flush=True)
            else:
                cmd = [
                    PY, "-m", "src.timing.evaluate",
                    "--manifest", str(tr_csv), "--manifest", str(va_csv),
                    "--evaluation-manifest", str(te_csv), "--split", "test",
                    "--checkpoint", str(ckpt), "--output-dir", str(ev_dir),
                    "--batch_edges", "32768", "--export_format", "npz",
                    "--layout_cache_dir", str(LAYOUT_CACHE),
                    "--context_cache_dir", str(COND_CACHE),
                    "--device", "cuda",
                ]
                run_cmd(cmd, env, arm_dir / "eval.log", f"GPU{gpu_id} eval  {fam}/{stage}/{arm}")


def eval_common_mask(ev_pr: pathlib.Path, ev_pl: pathlib.Path) -> dict:
    with (ev_pr / "prediction_index.csv").open(newline="", encoding="utf-8") as fh:
        idx_pr = {r["sample_id"]: ev_pr / r["file"] for r in csv.DictReader(fh)}
    with (ev_pl / "prediction_index.csv").open(newline="", encoding="utf-8") as fh:
        idx_pl = {r["sample_id"]: ev_pl / r["file"] for r in csv.DictReader(fh)}
    sids = sorted(idx_pr.keys())
    assert set(sids) == set(idx_pl.keys())

    acc = {st: {sc: Metrics() for sc in ("overall", "positive_delay")} for st in ("post_route", "place")}
    mac = {st: {sc: [] for sc in ("overall", "positive_delay")} for st in ("post_route", "place")}
    total_pr_arcs, total_pl_arcs, total_common_arcs = 0, 0, 0

    for sid in sids:
        dpr = np.load(idx_pr[sid])
        dpl = np.load(idx_pl[sid])
        assert np.array_equal(dpr["arc_idx"], dpl["arc_idx"])
        assert np.allclose(dpr["y_true"], dpl["y_true"], equal_nan=True)
        m_pr = dpr["label_mask"]
        m_pl = dpl["label_mask"]
        common = m_pr & m_pl
        total_pr_arcs += int(m_pr.any(1).sum())
        total_pl_arcs += int(m_pl.any(1).sum())
        total_common_arcs += int(common.any(1).sum())

        yt = dpr["y_true"].astype(np.float64)
        idx = dpr["arc_idx"]
        pos = common.any(1) & (yt > 0).any(1)

        for st, pred in (("post_route", dpr["y_pred"].astype(np.float64)), ("place", dpl["y_pred"].astype(np.float64))):
            for sc, sel in (("overall", slice(None)), ("positive_delay", pos)):
                loc = Metrics()
                loc.add(yt[sel], pred[sel], common[sel], idx[sel])
                acc[st][sc].merge(loc)
                mac[st][sc].append(loc.values())

    out = {"layouts": len(sids), "pr_valid_arcs": total_pr_arcs, "pl_valid_arcs": total_pl_arcs, "common_valid_arcs": total_common_arcs}
    for st in ("post_route", "place"):
        out[st] = {}
        for sc in ("overall", "positive_delay"):
            vals = acc[st][sc].values()
            m_dict = {}
            for k in ("mae_ps", "rmse_ps", "r2", "top1_recall"):
                xs = [x[k] for x in mac[st][sc] if x[k] is not None]
                m_dict[k] = float(np.mean(xs)) if xs else None
            out[st][sc] = {"micro": vals, "macro": m_dict}
    return out


def summarize_all():
    native_rows = []
    for fam in FAMILIES:
        for stage in ("post_route", "place"):
            for arm, _ in ARMS:
                tr_meta = json.loads((RUNS_DIR / fam / stage / arm / "train/run_metadata.json").read_text())
                ts = json.loads((RUNS_DIR / fam / stage / arm / "eval/timing_summary.json").read_text())
                m = ts["metrics"]
                native_rows.append({
                    "test_family": fam, "stage": stage, "model": arm,
                    "layouts": ts["layout_count"], "best_epoch": tr_meta["best_epoch"],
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
                    "high_fanout_r2": m["high_fanout"]["micro"]["r2"],
                    "positive_delay_r2": m["positive_delay"]["micro"]["r2"],
                    "eval_wall_seconds": ts["eval_wall_seconds"],
                })
    with (N28_DIR / "lofo_stage_native_summary.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(native_rows[0].keys()))
        w.writeheader()
        w.writerows(native_rows)

    paired_rows = []
    paired_detail = {}
    for fam in FAMILIES:
        paired_detail[fam] = {}
        for arm, _ in ARMS:
            res = eval_common_mask(RUNS_DIR / fam / "post_route" / arm / "eval", RUNS_DIR / fam / "place" / arm / "eval")
            paired_detail[fam][arm] = res
            pr_o = res["post_route"]["overall"]["micro"]
            pl_o = res["place"]["overall"]["micro"]
            paired_rows.append({
                "test_family": fam, "model": arm, "layouts": res["layouts"],
                "pr_arcs": res["pr_valid_arcs"], "pl_arcs": res["pl_valid_arcs"], "common_arcs": res["common_valid_arcs"],
                "pr_common_mae_ps": pr_o["mae_ps"], "pl_common_mae_ps": pl_o["mae_ps"],
                "delta_mae_pl_minus_pr": pl_o["mae_ps"] - pr_o["mae_ps"],
                "pr_common_r2": pr_o["r2"], "pl_common_r2": pl_o["r2"],
                "delta_r2_pl_minus_pr": pl_o["r2"] - pr_o["r2"],
                "pr_common_top1": pr_o["top1_recall"], "pl_common_top1": pl_o["top1_recall"],
                "delta_top1_pl_minus_pr": pl_o["top1_recall"] - pr_o["top1_recall"],
                "pr_pos_r2": res["post_route"]["positive_delay"]["micro"]["r2"],
                "pl_pos_r2": res["place"]["positive_delay"]["micro"]["r2"],
            })

    # Add 3-fold mean rows per model
    for arm, _ in ARMS:
        sub = [r for r in paired_rows if r["model"] == arm]
        paired_rows.append({
            "test_family": "MEAN_3FOLDS", "model": arm,
            "layouts": sum(r["layouts"] for r in sub),
            "pr_arcs": sum(r["pr_arcs"] for r in sub),
            "pl_arcs": sum(r["pl_arcs"] for r in sub),
            "common_arcs": sum(r["common_arcs"] for r in sub),
            "pr_common_mae_ps": float(np.mean([r["pr_common_mae_ps"] for r in sub])),
            "pl_common_mae_ps": float(np.mean([r["pl_common_mae_ps"] for r in sub])),
            "delta_mae_pl_minus_pr": float(np.mean([r["delta_mae_pl_minus_pr"] for r in sub])),
            "pr_common_r2": float(np.mean([r["pr_common_r2"] for r in sub])),
            "pl_common_r2": float(np.mean([r["pl_common_r2"] for r in sub])),
            "delta_r2_pl_minus_pr": float(np.mean([r["delta_r2_pl_minus_pr"] for r in sub])),
            "pr_common_top1": float(np.mean([r["pr_common_top1"] for r in sub])),
            "pl_common_top1": float(np.mean([r["pl_common_top1"] for r in sub])),
            "delta_top1_pl_minus_pr": float(np.mean([r["delta_top1_pl_minus_pr"] for r in sub])),
            "pr_pos_r2": float(np.mean([r["pr_pos_r2"] for r in sub])),
            "pl_pos_r2": float(np.mean([r["pl_pos_r2"] for r in sub])),
        })

    with (N28_DIR / "lofo_paired_common_arcs.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(paired_rows[0].keys()))
        w.writeheader()
        w.writerows(paired_rows)
    (N28_DIR / "lofo_comparison_summary.json").write_text(
        json.dumps({"stage_native": native_rows, "paired_common_arcs": paired_rows, "detail": paired_detail}, indent=2)
    )
    print("WROTE lofo_stage_native_summary.csv, lofo_paired_common_arcs.csv, lofo_comparison_summary.json", flush=True)


def main():
    subprocess.run(["git", "diff", "--exit-code", "HEAD", "--"], cwd=ROOT, check=True)
    t0 = time.monotonic()
    # runtime.setup enforces CUDA_DEVICE_ORDER=PCI_BUS_ID and CUDA_VISIBLE_DEVICES=1 across tracked timing scripts.
    run_stage_queue("place", 1)
    run_stage_queue("post_route", 1)
    summarize_all()
    subprocess.run(["git", "diff", "--exit-code", "HEAD", "--"], cwd=ROOT, check=True)
    print(f"N28_753_LOFO_COMPLETE in {time.monotonic() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
