#!/usr/bin/env python3
"""Parallel gpu03 GPU-0 racer for P2-1 s42_n5069_place_cnn (isolated output-dir, VRAM locked)."""

from __future__ import annotations

import argparse
import gc
import json
import os
import pathlib
import random
import shutil
import subprocess
import sys
import time

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch

ROOT = pathlib.Path("/home/yxwang1/AIPnR/CLDRoute")
P5 = ROOT / "reproduction/timing/phase5_unified"
OUT_P2_1 = P5 / "step4_p2_1_data_efficiency"


def _git_clean():
    subprocess.run(["git", "diff", "--exit-code", "HEAD", "--"], cwd=ROOT, check=True)


def _install_gpu0_patches(reserve_gb: int):
    import src.timing.runtime as rt
    import src.timing.unified_timing as ut

    def gpu0_setup(seed, device_name, warn_only=False):
        device = torch.device(device_name)
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        if device.type == "cuda":
            if torch.cuda.device_count() < 1:
                raise RuntimeError("No CUDA device visible")
            torch.cuda.set_device(0)
            torch.cuda.reset_peak_memory_stats(device)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.use_deterministic_algorithms(True, warn_only=warn_only)
        return device

    rt.setup = gpu0_setup
    ut.setup = gpu0_setup

    orig_fit = ut.fit_clamps_and_elmore

    def cached_fit(rows, args):
        meta_path = pathlib.Path(args.output_dir) / "fit_meta.json"
        if meta_path.is_file():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if meta.get("residual_mode") == args.residual_mode and "elmore_W" in meta and "scale_res" in meta:
                    print(f"[FIT_META_REUSE] loaded existing {meta_path}", flush=True)
                    return meta
            except Exception:
                pass
        return orig_fit(rows, args)

    ut.fit_clamps_and_elmore = cached_fit

    if reserve_gb > 0 and torch.cuda.is_available():
        torch.cuda.set_device(0)
        pool = torch.empty(reserve_gb * 256 * 1024 * 1024, dtype=torch.float32, device="cuda:0")
        del pool
        torch.cuda.synchronize()
        torch.cuda.empty_cache = lambda: None
        res_gb = torch.cuda.memory_reserved() / (1024 ** 3)
        print(f"[VRAM_LOCKED] target={reserve_gb}GiB reserved={res_gb:.2f}GiB", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--reserve-gb", type=int, default=45)
    args = p.parse_args()

    _git_clean()
    import src.timing.unified_timing as ut
    from src.timing.run_p2_1_data_efficiency import (
        ALL_FAMS, LAYOUT_N14, MDIR, PATH_N14, TOPO_N14, VA5069, aggregate_results, evals_done,
    )

    official_dir = OUT_P2_1 / "runs/s42_n5069_place_cnn"
    out_dir = OUT_P2_1 / "runs/s42_n5069_place_cnn_gpu03"
    out_dir.mkdir(parents=True, exist_ok=True)

    if evals_done(official_dir):
        print(f"[SKIP] official {official_dir} already done", flush=True)
        aggregate_results([256, 512, 1024, 2048, 5069], ["none", "place_cnn", "sup_cond", "cld_cond_full"], 42, 12)
        return

    src_meta = official_dir / "fit_meta.json"
    dst_meta = out_dir / "fit_meta.json"
    if not dst_meta.is_file() and src_meta.is_file():
        shutil.copy2(src_meta, dst_meta)
        print(f"[COPIED_FIT_META] {src_meta} -> {dst_meta}", flush=True)

    _install_gpu0_patches(args.reserve_gb)

    train_csv = OUT_P2_1 / "splits/train_5069.csv"
    eval_flags = []
    for fam in ALL_FAMS:
        eval_flags.extend(["--eval-manifest", str(MDIR / f"{fam}.csv")])

    argv = [
        "--model-version", "v2", "--vnode-gate",
        "--manifest", str(train_csv), "--manifest", str(VA5069),
        *eval_flags,
        "--output-dir", str(out_dir),
        "--residual-mode", "elmore",
        "--layout-cache-dir", str(LAYOUT_N14),
        "--topo-cache-dir", str(TOPO_N14),
        "--path-cache-dir", str(PATH_N14),
        "--epochs", "12", "--width", "64", "--layers", "2",
        "--batch-edges", "32768", "--lr", "0.001",
        "--w-tail", "2.0", "--smooth-beta", "0.25",
        "--seed", "42", "--spatial-mode", "place_cnn",
    ]

    log_p = out_dir / "run.log"
    t0 = time.monotonic()
    print(f"[GPU03_PLACE_CNN_START {time.strftime('%Y-%m-%d %H:%M:%S')}] out={out_dir}", flush=True)
    old_out, old_err = sys.stdout, sys.stderr
    with log_p.open("w", encoding="utf-8", buffering=1) as fh:
        sys.stdout = fh
        sys.stderr = fh
        try:
            parsed = ut.build_parser().parse_args(argv)
            ut.setup(parsed.seed, "cuda:0" if torch.cuda.is_available() else "cpu", warn_only=True)
            ut.train_and_eval(parsed)
        finally:
            sys.stdout = old_out
            sys.stderr = old_err

    gc.collect()
    _git_clean()
    print(f"[GPU03_PLACE_CNN_DONE {time.strftime('%Y-%m-%d %H:%M:%S')}] ({time.monotonic()-t0:.1f}s) evals_done={evals_done(out_dir)}", flush=True)
    if evals_done(official_dir):
        print("[GPU04_ALSO_DONE] aggregating official", flush=True)
        aggregate_results([256, 512, 1024, 2048, 5069], ["none", "place_cnn", "sup_cond", "cld_cond_full"], 42, 12)
    else:
        print("[GPU03_WON_RACE_READY_TO_PROMOTE] gpu04 official_dir not finished yet", flush=True)


if __name__ == "__main__":
    main()