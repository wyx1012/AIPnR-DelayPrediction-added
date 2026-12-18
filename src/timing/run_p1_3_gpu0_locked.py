#!/usr/bin/env python3
"""GPU-0 native FP32 runner with 52 GiB VRAM pool reservation for P1-3 (N14 80/20 s44)."""

from __future__ import annotations

import argparse
import gc
import json
import os
import pathlib
import random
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
SPLITS = P5 / "splits_8020"
OUT_8020 = P5 / "n14_8020"
LOCAL_STAGE = pathlib.Path("/var/tmp/yxwang1_p1_3_cache_8020")


def _git_clean():
    subprocess.run(["git", "diff", "--exit-code", "HEAD", "--"], cwd=ROOT, check=True)


def _pick_cache(local_sub: str, nfs_path: pathlib.Path) -> pathlib.Path:
    cand = LOCAL_STAGE / local_sub
    if (LOCAL_STAGE / "READY").is_file() and cand.is_dir():
        return cand
    return nfs_path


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
    p = argparse.ArgumentParser(description="Run P1-3 remaining s44 arms on GPU 0 with VRAM pool lock.")
    p.add_argument("--reserve-gb", type=int, default=52)
    p.add_argument("--seeds", type=int, nargs="+", default=[44])
    p.add_argument("--modes", nargs="+", default=["cond_gen", "none"])
    args = p.parse_args()

    _git_clean()
    from .run_step3_p1_3_n14_8020 import aggregate_8020
    import src.timing.unified_timing as ut

    _install_gpu0_patches(args.reserve_gb)

    lay_dir = _pick_cache("layouts", ROOT / "reproduction/timing/phase3_full5080/cache/layouts")
    topo_dir = _pick_cache("topo_n14", P5 / "cache/topo_n14")
    path_dir = _pick_cache("paths_n14", P5 / "cache/paths_n14")
    cond_dir = _pick_cache("conditioner", ROOT / "reproduction/timing/phase3_full5080/cache/conditioner")
    gen_dir = _pick_cache("gen_cong", ROOT / "reproduction/timing/phase4_uncertainty/cache/gen_cong")
    ckpt = ROOT / "reproduction/test_eval/checkpoints/n14_cong_control/ldm_Cong_control_best_gen.pt"
    if (LOCAL_STAGE / "checkpoints" / ckpt.name).is_file():
        ckpt = LOCAL_STAGE / "checkpoints" / ckpt.name

    for seed in args.seeds:
        for smode in args.modes:
            out_dir = OUT_8020 / f"unified_v2_{smode}_s{seed}"
            tf = out_dir / "eval/test_8020/timing_summary.json"
            if tf.is_file():
                print(f"[SKIP_DONE] unified_v2_{smode}_s{seed}", flush=True)
                continue

            out_dir.mkdir(parents=True, exist_ok=True)
            log_p = out_dir / "run.log"
            argv = [
                "--model-version", "v2", "--vnode-gate",
                "--manifest", str(SPLITS / "train_8020.csv"),
                "--manifest", str(SPLITS / "val_8020.csv"),
                "--eval-manifest", str(SPLITS / "test_8020.csv"),
                "--output-dir", str(out_dir),
                "--spatial-mode", smode, "--residual-mode", "elmore",
                "--layout-cache-dir", str(lay_dir),
                "--topo-cache-dir", str(topo_dir),
                "--path-cache-dir", str(path_dir),
                "--epochs", "12", "--width", "64", "--layers", "2",
                "--batch-edges", "32768", "--lr", "0.001",
                "--w-tail", "2.0", "--smooth-beta", "0.25",
                "--seed", str(seed), "--export-predictions",
            ]
            if smode in ("cond_full", "cond_gen"):
                argv.extend(["--context-checkpoint", str(ckpt), "--context-cache-dir", str(cond_dir)])
            if smode == "cond_gen":
                argv.extend(["--gen-cache-dir", str(gen_dir)])

            _git_clean()
            t0 = time.monotonic()
            ts0 = time.strftime("%Y-%m-%d %H:%M:%S")
            print(f"[GPU0_LAUNCH {ts0}] unified_v2_{smode}_s{seed} cache={lay_dir}", flush=True)
            old_out, old_err = sys.stdout, sys.stderr
            with log_p.open("w", encoding="utf-8", buffering=1) as fh:
                sys.stdout = fh
                sys.stderr = fh
                try:
                    print(f"[GPU0_LOCKED_START] reserve_gb={args.reserve_gb} cache={lay_dir}", flush=True)
                    parsed = ut.build_parser().parse_args(argv)
                    ut.setup(parsed.seed, "cuda:0" if torch.cuda.is_available() else "cpu")
                    ut.train_and_eval(parsed)
                finally:
                    sys.stdout = old_out
                    sys.stderr = old_err
            gc.collect()
            _git_clean()
            ts1 = time.strftime("%Y-%m-%d %H:%M:%S")
            print(f"[GPU0_DONE {ts1}] unified_v2_{smode}_s{seed} ({time.monotonic()-t0:.1f}s)", flush=True)
            aggregate_8020([42, 43, 44])

    aggregate_8020([42, 43, 44])
    _git_clean()
    ts_end = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"GPU0_P1_3_COMPLETE at {ts_end}", flush=True)


if __name__ == "__main__":
    main()