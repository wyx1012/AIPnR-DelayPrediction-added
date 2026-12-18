#!/usr/bin/env python3
"""Post-P1-3 automatic relay on gpu03 (GPU 0 + CPU):
1. Waits cleanly for PID 2239856 (P1-3 s44 on GPU 0) to complete both cond_gen_s44 and none_s44.
2. Runs P1-4 full §8.1 endpoint closure + 2000-resample Paired Bootstrap on CPU.
3. Checks gpu04 P2-1 5069 queue and accelerates pending 5069 arm(s) backward (sup_cond, then place_cnn if none<=E06) on gpu03 GPU 0.
"""

from __future__ import annotations

import argparse
import gc
import os
import pathlib
import random
import re
import subprocess
import sys
import time

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

ROOT = pathlib.Path("/home/yxwang1/AIPnR/CLDRoute")
PY = str(ROOT / ".venv-gpu03/bin/python")
P5 = ROOT / "reproduction/timing/phase5_unified"
OUT_8020 = P5 / "n14_8020"
OUT_P2_1 = P5 / "step4_p2_1_data_efficiency"


def _git_clean():
    subprocess.run(["git", "diff", "--exit-code", "HEAD", "--"], cwd=ROOT, check=True)


def _pid_alive(pid: int) -> bool:
    return pathlib.Path(f"/proc/{pid}").exists()


def _wait_p1_3(wait_pid: int, poll_sec: int = 30):
    print(f"[RELAY_WAIT] watching P1-3 PID={wait_pid}", flush=True)
    while _pid_alive(wait_pid):
        time.sleep(poll_sec)
    cg_done = (OUT_8020 / "unified_v2_cond_gen_s44/eval/test_8020/timing_summary.json").is_file()
    nn_done = (OUT_8020 / "unified_v2_none_s44/eval/test_8020/timing_summary.json").is_file()
    print(f"[RELAY_P1_3_ENDED] cond_gen_s44={cg_done} none_s44={nn_done}", flush=True)
    if not (cg_done and nn_done):
        raise RuntimeError(f"P1-3 PID {wait_pid} exited before both s44 evals finished (cg={cg_done}, nn={nn_done})")


def _run_p1_4():
    _git_clean()
    log_p = P5 / "step3_p1_4_full_closure/relay_p1_4.log"
    log_p.parent.mkdir(parents=True, exist_ok=True)
    cmd = [PY, "-u", "-m", "src.timing.run_step3_p1_4_full_closure", "--run-closure", "--run-bootstrap"]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT)
    env["PYTHONUNBUFFERED"] = "1"
    t0 = time.monotonic()
    print(f"[RELAY_P1_4_START {time.strftime('%Y-%m-%d %H:%M:%S')}]", flush=True)
    with log_p.open("w", encoding="utf-8") as fh:
        rc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=fh, stderr=subprocess.STDOUT).returncode
    _git_clean()
    if rc != 0:
        raise RuntimeError(f"P1-4 failed rc={rc}: {log_p.read_text(errors='replace')[-1200:]}")
    print(f"[RELAY_P1_4_DONE {time.strftime('%Y-%m-%d %H:%M:%S')}] ({time.monotonic()-t0:.1f}s)", flush=True)


def _run_p2_1_arm_gpu0(mode: str, reserve_gb: int = 30):
    import numpy as np
    import torch
    import src.timing.runtime as rt
    import src.timing.unified_timing as ut
    import src.timing.run_p1_3_budgeted_gpu03 as br
    from src.timing.run_p2_1_data_efficiency import (
        ALL_FAMS, CKPT_CLD_N14, COND_CLD_N14, LAYOUT_N14, MDIR, PATH_N14,
        SUP_CKPT, SUP_COND_CACHE, TOPO_N14, VA5069, aggregate_results, evals_done, resolve_arm_dir,
    )

    od, reused = resolve_arm_dir(5069, mode, 42, 12)
    if evals_done(od):
        print(f"[RELAY_P2_1_SKIP] 5069 {mode} already done ({od})", flush=True)
        return
    if od.exists() and any(od.iterdir()):
        print(f"[RELAY_P2_1_SKIP] 5069 {mode} directory already claimed ({od})", flush=True)
        return

    _git_clean()
    br.install_patches(max_cpu_gb=0.0)

    def gpu0_setup(seed, device_name, warn_only=False):
        device = torch.device(device_name)
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        if device.type == "cuda":
            torch.cuda.set_device(0)
            torch.cuda.reset_peak_memory_stats(device)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.use_deterministic_algorithms(True, warn_only=warn_only)
        return device

    rt.setup = gpu0_setup
    ut.setup = gpu0_setup

    if reserve_gb > 0 and torch.cuda.is_available():
        torch.cuda.set_device(0)
        pool = torch.empty(reserve_gb * 256 * 1024 * 1024, dtype=torch.float32, device="cuda:0")
        del pool
        torch.cuda.synchronize()
        print(f"[RELAY_GPU0_LOCK] reserved={torch.cuda.memory_reserved()/1024**3:.2f}GiB", flush=True)

    train_csv = OUT_P2_1 / "splits/train_5069.csv"
    eval_flags = []
    for fam in ALL_FAMS:
        eval_flags.extend(["--eval-manifest", str(MDIR / f"{fam}.csv")])

    argv = [
        "--model-version", "v2", "--vnode-gate",
        "--manifest", str(train_csv), "--manifest", str(VA5069),
        *eval_flags, "--output-dir", str(od),
        "--residual-mode", "elmore",
        "--layout-cache-dir", str(LAYOUT_N14),
        "--topo-cache-dir", str(TOPO_N14),
        "--path-cache-dir", str(PATH_N14),
        "--epochs", "12", "--width", "64", "--layers", "2",
        "--batch-edges", "32768", "--lr", "0.001",
        "--w-tail", "2.0", "--smooth-beta", "0.25", "--seed", "42",
    ]
    if mode == "place_cnn":
        argv.extend(["--spatial-mode", "place_cnn"])
    elif mode == "sup_cond":
        SUP_COND_CACHE.mkdir(parents=True, exist_ok=True)
        argv.extend([
            "--spatial-mode", "cond_full",
            "--context-checkpoint", str(SUP_CKPT),
            "--context-cache-dir", str(SUP_COND_CACHE),
        ])
    else:
        raise ValueError(mode)

    od.mkdir(parents=True, exist_ok=True)
    log_p = od / "run.log"
    t0 = time.monotonic()
    print(f"[RELAY_P2_1_START {time.strftime('%Y-%m-%d %H:%M:%S')}] scale=5069 mode={mode} on gpu03 GPU0", flush=True)
    old_out, old_err = sys.stdout, sys.stderr
    with log_p.open("w", encoding="utf-8", buffering=1) as fh:
        sys.stdout = fh
        sys.stderr = fh
        try:
            parsed = ut.build_parser().parse_args(argv)
            gpu0_setup(parsed.seed, "cuda:0" if torch.cuda.is_available() else "cpu", warn_only=(parsed.spatial_mode == "place_cnn"))
            ut.train_and_eval(parsed)
        finally:
            sys.stdout = old_out
            sys.stderr = old_err
    gc.collect()
    _git_clean()
    print(f"[RELAY_P2_1_DONE {time.strftime('%Y-%m-%d %H:%M:%S')}] scale=5069 mode={mode} ({time.monotonic()-t0:.1f}s)", flush=True)
    aggregate_results([256, 512, 1024, 2048, 5069], ["none", "place_cnn", "sup_cond", "cld_cond_full"], 42, 12)


def _gpu04_none_epoch() -> int:
    log_p = OUT_P2_1 / "runs/s42_n5069_none/run.log"
    if not log_p.is_file():
        return 0
    txt = log_p.read_text(errors="replace")
    hits = re.findall(r"\[E(\d+)/12\]", txt)
    return int(hits[-1]) if hits else 0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--wait-pid", type=int, required=True)
    p.add_argument("--reserve-gb", type=int, default=30)
    p.add_argument("--skip-p1-4", action="store_true")
    args = p.parse_args()

    _git_clean()
    if args.wait_pid > 0:
        _wait_p1_3(args.wait_pid)
    if not args.skip_p1_4:
        _run_p1_4()

    # Step 1: Take sup_cond from the tail of gpu04's queue (gpu04 runs none -> place_cnn -> sup_cond)
    _run_p2_1_arm_gpu0("sup_cond", reserve_gb=args.reserve_gb)

    # Step 2: Only claim place_cnn if gpu04 hasn't touched place_cnn AND is still early (<= E06) in none
    from src.timing.run_p2_1_data_efficiency import evals_done, resolve_arm_dir
    od_pc, _ = resolve_arm_dir(5069, "place_cnn", 42, 12)
    od_nn, _ = resolve_arm_dir(5069, "none", 42, 12)
    ep_none = _gpu04_none_epoch()
    if not evals_done(od_pc) and not od_pc.exists() and not evals_done(od_nn) and ep_none <= 6:
        print(f"[RELAY_CLAIM_PLACE_CNN] gpu04 s42_n5069_none at E{ep_none:02d}/12; claiming place_cnn on gpu03", flush=True)
        _run_p2_1_arm_gpu0("place_cnn", reserve_gb=args.reserve_gb)
    else:
        print(f"[RELAY_LEAVE_PLACE_CNN_TO_GPU04] od_pc_exists={od_pc.exists()} none_ep={ep_none}", flush=True)

    _git_clean()
    print(f"RELAY_GPU03_ALL_COMPLETE at {time.strftime('%Y-%m-%d %H:%M:%S')}", flush=True)


if __name__ == "__main__":
    main()