#!/usr/bin/env python3
"""GPU03 Relay Watcher: waits cleanly for active `src.timing.run_step3_gpu03` to finish
(`STEP3_GPU03_COMPLETE` in `step3_gpu03/master.log`), then chains:
  1. Stage A: `src.timing.run_step3_p0_4_n28_island` (N28 Double-Strict Island)
  2. Stage B: `src.timing.run_step3_p1_3_n14_8020` (N14 80/20 3-seed completion)

Zero CPU/GPU busy-waiting (polls once every 60s), verifies `git diff --exit-code HEAD --` = 0,
and leaves a dedicated log under `reproduction/timing/phase5_unified/step3_relay_gpu03/master.log`.
"""

from __future__ import annotations

import os
import pathlib
import subprocess
import sys
import time

ROOT = pathlib.Path("/home/yxwang1/AIPnR/CLDRoute")
PY = str(ROOT / ".venv-gpu03/bin/python")
P5 = ROOT / "reproduction/timing/phase5_unified"
GPU03_MASTER = P5 / "step3_gpu03/master.log"


def _step3_running() -> bool:
    rc = subprocess.run(["pgrep", "-f", r"src\.timing\.run_step3_gpu03"], stdout=subprocess.DEVNULL).returncode
    return rc == 0


def _step3_succeeded() -> bool:
    if not GPU03_MASTER.is_file():
        return False
    return "STEP3_GPU03_COMPLETE" in GPU03_MASTER.read_text(encoding="utf-8", errors="replace")


def _run_module(mod: str, label: str):
    subprocess.run(["git", "diff", "--exit-code", "HEAD", "--"], cwd=ROOT, check=True)
    env = os.environ.copy()
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = "1"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env["PYTHONPATH"] = str(ROOT)
    env["PYTHONUNBUFFERED"] = "1"
    print(f"[RELAY LAUNCH {time.strftime('%Y-%m-%d %H:%M:%S')}] {label}", flush=True)
    t0 = time.monotonic()
    rc = subprocess.run([PY, "-m", mod], cwd=ROOT, env=env).returncode
    if rc != 0:
        raise RuntimeError(f"Relay stage {label} failed with rc={rc}")
    print(f"[RELAY DONE   {time.strftime('%Y-%m-%d %H:%M:%S')}] {label} ({time.monotonic()-t0:.1f}s)", flush=True)


def main():
    print(f"[RELAY STARTED {time.strftime('%Y-%m-%d %H:%M:%S')}] Waiting for run_step3_gpu03 completion...", flush=True)
    while _step3_running():
        time.sleep(60)

    if not _step3_succeeded():
        tail = GPU03_MASTER.read_text(encoding="utf-8", errors="replace")[-1200:] if GPU03_MASTER.is_file() else ""
        raise RuntimeError(f"run_step3_gpu03 exited WITHOUT STEP3_GPU03_COMPLETE; aborting relay! Tail:\n{tail}")

    print(f"[RELAY DETECTED STEP3_GPU03_COMPLETE {time.strftime('%Y-%m-%d %H:%M:%S')}] Starting P0-4 + P1-3", flush=True)
    _run_module("src.timing.run_step3_p0_4_n28_island", "P0-4 N28 Double-Strict Island")
    _run_module("src.timing.run_step3_p1_3_n14_8020", "P1-3 N14 80/20 3-Seed Completion")
    print("STEP3_RELAY_GPU03_ALL_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
