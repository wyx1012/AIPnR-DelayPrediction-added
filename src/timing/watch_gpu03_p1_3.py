#!/usr/bin/env python3
"""GPU03 VRAM Watcher & Auto-Launcher for P1-3 (N14 80/20 Unified-V2 remaining s44 runs).

Polls `nvidia-smi` on GPU 1 every `--poll-sec` seconds (default 60s). When GPU 1 used memory
stays <= `--max-used-mib` (default 43000 MiB, leaving >= 53.6 GiB free on the 97887 MiB GPU,
safely above Unified-V2's 46.38 GiB backward peak) for `--confirm-polls` consecutive checks and
no other `unified_timing` process is active, automatically launches the next incomplete P1-3 run
(`s44 cond_gen`, then `s44 none`), updating `n14_8020_v2_3seed_summary.csv` after each completion.
"""

from __future__ import annotations

import argparse
import os
import pathlib
import subprocess
import time

ROOT = pathlib.Path("/home/yxwang1/AIPnR/CLDRoute")
PY = str(ROOT / ".venv-gpu03/bin/python")
P5 = ROOT / "reproduction/timing/phase5_unified"

SPLITS = P5 / "splits_8020"
TR_8020 = SPLITS / "train_8020.csv"
VA_8020 = SPLITS / "val_8020.csv"
TE_8020 = SPLITS / "test_8020.csv"

LAYOUT_N14 = ROOT / "reproduction/timing/phase3_full5080/cache/layouts"
COND_N14 = ROOT / "reproduction/timing/phase3_full5080/cache/conditioner"
GEN_N14 = ROOT / "reproduction/timing/phase4_uncertainty/cache/gen_cong"
TOPO_N14 = P5 / "cache/topo_n14"
PATH_N14 = P5 / "cache/paths_n14"
CKPT_N14 = ROOT / "reproduction/test_eval/checkpoints/n14_cong_control/ldm_Cong_control_best_gen.pt"
OUT_8020 = P5 / "n14_8020"


def _git_clean():
    subprocess.run(["git", "diff", "--exit-code", "HEAD", "--"], cwd=ROOT, check=True)


def _gpu_mem(gpu_idx: int) -> tuple[int, int]:
    out = subprocess.check_output(
        [
            "nvidia-smi",
            f"--id={gpu_idx}",
            "--query-gpu=memory.used,memory.total",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    used_s, total_s = [x.strip() for x in out.splitlines()[0].split(",")]
    return int(used_s), int(total_s)


def _other_timing_running() -> bool:
    res = subprocess.run(
        ["pgrep", "-f", r"src\.timing\.(unified_timing|run_step3_p1_3|run_p1_3_budgeted)"],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    my_pid = str(os.getpid())
    pids = [p.strip() for p in res.stdout.splitlines() if p.strip() and p.strip() != my_pid]
    return bool(pids)


def _wait_until_ready(
    gpu_idx: int, native_max_used_mib: int, budgeted_max_used_mib: int, poll_sec: int, confirm_polls: int
) -> str:
    ok_streak = 0
    last_mode = ""
    last_log = 0.0
    while True:
        try:
            used_mib, total_mib = _gpu_mem(gpu_idx)
        except Exception as exc:
            print(f"[WATCH {time.strftime('%Y-%m-%d %H:%M:%S')}] nvidia-smi error: {exc}", flush=True)
            ok_streak = 0
            time.sleep(poll_sec)
            continue

        busy_proc = _other_timing_running()
        free_mib = total_mib - used_mib
        mode = ""
        if not busy_proc:
            if used_mib <= native_max_used_mib:
                mode = "native"
            elif used_mib <= budgeted_max_used_mib:
                mode = "budgeted"

        if mode:
            ok_streak += 1
            last_mode = mode
            print(
                f"[READY_CHECK {time.strftime('%Y-%m-%d %H:%M:%S')}] GPU{gpu_idx} "
                f"used={used_mib}/{total_mib} MiB (free={free_mib} MiB) mode={mode} "
                f"streak={ok_streak}/{confirm_polls}",
                flush=True,
            )
            if ok_streak >= confirm_polls:
                return last_mode
        else:
            ok_streak = 0
            now = time.monotonic()
            if now - last_log >= max(600.0, poll_sec * 5):
                reason = "timing_proc_active" if busy_proc else f"used={used_mib}>{budgeted_max_used_mib}"
                print(
                    f"[WAIT {time.strftime('%Y-%m-%d %H:%M:%S')}] GPU{gpu_idx} "
                    f"used={used_mib}/{total_mib} MiB free={free_mib} MiB ({reason})",
                    flush=True,
                )
                last_log = now
        time.sleep(poll_sec)


def _build_cmd(seed: int, smode: str, out_dir: pathlib.Path, launch_mode: str, max_cpu_gb: float) -> list[str]:
    entry = "src.timing.unified_timing" if launch_mode == "native" else "src.timing.run_p1_3_budgeted_gpu03"
    cmd = [PY, "-m", entry]
    if launch_mode != "native":
        cmd.extend(["--max-cpu-gb", str(max_cpu_gb)])
    cmd.extend([
        "--model-version", "v2", "--vnode-gate",
        "--manifest", str(TR_8020), "--manifest", str(VA_8020),
        "--eval-manifest", str(TE_8020),
        "--output-dir", str(out_dir),
        "--spatial-mode", smode, "--residual-mode", "elmore",
        "--layout-cache-dir", str(LAYOUT_N14),
        "--topo-cache-dir", str(TOPO_N14),
        "--path-cache-dir", str(PATH_N14),
        "--epochs", "12", "--width", "64", "--layers", "2",
        "--batch-edges", "32768", "--lr", "0.001",
        "--w-tail", "2.0", "--smooth-beta", "0.25",
        "--seed", str(seed), "--export-predictions",
    ])
    if smode in ("cond_full", "cond_gen"):
        cmd.extend(["--context-checkpoint", str(CKPT_N14), "--context-cache-dir", str(COND_N14)])
    if smode == "cond_gen":
        cmd.extend(["--gen-cache-dir", str(GEN_N14)])
    if (out_dir / "checkpoint_best.pt").is_file() and (out_dir / "train_history.json").is_file():
        cmd.append("--eval-only")
    return cmd


def main():
    p = argparse.ArgumentParser(description="Adaptive GPU03 VRAM Watcher & Auto-Launcher for pending P1-3 runs.")
    p.add_argument("--gpu-index", type=int, default=1)
    p.add_argument("--max-used-mib", type=int, default=43000)
    p.add_argument("--budgeted-max-used-mib", type=int, default=53500)
    p.add_argument("--max-cpu-gb", type=float, default=18.0)
    p.add_argument("--poll-sec", type=int, default=30)
    p.add_argument("--confirm-polls", type=int, default=2)
    p.add_argument("--max-retries", type=int, default=5)
    p.add_argument("--seeds", type=int, nargs="+", default=[44])
    args = p.parse_args()

    from .run_step3_p1_3_n14_8020 import aggregate_8020

    _git_clean()
    print(
        f"[START {time.strftime('%Y-%m-%d %H:%M:%S')}] PID={os.getpid()} "
        f"GPU{args.gpu_index} native_max={args.max_used_mib} budgeted_max={args.budgeted_max_used_mib} "
        f"max_cpu_gb={args.max_cpu_gb} poll={args.poll_sec}s confirm={args.confirm_polls} seeds={args.seeds}",
        flush=True,
    )

    modes = ("cond_full", "cond_gen", "none")
    for seed in args.seeds:
        for smode in modes:
            out_dir = OUT_8020 / f"unified_v2_{smode}_s{seed}"
            tf = out_dir / "eval/test_8020/timing_summary.json"
            if tf.is_file():
                print(f"[SKIP_DONE] unified_v2_{smode}_s{seed}", flush=True)
                continue

            attempt = 0
            while not tf.is_file():
                attempt += 1
                if attempt > args.max_retries:
                    raise RuntimeError(f"Exceeded max_retries={args.max_retries} for {out_dir.name}")
                launch_mode = _wait_until_ready(
                    args.gpu_index, args.max_used_mib, args.budgeted_max_used_mib, args.poll_sec, args.confirm_polls
                )

                _git_clean()
                out_dir.mkdir(parents=True, exist_ok=True)
                log_p = out_dir / "run.log"
                cmd = _build_cmd(seed, smode, out_dir, launch_mode, args.max_cpu_gb)
                env = os.environ.copy()
                env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
                env["CUDA_VISIBLE_DEVICES"] = str(args.gpu_index)
                env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
                env["PYTHONPATH"] = str(ROOT)
                env["PYTHONUNBUFFERED"] = "1"

                t0 = time.monotonic()
                print(
                    f"[LAUNCH {time.strftime('%Y-%m-%d %H:%M:%S')}] attempt={attempt} mode={launch_mode} "
                    f"unified_v2_{smode}_s{seed}",
                    flush=True,
                )
                with log_p.open("w", encoding="utf-8") as fh:
                    rc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=fh, stderr=subprocess.STDOUT).returncode
                _git_clean()

                if rc == 0 and tf.is_file():
                    print(
                        f"[DONE   {time.strftime('%Y-%m-%d %H:%M:%S')}] unified_v2_{smode}_s{seed} "
                        f"({time.monotonic()-t0:.1f}s)",
                        flush=True,
                    )
                    aggregate_8020([42, 43, 44])
                    break

                tail = log_p.read_text(errors="replace")[-600:].replace("\n", " | ")
                print(
                    f"[RETRY_WAIT {time.strftime('%Y-%m-%d %H:%M:%S')}] unified_v2_{smode}_s{seed} "
                    f"failed rc={rc}: {tail}",
                    flush=True,
                )
                time.sleep(args.poll_sec)

    aggregate_8020([42, 43, 44])
    _git_clean()
    print(f"WATCHER_P1_3_N14_8020_ALL_COMPLETE at {time.strftime('%Y-%m-%d %H:%M:%S')}", flush=True)


if __name__ == "__main__":
    main()
