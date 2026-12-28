#!/usr/bin/env python3
"""P0: N14 11-channel from-scratch controls (RawFull-11ch & FullCNN-11ch) on nested P2-1 splits.

Runs strictly inside untracked step6_iccad_closure/ without modifying tracked CLDRoute source files.
Order: scale=512 (6 runs) -> scale=1024 (6 runs) -> scale=5069 (6 runs), 3 seeds (42, 43, 44).
"""

from __future__ import annotations

import csv
import gc
import json
import os
import pathlib
import random
import shutil
import statistics
import subprocess
import sys
import time

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch

ROOT = pathlib.Path(os.environ.get("DIFFTIMING_ROOT", pathlib.Path(__file__).resolve().parents[2]))
P5 = ROOT / "reproduction/timing/phase5_unified"
OUT = P5 / "step6_iccad_closure"
RUNS_DIR = OUT / "p0_11ch_runs"

LAYOUT_N14 = ROOT / "reproduction/timing/phase3_full5080/cache/layouts"
TOPO_N14 = P5 / "cache/topo_n14"
PATH_N14 = P5 / "cache/paths_n14"
VA5069 = ROOT / "reproduction/timing/phase3_full5080/val_manifest.csv"
MDIR = ROOT / "reproduction/timing/phase3_full5080/manifests"
SPLIT_DIR = P5 / "step4_p2_1_data_efficiency/splits"
P21_RUNS = P5 / "step4_p2_1_data_efficiency/runs"

ALL_FAMS = ["Vortex-small", "Vortex-large", "nvdla-small", "nvdla-large", "openc910-1"]
SAFE_24G_FAMS = ["Vortex-small", "Vortex-large", "nvdla-small", "openc910-1"]
UNSEEN4 = ["Vortex-large", "nvdla-small", "nvdla-large", "openc910-1"]
UNSEEN3 = ["nvdla-small", "nvdla-large", "openc910-1"]
_env_scales = os.environ.get("P0_11CH_SCALES", "").strip()
SCALES = [int(x) for x in _env_scales.split(",") if x.strip()] if _env_scales else [512, 5069, 1024]
MODES = ["raw_full", "scratch_cond"]
SEEDS = [42, 43, 44]
LOCK_STALE_SEC = 36 * 3600


def get_active_fams() -> list[str]:
    if os.environ.get("STEP6_EVAL_ALL", "") == "1":
        return list(ALL_FAMS)
    try:
        if torch.cuda.is_available():
            total_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
            if total_gb < 40.0:
                return list(SAFE_24G_FAMS)
    except Exception:
        pass
    return list(ALL_FAMS)


def evals_done(od: pathlib.Path, fams: list[str] | None = None) -> bool:
    use_fams = ALL_FAMS if fams is None else fams
    return all((od / "eval" / f / "timing_summary.json").is_file() for f in use_fams)


def aggregate():
    rows_out = []
    for scale in SCALES:
        for mode in MODES:
            for cohort, flist in (("Unseen-4", UNSEEN4), ("Unseen-3", UNSEEN3)):
                seed_recs = []
                for seed in SEEDS:
                    od = RUNS_DIR / f"s{seed}_n{scale}_{mode}"
                    if not evals_done(od, flist):
                        continue
                    fmap = {}
                    for fam in flist:
                        ts = json.loads((od / "eval" / fam / "timing_summary.json").read_text(encoding="utf-8"))
                        sc = ts["scopes"]
                        ov = sc["overall"].get("micro", sc["overall"])
                        az = sc["all_zero"].get("micro", sc["all_zero"])
                        lw = sc["long_wire"].get("micro", sc["long_wire"])
                        fmap[fam] = (float(ov["mae_ps"]), float(ov["r2"]), 100.0 * float(ov["top1_recall"]), float(lw["r2"]), float(az["mae_ps"]))
                    n = float(len(flist))
                    seed_recs.append({
                        "seed": seed,
                        "mae": sum(fmap[f][0] for f in flist) / n,
                        "r2": sum(fmap[f][1] for f in flist) / n,
                        "t1": sum(fmap[f][2] for f in flist) / n,
                        "lw": sum(fmap[f][3] for f in flist) / n,
                        "az": sum(fmap[f][4] for f in flist) / n,
                        "fmap": fmap,
                    })
                if not seed_recs:
                    continue
                def msd(k):
                    vs = [r[k] for r in seed_recs]
                    return round(statistics.mean(vs), 4), (round(statistics.stdev(vs), 4) if len(vs) > 1 else 0.0)
                mm, ms = msd("mae")
                rm, rs = msd("r2")
                tm, ts_sd = msd("t1")
                lm, ls = msd("lw")
                am, asd = msd("az")
                smap = {r["seed"]: round(r["mae"], 4) for r in seed_recs}
                rec = {
                    "scale": scale, "mode": mode, "cohort": cohort, "n_seeds": len(seed_recs),
                    "mae_mean": mm, "mae_sd": ms, "r2_mean": rm, "r2_sd": rs,
                    "t1_mean": tm, "t1_sd": ts_sd, "lw_mean": lm, "lw_sd": ls,
                    "az_mean": am, "az_sd": asd,
                    "s42_mae": smap.get(42, ""), "s43_mae": smap.get(43, ""), "s44_mae": smap.get(44, ""),
                }
                for fam, col in (("Vortex-large", "vortex_l_mae"), ("nvdla-small", "nvdla_s_mae"), ("nvdla-large", "nvdla_l_mae"), ("openc910-1", "openc910_mae")):
                    if fam in flist:
                        rec[col] = round(statistics.mean(r["fmap"][fam][0] for r in seed_recs), 4)
                    else:
                        rec[col] = ""
                rows_out.append(rec)
    if rows_out:
        out_csv = OUT / "step6_11ch_controls_summary.csv"
        with out_csv.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows_out[0].keys()))
            w.writeheader()
            w.writerows(rows_out)
        print(f"[AGGREGATED] {len(rows_out)} rows -> {out_csv}", flush=True)


def _acquire_lock(lock_p: pathlib.Path) -> bool:
    payload = f"{os.uname().nodename}:{os.getpid()}:{time.time()}\n"
    for attempt in range(2):
        try:
            fd = os.open(str(lock_p), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(payload)
            return True
        except FileExistsError:
            try:
                age = time.time() - lock_p.stat().st_mtime
            except FileNotFoundError:
                continue
            if age < LOCK_STALE_SEC:
                return False
            # Never clear a lock while its output directory was recently written
            now = time.time()
            od = lock_p.parent
            for probe in (od / "run.log", od / "checkpoint_best.pt"):
                try:
                    if probe.is_file() and (now - probe.stat().st_mtime) < 4 * 3600:
                        return False
                except OSError:
                    pass
            if attempt == 0:
                print(f"[STALE_LOCK_CLEAR] {lock_p} age={age:.0f}s", flush=True)
                try:
                    lock_p.unlink()
                except FileNotFoundError:
                    pass
    return False


def run_one(scale: int, mode: str, seed: int, active_fams: list[str]):
    od = RUNS_DIR / f"s{seed}_n{scale}_{mode}"
    if evals_done(od, active_fams):
        print(f"[SKIP_DONE] scale={scale} mode={mode} seed={seed} fams={active_fams}", flush=True)
        return
    od.mkdir(parents=True, exist_ok=True)
    lock_p = od / ".running.lock"
    if not _acquire_lock(lock_p):
        try:
            owner = lock_p.read_text(encoding="utf-8", errors="replace").strip()
        except Exception:
            owner = "unknown"
        print(f"[SKIP_LOCKED] scale={scale} mode={mode} seed={seed} lock={owner}", flush=True)
        return
    try:
        if evals_done(od, active_fams):
            print(f"[SKIP_DONE] scale={scale} mode={mode} seed={seed} fams={active_fams}", flush=True)
            return
        _run_one_locked(scale, mode, seed, active_fams, od)
    finally:
        try:
            lock_p.unlink()
        except FileNotFoundError:
            pass


def _run_one_locked(scale: int, mode: str, seed: int, active_fams: list[str], od: pathlib.Path):
    resume_eval_only = (od / "checkpoint_best.pt").is_file() and (od / "train_history.json").is_file()
    missing_fams = [f for f in active_fams if not (od / "eval" / f / "timing_summary.json").is_file()]
    run_fams = missing_fams if resume_eval_only else active_fams
    subprocess.run(["git", "diff", "--exit-code", "HEAD", "--"], cwd=ROOT, check=True)

    # Reuse identical train-only fit_meta.json from P2-1 none run if available
    dst_meta = od / "fit_meta.json"
    src_meta = P21_RUNS / f"s42_n{scale}_none/fit_meta.json"
    if not dst_meta.is_file() and src_meta.is_file():
        shutil.copy2(src_meta, dst_meta)

    # Spawn isolated subprocess per run so monkey-patches & VRAM never leak across modes
    helper_code = f"""
import gc, json, os, pathlib, random, sys, time
import numpy as np
import torch
import src.timing.unified_timing as ut
import src.timing.runtime as rt

# Reuse fit_meta if already cached
orig_fit = ut.fit_clamps_and_elmore
def cached_fit(rows, args):
    mp = pathlib.Path(args.output_dir) / "fit_meta.json"
    if mp.is_file():
        meta = json.loads(mp.read_text(encoding="utf-8"))
        if meta.get("residual_mode") == args.residual_mode and "elmore_W" in meta and "scale_res" in meta:
            print(f"[FIT_META_REUSE] {{mp}}", flush=True)
            return meta
    return orig_fit(rows, args)
ut.fit_clamps_and_elmore = cached_fit

mode = {mode!r}
if mode == "scratch_cond":
    # In-memory 11-channel upgrade for scratch CNN baseline (no tracked file edits)
    ut.select_place_channels = lambda raw, node: raw.contiguous()
    OrigCtx = ut.UnifiedContextManager
    class Full11Ctx(OrigCtx):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            if self.spatial_mode == "place_cnn" and self.node == "n14":
                self.place_ch = self.raw_full_ch
                self.scale_channels = {{"raw": self.raw_full_ch, "c64": 128}}
                assert self.place_ch == 11, f"Expected 11ch, got {{self.place_ch}}"
                print(f"[SCRATCH_COND_11CH_PATCH] scale_channels={{self.scale_channels}}", flush=True)
    ut.UnifiedContextManager = Full11Ctx

    import math
    import torch.nn as nn
    from src.n14.ldm_control.models import MultiScaleConditioner
    class ScratchMultiScale11(nn.Module):
        def __init__(self, in_ch=11, base=128):
            super().__init__()
            self.in_ch = in_ch
            self.cond = MultiScaleConditioner(in_ch=in_ch, base=base)
            # Re-init ZeroConv with Kaiming so scratch control is not zero-gated at step 0
            nn.init.kaiming_uniform_(self.cond.zero64.conv.weight, a=math.sqrt(5))
            if self.cond.zero64.conv.bias is not None:
                nn.init.zeros_(self.cond.zero64.conv.bias)
        def forward(self, x):
            return self.cond(x)[0]
    orig_create = ut.create_unified_model
    def scratch11_create(*a, **kw):
        if kw.get("place_cnn_ch") is not None:
            kw["place_cnn_ch"] = 11
        m = orig_create(*a, **kw)
        if m.place_cnn is not None:
            m.place_cnn = ScratchMultiScale11(in_ch=11, base=128)
            n_params = sum(p.numel() for p in m.place_cnn.parameters())
            print(f"[SCRATCH_COND_11CH] MultiScaleConditioner params={{n_params:,}}", flush=True)
        return m
    ut.create_unified_model = scratch11_create
    spatial_flag = "place_cnn"
else:
    spatial_flag = "raw_full"

eval_flags = []
for f in {run_fams!r}:
    eval_flags.extend(["--eval-manifest", str(pathlib.Path({str(MDIR)!r}) / f"{{f}}.csv")])

argv = [
    "--model-version", "v2", "--vnode-gate",
    "--manifest", {str(SPLIT_DIR / f'train_{scale}.csv')!r},
    "--manifest", {str(VA5069)!r},
    *eval_flags,
    "--output-dir", {str(od)!r},
    "--residual-mode", "elmore",
    "--layout-cache-dir", {str(LAYOUT_N14)!r},
    "--topo-cache-dir", {str(TOPO_N14)!r},
    "--path-cache-dir", {str(PATH_N14)!r},
    "--epochs", "12", "--width", "64", "--layers", "2",
    "--batch-edges", "32768", "--lr", "0.001",
    "--w-tail", "2.0", "--smooth-beta", "0.25",
    "--seed", "{seed}",
    "--spatial-mode", spatial_flag,
]
if (pathlib.Path({str(od)!r}) / "checkpoint_best.pt").is_file() and (pathlib.Path({str(od)!r}) / "train_history.json").is_file():
    argv.append("--eval-only")

parsed = ut.build_parser().parse_args(argv)
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
random.seed(parsed.seed); np.random.seed(parsed.seed); torch.manual_seed(parsed.seed)
if torch.cuda.is_available():
    torch.cuda.set_device(0); torch.cuda.reset_peak_memory_stats(0)
    if os.environ.get("CUDA_VISIBLE_DEVICES", "") == "0" and os.path.isfile("/tmp/step6_vram_cushion_g0.pid"):
        try:
            import signal as _sig
            _cpid = int(pathlib.Path("/tmp/step6_vram_cushion_g0.pid").read_text(encoding="utf-8").strip())
            os.kill(_cpid, _sig.SIGUSR1)
            time.sleep(0.35)
        except (OSError, ValueError):
            pass
    _pool_gib = float(os.environ.get("STEP6_POOL_GIB", "0"))
    _headroom_gib = float(os.environ.get("STEP6_POOL_HEADROOM_GIB", "14.0"))
    if _pool_gib > 0:
        _free_bytes, _ = torch.cuda.mem_get_info(0)
        _free_gib = _free_bytes / (1024 ** 3)
        _want_gib = min(_pool_gib, max(0.0, _free_gib - _headroom_gib))
        _chunks = []
        _grabbed = 0.0
        while _grabbed + 4.0 <= _want_gib + 1e-6:
            try:
                _chunks.append(torch.empty(int(4.0 * (1024 ** 3)) // 4, dtype=torch.float32, device="cuda:0"))
                _grabbed += 4.0
            except RuntimeError:
                break
        if _grabbed < _want_gib and (_want_gib - _grabbed) >= 0.5:
            try:
                _rem = _want_gib - _grabbed
                _chunks.append(torch.empty(int(_rem * (1024 ** 3)) // 4, dtype=torch.float32, device="cuda:0"))
                _grabbed += _rem
            except RuntimeError:
                pass
        _chunks.clear()
        del _chunks
        _res_gib = torch.cuda.memory_reserved(0) / (1024 ** 3)
        torch.cuda.empty_cache = lambda: None
        print(f"[TAKEOVER_POOL] reserved={{_res_gib:.1f}} GiB (target={{_pool_gib:.1f}}, headroom={{_headroom_gib:.1f}}, free_before={{_free_gib:.1f}})", flush=True)
torch.use_deterministic_algorithms(True, warn_only=True)
ut.train_and_eval(parsed)
"""
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT)
    env["PYTHONUNBUFFERED"] = "1"
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    log_p = od / "run.log"
    if resume_eval_only and log_p.is_file():
        (od / "run.log.prev").write_bytes(log_p.read_bytes())
    t0 = time.monotonic()
    mode_tag = "EVAL_ONLY" if resume_eval_only else "TRAIN+EVAL"
    print(f"[LAUNCH {time.strftime('%Y-%m-%d %H:%M:%S')}] scale={scale} mode={mode} seed={seed} ({mode_tag}) fams={run_fams}", flush=True)
    with log_p.open("a" if resume_eval_only else "w", encoding="utf-8") as fh:
        rc = subprocess.run([sys.executable, "-u", "-c", helper_code], cwd=ROOT, env=env, stdout=fh, stderr=subprocess.STDOUT).returncode
    if rc != 0:
        tail = log_p.read_text(errors="replace")[-1200:]
        raise RuntimeError(f"Failed scale={scale} mode={mode} seed={seed} rc={rc}:\n{tail}")
    print(f"[DONE   {time.strftime('%Y-%m-%d %H:%M:%S')}] scale={scale} mode={mode} seed={seed} ({time.monotonic()-t0:.1f}s)", flush=True)


def main():
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    active_fams = get_active_fams()
    print(f"[P0_11CH_START {time.strftime('%Y-%m-%d %H:%M:%S')}] scales={SCALES} active_fams={active_fams}", flush=True)
    for scale in SCALES:
        for seed in SEEDS:
            for mode in MODES:
                run_one(scale, mode, seed, active_fams)
                aggregate()
    if len(active_fams) == len(ALL_FAMS):
        print(f"[P0_11CH_PASS2_BACKFILL {time.strftime('%Y-%m-%d %H:%M:%S')}]", flush=True)
        for scale in SCALES:
            for seed in SEEDS:
                for mode in MODES:
                    run_one(scale, mode, seed, active_fams)
                    aggregate()
    aggregate()
    subprocess.run(["git", "diff", "--exit-code", "HEAD", "--"], cwd=ROOT, check=True)
    print(f"[P0_11CH_ALL_DONE {time.strftime('%Y-%m-%d %H:%M:%S')}]", flush=True)


if __name__ == "__main__":
    main()
