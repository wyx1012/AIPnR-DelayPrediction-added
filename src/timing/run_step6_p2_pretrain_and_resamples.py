#!/usr/bin/env python3
"""P2: Resamples (draw_r1/r2 CLD_4688) + Compute-Aligned SupCond_100ep (3 up seeds) + Multi-Seed LDM_4688 (up seeds 43, 44).

Uses isolated output paths under step6_iccad_closure/ (never modifies tracked CLDRoute files).
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import pathlib
import statistics
import subprocess
import sys
import time

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

ROOT = pathlib.Path(os.environ.get("DIFFTIMING_ROOT", pathlib.Path(__file__).resolve().parents[2]))
PY = os.environ.get("DIFFTIMING_PYTHON", sys.executable)
P5 = ROOT / "reproduction/timing/phase5_unified"
OUT = P5 / "step6_iccad_closure"
PRE_DIR = OUT / "p2_pretrain"
RUNS_DIR = OUT / "p2_runs"

LAYOUT_N14 = ROOT / "reproduction/timing/phase3_full5080/cache/layouts"
TOPO_N14 = P5 / "cache/topo_n14"
PATH_N14 = P5 / "cache/paths_n14"
TR5069 = ROOT / "reproduction/timing/phase3_full5080/train_verified_manifest.csv"
VA5069 = ROOT / "reproduction/timing/phase3_full5080/val_manifest.csv"
MDIR = ROOT / "reproduction/timing/phase3_full5080/manifests"
LBL_DIR = P5 / "step2_supervised_cond/cong_labels_n14"
RAW_LAYOUT_ROOT = ROOT / "reproduction/timing/phase3_full5080/layouts"

TRAIN_4688 = P5 / "step5_p0_closure/splits/train_4688.csv"
VAL_45 = P5 / "step5_p0_closure/splits/val_45.csv"
VAE_CKPT = P5 / "step5_p0_closure/vae_n14_4688/best_ldm.pt"
CLD_4688_S42 = P5 / "step5_p0_closure/ckpt/ldm_Cong_4688_best_gen.pt"
CACHE_4688_S42 = P5 / "step5_p0_closure/cond_cache_4688"
RESAMP_DIR = P5 / "step5_p0_closure/resamples"
P21_SPLITS = P5 / "step4_p2_1_data_efficiency/splits"

ALL_FAMS = ["Vortex-small", "Vortex-large", "nvdla-small", "nvdla-large", "openc910-1"]
UNSEEN4 = ["Vortex-large", "nvdla-small", "nvdla-large", "openc910-1"]
UNSEEN3 = ["nvdla-small", "nvdla-large", "openc910-1"]


def evals_done(od: pathlib.Path) -> bool:
    return all((od / "eval" / f / "timing_summary.json").is_file() for f in ALL_FAMS)


def git_clean():
    subprocess.run(["git", "diff", "--exit-code", "HEAD", "--"], cwd=ROOT, check=True)


def train_sup_100ep(seed: int):
    od = PRE_DIR / f"sup_100ep_s{seed}"
    ckpt_p = od / "sup_best.pt"
    if ckpt_p.is_file():
        print(f"[SKIP] SupCond_100ep s{seed} exists", flush=True)
        return ckpt_p
    od.mkdir(parents=True, exist_ok=True)
    git_clean()
    from src.timing.run_step2_supervised_cond import CongPairDataset, SupervisedCongestionUNet

    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    tr_dl = DataLoader(CongPairDataset(TR5069, LBL_DIR), batch_size=32, shuffle=True, num_workers=4, pin_memory=True)
    va_dl = DataLoader(CongPairDataset(VA5069, LBL_DIR), batch_size=32, shuffle=False, num_workers=2)

    model = SupervisedCongestionUNet(c_feat=11, base=128).to(device)
    ema_cond = copy.deepcopy(model.cond).eval().requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=100)
    best_l1 = float("inf")
    t0 = time.monotonic()
    print(f"[LAUNCH {time.strftime('%Y-%m-%d %H:%M:%S')}] SupCond_100ep seed={seed}", flush=True)
    for ep in range(1, 101):
        model.train()
        for x, y in tr_dl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            pred = model(x)
            loss = F.l1_loss(pred, y) + 0.5 * F.mse_loss(pred, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            with torch.no_grad():
                for pe, pc in zip(ema_cond.parameters(), model.cond.parameters()):
                    pe.mul_(0.995).add_(pc, alpha=0.005)
        sched.step()
        model.eval()
        vl1 = vn = 0.0
        with torch.no_grad():
            for x, y in va_dl:
                x, y = x.to(device), y.to(device)
                vl1 += float(F.l1_loss(model(x), y).item()) * len(x)
                vn += len(x)
        vl1 /= max(vn, 1.0)
        if vl1 < best_l1:
            best_l1 = vl1
            tmp = ckpt_p.with_suffix(".tmp.pt")
            torch.save({
                "task": "Congestion", "proj_type": "multiscale_controlnet", "tech": "n14",
                "C_feat": 11, "base_channels": 128, "drop_feat_ch": [],
                "conditioner": {k: v.cpu() for k, v in model.cond.state_dict().items()},
                "ema": {"shadow": {f"cond.{k}": v.cpu() for k, v in ema_cond.state_dict().items()}},
                "val_l1": best_l1, "epoch": ep, "seed": seed, "epochs_total": 100,
            }, tmp)
            tmp.replace(ckpt_p)
        if ep in (1, 25, 50, 75, 100):
            print(f"[SUP100 s{seed} ep={ep:03d}] val_L1={vl1:.5f} best={best_l1:.5f}", flush=True)
    print(f"[DONE   {time.strftime('%Y-%m-%d %H:%M:%S')}] SupCond_100ep s{seed} best={best_l1:.5f} ({time.monotonic()-t0:.1f}s)", flush=True)
    return ckpt_p


def train_ldm_seed(seed: int):
    od = PRE_DIR / f"ldm_4688_s{seed}"
    ckpt_p = od / f"ldm_Cong_4688_s{seed}_best_gen.pt"
    if ckpt_p.is_file():
        print(f"[SKIP] LDM_4688 s{seed} exists", flush=True)
        return ckpt_p
    od.mkdir(parents=True, exist_ok=True)
    git_clean()
    ldm_src = str(ROOT / "src/ldm_control")
    if ldm_src not in sys.path:
        sys.path.insert(0, ldm_src)
    from latent_config import LatentConfig
    from latent_trainer import LatentTrainer

    class MatchedN14LatentConfig(LatentConfig):
        def set_paths_for_task(self):
            self.feature_dir = str(RAW_LAYOUT_ROOT)
            self.label_dir = str(LBL_DIR)
            self.csv_train = str(TRAIN_4688)
            self.csv_val = str(VAL_45)
            self.csv_test = str(VAL_45)
            self.drop_feat_channels = []

    cfg = MatchedN14LatentConfig()
    cfg.ae_ckpt = str(VAE_CKPT)
    cfg.vae_dir = str(ROOT / "src/cong_vae")
    cfg.out_dir = str(od)
    cfg.task = "Congestion"
    cfg.tech = "N14"
    cfg.epochs = 100
    cfg.batch_size = 32
    cfg.lr = 2e-4
    cfg.warmup_steps = 500
    cfg.cfg_drop_prob = 0.0
    cfg.eval_every = 10
    cfg.eval_gen_batches = 4
    cfg.eval_gen_steps = 25
    cfg.eval_seeds = [seed]
    cfg.seed = seed

    best_gen = od / "best_gen.pt"
    if not best_gen.is_file():
        t0 = time.monotonic()
        print(f"[LAUNCH {time.strftime('%Y-%m-%d %H:%M:%S')}] LDM_4688 s{seed} (100 ep)", flush=True)
        LatentTrainer(cfg).train()
        print(f"[DONE   {time.strftime('%Y-%m-%d %H:%M:%S')}] LDM_4688 s{seed} ({time.monotonic()-t0:.1f}s)", flush=True)
    ck = torch.load(best_gen, map_location="cpu", weights_only=False)
    ck["tech"] = "n14"
    tmp = ckpt_p.with_suffix(".tmp.pt")
    torch.save(ck, tmp)
    tmp.replace(ckpt_p)
    return ckpt_p


def run_downstream_v2(train_csv: pathlib.Path, out_dir: pathlib.Path, ckpt: pathlib.Path, cdir: pathlib.Path, seed: int, label: str, use_budgeted: bool):
    if evals_done(out_dir):
        print(f"[SKIP_DONE] {label}", flush=True)
        return
    git_clean()
    out_dir.mkdir(parents=True, exist_ok=True)
    cdir.mkdir(parents=True, exist_ok=True)
    eval_flags = []
    for f in ALL_FAMS:
        eval_flags.extend(["--eval-manifest", str(MDIR / f"{f}.csv")])
    shim = ROOT / "reproduction/timing/phase5_unified/step5_p0_closure/shim_run.py"
    if use_budgeted:
        cmd_prefix = [PY, "-u", "-m", "src.timing.run_p1_3_budgeted_gpu03", "--max-cpu-gb", "0.0"]
    else:
        cmd_prefix = [PY, "-u", str(shim), "src.timing.unified_timing"]
    cmd = [
        *cmd_prefix,
        "--model-version", "v2", "--vnode-gate",
        "--manifest", str(train_csv), "--manifest", str(VA5069),
        *eval_flags, "--output-dir", str(out_dir),
        "--spatial-mode", "cond_full",
        "--context-checkpoint", str(ckpt),
        "--context-cache-dir", str(cdir),
        "--residual-mode", "elmore",
        "--layout-cache-dir", str(LAYOUT_N14),
        "--topo-cache-dir", str(TOPO_N14),
        "--path-cache-dir", str(PATH_N14),
        "--epochs", "12", "--width", "64", "--layers", "2",
        "--batch-edges", "32768", "--lr", "0.001",
        "--w-tail", "2.0", "--smooth-beta", "0.25", "--seed", str(seed),
    ]
    if (out_dir / "checkpoint_best.pt").is_file() and (out_dir / "train_history.json").is_file():
        cmd.append("--eval-only")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT)
    env["PYTHONUNBUFFERED"] = "1"
    log_p = out_dir / "run.log"
    t0 = time.monotonic()
    print(f"[LAUNCH {time.strftime('%Y-%m-%d %H:%M:%S')}] {label}", flush=True)
    with log_p.open("w", encoding="utf-8") as fh:
        rc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=fh, stderr=subprocess.STDOUT).returncode
    if rc != 0:
        raise RuntimeError(f"Failed {label} rc={rc}:\n{log_p.read_text(errors='replace')[-1500:]}")
    print(f"[DONE   {time.strftime('%Y-%m-%d %H:%M:%S')}] {label} ({time.monotonic()-t0:.1f}s)", flush=True)


def aggregate_p2():
    records = []
    entries = []
    for draw in ("draw_r1", "draw_r2"):
        for scale in (512, 1024):
            entries.append((f"{draw}_cld4688", scale, 42, 44, RUNS_DIR / f"{draw}_n{scale}_cld4688_s44"))
    for up_s in (42, 43, 44):
        for scale in (512, 1024):
            entries.append(("sup_100ep", scale, up_s, 42, RUNS_DIR / f"sup100_up{up_s}_n{scale}_s42"))
    for up_s in (43, 44):
        for scale in (512, 1024):
            entries.append(("cld_4688_upseed", scale, up_s, 42, RUNS_DIR / f"cld4688_up{up_s}_n{scale}_s42"))
    for scale in (512, 1024):
        entries.append(("cld_4688_upseed", scale, 42, 42, P5 / f"step5_p0_closure/p2_1_cld4688/s42_n{scale}_cld4688"))

    for group, scale, up_s, dn_s, od in entries:
        if not evals_done(od):
            continue
        for cohort, flist in (("Unseen-4", UNSEEN4), ("Unseen-3", UNSEEN3)):
            maes, r2s, t1s = [], [], []
            for f in flist:
                ts = json.loads((od / "eval" / f / "timing_summary.json").read_text(encoding="utf-8"))
                ov = ts["scopes"]["overall"].get("micro", ts["scopes"]["overall"])
                maes.append(float(ov["mae_ps"]))
                r2s.append(float(ov["r2"]))
                t1s.append(100.0 * float(ov["top1_recall"]))
            records.append({
                "group": group, "scale": scale, "up_seed": up_s, "dn_seed": dn_s,
                "cohort": cohort, "mae_ps": round(statistics.mean(maes), 4),
                "r2": round(statistics.mean(r2s), 4), "top1_pct": round(statistics.mean(t1s), 2),
            })
    if records:
        out_csv = OUT / "p2_resamples_and_upseed_summary.csv"
        with out_csv.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(records[0].keys()))
            w.writeheader()
            w.writerows(records)
        print(f"[P2_AGG] {len(records)} rows -> {out_csv}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budgeted-24g", action="store_true")
    args = ap.parse_args()
    PRE_DIR.mkdir(parents=True, exist_ok=True)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[P2_START {time.strftime('%Y-%m-%d %H:%M:%S')}] budgeted_24g={args.budgeted_24g}", flush=True)

    for draw in ("draw_r1", "draw_r2"):
        for scale in (512, 1024):
            run_downstream_v2(
                RESAMP_DIR / draw / f"train_{scale}.csv",
                RUNS_DIR / f"{draw}_n{scale}_cld4688_s44",
                CLD_4688_S42, CACHE_4688_S42, 44,
                f"P2-A {draw} n{scale} cld4688 s44", args.budgeted_24g,
            )
            aggregate_p2()

    sup_ckpts = {s: train_sup_100ep(s) for s in (42, 43, 44)}
    ldm_ckpts = {s: train_ldm_seed(s) for s in (43, 44)}

    for up_s in (42, 43, 44):
        cdir = PRE_DIR / f"cache_sup100_s{up_s}"
        for scale in (512, 1024):
            run_downstream_v2(
                P21_SPLITS / f"train_{scale}.csv",
                RUNS_DIR / f"sup100_up{up_s}_n{scale}_s42",
                sup_ckpts[up_s], cdir, 42,
                f"P2-D SupCond100 up{up_s} n{scale} dn42", args.budgeted_24g,
            )
            aggregate_p2()

    for up_s in (43, 44):
        cdir = PRE_DIR / f"cache_ldm4688_s{up_s}"
        for scale in (512, 1024):
            run_downstream_v2(
                P21_SPLITS / f"train_{scale}.csv",
                RUNS_DIR / f"cld4688_up{up_s}_n{scale}_s42",
                ldm_ckpts[up_s], cdir, 42,
                f"P2-D CLD4688 up{up_s} n{scale} dn42", args.budgeted_24g,
            )
            aggregate_p2()

    aggregate_p2()
    (OUT / "p2_ALL_DONE.flag").write_text(time.strftime("%Y-%m-%d %H:%M:%S") + "\n", encoding="utf-8")
    print(f"[P2_ALL_DONE {time.strftime('%Y-%m-%d %H:%M:%S')}]", flush=True)


if __name__ == "__main__":
    main()
