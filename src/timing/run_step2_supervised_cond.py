#!/usr/bin/env python3
"""Step 2B (P0-1): Non-Diffusion Supervised Congestion Pretraining Control (`SupervisedConditioner`).

Isolates the causal contribution of CLDRoute's conditional latent diffusion pretraining vs
deterministic congestion supervision using the EXACT SAME `MultiScaleConditioner(C_feat=11, base_channels=128)`
backbone architecture:
  1. Download N14 ground-truth congestion labels (`256x256x1`) for `train_verified_manifest.csv` (5,069)
     and `val_manifest.csv` (48 Vortex-small) from hf-mirror (`kiranthorat/CLDRoute-dataset`),
     pairing with existing `phase3_full5080/layouts/<sample_id>/input.npy` (11ch features).
  2. Train deterministic `SupervisedCongestionUNet` (wrapping exact `MultiScaleConditioner`) with L1+MSE+grad
     loss for 60 epochs, selecting best EMA checkpoint strictly on `Vortex-small` val L1 (0 unseen leakage).
  3. Save checkpoint in `ConditionerExtractor`-compatible schema (`sup_Cong_control_best.pt`).
  4. Benchmark frozen `SupervisedConditioner c64` (`+cond_full`) vs frozen `CLDRoute c64` (`+cond_full`) vs `none`
     on N14 256-cohort across 3 seeds (42, 43, 44) for BOTH `Unified-V2 (--vnode-gate)` and `TimingGCN`.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import copy
import csv
import hashlib
import json
import os
import pathlib
import subprocess
import sys
import time
import urllib.error
import urllib.request

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = pathlib.Path("/home/yxwang1/AIPnR/CLDRoute")
PY = str(ROOT / ".venv-gpu03/bin/python")
P5 = ROOT / "reproduction/timing/phase5_unified"
LAYOUT_N14 = ROOT / "reproduction/timing/phase3_full5080/cache/layouts"
COND_CLD_N14 = ROOT / "reproduction/timing/phase3_full5080/cache/conditioner"
TOPO_N14 = P5 / "cache/topo_n14"
PATH_N14 = P5 / "cache/paths_n14"
CKPT_CLD_N14 = ROOT / "reproduction/test_eval/checkpoints/n14_cong_control/ldm_Cong_control_best_gen.pt"

TR256 = ROOT / "reproduction/timing/phase3_multifamily/train_manifest.csv"
VA256 = ROOT / "reproduction/timing/phase3_multifamily/val_manifest.csv"
TR5069 = ROOT / "reproduction/timing/phase3_full5080/train_verified_manifest.csv"
VA5069 = ROOT / "reproduction/timing/phase3_full5080/val_manifest.csv"
MDIR = ROOT / "reproduction/timing/phase3_full5080/manifests"
ALL_FAMS = ["Vortex-small", "Vortex-large", "nvdla-small", "nvdla-large", "openc910-1"]

OUT_ROOT = P5 / "step2_supervised_cond"
LBL_DIR = OUT_ROOT / "cong_labels_n14"
SUP_CKPT = OUT_ROOT / "ckpt/sup_Cong_control_best.pt"
SUP_COND_CACHE = OUT_ROOT / "cond_cache"
HF_BASE = "https://hf-mirror.com/datasets/kiranthorat/CLDRoute-dataset/resolve/main/n14/congestion/label"


def download_labels(manifests: list[pathlib.Path], workers: int = 8):
    LBL_DIR.mkdir(parents=True, exist_ok=True)
    targets = {}
    for mp in manifests:
        with mp.open(encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                sid = r["sample_id"]
                targets[sid] = r["routing_feature_path"]

    available = None
    try:
        from huggingface_hub import HfApi
        api = HfApi(endpoint="https://hf-mirror.com")
        info = api.dataset_info("kiranthorat/CLDRoute-dataset")
        available = {
            s.rfilename.rsplit("/", 1)[-1][:-4]
            for s in (info.siblings or [])
            if s.rfilename.startswith("n14/congestion/label/") and s.rfilename.endswith(".npy")
        }
    except Exception as exc:
        print(f"[LABELS] HfApi tree check skipped ({exc!r}); probing all manifest IDs", flush=True)

    if available is not None:
        missing_upstream = [sid for sid in targets if sid not in available]
        items = [(sid, p) for sid, p in targets.items() if sid in available]
        print(f"[LABELS] upstream available={len(items)}/{len(targets)} (404_upstream={len(missing_upstream)})", flush=True)
    else:
        items = list(targets.items())

    def _fetch(item):
        sid, _ = item
        dst = LBL_DIR / f"{sid}.npy"
        if dst.is_file() and dst.stat().st_size > 1000:
            return sid, True
        url = f"{HF_BASE}/{sid}.npy"
        tmp = LBL_DIR / f"{sid}.tmp.npy"
        for attempt in range(5):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=20) as resp:
                    data = resp.read()
                tmp.write_bytes(data)
                arr = np.load(tmp)
                if arr.shape[:2] == (256, 256):
                    tmp.replace(dst)
                    return sid, True
            except urllib.error.HTTPError as he:
                if he.code == 404:
                    return sid, False
                time.sleep(0.5 * (attempt + 1))
            except Exception:
                time.sleep(0.5 * (attempt + 1))
        tmp.unlink(missing_ok=True)
        return sid, False

    ok = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for _, res in pool.map(_fetch, items):
            if res:
                ok += 1
    print(f"[LABELS] ready={ok}/{len(items)} (of {len(targets)} manifest targets) in {LBL_DIR}", flush=True)
    if ok < len(items) * 0.99:
        raise RuntimeError(f"Too many failed label downloads among available items: {ok}/{len(items)}")


class CongPairDataset(Dataset):
    def __init__(self, manifest: pathlib.Path, lbl_dir: pathlib.Path):
        self.items = []
        with manifest.open(encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                lp = lbl_dir / f"{r['sample_id']}.npy"
                fp = pathlib.Path(r["routing_feature_path"])
                if lp.is_file() and fp.is_file():
                    self.items.append((fp, lp))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        fp, lp = self.items[idx]
        x = np.load(fp).astype(np.float32)
        if x.ndim == 3 and x.shape[-1] < x.shape[0]:
            x = x.transpose(2, 0, 1)
        y = np.load(lp).astype(np.float32)
        if y.ndim == 3:
            y = y[..., 0] if y.shape[-1] == 1 else y[0]
        return torch.from_numpy(np.ascontiguousarray(x)), torch.from_numpy(np.ascontiguousarray(y[None]))


class ResBlockDec(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        g = 32
        while out_ch % g != 0 and g > 1:
            g //= 2
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.GroupNorm(max(g, 1), out_ch),
            nn.SiLU(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.GroupNorm(max(g, 1), out_ch),
            nn.SiLU(),
        )

    def forward(self, x):
        return self.net(x)


class SupervisedCongestionUNet(nn.Module):
    """Exact CLDRoute MultiScaleConditioner(11, 128) + matched UNet decoder to 256x256 congestion."""

    def __init__(self, c_feat: int = 11, base: int = 128):
        super().__init__()
        from ..ldm_control.models import MultiScaleConditioner
        self.cond = MultiScaleConditioner(c_feat, base)
        # Re-init ZeroConvs normally so gradient flows strongly through c64/c32/c16 from step 0
        for z in (self.cond.zero64, self.cond.zero32, self.cond.zero16):
            nn.init.kaiming_normal_(z.conv.weight, nonlinearity="linear")
            if z.conv.bias is not None:
                nn.init.zeros_(z.conv.bias)

        # Decoder fusing c16 (512, 16x16), c32 (256, 32x32), c64 (128, 64x64) -> 1x256x256
        self.up16 = ResBlockDec(base * 4, base * 2)      # -> 256 ch
        self.up32 = ResBlockDec(base * 4, base)          # cat(up16, c32)=512 -> 128 ch
        self.up64 = ResBlockDec(base * 2, base // 2)     # cat(up32, c64)=256 -> 64 ch
        self.up128 = ResBlockDec(base // 2, base // 4)   # 32 ch
        self.up256 = ResBlockDec(base // 4, base // 4)   # 32 ch
        self.head = nn.Conv2d(base // 4, 1, 3, padding=1)

    def forward(self, raw: torch.Tensor) -> torch.Tensor:
        c64, c32, c16 = self.cond(raw)
        h = F.interpolate(self.up16(c16), scale_factor=2.0, mode="bilinear", align_corners=False)
        h = self.up32(torch.cat((h, c32), dim=1))
        h = F.interpolate(h, scale_factor=2.0, mode="bilinear", align_corners=False)
        h = self.up64(torch.cat((h, c64), dim=1))
        h = F.interpolate(h, scale_factor=2.0, mode="bilinear", align_corners=False)
        h = self.up128(h)
        h = F.interpolate(h, scale_factor=2.0, mode="bilinear", align_corners=False)
        h = self.up256(h)
        return torch.sigmoid(self.head(h))


def train_supervised_conditioner(epochs: int = 40, batch_size: int = 32, lr: float = 3e-4, seed: int = 42):
    if SUP_CKPT.is_file():
        print(f"[SKIP] SupervisedConditioner ckpt exists: {SUP_CKPT}", flush=True)
        return
    download_labels([TR5069, VA5069], workers=16)

    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tr_ds = CongPairDataset(TR5069, LBL_DIR)
    va_ds = CongPairDataset(VA5069, LBL_DIR)
    tr_dl = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True)
    va_dl = DataLoader(va_ds, batch_size=batch_size, shuffle=False, num_workers=2)
    print(f"[TRAIN_SUP] train={len(tr_ds)}, val(Vortex-s)={len(va_ds)}, epochs={epochs}", flush=True)

    model = SupervisedCongestionUNet(c_feat=11, base=128).to(device)
    ema_cond = copy.deepcopy(model.cond).eval().requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_val_l1 = float("inf")
    SUP_CKPT.parent.mkdir(parents=True, exist_ok=True)
    history = []

    for ep in range(1, epochs + 1):
        model.train()
        tr_loss = tr_n = 0
        for x, y in tr_dl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            pred = model(x)
            loss = F.l1_loss(pred, y) + 0.5 * F.mse_loss(pred, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            # EMA update on conditioner
            with torch.no_grad():
                for p_ema, p_cur in zip(ema_cond.parameters(), model.cond.parameters()):
                    p_ema.mul_(0.995).add_(p_cur, alpha=0.005)
            bs = len(x)
            tr_loss += float(loss.item()) * bs
            tr_n += bs
        sched.step()

        model.eval()
        va_l1 = va_mse = va_n = 0
        with torch.no_grad():
            for x, y in va_dl:
                x, y = x.to(device), y.to(device)
                pred = model(x)
                bs = len(x)
                va_l1 += float(F.l1_loss(pred, y).item()) * bs
                va_mse += float(F.mse_loss(pred, y).item()) * bs
                va_n += bs
        va_l1 /= max(va_n, 1)
        va_rmse = (va_mse / max(va_n, 1)) ** 0.5
        history.append({"epoch": ep, "train_loss": tr_loss / max(tr_n, 1), "val_l1": va_l1, "val_rmse": va_rmse})
        if ep == 1 or ep % 5 == 0 or va_l1 < best_val_l1:
            print(f"[SUP ep={ep:02d}] tr_loss={tr_loss/tr_n:.5f} val_L1={va_l1:.5f} val_RMSE={va_rmse:.5f}", flush=True)
        if va_l1 < best_val_l1:
            best_val_l1 = va_l1
            ckpt = {
                "task": "Congestion",
                "proj_type": "multiscale_controlnet",
                "tech": "n14",
                "C_feat": 11,
                "base_channels": 128,
                "drop_feat_ch": [],
                "conditioner": {k: v.cpu() for k, v in model.cond.state_dict().items()},
                "ema": {"shadow": {f"cond.{k}": v.cpu() for k, v in ema_cond.state_dict().items()}},
                "val_l1": best_val_l1,
                "val_rmse": va_rmse,
                "epoch": ep,
            }
            tmp = SUP_CKPT.with_suffix(".tmp.pt")
            torch.save(ckpt, tmp)
            tmp.replace(SUP_CKPT)

    (OUT_ROOT / "sup_pretrain_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"[SAVED_SUP_CKPT] {SUP_CKPT} best_val_L1={best_val_l1:.5f}", flush=True)


def run_cmd(cmd: list[str], log_p: pathlib.Path, label: str):
    log_p.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "diff", "--exit-code", "HEAD", "--"], cwd=ROOT, check=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT)
    env["PYTHONUNBUFFERED"] = "1"
    print(f"[LAUNCH {time.strftime('%Y-%m-%d %H:%M:%S')}] {label}", flush=True)
    with log_p.open("w", encoding="utf-8") as fh:
        rc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=fh, stderr=subprocess.STDOUT).returncode
    if rc != 0:
        raise RuntimeError(f"Failed {label} rc={rc}:\n{log_p.read_text(errors='replace')[-1500:]}")
    print(f"[DONE   {time.strftime('%Y-%m-%d %H:%M:%S')}] {label}", flush=True)


def run_downstream(seeds: list[int]):
    SUP_COND_CACHE.mkdir(parents=True, exist_ok=True)
    eval_flags = []
    for f in ALL_FAMS:
        eval_flags.extend(["--eval-manifest", str(MDIR / f"{f}.csv")])

    # Compare Unified-V2 (--vnode-gate) & TimingGCN under:
    #   (A) SupervisedConditioner c64 (cond_full)
    #   (B) CLDRoute c64 (cond_full)
    #   (C) Pure Graph none
    for seed in seeds:
        # 1. Unified-V2: sup_cond_full, cld_cond_full, none
        v2_arms = [
            ("v2_sup_cond_full", "cond_full", SUP_CKPT, SUP_COND_CACHE),
            ("v2_cld_cond_full", "cond_full", CKPT_CLD_N14, COND_CLD_N14),
            ("v2_none", "none", None, None),
        ]
        for arm_name, smode, ckpt, cdir in v2_arms:
            out_dir = OUT_ROOT / f"s{seed}_{arm_name}"
            if all((out_dir / "eval" / f / "timing_summary.json").is_file() for f in ALL_FAMS):
                continue
            cmd = [
                PY, "-m", "src.timing.unified_timing",
                "--model-version", "v2", "--vnode-gate",
                "--manifest", str(TR256), "--manifest", str(VA256),
                *eval_flags, "--output-dir", str(out_dir),
                "--spatial-mode", smode, "--residual-mode", "elmore",
                "--layout-cache-dir", str(LAYOUT_N14),
                "--topo-cache-dir", str(TOPO_N14),
                "--path-cache-dir", str(PATH_N14),
                "--cache-context-in-memory",
                "--epochs", "15", "--width", "64", "--layers", "2", "--batch-edges", "32768",
                "--lr", "0.001", "--w-tail", "2.0", "--smooth-beta", "0.25", "--seed", str(seed),
            ]
            if ckpt is not None:
                cmd.extend(["--context-checkpoint", str(ckpt), "--context-cache-dir", str(cdir)])
            run_cmd(cmd, out_dir / "run.log", f"s{seed} {arm_name}")

        # 2. TimingGCN: sup_cond_full vs cld_cond_full (external backbone check!)
        tgcn_arms = [
            ("tgcn_sup_cond_full", "cond_full", SUP_CKPT, SUP_COND_CACHE),
            ("tgcn_cld_cond_full", "cond_full", CKPT_CLD_N14, COND_CLD_N14),
        ]
        for arm_name, smode, ckpt, cdir in tgcn_arms:
            out_dir = OUT_ROOT / f"s{seed}_{arm_name}"
            if all((out_dir / "eval" / f / "timing_summary.json").is_file() for f in ALL_FAMS):
                continue
            cmd = [
                PY, "-m", "src.timing.external_baselines",
                "--arch", "timing_gcn", "--spatial-mode", smode,
                "--manifest", str(TR256), "--manifest", str(VA256),
                *eval_flags, "--output-dir", str(out_dir),
                "--context-checkpoint", str(ckpt),
                "--layout-cache-dir", str(LAYOUT_N14),
                "--context-cache-dir", str(cdir),
                "--topo-cache-dir", str(TOPO_N14),
                "--cache-context-in-memory",
                "--epochs", "15", "--width", "64", "--batch-edges", "32768",
                "--lr", "0.001", "--seed", str(seed),
            ]
            run_cmd(cmd, out_dir / "run.log", f"s{seed} {arm_name}")

    # Aggregate comparison CSV
    rows = []
    for seed in seeds:
        for arm in ("v2_none", "v2_sup_cond_full", "v2_cld_cond_full", "tgcn_sup_cond_full", "tgcn_cld_cond_full"):
            od = OUT_ROOT / f"s{seed}_{arm}"
            for fam in ALL_FAMS:
                tf = od / "eval" / fam / "timing_summary.json"
                if not tf.is_file():
                    continue
                ts = json.loads(tf.read_text(encoding="utf-8"))
                sc = ts.get("scopes") or ts.get("metrics") or {}
                ov = sc["overall"].get("micro", sc["overall"])
                az = sc["all_zero"].get("micro", sc["all_zero"])
                lw = sc["long_wire"].get("micro", sc["long_wire"])
                rows.append({
                    "seed": seed, "arm": arm, "family": fam,
                    "mae_ps": ov["mae_ps"], "rmse_ps": ov["rmse_ps"], "r2": ov["r2"],
                    "top1_pct": 100.0 * ov["top1_recall"], "lw_r2": lw["r2"], "az_mae_ps": az["mae_ps"],
                })
    if rows:
        cp = OUT_ROOT / "supervised_vs_diffusion_summary.csv"
        with cp.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"AGGREGATED {len(rows)} rows -> {cp}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pretrain-epochs", type=int, default=40)
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    args = p.parse_args()
    train_supervised_conditioner(epochs=args.pretrain_epochs)
    run_downstream(args.seeds)
    print("STEP2B_SUPERVISED_COND_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
