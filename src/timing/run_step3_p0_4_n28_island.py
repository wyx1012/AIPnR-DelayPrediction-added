#!/usr/bin/env python3
"""Step 3 P0-4: N28 Double-Strict Unseen × Pure DEF-Place Island Experiment.

Strict zero-leakage protocol across ALL 4 stages (completely excluding ALL `zero-riscy*`
layouts from Congestion VAE, CLDRoute LDM-Control, SupervisedConditioner, and Timing):
  1. Download N28 congestion features & labels (`RISCY-a, RISCY-FPU-a, RISCY-b, RISCY-FPU-b`)
     from hf-mirror (`kiranthorat/CLDRoute-dataset`), strictly rejecting any `zero-riscy*`.
  2. Train isolated `CongestionVAE_v2` (`vae_Cong_island`) + compute `latent_stats.json`.
  3. Train isolated `CLDRoute LDM-Control` (`ldm_Cong_island_best_gen.pt`, C_feat=10, drop=[6])
     AND matched deterministic `SupervisedConditioner` (`sup_Cong_island_best.pt`, exact
     same `MultiScaleConditioner(10, 128)` backbone & train/val splits).
  4. Benchmark `Unified-V2 (--vnode-gate)` on N28 fold `zero-riscy-a` (train on `RISCY-a +
     RISCY-FPU-a` DEF-Place; evaluate on unseen `zero-riscy-a` DEF-Place) across 3 seeds
     (42, 43, 44) and 5 arms:
       - `I0_none`             (`--spatial-mode none`)
       - `I1_raw_place`        (`--spatial-mode raw_place`)
       - `I2_place_cnn`        (`--spatial-mode place_cnn`)
       - `I3_sup_island_nogr`  (`--spatial-mode cond_nogr_mask` + `sup_Cong_island_best.pt`)
       - `I4_cld_island_nogr`  (`--spatial-mode cond_nogr_mask` + `ldm_Cong_island_best_gen.pt`)

Also calls `sync_gpu04_nvdla_large()` between runs so GPU04 Full-5069 baselines get their
`nvdla-large` evaluation on GPU03 cleanly without OOM.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import copy
import csv
import json
import os
import pathlib
import random
import shutil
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

N28_DIR = ROOT / "reproduction/timing/n28_757"
FOLD_DIR = N28_DIR / "folds/zero-riscy-a"
LAYOUT_N28 = N28_DIR / "cache/layouts"
TOPO_N28 = P5 / "cache/topo_n28"
PATH_N28 = P5 / "cache/paths_n28"

OUT_ROOT = P5 / "step3_p0_4_n28_island"
CONG_DIR = OUT_ROOT / "cong_data"
FEAT_DIR = CONG_DIR / "feature"
LBL_DIR = CONG_DIR / "label"
SPLIT_DIR = OUT_ROOT / "splits"
TRAIN_CSV = SPLIT_DIR / "train_island.csv"
VAL_CSV = SPLIT_DIR / "val_island.csv"
AUDIT_JSON = SPLIT_DIR / "island_split_audit.json"

VAE_DIR = OUT_ROOT / "vae_island"
VAE_CKPT = VAE_DIR / "best_ldm.pt"
LDM_DIR = OUT_ROOT / "ldm_island"
CLD_CKPT = OUT_ROOT / "ckpt/ldm_Cong_island_best_gen.pt"
SUP_CKPT = OUT_ROOT / "ckpt/sup_Cong_island_best.pt"
SUP_HIST = OUT_ROOT / "sup_pretrain_history.json"
RUNS_DIR = OUT_ROOT / "runs"

HF_BASE = "https://hf-mirror.com/datasets/kiranthorat/CLDRoute-dataset/resolve/main"
ALLOWED_TRAIN_PREFIXES = ("RISCY-a-", "RISCY-FPU-a-", "RISCY-b-")
ALLOWED_VAL_PREFIXES = ("RISCY-FPU-b-",)
DROP_CH = 6  # dead macro_boundary_distance channel in N28 congestion features
KEEP_CH = tuple(i for i in range(11) if i != DROP_CH)


def _git_clean():
    subprocess.run(["git", "diff", "--exit-code", "HEAD", "--"], cwd=ROOT, check=True)


def run_cmd(cmd: list[str], log_p: pathlib.Path, label: str, cwd: pathlib.Path = ROOT):
    log_p.parent.mkdir(parents=True, exist_ok=True)
    _git_clean()
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT)
    env["PYTHONUNBUFFERED"] = "1"
    t0 = time.monotonic()
    print(f"[LAUNCH {time.strftime('%Y-%m-%d %H:%M:%S')}] {label}", flush=True)
    with log_p.open("w", encoding="utf-8") as fh:
        rc = subprocess.run(cmd, cwd=cwd, env=env, stdout=fh, stderr=subprocess.STDOUT).returncode
    _git_clean()
    if rc != 0:
        raise RuntimeError(f"Failed {label} rc={rc}:\n{log_p.read_text(errors='replace')[-1500:]}")
    print(f"[DONE   {time.strftime('%Y-%m-%d %H:%M:%S')}] {label} ({time.monotonic()-t0:.1f}s)", flush=True)


def prepare_island_data(max_val: int = 128, workers: int = 16):
    """Download strictly zero-riscy-free N28 congestion pairs & write headerless CSVs."""
    if TRAIN_CSV.is_file() and VAL_CSV.is_file() and AUDIT_JSON.is_file():
        audit = json.loads(AUDIT_JSON.read_text(encoding="utf-8"))
        if audit.get("zero_riscy_count", -1) == 0 and audit.get("train_pairs", 0) > 1000:
            print(f"[SKIP] N28 island data already prepared: train={audit['train_pairs']}, val={audit['val_pairs']}", flush=True)
            return

    FEAT_DIR.mkdir(parents=True, exist_ok=True)
    LBL_DIR.mkdir(parents=True, exist_ok=True)
    SPLIT_DIR.mkdir(parents=True, exist_ok=True)

    from huggingface_hub import HfApi
    api = HfApi(endpoint="https://hf-mirror.com")
    info = api.dataset_info("kiranthorat/CLDRoute-dataset")

    feats = {}
    lbls = {}
    for s in info.siblings or []:
        rf = s.rfilename
        if rf.startswith("n28/congestion/feature/") and rf.endswith(".npy"):
            fn = rf.rsplit("/", 1)[-1]
            feats[fn[:-4]] = rf
        elif rf.startswith("n28/congestion/label/") and rf.endswith(".npy"):
            fn = rf.rsplit("/", 1)[-1]
            lbls[fn[:-4]] = rf

    paired = sorted(set(feats).intersection(lbls))
    train_sids = []
    val_pool = []
    excluded_zr = 0
    for sid in paired:
        if "zero-riscy" in sid.lower():
            excluded_zr += 1
            continue
        if any(f"-{pfx}" in sid for pfx in ALLOWED_TRAIN_PREFIXES):
            train_sids.append(sid)
        elif any(f"-{pfx}" in sid for pfx in ALLOWED_VAL_PREFIXES):
            val_pool.append(sid)

    rng = random.Random(42)
    if len(val_pool) > max_val:
        val_sids = sorted(rng.sample(val_pool, max_val))
    else:
        val_sids = sorted(val_pool)

    all_needed = train_sids + val_sids
    assert all("zero-riscy" not in s.lower() for s in all_needed), "Leakage guard failed!"
    print(
        f"[ISLAND_DATA] paired_total={len(paired)}, excluded_zero_riscy={excluded_zr}, "
        f"train={len(train_sids)}, val={len(val_sids)} (from {len(val_pool)} RISCY-FPU-b)",
        flush=True,
    )

    def _download_pair(sid: str):
        fp = FEAT_DIR / f"{sid}.npy"
        lp = LBL_DIR / f"{sid}.npy"
        for rf, dst, exp_nd in ((feats[sid], fp, 3), (lbls[sid], lp, 3)):
            if dst.is_file() and dst.stat().st_size > 1000:
                continue
            url = f"{HF_BASE}/{rf}"
            tmp = dst.with_suffix(".tmp.npy")
            ok = False
            for attempt in range(6):
                try:
                    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                    with urllib.request.urlopen(req, timeout=25) as resp:
                        tmp.write_bytes(resp.read())
                    arr = np.load(tmp)
                    if arr.shape[:2] == (256, 256) and arr.ndim == exp_nd:
                        tmp.replace(dst)
                        ok = True
                        break
                except Exception:
                    time.sleep(0.5 * (attempt + 1))
            if not ok:
                tmp.unlink(missing_ok=True)
                return sid, False
        return sid, True

    ok_set = set()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for sid, res in pool.map(_download_pair, all_needed):
            if res:
                ok_set.add(sid)

    tr_ready = [s for s in train_sids if s in ok_set]
    va_ready = [s for s in val_sids if s in ok_set]
    if len(tr_ready) < len(train_sids) * 0.98 or len(va_ready) < len(val_sids) * 0.98:
        raise RuntimeError(f"Too many download failures: train={len(tr_ready)}/{len(train_sids)}, val={len(va_ready)}/{len(val_sids)}")

    # Headerless two-column CSVs matching `vae_data_congestion.py` and `ldm_control/latent_data.py`
    with TRAIN_CSV.open("w", encoding="utf-8", newline="") as fh:
        for s in tr_ready:
            fh.write(f"{FEAT_DIR / (s + '.npy')},{LBL_DIR / (s + '.npy')}\n")
    with VAL_CSV.open("w", encoding="utf-8", newline="") as fh:
        for s in va_ready:
            fh.write(f"{FEAT_DIR / (s + '.npy')},{LBL_DIR / (s + '.npy')}\n")

    fam_counts = {
        "RISCY-a": sum("-RISCY-a-" in s for s in tr_ready),
        "RISCY-FPU-a": sum("-RISCY-FPU-a-" in s for s in tr_ready),
        "RISCY-b": sum("-RISCY-b-" in s for s in tr_ready),
        "RISCY-FPU-b_val": sum("-RISCY-FPU-b-" in s for s in va_ready),
    }
    audit = {
        "train_pairs": len(tr_ready),
        "val_pairs": len(va_ready),
        "zero_riscy_count": sum("zero-riscy" in s.lower() for s in tr_ready + va_ready),
        "family_counts": fam_counts,
        "excluded_zero_riscy_pairs_upstream": excluded_zr,
    }
    AUDIT_JSON.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"[ISLAND_DATA_READY] {audit}", flush=True)


def train_island_vae(epochs: int = 100, batch_size: int = 32, seed: int = 42):
    """Train isolated CongestionVAE_v2 + compute latent_stats.json."""
    stats_json = VAE_DIR / "latent_stats.json"
    if VAE_CKPT.is_file() and stats_json.is_file():
        print(f"[SKIP] Island VAE & latent_stats ready: {VAE_CKPT}", flush=True)
        return

    vae_src = ROOT / "src/cong_vae"
    if not VAE_CKPT.is_file():
        cmd = [
            PY, str(vae_src / "vae_train_congestion.py"),
            "--out_dir", str(VAE_DIR),
            "--label_dir", str(LBL_DIR),
            "--csv_train", str(TRAIN_CSV),
            "--csv_val", str(VAL_CSV),
            "--epochs", str(epochs),
            "--batch_size", str(batch_size),
            "--beta_target", "0.005",
            "--free_bits", "0.5",
            "--eval_every", "5",
            "--seed", str(seed),
        ]
        run_cmd(cmd, VAE_DIR / "vae_train.log", f"N28 Island CongestionVAE ({epochs} ep)", cwd=vae_src)

    if not VAE_CKPT.is_file():
        raise RuntimeError(f"VAE finished without producing ldm-ready {VAE_CKPT}")

    if not stats_json.is_file():
        cmd = [
            PY, str(vae_src / "vae_latent_stats_congestion.py"),
            "--ckpt", str(VAE_CKPT),
            "--batch_size", "64",
        ]
        run_cmd(cmd, VAE_DIR / "vae_stats.log", "N28 Island VAE latent_stats", cwd=vae_src)


def train_island_ldm(epochs: int = 100, batch_size: int = 32, lr: float = 2e-4, seed: int = 42):
    """Train isolated LDM-Control using exact `LatentTrainer` while locking island CSVs."""
    if CLD_CKPT.is_file():
        print(f"[SKIP] Island CLDRoute ckpt exists: {CLD_CKPT}", flush=True)
        return

    ldm_src = str(ROOT / "src/ldm_control")
    if ldm_src not in sys.path:
        sys.path.insert(0, ldm_src)
    from latent_config import LatentConfig
    from latent_trainer import LatentTrainer

    class IslandLatentConfig(LatentConfig):
        def set_paths_for_task(self):
            # Override upstream hardcoded `/data2/...` paths without touching tracked code
            self.feature_dir = str(FEAT_DIR)
            self.label_dir = str(LBL_DIR)
            self.csv_train = str(TRAIN_CSV)
            self.csv_val = str(VAL_CSV)
            self.csv_test = str(VAL_CSV)
            self.drop_feat_channels = [DROP_CH]

    LDM_DIR.mkdir(parents=True, exist_ok=True)
    CLD_CKPT.parent.mkdir(parents=True, exist_ok=True)

    cfg = IslandLatentConfig()
    cfg.ae_ckpt = str(VAE_CKPT)
    cfg.vae_dir = str(ROOT / "src/cong_vae")
    cfg.out_dir = str(LDM_DIR)
    cfg.task = "Congestion"
    cfg.epochs = epochs
    cfg.batch_size = batch_size
    cfg.lr = lr
    cfg.warmup_steps = 500
    cfg.cfg_drop_prob = 0.1
    cfg.eval_every = 10
    cfg.eval_gen_batches = 4
    cfg.eval_gen_steps = 25
    cfg.eval_seeds = [42]
    cfg.seed = seed

    best_gen = LDM_DIR / "best_gen.pt"
    if not best_gen.is_file():
        t0 = time.monotonic()
        print(f"[LAUNCH {time.strftime('%Y-%m-%d %H:%M:%S')}] N28 Island LDM-Control ({epochs} ep)", flush=True)
        trainer = LatentTrainer(cfg)
        trainer.train()
        print(f"[DONE   {time.strftime('%Y-%m-%d %H:%M:%S')}] N28 Island LDM-Control ({time.monotonic()-t0:.1f}s)", flush=True)

    ck = torch.load(best_gen, map_location="cpu", weights_only=False)
    ck["tech"] = "n28"
    tmp = CLD_CKPT.with_suffix(".tmp.pt")
    torch.save(ck, tmp)
    tmp.replace(CLD_CKPT)

    # Sanity-check exact compatibility with `ConditionerExtractor`
    from .routing_context import ConditionerExtractor
    ext = ConditionerExtractor(CLD_CKPT, "n28", torch.device("cpu"))
    with torch.no_grad():
        dummy = torch.zeros(1, 10, 256, 256)
        out = ext.extract(dummy)
        assert out["c64"].shape == (1, 128, 64, 64)
    print(f"[VERIFIED] {CLD_CKPT} loaded by ConditionerExtractor(n28) ({ext.weight_source})", flush=True)


class N28CongPairDataset(Dataset):
    """Loads N28 `(11, 256, 256)` features -> drops ch 6 -> `(10, 256, 256)` + `(1, 256, 256)` label."""

    def __init__(self, two_col_csv: pathlib.Path):
        self.items = []
        with two_col_csv.open(encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                fp_s, lp_s = [p.strip() for p in line.split(",")[:2]]
                assert "zero-riscy" not in fp_s.lower() and "zero-riscy" not in lp_s.lower()
                self.items.append((pathlib.Path(fp_s), pathlib.Path(lp_s)))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        fp, lp = self.items[idx]
        x = np.load(fp).astype(np.float32)
        if x.ndim == 3 and x.shape[-1] < x.shape[0]:
            x = x.transpose(2, 0, 1)
        x = x[list(KEEP_CH)]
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


class SupervisedCongestionUNetN28(nn.Module):
    """Exact CLDRoute N28 MultiScaleConditioner(10, 128) + matched UNet decoder."""

    def __init__(self, c_feat: int = 10, base: int = 128):
        super().__init__()
        from ..ldm_control.models import MultiScaleConditioner
        self.cond = MultiScaleConditioner(c_feat, base)
        for z in (self.cond.zero64, self.cond.zero32, self.cond.zero16):
            nn.init.kaiming_normal_(z.conv.weight, nonlinearity="linear")
            if z.conv.bias is not None:
                nn.init.zeros_(z.conv.bias)
        self.up16 = ResBlockDec(base * 4, base * 2)
        self.up32 = ResBlockDec(base * 4, base)
        self.up64 = ResBlockDec(base * 2, base // 2)
        self.up128 = ResBlockDec(base // 2, base // 4)
        self.up256 = ResBlockDec(base // 4, base // 4)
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


def train_island_supervised(epochs: int = 40, batch_size: int = 32, lr: float = 3e-4, seed: int = 42):
    """Train matched deterministic congestion U-Net using exact N28 island train/val splits."""
    if SUP_CKPT.is_file():
        print(f"[SKIP] Island SupervisedConditioner ckpt exists: {SUP_CKPT}", flush=True)
        return

    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tr_ds = N28CongPairDataset(TRAIN_CSV)
    va_ds = N28CongPairDataset(VAL_CSV)
    tr_dl = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True)
    va_dl = DataLoader(va_ds, batch_size=batch_size, shuffle=False, num_workers=2)
    print(f"[TRAIN_SUP_N28] train={len(tr_ds)}, val(RISCY-FPU-b)={len(va_ds)}, epochs={epochs}", flush=True)

    model = SupervisedCongestionUNetN28(c_feat=10, base=128).to(device)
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
            print(f"[SUP_N28 ep={ep:02d}] tr_loss={tr_loss/tr_n:.5f} val_L1={va_l1:.5f} val_RMSE={va_rmse:.5f}", flush=True)
        if va_l1 < best_val_l1:
            best_val_l1 = va_l1
            ckpt = {
                "task": "Congestion",
                "proj_type": "multiscale_controlnet",
                "tech": "n28",
                "C_feat": 10,
                "base_channels": 128,
                "drop_feat_ch": [DROP_CH],
                "conditioner": {k: v.cpu() for k, v in model.cond.state_dict().items()},
                "ema": {"shadow": {f"cond.{k}": v.cpu() for k, v in ema_cond.state_dict().items()}},
                "val_l1": best_val_l1,
                "val_rmse": va_rmse,
                "epoch": ep,
            }
            tmp = SUP_CKPT.with_suffix(".tmp.pt")
            torch.save(ckpt, tmp)
            tmp.replace(SUP_CKPT)

    SUP_HIST.write_text(json.dumps(history, indent=2), encoding="utf-8")
    from .routing_context import ConditionerExtractor
    ext = ConditionerExtractor(SUP_CKPT, "n28", torch.device("cpu"))
    print(f"[VERIFIED] {SUP_CKPT} best_val_L1={best_val_l1:.5f} ({ext.weight_source})", flush=True)


ARMS = [
    ("I0_none", "none", None),
    ("I1_raw_place", "raw_place", None),
    ("I2_place_cnn", "place_cnn", None),
    ("I3_sup_island_nogr", "cond_nogr_mask", SUP_CKPT),
    ("I4_cld_island_nogr", "cond_nogr_mask", CLD_CKPT),
]


def run_downstream_timing(seeds: list[int], epochs: int = 12):
    from .run_step3_gpu03 import sync_gpu04_nvdla_large

    tr = FOLD_DIR / "place_train.csv"
    va = FOLD_DIR / "place_val.csv"
    te = FOLD_DIR / "place_test.csv"
    RUNS_DIR.mkdir(parents=True, exist_ok=True)

    for seed in seeds:
        for arm_name, smode, ckpt in ARMS:
            sync_gpu04_nvdla_large()
            out_dir = RUNS_DIR / f"s{seed}_{arm_name}"
            tf = out_dir / "eval/place_test/timing_summary.json"
            if tf.is_file():
                continue

            cond_cache = OUT_ROOT / f"cond_cache_{arm_name}"
            cond_cache.mkdir(parents=True, exist_ok=True)

            cmd = [
                PY, "-m", "src.timing.unified_timing",
                "--model-version", "v2", "--vnode-gate",
                "--manifest", str(tr), "--manifest", str(va),
                "--eval-manifest", str(te),
                "--output-dir", str(out_dir),
                "--spatial-mode", smode,
                "--residual-mode", "elmore",
                "--layout-cache-dir", str(LAYOUT_N28),
                "--context-cache-dir", str(cond_cache),
                "--topo-cache-dir", str(TOPO_N28),
                "--path-cache-dir", str(PATH_N28),
                "--epochs", str(epochs), "--width", "64", "--layers", "2",
                "--batch-edges", "32768", "--lr", "0.001",
                "--w-tail", "2.0", "--smooth-beta", "0.25",
                "--seed", str(seed), "--export-predictions",
            ]
            if smode != "place_cnn":
                cmd.append("--cache-context-in-memory")
            if ckpt is not None:
                cmd.extend(["--context-checkpoint", str(ckpt)])
            if (out_dir / "checkpoint_best.pt").is_file() and (out_dir / "train_history.json").is_file():
                cmd.append("--eval-only")

            if smode == "place_cnn":
                # grid_sampler_2d_backward_cuda has no deterministic CUDA kernel in PyTorch;
                # match Phase 3b PlaceCNN baseline by relaxing strict mode to warn_only=True.
                cli_args = cmd[3:]  # strip PY -m src.timing.unified_timing
                shim = (
                    "import sys, runpy, torch; "
                    "_orig = torch.use_deterministic_algorithms; "
                    "torch.use_deterministic_algorithms = lambda m, **kw: _orig(m, warn_only=True); "
                    f"sys.argv = ['src.timing.unified_timing'] + {cli_args!r}; "
                    "runpy.run_module('src.timing.unified_timing', run_name='__main__')"
                )
                cmd = [PY, "-c", shim]

            run_cmd(cmd, out_dir / "run.log", f"P0-4 N28 zero-riscy-a s{seed} {arm_name}")
            aggregate_island(seeds)

    aggregate_island(seeds)


def aggregate_island(seeds: list[int]):
    rows = []
    for seed in seeds:
        for arm_name, smode, _ in ARMS:
            tf = RUNS_DIR / f"s{seed}_{arm_name}/eval/place_test/timing_summary.json"
            if not tf.is_file():
                continue
            ts = json.loads(tf.read_text(encoding="utf-8"))
            ov = ts["scopes"]["overall"]
            pos = ts["scopes"]["positive_delay"]
            az = ts["scopes"]["all_zero"]
            lw = ts["scopes"]["long_wire"]
            hf = ts["scopes"]["high_fanout"]
            eq = ts.get("edge_q_raw") or {}
            rows.append({
                "seed": seed,
                "arm": arm_name,
                "spatial_mode": smode,
                "family": "zero-riscy-a",
                "mae_ps": ov["mae_ps"],
                "rmse_ps": ov["rmse_ps"],
                "r2": ov["r2"],
                "top1_pct": 100.0 * ov["top1_recall"],
                "pos_r2": pos["r2"],
                "lw_r2": lw["r2"],
                "hf_r2": hf["r2"],
                "az_mae_ps": az["mae_ps"],
                "raw_cov80_pct": 100.0 * eq["cov_80_all"] if eq.get("cov_80_all") is not None else None,
                "raw_width_ps": eq.get("width_ps_all"),
            })
    if rows:
        cp = OUT_ROOT / "n28_island_summary.csv"
        tmp = OUT_ROOT / "n28_island_summary.tmp.csv"
        with tmp.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        tmp.replace(cp)
        print(f"AGGREGATED P0-4 {len(rows)} rows -> {cp}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument("--vae-epochs", type=int, default=100)
    p.add_argument("--ldm-epochs", type=int, default=100)
    p.add_argument("--sup-epochs", type=int, default=40)
    p.add_argument("--timing-epochs", type=int, default=12)
    args = p.parse_args()

    prepare_island_data()
    train_island_vae(epochs=args.vae_epochs)
    train_island_ldm(epochs=args.ldm_epochs)
    train_island_supervised(epochs=args.sup_epochs)
    run_downstream_timing(seeds=args.seeds, epochs=args.timing_epochs)
    print("STEP3_P0_4_N28_ISLAND_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
