"""Phase 4 (§8.2): 256x256 Timing Risk Map (tile P95), Masked TimingVAE, Deterministic Baseline, and TimingControlNet LDM."""

import argparse
import csv
import json
import math
from pathlib import Path
import time

import numpy as np
from scipy.stats import spearmanr
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from ..n14.cong_vae.vae_model_congestion import CongestionVAE, kl_loss
from ..n14.ldm_control.diffusion import build_betas
from ..n14.ldm_control.models import LatentUNet, MultiScaleConditioner, sinusoidal_embedding
from .build_manifest import write_csv
from .layout_cache import load_cached_layout
from .routing_context import CONGESTION_DROP, congestion_input
from .runtime import read_manifest, setup, write_json


def _tile_p95_map(lay, frame_shape=(256, 256)):
    """Project valid route arc worst-channel delays onto sink GCell tiles and compute per-tile P95 (ns)."""
    mask = lay.label_mask.numpy()
    valid_arc = mask.any(1)
    y_ns = lay.labels_ns.numpy()
    # Worst across valid delay channels per arc
    y_masked = np.where(mask, y_ns, -np.inf)
    d_arc = y_masked.max(1)
    keep = valid_arc & np.isfinite(d_arc) & (d_arc >= 0)

    H, W = frame_shape
    xy_unit = np.clip(lay.graph.context_xy.numpy(), 0.0, 1.0 - 1e-7)
    dst = lay.edge_index[1].numpy()
    pts = xy_unit[dst[keep]]
    vals = d_arc[keep]

    ix = np.clip(np.floor(pts[:, 0] * H).astype(np.int64), 0, H - 1)
    iy = np.clip(np.floor(pts[:, 1] * W).astype(np.int64), 0, W - 1)
    flat = ix * W + iy

    order = np.lexsort((vals, flat))
    flat_s = flat[order]
    vals_s = vals[order]
    uniq, start_idx, counts = np.unique(flat_s, return_index=True, return_counts=True)

    pos = 0.95 * (counts - 1)
    lo = np.floor(pos).astype(np.int64)
    hi = np.ceil(pos).astype(np.int64)
    frac = (pos - lo).astype(np.float32)
    p95_vals = vals_s[start_idx + lo] * (1.0 - frac) + vals_s[start_idx + hi] * frac

    p95_flat = np.zeros(H * W, dtype=np.float32)
    cnt_flat = np.zeros(H * W, dtype=np.int32)
    p95_flat[uniq] = p95_vals
    cnt_flat[uniq] = counts.astype(np.int32)
    return p95_flat.reshape(H, W), cnt_flat.reshape(H, W)


def build_risk_maps(train_csv: Path, val_csv: Path, eval_csvs: list[Path],
                    layout_cache_dir: Path, out_dir: Path, seed: int = 42):
    out_dir.mkdir(parents=True, exist_ok=True)
    maps_dir = out_dir / "maps"
    maps_dir.mkdir(exist_ok=True)
    meta_path = out_dir / "risk_map_meta.json"
    tr_rows = [r for r in read_manifest(train_csv) if r["split"] == "train"]
    va_rows = [r for r in read_manifest(val_csv) if r["split"] == "val"]
    eval_rows = []
    for ec in eval_csvs:
        eval_rows.extend([r for r in read_manifest(ec) if r["split"] in ("val", "test")])

    # Deduplicate by sample_id
    all_rows = {}
    for split_tag, rows in [("train", tr_rows), ("val", va_rows), *[(Path(ec).stem, [r for r in read_manifest(ec) if r["split"] in ("val", "test")]) for ec in eval_csvs]]:
        for r in rows:
            sid = r["sample_id"]
            if sid not in all_rows:
                all_rows[sid] = (split_tag, r)

    # First pass over subset of train to fit log1p scale_ns & 99.5th cap
    norm_file = out_dir / "norm_stats.json"
    if not norm_file.is_file():
        rng = np.random.default_rng(seed)
        sample_tr = [tr_rows[i] for i in rng.choice(len(tr_rows), size=min(300, len(tr_rows)), replace=False)]
        pos_tiles = []
        for r in sample_tr:
            lay = load_cached_layout(r, "keep", "mask", "route", "route", layout_cache_dir)
            p95, cnt = _tile_p95_map(lay)
            vals = p95[(cnt > 0) & (p95 > 0)]
            if len(vals):
                pos_tiles.append(vals)
        cat = np.concatenate(pos_tiles)
        scale_ns = float(np.median(cat))
        z_cat = np.log1p(cat / scale_ns)
        z_max = float(np.percentile(z_cat, 99.5))
        norm = {"scale_ns": scale_ns, "z_max": z_max, "sample_train_layouts": len(sample_tr)}
        write_json(norm_file, norm)
    else:
        norm = json.loads(norm_file.read_text())

    scale_ns, z_max = norm["scale_ns"], norm["z_max"]
    manifest_rows = []
    done_cnt = 0
    for sid, (group_tag, r) in all_rows.items():
        mpath = maps_dir / f"{sid}.npz"
        if not mpath.is_file():
            lay = load_cached_layout(r, "keep", "mask", "route", "route", layout_cache_dir)
            p95, cnt = _tile_p95_map(lay)
            target = np.clip(np.log1p(p95 / scale_ns) / z_max, 0.0, 1.0).astype(np.float16)
            np.savez_compressed(mpath, target=target, mask=(cnt > 0), count=cnt)
            done_cnt += 1
            if done_cnt % 250 == 0:
                print(f"[BUILD RISK MAPS] newly exported {done_cnt}...", flush=True)
        manifest_rows.append({
            "sample_id": sid, "base_design": r["base_design"], "split": r["split"],
            "feature_path": r["routing_feature_path"], "map_path": str(mpath),
        })

    write_csv(out_dir / "risk_manifest.csv", manifest_rows[0].keys(), manifest_rows)
    write_json(meta_path, {"total_maps": len(manifest_rows), "norm": norm})
    print(f"RISK_MAPS_READY total={len(manifest_rows)} newly_built={done_cnt}", flush=True)
    return out_dir / "risk_manifest.csv", norm


class TimingRiskDataset(Dataset):
    def __init__(self, rows: list[dict], with_features: bool = False):
        self.rows = rows
        self.with_features = with_features
        self.keep = [i for i in range(11) if i not in CONGESTION_DROP["n14"]]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        r = self.rows[idx]
        with np.load(r["map_path"]) as z:
            tgt = z["target"].astype(np.float32)[None]
            msk = z["mask"].astype(np.float32)[None]
        if not self.with_features:
            return torch.from_numpy(tgt), torch.from_numpy(msk), r["sample_id"]
        feat = np.load(r["feature_path"], allow_pickle=False).astype(np.float32)
        if feat.shape[-1] < feat.shape[0]:
            feat = feat.transpose(2, 0, 1)
        feat = np.ascontiguousarray(feat[self.keep])
        return torch.from_numpy(feat), torch.from_numpy(tgt), torch.from_numpy(msk), r["sample_id"]


def masked_hotspot_l1(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor,
                      hotspot_thresh: float = 0.5, hotspot_weight: float = 3.0) -> torch.Tensor:
    """Weighted masked L1 ignoring sparse blank background tiles."""
    weight = mask * (1.0 + hotspot_weight * (target >= hotspot_thresh).float())
    num = (weight * (pred - target).abs()).sum()
    den = weight.sum().clamp_min(1.0)
    return num / den


def evaluate_risk_maps(preds: np.ndarray, targets: np.ndarray, masks: np.ndarray, norm: dict) -> dict:
    """Compute valid-tile MAE, Top-10%/Top-5% hotspot recall, and per-layout Spearman rho."""
    maes, maes_ps, rhos, rec10s, rec5s = [], [], [], [], []
    scale_ns, z_max = norm["scale_ns"], norm["z_max"]
    for p, t, m in zip(preds, targets, masks):
        bm = m[0] > 0.5
        if bm.sum() < 20:
            continue
        pv = p[0][bm]
        tv = t[0][bm]
        maes.append(float(np.abs(pv - tv).mean()))
        p_ps = scale_ns * np.expm1(np.clip(pv, 0, 1) * z_max) * 1000.0
        t_ps = scale_ns * np.expm1(np.clip(tv, 0, 1) * z_max) * 1000.0
        maes_ps.append(float(np.abs(p_ps - t_ps).mean()))
        if np.ptp(tv) > 0 and np.ptp(pv) > 0:
            rhos.append(float(spearmanr(pv, tv).statistic))
        for q, lst in ((0.90, rec10s), (0.95, rec5s)):
            k = max(1, int(math.ceil((1.0 - q) * len(tv))))
            t_top = set(np.argpartition(tv, len(tv) - k)[-k:].tolist())
            p_top = set(np.argpartition(pv, len(pv) - k)[-k:].tolist())
            lst.append(len(t_top & p_top) / k)
    return {
        "layouts": len(maes),
        "valid_tile_mae_norm": float(np.mean(maes)),
        "valid_tile_mae_ps": float(np.mean(maes_ps)),
        "spearman_mean": float(np.mean(rhos)) if rhos else None,
        "hotspot_top10_recall": float(np.mean(rec10s)),
        "hotspot_top5_recall": float(np.mean(rec5s)),
    }


def train_timing_vae(manifest_csv: Path, norm: dict, out_dir: Path, device: torch.device,
                     epochs: int = 40, batch_size: int = 32, seed: int = 42):
    vae_dir = out_dir / "timing_vae"
    vae_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = vae_dir / "vae_Timing_best.pt"
    stats_path = vae_dir / "latent_stats.json"

    rows = list(csv.DictReader(manifest_csv.open(encoding="utf-8")))
    tr_rows = [r for r in rows if r["split"] == "train"]
    va_rows = [r for r in rows if r["base_design"] == "Vortex-small"]

    model = CongestionVAE(C_label=1, latent_ch=8, base_ch=64, logvar_min=-2.0, logvar_max=2.0).to(device)
    if not ckpt_path.is_file():
        tr_dl = DataLoader(TimingRiskDataset(tr_rows, False), batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True)
        va_dl = DataLoader(TimingRiskDataset(va_rows, False), batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=3e-5)

        best_val = math.inf
        for ep in range(1, epochs + 1):
            t0 = time.monotonic()
            model.train()
            tr_rec = 0.0
            beta = 0.005 * min(1.0, ep / max(1, epochs // 2))
            for tgt, msk, _ in tr_dl:
                tgt, msk = tgt.to(device), msk.to(device)
                recon, mu, logvar, _ = model(tgt)
                rl = masked_hotspot_l1(recon, tgt, msk)
                kl = kl_loss(mu, logvar, -2.0, 2.0, 0.5)
                loss = rl + beta * kl
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                tr_rec += float(rl.detach()) * len(tgt)
            sched.step()

            model.eval()
            va_rec = 0.0
            with torch.no_grad():
                for tgt, msk, _ in va_dl:
                    tgt, msk = tgt.to(device), msk.to(device)
                    recon, _, _, _ = model(tgt)
                    va_rec += float(masked_hotspot_l1(recon, tgt, msk)) * len(tgt)
            va_avg = va_rec / len(va_rows)
            if va_avg < best_val:
                best_val = va_avg
                torch.save({
                    "model_type": "TimingVAE_v1", "task": "TimingRisk", "tech": "N14",
                    "C_label": 1, "latent_ch": 8, "base_ch": 64, "logvar_min": -2.0, "logvar_max": 2.0,
                    "net": model.state_dict(), "epoch": ep, "val_loss": va_avg,
                }, ckpt_path)
            if ep == 1 or ep % 5 == 0 or ep == epochs:
                print(f"[TimingVAE ep={ep:02d}/{epochs}] train_l1={tr_rec/len(tr_rows):.5f} val_l1={va_avg:.5f} ({time.monotonic()-t0:.1f}s)", flush=True)

    ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(ck["net"])
    model.eval()

    # Compute strictly-train latent stats & evaluate VAE reconstruction per family
    if not stats_path.is_file():
        tr_dl = DataLoader(TimingRiskDataset(tr_rows, False), batch_size=32, shuffle=False, num_workers=4)
        zs = []
        with torch.no_grad():
            for tgt, _, _ in tr_dl:
                zs.append(model.encode_to_z(tgt.to(device)).cpu())
        zcat = torch.cat(zs, dim=0)  # (N, 8, 64, 64)
        z_mean = zcat.mean(dim=(0, 2, 3)).tolist()
        z_std = zcat.std(dim=(0, 2, 3)).tolist()
        write_json(stats_path, {"z_mean": z_mean, "z_std": z_std, "min_ch_std": float(min(z_std)),
                                "mean_ch_std": float(np.mean(z_std)), "train_samples": len(tr_rows)})

    stats = json.loads(stats_path.read_text())
    eval_fams = ["Vortex-small", "Vortex-large", "nvdla-small", "nvdla-large", "openc910-1"]
    vae_eval = {}
    with torch.no_grad():
        for fam in eval_fams:
            frows = [r for r in rows if r["base_design"] == fam]
            dl = DataLoader(TimingRiskDataset(frows, False), batch_size=32, shuffle=False, num_workers=2)
            ps, ts, ms = [], [], []
            for tgt, msk, _ in dl:
                rec, _, _, _ = model(tgt.to(device))
                ps.append(rec.cpu().numpy())
                ts.append(tgt.numpy())
                ms.append(msk.numpy())
            vae_eval[fam] = evaluate_risk_maps(np.concatenate(ps), np.concatenate(ts), np.concatenate(ms), norm)
    write_json(vae_dir / "vae_eval_summary.json", {"latent_stats": stats, "families": vae_eval})
    print(f"[TimingVAE COMPLETE] latent min_std={stats['min_ch_std']:.4f} mean_std={stats['mean_ch_std']:.4f}", flush=True)
    return ckpt_path, stats_path


class DeterministicRiskUNet(nn.Module):
    """Direct 256x256 spatial CNN risk-map baseline (11 routing/placement channels -> 1 risk map)."""

    def __init__(self, in_ch: int = 11, base: int = 48):
        super().__init__()
        self.e1 = nn.Sequential(nn.Conv2d(in_ch, base, 3, padding=1), nn.GroupNorm(8, base), nn.SiLU(),
                                nn.Conv2d(base, base, 3, padding=1), nn.GroupNorm(8, base), nn.SiLU())
        self.d1 = nn.Conv2d(base, base * 2, 3, stride=2, padding=1)
        self.e2 = nn.Sequential(nn.GroupNorm(8, base * 2), nn.SiLU(), nn.Conv2d(base * 2, base * 2, 3, padding=1), nn.GroupNorm(8, base * 2), nn.SiLU())
        self.d2 = nn.Conv2d(base * 2, base * 4, 3, stride=2, padding=1)
        self.mid = nn.Sequential(nn.GroupNorm(8, base * 4), nn.SiLU(), nn.Conv2d(base * 4, base * 4, 3, padding=1), nn.GroupNorm(8, base * 4), nn.SiLU())
        self.u2 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
        self.dec2 = nn.Sequential(nn.Conv2d(base * 4, base * 2, 3, padding=1), nn.GroupNorm(8, base * 2), nn.SiLU())
        self.u1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.dec1 = nn.Sequential(nn.Conv2d(base * 2, base, 3, padding=1), nn.GroupNorm(8, base), nn.SiLU(), nn.Conv2d(base, 1, 1))

    def forward(self, x):
        h1 = self.e1(x)
        h2 = self.e2(self.d1(h1))
        hm = self.mid(self.d2(h2))
        y2 = self.dec2(torch.cat([self.u2(hm), h2], dim=1))
        y1 = self.dec1(torch.cat([self.u1(y2), h1], dim=1))
        return torch.sigmoid(y1)


def train_det_and_ldm(manifest_csv: Path, vae_ckpt: Path, stats_path: Path, norm: dict, out_dir: Path,
                      device: torch.device, det_epochs: int = 20, ldm_epochs: int = 35, seed: int = 42):
    rows = list(csv.DictReader(manifest_csv.open(encoding="utf-8")))
    tr_rows = [r for r in rows if r["split"] == "train"]
    va_rows = [r for r in rows if r["base_design"] == "Vortex-small"]
    eval_fams = ["Vortex-small", "Vortex-large", "nvdla-small", "nvdla-large", "openc910-1"]

    # 1. Deterministic UNet Baseline
    det_dir = out_dir / "det_baseline"
    det_dir.mkdir(parents=True, exist_ok=True)
    det_ckpt = det_dir / "det_best.pt"
    det_model = DeterministicRiskUNet(in_ch=11, base=48).to(device)
    if not det_ckpt.is_file():
        tr_dl = DataLoader(TimingRiskDataset(tr_rows, True), batch_size=16, shuffle=True, num_workers=4, pin_memory=True)
        va_dl = DataLoader(TimingRiskDataset(va_rows, True), batch_size=16, shuffle=False, num_workers=2, pin_memory=True)
        opt = torch.optim.AdamW(det_model.parameters(), lr=3e-4, weight_decay=1e-4)
        best = math.inf
        for ep in range(1, det_epochs + 1):
            t0 = time.monotonic()
            det_model.train()
            for feat, tgt, msk, _ in tr_dl:
                feat, tgt, msk = feat.to(device), tgt.to(device), msk.to(device)
                loss = masked_hotspot_l1(det_model(feat), tgt, msk)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            det_model.eval()
            va_l = 0.0
            with torch.no_grad():
                for feat, tgt, msk, _ in va_dl:
                    va_l += float(masked_hotspot_l1(det_model(feat.to(device)), tgt.to(device), msk.to(device))) * len(feat)
            va_avg = va_l / len(va_rows)
            if va_avg < best:
                best = va_avg
                torch.save({"net": det_model.state_dict(), "epoch": ep, "val_loss": va_avg}, det_ckpt)
            if ep == 1 or ep % 5 == 0 or ep == det_epochs:
                print(f"[DetRiskUNet ep={ep:02d}/{det_epochs}] val_l1={va_avg:.5f} ({time.monotonic()-t0:.1f}s)", flush=True)
    det_model.load_state_dict(torch.load(det_ckpt, map_location="cpu", weights_only=True)["net"])
    det_model.eval()

    det_eval = {}
    with torch.no_grad():
        for fam in eval_fams:
            frows = [r for r in rows if r["base_design"] == fam]
            dl = DataLoader(TimingRiskDataset(frows, True), batch_size=16, shuffle=False, num_workers=2)
            ps, ts, ms = [], [], []
            for feat, tgt, msk, _ in dl:
                ps.append(det_model(feat.to(device)).cpu().numpy())
                ts.append(tgt.numpy())
                ms.append(msk.numpy())
            det_eval[fam] = evaluate_risk_maps(np.concatenate(ps), np.concatenate(ts), np.concatenate(ms), norm)
    write_json(det_dir / "det_eval_summary.json", det_eval)

    # 2. Task=Timing ControlNet LDM
    ldm_dir = out_dir / "timing_ldm"
    ldm_dir.mkdir(parents=True, exist_ok=True)
    ldm_ckpt = ldm_dir / "ldm_Timing_control_best.pt"

    vae = CongestionVAE(C_label=1, latent_ch=8, base_ch=64, logvar_min=-2.0, logvar_max=2.0).to(device)
    vae.load_state_dict(torch.load(vae_ckpt, map_location="cpu", weights_only=True)["net"])
    vae.eval().requires_grad_(False)
    stats = json.loads(stats_path.read_text())
    z_mean = torch.tensor(stats["z_mean"], dtype=torch.float32, device=device).view(1, 8, 1, 1)
    z_std = torch.tensor(stats["z_std"], dtype=torch.float32, device=device).view(1, 8, 1, 1)

    net = LatentUNet(in_ch=8, out_ch=8, base=128, t_emb_dim=128, dropout=0.1).to(device)
    cond = MultiScaleConditioner(in_ch=11, base=128).to(device)

    betas = build_betas(1000, "cosine")
    alpha_bar = torch.tensor(np.cumprod(1.0 - betas), dtype=torch.float32, device=device)

    if not ldm_ckpt.is_file():
        tr_dl = DataLoader(TimingRiskDataset(tr_rows, True), batch_size=16, shuffle=True, num_workers=4, pin_memory=True)
        va_dl = DataLoader(TimingRiskDataset(va_rows, True), batch_size=16, shuffle=False, num_workers=2, pin_memory=True)
        opt = torch.optim.AdamW(list(net.parameters()) + list(cond.parameters()), lr=1e-4, weight_decay=1e-4)
        best = math.inf
        for ep in range(1, ldm_epochs + 1):
            t0 = time.monotonic()
            net.train(); cond.train()
            tr_l = 0.0
            for feat, tgt, _, _ in tr_dl:
                feat, tgt = feat.to(device), tgt.to(device)
                with torch.no_grad():
                    z0 = ((vae.encode_to_z(tgt) - z_mean) / z_std).clamp(-3.0, 3.0)
                t = torch.randint(0, 1000, (len(z0),), device=device)
                ab = alpha_bar[t].view(-1, 1, 1, 1)
                eps = torch.randn_like(z0)
                zt = ab.sqrt() * z0 + (1.0 - ab).sqrt() * eps
                v_target = ab.sqrt() * eps - (1.0 - ab).sqrt() * z0
                c_feats = cond(feat)
                t_emb = sinusoidal_embedding(t, 128)
                v_pred = net(zt, t_emb, *c_feats)
                loss = F.mse_loss(v_pred, v_target)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(list(net.parameters()) + list(cond.parameters()), 1.0)
                opt.step()
                tr_l += float(loss.detach()) * len(z0)

            net.eval(); cond.eval()
            va_l = 0.0
            with torch.no_grad():
                for feat, tgt, _, _ in va_dl:
                    feat, tgt = feat.to(device), tgt.to(device)
                    z0 = ((vae.encode_to_z(tgt) - z_mean) / z_std).clamp(-3.0, 3.0)
                    t = torch.full((len(z0),), 500, device=device, dtype=torch.long)
                    ab = alpha_bar[t].view(-1, 1, 1, 1)
                    eps = torch.randn_like(z0)
                    zt = ab.sqrt() * z0 + (1.0 - ab).sqrt() * eps
                    v_t = ab.sqrt() * eps - (1.0 - ab).sqrt() * z0
                    t_emb = sinusoidal_embedding(t, 128)
                    va_l += float(F.mse_loss(net(zt, t_emb, *cond(feat)), v_t)) * len(z0)
            va_avg = va_l / len(va_rows)
            if va_avg < best:
                best = va_avg
                torch.save({
                    "task": "TimingRisk", "tech": "N14", "latent_ch": 8, "base_channels": 128,
                    "net": net.state_dict(), "conditioner": cond.state_dict(),
                    "epoch": ep, "val_loss": va_avg, "z_clip": 3.0,
                }, ldm_ckpt)
            if ep == 1 or ep % 5 == 0 or ep == ldm_epochs:
                print(f"[TimingLDM ep={ep:02d}/{ldm_epochs}] train_mse={tr_l/len(tr_rows):.5f} val_mse_t500={va_avg:.5f} ({time.monotonic()-t0:.1f}s)", flush=True)

    ck = torch.load(ldm_ckpt, map_location="cpu", weights_only=True)
    net.load_state_dict(ck["net"]); cond.load_state_dict(ck["conditioner"])
    net.eval(); cond.eval()

    # DDIM 50-step sampling N=4 across all 5 evaluation families
    steps = np.linspace(999, 0, 50, dtype=int)
    ldm_eval = {}
    with torch.no_grad():
        for fam in eval_fams:
            frows = [r for r in rows if r["base_design"] == fam]
            dl = DataLoader(TimingRiskDataset(frows, True), batch_size=16, shuffle=False, num_workers=2)
            ps, ts, ms = [], [], []
            for feat, tgt, msk, _ in dl:
                feat = feat.to(device)
                c_feats = cond(feat)
                draws = []
                for k in range(4):
                    g = torch.Generator(device=device).manual_seed(seed + k * 1009)
                    z = torch.randn((len(feat), 8, 64, 64), generator=g, device=device)
                    for i_s, t_cur in enumerate(steps):
                        t_prev = steps[i_s + 1] if i_s + 1 < len(steps) else -1
                        t_vec = sinusoidal_embedding(torch.full((len(feat),), int(t_cur), device=device, dtype=torch.long), 128)
                        ab_cur = alpha_bar[t_cur]
                        v = net(z, t_vec, *c_feats)
                        x0 = (ab_cur.sqrt() * z - (1.0 - ab_cur).sqrt() * v).clamp(-3.0, 3.0)
                        eps = (1.0 - ab_cur).sqrt() * z + ab_cur.sqrt() * v
                        if t_prev >= 0:
                            ab_prev = alpha_bar[t_prev]
                            z = ab_prev.sqrt() * x0 + (1.0 - ab_prev).sqrt() * eps
                        else:
                            z = x0
                    rec = vae.decode_from_z(z * z_std + z_mean).clamp(0.0, 1.0)
                    draws.append(rec)
                mean_pred = torch.stack(draws, dim=0).mean(dim=0)
                ps.append(mean_pred.cpu().numpy())
                ts.append(tgt.numpy())
                ms.append(msk.numpy())
            ldm_eval[fam] = evaluate_risk_maps(np.concatenate(ps), np.concatenate(ts), np.concatenate(ms), norm)
    write_json(ldm_dir / "ldm_eval_summary.json", ldm_eval)

    # Combined comparison table
    comp_rows = []
    for fam in eval_fams:
        for mname, src_dict in [("DetRiskUNet", det_eval[fam]), ("TimingControlNet_DDIM50", ldm_eval[fam])]:
            comp_rows.append({"family": fam, "model": mname, **src_dict})
    write_csv(out_dir / "risk_map_comparison.csv", comp_rows[0].keys(), comp_rows)
    write_json(out_dir / "risk_map_comparison.json", {"det": det_eval, "ldm": ldm_eval})
    print("PHASE4_RISK_MAP_COMPLETE", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train-manifest", type=Path, required=True)
    p.add_argument("--val-manifest", type=Path, required=True)
    p.add_argument("--eval-manifest", type=Path, action="append", required=True)
    p.add_argument("--layout-cache-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--vae-epochs", type=int, default=40)
    p.add_argument("--det-epochs", type=int, default=20)
    p.add_argument("--ldm-epochs", type=int, default=35)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    device = setup(args.seed, args.device, warn_only=True)
    manifest_csv, norm = build_risk_maps(
        args.train_manifest, args.val_manifest, args.eval_manifest,
        args.layout_cache_dir, args.output_dir, args.seed,
    )
    vae_ckpt, stats_path = train_timing_vae(manifest_csv, norm, args.output_dir, device, epochs=args.vae_epochs, seed=args.seed)
    train_det_and_ldm(manifest_csv, vae_ckpt, stats_path, norm, args.output_dir, device,
                      det_epochs=args.det_epochs, ldm_epochs=args.ldm_epochs, seed=args.seed)


if __name__ == "__main__":
    main()
