"""Milestone 3: External Literature GNN Baselines (CircuitNet 2.0 GNN, TimingGCN, PreRoutGNN) & +CLDRoute Orthogonal Wrapper."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import gc
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from .ablation_models import PlacementSpatialEncoder, clamp_graph_fanout
from .dataset import ARC_FEATURES, CHANNELS, NODE_FEATURES, TargetTransform
from .evaluate import Metrics, report_scopes
from .hetero_dag_model import (
    CELL_ATTR_DIM,
    NODE_PHYS_DIM,
    NUM_TERM_TYPES,
    WAVE_BINS,
    HeteroTopology,
    _edge_mlp_chunked,
    _node_scale,
    load_or_build_topology,
    scatter_mean_max_attn,
)
from .layout_cache import load_cached_layout
from .model import scale_arcs
from .runtime import read_manifest, setup, write_json
from .unified_timing import (
    SpatialCrossAttnFusion,
    UnifiedContextManager,
    compute_net_bbox,
    sample_arc_spatial_tokens,
)


def scatter_mean_max_sum(
    src: torch.Tensor,
    dst: torch.Tensor,
    msg: torch.Tensor,
    num_nodes: int,
) -> torch.Tensor:
    """TimingGCN-style multi-aggregator [mean, max, log1p_sum] over destination pins."""
    dim = msg.shape[-1]
    if len(src) == 0:
        return msg.new_zeros((num_nodes, 3 * dim))
    sum_buf = msg.new_zeros((num_nodes, dim))
    sum_buf.index_add_(0, dst, msg)
    cnt = msg.new_zeros((num_nodes, 1))
    cnt.index_add_(0, dst, msg.new_ones((len(dst), 1)))
    mean_agg = sum_buf / cnt.clamp_min(1.0)
    max_buf = msg.new_zeros((num_nodes, dim))
    max_buf.scatter_reduce_(0, dst.unsqueeze(-1).expand(-1, dim), msg, reduce="amax", include_self=False)
    sum_scaled = torch.sign(sum_buf) * torch.log1p(sum_buf.abs())
    return torch.cat((mean_agg, max_buf, sum_scaled), dim=-1)


class CircuitNet2GNNBackbone(nn.Module):
    """CircuitNet 2.0 (ICLR 2024) standard bidirectional Net-GraphSAGE backbone (no cell_edge, no wave)."""

    def __init__(self, width: int = 64, layers: int = 2, max_fanout: float | None = 324.0, geom_bounds: dict | None = None):
        super().__init__()
        self.max_fanout = float(max_fanout) if max_fanout is not None else None
        self.geom_bounds = geom_bounds
        self.node_in = nn.Sequential(nn.Linear(len(NODE_FEATURES), width), nn.LayerNorm(width), nn.ReLU())
        self.fwd_convs = nn.ModuleList([nn.Linear(2 * width + len(ARC_FEATURES), width) for _ in range(layers)])
        self.rev_convs = nn.ModuleList([nn.Linear(2 * width + len(ARC_FEATURES), width) for _ in range(layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(width) for _ in range(layers)])
        self.upd = nn.ModuleList([nn.Linear(3 * width, width) for _ in range(layers)])

    def encode(self, nodes: torch.Tensor, edge_index: torch.Tensor, arcs: torch.Tensor, topo: HeteroTopology | None = None) -> torch.Tensor:
        nc, ac = clamp_graph_fanout(nodes, arcs, self.max_fanout, self.geom_bounds)
        h = self.node_in(_node_scale(nc))
        src, dst = edge_index
        na = scale_arcs(ac)
        n_nodes = h.shape[0]
        use_ckpt = self.training and torch.is_grad_enabled()

        def _layer(li, h_in):
            mf = F.relu(_edge_mlp_chunked(self.fwd_convs[li], h_in, h_in, na, src, dst))
            agg_f = scatter_mean_max_attn(src, dst, mf, mf.new_zeros(len(src)), n_nodes, with_attn=False)[:, : self.upd[li].out_features]
            del mf
            mr = F.relu(_edge_mlp_chunked(self.rev_convs[li], h_in, h_in, na, dst, src))
            agg_r = scatter_mean_max_attn(dst, src, mr, mr.new_zeros(len(dst)), n_nodes, with_attn=False)[:, : self.upd[li].out_features]
            del mr
            return self.norms[li](h_in + F.relu(self.upd[li](torch.cat((h_in, agg_f, agg_r), dim=-1))))

        for li in range(len(self.upd)):
            h = grad_checkpoint(_layer, li, h, use_reentrant=False) if use_ckpt else _layer(li, h)
        return h


class TimingGCNBlock(nn.Module):
    """TimingGCN (DAC 2022) heterogeneous Net+Cell message block using [mean, max, logsum]."""

    def __init__(self, width: int):
        super().__init__()
        self.net_fwd = nn.Sequential(nn.Linear(2 * width + len(ARC_FEATURES), width), nn.LeakyReLU(0.1))
        self.net_rev = nn.Sequential(nn.Linear(2 * width + len(ARC_FEATURES), width), nn.LeakyReLU(0.1))
        self.cell_fwd = nn.Sequential(nn.Linear(2 * width + CELL_ATTR_DIM, width), nn.LeakyReLU(0.1))
        self.cell_rev = nn.Sequential(nn.Linear(2 * width + CELL_ATTR_DIM, width), nn.LeakyReLU(0.1))
        self.proj = nn.Linear(width + 12 * width, width)
        self.norm = nn.LayerNorm(width)

    def _dir_proj(self, mlp, s_idx, d_idx, e_attr, h, w_slice):
        if len(s_idx) == 0:
            return h.new_zeros((h.shape[0], w_slice.shape[0]))
        m = _edge_mlp_chunked(mlp, h, h, e_attr, s_idx, d_idx)
        agg = scatter_mean_max_sum(s_idx, d_idx, m, h.shape[0])
        del m
        return F.linear(agg, w_slice)

    def forward(self, h, ns, nd, na, cs, cd, ca):
        d = h.shape[1]
        W = self.proj.weight
        acc = F.linear(h, W[:, :d], self.proj.bias)
        sub_ckpt = self.training and torch.is_grad_enabled() and h.shape[0] > 1_200_000
        dirs = (
            (self.net_fwd, ns, nd, na, W[:, d : 4 * d]),
            (self.net_rev, nd, ns, na, W[:, 4 * d : 7 * d]),
            (self.cell_fwd, cs, cd, ca, W[:, 7 * d : 10 * d]),
            (self.cell_rev, cd, cs, ca, W[:, 10 * d : 13 * d]),
        )
        for mlp, s_idx, d_idx, e_attr, w_sl in dirs:
            if sub_ckpt:
                acc = acc + grad_checkpoint(self._dir_proj, mlp, s_idx, d_idx, e_attr, h, w_sl, use_reentrant=False)
            else:
                acc = acc + self._dir_proj(mlp, s_idx, d_idx, e_attr, h, w_sl)
        return self.norm(h + acc)


class TimingGCNWaveSweep(nn.Module):
    """TimingGCN STA-inspired forward AT / backward RAT level propagation."""

    def __init__(self, width: int, reverse: bool = False):
        super().__init__()
        self.reverse = reverse
        self.net_m = nn.Sequential(nn.Linear(2 * width + len(ARC_FEATURES), width), nn.LeakyReLU(0.1))
        self.cell_m = nn.Sequential(nn.Linear(2 * width + CELL_ATTR_DIM, width), nn.LeakyReLU(0.1))
        self.upd = nn.Sequential(nn.Linear(width + 6 * width, width), nn.LeakyReLU(0.1), nn.Linear(width, width))
        self.norm = nn.LayerNorm(width)

    def _run_bin(self, h, target_idx, lo, hi, nd_w, cd_w, ns, nd, na, cs, cd, ca):
        dim = h.shape[1]
        lmap = h.new_full((h.shape[0],), -1, dtype=torch.long)
        lmap[target_idx] = torch.arange(len(target_idx), device=h.device)
        emn = (nd_w >= lo) & (nd_w <= hi)
        if emn.any():
            mn = self.net_m(torch.cat((h[ns[emn]], h[target_idx[lmap[nd[emn]]]], na[emn]), dim=-1))
            an = scatter_mean_max_sum(ns[emn], lmap[nd[emn]], mn, len(target_idx))
        else:
            an = h.new_zeros((len(target_idx), 3 * dim))
        if len(cs):
            emc = (cd_w >= lo) & (cd_w <= hi)
            if emc.any():
                mc = self.cell_m(torch.cat((h[cs[emc]], h[target_idx[lmap[cd[emc]]]], ca[emc]), dim=-1))
                ac = scatter_mean_max_sum(cs[emc], lmap[cd[emc]], mc, len(target_idx))
            else:
                ac = h.new_zeros((len(target_idx), 3 * dim))
        else:
            ac = h.new_zeros((len(target_idx), 3 * dim))
        h_sub = h[target_idx]
        return self.norm(h_sub + self.upd(torch.cat((h_sub, an, ac), dim=-1)))

    def forward(self, h, node_wave, ns, nd, na, cs, cd, ca):
        if self.reverse:
            ns, nd, cs, cd, bins = nd, ns, cd, cs, tuple(reversed(WAVE_BINS))
        else:
            bins = WAVE_BINS
        nd_w = node_wave[nd]
        cd_w = node_wave[cd] if len(cd) else None
        large_ckpt = torch.is_grad_enabled() and h.shape[0] > 1_200_000
        for lo, hi in bins:
            bm = (node_wave >= lo) & (node_wave <= hi)
            if not bm.any():
                continue
            tidx = bm.nonzero(as_tuple=False).squeeze(-1)
            if large_ckpt:
                h_upd = grad_checkpoint(self._run_bin, h, tidx, lo, hi, nd_w, cd_w, ns, nd, na, cs, cd, ca, use_reentrant=False)
            else:
                h_upd = self._run_bin(h, tidx, lo, hi, nd_w, cd_w, ns, nd, na, cs, cd, ca)
            h = h.index_copy(0, tidx, h_upd) if torch.is_grad_enabled() else h.index_copy_(0, tidx, h_upd)
        return h


class TimingGCNBackbone(nn.Module):
    """TimingGCN / TimingPredict (Guo et al., DAC 2022) pure-graph heterogeneous topological timing GNN."""

    def __init__(self, width: int = 64, layers: int = 2, max_fanout: float | None = 324.0, geom_bounds: dict | None = None):
        super().__init__()
        self.max_fanout = float(max_fanout) if max_fanout is not None else None
        self.geom_bounds = geom_bounds
        self.term_emb = nn.Embedding(NUM_TERM_TYPES, 12)
        self.node_in = nn.Sequential(nn.Linear(len(NODE_FEATURES) + 12, width), nn.LayerNorm(width), nn.LeakyReLU(0.1))
        self.blocks = nn.ModuleList([TimingGCNBlock(width) for _ in range(layers)])
        self.fwd = TimingGCNWaveSweep(width, reverse=False)
        self.rev = TimingGCNWaveSweep(width, reverse=True)

    def encode(self, nodes: torch.Tensor, edge_index: torch.Tensor, arcs: torch.Tensor, topo: HeteroTopology) -> torch.Tensor:
        nc, ac = clamp_graph_fanout(nodes, arcs, self.max_fanout, self.geom_bounds)
        h = self.node_in(torch.cat((_node_scale(nc), self.term_emb(topo.term_id)), dim=-1))
        ns, nd = edge_index
        na = scale_arcs(ac)
        cs, cd = topo.cell_edge_index
        ca = topo.cell_edge_attr
        use_ckpt = self.training and torch.is_grad_enabled()
        blk_ckpt = use_ckpt and h.shape[0] <= 1_200_000
        for blk in self.blocks:
            h = grad_checkpoint(blk, h, ns, nd, na, cs, cd, ca, use_reentrant=False) if blk_ckpt else blk(h, ns, nd, na, cs, cd, ca)
        if blk_ckpt:
            h = grad_checkpoint(self.fwd, h, topo.node_wave, ns, nd, na, cs, cd, ca, use_reentrant=False)
            h = grad_checkpoint(self.rev, h, topo.node_wave, ns, nd, na, cs, cd, ca, use_reentrant=False)
        else:
            h = self.fwd(h, topo.node_wave, ns, nd, na, cs, cd, ca)
            h = self.rev(h, topo.node_wave, ns, nd, na, cs, cd, ca)
        return h


class PreRoutGNNBackbone(nn.Module):
    """PreRoutGNN (AAAI 2024 core structure): topological PE + global graph context + multi-scale gated hetero MP."""

    def __init__(self, width: int = 64, layers: int = 3, max_fanout: float | None = 324.0, geom_bounds: dict | None = None):
        super().__init__()
        self.max_fanout = float(max_fanout) if max_fanout is not None else None
        self.geom_bounds = geom_bounds
        self.term_emb = nn.Embedding(NUM_TERM_TYPES, 12)
        # Positional topo encoding: normalized wave, pin phys + term emb
        in_dim = len(NODE_FEATURES) + NODE_PHYS_DIM + 1 + 12
        self.node_in = nn.Sequential(nn.Linear(in_dim, width), nn.LayerNorm(width), nn.SiLU())
        self.global_proj = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))
        self.blocks = nn.ModuleList([TimingGCNBlock(width) for _ in range(layers)])
        self.out_proj = nn.Sequential(nn.Linear(2 * width, width), nn.LayerNorm(width), nn.SiLU())

    def encode(self, nodes: torch.Tensor, edge_index: torch.Tensor, arcs: torch.Tensor, topo: HeteroTopology) -> torch.Tensor:
        nc, ac = clamp_graph_fanout(nodes, arcs, self.max_fanout, self.geom_bounds)
        wave_norm = (topo.node_wave.float() / 20.0).unsqueeze(-1)
        phys = topo.node_phys.clone()
        if self.max_fanout is not None:
            phys[:, 5] = phys[:, 5].clamp(max=8.5)
        h0 = self.node_in(torch.cat((_node_scale(nc), phys, wave_norm, self.term_emb(topo.term_id)), dim=-1))
        g_ctx = self.global_proj(h0.mean(dim=0, keepdim=True))
        h = h0 + g_ctx
        ns, nd = edge_index
        na = scale_arcs(ac)
        cs, cd = topo.cell_edge_index
        ca = topo.cell_edge_attr
        use_ckpt = self.training and torch.is_grad_enabled()
        blk_ckpt = use_ckpt and h.shape[0] <= 1_200_000
        for blk in self.blocks:
            h = grad_checkpoint(blk, h, ns, nd, na, cs, cd, ca, use_reentrant=False) if blk_ckpt else blk(h, ns, nd, na, cs, cd, ca)
        return self.out_proj(torch.cat((h0, h), dim=-1))


class BaselineTimingWrapper(nn.Module):
    """Wraps {circuitnet_gnn, timing_gcn, prerout_gnn} with optional CLDRoute SpatialCrossAttnFusion."""

    def __init__(
        self,
        arch: str,
        width: int,
        scale_channels: dict[str, int],
        max_fanout: float | None,
        geom_bounds: dict | None,
        place_cnn_ch: int | None = None,
    ):
        super().__init__()
        self.arch = arch
        self.max_fanout = float(max_fanout) if max_fanout is not None else None
        self.geom_bounds = geom_bounds
        self.place_cnn = PlacementSpatialEncoder(place_cnn_ch, out_ch=128) if place_cnn_ch else None

        if arch == "circuitnet_gnn":
            self.backbone = CircuitNet2GNNBackbone(width=width, layers=2, max_fanout=max_fanout, geom_bounds=geom_bounds)
        elif arch == "timing_gcn":
            self.backbone = TimingGCNBackbone(width=width, layers=2, max_fanout=max_fanout, geom_bounds=geom_bounds)
        elif arch == "prerout_gnn":
            self.backbone = PreRoutGNNBackbone(width=width, layers=3, max_fanout=max_fanout, geom_bounds=geom_bounds)
        else:
            raise ValueError(f"Unknown arch={arch!r}")

        self.spatial = SpatialCrossAttnFusion(width, scale_channels, attn_dim=48)
        head_in = 2 * width + len(ARC_FEATURES) + self.spatial.out_dim
        self.head = nn.Sequential(
            nn.Linear(head_in, width * 2),
            nn.SiLU(),
            nn.Linear(width * 2, width),
            nn.SiLU(),
            nn.Linear(width, len(CHANNELS)),
        )

    def encode(self, nodes, edge_index, arcs, topo):
        return self.backbone.encode(nodes, edge_index, arcs, topo)

    def decode(self, states, edge_index, arcs, tokens):
        _, ac = clamp_graph_fanout(states.new_zeros((1, len(NODE_FEATURES))), arcs, self.max_fanout, self.geom_bounds)
        s_arcs = scale_arcs(ac)
        hu, hv = states[edge_index[0]], states[edge_index[1]]
        parts = [hu, hv, s_arcs]
        ctx = self.spatial(hu, hv, s_arcs, tokens)
        if ctx is not None:
            parts.append(ctx)
        return self.head(torch.cat(parts, dim=-1))


def fit_baseline_meta(rows: list[dict], args) -> dict:
    max_fanout = 0
    max_dx = max_dy = max_manh = max_euc = max_hpwl = 0.0
    dists, fos, pos_vals = [], [], []
    rng = np.random.default_rng(args.seed + 7919)

    for row in rows:
        lay = load_cached_layout(row, "keep", "mask", "route", "route", args.layout_cache_dir)
        mask = lay.label_mask.numpy()
        arcs = lay.arc_features.numpy()
        vr = mask.any(1)
        if not vr.any():
            continue
        max_fanout = max(max_fanout, int(arcs[:, 6].max()))
        max_dx = max(max_dx, float(arcs[:, 2].max()))
        max_dy = max(max_dy, float(arcs[:, 3].max()))
        max_manh = max(max_manh, float(arcs[:, 4].max()))
        max_euc = max(max_euc, float(arcs[:, 5].max()))
        max_hpwl = max(max_hpwl, float(arcs[:, 8].max()))
        da, fa = arcs[vr, 4].astype(np.float32), arcs[vr, 6].astype(np.float32)
        if len(rows) > 300 and len(da) > 2000:
            pick = rng.choice(len(da), size=2000, replace=False)
            da, fa = da[pick], fa[pick]
        dists.append(da)
        fos.append(fa)
        y = lay.labels_ns.numpy()[mask]
        ypos = y[y > 0]
        if len(rows) > 300 and len(ypos) > 3000:
            ypos = ypos[rng.choice(len(ypos), size=3000, replace=False)]
        if len(ypos):
            pos_vals.append(ypos.astype(np.float32))

    scale_ns = max(float(np.median(np.concatenate(pos_vals))), 1e-4)
    return {
        "max_fanout": int(max_fanout),
        "geom_bounds": {
            "max_abs_dx": max_dx, "max_abs_dy": max_dy,
            "max_manhattan_um": max_manh, "max_euclidean_um": max_euc, "max_hpwl_um": max_hpwl,
        },
        "thresholds": {
            "quantile": 0.95,
            "long_wire_um": float(np.quantile(np.concatenate(dists), 0.95)),
            "high_fanout": float(np.quantile(np.concatenate(fos), 0.95)),
        },
        "scale_ns": scale_ns,
    }


def run_layout_baseline(model, batch, topo, transform: TargetTransform, smaps, frame, args, optimizer=None):
    cnt = int(batch.mask.sum())
    if cnt == 0:
        return 0.0, 0
    training = optimizer is not None
    if training:
        optimizer.zero_grad(set_to_none=True)

    net_bbox = compute_net_bbox(batch.context_xy, batch.edge_index) if smaps else None
    inv_norm = 1.0 / float(cnt)
    tot_loss = 0.0
    with torch.set_grad_enabled(training):
        states = model.encode(batch.nodes, batch.edge_index, batch.arcs, topo)
        enc_grad = training and states.requires_grad
        d_states = states.detach().requires_grad_() if enc_grad else states
        live_maps = {k: v for k, v in smaps.items() if v.requires_grad} if (training and smaps) else {}
        maps_use = {**smaps, **{k: v.detach().requires_grad_() for k, v in live_maps.items()}} if live_maps else smaps

        for s in range(0, len(batch.arcs), args.batch_edges):
            sec = slice(s, s + args.batch_edges)
            m = batch.mask[sec]
            if not m.any():
                continue
            es = batch.edge_index[:, sec]
            toks = (
                sample_arc_spatial_tokens(
                    maps_use, frame, batch.context_xy[es[0]], batch.context_xy[es[1]],
                    net_bbox[es[0]], requires_grad=bool(live_maps),
                )
                if maps_use else {}
            )
            pred_z = model.decode(d_states, es, batch.arcs[sec], toks)
            tgt_z = transform.forward(batch.labels[sec][m])
            loss_c = F.smooth_l1_loss(pred_z[m], tgt_z, reduction="sum", beta=0.5) * inv_norm
            if training:
                loss_c.backward()
            tot_loss += float(loss_c.detach().item())

        if training:
            roots, grads = [], []
            if enc_grad and d_states.grad is not None:
                roots.append(states)
                grads.append(d_states.grad)
            for k, lf in live_maps.items():
                if lf.grad is not None:
                    roots.append(live_maps[k])
                    grads.append(lf.grad)
            if roots:
                torch.autograd.backward(roots, grads)
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
    return tot_loss, cnt


@torch.inference_mode()
def evaluate_baseline(model, rows, meta, ctx_mgr, args, device, out_dir: Path | None = None):
    model.eval()
    transform = TargetTransform("log1p", float(meta["scale_ns"]))
    thresholds = meta["thresholds"]
    scope_metrics = {}

    # Track CircuitNet-2.0 style log-space R2 on log1p(y / scale_ns) and log1p(1000 * y) (ps)
    log_sq = 0.0
    log_sum = 0.0
    log_sq_sum = 0.0
    log_n = 0

    for row in rows:
        lay = load_cached_layout(row, "keep", "mask", "route", "route", args.layout_cache_dir)
        topo = load_or_build_topology(row, lay, args.topo_cache_dir, stage="route")
        batch = lay.batch(np.arange(len(lay.labels_ns)), device, with_context=(ctx_mgr.spatial_mode != "none"))
        td = topo.to(device)
        smaps = ctx_mgr.prepare(row, place_cnn=model.place_cnn, training=False)
        net_bbox = compute_net_bbox(batch.context_xy, batch.edge_index) if smaps else None
        states = model.encode(batch.nodes, batch.edge_index, batch.arcs, td)

        parts = []
        for s in range(0, len(batch.arcs), args.batch_edges):
            sec = slice(s, s + args.batch_edges)
            es = batch.edge_index[:, sec]
            toks = (
                sample_arc_spatial_tokens(
                    smaps, lay.context_frame, batch.context_xy[es[0]], batch.context_xy[es[1]],
                    net_bbox[es[0]], requires_grad=False,
                )
                if smaps else {}
            )
            parts.append(model.decode(states, es, batch.arcs[sec], toks).cpu().numpy())
        pz = np.concatenate(parts, axis=0)
        pred_ns = np.clip(transform.scale_ns * np.expm1(np.clip(pz, -8.0, 12.0)), 0.0, None)
        truth = lay.labels_ns.numpy()
        mask = lay.label_mask.numpy()
        arcs = lay.arc_features.numpy()

        y_log = np.log1p(np.clip(truth[mask], 0.0, None) / transform.scale_ns)
        p_log = np.log1p(pred_ns[mask] / transform.scale_ns)
        err_l = p_log - y_log
        log_sq += float(err_l @ err_l)
        log_sum += float(y_log.sum())
        log_sq_sum += float(y_log @ y_log)
        log_n += len(y_log)

        arc_ids = np.arange(len(arcs), dtype=np.int64)
        for sname, r_sel, c_sel in report_scopes(arcs, thresholds, truth, mask):
            if sname not in scope_metrics:
                scope_metrics[sname] = Metrics()
            scope_metrics[sname].add(truth[r_sel, c_sel], pred_ns[r_sel, c_sel], mask[r_sel, c_sel], arc_ids[r_sel])
        is_large = len(arcs) > 500_000
        del lay, topo, batch, td, smaps, pz, pred_ns
        if is_large:
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

    log_var = log_sq_sum - (log_sum ** 2) / max(log_n, 1)
    summary = {
        "scopes": {k: v.values() for k, v in scope_metrics.items()},
        "log1p_r2": 1.0 - log_sq / log_var if log_n > 1 and log_var > 0 else None,
    }
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        write_json(out_dir / "timing_summary.json", summary)
    return summary


def build_8020_split(out_dir: Path, seed: int = 42):
    """Build deterministic stratified 80/20 CircuitNet-2.0 style split across ALL N14 families (using verified cached cohort)."""
    root = Path("/home/yxwang1/AIPnR/CLDRoute")
    sources = [
        root / "reproduction/timing/phase3_multifamily/train_manifest.csv",
        root / "reproduction/timing/phase3_full5080/manifests/Vortex-small.csv",
        root / "reproduction/timing/phase3_full5080/manifests/Vortex-large.csv",
        root / "reproduction/timing/phase3_full5080/manifests/nvdla-small.csv",
        root / "reproduction/timing/phase3_full5080/manifests/nvdla-large.csv",
        root / "reproduction/timing/phase3_full5080/manifests/openc910-1.csv",
    ]
    by_fam = defaultdict(dict)
    fieldnames = None
    for sp in sources:
        with sp.open(newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            if fieldnames is None:
                fieldnames = list(reader.fieldnames)
            for row in reader:
                by_fam[row["base_design"]][row["sample_id"]] = row

    rng = random.Random(seed)
    tr_rows, va_rows, te_rows = [], [], []
    for fam in sorted(by_fam):
        items = list(by_fam[fam].values())
        rng.shuffle(items)
        n = len(items)
        n_test = max(1, round(n * 0.20))
        n_val = max(1, round((n - n_test) * 0.12))
        te_sub = items[:n_test]
        va_sub = items[n_test : n_test + n_val]
        tr_sub = items[n_test + n_val :]
        for r in tr_sub:
            r2 = dict(r); r2["split"] = "train"; tr_rows.append(r2)
        for r in va_sub:
            r2 = dict(r); r2["split"] = "val"; va_rows.append(r2)
        for r in te_sub:
            r2 = dict(r); r2["split"] = "test"; te_rows.append(r2)

    out_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train_8020.csv", tr_rows), ("val_8020.csv", va_rows), ("test_8020.csv", te_rows)):
        with (out_dir / name).open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(rows)
    print(f"Built 80/20 split in {out_dir}: train={len(tr_rows)}, val={len(va_rows)}, test={len(te_rows)}", flush=True)


def main():
    p = argparse.ArgumentParser(description="External Literature GNN Baselines + Orthogonal CLDRoute Plugin")
    p.add_argument("--build-8020-split", type=Path)
    p.add_argument("--arch", choices=("circuitnet_gnn", "timing_gcn", "prerout_gnn"), default="timing_gcn")
    p.add_argument("--spatial-mode", choices=("none", "cond_full", "cond_gen", "cond_nogr_mask", "place_cnn"), default="none")
    p.add_argument("--manifest", type=Path, action="append", default=[])
    p.add_argument("--eval-manifest", type=Path, action="append", default=[])
    p.add_argument("--output-dir", type=Path)
    p.add_argument("--context-checkpoint", type=Path)
    p.add_argument("--layout-cache-dir", type=Path)
    p.add_argument("--context-cache-dir", type=Path)
    p.add_argument("--gen-cache-dir", type=Path)
    p.add_argument("--topo-cache-dir", type=Path)
    p.add_argument("--cache-context-in-memory", action="store_true")
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch-edges", type=int, default=32768)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    if args.build_8020_split is not None:
        build_8020_split(args.build_8020_split, seed=args.seed)
        return

    device = setup(args.seed, "cuda:0" if torch.cuda.is_available() else "cpu")
    tr_rows, va_rows = [], []
    for mp in args.manifest:
        all_r = read_manifest(mp)
        tr_r = [r for r in all_r if r.get("split", "").startswith("train")]
        va_r = [r for r in all_r if r.get("split", "").startswith("val")]
        if tr_r or va_r:
            tr_rows.extend(tr_r)
            va_rows.extend(va_r)
        elif "val" in mp.name:
            va_rows.extend(all_r)
        else:
            tr_rows.extend(all_r)

    meta = fit_baseline_meta(tr_rows, args)
    node = tr_rows[0]["node"].lower()
    ctx_mgr = UnifiedContextManager(
        args.spatial_mode, node, args.context_checkpoint, args.context_cache_dir,
        args.gen_cache_dir, None, device, keep_in_memory=args.cache_context_in_memory,
    )
    place_cnn_ch = (7 if node == "n14" else 6) if args.spatial_mode == "place_cnn" else None
    model = BaselineTimingWrapper(
        args.arch, args.width, ctx_mgr.scale_channels, meta["max_fanout"], meta["geom_bounds"], place_cnn_ch,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.epochs, 1), eta_min=args.lr * 0.05)
    transform = TargetTransform("log1p", float(meta["scale_ns"]))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir / "meta.json", meta)
    best_score = -1e9
    best_path = args.output_dir / "checkpoint_best.pt"
    history = []

    for ep in range(1, args.epochs + 1):
        t0 = time.monotonic()
        model.train()
        order = list(tr_rows)
        random.Random(args.seed + ep * 31).shuffle(order)
        ep_loss = 0.0
        for row in order:
            lay = load_cached_layout(row, "keep", "mask", "route", "route", args.layout_cache_dir)
            topo = load_or_build_topology(row, lay, args.topo_cache_dir, stage="route")
            batch = lay.batch(np.arange(len(lay.labels_ns)), device, with_context=(ctx_mgr.spatial_mode != "none"))
            td = topo.to(device)
            smaps = ctx_mgr.prepare(row, place_cnn=model.place_cnn, training=True)
            lv, _ = run_layout_baseline(model, batch, td, transform, smaps, lay.context_frame, args, opt)
            ep_loss += lv
            is_large = len(lay.labels_ns) > 500_000
            del lay, topo, batch, td, smaps
            if is_large:
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
        sched.step()

        va_sum = evaluate_baseline(model, va_rows, meta, ctx_mgr, args, device, out_dir=None)
        ov = va_sum["scopes"]["overall"]
        az = va_sum["scopes"].get("all_zero") or {"mae_ps": 0.0}
        vr2 = float(ov["r2"] or -1.0)
        vtop = float(ov["top1_recall"] or 0.0)
        vaz = float(az["mae_ps"] or 0.0)
        score = vr2 + 0.25 * vtop - 0.10 * max(vaz - 0.5, 0.0)
        is_best = score > best_score
        if is_best:
            best_score = score
            torch.save({"model": model.state_dict(), "meta": meta, "epoch": ep}, best_path)
        rec = {
            "epoch": ep, "train_loss": ep_loss / max(len(order), 1),
            "val_mae_ps": ov["mae_ps"], "val_r2": vr2, "val_log1p_r2": va_sum["log1p_r2"],
            "val_top1": vtop, "val_az_ps": vaz, "score": score, "is_best": is_best,
            "sec": round(time.monotonic() - t0, 2),
        }
        history.append(rec)
        print(
            f"[{args.arch}/{args.spatial_mode} E{ep:02d}] MAE={rec['val_mae_ps']:.3f}ps "
            f"R2={vr2:.4f} logR2={va_sum['log1p_r2']:.4f} Top1={100*vtop:.2f}% AZ={vaz:.3f}ps "
            f"({rec['sec']:.1f}s){' *' if is_best else ''}",
            flush=True,
        )

    write_json(args.output_dir / "train_history.json", history)
    if args.eval_manifest:
        ckpt = torch.load(best_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        for mp in args.eval_manifest:
            erows = read_manifest(mp)
            esum = evaluate_baseline(model, erows, meta, ctx_mgr, args, device, out_dir=args.output_dir / "eval" / mp.stem)
            ov = esum["scopes"]["overall"]
            az = esum["scopes"].get("all_zero") or {"mae_ps": None}
            print(
                f"[EVAL {args.arch}/{args.spatial_mode} {mp.stem}] MAE={ov['mae_ps']:.3f}ps "
                f"R2={ov['r2']:.4f} logR2={esum['log1p_r2']:.4f} Top1={100*ov['top1_recall']:.2f}% AZ={az['mae_ps']}ps",
                flush=True,
            )


if __name__ == "__main__":
    main()
