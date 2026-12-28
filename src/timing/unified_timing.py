"""Milestone 2: Unified Hetero-DAG + Elmore/Place-STA Residual + Multi-Scale Spatial Cross-Attention + Quantile Timing Model."""

from __future__ import annotations

import argparse
from collections import defaultdict, deque
from dataclasses import dataclass
import gc
import hashlib
import json
import math
from pathlib import Path
import random
import time

import numpy as np
from scipy.optimize import nnls
import torch
from torch import nn
from torch.nn import functional as F

from .ablation_engine import (
    AblationContextManager,
    load_place_route_layout,
    select_place_channels,
    zero_gr_egr,
)
from .ablation_models import PlacementSpatialEncoder, ResidualTransform, clamp_graph_fanout
from .build_manifest import write_csv
from .dataset import ARC_FEATURES, CHANNELS, NODE_FEATURES
from .evaluate import Metrics, report_scopes
from .hetero_dag_model import (
    HeteroDAGBackbone,
    HeteroTopology,
    HybridHeteroDAGBackbone,
    load_or_build_topology,
)
from .layout_cache import add_layout_cache_argument, load_cached_layout
from .model import scale_arcs
from .routing_context import CONGESTION_DROP, ConditionerExtractor, GridFrame, congestion_input
from .runtime import read_manifest, select_rows, setup, sha256, write_json

QUANTILES = (0.1, 0.5, 0.9)
ELMORE_DIM = 5
PATH_CACHE_SCHEMA = "unified_paths_v1"


def compute_elmore_features(
    nodes: np.ndarray,
    arcs: np.ndarray,
    topo_phys: np.ndarray,
    edge_index: np.ndarray,
    max_fanout: float | None,
    geom_bounds: dict | None,
    gate_src_port: bool = False,
) -> np.ndarray:
    """Physical non-negative Elmore basis [L, L^2, L*log1p(fo), L*ds_load, hpwl] gated off clk/rst/zero-wire/(opt src_port)."""
    manh = arcs[:, 4].astype(np.float64, copy=True)
    hpwl = arcs[:, 8].astype(np.float64, copy=True)
    fo = arcs[:, 6].astype(np.float64, copy=True)
    if max_fanout is not None:
        fo = np.clip(fo, 0.0, float(max_fanout))
    if geom_bounds is not None:
        manh = np.clip(manh, 0.0, float(geom_bounds["max_manhattan_um"]))
        hpwl = np.clip(hpwl, 0.0, float(geom_bounds["max_hpwl_um"]))
    src, dst = edge_index[0], edge_index[1]
    # Zero out non-signal clock/reset arcs (nodes[:, 9]=clock, nodes[:, 10]=reset), optional ideal PI ports, and zero-length wires
    is_clk_rst = (nodes[src, 9] > 0.5) | (nodes[dst, 9] > 0.5) | (nodes[src, 10] > 0.5) | (nodes[dst, 10] > 0.5)
    if gate_src_port:
        is_clk_rst = is_clk_rst | (nodes[src, 8] > 0.5)
    sig_mask = (~is_clk_rst & (manh > 0)).astype(np.float64)
    L = (manh / 100.0) * sig_mask
    hpwl_n = (hpwl / 100.0) * sig_mask
    ds = np.clip(topo_phys[dst, 5].astype(np.float64), 0.0, 8.5)
    return np.column_stack((L, L * L, L * np.log1p(fo), L * ds, hpwl_n)).astype(np.float32)


def fit_clamps_and_elmore(
    rows: list[dict],
    args,
) -> dict:
    """Fit max_fanout, geom_bounds, quantile thresholds, Elmore ridge weights, and residual scale on TRAIN only."""
    max_fanout = 0
    max_abs_dx = max_abs_dy = max_manh = max_euc = max_hpwl = 0.0
    distances, fanouts = [], []
    rng = np.random.default_rng(args.seed + 7919)

    def _load(row):
        if args.residual_mode == "place_sta":
            lay = load_place_route_layout(row, "keep", "mask", args.residual_cache_dir)
            topo = load_or_build_topology(row, lay, args.topo_cache_dir, stage="place")
        else:
            lay = load_cached_layout(row, "keep", "mask", "route", "route", args.layout_cache_dir)
            topo = load_or_build_topology(row, lay, args.topo_cache_dir, stage="route")
        return lay, topo

    sp_az_cnt = 0
    sp_tot_cnt = 0
    nnls_samples = []
    res_samples = []
    for row_idx, row in enumerate(rows):
        lay, topo = _load(row)
        mask = lay.label_mask.numpy()
        arcs = lay.arc_features.numpy()
        nodes = lay.graph.nodes.numpy()
        ei = lay.graph.edge_index.numpy()
        y = lay.labels_ns.numpy()
        t_phys = topo.node_phys.numpy()
        valid_rows = mask.any(1)
        if not valid_rows.any():
            continue
        sp_mask = valid_rows & (nodes[ei[0], 8] > 0.5)
        if sp_mask.any():
            sp_az_cnt += int((y[sp_mask] == 0).all(1).sum())
            sp_tot_cnt += int(sp_mask.sum())
        max_fanout = max(max_fanout, int(arcs[:, 6].max()))
        max_abs_dx = max(max_abs_dx, float(arcs[:, 2].max()))
        max_abs_dy = max(max_abs_dy, float(arcs[:, 3].max()))
        max_manh = max(max_manh, float(arcs[:, 4].max()))
        max_euc = max(max_euc, float(arcs[:, 5].max()))
        max_hpwl = max(max_hpwl, float(arcs[:, 8].max()))
        d_arr = arcs[valid_rows, 4].astype(np.float32)
        f_arr = arcs[valid_rows, 6].astype(np.float32)
        if len(rows) > 300 and len(d_arr) > 2000:
            pick = rng.choice(len(d_arr), size=2000, replace=False)
            distances.append(d_arr[pick])
            fanouts.append(f_arr[pick])
        else:
            distances.append(d_arr)
            fanouts.append(f_arr)

        # Sample subsampled raw vectors in the same single I/O pass for NNLS + residual scale
        src_i, dst_i = ei[0], ei[1]
        is_cr = (nodes[src_i, 9] > 0.5) | (nodes[dst_i, 9] > 0.5) | (nodes[src_i, 10] > 0.5) | (nodes[dst_i, 10] > 0.5)
        is_sp = nodes[src_i, 8] > 0.5
        ds_i = np.clip(t_phys[dst_i, 5].astype(np.float64), 0.0, 8.5)

        ok_idx = np.flatnonzero(mask.all(1))
        if len(ok_idx):
            if len(ok_idx) > 3000:
                ok_idx = rng.choice(ok_idx, size=3000, replace=False)
            nnls_samples.append((
                arcs[ok_idx, 4].astype(np.float64),
                arcs[ok_idx, 6].astype(np.float64),
                arcs[ok_idx, 8].astype(np.float64),
                ds_i[ok_idx],
                is_cr[ok_idx],
                is_sp[ok_idx],
                y[ok_idx].astype(np.float64),
            ))

        vr_idx = np.flatnonzero(valid_rows)
        if len(vr_idx) > 2000:
            vr_idx = rng.choice(vr_idx, size=2000, replace=False)
        b_sub = lay.base_labels.numpy()[vr_idx] if (args.residual_mode == "place_sta" and hasattr(lay, "base_labels")) else None
        res_samples.append((
            arcs[vr_idx, 4].astype(np.float64),
            arcs[vr_idx, 6].astype(np.float64),
            arcs[vr_idx, 8].astype(np.float64),
            ds_i[vr_idx],
            is_cr[vr_idx],
            is_sp[vr_idx],
            mask[vr_idx],
            y[vr_idx].astype(np.float32),
            b_sub,
        ))
        del lay, topo, mask, arcs, nodes, ei, y, t_phys
        if (row_idx + 1) % 256 == 0:
            gc.collect()

    geom_bounds = {
        "max_abs_dx": max_abs_dx,
        "max_abs_dy": max_abs_dy,
        "max_manhattan_um": max_manh,
        "max_euclidean_um": max_euc,
        "max_hpwl_um": max_hpwl,
    }
    thresholds = {
        "quantile": 0.95,
        "long_wire_um": float(np.quantile(np.concatenate(distances), 0.95)),
        "high_fanout": float(np.quantile(np.concatenate(fanouts), 0.95)),
        "train_max_fanout": int(max_fanout),
        "train_geom_bounds": geom_bounds,
    }

    gate_src_port = (sp_az_cnt / max(sp_tot_cnt, 1)) > 0.35

    def _build_X(m_raw, f_raw, h_raw, ds_raw, cr_raw, sp_raw):
        fo_c = np.clip(f_raw, 0.0, float(max_fanout))
        m_c = np.clip(m_raw, 0.0, float(geom_bounds["max_manhattan_um"]))
        h_c = np.clip(h_raw, 0.0, float(geom_bounds["max_hpwl_um"]))
        gate = cr_raw | sp_raw if gate_src_port else cr_raw
        sig = (~gate & (m_c > 0)).astype(np.float64)
        L = (m_c / 100.0) * sig
        hn = (h_c / 100.0) * sig
        return np.column_stack((L, L * L, L * np.log1p(fo_c), L * ds_raw, hn))

    # Fit physical non-negative Elmore baseline weights W [5, 4] cleanly on train split via NNLS
    x_list = [_build_X(m_s, f_s, h_s, ds_s, cr_s, sp_s) for m_s, f_s, h_s, ds_s, cr_s, sp_s, _ in nnls_samples]
    y_list = [y_s for _, _, _, _, _, _, y_s in nnls_samples]
    X_fit = np.vstack(x_list)
    Y_fit = np.vstack(y_list)
    elmore_W = np.column_stack([nnls(X_fit, Y_fit[:, c])[0] for c in range(len(CHANNELS))]).astype(np.float32)

    # Fit residual asinh scale (75th percentile of |y_route - d_base|)
    res_vals = []
    for m_s, f_s, h_s, ds_s, cr_s, sp_s, mk_s, y_s, b_s in res_samples:
        X_r = _build_X(m_s, f_s, h_s, ds_s, cr_s, sp_s).astype(np.float32)
        d_elm = np.clip(X_r @ elmore_W, 0.0, None)
        d_base = np.where(np.isfinite(b_s), b_s, d_elm) if b_s is not None else d_elm
        adiff = np.abs(y_s[mk_s] - d_base[mk_s])
        res_vals.append(adiff.astype(np.float32))
    scale_res = max(float(np.percentile(np.concatenate(res_vals), 75)), 1e-4)

    return {
        "thresholds": thresholds,
        "max_fanout": int(max_fanout),
        "geom_bounds": geom_bounds,
        "gate_src_port": bool(gate_src_port),
        "elmore_W": elmore_W.tolist(),
        "scale_res": scale_res,
        "residual_mode": args.residual_mode,
    }


def layout_d_base(lay, topo: HeteroTopology, fit_meta: dict) -> np.ndarray:
    """Compute per-arc baseline delay [E, 4] on CPU cleanly."""
    W = np.asarray(fit_meta["elmore_W"], dtype=np.float32)
    X = compute_elmore_features(
        lay.graph.nodes.numpy(), lay.arc_features.numpy(), topo.node_phys.numpy(),
        lay.graph.edge_index.numpy(), fit_meta["max_fanout"], fit_meta["geom_bounds"],
        gate_src_port=bool(fit_meta.get("gate_src_port", False)),
    )
    d_elm = np.clip(X @ W, 0.0, None)
    if fit_meta["residual_mode"] == "place_sta" and hasattr(lay, "base_labels"):
        b = lay.base_labels.numpy()
        return np.where(np.isfinite(b), b, d_elm).astype(np.float32)
    return d_elm.astype(np.float32)


def sample_comb_paths_for_layout(
    row: dict,
    lay,
    topo: HeteroTopology,
    cache_dir: Path | None,
    max_paths: int = 96,
    min_hops: int = 3,
    max_hops: int = 18,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract/cache real FF/Q -> FF/D (and combinational cone) arc-index lists for training path consistency."""
    cpath = None
    if cache_dir is not None:
        key = hashlib.sha256(f"{PATH_CACHE_SCHEMA}:{row['sample_id']}:{lay.graph.edge_index.shape[1]}".encode()).hexdigest()
        cpath = cache_dir / f"{key}.npz"
        if cpath.is_file():
            z = np.load(cpath)
            return z["path_ids"], z["arc_ids"]

    edge_index = lay.graph.edge_index.numpy()
    src, dst = edge_index[0], edge_index[1]
    c_ei = topo.cell_edge_index.numpy()
    c_src, c_dst = c_ei[0], c_ei[1]
    term_id = topo.term_id.numpy()
    wave = topo.node_wave.numpy()
    y_max = np.where(lay.label_mask.numpy().all(1), lay.labels_ns.numpy().max(1), 0.0)

    # Build fast CSR-like forward adjacency per node (edge_idx >= 0 for net, -1 for cell)
    net_adj = defaultdict(list)
    for ei, (u, v) in enumerate(zip(src.tolist(), dst.tolist())):
        net_adj[u].append((v, ei, float(y_max[ei])))
    cell_adj = defaultdict(list)
    for u, v in zip(c_src.tolist(), c_dst.tolist()):
        cell_adj[u].append(v)

    rng = random.Random(seed ^ (hash(row["sample_id"]) & 0xFFFF))
    # Launch roots: Q/QN (term_id=11) or PORT (term_id=1) or wave==0 with net out
    roots = np.where((wave == 0) & (np.bincount(src, minlength=len(wave)) > 0))[0]
    if len(roots) > 800:
        roots = rng.sample(roots.tolist(), 800)
    else:
        roots = roots.tolist()

    # Follow both greedy-longest-delay walks and random walks to assemble diverse multi-hop paths
    collected_pid = []
    collected_aid = []
    p_count = 0
    for mode_idx, start_pool in enumerate((roots, roots)):
        if p_count >= max_paths:
            break
        order = list(start_pool)
        rng.shuffle(order)
        greedy = (mode_idx == 0)
        for u in order:
            if p_count >= max_paths:
                break
            cur = int(u)
            arcs_walk = []
            seen = {cur}
            for _ in range(max_hops):
                nxt_nets = net_adj.get(cur)
                if not nxt_nets:
                    break
                if greedy:
                    v, e_idx, _ = max(nxt_nets, key=lambda it: it[2])
                else:
                    v, e_idx, _ = rng.choice(nxt_nets)
                arcs_walk.append(e_idx)
                if v in seen:
                    break
                seen.add(v)
                if term_id[v] == 10:  # FF/D capture sink
                    break
                nxt_cells = cell_adj.get(v)
                if not nxt_cells:
                    break
                cur = rng.choice(nxt_cells)
                if cur in seen:
                    break
                seen.add(cur)
            if len(arcs_walk) >= min_hops:
                for a in arcs_walk:
                    collected_pid.append(p_count)
                    collected_aid.append(a)
                p_count += 1

    path_ids = np.asarray(collected_pid, dtype=np.int32)
    arc_ids = np.asarray(collected_aid, dtype=np.int32)
    if cpath is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        tmp = cpath.with_suffix(".tmp.npz")
        np.savez(tmp, path_ids=path_ids, arc_ids=arc_ids)
        tmp.replace(cpath)
    return path_ids, arc_ids


class UnifiedContextManager:
    """Provides raw / c64 / gen ([mean, var]) spatial maps for N14 or N28 layouts cleanly."""

    def __init__(
        self,
        spatial_mode: str,
        node: str,
        cond_ckpt: Path | None,
        cond_cache_dir: Path | None,
        gen_cache_dir: Path | None,
        gen_meta_dir: Path | None,
        device: torch.device,
        keep_in_memory: bool = False,
    ):
        self.spatial_mode = spatial_mode
        self.node = node.lower()
        self.device = device
        self.drop_channels = CONGESTION_DROP[self.node]
        self.raw_full_ch = 11 - len(self.drop_channels)
        self.place_ch = 7 if self.node == "n14" else 6
        self.cond_cache_dir = cond_cache_dir
        self.gen_cache_dir = gen_cache_dir
        self.keep_in_memory = keep_in_memory and (spatial_mode != "place_cnn")
        self.mem_cache = {}
        self.extractor = None
        self.ckpt_sha = None
        if spatial_mode in ("cond_gen", "cond_full", "cond_nogr_mask"):
            if cond_ckpt is None:
                raise ValueError(f"--context-checkpoint required for {spatial_mode}")
            self.ckpt_sha = sha256(cond_ckpt)
            self.extractor = ConditionerExtractor(cond_ckpt, self.node, device, live=False)

        self.gen_meta = None
        if spatial_mode == "cond_gen":
            if gen_cache_dir is None:
                raise ValueError("--gen-cache-dir required for cond_gen")
            pts = sorted(gen_cache_dir.glob("*.pt"))
            if not pts:
                raise FileNotFoundError(f"{gen_cache_dir}: no generated congestion .pt files found")
            meta = torch.load(pts[0], map_location="cpu", weights_only=True)["metadata"]
            self.gen_meta = {
                "ldm_sha": meta["ldm_ckpt_sha256"][:16],
                "vae_sha": meta["vae_sha256"][:16],
                "sampler_tag": meta["key"][3],
            }

        if spatial_mode == "none":
            self.scale_channels = {}
        elif spatial_mode == "raw_full":
            self.scale_channels = {"raw": self.raw_full_ch}
        elif spatial_mode == "raw_place":
            self.scale_channels = {"raw": self.place_ch}
        elif spatial_mode == "cond_full":
            self.scale_channels = {"raw": self.raw_full_ch, "c64": 128}
        elif spatial_mode == "cond_gen":
            self.scale_channels = {"raw": self.raw_full_ch, "c64": 128, "gen": 2}
        elif spatial_mode in ("cond_nogr_mask", "place_cnn"):
            self.scale_channels = {"raw": self.place_ch, "c64": 128}
        else:
            raise ValueError(f"Unsupported spatial_mode={spatial_mode!r}")

    def _load_c64(self, row: dict) -> torch.Tensor | None:
        if self.cond_cache_dir is None:
            return None
        key = (row["sample_id"], self.ckpt_sha[:16], f"{self.node}-cong-latentdataset-fp32-keep-order-v1")
        fname = hashlib.sha256(json.dumps(key).encode()).hexdigest() + ".pt"
        cp = self.cond_cache_dir / fname
        if not cp.is_file():
            return None
        entry = torch.load(cp, map_location="cpu", weights_only=True)
        if entry["metadata"]["key"] != list(key) or entry["metadata"]["checkpoint_sha256"] != self.ckpt_sha:
            return None
        return entry["maps"]["c64"].to(self.device)

    def _load_gen(self, row: dict) -> torch.Tensor:
        gkey = [row["sample_id"], self.gen_meta["ldm_sha"], self.gen_meta["vae_sha"], self.gen_meta["sampler_tag"]]
        gname = hashlib.sha256(json.dumps(gkey).encode()).hexdigest() + ".pt"
        gp = self.gen_cache_dir / gname
        if not gp.is_file():
            raise FileNotFoundError(f"Missing gen_cong entry for {row['sample_id']}: {gp}")
        return torch.load(gp, map_location="cpu", weights_only=True)["maps"].to(self.device)

    def prepare(self, row: dict, place_cnn: nn.Module | None = None, training: bool = False) -> dict[str, torch.Tensor]:
        if self.spatial_mode == "none":
            return {}
        sid = row["sample_id"]
        if self.keep_in_memory and sid in self.mem_cache:
            return self.mem_cache[sid]
        rpath = Path(row["routing_feature_path"])
        raw_full = congestion_input(rpath, self.drop_channels).to(self.device)
        if self.spatial_mode == "raw_full":
            out = {"raw": raw_full}
        elif self.spatial_mode == "raw_place":
            out = {"raw": select_place_channels(raw_full, self.node)}
        elif self.spatial_mode in ("cond_full", "cond_gen"):
            c64 = self._load_c64(row)
            if c64 is None:
                with torch.no_grad():
                    c64 = self.extractor.extract(raw_full)["c64"]
            out = {"raw": raw_full, "c64": c64}
            if self.spatial_mode == "cond_gen":
                out["gen"] = self._load_gen(row)
        elif self.spatial_mode == "cond_nogr_mask":
            with torch.no_grad():
                c64 = self.extractor.extract(zero_gr_egr(raw_full))["c64"]
            out = {"raw": select_place_channels(raw_full, self.node), "c64": c64}
        elif self.spatial_mode == "place_cnn":
            rp = select_place_channels(raw_full, self.node)
            with torch.set_grad_enabled(training):
                c64 = place_cnn(rp)
            out = {"raw": rp, "c64": c64}
        if self.keep_in_memory:
            self.mem_cache[sid] = out
        return out


def compute_net_bbox(context_xy: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
    """Compute per-node net bounding box [N, 4] = [xmin, ymin, xmax, ymax] in grid coords."""
    src, dst = edge_index
    bmin = context_xy.clone()
    bmax = context_xy.clone()
    bmin.scatter_reduce_(0, src.unsqueeze(-1).expand(-1, 2), context_xy[dst], reduce="amin", include_self=True)
    bmax.scatter_reduce_(0, src.unsqueeze(-1).expand(-1, 2), context_xy[dst], reduce="amax", include_self=True)
    return torch.cat((bmin, bmax), dim=-1)


def sample_arc_spatial_tokens(
    maps: dict[str, torch.Tensor],
    frame: GridFrame,
    driver_xy: torch.Tensor,
    sink_xy: torch.Tensor,
    net_bbox: torch.Tensor,
    requires_grad: bool = False,
) -> dict[str, torch.Tensor]:
    """Sample T=9 spatial tokens per arc (driver, sink, L-elbows, mid, 4 net-bbox Steiner points)."""
    if not maps:
        return {}
    bmin = net_bbox[:, :2]
    bmax = net_bbox[:, 2:]
    d, s = driver_xy, sink_xy
    e1 = torch.stack((s[:, 0], d[:, 1]), dim=-1)
    e2 = torch.stack((d[:, 0], s[:, 1]), dim=-1)
    mid = 0.5 * (d + s)
    nb_c = 0.5 * (bmin + bmax)
    nb_q1 = 0.75 * bmin + 0.25 * bmax
    nb_q2 = 0.25 * bmin + 0.75 * bmax
    nb_opp = torch.clamp(bmin + bmax - d, min=bmin, max=bmax)
    pts = torch.stack((d, s, e1, e2, mid, nb_c, nb_q1, nb_q2, nb_opp), dim=1)  # [B, 9, 2]
    grid = frame.orient(pts)[None]  # [1, B, 9, 2]

    tokens = {}
    with torch.set_grad_enabled(requires_grad and torch.is_grad_enabled()):
        for scale_name, feat in maps.items():
            # [1, C, B, 9] -> [B, 9, C]
            vals = F.grid_sample(
                feat, grid, mode="bilinear", padding_mode="border", align_corners=False,
            )[0].permute(1, 2, 0).contiguous()
            tokens[scale_name] = vals
    return tokens


class SpatialCrossAttnFusion(nn.Module):
    """Scale-wise LayerNorm + Per-Arc Local Cross-Attention across 9 Steiner/Net-BBox tokens + Gen Variance Stats."""

    def __init__(self, node_dim: int, scale_channels: dict[str, int], attn_dim: int = 48):
        super().__init__()
        self.scale_names = tuple(scale_channels.keys())
        self.attn_dim = attn_dim
        self.has_gen = "gen" in scale_channels

        if not self.scale_names:
            self.out_dim = 0
            return

        self.query_proj = nn.Sequential(
            nn.Linear(2 * node_dim + len(ARC_FEATURES), attn_dim),
            nn.SiLU(),
        )
        self.tok_pos = nn.Parameter(torch.randn(1, 9, attn_dim) * 0.02)
        self.scale_norms = nn.ModuleDict({s: nn.LayerNorm(c) for s, c in scale_channels.items()})
        self.scale_kvs = nn.ModuleDict({s: nn.Linear(c, attn_dim) for s, c in scale_channels.items()})
        self.scale_outs = nn.ModuleDict({s: nn.LayerNorm(attn_dim) for s in self.scale_names})

        var_dim = 5 if self.has_gen else 0
        if self.has_gen:
            self.gen_var_norm = nn.LayerNorm(5)
        self.out_dim = len(self.scale_names) * attn_dim + var_dim

    def forward(
        self,
        h_u: torch.Tensor,
        h_v: torch.Tensor,
        scaled_arcs: torch.Tensor,
        tokens: dict[str, torch.Tensor],
    ) -> torch.Tensor | None:
        if not self.scale_names:
            return None
        q = self.query_proj(torch.cat((h_u, h_v, scaled_arcs), dim=-1)).unsqueeze(1)  # [B, 1, d]
        inv_sqrt = 1.0 / math.sqrt(self.attn_dim)
        outs = []
        for s in self.scale_names:
            x = self.scale_norms[s](tokens[s])
            kv = self.scale_kvs[s](x) + self.tok_pos
            w = torch.softmax((q * kv).sum(dim=-1) * inv_sqrt, dim=-1).unsqueeze(-1)  # [B, 9, 1]
            outs.append(self.scale_outs[s]((w * kv).sum(dim=1)))
        if self.has_gen:
            g = tokens["gen"]  # [B, 9, 2] -> mean=0, var=1
            g_stats = torch.stack((
                g[:, 0, 0],            # gen_mean at driver
                g[:, :, 0].amax(dim=1), # max gen_mean on Steiner net bbox
                g[:, 0, 1],            # gen_var at driver
                g[:, :, 1].amax(dim=1), # max gen_var on Steiner net bbox
                g[:, :, 1].mean(dim=1), # mean gen_var across Steiner tokens
            ), dim=-1)
            outs.append(self.gen_var_norm(g_stats))
        return torch.cat(outs, dim=-1)


class UnifiedTimingModel(nn.Module):
    """Unified Hetero-DAG + Spatial Cross-Attention + Single [P10, P50, P90] Quantile Head."""

    def __init__(
        self,
        width: int,
        layers: int,
        scale_channels: dict[str, int],
        max_fanout: float | None,
        geom_bounds: dict | None,
        place_cnn_ch: int | None = None,
        use_wave_sweep: bool = True,
        attn_dim: int = 48,
    ):
        super().__init__()
        self.max_fanout = float(max_fanout) if max_fanout is not None else None
        self.geom_bounds = geom_bounds
        self.place_cnn = PlacementSpatialEncoder(place_cnn_ch, out_ch=128) if place_cnn_ch else None
        self.backbone = HeteroDAGBackbone(
            width=width, layers=layers, term_emb_dim=16,
            max_fanout=max_fanout, geom_bounds=geom_bounds, use_wave_sweep=use_wave_sweep,
        )
        self.spatial = SpatialCrossAttnFusion(width, scale_channels, attn_dim=attn_dim)
        head_in = 2 * width + len(ARC_FEATURES) + len(CHANNELS) + self.spatial.out_dim
        self.q_head = nn.Sequential(
            nn.Linear(head_in, width * 2),
            nn.SiLU(),
            nn.Linear(width * 2, width),
            nn.SiLU(),
            nn.Linear(width, len(CHANNELS) * 3),
        )
        nn.init.normal_(self.q_head[-1].weight, std=0.003)
        nn.init.zeros_(self.q_head[-1].bias)

    def encode(self, nodes: torch.Tensor, edge_index: torch.Tensor, arcs: torch.Tensor, topo: HeteroTopology):
        return self.backbone.encode(nodes, edge_index, arcs, topo)

    def decode(
        self,
        states: torch.Tensor,
        edge_index: torch.Tensor,
        arcs: torch.Tensor,
        tokens: dict[str, torch.Tensor],
        base_z: torch.Tensor,
    ) -> torch.Tensor:
        _, ac = clamp_graph_fanout(states.new_zeros((1, len(NODE_FEATURES))), arcs, self.max_fanout, self.geom_bounds)
        s_arcs = scale_arcs(ac)
        h_u = states[edge_index[0]]
        h_v = states[edge_index[1]]
        parts = [h_u, h_v, s_arcs, base_z]
        ctx = self.spatial(h_u, h_v, s_arcs, tokens)
        if ctx is not None:
            parts.append(ctx)
        raw = self.q_head(torch.cat(parts, dim=-1)).view(len(arcs), len(CHANNELS), 3)
        q50 = raw[..., 1]
        q10 = q50 - F.softplus(raw[..., 0])
        q90 = q50 + F.softplus(raw[..., 2])
        return torch.stack((q10, q50, q90), dim=-1)


class UnifiedV2TimingModel(nn.Module):
    """Unified-V2: Hybrid Hetero-DAG + Spatial Cross-Attention + Dual-Head Gradient Decoupling."""

    def __init__(
        self,
        width: int,
        layers: int,
        scale_channels: dict[str, int],
        max_fanout: float | None,
        geom_bounds: dict | None,
        place_cnn_ch: int | None = None,
        use_wave_sweep: bool = True,
        attn_dim: int = 48,
        use_vnode_gate: bool = False,
    ):
        super().__init__()
        self.max_fanout = float(max_fanout) if max_fanout is not None else None
        self.geom_bounds = geom_bounds
        self.place_cnn = PlacementSpatialEncoder(place_cnn_ch, out_ch=128) if place_cnn_ch else None
        self.backbone = HybridHeteroDAGBackbone(
            width=width, layers=layers, term_emb_dim=16,
            max_fanout=max_fanout, geom_bounds=geom_bounds,
            use_wave_sweep=use_wave_sweep, use_vnode_gate=use_vnode_gate,
        )
        self.spatial = SpatialCrossAttnFusion(width, scale_channels, attn_dim=attn_dim)
        head_in = 2 * width + len(ARC_FEATURES) + len(CHANNELS) + self.spatial.out_dim
        self.p50_head = nn.Sequential(
            nn.Linear(head_in, width * 2),
            nn.SiLU(),
            nn.Linear(width * 2, width),
            nn.SiLU(),
            nn.Linear(width, len(CHANNELS)),
        )
        nn.init.normal_(self.p50_head[-1].weight, std=0.003)
        nn.init.zeros_(self.p50_head[-1].bias)

        self.interval_head = nn.Sequential(
            nn.Linear(head_in, width * 2),
            nn.SiLU(),
            nn.Linear(width * 2, width),
            nn.SiLU(),
            nn.Linear(width, len(CHANNELS) * 2),
        )
        nn.init.normal_(self.interval_head[-1].weight, std=0.003)
        nn.init.zeros_(self.interval_head[-1].bias)

    def encode(self, nodes: torch.Tensor, edge_index: torch.Tensor, arcs: torch.Tensor, topo: HeteroTopology):
        return self.backbone.encode(nodes, edge_index, arcs, topo)

    def decode(
        self,
        states: torch.Tensor,
        edge_index: torch.Tensor,
        arcs: torch.Tensor,
        tokens: dict[str, torch.Tensor],
        base_z: torch.Tensor,
    ) -> torch.Tensor:
        _, ac = clamp_graph_fanout(states.new_zeros((1, len(NODE_FEATURES))), arcs, self.max_fanout, self.geom_bounds)
        s_arcs = scale_arcs(ac)
        h_u = states[edge_index[0]]
        h_v = states[edge_index[1]]
        parts = [h_u, h_v, s_arcs, base_z]
        ctx = self.spatial(h_u, h_v, s_arcs, tokens)
        if ctx is not None:
            parts.append(ctx)
        shared = torch.cat(parts, dim=-1)
        q50 = self.p50_head(shared)
        # Strict dual-head gradient decoupling: interval offsets depend only on detached shared features & q50.
        delta = self.interval_head(shared.detach()).view(len(arcs), len(CHANNELS), 2)
        q50_det = q50.detach()
        q10 = q50_det - F.softplus(delta[..., 0])
        q90 = q50_det + F.softplus(delta[..., 1])
        return torch.stack((q10, q50, q90), dim=-1)


def create_unified_model(
    model_version: str,
    width: int,
    layers: int,
    scale_channels: dict[str, int],
    max_fanout: float | None,
    geom_bounds: dict | None,
    place_cnn_ch: int | None = None,
    use_wave_sweep: bool = True,
    attn_dim: int = 48,
    use_vnode_gate: bool = False,
) -> nn.Module:
    """Instantiate Unified V1 or V2 timing architecture cleanly."""
    if model_version == "v2":
        return UnifiedV2TimingModel(
            width=width, layers=layers, scale_channels=scale_channels,
            max_fanout=max_fanout, geom_bounds=geom_bounds,
            place_cnn_ch=place_cnn_ch, use_wave_sweep=use_wave_sweep,
            attn_dim=attn_dim, use_vnode_gate=use_vnode_gate,
        )
    return UnifiedTimingModel(
        width=width, layers=layers, scale_channels=scale_channels,
        max_fanout=max_fanout, geom_bounds=geom_bounds,
        place_cnn_ch=place_cnn_ch, use_wave_sweep=use_wave_sweep, attn_dim=attn_dim,
    )


def decoupled_point_interval_loss(
    qz: torch.Tensor,
    target_z: torch.Tensor,
    y_true_ns: torch.Tensor,
    mask: torch.Tensor,
    top5_thresh_ns: float,
    w_tail: float = 1.0,
    smooth_beta: float = 0.5,
) -> tuple[torch.Tensor, int]:
    """V2 dual-head loss: global Smooth-L1 + moderate tail weight on P50, Pinball [0.1, 0.9] on detached Q10/Q90."""
    if not mask.any():
        return qz.sum() * 0.0, 0
    q_m = qz[mask]                # [M, 3]
    tz_m = target_z[mask]         # [M]
    yn_m = y_true_ns[mask]        # [M]

    is_tail = (yn_m >= top5_thresh_ns).to(q_m.dtype)
    w_pt = 1.0 + w_tail * is_tail
    pt_loss = (w_pt * F.smooth_l1_loss(q_m[:, 1], tz_m, reduction="none", beta=smooth_beta)).sum()

    d10 = tz_m - q_m[:, 0]
    d90 = tz_m - q_m[:, 2]
    pb10 = torch.maximum(0.1 * d10, -0.9 * d10)
    pb90 = torch.maximum(0.9 * d90, -0.1 * d90)
    iv_loss = (0.5 * (pb10 + pb90)).sum()
    return pt_loss + iv_loss, int(mask.sum().item())


def compound_quantile_loss(
    qz: torch.Tensor,
    target_z: torch.Tensor,
    y_true_ns: torch.Tensor,
    mask: torch.Tensor,
    top5_thresh_ns: float,
    w_tail: float = 3.0,
) -> tuple[torch.Tensor, int]:
    """Pinball loss + Top-5% tail Huber/pinball upweighting."""
    if not mask.any():
        return qz.sum() * 0.0, 0
    qs = qz.new_tensor(QUANTILES).view(1, 3)
    q_m = qz[mask]                # [M, 3]
    tz_m = target_z[mask]         # [M]
    yn_m = y_true_ns[mask]        # [M]

    diff = tz_m.unsqueeze(-1) - q_m
    pb = torch.maximum(qs * diff, (qs - 1.0) * diff).mean(dim=-1)
    is_tail = (yn_m >= top5_thresh_ns).to(pb.dtype)
    weights = 1.0 + w_tail * is_tail
    huber_p50 = F.smooth_l1_loss(q_m[:, 1], tz_m, reduction="none", beta=0.5)
    loss = (weights * pb + w_tail * is_tail * huber_p50).sum()
    return loss, int(mask.sum().item())


def run_layout_unified(
    model: UnifiedTimingModel,
    batch,
    topo: HeteroTopology,
    d_base_ns: torch.Tensor,
    transform: ResidualTransform,
    spatial_maps: dict[str, torch.Tensor],
    frame: GridFrame | None,
    path_data: tuple[np.ndarray, np.ndarray] | None,
    args,
    optimizer=None,
):
    """Chunked memory-safe forward + backward for one layout with compound tail + path-sum loss."""
    count = int(batch.mask.sum())
    if count == 0:
        return 0.0, 0
    training = optimizer is not None
    if training:
        optimizer.zero_grad(set_to_none=True)

    valid_ns = batch.labels[batch.mask]
    if len(valid_ns) >= 20:
        v_q = valid_ns[:: max(len(valid_ns) // 1_000_000, 1)]
        top5_thresh = float(torch.quantile(v_q, 0.95).item())
    else:
        top5_thresh = float(valid_ns.max().item())

    net_bbox = compute_net_bbox(batch.context_xy, batch.edge_index) if spatial_maps else None
    target_z = transform.forward(batch.labels, d_base_ns)
    base_z_all = torch.asinh(d_base_ns / transform.scale_ns)
    inv_norm = 1.0 / float(count)

    with torch.set_grad_enabled(training):
        states = model.encode(batch.nodes, batch.edge_index, batch.arcs, topo)
        encoder_grad = training and states.requires_grad
        decoder_states = states.detach().requires_grad_() if encoder_grad else states

        live_maps = {k: v for k, v in spatial_maps.items() if v.requires_grad} if (training and spatial_maps) else {}
        if live_maps:
            leaf_maps = {k: v.detach().requires_grad_() for k, v in live_maps.items()}
            maps_use = {**spatial_maps, **leaf_maps}
        else:
            maps_use = spatial_maps

        total_loss_val = 0.0
        for start in range(0, len(batch.arcs), args.batch_edges):
            sec = slice(start, start + args.batch_edges)
            m_sec = batch.mask[sec]
            if not m_sec.any():
                continue
            e_sec = batch.edge_index[:, sec]
            toks = (
                sample_arc_spatial_tokens(
                    maps_use, frame, batch.context_xy[e_sec[0]], batch.context_xy[e_sec[1]],
                    net_bbox[e_sec[0]], requires_grad=bool(live_maps),
                )
                if maps_use else {}
            )
            qz = model.decode(decoder_states, e_sec, batch.arcs[sec], toks, base_z_all[sec])
            if getattr(args, "model_version", "v1") == "v2":
                loss_sec, _ = decoupled_point_interval_loss(
                    qz, target_z[sec], batch.labels[sec], m_sec, top5_thresh,
                    w_tail=args.w_tail, smooth_beta=getattr(args, "smooth_beta", 0.5),
                )
            else:
                loss_sec, _ = compound_quantile_loss(
                    qz, target_z[sec], batch.labels[sec], m_sec, top5_thresh, w_tail=args.w_tail,
                )
            scaled = loss_sec * inv_norm
            if training:
                scaled.backward()
            total_loss_val += float(scaled.detach().item())

        # Optional Sampled-Path-Sum MSE supervision (touches <= ~1500 unique path arcs)
        if args.lambda_path > 0.0 and path_data is not None and len(path_data[0]) > 0:
            pid_np, aid_np = path_data
            uniq_arcs_np, inv_idx_np = np.unique(aid_np, return_inverse=True)
            if len(uniq_arcs_np) <= args.batch_edges:
                uniq_t = torch.from_numpy(uniq_arcs_np).to(batch.edge_index.device, dtype=torch.long)
                inv_t = torch.from_numpy(inv_idx_np).to(batch.edge_index.device, dtype=torch.long)
                pid_t = torch.from_numpy(pid_np).to(batch.edge_index.device, dtype=torch.long)
                n_paths = int(pid_np.max()) + 1

                e_p = batch.edge_index[:, uniq_t]
                tok_p = (
                    sample_arc_spatial_tokens(
                        maps_use, frame, batch.context_xy[e_p[0]], batch.context_xy[e_p[1]],
                        net_bbox[e_p[0]], requires_grad=bool(live_maps),
                    )
                    if maps_use else {}
                )
                qz_p = model.decode(decoder_states, e_p, batch.arcs[uniq_t], tok_p, base_z_all[uniq_t])
                z50_p = qz_p[..., 1].clamp(-8.0, 8.0)
                pred_ns_p = torch.clamp(d_base_ns[uniq_t] + transform.scale_ns * torch.sinh(z50_p), min=0.0)
                true_ns_p = torch.where(batch.mask[uniq_t], batch.labels[uniq_t], torch.zeros_like(pred_ns_p))
                pred_ns_masked = torch.where(batch.mask[uniq_t], pred_ns_p, torch.zeros_like(pred_ns_p))

                pred_path_sum = pred_ns_p.new_zeros((n_paths, len(CHANNELS)))
                true_path_sum = pred_ns_p.new_zeros((n_paths, len(CHANNELS)))
                pred_path_sum.index_add_(0, pid_t, pred_ns_masked[inv_t])
                true_path_sum.index_add_(0, pid_t, true_ns_p[inv_t])

                p_scale = true_path_sum.detach().clamp_min(0.1)
                loss_path = args.lambda_path * F.smooth_l1_loss(
                    pred_path_sum / p_scale, true_path_sum / p_scale, beta=0.5,
                )
                if training:
                    loss_path.backward()
                total_loss_val += float(loss_path.detach().item())

        if training:
            grad_roots, grad_vals = [], []
            if encoder_grad and decoder_states.grad is not None:
                grad_roots.append(states)
                grad_vals.append(decoder_states.grad)
            for k, leaf in live_maps.items():
                if leaf.grad is not None:
                    grad_roots.append(live_maps[k])
                    grad_vals.append(leaf.grad)
            if grad_roots:
                torch.autograd.backward(grad_roots, grad_vals)
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()

    return total_loss_val, count


@torch.inference_mode()
def evaluate_unified(
    model: UnifiedTimingModel,
    rows: list[dict],
    fit_meta: dict,
    ctx_mgr: UnifiedContextManager,
    args,
    device: torch.device,
    out_dir: Path | None = None,
) -> dict:
    model.eval()
    transform = ResidualTransform(scale_ns=float(fit_meta["scale_res"]))
    thresholds = fit_meta["thresholds"]
    scope_metrics = {}
    cov_total = cov_hit = cov_pos_tot = cov_pos_hit = 0
    w_tot = w_pos_tot = 0.0
    index_rows = []

    for row in rows:
        if args.residual_mode == "place_sta":
            lay = load_place_route_layout(row, "keep", "mask", args.residual_cache_dir)
            topo = load_or_build_topology(row, lay, args.topo_cache_dir, stage="place")
        else:
            lay = load_cached_layout(row, "keep", "mask", "route", "route", args.layout_cache_dir)
            topo = load_or_build_topology(row, lay, args.topo_cache_dir, stage="route")

        d_base_np = layout_d_base(lay, topo, fit_meta)
        d_base_t = torch.from_numpy(d_base_np).to(device)
        base_z_all = torch.asinh(d_base_t / transform.scale_ns)
        batch = lay.batch(np.arange(len(lay.labels_ns)), device, with_context=(ctx_mgr.spatial_mode != "none"))
        td = topo.to(device)
        smaps = ctx_mgr.prepare(row, place_cnn=model.place_cnn, training=False)
        net_bbox = compute_net_bbox(batch.context_xy, batch.edge_index) if smaps else None
        states = model.encode(batch.nodes, batch.edge_index, batch.arcs, td)

        qz_parts = []
        for start in range(0, len(batch.arcs), args.batch_edges):
            sec = slice(start, start + args.batch_edges)
            e_sec = batch.edge_index[:, sec]
            toks = (
                sample_arc_spatial_tokens(
                    smaps, lay.context_frame, batch.context_xy[e_sec[0]], batch.context_xy[e_sec[1]],
                    net_bbox[e_sec[0]], requires_grad=False,
                )
                if smaps else {}
            )
            qz_parts.append(model.decode(states, e_sec, batch.arcs[sec], toks, base_z_all[sec]).cpu().numpy())
        qz = np.concatenate(qz_parts, axis=0)  # [E, 4, 3]
        q_ns = np.clip(d_base_np[..., None] + transform.scale_ns * np.sinh(np.clip(qz, -9.0, 9.0)), 0.0, None)

        truth = lay.labels_ns.numpy()
        mask = lay.label_mask.numpy()
        arcs = lay.arc_features.numpy()
        p50 = q_ns[..., 1]

        # Standard accuracy metrics (exact match with evaluate.py)
        arc_ids = np.arange(len(arcs), dtype=np.int64)
        for scope_name, r_sel, c_sel in report_scopes(arcs, thresholds, truth, mask):
            if scope_name not in scope_metrics:
                scope_metrics[scope_name] = Metrics()
            scope_metrics[scope_name].add(truth[r_sel, c_sel], p50[r_sel, c_sel], mask[r_sel, c_sel], arc_ids[r_sel])

        # Edge-level raw 80% coverage telemetry
        inside = (truth >= q_ns[..., 0]) & (truth <= q_ns[..., 2])
        width = q_ns[..., 2] - q_ns[..., 0]
        cov_hit += int(inside[mask].sum())
        cov_total += int(mask.sum())
        w_tot += float(width[mask].sum())
        pm = mask & (truth > 0)
        if pm.any():
            cov_pos_hit += int(inside[pm].sum())
            cov_pos_tot += int(pm.sum())
            w_pos_tot += float(width[pm].sum())

        if out_dir is not None and args.export_predictions:
            pdir = out_dir / "predictions"
            pdir.mkdir(parents=True, exist_ok=True)
            rel_file = f"predictions/{row['sample_id']}.npz"
            np.savez(
                out_dir / rel_file,
                y_pred=p50.astype(np.float32),
                q10=q_ns[..., 0].astype(np.float32),
                q50=p50.astype(np.float32),
                q90=q_ns[..., 2].astype(np.float32),
                y_true=truth.astype(np.float32),
                label_mask=mask.astype(bool),
                d_base=d_base_np.astype(np.float32),
            )
            index_rows.append({"sample_id": row["sample_id"], "file": rel_file})

        is_large = len(arcs) > 500_000
        del lay, topo, d_base_np, d_base_t, base_z_all, batch, td, smaps, net_bbox, states, qz_parts, qz, q_ns, truth, mask, arcs, p50
        if is_large:
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

    summary = {
        "scopes": {k: v.values() for k, v in scope_metrics.items()},
        "edge_q_raw": {
            "cov_80_all": cov_hit / max(cov_total, 1),
            "width_ps_all": 1000.0 * w_tot / max(cov_total, 1),
            "cov_80_pos": cov_pos_hit / max(cov_pos_tot, 1),
            "width_ps_pos": 1000.0 * w_pos_tot / max(cov_pos_tot, 1),
        },
    }
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        write_json(out_dir / "timing_summary.json", summary)
        if args.export_predictions and index_rows:
            write_csv(out_dir / "prediction_index.csv", ["sample_id", "file"], index_rows)
    return summary


def train_and_eval(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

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
    if args.max_train_layouts:
        tr_rows = tr_rows[:args.max_train_layouts]
    if args.max_val_layouts:
        va_rows = va_rows[:args.max_val_layouts]

    if args.w_tail is None:
        args.w_tail = 1.0 if args.model_version == "v2" else 3.0

    t0 = time.monotonic()
    fit_meta = fit_clamps_and_elmore(tr_rows, args)
    node = tr_rows[0]["node"].lower()
    ctx_mgr = UnifiedContextManager(
        args.spatial_mode, node, args.context_checkpoint, args.context_cache_dir,
        args.gen_cache_dir, None, device, keep_in_memory=args.cache_context_in_memory,
    )
    place_cnn_ch = (7 if node == "n14" else 6) if args.spatial_mode == "place_cnn" else None
    model = create_unified_model(
        args.model_version,
        width=args.width, layers=args.layers, scale_channels=ctx_mgr.scale_channels,
        max_fanout=fit_meta["max_fanout"], geom_bounds=fit_meta["geom_bounds"],
        place_cnn_ch=place_cnn_ch, use_wave_sweep=not args.no_wave_sweep,
        attn_dim=args.attn_dim, use_vnode_gate=bool(args.vnode_gate),
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1), eta_min=args.lr * 0.05)
    transform = ResidualTransform(scale_ns=float(fit_meta["scale_res"]))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir / "fit_meta.json", fit_meta)

    best_score = -1e9
    best_path = args.output_dir / "checkpoint_best.pt"
    history = []

    def _ser(v):
        if isinstance(v, Path):
            return str(v)
        if isinstance(v, (list, tuple)):
            return [_ser(x) for x in v]
        return v

    if not args.eval_only:
        for epoch in range(1, args.epochs + 1):
            ep_t0 = time.monotonic()
            model.train()
            order = list(tr_rows)
            random.Random(args.seed + epoch * 31).shuffle(order)
            ep_loss = 0.0
            ep_n = 0
            for row in order:
                if args.residual_mode == "place_sta":
                    lay = load_place_route_layout(row, "keep", "mask", args.residual_cache_dir)
                    topo = load_or_build_topology(row, lay, args.topo_cache_dir, stage="place")
                else:
                    lay = load_cached_layout(row, "keep", "mask", "route", "route", args.layout_cache_dir)
                    topo = load_or_build_topology(row, lay, args.topo_cache_dir, stage="route")
                d_base_np = layout_d_base(lay, topo, fit_meta)
                d_base_t = torch.from_numpy(d_base_np).to(device)
                batch = lay.batch(np.arange(len(lay.labels_ns)), device, with_context=(ctx_mgr.spatial_mode != "none"))
                td = topo.to(device)
                smaps = ctx_mgr.prepare(row, place_cnn=model.place_cnn, training=True)
                path_data = (
                    sample_comb_paths_for_layout(row, lay, topo, args.path_cache_dir, seed=args.seed)
                    if args.lambda_path > 0 else None
                )
                lval, n = run_layout_unified(
                    model, batch, td, d_base_t, transform, smaps, lay.context_frame, path_data, args, optimizer,
                )
                ep_loss += lval
                ep_n += n
                is_large = len(lay.labels_ns) > 500_000
                del lay, topo, d_base_np, d_base_t, batch, td, smaps, path_data
                if is_large:
                    gc.collect()
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
            scheduler.step()

            va_sum = evaluate_unified(model, va_rows, fit_meta, ctx_mgr, args, device, out_dir=None)
            ov = va_sum["scopes"]["overall"]
            az = va_sum["scopes"].get("all_zero") or {"mae_ps": 0.0}
            val_r2 = float(ov["r2"] or -1.0)
            val_top1 = float(ov["top1_recall"] or 0.0)
            val_az = float(az["mae_ps"] or 0.0)
            # Balanced checkpoint selection: prevents single-outlier explosion on all_zero while chasing R2 & Top-1%
            score = val_r2 + 0.25 * val_top1 - 0.10 * max(val_az - 0.5, 0.0)
            is_best = score > best_score
            if is_best:
                best_score = score
                torch.save({
                    "model_version": args.model_version,
                    "model": model.state_dict(),
                    "fit_meta": fit_meta,
                    "args": {k: _ser(v) for k, v in vars(args).items()} | {"node": node},
                    "epoch": epoch,
                    "val_score": score,
                }, best_path)
            rec = {
                "epoch": epoch,
                "train_loss": ep_loss / max(len(order), 1),
                "val_mae_ps": ov["mae_ps"],
                "val_r2": val_r2,
                "val_top1": val_top1,
                "val_az_ps": val_az,
                "val_cov80": va_sum["edge_q_raw"]["cov_80_all"],
                "score": score,
                "is_best": is_best,
                "sec": round(time.monotonic() - ep_t0, 2),
            }
            history.append(rec)
            print(
                f"[E{epoch:02d}/{args.epochs:02d}] loss={rec['train_loss']:.4f} "
                f"val_MAE={rec['val_mae_ps']:.3f}ps R2={rec['val_r2']:.4f} "
                f"Top1={100*rec['val_top1']:.2f}% AZ={rec['val_az_ps']:.3f}ps "
                f"cov80={100*rec['val_cov80']:.1f}% ({rec['sec']:.1f}s){' *' if is_best else ''}",
                flush=True,
            )

        write_json(args.output_dir / "train_history.json", history)

    if args.eval_manifest:
        ckpt = torch.load(best_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        if "fit_meta" in ckpt:
            fit_meta = ckpt["fit_meta"]
        for mp in args.eval_manifest:
            erows = read_manifest(mp)
            name = mp.stem
            esum = evaluate_unified(
                model, erows, fit_meta, ctx_mgr, args, device, out_dir=args.output_dir / "eval" / name,
            )
            ov = esum["scopes"]["overall"]
            az = esum["scopes"].get("all_zero") or {"mae_ps": None}
            print(
                f"[EVAL {name}] MAE={ov['mae_ps']:.3f}ps R2={ov['r2']:.4f} "
                f"Top1={100*ov['top1_recall']:.2f}% AZ={az['mae_ps']}ps "
                f"rawCov80={100*esum['edge_q_raw']['cov_80_all']:.1f}%",
                flush=True,
            )


def build_parser():
    p = argparse.ArgumentParser(description="Unified Hetero-DAG + CrossAttn Spatial + Quantile Timing Trainer")
    p.add_argument("--manifest", type=Path, action="append", required=True)
    p.add_argument("--eval-manifest", type=Path, action="append", default=[])
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--spatial-mode", choices=("none", "raw_full", "raw_place", "cond_full", "cond_gen", "cond_nogr_mask", "place_cnn"), default="cond_gen")
    p.add_argument("--residual-mode", choices=("elmore", "place_sta"), default="elmore")
    p.add_argument("--context-checkpoint", type=Path)
    p.add_argument("--layout-cache-dir", type=Path)
    p.add_argument("--residual-cache-dir", type=Path)
    p.add_argument("--context-cache-dir", type=Path)
    p.add_argument("--gen-cache-dir", type=Path)
    p.add_argument("--topo-cache-dir", type=Path, required=True)
    p.add_argument("--path-cache-dir", type=Path)
    p.add_argument("--cache-context-in-memory", action="store_true")
    p.add_argument("--model-version", choices=("v1", "v2"), default="v1")
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--attn-dim", type=int, default=48)
    p.add_argument("--no-wave-sweep", action="store_true")
    p.add_argument("--vnode-gate", action="store_true")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch-edges", type=int, default=32768)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--w-tail", type=float, default=None)
    p.add_argument("--smooth-beta", type=float, default=0.5)
    p.add_argument("--lambda-path", type=float, default=0.25)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-train-layouts", type=int, default=0)
    p.add_argument("--max-val-layouts", type=int, default=0)
    p.add_argument("--export-predictions", action="store_true")
    p.add_argument("--eval-only", action="store_true")
    return p


if __name__ == "__main__":
    args = build_parser().parse_args()
    setup(args.seed, "cuda:0" if torch.cuda.is_available() else "cpu")
    train_and_eval(args)

# Paper display-name alias (preserves UnifiedV2TimingModel for checkpoint compatibility).
DTGNNTimingModel = UnifiedV2TimingModel
