"""Phase 4 (§8.3): Quantile delay uncertainty (P10/P50/P90), CQR calibration, and correlated path CI propagation."""

import argparse
from collections import defaultdict, deque
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .ablation_models import clamp_graph_fanout
from .build_manifest import write_csv
from .dataset import ARC_FEATURES, CHANNELS, NODE_FEATURES, TargetTransform
from .layout_cache import load_cached_layout
from .model import GraphTimingNet, scale_arcs
from .routing_context import ArcSpatialSampler, CONGESTION_DROP, POOL_FEATURES, congestion_input
from .runtime import read_manifest, select_rows, setup, sha256, write_json

QUANTILES = (0.1, 0.5, 0.9)
Z_80 = 1.2815515655446004  # norm.ppf(0.9)


class QuantileDelayHead(nn.Module):
    """Non-crossing [P10, P50, P90] delay head per SDF timing channel."""

    def __init__(self, node_dim: int, width: int, context_dim: int):
        super().__init__()
        self.context_dim = context_dim
        inputs = 2 * node_dim + len(ARC_FEATURES) + context_dim
        self.net = nn.Sequential(
            nn.Linear(inputs, width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, len(CHANNELS) * 3),
        )
        nn.init.normal_(self.net[-1].weight, std=0.003)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, states: torch.Tensor, edge_index: torch.Tensor, arcs: torch.Tensor, context: torch.Tensor | None):
        src, dst = edge_index
        feats = [states[src], states[dst], scale_arcs(arcs)]
        if self.context_dim:
            feats.append(context)
        raw = self.net(torch.cat(feats, dim=-1)).view(len(arcs), len(CHANNELS), 3)
        q50 = raw[..., 1]
        q10 = q50 - F.softplus(raw[..., 0])
        q90 = q50 + F.softplus(raw[..., 2])
        return torch.stack((q10, q50, q90), dim=-1)


class QuantileGraphTimingNet(nn.Module):
    """CD_c64_proj (with optional E_cd_gen variance channels) + fanout clamping + [P10, P50, P90] head."""

    def __init__(self, width: int, layers: int, context_dim: int, context_proj_dim: int,
                 context_scale_dims: list, max_fanout: float | None):
        super().__init__()
        self.max_fanout = float(max_fanout) if max_fanout is not None else None
        self.backbone = GraphTimingNet(
            width=width, layers=layers, context_dim=context_dim,
            context_proj_dim=context_proj_dim, context_scale_dims=context_scale_dims,
        )
        self.q_head = QuantileDelayHead(width, width, context_proj_dim or context_dim)

    def encode(self, nodes: torch.Tensor, edge_index: torch.Tensor, arcs: torch.Tensor):
        nc, ac = clamp_graph_fanout(nodes, arcs, self.max_fanout)
        return self.backbone.encode(nc, edge_index, ac)

    def decode(self, states: torch.Tensor, edge_index: torch.Tensor, arcs: torch.Tensor, context: torch.Tensor | None):
        _, ac = clamp_graph_fanout(states.new_zeros((1, len(NODE_FEATURES))), arcs, self.max_fanout)
        proj = self.backbone.context_projector(context) if self.backbone.context_projector is not None else context
        return self.q_head(states, edge_index, ac, proj)


def pinball_loss(q_pred: torch.Tensor, target: torch.Tensor, quantiles=QUANTILES) -> torch.Tensor:
    """Sum of pinball loss over valid targets; q_pred shape [N, 3], target shape [N]."""
    qs = q_pred.new_tensor(quantiles).view(1, 3)
    diff = target.unsqueeze(-1) - q_pred
    loss = torch.maximum(qs * diff, (qs - 1.0) * diff)
    return loss.mean(dim=-1).sum()


def load_spatial_maps(row: dict, cond_ckpt_sha: str, cond_cache_dir: Path, gen_cache_dir: Path | None,
                      gen_meta: dict | None, device: torch.device) -> ArcSpatialSampler:
    """Load raw + c64 (and optional gen [mean, var]) from verified N14 caches."""
    raw = congestion_input(Path(row["routing_feature_path"]), CONGESTION_DROP["n14"]).to(device)
    key = (row["sample_id"], cond_ckpt_sha[:16], "n14-cong-latentdataset-fp32-keep-order-v1")
    cname = hashlib.sha256(json.dumps(key).encode()).hexdigest() + ".pt"
    c64 = torch.load(cond_cache_dir / cname, map_location="cpu", weights_only=True)["maps"]["c64"].to(device)
    maps = {"raw": raw, "c64": c64}
    if gen_cache_dir is not None and gen_meta is not None:
        gkey = [row["sample_id"], gen_meta["ldm_ckpt_sha256"][:16], gen_meta["vae_sha256"][:16], gen_meta["sampler_tag"]]
        gname = hashlib.sha256(json.dumps(gkey).encode()).hexdigest() + ".pt"
        gmaps = torch.load(gen_cache_dir / gname, map_location="cpu", weights_only=True)["maps"].to(device)
        maps["gen"] = gmaps
    from .routing_context import GridFrame
    # Frame comes from layout.context_frame at call site; attached by caller
    return maps


@torch.inference_mode()
def predict_quantiles_z(model: QuantileGraphTimingNet, lay, row: dict, cond_ckpt_sha: str, cond_cache_dir: Path,
                        gen_cache_dir: Path | None, gen_meta: dict | None, device: torch.device,
                        batch_edges: int = 32768) -> np.ndarray:
    maps = load_spatial_maps(row, cond_ckpt_sha, cond_cache_dir, gen_cache_dir, gen_meta, device)
    sampler = ArcSpatialSampler(maps, lay.context_frame, points=7)
    batch = lay.batch(np.arange(len(lay.labels_ns)), device, with_context=True)
    states = model.encode(batch.nodes, batch.edge_index, batch.arcs)
    out = []
    for start in range(0, len(batch.arcs), batch_edges):
        sec = slice(start, start + batch_edges)
        edges = batch.edge_index[:, sec]
        ctx = sampler.sample(batch.context_xy[edges[0]], batch.context_xy[edges[1]])
        out.append(model.decode(states, edges, batch.arcs[sec], ctx).cpu().numpy())
    return np.concatenate(out, axis=0)


def calibrate_cqr_and_corr(model, va_rows, transform: TargetTransform, args, cond_ckpt_sha: str,
                           gen_meta: dict | None, device: torch.device) -> dict:
    """Compute CQR 80% offset and empirical inter-arc standardized residual correlation on val."""
    rng = np.random.default_rng(args.seed)
    scores_all, scores_pos = [], []
    layout_means = []
    var_between = []
    for row in va_rows:
        lay = load_cached_layout(row, "keep", "mask", "route", "route", args.layout_cache_dir)
        qz = predict_quantiles_z(model, lay, row, cond_ckpt_sha, args.context_cache_dir,
                                 args.gen_cache_dir, gen_meta, device, args.batch_edges)
        mask = lay.label_mask.numpy()
        y_ns = lay.labels_ns.numpy()
        y_z = np.log1p(np.clip(y_ns, 0.0, None) / transform.scale_ns)

        vm = mask
        s = np.maximum(qz[..., 0][vm] - y_z[vm], y_z[vm] - qz[..., 2][vm])
        if len(s) > 25000:
            s = s[rng.choice(len(s), size=25000, replace=False)]
        scores_all.append(s)

        pos_m = mask & (y_ns > 0)
        if pos_m.any():
            sp = np.maximum(qz[..., 0][pos_m] - y_z[pos_m], y_z[pos_m] - qz[..., 2][pos_m])
            if len(sp) > 25000:
                sp = sp[rng.choice(len(sp), size=25000, replace=False)]
            scores_pos.append(sp)

        # Empirical normalized error correlation (layout mean residual vs total variance)
        sig_lo = np.maximum((qz[..., 1] - qz[..., 0]) / Z_80, 1e-4)
        sig_hi = np.maximum((qz[..., 2] - qz[..., 1]) / Z_80, 1e-4)
        err = y_z - qz[..., 1]
        z_std = np.where(err >= 0, err / sig_hi, err / sig_lo)[pos_m]
        if len(z_std) > 100:
            z_std = np.clip(z_std, -6.0, 6.0)
            layout_means.append(float(z_std.mean()))
            var_between.append(float(z_std.var()))

    s_all = np.concatenate(scores_all)
    n_all = len(s_all)
    q_level_all = min((1.0 - 0.2) * (1.0 + 1.0 / n_all), 0.9999)
    delta_all = float(np.quantile(s_all, q_level_all))

    s_p = np.concatenate(scores_pos)
    n_p = len(s_p)
    q_level_p = min((1.0 - 0.2) * (1.0 + 1.0 / n_p), 0.9999)
    delta_pos = float(np.quantile(s_p, q_level_p))

    mean_var_within = float(np.mean(var_between)) if var_between else 1.0
    var_layout_mean = float(np.var(layout_means)) if len(layout_means) > 1 else 0.1
    rho_layout = float(np.clip(var_layout_mean / max(mean_var_within, 1e-6), 0.05, 0.85))
    return {
        "cqr_delta_all_z": delta_all,
        "cqr_delta_pos_z": delta_pos,
        "empirical_rho_layout": rho_layout,
        "calibration_samples": int(n_all),
    }


def extract_top_paths_from_layout(nodes_path: str, edges_path: str, max_paths: int = 150, min_hops: int = 3):
    """Extract real longest combinational FF/Q->...->FF/D paths (returns list of arc_idx lists & true ps)."""
    names = np.load(nodes_path)["nodes"]
    ne = np.load(edges_path)["net_edges"]
    endpoints = ne[:, :2].astype(np.int64)
    src, dst = endpoints[:, 0], endpoints[:, 1]
    delays_ns = ne[:, 2:]
    valid = np.isfinite(delays_ns).all(1)
    max_d = np.where(valid, delays_ns.max(1), 0.0)

    # Group pins by instance
    seq_terms = {"D", "CK", "CP", "SDN", "RDN", "SI", "SE", "Q", "QN"}
    launch_terms = {"Q", "QN"}
    capture_terms = {"D"}
    comb_out_terms = {"Z", "ZN", "S", "CO", "CON", "Y", "O"}

    inst_in = defaultdict(list)
    inst_out = defaultdict(list)
    inst_has_seq = set()
    sources = []
    sinks = set()

    out_deg = np.bincount(src, minlength=len(names))
    in_deg = np.bincount(dst, minlength=len(names))
    for idx, n in enumerate(names):
        inst, sep, term = str(n).replace("\\", "").rpartition("/")
        if not sep:
            if out_deg[idx] > 0:
                sources.append(idx)
            elif in_deg[idx] > 0:
                sinks.add(idx)
            continue
        if term in seq_terms:
            inst_has_seq.add(inst)
        if term in launch_terms and out_deg[idx] > 0:
            sources.append(idx)
        elif term in capture_terms and in_deg[idx] > 0:
            sinks.add(idx)
        elif term not in seq_terms:
            if out_deg[idx] > 0:
                inst_out[inst].append(idx)
            if in_deg[idx] > 0:
                inst_in[inst].append(idx)

    # Build adjacency (pin -> list of (next_pin, edge_idx_or_-1, weight_ns))
    adj = defaultdict(list)
    for e_idx, (u, v, w) in enumerate(zip(src, dst, max_d)):
        adj[int(u)].append((int(v), int(e_idx), float(w)))
    for inst, ins in inst_in.items():
        if inst in inst_has_seq:
            continue
        outs = inst_out.get(inst, ())
        if not outs or len(ins) > 8:
            continue
        for u in ins:
            for v in outs:
                adj[u].append((v, -1, 0.0))

    # Bounded topological relaxation from launch sources (avoid cycles with hop limit 24)
    best_arr = {}
    best_prev = {}
    hops = {}
    q = deque()
    for s in sources:
        best_arr[int(s)] = 0.0
        hops[int(s)] = 0
        q.append(int(s))

    # Relax iteratively up to 16 waves (fast DAG sweep)
    for _ in range(16):
        if not q:
            break
        nxt_q = set()
        for u in q:
            au = best_arr[u]
            hu = hops[u]
            if hu >= 20:
                continue
            for v, e_idx, w in adj.get(u, ()):
                cand = au + w
                if cand > best_arr.get(v, -1.0):
                    best_arr[v] = cand
                    best_prev[v] = (u, e_idx)
                    hops[v] = hu + (1 if e_idx >= 0 else 0)
                    if v not in sinks:
                        nxt_q.add(v)
        q = nxt_q

    cand_sinks = [(best_arr[s], s) for s in sinks if s in best_arr and hops.get(s, 0) >= min_hops and best_arr[s] > 0]
    cand_sinks.sort(reverse=True)
    paths = []
    for _, s in cand_sinks[: max_paths * 3]:
        arc_list = []
        cur = s
        seen = set()
        while cur in best_prev and cur not in seen:
            seen.add(cur)
            prev_u, e_idx = best_prev[cur]
            if e_idx >= 0:
                arc_list.append(e_idx)
            cur = prev_u
        if len(arc_list) >= min_hops:
            arc_list.reverse()
            paths.append(arc_list)
        if len(paths) >= max_paths:
            break
    return paths


def evaluate_family(model, rows, transform: TargetTransform, calib: dict, args, cond_ckpt_sha: str,
                    gen_meta: dict | None, device: torch.device, path_eval: bool = True) -> dict:
    cov_raw = cov_cal = cov_pos_raw = cov_pos_cal = 0
    w_raw_sum = w_cal_sum = w_pos_cal_sum = 0.0
    tot_n = tot_pos_n = 0
    top1_hit_raw = top1_hit_cal = top1_tot = 0
    p50_abs_err = p50_sq_err = truth_mean = truth_m2 = 0.0
    p50_top1_hits = p50_top1_k = 0

    delta_all = calib["cqr_delta_all_z"]
    delta_pos = calib["cqr_delta_pos_z"]
    rho = calib["empirical_rho_layout"]
    rng = np.random.default_rng(args.seed + 101)

    path_ind_cov, path_corr_cov, path_ind_w, path_corr_w, path_n = 0, 0, 0.0, 0.0, 0

    for li, row in enumerate(rows):
        lay = load_cached_layout(row, "keep", "mask", "route", "route", args.layout_cache_dir)
        qz = predict_quantiles_z(model, lay, row, cond_ckpt_sha, args.context_cache_dir,
                                 args.gen_cache_dir, gen_meta, device, args.batch_edges)
        mask = lay.label_mask.numpy()
        y_ns = lay.labels_ns.numpy().astype(np.float64)

        q_raw_ns = transform.scale_ns * np.expm1(np.clip(qz, -8.0, 12.0))
        q_raw_ns = np.clip(q_raw_ns, 0.0, None)
        q10_cal_ns = np.clip(transform.scale_ns * np.expm1(np.clip(qz[..., 0] - delta_all, -8.0, 12.0)), 0.0, None)
        q90_cal_ns = np.clip(transform.scale_ns * np.expm1(np.clip(qz[..., 2] + delta_all, -8.0, 12.0)), 0.0, None)

        yv = y_ns[mask]
        n = len(yv)
        r10, r50, r90 = q_raw_ns[..., 0][mask], q_raw_ns[..., 1][mask], q_raw_ns[..., 2][mask]
        c10, c90 = q10_cal_ns[mask], q90_cal_ns[mask]

        cov_raw += int(((yv >= r10 - 1e-7) & (yv <= r90 + 1e-7)).sum())
        cov_cal += int(((yv >= c10 - 1e-7) & (yv <= c90 + 1e-7)).sum())
        w_raw_sum += float((r90 - r10).sum())
        w_cal_sum += float((c90 - c10).sum())
        tot_n += n

        # P50 point accuracy
        err = r50 - yv
        p50_abs_err += float(np.abs(err).sum())
        p50_sq_err += float(err @ err)
        m_cur = float(yv.mean())
        d = m_cur - truth_mean
        merged = tot_n
        truth_m2 += float(((yv - m_cur) ** 2).sum()) + d * d * (merged - n) * n / merged
        truth_mean += d * n / merged

        # Top-1% arc coverage & recall
        row_cnt = mask.sum(1)
        valid_r = row_cnt > 0
        true_arc = np.where(mask, y_ns, 0.0).sum(1)[valid_r] / row_cnt[valid_r]
        pred_arc_50 = np.where(mask, q_raw_ns[..., 1], 0.0).sum(1)[valid_r] / row_cnt[valid_r]
        k = max(1, math.ceil(len(true_arc) / 100))
        top_t_idx = np.argpartition(true_arc, len(true_arc) - k)[-k:]
        top_p_idx = np.argpartition(pred_arc_50, len(pred_arc_50) - k)[-k:]
        p50_top1_hits += len(set(top_t_idx.tolist()) & set(top_p_idx.tolist()))
        p50_top1_k += k

        r_indices = np.flatnonzero(valid_r)[top_t_idx]
        tm = mask[r_indices]
        cov_t_raw = (y_ns[r_indices][tm] >= q_raw_ns[r_indices, :, 0][tm] - 1e-7) & (y_ns[r_indices][tm] <= q_raw_ns[r_indices, :, 2][tm] + 1e-7)
        cov_t_cal = (y_ns[r_indices][tm] >= q10_cal_ns[r_indices][tm] - 1e-7) & (y_ns[r_indices][tm] <= q90_cal_ns[r_indices][tm] + 1e-7)
        top1_hit_raw += int(cov_t_raw.sum())
        top1_hit_cal += int(cov_t_cal.sum())
        top1_tot += int(tm.sum())

        pos_m = mask & (y_ns > 0)
        if pos_m.any():
            yp = y_ns[pos_m]
            p10_c = np.clip(transform.scale_ns * np.expm1(np.clip(qz[..., 0] - delta_pos, -8.0, 12.0)), 0.0, None)[pos_m]
            p90_c = np.clip(transform.scale_ns * np.expm1(np.clip(qz[..., 2] + delta_pos, -8.0, 12.0)), 0.0, None)[pos_m]
            cov_pos_raw += int(((yp >= q_raw_ns[..., 0][pos_m] - 1e-7) & (yp <= q_raw_ns[..., 2][pos_m] + 1e-7)).sum())
            cov_pos_cal += int(((yp >= p10_c - 1e-7) & (yp <= p90_c + 1e-7)).sum())
            w_pos_cal_sum += float((p90_c - p10_c).sum())
            tot_pos_n += len(yp)

        # Path-level CI on first 3 layouts per family
        if path_eval and li < 3:
            paths = extract_top_paths_from_layout(row["timing_route_nodes_path"], row["timing_route_net_edges_path"])
            M = 512
            z_lat = rng.standard_normal((M, 1))
            for arc_ids in paths:
                if not mask[arc_ids].all():
                    continue
                ch_idx = np.argmax(y_ns[arc_ids], axis=1)
                a_idx = np.asarray(arc_ids)
                true_sum_ps = float(y_ns[a_idx, ch_idx].sum()) * 1000.0
                q10_e = qz[a_idx, ch_idx, 0] - delta_pos
                q50_e = qz[a_idx, ch_idx, 1]
                q90_e = qz[a_idx, ch_idx, 2] + delta_pos
                sig_lo = np.maximum((q50_e - q10_e) / Z_80, 1e-4)
                sig_hi = np.maximum((q90_e - q50_e) / Z_80, 1e-4)

                # Independent vs Correlated split-normal MC draws in z-space
                u_ind = rng.standard_normal((M, len(a_idx)))
                u_corr = math.sqrt(rho) * z_lat + math.sqrt(1.0 - rho) * rng.standard_normal((M, len(a_idx)))
                for u, is_corr in ((u_ind, False), (u_corr, True)):
                    z_draw = q50_e[None, :] + np.where(u >= 0, u * sig_hi[None, :], u * sig_lo[None, :])
                    d_draw = np.clip(transform.scale_ns * np.expm1(np.clip(z_draw, -8.0, 12.0)), 0.0, None)
                    p_sums = d_draw.sum(axis=1) * 1000.0
                    p10_s, p90_s = np.quantile(p_sums, [0.1, 0.9])
                    hit = int((true_sum_ps >= p10_s - 1e-4) and (true_sum_ps <= p90_s + 1e-4))
                    if is_corr:
                        path_corr_cov += hit
                        path_corr_w += float(p90_s - p10_s)
                    else:
                        path_ind_cov += hit
                        path_ind_w += float(p90_s - p10_s)
                path_n += 1

    return {
        "layouts": len(rows),
        "p50_mae_ps": 1000.0 * p50_abs_err / tot_n,
        "p50_r2": 1.0 - p50_sq_err / truth_m2,
        "p50_top1_recall": p50_top1_hits / p50_top1_k,
        "raw_cov_80": cov_raw / tot_n,
        "cal_cov_80": cov_cal / tot_n,
        "raw_width_ps": 1000.0 * w_raw_sum / tot_n,
        "cal_width_ps": 1000.0 * w_cal_sum / tot_n,
        "pos_raw_cov_80": cov_pos_raw / tot_pos_n if tot_pos_n else None,
        "pos_cal_cov_80": cov_pos_cal / tot_pos_n if tot_pos_n else None,
        "pos_cal_width_ps": 1000.0 * w_pos_cal_sum / tot_pos_n if tot_pos_n else None,
        "top1_raw_cov_80": top1_hit_raw / top1_tot,
        "top1_cal_cov_80": top1_hit_cal / top1_tot,
        "path_count": path_n,
        "path_ind_cov_80": path_ind_cov / path_n if path_n else None,
        "path_ind_width_ps": path_ind_w / path_n if path_n else None,
        "path_corr_cov_80": path_corr_cov / path_n if path_n else None,
        "path_corr_width_ps": path_corr_w / path_n if path_n else None,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train-manifest", type=Path, required=True)
    p.add_argument("--val-manifest", type=Path, required=True)
    p.add_argument("--eval-manifest", type=Path, action="append", required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--layout-cache-dir", type=Path, required=True)
    p.add_argument("--context-cache-dir", type=Path, required=True)
    p.add_argument("--context-checkpoint", type=Path, required=True)
    p.add_argument("--gen-cache-dir", type=Path, default=None)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--batch-edges", type=int, default=32768)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    device = setup(args.seed, args.device)
    tr_rows = select_rows(read_manifest(args.train_manifest), "train")
    va_rows = select_rows(read_manifest(args.val_manifest), "val")
    cond_ckpt_sha = sha256(args.context_checkpoint)

    gen_meta = None
    scale_dims = [("raw", POOL_FEATURES * 11), ("c64", POOL_FEATURES * 128)]
    if args.gen_cache_dir is not None:
        gs = json.loads((args.gen_cache_dir / "gen_cong_summary.json").read_text())
        gen_meta = {k: gs[k] for k in ("sampler_tag", "ldm_ckpt_sha256", "vae_sha256")}
        scale_dims.append(("gen", POOL_FEATURES * 2))
    ctx_dim = sum(d for _, d in scale_dims)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = args.output_dir / "checkpoint.pt"

    if ckpt_path.is_file() and (args.output_dir / "calibration.json").is_file():
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        transform = TargetTransform(**ckpt["target_transform"])
        model = QuantileGraphTimingNet(**ckpt["model_kwargs"]).to(device)
        model.load_state_dict(ckpt["state_dict"])
        calib = json.loads((args.output_dir / "calibration.json").read_text())
    else:
        # Fit train median positive scale & train_max_fanout
        rng = np.random.default_rng(args.seed)
        pos_s, max_fo = [], 0
        for row in tr_rows:
            lay = load_cached_layout(row, "keep", "mask", "route", "route", args.layout_cache_dir)
            max_fo = max(max_fo, int(lay.arc_features[:, 6].max()))
            y = lay.labels_ns.numpy()[lay.label_mask.numpy()]
            yp = y[y > 0]
            if len(tr_rows) > 400 and len(yp) > 3000:
                yp = yp[rng.choice(len(yp), size=3000, replace=False)]
            pos_s.append(yp)
        scale_ns = float(np.median(np.concatenate(pos_s)))
        transform = TargetTransform("log1p", scale_ns)

        model_kwargs = dict(width=args.width, layers=args.layers, context_dim=ctx_dim,
                            context_proj_dim=64, context_scale_dims=scale_dims, max_fanout=max_fo)
        model = QuantileGraphTimingNet(**model_kwargs).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=args.lr)

        best_val = math.inf
        for ep in range(1, args.epochs + 1):
            t0 = time.monotonic()
            model.train(True)
            tr_l, tr_n = 0.0, 0
            for idx in rng.permutation(len(tr_rows)):
                row = tr_rows[idx]
                lay = load_cached_layout(row, "keep", "mask", "route", "route", args.layout_cache_dir)
                maps = load_spatial_maps(row, cond_ckpt_sha, args.context_cache_dir, args.gen_cache_dir, gen_meta, device)
                sampler = ArcSpatialSampler(maps, lay.context_frame, points=7)
                batch = lay.batch(np.arange(len(lay.labels_ns)), device, with_context=True)
                cnt = int(batch.mask.sum())
                opt.zero_grad(set_to_none=True)
                states = model.encode(batch.nodes, batch.edge_index, batch.arcs)
                d_states = states.detach().requires_grad_()
                for start in range(0, len(batch.arcs), args.batch_edges):
                    sec = slice(start, start + args.batch_edges)
                    m = batch.mask[sec]
                    if not m.any():
                        continue
                    edges = batch.edge_index[:, sec]
                    ctx = sampler.sample(batch.context_xy[edges[0]], batch.context_xy[edges[1]])
                    qp = model.decode(d_states, edges, batch.arcs[sec], ctx)
                    loss_c = pinball_loss(qp[m], transform.forward(batch.labels[sec][m]))
                    tr_l += float(loss_c.detach())
                    (loss_c / cnt).backward()
                states.backward(d_states.grad)
                opt.step()
                tr_n += cnt

            model.train(False)
            va_l, va_n = 0.0, 0
            with torch.no_grad():
                for row in va_rows:
                    lay = load_cached_layout(row, "keep", "mask", "route", "route", args.layout_cache_dir)
                    qz = predict_quantiles_z(model, lay, row, cond_ckpt_sha, args.context_cache_dir,
                                             args.gen_cache_dir, gen_meta, device, args.batch_edges)
                    m = lay.label_mask.numpy()
                    yz = np.log1p(lay.labels_ns.numpy()[m] / scale_ns)
                    qp = torch.from_numpy(qz[m])
                    va_l += float(pinball_loss(qp, torch.from_numpy(yz)))
                    va_n += int(m.sum())
            va_avg = va_l / va_n
            if va_avg < best_val:
                best_val = va_avg
                torch.save({"model_kwargs": model_kwargs, "state_dict": model.state_dict(),
                            "target_transform": vars(transform), "epoch": ep, "seed": args.seed,
                            "with_gen_var": args.gen_cache_dir is not None}, ckpt_path)
            print(f"epoch={ep:02d} train_pinball={tr_l/tr_n:.6f} val_pinball={va_avg:.6f} ({time.monotonic()-t0:.1f}s)", flush=True)

        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        calib = calibrate_cqr_and_corr(model, va_rows, transform, args, cond_ckpt_sha, gen_meta, device)
        write_json(args.output_dir / "calibration.json", calib)

    model.eval()
    rows_out = []
    for em in args.eval_manifest:
        erows = [r for r in read_manifest(em) if r["split"] in ("val", "test")]
        fam = em.stem.replace("_manifest", "")
        res = evaluate_family(model, erows, transform, calib, args, cond_ckpt_sha, gen_meta, device)
        rows_out.append({"family": fam, "split": erows[0]["split"], **res})
        print(f"[EVAL {fam}] P50_MAE={res['p50_mae_ps']:.3f}ps R2={res['p50_r2']:.4f} | "
              f"cov80 raw={res['raw_cov_80']:.3f} cal={res['cal_cov_80']:.3f} (width={res['cal_width_ps']:.2f}ps) | "
              f"top1_cov={res['top1_cal_cov_80']:.3f} | path_ind={res['path_ind_cov_80']} path_corr={res['path_corr_cov_80']}", flush=True)

    write_csv(args.output_dir / "uncertainty_summary.csv", rows_out[0].keys(), rows_out)
    write_json(args.output_dir / "uncertainty_summary.json", {"calibration": calib, "families": rows_out})


if __name__ == "__main__":
    main()
