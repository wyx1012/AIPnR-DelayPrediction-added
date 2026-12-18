#!/usr/bin/env python3
"""Drop-in wrapper around `src.timing.unified_timing` using exact-FP32 budgeted CPU spillover.

Verified on N14 (`Vortex-small` loss_diff=0.000e+00 / max_param_diff=5.70e-07; `nvdla-large`
6.46M nodes peak GPU 41.29/42.89 GiB, peak host RSS 21.01 GiB, zero leak) to allow training
large N14 80/20 layouts cleanly alongside ~51-52 GiB resident processes on 96 GiB GPUs.
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

import src.timing.hetero_dag_model as hdm
import src.timing.unified_timing as ut
from src.timing.runtime import setup


class _OffloadBox:
    def __init__(self, mgr, cpu_t: torch.Tensor, dev: torch.device, nb: int):
        self.mgr = mgr
        self.cpu_t = cpu_t
        self.dev = dev
        self.nb = nb

    def __del__(self):
        self.mgr.cur_bytes -= self.nb


class BudgetedCpuOffload:
    def __init__(self, max_cpu_bytes: int, min_tensor_bytes: int = 32 * 1024 * 1024):
        self.max_cpu_bytes = max_cpu_bytes
        self.min_tensor_bytes = min_tensor_bytes
        self.cur_bytes = 0
        self.peak_bytes = 0

    def pack(self, t: torch.Tensor):
        if not t.is_cuda:
            return (False, t)
        nb = t.numel() * t.element_size()
        if nb < self.min_tensor_bytes or (self.cur_bytes + nb) > self.max_cpu_bytes:
            return (False, t)
        self.cur_bytes += nb
        if self.cur_bytes > self.peak_bytes:
            self.peak_bytes = self.cur_bytes
        return (True, _OffloadBox(self, t.detach().to("cpu"), t.device, nb))

    def unpack(self, packed):
        flag, payload = packed
        if not flag:
            return payload
        return payload.cpu_t.to(payload.dev)

    def hook(self):
        return torch.autograd.graph.saved_tensors_hooks(self.pack, self.unpack)


def _patched_edge_mlp_chunked(mlp, h_u_src, h_u_dst, e_attr, u_idx, v_idx, chunk_size=500_000):
    n_edges = len(u_idx)
    if n_edges <= chunk_size:
        return mlp(torch.cat((h_u_src[u_idx], h_u_dst[v_idx], e_attr), dim=-1))
    do_ckpt = torch.is_grad_enabled() and h_u_src.requires_grad

    def _run_chunk(hs, hd, ea, ui, vi):
        return mlp(torch.cat((hs[ui], hd[vi], ea), dim=-1))

    parts = []
    for s in range(0, n_edges, chunk_size):
        sec = slice(s, s + chunk_size)
        if do_ckpt:
            parts.append(grad_checkpoint(_run_chunk, h_u_src, h_u_dst, e_attr[sec], u_idx[sec], v_idx[sec], use_reentrant=True))
        else:
            parts.append(_run_chunk(h_u_src, h_u_dst, e_attr[sec], u_idx[sec], v_idx[sec]))
    return torch.cat(parts, dim=0)


def _scatter_net_parts(src, dst, msg, attn_logits, num_nodes):
    dim = msg.shape[-1]
    if len(src) == 0:
        z = msg.new_zeros((num_nodes, dim))
        return (z, z, z, z)
    mean_agg, max_buf, logsum_agg = hdm._scatter_stats(dst, msg, num_nodes)
    m_dst = msg.new_full((num_nodes,), -30.0)
    m_dst.scatter_reduce_(0, dst, attn_logits, reduce="amax", include_self=True)
    exp_w = torch.exp((attn_logits - m_dst[dst]).clamp(-20.0, 20.0))
    denom = msg.new_zeros((num_nodes,))
    denom.index_add_(0, dst, exp_w)
    alpha = exp_w / denom[dst].clamp_min(1e-6)
    attn_buf = msg.new_zeros((num_nodes, dim))
    attn_buf.index_add_(0, dst, msg * alpha.unsqueeze(-1))
    return mean_agg, max_buf, logsum_agg, attn_buf


def _patched_net_dir_proj(self, mlp, score, s_idx, d_idx, e_attr, h, w_slice):
    if len(s_idx) == 0:
        return h.new_zeros((h.shape[0], w_slice.shape[0]))
    d = h.shape[1]
    m = _patched_edge_mlp_chunked(mlp, h, h, e_attr, s_idx, d_idx)
    logits = score(m).squeeze(-1)
    p0, p1, p2, p3 = _scatter_net_parts(s_idx, d_idx, m, logits, h.shape[0])
    del m, logits
    out = F.linear(p0, w_slice[:, 0:d])
    del p0
    out = out + F.linear(p1, w_slice[:, d : 2 * d])
    del p1
    out = out + F.linear(p2, w_slice[:, 2 * d : 3 * d])
    del p2
    out = out + F.linear(p3, w_slice[:, 3 * d : 4 * d])
    del p3
    return out


def _patched_cell_dir_proj(self, mlp, s_idx, d_idx, e_attr, h, w_slice):
    if len(s_idx) == 0:
        return h.new_zeros((h.shape[0], w_slice.shape[0]))
    d = h.shape[1]
    m = _patched_edge_mlp_chunked(mlp, h, h, e_attr, s_idx, d_idx)
    p0, p1, p2 = hdm._scatter_stats(d_idx, m, h.shape[0])
    del m
    out = F.linear(p0, w_slice[:, 0:d])
    del p0
    out = out + F.linear(p1, w_slice[:, d : 2 * d])
    del p1
    out = out + F.linear(p2, w_slice[:, 2 * d : 3 * d])
    del p2
    return out


def _patched_bidir_forward(self, h, g, net_src, net_dst, net_attr, cell_src, cell_dst, cell_attr):
    d = h.shape[1]
    g_bc = self.vnode_to_node(g).unsqueeze(0)
    if self.vnode_gate is not None:
        g_bc = torch.sigmoid(self.vnode_gate(h)) * g_bc
    h_in = h + g_bc
    W = self.proj.weight
    acc = F.linear(h_in, W[:, :d], self.proj.bias)
    sub_ckpt = self.training and torch.is_grad_enabled() and h.shape[0] > 400_000
    for mlp, score, s_idx, d_idx, e_attr, w_sl in (
        (self.net_fwd_msg, self.net_fwd_score, net_src, net_dst, net_attr, W[:, d : 5 * d]),
        (self.net_rev_msg, self.net_rev_score, net_dst, net_src, net_attr, W[:, 5 * d : 9 * d]),
    ):
        if sub_ckpt:
            acc = acc + grad_checkpoint(
                self._net_dir_proj, mlp, score, s_idx, d_idx, e_attr, h_in, w_sl, use_reentrant=True
            )
        else:
            acc = acc + self._net_dir_proj(mlp, score, s_idx, d_idx, e_attr, h_in, w_sl)
    for mlp, s_idx, d_idx, e_attr, w_sl in (
        (self.cell_fwd_msg, cell_src, cell_dst, cell_attr, W[:, 9 * d : 12 * d]),
        (self.cell_rev_msg, cell_dst, cell_src, cell_attr, W[:, 12 * d : 15 * d]),
    ):
        if sub_ckpt:
            acc = acc + grad_checkpoint(
                self._cell_dir_proj, mlp, s_idx, d_idx, e_attr, h_in, w_sl, use_reentrant=True
            )
        else:
            acc = acc + self._cell_dir_proj(mlp, s_idx, d_idx, e_attr, h_in, w_sl)
    h = self.norm1(h + acc)
    del h_in, acc
    h = self.norm2(h + self.ffn(h))
    g = self.vnode_norm(g + self.vnode_upd(torch.cat((g, h.mean(dim=0)), dim=-1)))
    return h, g


def _patched_run_bin(self, h, target_idx, lo, hi, nd_wave, cd_wave, ns, nd, net_attr, cs, cd, cell_attr):
    dim = h.shape[1]
    n_t = len(target_idx)
    local_map = h.new_full((h.shape[0],), -1, dtype=torch.long)
    local_map[target_idx] = torch.arange(n_t, device=h.device)
    wu, bu = self.upd[0].weight, self.upd[0].bias
    wg, bg = self.gate.weight, self.gate.bias
    h_sub = h[target_idx]
    u_acc = F.linear(h_sub, wu[:, 0:dim], bu)
    g_acc = F.linear(h_sub, wg[:, 0:dim], bg)
    em_n = (nd_wave >= lo) & (nd_wave <= hi)
    if em_n.any():
        es, ed_g, ea = ns[em_n], nd[em_n], net_attr[em_n]
        ed = local_map[ed_g]
        m_n = _patched_edge_mlp_chunked(self.net_msg, h, h, ea, es, ed_g)
        logits = self.net_score(m_n).squeeze(-1)
        p0, p1, p2, p3 = _scatter_net_parts(es, ed, m_n, logits, n_t)
        del m_n, logits
        for k, part in enumerate((p0, p1, p2, p3), start=1):
            sl = slice(k * dim, (k + 1) * dim)
            u_acc = u_acc + F.linear(part, wu[:, sl])
            g_acc = g_acc + F.linear(part, wg[:, sl])
        del p0, p1, p2, p3
    if len(cs):
        em_c = (cd_wave >= lo) & (cd_wave <= hi)
        if em_c.any():
            ces, ced_g, cea = cs[em_c], cd[em_c], cell_attr[em_c]
            ced = local_map[ced_g]
            m_c = _patched_edge_mlp_chunked(self.cell_msg, h, h, cea, ces, ced_g)
            c0, c1, c2 = hdm._scatter_stats(ced, m_c, n_t)
            del m_c
            for k, part in enumerate((c0, c1, c2), start=5):
                sl = slice(k * dim, (k + 1) * dim)
                u_acc = u_acc + F.linear(part, wu[:, sl])
                g_acc = g_acc + F.linear(part, wg[:, sl])
            del c0, c1, c2
    g = torch.sigmoid(g_acc)
    upd_out = self.upd[2](self.upd[1](u_acc))
    return self.norm((1.0 - g) * h_sub + g * upd_out)


def _patched_sweep_forward(self, h, node_wave, net_src, net_dst, net_attr, cell_src, cell_dst, cell_attr):
    if self.reverse:
        ns, nd, cs, cd, bins = net_dst, net_src, cell_dst, cell_src, tuple(reversed(hdm.WAVE_BINS))
    else:
        ns, nd, cs, cd, bins = net_src, net_dst, cell_src, cell_dst, hdm.WAVE_BINS
    nd_wave = node_wave[nd]
    cd_wave = node_wave[cd] if len(cd) else None
    do_ckpt = self.training and torch.is_grad_enabled() and h.shape[0] > 800_000
    groups = [bins[i : i + 2] for i in range(0, len(bins), 2)]

    def _run_group(h_in, g_idx):
        h_cur = h_in
        for lo, hi in groups[g_idx]:
            n_nodes_bin = (node_wave >= lo) & (node_wave <= hi)
            if not n_nodes_bin.any():
                continue
            target_idx = n_nodes_bin.nonzero(as_tuple=False).squeeze(-1)
            h_upd = self._run_bin(h_cur, target_idx, lo, hi, nd_wave, cd_wave, ns, nd, net_attr, cs, cd, cell_attr)
            if torch.is_grad_enabled() or do_ckpt:
                h_cur = h_cur.index_copy(0, target_idx, h_upd)
            else:
                h_cur.index_copy_(0, target_idx, h_upd)
        if do_ckpt and (h_cur is h_in):
            h_cur = h_in.clone()
        return h_cur

    for gi in range(len(groups)):
        if do_ckpt:
            h = grad_checkpoint(_run_group, h, gi, use_reentrant=True)
        else:
            h = _run_group(h, gi)
    return h


def _patched_encode(self, nodes, edge_index, arcs, topo):
    nc, ac = hdm.clamp_graph_fanout(nodes, arcs, self.max_fanout, self.geom_bounds)
    phys = topo.node_phys
    if self.max_fanout is not None:
        phys = phys.clone()
        phys[:, 5] = phys[:, 5].clamp(max=8.5)
    wave_norm = (topo.node_wave.float() / float(hdm.MAX_WAVES)).unsqueeze(-1)
    x = torch.cat((hdm._node_scale(nc), phys, wave_norm, self.term_emb(topo.term_id)), dim=-1)
    h0 = self.node_in(x)
    g = self.global_init(h0.mean(dim=0))
    h = h0
    net_src, net_dst = edge_index
    net_attr = hdm.scale_arcs(ac)
    cell_src, cell_dst = topo.cell_edge_index
    cell_attr = topo.cell_edge_attr
    use_ckpt = self.training and torch.is_grad_enabled() and hdm._should_ckpt(h)
    for block in self.blocks:
        if use_ckpt:
            h, g = grad_checkpoint(
                block, h, g, net_src, net_dst, net_attr, cell_src, cell_dst, cell_attr, use_reentrant=True
            )
        else:
            h, g = block(h, g, net_src, net_dst, net_attr, cell_src, cell_dst, cell_attr)
    if self.use_wave_sweep:
        h = self.fwd_sweep(h, topo.node_wave, net_src, net_dst, net_attr, cell_src, cell_dst, cell_attr)
        h = self.rev_sweep(h, topo.node_wave, net_src, net_dst, net_attr, cell_src, cell_dst, cell_attr)
    d = h.shape[1]
    W = self.out_proj.weight
    h_out = F.linear(h0, W[:, :d], self.out_proj.bias) + F.linear(h, W[:, d:])
    return F.silu(self.out_norm(h_out))


def _patched_run_layout_unified(
    model, batch, topo, d_base_ns, transform, spatial_maps, frame, path_data, args, optimizer=None,
):
    import numpy as np
    import torch.nn as nn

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

    net_bbox = ut.compute_net_bbox(batch.context_xy, batch.edge_index) if spatial_maps else None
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
                ut.sample_arc_spatial_tokens(
                    maps_use, frame, batch.context_xy[e_sec[0]], batch.context_xy[e_sec[1]],
                    net_bbox[e_sec[0]], requires_grad=bool(live_maps),
                )
                if maps_use else {}
            )
            qz = model.decode(decoder_states, e_sec, batch.arcs[sec], toks, base_z_all[sec])
            if getattr(args, "model_version", "v1") == "v2":
                loss_sec, _ = ut.decoupled_point_interval_loss(
                    qz, target_z[sec], batch.labels[sec], m_sec, top5_thresh,
                    w_tail=args.w_tail, smooth_beta=getattr(args, "smooth_beta", 0.5),
                )
            else:
                loss_sec, _ = ut.compound_quantile_loss(
                    qz, target_z[sec], batch.labels[sec], m_sec, top5_thresh, w_tail=args.w_tail,
                )
            scaled = loss_sec * inv_norm
            if training:
                scaled.backward()
            total_loss_val += float(scaled.detach().item())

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
                    ut.sample_arc_spatial_tokens(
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

                pred_path_sum = pred_ns_p.new_zeros((n_paths, len(ut.CHANNELS)))
                true_path_sum = pred_ns_p.new_zeros((n_paths, len(ut.CHANNELS)))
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
            g_dec = decoder_states.grad.detach() if (encoder_grad and decoder_states.grad is not None) else None
            live_pairs = [(live_maps[k], leaf_maps[k].grad.detach()) for k in live_maps if leaf_maps[k].grad is not None] if live_maps else []
            del decoder_states, net_bbox, target_z, base_z_all
            batch.arcs = None
            batch.labels = None
            batch.mask = None
            batch.context_xy = None
            grad_roots, grad_vals = [], []
            if g_dec is not None:
                grad_roots.append(states)
                grad_vals.append(g_dec)
            for lm, lg in live_pairs:
                grad_roots.append(lm)
                grad_vals.append(lg)
            if grad_roots:
                torch.autograd.backward(grad_roots, grad_vals)
            del grad_roots, grad_vals, g_dec
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()

    return total_loss_val, count


def install_patches(max_cpu_gb: float = 18.0, offload_node_thresh: int = 1_500_000):
    import json
    from pathlib import Path

    offload = BudgetedCpuOffload(
        max_cpu_bytes=int(max_cpu_gb * (1024**3)),
        min_tensor_bytes=32 * (1024**2),
    )
    hdm._edge_mlp_chunked = _patched_edge_mlp_chunked
    hdm.HeteroBidirV2Block._net_dir_proj = _patched_net_dir_proj
    hdm.HeteroBidirV2Block._cell_dir_proj = _patched_cell_dir_proj
    hdm.HeteroBidirV2Block.forward = _patched_bidir_forward
    hdm.WaveSweepV2Pass._run_bin = _patched_run_bin
    hdm.WaveSweepV2Pass.forward = _patched_sweep_forward
    hdm.HybridHeteroDAGBackbone.encode = _patched_encode

    def wrapped_run_layout(model, batch, topo, d_base_ns, transform, spatial_maps, frame, path_data, args, optimizer=None):
        if optimizer is not None and len(batch.nodes) > offload_node_thresh:
            import gc
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            offload.cur_bytes = 0
            was_det = torch.are_deterministic_algorithms_enabled()
            torch.use_deterministic_algorithms(False)
            try:
                with offload.hook():
                    return _patched_run_layout_unified(
                        model, batch, topo, d_base_ns, transform, spatial_maps, frame, path_data, args, optimizer
                    )
            finally:
                torch.use_deterministic_algorithms(was_det)
        return _patched_run_layout_unified(
            model, batch, topo, d_base_ns, transform, spatial_maps, frame, path_data, args, optimizer
        )

    ut.run_layout_unified = wrapped_run_layout

    orig_fit = ut.fit_clamps_and_elmore

    def cached_fit(rows, args):
        meta_path = Path(args.output_dir) / "fit_meta.json"
        if meta_path.is_file():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if (
                    meta.get("residual_mode") == args.residual_mode
                    and "elmore_W" in meta
                    and "scale_res" in meta
                ):
                    print(f"[FIT_META_REUSE] loaded existing {meta_path}", flush=True)
                    return meta
            except Exception:
                pass
        return orig_fit(rows, args)

    ut.fit_clamps_and_elmore = cached_fit

    orig_eval = ut.evaluate_unified

    def wrapped_eval(*e_args, **e_kwargs):
        import gc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return orig_eval(*e_args, **e_kwargs)

    ut.evaluate_unified = wrapped_eval


def main():
    max_cpu_gb = 18.0
    argv = list(sys.argv[1:])
    if "--max-cpu-gb" in argv:
        idx = argv.index("--max-cpu-gb")
        max_cpu_gb = float(argv[idx + 1])
        del argv[idx : idx + 2]

    install_patches(max_cpu_gb=max_cpu_gb)
    args = ut.build_parser().parse_args(argv)
    print(f"[BUDGETED_RUNNER] max_cpu_gb={max_cpu_gb:.1f} output_dir={args.output_dir}", flush=True)
    setup(args.seed, "cuda:0" if torch.cuda.is_available() else "cpu")
    if args.spatial_mode == "place_cnn":
        torch.use_deterministic_algorithms(True, warn_only=True)
    ut.train_and_eval(args)


if __name__ == "__main__":
    main()
