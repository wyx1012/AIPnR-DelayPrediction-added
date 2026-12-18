#!/usr/bin/env python3
"""Export `test_8020` predictions for already-trained N14 80/20 s42 checkpoints on 24 GiB GPU."""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.nn.functional as F

import src.timing.hetero_dag_model as hdm
from src.timing.runtime import setup
from src.timing.unified_timing import build_parser, train_and_eval


def _patched_edge_mlp_chunked(mlp, h_u_src, h_u_dst, e_attr, u_idx, v_idx, chunk_size=750_000):
    n_edges = len(u_idx)
    if n_edges <= chunk_size:
        return mlp(torch.cat((h_u_src[u_idx], h_u_dst[v_idx], e_attr), dim=-1))
    parts = []
    for s in range(0, n_edges, chunk_size):
        sec = slice(s, s + chunk_size)
        parts.append(mlp(torch.cat((h_u_src[u_idx[sec]], h_u_dst[v_idx[sec]], e_attr[sec]), dim=-1)))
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


def main():
    hdm._edge_mlp_chunked = _patched_edge_mlp_chunked
    hdm.HeteroBidirV2Block._net_dir_proj = _patched_net_dir_proj
    hdm.HeteroBidirV2Block._cell_dir_proj = _patched_cell_dir_proj

    p5 = "reproduction/timing/phase5_unified"
    for smode, extra in [
        ("none", []),
        (
            "cond_gen",
            [
                "--context-checkpoint",
                "reproduction/test_eval/checkpoints/n14_cong_control/ldm_Cong_control_best_gen.pt",
                "--context-cache-dir",
                "reproduction/timing/phase3_full5080/cache/conditioner",
                "--gen-cache-dir",
                "reproduction/timing/phase4_uncertainty/cache/gen_cong",
            ],
        ),
    ]:
        argv = [
            "--model-version", "v2", "--vnode-gate",
            "--manifest", f"{p5}/splits_8020/train_8020.csv",
            "--manifest", f"{p5}/splits_8020/val_8020.csv",
            "--eval-manifest", f"{p5}/splits_8020/test_8020.csv",
            "--output-dir", f"{p5}/n14_8020/unified_v2_{smode}_s42",
            "--spatial-mode", smode, "--residual-mode", "elmore",
            "--layout-cache-dir", "reproduction/timing/phase3_full5080/cache/layouts",
            "--topo-cache-dir", f"{p5}/cache/topo_n14",
            "--path-cache-dir", f"{p5}/cache/paths_n14",
            "--epochs", "12", "--width", "64", "--layers", "2",
            "--batch-edges", "32768", "--lr", "0.001", "--w-tail", "2.0", "--smooth-beta", "0.25",
            "--seed", "42", "--export-predictions", "--eval-only",
        ] + extra
        print(f"[EXPORT_S42] {smode}", flush=True)
        args = build_parser().parse_args(argv)
        setup(args.seed, "cuda:0")
        train_and_eval(args)
    print("EXPORT_S42_CATFREE_DONE", flush=True)


if __name__ == "__main__":
    main()
