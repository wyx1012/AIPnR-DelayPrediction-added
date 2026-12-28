#!/usr/bin/env python3
"""P1 (Fast Outer-by-Layout): Per-edge physical bucketing comparing SupCond_4688 vs CLD_4688 on N14 Unseen-3.

Loads each of the 105 Unseen-3 layouts, topology, net_bbox, and both spatial caches ONCE,
then evaluates all 18 checkpoints ({512, 1024, 5069} x {42, 43, 44} x {SupCond_4688, CLD_4688}).
Writes:
  - p1_bucketing_per_layout.csv (enables exact layout-level paired bootstrap 95% CIs)
  - p1_bucketing_per_seed.csv
  - p1_bucketing_summary.csv
"""
from __future__ import annotations

import csv
import gc
import json
import os
import pathlib
import statistics
import time

import numpy as np
import torch

from src.timing.ablation_models import ResidualTransform
from src.timing.layout_cache import load_cached_layout
from src.timing.hetero_dag_model import load_or_build_topology
from src.timing.runtime import read_manifest
from src.timing.unified_timing import (
    UnifiedContextManager,
    compute_net_bbox,
    create_unified_model,
    layout_d_base,
    sample_arc_spatial_tokens,
)

ROOT = pathlib.Path(os.environ.get("DIFFTIMING_ROOT", pathlib.Path(__file__).resolve().parents[2]))
P5 = ROOT / "reproduction/timing/phase5_unified"
OUT = P5 / "step6_iccad_closure"
LAYOUT_N14 = ROOT / "reproduction/timing/phase3_full5080/cache/layouts"
TOPO_N14 = P5 / "cache/topo_n14"
MDIR = ROOT / "reproduction/timing/phase3_full5080/manifests"

SUP_CKPT = P5 / "step2_supervised_cond/ckpt/sup_Cong_control_best.pt"
SUP_CACHE = P5 / "step2_supervised_cond/cond_cache"
CLD4688_CKPT = P5 / "step5_p0_closure/ckpt/ldm_Cong_4688_best_gen.pt"
CLD4688_CACHE = P5 / "step5_p0_closure/cond_cache_4688"

FAMS = ["nvdla-small", "nvdla-large", "openc910-1"]
SCALES = [512, 1024, 5069]
SEEDS = [42, 43, 44]
ARMS = ["SupCond_4688", "CLD_4688"]

BUCKET_SPECS = {
    "wirelength": ["0-10um", "10-30um", "30-66.53um", ">66.53um"],
    "fanout": ["fo=1", "fo=2-4", "fo=5-16", "fo>16"],
    "congestion": ["0-0.25", "0.25-0.50", "0.50-0.75", "0.75+"],
    "delay_regime": ["all_zero", "(0,10]ps", "(10,50]ps", ">50ps"],
    "zero_split": ["all_zero", "non_zero"],
}


def resolve_run_dir(arm: str, scale: int, seed: int) -> pathlib.Path:
    if arm == "SupCond_4688":
        return P5 / f"step4_p2_1_data_efficiency/runs/s{seed}_n{scale}_sup_cond"
    if arm == "CLD_4688":
        if scale in (512, 1024):
            return P5 / f"step5_p0_closure/p2_1_cld4688/s{seed}_n{scale}_cld4688"
        return P5 / f"step5_p0_closure/full5069_cld4688/s{seed}_v2_cld4688"
    raise ValueError(arm)


def load_models(scale_channels: dict, device: torch.device):
    models = []
    for scale in SCALES:
        for seed in SEEDS:
            for arm in ARMS:
                run_dir = resolve_run_dir(arm, scale, seed)
                ckpt = torch.load(run_dir / "checkpoint_best.pt", map_location=device, weights_only=False)
                fit_meta = ckpt["fit_meta"]
                c_args = ckpt["args"]
                m = create_unified_model(
                    ckpt.get("model_version", "v2"),
                    width=int(c_args.get("width", 64)),
                    layers=int(c_args.get("layers", 2)),
                    scale_channels=scale_channels,
                    max_fanout=fit_meta["max_fanout"],
                    geom_bounds=fit_meta["geom_bounds"],
                    place_cnn_ch=None,
                    use_wave_sweep=not bool(c_args.get("no_wave_sweep", False)),
                    attn_dim=int(c_args.get("attn_dim", 48)),
                    use_vnode_gate=bool(c_args.get("vnode_gate", True)),
                ).to(device)
                m.load_state_dict(ckpt["model"])
                m.eval()
                models.append({
                    "arm": arm, "scale": scale, "seed": seed,
                    "run_dir": run_dir, "model": m,
                    "fit_meta": fit_meta,
                    "transform": ResidualTransform(scale_ns=float(fit_meta["scale_res"])),
                })
    return models


@torch.inference_mode()
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[P1_BUCKET_FAST_START {time.strftime('%Y-%m-%d %H:%M:%S')}] device={device}", flush=True)
    t_all = time.monotonic()

    sup_ctx = UnifiedContextManager("cond_full", "n14", SUP_CKPT, SUP_CACHE, None, None, device, keep_in_memory=False)
    cld_ctx = UnifiedContextManager("cond_full", "n14", CLD4688_CKPT, CLD4688_CACHE, None, None, device, keep_in_memory=False)
    models = load_models(sup_ctx.scale_channels, device)
    print(f"[MODELS_LOADED] n={len(models)} ({time.monotonic()-t_all:.1f}s)", flush=True)

    # All checkpoints share identical train-only fit_meta for elmore_W / clamps
    shared_meta = models[0]["fit_meta"]
    batch_edges = 32768
    per_layout_rows = []
    per_seed_rows = []

    for fam in FAMS:
        tfam = time.monotonic()
        rows = read_manifest(MDIR / f"{fam}.csv")
        # accumulators[(arm, scale, seed)][dim][bucket] = [err_sum_ps, scnt, acnt]
        fam_acc = {
            (m["arm"], m["scale"], m["seed"]): {
                d: {b: [0.0, 0, 0] for b in bl} for d, bl in BUCKET_SPECS.items()
            }
            for m in models
        }
        fam_ov = {(m["arm"], m["scale"], m["seed"]): [0.0, 0] for m in models}

        for li, row in enumerate(rows, 1):
            tlay = time.monotonic()
            sid = row["sample_id"]
            lay = load_cached_layout(row, "keep", "mask", "route", "route", LAYOUT_N14)
            topo = load_or_build_topology(row, lay, TOPO_N14, stage="route")
            batch = lay.batch(np.arange(len(lay.labels_ns)), device, with_context=True)
            td = topo.to(device)
            net_bbox = compute_net_bbox(batch.context_xy, batch.edge_index)
            sup_maps = sup_ctx.prepare(row, place_cnn=None, training=False)
            cld_maps = cld_ctx.prepare(row, place_cnn=None, training=False)

            d_base_np = layout_d_base(lay, topo, shared_meta)
            d_base_t = torch.from_numpy(d_base_np).to(device)

            # Precompute arc metadata & GR/eGR congestion once per layout
            arcs_np = lay.arc_features
            arcs_np = arcs_np.numpy() if hasattr(arcs_np, "numpy") else arcs_np
            wl_np = np.abs(arcs_np[:, 4]).astype(np.float64)   # manhattan_um
            fo_np = np.round(arcs_np[:, 6]).astype(np.int64)   # fanout
            labels_ns = (lay.labels_ns.numpy() if hasattr(lay.labels_ns, "numpy") else lay.labels_ns).astype(np.float64)
            mask = (lay.label_mask.numpy() if hasattr(lay.label_mask, "numpy") else lay.label_mask).astype(bool)
            y_masked = np.where(mask, labels_ns, 0.0)
            y_max_ps = y_masked.max(axis=1) * 1000.0
            is_zero = (y_max_ps == 0.0)

            wl_id = np.digitize(wl_np, [10.0, 30.0, 66.53], right=False)
            fo_id = np.digitize(fo_np, [2, 5, 17], right=False)
            dr_id = np.where(is_zero, 0, np.where(y_max_ps <= 10.0, 1, np.where(y_max_ps <= 50.0, 2, 3)))
            zs_id = np.where(is_zero, 0, 1)

            raw_gr = {"gr": sup_maps["raw"][:, 7:11]}
            cong_parts = []
            for s in range(0, len(batch.arcs), batch_edges):
                sec = slice(s, s + batch_edges)
                e_sec = batch.edge_index[:, sec]
                gtoks = sample_arc_spatial_tokens(
                    raw_gr, lay.context_frame, batch.context_xy[e_sec[0]], batch.context_xy[e_sec[1]],
                    net_bbox[e_sec[0]], requires_grad=False,
                )["gr"]
                cong_parts.append(gtoks.amax(dim=(1, 2)).cpu().numpy())
            cong_max = np.concatenate(cong_parts, axis=0)
            cg_id = np.digitize(cong_max, [0.25, 0.50, 0.75], right=False)
            del cong_parts, raw_gr

            row_cnt = mask.sum(axis=1).astype(np.int64)
            b_maps = {
                "wirelength": wl_id, "fanout": fo_id, "congestion": cg_id,
                "delay_regime": dr_id, "zero_split": zs_id,
            }

            # Inner loop over all 18 checkpoints
            # Pre-sample raw+c64 tokens once per chunk? Better yet: for large layouts, sample per arm chunk-by-chunk
            # Reuse cached d_base_z per unique scale_res
            base_z_cache = {}
            for m in models:
                key = (m["arm"], m["scale"], m["seed"])
                sres = m["transform"].scale_ns
                if sres not in base_z_cache:
                    base_z_cache[sres] = torch.asinh(d_base_t / sres)
                base_z_all = base_z_cache[sres]
                smaps = sup_maps if m["arm"] == "SupCond_4688" else cld_maps
                mod = m["model"]
                states = mod.encode(batch.nodes, batch.edge_index, batch.arcs, td)
                p50_parts = []
                for s in range(0, len(batch.arcs), batch_edges):
                    sec = slice(s, s + batch_edges)
                    e_sec = batch.edge_index[:, sec]
                    toks = sample_arc_spatial_tokens(
                        smaps, lay.context_frame, batch.context_xy[e_sec[0]], batch.context_xy[e_sec[1]],
                        net_bbox[e_sec[0]], requires_grad=False,
                    )
                    qz_s = mod.decode(states, e_sec, batch.arcs[sec], toks, base_z_all[sec])
                    p50_parts.append(qz_s[:, :, 1])
                z50 = torch.cat(p50_parts, dim=0)
                p50_ns = m["transform"].inverse(z50, d_base_t).cpu().numpy().astype(np.float64)
                abs_err_ps = np.where(mask, np.abs(p50_ns - labels_ns) * 1000.0, 0.0)
                row_err = abs_err_ps.sum(axis=1)

                lay_err_tot = float(row_err.sum())
                lay_cnt_tot = int(row_cnt.sum())
                fam_ov[key][0] += lay_err_tot
                fam_ov[key][1] += lay_cnt_tot

                for dim_name, b_ids in b_maps.items():
                    bl = BUCKET_SPECS[dim_name]
                    for bi, bname in enumerate(bl):
                        sel = (b_ids == bi) & (row_cnt > 0)
                        if sel.any():
                            es = float(row_err[sel].sum())
                            sc = int(row_cnt[sel].sum())
                            ac = int(sel.sum())
                            fam_acc[key][dim_name][bname][0] += es
                            fam_acc[key][dim_name][bname][1] += sc
                            fam_acc[key][dim_name][bname][2] += ac
                            per_layout_rows.append({
                                "arm": m["arm"], "scale": m["scale"], "seed": m["seed"],
                                "family": fam, "sample_id": sid, "dimension": dim_name, "bucket": bname,
                                "err_sum_ps": es, "n_scalars": sc, "n_arcs": ac,
                                "mae_ps": es / sc,
                                "layout_n_scalars": lay_cnt_tot,
                            })
                del states, p50_parts, z50, p50_ns, abs_err_ps, row_err

            if li == 1 or li % 10 == 0 or li == len(rows):
                print(f"[LAY] {fam:12s} {li:2d}/{len(rows)} {sid} arcs={len(arcs_np):,} ({time.monotonic()-tlay:.1f}s)", flush=True)
            del lay, topo, batch, td, net_bbox, sup_maps, cld_maps, d_base_np, d_base_t, base_z_cache
            if len(arcs_np) > 500_000:
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()

        print(f"[FAM_DONE] {fam:12s} ({time.monotonic()-tfam:.1f}s)", flush=True)
        for m in models:
            key = (m["arm"], m["scale"], m["seed"])
            calc_mae = fam_ov[key][0] / max(fam_ov[key][1], 1)
            ref_json = m["run_dir"] / "eval" / fam / "timing_summary.json"
            ref_mae = float("nan")
            if ref_json.is_file():
                ts = json.loads(ref_json.read_text(encoding="utf-8"))
                ov_ref = ts["scopes"]["overall"]
                ref_mae = float(ov_ref.get("micro", ov_ref)["mae_ps"])
            print(f"[CHECK] {m['arm']:12s} n={m['scale']:4d} s{m['seed']} {fam:12s} calc={calc_mae:.4f} ref={ref_mae:.4f} diff={calc_mae-ref_mae:+.5f}", flush=True)
            for dim_name, bl in BUCKET_SPECS.items():
                tot_a = max(sum(fam_acc[key][dim_name][x][2] for x in bl), 1)
                tot_s = max(sum(fam_acc[key][dim_name][x][1] for x in bl), 1)
                for bname in bl:
                    esum, scnt, acnt = fam_acc[key][dim_name][bname]
                    per_seed_rows.append({
                        "arm": m["arm"], "scale": m["scale"], "seed": m["seed"], "family": fam,
                        "dimension": dim_name, "bucket": bname,
                        "mae_ps": esum / scnt if scnt > 0 else float("nan"),
                        "err_sum_ps": esum, "n_scalars": scnt, "n_arcs": acnt,
                        "arc_share_pct": 100.0 * acnt / tot_a,
                        "scalar_share_pct": 100.0 * scnt / tot_s,
                    })

        # Flush partial CSVs after each completed family!
        with (OUT / "p1_bucketing_per_layout.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(per_layout_rows[0].keys()))
            w.writeheader()
            w.writerows(per_layout_rows)
        with (OUT / "p1_bucketing_per_seed.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(per_seed_rows[0].keys()))
            w.writeheader()
            w.writerows(per_seed_rows)

    # Aggregate 3-seed summary with ΔMAE = SupCond_4688 - CLD_4688 & weighted MAE contribution
    idx = {(r["arm"], r["scale"], r["seed"], r["family"], r["dimension"], r["bucket"]): r for r in per_seed_rows}
    sum_rows = []
    for scale in SCALES:
        for fam in FAMS:
            for dim_name, bl in BUCKET_SPECS.items():
                for bname in bl:
                    sups = [idx[("SupCond_4688", scale, s, fam, dim_name, bname)]["mae_ps"] for s in SEEDS]
                    clds = [idx[("CLD_4688", scale, s, fam, dim_name, bname)]["mae_ps"] for s in SEEDS]
                    deltas = [a - b for a, b in zip(sups, clds)]
                    share_a = idx[("SupCond_4688", scale, 42, fam, dim_name, bname)]["arc_share_pct"]
                    share_s = idx[("SupCond_4688", scale, 42, fam, dim_name, bname)]["scalar_share_pct"]
                    narcs = idx[("SupCond_4688", scale, 42, fam, dim_name, bname)]["n_arcs"]
                    dmean = statistics.mean(deltas)
                    sum_rows.append({
                        "scale": scale, "family": fam, "dimension": dim_name, "bucket": bname,
                        "n_arcs": narcs, "arc_share_pct": round(share_a, 3), "scalar_share_pct": round(share_s, 3),
                        "sup_mae_mean": round(statistics.mean(sups), 4),
                        "sup_mae_sd": round(statistics.stdev(sups), 4),
                        "cld_mae_mean": round(statistics.mean(clds), 4),
                        "cld_mae_sd": round(statistics.stdev(clds), 4),
                        "delta_sup_minus_cld_mean": round(dmean, 4),
                        "delta_sup_minus_cld_sd": round(statistics.stdev(deltas), 4),
                        "weighted_delta_ps": round(dmean * share_s / 100.0, 5),
                        "cld_wins_seeds": sum(d > 0 for d in deltas),
                    })
    sum_csv = OUT / "p1_bucketing_summary.csv"
    with sum_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(sum_rows[0].keys()))
        w.writeheader()
        w.writerows(sum_rows)
    print(f"[P1_BUCKET_DONE {time.strftime('%Y-%m-%d %H:%M:%S')}] ({time.monotonic()-t_all:.1f}s) -> {sum_csv}", flush=True)


if __name__ == "__main__":
    main()
