#!/usr/bin/env python3
"""Step 3 GPU04 Queue (RTX 4090 24 GiB, strictly CUDA_VISIBLE_DEVICES=1):

Phase A (~10-15 min): P1-1 End-to-End Inference Profiling & DDIM Step Tradeoff
  - Cold-start per-layout latency (median/p95 ms), Peak GPU VRAM (MB), Host RSS (MB),
    Frozen vs Trainable Parameter Accounting across {Unified-V2, TimingGCN, PreRoutGNN}
    on representative N14 circuits (Vortex-small, Vortex-large, nvdla-small, openc910-1).
  - DDIM N=8 step sweep {10, 25, 50, 100} congestion map fidelity vs runtime Pareto curve.

Phase B: P0-2 Full-5069 Fair External Strong Baselines (train_small)
  - Train TimingGCN {none, cond_full, cond_gen} and PreRoutGNN {none, cond_full}
    on TR5069 (5,069) + VA5069 (48) for 12 epochs (matched to Unified-V2 Full-5069),
    evaluating SMALL_FAMS (Vortex-small, Vortex-large, nvdla-small, openc910-1) on GPU04
    (< 13 GiB peak) while reserving nvdla-large eval (> 23 GiB) for GPU03.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import pathlib
import resource
import subprocess
import sys
import time
import numpy as np
import torch

ROOT = pathlib.Path("/home/yxwang1/AIPnR/CLDRoute")
PY = str(ROOT / ".venv-gpu03/bin/python")
P5 = ROOT / "reproduction/timing/phase5_unified"

LAYOUT_N14 = ROOT / "reproduction/timing/phase3_full5080/cache/layouts"
COND_N14 = ROOT / "reproduction/timing/phase3_full5080/cache/conditioner"
GEN_N14 = ROOT / "reproduction/timing/phase4_uncertainty/cache/gen_cong"
TOPO_N14 = P5 / "cache/topo_n14"
PATH_N14 = P5 / "cache/paths_n14"
CKPT_N14 = ROOT / "reproduction/test_eval/checkpoints/n14_cong_control/ldm_Cong_control_best_gen.pt"

TR5069 = ROOT / "reproduction/timing/phase3_full5080/train_verified_manifest.csv"
VA5069 = ROOT / "reproduction/timing/phase3_full5080/val_manifest.csv"
MDIR = ROOT / "reproduction/timing/phase3_full5080/manifests"

SMALL_FAMS = ["Vortex-small", "Vortex-large", "nvdla-small", "openc910-1"]
ALL_FAMS = ["Vortex-small", "Vortex-large", "nvdla-small", "nvdla-large", "openc910-1"]

OUT_PROF = P5 / "step3_p1_1_profiling"
OUT_5069 = P5 / "step3_p0_2_full5069_baselines"


def _sync_cuda():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def run_profiling(max_layouts_per_fam: int = 5):
    """P1-1: Parameter accounting, cold-start E2E latency, VRAM & DDIM step sweep."""
    OUT_PROF.mkdir(parents=True, exist_ok=True)
    prof_csv = OUT_PROF / "e2e_profile_gpu04.csv"
    ddim_csv = OUT_PROF / "ddim_step_tradeoff_gpu04.csv"
    if prof_csv.is_file() and ddim_csv.is_file():
        print(f"[SKIP] Step 3 P1-1 profiling already exists in {OUT_PROF}", flush=True)
        return

    from types import SimpleNamespace
    from .export_maps import load_sampler
    from .external_baselines import BaselineTimingWrapper, read_manifest, setup
    from .hetero_dag_model import load_or_build_topology
    from .layout_cache import load_cached_layout
    from .routing_context import congestion_input
    from .unified_timing import (
        ResidualTransform, UnifiedContextManager, UnifiedV2TimingModel,
        compute_net_bbox, layout_d_base, sample_arc_spatial_tokens,
    )

    device = setup(42, "cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[P1-1] Profiling on device={device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'})", flush=True)

    # 1. Load official CLDRoute sampler & account frozen parameters
    official, models, params = load_sampler(device)
    net, conditioner, vae, alpha = models
    pred_type, channels, height, width, mean, std, clip = params

    frozen_params = {
        "cld_conditioner": sum(p.numel() for p in conditioner.parameters()),
        "cld_latent_unet": sum(p.numel() for p in net.parameters()),
        "cld_cong_vae": sum(p.numel() for p in vae.parameters()),
    }
    frozen_params["cld_cond_full_total"] = frozen_params["cld_conditioner"]
    frozen_params["cld_cond_gen_total"] = sum(frozen_params.values())

    # 2. Measure DDIM step tradeoff on 5 representative layouts (across families)
    sample_rows = []
    for fam in SMALL_FAMS:
        rows = read_manifest(MDIR / f"{fam}.csv")
        for r in rows[:2]:
            sample_rows.append((fam, r))

    ddim_rows = []
    for steps in (10, 25, 50, 100):
        cond_ms_list, ddim_ms_list, mae_vs_100, peak_mb_list = [], [], [], []
        for fam, row in sample_rows:
            rpath = pathlib.Path(row["routing_feature_path"])
            raw = congestion_input(rpath, ()).to(device)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            _sync_cuda()
            t0 = time.perf_counter()
            with torch.no_grad():
                _ = conditioner(raw)
            _sync_cuda()
            cond_ms = (time.perf_counter() - t0) * 1000.0
            cond_ms_list.append(cond_ms)

            torch.cuda.reset_peak_memory_stats()
            _sync_cuda()
            t1 = time.perf_counter()
            gens = []
            with torch.no_grad():
                for k in range(8):
                    noise = official._make_noise(1, channels, height, width, device, 1234, [row["sample_id"]], k)
                    gens.append(official.ddim_sample(
                        net, conditioner, vae, raw, alpha, pred_type, steps, 0.0, 0.0,
                        channels, height, width, noise, mean, std, clip, 1234 ^ (k * 0x1F2E3D4C),
                    ))
                draws = torch.stack(gens, 0)
                pred_map = torch.cat((draws.mean(0).clamp(0, 1), torch.var(draws, dim=0, unbiased=False)), 1)
            _sync_cuda()
            ddim_ms = (time.perf_counter() - t1) * 1000.0
            ddim_ms_list.append(ddim_ms)
            peak_mb_list.append(torch.cuda.max_memory_allocated() / 1e6)

            # Compare against cached s100 reference in GEN_N14
            ctx_tmp = UnifiedContextManager("cond_gen", "n14", CKPT_N14, COND_N14, GEN_N14, None, device, keep_in_memory=False)
            ref = ctx_tmp._load_gen(row)
            mae_vs_100.append(float(torch.mean(torch.abs(pred_map[:, 0] - ref[:, 0])).item()))

        ddim_rows.append({
            "ddim_steps": steps,
            "n_draws": 8,
            "cond_fwd_median_ms": float(np.median(cond_ms_list)),
            "ddim_median_ms": float(np.median(ddim_ms_list)),
            "ddim_p95_ms": float(np.percentile(ddim_ms_list, 95)),
            "peak_vram_mb": float(max(peak_mb_list)),
            "mean_map_l1_vs_s100": float(np.mean(mae_vs_100)),
        })
        print(
            f"[P1-1 DDIM steps={steps:3d}] cond={ddim_rows[-1]['cond_fwd_median_ms']:.2f}ms "
            f"ddim_med={ddim_rows[-1]['ddim_median_ms']:.1f}ms peakVRAM={ddim_rows[-1]['peak_vram_mb']:.1f}MB "
            f"L1_vs_s100={ddim_rows[-1]['mean_map_l1_vs_s100']:.5f}",
            flush=True,
        )

    # Free official diffusion UNet + VAE before downstream model profiling
    del official, models, net, conditioner, vae, alpha
    gc.collect()
    torch.cuda.empty_cache()

    # 3. Profile cold-start downstream latency across models & SMALL_FAMS
    meta_ref = json.loads((P5 / "n14_256_baselines/timing_gcn_cond_gen_s42/meta.json").read_text())
    v2_meta = json.loads((P5 / "n14_5069_unified_v2/s42_v2_cond_gen/fit_meta.json").read_text())

    configs = [
        ("Unified-V2", "none"),
        ("Unified-V2", "cond_full"),
        ("Unified-V2", "cond_gen"),
        ("timing_gcn", "cond_full"),
        ("prerout_gnn", "cond_full"),
    ]

    prof_rows = []
    for mname, smode in configs:
        ckpt_arg = CKPT_N14 if smode in ("cond_full", "cond_gen") else None
        gen_arg = GEN_N14 if smode == "cond_gen" else None
        ctx = UnifiedContextManager(smode, "n14", ckpt_arg, COND_N14, gen_arg, None, device, keep_in_memory=False)
        if mname == "Unified-V2":
            model = UnifiedV2TimingModel(
                width=64, layers=2, scale_channels=ctx.scale_channels,
                max_fanout=v2_meta["max_fanout"], geom_bounds=v2_meta["geom_bounds"], use_vnode_gate=True,
            ).to(device).eval()
        else:
            model = BaselineTimingWrapper(
                mname, 64, ctx.scale_channels, meta_ref["max_fanout"], meta_ref["geom_bounds"], None,
            ).to(device).eval()

        trainable_p = sum(p.numel() for p in model.parameters())
        frozen_p = frozen_params["cld_cond_full_total"] if smode == "cond_full" else frozen_params["cld_cond_gen_total"] if smode == "cond_gen" else 0

        for fam in SMALL_FAMS:
            rows = read_manifest(MDIR / f"{fam}.csv")[:max_layouts_per_fam]
            tot_ms, model_ms, peak_vram, n_edges_l = [], [], [], []
            for row in rows:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                t_start = time.perf_counter()
                lay = load_cached_layout(row, "keep", "mask", "route", "route", LAYOUT_N14)
                topo = load_or_build_topology(row, lay, TOPO_N14, stage="route")
                batch = lay.batch(np.arange(len(lay.labels_ns)), device, with_context=(smode != "none"))
                td = topo.to(device)
                smaps = ctx.prepare(row, place_cnn=getattr(model, "place_cnn", None), training=False)
                _sync_cuda()
                t_mod = time.perf_counter()
                with torch.no_grad():
                    if mname == "Unified-V2":
                        d_base_np = layout_d_base(lay, topo, v2_meta)
                        base_z_all = torch.asinh(torch.from_numpy(d_base_np).to(device) / float(v2_meta["scale_res"]))
                        net_bbox = compute_net_bbox(batch.context_xy, batch.edge_index) if smaps else None
                        states = model.encode(batch.nodes, batch.edge_index, batch.arcs, td)
                        for start in range(0, len(batch.arcs), 32768):
                            sec = slice(start, start + 32768)
                            e_sec = batch.edge_index[:, sec]
                            toks = (
                                sample_arc_spatial_tokens(smaps, lay.context_frame, batch.context_xy[e_sec[0]], batch.context_xy[e_sec[1]], net_bbox[e_sec[0]], requires_grad=False)
                                if smaps else {}
                            )
                            _ = model.decode(states, e_sec, batch.arcs[sec], toks, base_z_all[sec])
                    else:
                        from .external_baselines import run_layout_baseline, TargetTransform
                        ns = SimpleNamespace(batch_edges=32768)
                        _ = run_layout_baseline(model, batch, td, TargetTransform("log1p", float(meta_ref["scale_ns"])), smaps, lay.context_frame, ns, optimizer=None)
                _sync_cuda()
                t_end = time.perf_counter()
                tot_ms.append((t_end - t_start) * 1000.0)
                model_ms.append((t_end - t_mod) * 1000.0)
                peak_vram.append(torch.cuda.max_memory_allocated() / 1e6)
                n_edges_l.append(int(len(lay.arc_features)))
                del lay, topo, batch, td, smaps

            prof_rows.append({
                "model": mname,
                "spatial_mode": smode,
                "family": fam,
                "trainable_params": trainable_p,
                "frozen_cld_params": frozen_p,
                "mean_arcs": float(np.mean(n_edges_l)),
                "e2e_cached_median_ms": float(np.median(tot_ms)),
                "e2e_cached_p95_ms": float(np.percentile(tot_ms, 95)),
                "model_gpu_median_ms": float(np.median(model_ms)),
                "peak_vram_mb": float(max(peak_vram)),
                "host_max_rss_mb": float(_rss_mb()),
            })
            print(
                f"[P1-1 {mname:10s} {smode:9s} {fam:13s}] "
                f"model={prof_rows[-1]['model_gpu_median_ms']:.1f}ms "
                f"cached_e2e={prof_rows[-1]['e2e_cached_median_ms']:.1f}ms "
                f"VRAM={prof_rows[-1]['peak_vram_mb']:.1f}MB params={trainable_p:,}+{frozen_p:,}",
                flush=True,
            )
        del model, ctx
        gc.collect()
        torch.cuda.empty_cache()

    for path, rows in ((ddim_csv, ddim_rows), (prof_csv, prof_rows)):
        with path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    (OUT_PROF / "frozen_param_breakdown.json").write_text(json.dumps(frozen_params, indent=2), encoding="utf-8")
    print(f"[DONE] P1-1 profiling saved to {OUT_PROF}", flush=True)


def run_full5069_baselines(epochs: int = 12, seed: int = 42):
    """P0-2: Full-5069 Fair External Strong Baselines (train + SMALL_FAMS on GPU04)."""
    OUT_5069.mkdir(parents=True, exist_ok=True)
    eval_flags = []
    for f in SMALL_FAMS:
        eval_flags.extend(["--eval-manifest", str(MDIR / f"{f}.csv")])

    arms = [
        ("timing_gcn", "none"),
        ("timing_gcn", "cond_full"),
        ("timing_gcn", "cond_gen"),
        ("prerout_gnn", "none"),
        ("prerout_gnn", "cond_full"),
    ]

    for arch, smode in arms:
        out_dir = OUT_5069 / f"s{seed}_{arch}_{smode}"
        done_small = all((out_dir / "eval" / f / "timing_summary.json").is_file() for f in SMALL_FAMS)
        if done_small:
            print(f"[SKIP] {out_dir.name} small evals already exist", flush=True)
            continue

        subprocess.run(["git", "diff", "--exit-code", "HEAD", "--"], cwd=ROOT, check=True)
        cmd = [
            PY, "-m", "src.timing.external_baselines",
            "--arch", arch, "--spatial-mode", smode,
            "--manifest", str(TR5069), "--manifest", str(VA5069),
            *eval_flags, "--output-dir", str(out_dir),
            "--layout-cache-dir", str(LAYOUT_N14),
            "--topo-cache-dir", str(TOPO_N14),
            "--epochs", str(epochs), "--width", "64", "--batch-edges", "32768",
            "--lr", "0.001", "--seed", str(seed),
        ]
        if smode in ("cond_full", "cond_gen"):
            cmd.extend(["--context-checkpoint", str(CKPT_N14), "--context-cache-dir", str(COND_N14)])
        if smode == "cond_gen":
            cmd.extend(["--gen-cache-dir", str(GEN_N14)])

        out_dir.mkdir(parents=True, exist_ok=True)
        log_p = out_dir / "run.log"
        env = os.environ.copy()
        env["PYTHONPATH"] = str(ROOT)
        env["PYTHONUNBUFFERED"] = "1"
        t0 = time.monotonic()
        print(f"[LAUNCH {time.strftime('%Y-%m-%d %H:%M:%S')}] Full-5069 {arch}/{smode} s{seed}", flush=True)
        with log_p.open("w", encoding="utf-8") as fh:
            rc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=fh, stderr=subprocess.STDOUT).returncode
        if rc != 0:
            raise RuntimeError(f"Failed {arch}/{smode} rc={rc}:\n{log_p.read_text(errors='replace')[-1500:]}")
        print(f"[DONE   {time.strftime('%Y-%m-%d %H:%M:%S')}] Full-5069 {arch}/{smode} ({time.monotonic()-t0:.1f}s)", flush=True)
        aggregate_full5069(seed=seed)

    print("STEP3_GPU04_FULL5069_SMALL_COMPLETE", flush=True)


def aggregate_full5069(seed: int = 42):
    rows = []
    for arch in ("timing_gcn", "prerout_gnn"):
        for smode in ("none", "cond_full", "cond_gen"):
            od = OUT_5069 / f"s{seed}_{arch}_{smode}"
            if not od.is_dir():
                continue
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
                    "seed": seed, "arch": arch, "spatial_mode": smode, "family": fam,
                    "mae_ps": ov["mae_ps"], "rmse_ps": ov["rmse_ps"], "r2": ov["r2"],
                    "log1p_r2": ts.get("log1p_r2"),
                    "top1_pct": 100.0 * ov["top1_recall"],
                    "lw_r2": lw["r2"], "az_mae_ps": az["mae_ps"],
                })
    if rows:
        cp = OUT_5069 / "full5069_baselines_summary.csv"
        tmp = OUT_5069 / "full5069_baselines_summary.tmp.csv"
        with tmp.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        tmp.replace(cp)
        print(f"AGGREGATED {len(rows)} rows -> {cp}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--skip-profile", action="store_true")
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    if not args.skip_profile:
        run_profiling()
    run_full5069_baselines(epochs=args.epochs, seed=args.seed)


if __name__ == "__main__":
    main()
