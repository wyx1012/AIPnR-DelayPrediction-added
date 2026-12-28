#!/usr/bin/env python3
"""GPT §2.4: 2x2 Spatial Alignment & Cross-Attention Ablation on N14-512 CLD_4688.

Fixed backbone/data/recipe identical to existing D (step5_p0_closure/p2_1_cld4688/s{42,43,44}_n512_cld4688):
  - A_2pt_mean: driver & sink only (tokens[:, :2]), uniform mean pool over projected tokens
  - B_2pt_attn: driver & sink only (tokens[:, :2]), endpoint-queried softmax cross-attention
  - C_9pt_mean: all 9 geometry-guided tokens, uniform mean pool over projected tokens
  - D_9pt_attn: REUSED existing baseline runs (p2_1_cld4688/s{42,43,44}_n512_cld4688)
Runs seed 42 across all 3 arms first for an early signal, then seeds 43 and 44.
"""
from __future__ import annotations

import csv
import json
import os
import pathlib
import statistics
import subprocess
import sys
import time

ROOT = pathlib.Path(os.environ.get("DIFFTIMING_ROOT", pathlib.Path(__file__).resolve().parents[2]))
P5 = ROOT / "reproduction/timing/phase5_unified"
STEP6 = P5 / "step6_iccad_closure"
RUNS_DIR = STEP6 / "p0_2x2_spatial_runs"
SUM_CSV = STEP6 / "p0_2x2_spatial_ablation_summary.csv"

TRAIN_512 = P5 / "step4_p2_1_data_efficiency/splits/train_512.csv"
VA5069 = ROOT / "reproduction/timing/phase3_full5080/val_manifest.csv"
MDIR = ROOT / "reproduction/timing/phase3_full5080/manifests"
LAYOUT_N14 = ROOT / "reproduction/timing/phase3_full5080/cache/layouts"
TOPO_N14 = P5 / "cache/topo_n14"
PATH_N14 = P5 / "cache/paths_n14"
CLD4688_CKPT = P5 / "step5_p0_closure/ckpt/ldm_Cong_4688_best_gen.pt"
CLD4688_CACHE = P5 / "step5_p0_closure/cond_cache_4688"
BASE_D_DIR = P5 / "step5_p0_closure/p2_1_cld4688"

ALL_FAMS = ["Vortex-small", "Vortex-large", "nvdla-small", "nvdla-large", "openc910-1"]
SAFE_24G_FAMS = ["Vortex-small", "Vortex-large", "nvdla-small", "openc910-1"]
UNSEEN4 = ["Vortex-large", "nvdla-small", "nvdla-large", "openc910-1"]
UNSEEN3 = ["nvdla-small", "nvdla-large", "openc910-1"]
ARMS = ["A_2pt_mean", "B_2pt_attn", "C_9pt_mean"]
SEEDS = [42, 43, 44]


def get_active_fams() -> list[str]:
    if os.environ.get("STEP6_EVAL_ALL", "") == "1":
        return list(ALL_FAMS)
    try:
        import torch
        if torch.cuda.is_available():
            total_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
            if total_gb < 40.0:
                return list(SAFE_24G_FAMS)
    except Exception:
        pass
    return list(ALL_FAMS)


def evals_done(od: pathlib.Path, fams: list[str] | None = None) -> bool:
    use_fams = ALL_FAMS if fams is None else fams
    return all((od / "eval" / f / "timing_summary.json").is_file() for f in use_fams)


def _read_fam(od: pathlib.Path, fam: str):
    ts = json.loads((od / "eval" / fam / "timing_summary.json").read_text(encoding="utf-8"))
    sc = ts["scopes"]
    ov = sc["overall"].get("micro", sc["overall"])
    lw = sc["long_wire"].get("micro", sc["long_wire"])
    az = sc["all_zero"].get("micro", sc["all_zero"])
    return float(ov["mae_ps"]), float(ov["r2"]), 100.0 * float(ov["top1_recall"]), float(lw["r2"]), float(az["mae_ps"])


def aggregate():
    rows_out = []
    arm_dirs = {
        "A_2pt_mean": lambda s: RUNS_DIR / f"s{s}_n512_A_2pt_mean",
        "B_2pt_attn": lambda s: RUNS_DIR / f"s{s}_n512_B_2pt_attn",
        "C_9pt_mean": lambda s: RUNS_DIR / f"s{s}_n512_C_9pt_mean",
        "D_9pt_attn": lambda s: BASE_D_DIR / f"s{s}_n512_cld4688",
    }
    for arm, fn in arm_dirs.items():
        for cohort, flist in (("Unseen-4", UNSEEN4), ("Unseen-3", UNSEEN3)):
            srecs = []
            for s in SEEDS:
                od = fn(s)
                if not evals_done(od, flist):
                    continue
                fm = {f: _read_fam(od, f) for f in flist}
                n = len(flist)
                srecs.append({
                    "seed": s, "fmap": fm,
                    "mae": sum(fm[f][0] for f in flist) / n,
                    "r2": sum(fm[f][1] for f in flist) / n,
                    "t1": sum(fm[f][2] for f in flist) / n,
                    "lw": sum(fm[f][3] for f in flist) / n,
                    "az": sum(fm[f][4] for f in flist) / n,
                })
            if not srecs:
                continue
            def ms(k):
                vs = [r[k] for r in srecs]
                return round(statistics.mean(vs), 4), (round(statistics.stdev(vs), 4) if len(vs) >= 2 else 0.0)
            mm, msd = ms("mae")
            rm, rsd = ms("r2")
            tm, tsd = ms("t1")
            lm, lsd = ms("lw")
            am, asd = ms("az")
            smap = {r["seed"]: round(r["mae"], 4) for r in srecs}
            rec = {
                "arm": arm, "cohort": cohort, "n_seeds": len(srecs),
                "mae_mean": mm, "mae_sd": msd,
                "r2_mean": rm, "r2_sd": rsd,
                "t1_mean": tm, "t1_sd": tsd,
                "lw_r2_mean": lm, "lw_r2_sd": lsd,
                "az_mae_mean": am, "az_mae_sd": asd,
                "s42_mae": smap.get(42, ""), "s43_mae": smap.get(43, ""), "s44_mae": smap.get(44, ""),
            }
            for fam, col in (("Vortex-large", "vortex_l_mae"), ("nvdla-small", "nvdla_s_mae"),
                             ("nvdla-large", "nvdla_l_mae"), ("openc910-1", "openc910_mae")):
                rec[col] = round(statistics.mean(r["fmap"][fam][0] for r in srecs), 4) if fam in flist else ""
            rows_out.append(rec)
    if rows_out:
        with SUM_CSV.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows_out[0].keys()))
            w.writeheader()
            w.writerows(rows_out)


def run_one(arm: str, seed: int, active_fams: list[str]):
    od = RUNS_DIR / f"s{seed}_n512_{arm}"
    if evals_done(od, active_fams):
        print(f"[SKIP] {arm} s{seed} already done for {active_fams}", flush=True)
        return
    resume_eval_only = (od / "checkpoint_best.pt").is_file() and (od / "train_history.json").is_file()
    missing_fams = [f for f in active_fams if not (od / "eval" / f / "timing_summary.json").is_file()]
    run_fams = missing_fams if resume_eval_only else active_fams
    subprocess.run(["git", "diff", "--exit-code", "HEAD", "--"], cwd=ROOT, check=True)
    od.mkdir(parents=True, exist_ok=True)
    dst_meta = od / "fit_meta.json"
    src_meta = BASE_D_DIR / "s42_n512_cld4688/fit_meta.json"
    if not dst_meta.is_file() and src_meta.is_file():
        dst_meta.write_bytes(src_meta.read_bytes())

    n_pts = 2 if arm.startswith(("A_", "B_")) else 9
    use_attn = arm.endswith("_attn")

    helper = f"""
import json, math, pathlib, torch
from src.timing import unified_timing as ut

orig_fit = ut.fit_clamps_and_elmore
def cached_fit(rows, args):
    mp = pathlib.Path(args.output_dir) / "fit_meta.json"
    if mp.is_file():
        meta = json.loads(mp.read_text(encoding="utf-8"))
        if meta.get("residual_mode") == args.residual_mode and "elmore_W" in meta and "scale_res" in meta:
            print(f"[FIT_META_REUSE] {{mp}}", flush=True)
            return meta
    return orig_fit(rows, args)
ut.fit_clamps_and_elmore = cached_fit

N_PTS = {n_pts}
USE_ATTN = {use_attn}
def patched_forward(self, h_u, h_v, scaled_arcs, tokens):
    if not self.scale_names:
        return None
    inv_sqrt = 1.0 / math.sqrt(self.attn_dim)
    pos = self.tok_pos[:, :N_PTS, :]
    if USE_ATTN:
        q = self.query_proj(torch.cat((h_u, h_v, scaled_arcs), dim=-1)).unsqueeze(1)
    outs = []
    for s in self.scale_names:
        x = self.scale_norms[s](tokens[s][:, :N_PTS, :])
        kv = self.scale_kvs[s](x) + pos
        if USE_ATTN:
            w = torch.softmax((q * kv).sum(dim=-1) * inv_sqrt, dim=-1).unsqueeze(-1)
            pooled = (w * kv).sum(dim=1)
        else:
            pooled = kv.mean(dim=1)
        outs.append(self.scale_outs[s](pooled))
    if self.has_gen:
        g = tokens["gen"]
        g_stats = torch.stack((
            g[:, 0, 0], g[:, :, 0].amax(dim=1),
            g[:, 0, 1], g[:, :, 1].amax(dim=1), g[:, :, 1].mean(dim=1),
        ), dim=-1)
        outs.append(self.gen_var_norm(g_stats))
    return torch.cat(outs, dim=-1)

ut.SpatialCrossAttnFusion.forward = patched_forward
print(f"[SPATIAL_2X2_PATCH] arm={arm} n_pts={{N_PTS}} use_attn={{USE_ATTN}}", flush=True)

eval_flags = []
for f in {run_fams!r}:
    eval_flags.extend(["--eval-manifest", str(pathlib.Path({str(MDIR)!r}) / f"{{f}}.csv")])

argv = [
    "--model-version", "v2", "--vnode-gate",
    "--manifest", {str(TRAIN_512)!r},
    "--manifest", {str(VA5069)!r},
    *eval_flags,
    "--output-dir", {str(od)!r},
    "--spatial-mode", "cond_full",
    "--context-checkpoint", {str(CLD4688_CKPT)!r},
    "--context-cache-dir", {str(CLD4688_CACHE)!r},
    "--residual-mode", "elmore",
    "--layout-cache-dir", {str(LAYOUT_N14)!r},
    "--topo-cache-dir", {str(TOPO_N14)!r},
    "--path-cache-dir", {str(PATH_N14)!r},
    "--epochs", "12", "--width", "64", "--layers", "2",
    "--batch-edges", "32768", "--lr", "0.001",
    "--w-tail", "2.0", "--smooth-beta", "0.25",
    "--seed", "{seed}",
]
if (pathlib.Path({str(od)!r}) / "checkpoint_best.pt").is_file() and (pathlib.Path({str(od)!r}) / "train_history.json").is_file():
    argv.append("--eval-only")

parsed = ut.build_parser().parse_args(argv)
import os, random, numpy as np
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
random.seed(parsed.seed); np.random.seed(parsed.seed); torch.manual_seed(parsed.seed)
if torch.cuda.is_available():
    torch.cuda.set_device(0); torch.cuda.reset_peak_memory_stats(0)
torch.use_deterministic_algorithms(True, warn_only=True)
ut.train_and_eval(parsed)
"""
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT)
    env["PYTHONUNBUFFERED"] = "1"
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    log_p = od / "run.log"
    if resume_eval_only and log_p.is_file():
        (od / "run.log.prev").write_bytes(log_p.read_bytes())
    t0 = time.monotonic()
    mode_tag = "EVAL_ONLY" if resume_eval_only else "TRAIN+EVAL"
    print(f"[LAUNCH {time.strftime('%Y-%m-%d %H:%M:%S')}] {arm} s{seed} ({mode_tag}) fams={run_fams}", flush=True)
    with log_p.open("a" if resume_eval_only else "w", encoding="utf-8") as fh:
        rc = subprocess.run([sys.executable, "-u", "-c", helper], cwd=ROOT, env=env, stdout=fh, stderr=subprocess.STDOUT).returncode
    if rc != 0:
        tail = log_p.read_text(errors="replace")[-1200:]
        raise RuntimeError(f"Failed {arm} s{seed} rc={rc}:\n{tail}")
    print(f"[DONE   {time.strftime('%Y-%m-%d %H:%M:%S')}] {arm} s{seed} ({time.monotonic()-t0:.1f}s)", flush=True)


def main():
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    active_fams = get_active_fams()
    print(f"[P0_2X2_START {time.strftime('%Y-%m-%d %H:%M:%S')}] active_fams={active_fams}", flush=True)
    aggregate()
    for seed in SEEDS:
        for arm in ARMS:
            run_one(arm, seed, active_fams)
            aggregate()
    subprocess.run(["git", "diff", "--exit-code", "HEAD", "--"], cwd=ROOT, check=True)
    print(f"[P0_2X2_ALL_DONE {time.strftime('%Y-%m-%d %H:%M:%S')}] -> {SUM_CSV}", flush=True)


if __name__ == "__main__":
    main()
