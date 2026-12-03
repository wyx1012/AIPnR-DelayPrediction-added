#!/usr/bin/env python3
"""Audit 757 N28 layouts (post_route vs place), build 3 LOFO fold manifests, and populate conditioner & layout caches."""
import csv
import hashlib
import json
import os
import pathlib
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch

from .dataset import load_layout, read_positions_bulk
from .layout_cache import load_cached_layout
from .phase3_coordinate import alignment
from types import SimpleNamespace
from .routing_context import make_context
from .runtime import Profile, sha256
from .runtime import read_manifest

REPO = pathlib.Path("/home/yxwang1/AIPnR/CLDRoute")
N28_DIR = REPO / "reproduction/timing/n28_757"
DATA_DIR = N28_DIR / "data"
CACHE_DIR = N28_DIR / "cache"
COND_CACHE = CACHE_DIR / "conditioner"
LAYOUT_CACHE = CACHE_DIR / "layouts"
FOLDS_DIR = N28_DIR / "folds"
COND_CKPT = REPO / "reproduction/test_eval/checkpoints/n28_cong_control/ldm_Cong_control_best_gen.pt"
FAMILIES = ("RISCY-a", "RISCY-FPU-a", "zero-riscy-a")


def audit_one(row):
    sid = row["sample_id"]
    nodes_p = DATA_DIR / "nodes" / f"{sid}.npz"
    edges_p = DATA_DIR / "net_edges" / f"{sid}.npz"
    pr_p = DATA_DIR / "pin_positions_post_route" / f"{sid}.npz"
    pl_p = DATA_DIR / "pin_positions_place" / f"{sid}.npz"
    inp_p = DATA_DIR / "cldroute_inputs" / sid / "input.npy"

    names = np.load(nodes_p, allow_pickle=False)["nodes"].astype(str)
    names = np.array([n.replace("\\", "") for n in names])
    edges = np.load(edges_p, allow_pickle=False)["net_edges"][:, :2].astype(np.int64)
    raster = np.load(inp_p, mmap_mode="r")

    pr_boxes, pr_valid, pr_frame = read_positions_bulk(pr_p, names, "mask", unordered_physical=True)
    pl_boxes, pl_valid, pl_frame = read_positions_bulk(pl_p, names, "mask", unordered_physical=True)

    pr_shape = [int(x) for x in (pr_frame[:, 6:8].max(0) + 1)]
    pl_shape = [int(x) for x in (pl_frame[:, 6:8].max(0) + 1)]

    pr_gxy = (pr_boxes[pr_valid, 4:6] + pr_boxes[pr_valid, 6:8]) / 2.0
    pl_gxy = (pl_boxes[pl_valid, 4:6] + pl_boxes[pl_valid, 6:8]) / 2.0
    pr_ori, _ = alignment(pr_gxy, np.array([0.0, 0.0, float(pr_shape[0]), float(pr_shape[1])]), raster)
    pl_ori, _ = alignment(pl_gxy, np.array([0.0, 0.0, float(pl_shape[0]), float(pl_shape[1])]), raster)
    pr_sel = pr_ori["selected"]
    pl_sel = pl_ori["selected"]

    both_valid = pr_valid & pl_valid
    arc_pr = pr_valid[edges[:, 0]] & pr_valid[edges[:, 1]]
    arc_pl = pl_valid[edges[:, 0]] & pl_valid[edges[:, 1]]
    arc_both = arc_pr & arc_pl

    pr_um = (pr_boxes[:, :2] + pr_boxes[:, 2:4]) / 2.0
    pl_um = (pl_boxes[:, :2] + pl_boxes[:, 2:4]) / 2.0
    shifts = np.linalg.norm(pr_um[both_valid] - pl_um[both_valid], axis=1)

    return {
        "sample_id": sid,
        "base_design": row["base_design"],
        "nodes": int(len(names)),
        "arcs": int(len(edges)),
        "pr_shape": pr_shape,
        "pl_shape": pl_shape,
        "shape_match": pr_shape == pl_shape,
        "pr_node_rate": float(pr_valid.mean()),
        "pl_node_rate": float(pl_valid.mean()),
        "pr_arc_rate": float(arc_pr.mean()),
        "pl_arc_rate": float(arc_pl.mean()),
        "shared_arc_rate": float(arc_both.mean()),
        "shift_p50_um": float(np.percentile(shifts, 50)),
        "shift_p90_um": float(np.percentile(shifts, 90)),
        "shift_max_um": float(shifts.max()),
        "pr_win_xy": (pr_sel["axes"] == "xy" and not pr_sel["flip_x"] and not pr_sel["flip_y"]),
        "pl_win_xy": (pl_sel["axes"] == "xy" and not pl_sel["flip_x"] and not pl_sel["flip_y"]),
        "pr_outside": int(pr_sel["out_of_frame"]),
        "pl_outside": int(pl_sel["out_of_frame"]),
        "pr_rudy_spearman": pr_sel["channels"]["RUDY_pin"]["spearman"],
        "pl_rudy_spearman": pl_sel["channels"]["RUDY_pin"]["spearman"],
        "pr_cd_spearman": pr_sel["channels"]["cell_density"]["spearman"],
        "pl_cd_spearman": pl_sel["channels"]["cell_density"]["spearman"],
    }


def make_manifest_rows(df_sub: pd.DataFrame, split: str, stage: str, shape_map: dict) -> list[dict]:
    rows = []
    for _, r in df_sub.iterrows():
        sid = r["sample_id"]
        nx, ny = shape_map[sid]
        pin_file = DATA_DIR / ("pin_positions_post_route" if stage == "post_route" else "pin_positions_place") / f"{sid}.npz"
        grid = json.dumps({"source": "gcell", "shape_xy": [float(nx), float(ny)], "axes": "xy", "flip_x": False, "flip_y": False})
        rows.append({
            "sample_id": sid,
            "base_design": r["base_design"],
            "node": "N28",
            "split": split,
            "split_row": int(r["split_row"]),
            "timing_status": "complete",
            "feature_stage": "post_route_pin_positions" if stage == "post_route" else "placement_def_pin_positions",
            "label_stage": "post_route",
            "grid_bbox": "",
            "grid_shape": json.dumps([int(nx), int(ny)]),
            "source_revision": "181814720a0b91ccfb71b01f2df5780b1dd1cff4",
            "routing_feature_path": str(DATA_DIR / "cldroute_inputs" / sid / "input.npy"),
            "timing_nodes_path": str(DATA_DIR / "nodes" / f"{sid}.npz"),
            "timing_net_edges_path": str(DATA_DIR / "net_edges" / f"{sid}.npz"),
            "timing_route_nodes_path": str(DATA_DIR / "nodes" / f"{sid}.npz"),
            "timing_route_net_edges_path": str(DATA_DIR / "net_edges" / f"{sid}.npz"),
            "timing_pin_positions_path": str(pin_file),
            "delay_unit": "ns",
            "analysis_type": "early_late_and_rise_fall",
            "corner": "unspecified_PVT",
            "label_source": "CircuitNet SDF net_edges[:,2:]",
            "context_grid": grid,
        })
    return rows


def decode_one_layout(row):
    load_cached_layout(row, "keep", "mask", "route", "route", LAYOUT_CACHE)
    return row["sample_id"]


def build_conditioner_cache(manifest_rows: list[dict]):
    COND_CACHE.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    args = SimpleNamespace(
        context_scales="c64",
        context_checkpoint=COND_CKPT,
        context_cache_dir=COND_CACHE,
        cache_context_in_memory=False,
        context_points=None,
        shuffle_context=False,
        finetune_conditioner=False,
        context_proj_dim=0,
        gen_cache_dir=None,
    )
    ctx = make_context(args, "conditioner", manifest_rows, device, Profile(device))
    t0 = time.time()
    with torch.no_grad():
        for i, row in enumerate(manifest_rows, 1):
            rp = pathlib.Path(row["routing_feature_path"])
            ctx._conditioned_maps(row, rp, sha256(rp))
            if i % 150 == 0 or i == len(manifest_rows):
                print(f"  conditioner {i}/{len(manifest_rows)} ({time.time()-t0:.1f}s)", flush=True)
    print(f"Conditioner cache DONE in {time.time()-t0:.1f}s", flush=True)

def main():
    t_start = time.time()
    c757 = pd.read_csv(N28_DIR / "cohort_usable.csv")
    rows_raw = c757.to_dict("records")

    print("=== Step 1: Auditing all 757 post_route vs place coordinates ===", flush=True)
    with ProcessPoolExecutor(max_workers=16) as pool:
        audits = list(pool.map(audit_one, rows_raw))

    df_a = pd.DataFrame(audits)
    df_a.to_csv(N28_DIR / "audit_757_per_layout.csv", index=False)
    summary = {
        "layouts": len(df_a),
        "shape_exact_match": int(df_a["shape_match"].sum()),
        "post_route_win_xy": int(df_a["pr_win_xy"].sum()),
        "place_win_xy": int(df_a["pl_win_xy"].sum()),
        "pr_outside_total": int(df_a["pr_outside"].sum()),
        "pl_outside_total": int(df_a["pl_outside"].sum()),
        "by_family": {},
    }
    for fam, g in df_a.groupby("base_design"):
        summary["by_family"][fam] = {
            "layouts": int(len(g)),
            "median_pr_node_rate": float(g["pr_node_rate"].median()),
            "median_pl_node_rate": float(g["pl_node_rate"].median()),
            "median_pr_arc_rate": float(g["pr_arc_rate"].median()),
            "median_pl_arc_rate": float(g["pl_arc_rate"].median()),
            "median_shared_arc_rate": float(g["shared_arc_rate"].median()),
            "median_shift_p50_um": float(g["shift_p50_um"].median()),
            "median_shift_p90_um": float(g["shift_p90_um"].median()),
            "pr_win_xy": int(g["pr_win_xy"].sum()),
            "pl_win_xy": int(g["pl_win_xy"].sum()),
            "pr_rudy_spearman": float(g["pr_rudy_spearman"].median()),
            "pl_rudy_spearman": float(g["pl_rudy_spearman"].median()),
            "pr_cd_spearman": float(g["pr_cd_spearman"].median()),
            "pl_cd_spearman": float(g["pl_cd_spearman"].median()),
        }
    (N28_DIR / "audit_757_summary.json").write_text(json.dumps(summary, indent=2))
    print("Audit summary:", json.dumps(summary, indent=2), flush=True)

    # Note: verify place vs post_route gcell grid shapes; use per-stage shape or assert exact match
    shape_map_pr = {r["sample_id"]: r["pr_shape"] for r in audits}
    shape_map_pl = {r["sample_id"]: r["pl_shape"] for r in audits}

    print("\n=== Step 2: Building 3 Leave-One-Family-Out Fold Manifests ===", flush=True)
    FOLDS_DIR.mkdir(parents=True, exist_ok=True)
    all_decode_rows = []
    for test_fam in FAMILIES:
        fold_dir = FOLDS_DIR / test_fam
        fold_dir.mkdir(parents=True, exist_ok=True)
        test_df = c757[c757["base_design"] == test_fam].copy()
        pool_df = c757[c757["base_design"] != test_fam].copy()
        # Deterministic stratified ~15% val from each remaining family-macro_variant
        pool_df["strat_key"] = pool_df["base_design"].astype(str) + "-" + pool_df["macro_variant"].astype(str)
        val_idx = set()
        for sk, g in pool_df.groupby("strat_key"):
            gs = g.sort_values("ordinal")
            n_val = max(1, round(0.15 * len(gs)))
            step = len(gs) / n_val
            for j in range(n_val):
                val_idx.add(gs.iloc[min(len(gs)-1, int(round(j * step + step * 0.5)))]["sample_id"])
        val_df = pool_df[pool_df["sample_id"].isin(val_idx)].copy()
        tr_df = pool_df[~pool_df["sample_id"].isin(val_idx)].copy()
        assert not (set(tr_df["sample_id"]) & set(val_df["sample_id"]))
        assert not (set(tr_df["sample_id"]) & set(test_df["sample_id"]))

        for stage, smap in (("post_route", shape_map_pr), ("place", shape_map_pl)):
            for sp_name, sub_df in (("train", tr_df), ("val", val_df), ("test", test_df)):
                rows = make_manifest_rows(sub_df, sp_name, stage, smap)
                out_csv = fold_dir / f"{stage}_{sp_name}.csv"
                with out_csv.open("w", newline="", encoding="utf-8") as fh:
                    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                    w.writeheader()
                    w.writerows(rows)
            if test_fam == FAMILIES[0]:
                pass
        print(f"  Fold test={test_fam}: train={len(tr_df)}, val={len(val_df)}, test={len(test_df)}", flush=True)

    # Also pre-decode all 757 post_route + 757 place layouts into shared LAYOUT_CACHE
    # Use split="train" canonical rows from all 3 families for layout cache (remember layout_cache keys depend on row dict! WAIT!)
    # CRITICAL: layout_cache key hashes `row` dict including `row["split"]`!! So we must pre-decode the actual rows from each fold OR share by using identical manifest paths!
    # Check: decoding all unique `(sample_id, split, stage)` rows across 3 folds = 2*3*757 = ~4542? NO, wait: train/val splits share `split="train"` across 2 folds! Better: decode directly inside worker or pre-decode all fold manifests (actually decoding 757x2 only takes ~30s? Let's test!).
    LAYOUT_CACHE.mkdir(parents=True, exist_ok=True)
    unique_rows = {}
    for test_fam in FAMILIES:
        for stage in ("post_route", "place"):
            for sp in ("train", "val", "test"):
                for r in read_manifest(FOLDS_DIR / test_fam / f"{stage}_{sp}.csv"):
                    k = hashlib.sha256(json.dumps(r, sort_keys=True).encode()).hexdigest()
                    unique_rows[k] = r
    print(f"\n=== Step 3: Pre-decoding {len(unique_rows)} unique fold-split layout cache entries (16 workers) ===", flush=True)
    with ProcessPoolExecutor(max_workers=16) as pool:
        for i, _ in enumerate(pool.map(decode_one_layout, unique_rows.values()), 1):
            if i % 500 == 0 or i == len(unique_rows):
                print(f"  layouts decoded {i}/{len(unique_rows)}", flush=True)

    print("\n=== Step 4: Extracting N28 conditioner raw,c64 cache on gpu04 GPU 0 ===", flush=True)
    cond_rows = make_manifest_rows(c757, 'train', 'post_route', shape_map_pr)
    build_conditioner_cache(cond_rows)
    print(f"\nALL N28_757 PREP & BUILD FINISHED IN {time.time()-t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
