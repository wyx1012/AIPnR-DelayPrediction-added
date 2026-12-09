#!/usr/bin/env python3
"""Prepare 5,069-layout HeteroDAG topology, combinational paths, and sharded DDIM gen_cong caches."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import time

import torch

from .export_maps import (
    LDM,
    VAE,
    atomic_write,
    cache_metadata,
    cache_path,
    generate,
    load_sampler,
    read_entry,
)
from .hetero_dag_model import load_or_build_topology
from .layout_cache import load_cached_layout
from .routing_context import congestion_input
from .runtime import read_manifest, setup, sha256
from .unified_timing import sample_comb_paths_for_layout


def _prep_one_topo(args_tuple: tuple[dict, str, str, str]):
    row, lay_dir_s, topo_dir_s, path_dir_s = args_tuple
    lay = load_cached_layout(row, "keep", "mask", "route", "route", Path(lay_dir_s))
    topo = load_or_build_topology(row, lay, Path(topo_dir_s), stage="route")
    if path_dir_s:
        sample_comb_paths_for_layout(row, lay, topo, Path(path_dir_s), seed=42)
    return row["sample_id"]


def build_topo_and_paths(manifests: list[Path], lay_dir: Path, topo_dir: Path, path_dir: Path | None, workers: int):
    t0 = time.monotonic()
    unique = {}
    for mp in manifests:
        for r in read_manifest(mp):
            unique.setdefault(r["sample_id"], r)
    rows = list(unique.values())
    topo_dir.mkdir(parents=True, exist_ok=True)
    if path_dir is not None:
        path_dir.mkdir(parents=True, exist_ok=True)
    tasks = [(r, str(lay_dir), str(topo_dir), str(path_dir) if path_dir else "") for r in rows]
    done = 0
    if workers <= 1:
        for t in tasks:
            _prep_one_topo(t)
            done += 1
            if done % 500 == 0 or done == len(tasks):
                print(f"[TOPO/PATH] {done}/{len(tasks)} ({time.monotonic()-t0:.1f}s)", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for _ in ex.map(_prep_one_topo, tasks, chunksize=16):
                done += 1
                if done % 500 == 0 or done == len(tasks):
                    print(f"[TOPO/PATH] {done}/{len(tasks)} ({time.monotonic()-t0:.1f}s)", flush=True)


def build_gen_cong_shard(
    manifests: list[Path],
    gen_dir: Path,
    batch_size: int,
    shard_idx: int,
    num_shards: int,
):
    t0 = time.monotonic()
    device = setup(1234, "cuda:0")
    gen_dir.mkdir(parents=True, exist_ok=True)
    unique = {}
    for mp in manifests:
        for r in read_manifest(mp):
            unique.setdefault(r["sample_id"], r)
    items = sorted(unique.items(), key=lambda kv: kv[0])
    ldm_sha, vae_sha = sha256(LDM), sha256(VAE)

    pending = []
    reused = 0
    for idx, (sample, r) in enumerate(items):
        rpath = Path(r["routing_feature_path"])
        exp_sha = r.get("routing_feature_release_sha256") or sha256(rpath)
        meta = cache_metadata(sample, exp_sha, ldm_sha, vae_sha)
        out_p = cache_path(gen_dir, meta)
        if out_p.is_file():
            reused += 1
            continue
        if (idx % num_shards) == shard_idx:
            actual_sha = sha256(rpath)
            if actual_sha != exp_sha:
                raise ValueError(f"{sample}: raster SHA-256 mismatch")
            pending.append((sample, rpath, out_p, meta))

    print(f"[GEN SHARD {shard_idx}/{num_shards}] total={len(items)} reused={reused} pending_this_shard={len(pending)}", flush=True)
    if not pending:
        return

    official, models, params = load_sampler(device)
    for offset in range(0, len(pending), batch_size):
        batch = pending[offset : offset + batch_size]
        names = [x[0] for x in batch]
        feat = torch.cat([congestion_input(p, ()) for _, p, _, _ in batch]).to(device)
        torch.cuda.synchronize(device)
        ts = time.perf_counter()
        maps = generate(official, models, params, feat, names)
        torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - ts
        if not torch.isfinite(maps).all():
            raise FloatingPointError(f"Nonfinite generated map in {names}")
        stats = {
            "sampling_decode_batch_seconds": elapsed,
            "sampling_decode_seconds": elapsed / len(batch),
            "peak_cuda_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
            "peak_cuda_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
            "batch_sample_ids": names,
        }
        cpu_maps = maps.cpu()
        for i, (_, _, out_p, meta) in enumerate(batch):
            atomic_write(out_p, {"metadata": meta, "maps": cpu_maps[i : i + 1].clone(), "profile": stats}, tensor=True)
        done = min(offset + len(batch), len(pending))
        if done % (batch_size * 5) == 0 or done == len(pending):
            print(
                f"[GEN SHARD {shard_idx}/{num_shards}] {done}/{len(pending)} "
                f"(batch={elapsed:.2f}s, total={time.monotonic()-t0:.1f}s)",
                flush=True,
            )


def main():
    p = argparse.ArgumentParser(description="Prepare 5,069 caches for Unified-V2")
    p.add_argument("--manifest", type=Path, action="append", required=True)
    p.add_argument("--mode", choices=("topo", "gen", "both"), required=True)
    p.add_argument("--layout-cache-dir", type=Path, required=True)
    p.add_argument("--topo-cache-dir", type=Path, required=True)
    p.add_argument("--path-cache-dir", type=Path)
    p.add_argument("--gen-cache-dir", type=Path)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--shard-idx", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    args = p.parse_args()

    if args.mode in ("topo", "both"):
        build_topo_and_paths(args.manifest, args.layout_cache_dir, args.topo_cache_dir, args.path_cache_dir, args.workers)
    if args.mode in ("gen", "both"):
        if args.gen_cache_dir is None:
            raise ValueError("--gen-cache-dir required")
        build_gen_cong_shard(args.manifest, args.gen_cache_dir, args.batch_size, args.shard_idx, args.num_shards)


if __name__ == "__main__":
    main()
