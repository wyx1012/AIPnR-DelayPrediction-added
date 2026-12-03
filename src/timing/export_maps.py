"""Export reproducible N14 congestion LDM mean and population variance maps."""

import argparse
import ast
import csv
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
import time

import numpy as np
import torch

from .routing_context import congestion_input
from .runtime import setup, sha256

PHASE3B = Path("reproduction/timing/phase3_multifamily")
ROOT = Path("reproduction/timing/phase3_fusion_ext")
DEFAULT_GEN_CACHE = ROOT / "cache/gen_cong"
ALL_N14_CACHE = ROOT.with_name("phase3_all_n14_families") / "cache/gen_cong"
MANIFESTS = tuple(PHASE3B / f"{split}_manifest.csv" for split in ("train", "val", "test", "test_all58"))
LDM = Path("reproduction/test_eval/checkpoints/n14_cong_control/ldm_Cong_control_best_gen.pt")
VAE = Path("ckpts/checkpoints/n14/vae_Cong_best_ldm.pt")
VAE_DIR = Path("src/n14/cong_vae")
SAMPLER = Path("src/n14/ldm_control/latent_sampler.py")
STEPS, ETA, CFG, Z_CLIP, DRAWS, SEED = 100, 0.0, 0.0, 3.0, 8, 1234
SAMPLER_TAG = "n14-official-ddim-fp32-s100-e0-cfg0-z3-n8-seed1234-v1"


def manifest_layouts(manifests):
    unique = {}
    for path in manifests:
        with path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                sample = row["sample_id"]
                if row["node"].lower() != "n14" or not row["routing_feature_release_sha256"]:
                    raise ValueError(f"{path}: {sample} requires a verified N14 congestion raster")
                identity = (Path(row["routing_feature_path"]), row["routing_feature_release_sha256"])
                if unique.setdefault(sample, identity) != identity:
                    raise ValueError(f"{sample}: inconsistent raster provenance across manifests")
    if not unique:
        raise ValueError("No layouts in the input manifests")
    return unique


def cache_metadata(sample, input_sha, ldm_sha, vae_sha):
    return {"key": [sample, ldm_sha[:16], vae_sha[:16], SAMPLER_TAG],
            "input_sha256": input_sha, "ldm_ckpt_sha256": ldm_sha, "vae_sha256": vae_sha}


def cache_path(directory, metadata):
    key = hashlib.sha256(json.dumps(metadata["key"]).encode()).hexdigest()
    return directory / f"{key}.pt"


def read_entry(path, metadata):
    entry = torch.load(path, map_location="cpu", weights_only=True)
    maps = entry["maps"]
    if (entry["metadata"] != metadata or maps.shape != (1, 2, 256, 256)
            or maps.dtype != torch.float32 or not torch.isfinite(maps).all()
            or (maps[:, 0] < 0).any() or (maps[:, 0] > 1).any() or (maps[:, 1] < 0).any()):
        raise ValueError(f"{path}: generated map identity, shape or range mismatch")
    return entry


def atomic_write(path, data, *, tensor=False):
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            if tensor:
                torch.save(data, handle)
            else:
                handle.write((json.dumps(data, indent=2, allow_nan=False) + "\n").encode())
            handle.flush()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def load_sampler(device):
    # The official script imports its sibling modules by their top-level names.
    sys.path.insert(0, str(SAMPLER.resolve().parent))
    try:
        official = importlib.import_module("latent_sampler")
    finally:
        sys.path.pop(0)
    if Path(official.__file__).resolve() != SAMPLER.resolve():
        raise RuntimeError("Imported the wrong latent_sampler")
    # Verify the embedded VAE path before the official loader opens it.
    meta = torch.load(LDM, map_location="meta", weights_only=True, mmap=True)
    if (Path(meta["ae_ckpt"]).resolve() != VAE.resolve() or meta["task"] != "Congestion"
            or meta["tech"].lower() != "n14" or meta["z_clip"] != Z_CLIP
            or meta["drop_feat_ch"] or meta["C_feat"] != 11):
        raise ValueError("Official N14 congestion checkpoint provenance mismatch")
    net, conditioner, vae, ck, mean, std, clip = official.load_checkpoint(
        str(LDM), str(VAE_DIR), device)
    alpha = torch.tensor(np.cumprod(1.0 - official.build_betas(ck["diffusion_steps"], ck["beta_schedule"])),
                         dtype=torch.float32, device=device)
    return official, (net, conditioner, vae, alpha), (
        ck["pred_type"].lower(), ck["latent_ch"], ck["H_latent"], ck["W_latent"], mean, std, clip)


@torch.no_grad()
def generate(official, models, params, feat, names):
    net, conditioner, vae, alpha = models
    pred_type, channels, height, width, mean, std, clip = params
    gens = []
    for k in range(DRAWS):
        noise = official._make_noise(len(names), channels, height, width, feat.device, SEED, names, k)
        gens.append(official.ddim_sample(
            net, conditioner, vae, feat, alpha, pred_type, STEPS, ETA, CFG,
            channels, height, width, noise, mean, std, clip, SEED ^ (k * 0x1F2E3D4C)))
    draws = torch.stack(gens, 0)
    return torch.cat((draws.mean(0).clamp(0, 1), torch.var(draws, dim=0, unbiased=False)), 1)


def verify_equivalence(official, models, params, batch, maps):
    """Execute the draw and reduction statements directly from official main()."""
    net, conditioner, vae, alpha_bar = models
    pred_type, latent_ch, H_lat, W_lat, z_mean, z_std, z_clip = params
    names = [sample for sample, _ in batch]
    features = (official.LatentDataset.__getitem__.__globals__["_feat_to_chw"](
        np.load(path, allow_pickle=False).astype(np.float32)) for _, path in batch)
    feat = torch.from_numpy(np.ascontiguousarray(np.stack(list(features)))).to(maps.device)
    device, B, seed, cfg_scale = feat.device, len(names), SEED, CFG
    args = argparse.Namespace(N=DRAWS, steps=STEPS, eta=ETA)
    tree = ast.parse(SAMPLER.read_text(encoding="utf-8"), filename=str(SAMPLER))
    main = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "main")
    loop = next(node for node in ast.walk(main) if isinstance(node, ast.For)
                and isinstance(node.iter, ast.Call) and isinstance(node.iter.func, ast.Name)
                and node.iter.func.id == "enumerate")
    start, end = (next(i for i, node in enumerate(loop.body)
                       if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
                       and node.targets[0].id == name) for name in ("gens", "var_map"))
    scope = {**vars(official), **locals()}
    exec(compile(ast.Module(body=loop.body[start:end + 1], type_ignores=[]), str(SAMPLER), "exec"), scope)
    reference = torch.cat((scope["mean_pred"].clamp(0, 1), scope["var_map"]), 1)
    delta = (maps - reference).abs().amax(dim=(0, 2, 3)).cpu().tolist()
    if not all(0 <= value <= 1e-6 for value in delta):
        raise AssertionError(f"Official sampler disagrees with export: {delta}")
    return {"sample_ids": names, "batch_size": B, "mean_max_abs_diff": delta[0],
            "variance_max_abs_diff": delta[1], "max_abs_diff": max(delta),
            "reference": str(SAMPLER), "reference_sha256": sha256(SAMPLER)}


def export(manifests, directory, batch_size):
    started = time.perf_counter()
    approved = (ROOT.resolve(), ALL_N14_CACHE.resolve())
    if not any(directory.resolve().is_relative_to(root) for root in approved):
        raise ValueError(f"Generated caches must be written inside {ROOT} or {ALL_N14_CACHE}")
    device = setup(SEED, "cuda")
    layouts = manifest_layouts(manifests)
    ldm_sha, vae_sha = sha256(LDM), sha256(VAE)
    directory.mkdir(parents=True, exist_ok=True)
    pending, entries = [], {}
    for sample, (path, expected_sha) in layouts.items():
        actual_sha = sha256(path)
        if actual_sha != expected_sha:
            raise ValueError(f"{sample}: raster SHA-256 differs from manifest")
        meta = cache_metadata(sample, actual_sha, ldm_sha, vae_sha)
        output = cache_path(directory, meta)
        if output.is_file():
            cached = read_entry(output, meta)
            entries[sample] = {"file": output.name, "bytes": output.stat().st_size,
                               "input_sha256": actual_sha, **cached["profile"]}
        else:
            pending.append((sample, path, output, meta))

    summary_path = directory / "gen_cong_summary.json"
    previous = json.loads(summary_path.read_text()) if summary_path.is_file() else {}
    equivalence = (previous.get("equivalence") if previous.get("sampler_tag") == SAMPLER_TAG
                   and previous.get("ldm_ckpt_sha256") == ldm_sha
                   and previous.get("vae_sha256") == vae_sha else None)
    if equivalence and (equivalence["max_abs_diff"] > 1e-6
                        or equivalence["reference_sha256"] != sha256(SAMPLER)):
        equivalence = None
    if pending or equivalence is None:
        official, models, params = load_sampler(device)
    if not pending and equivalence is None:
        sample, (path, _) = next(iter(layouts.items()))
        names = entries[sample]["batch_sample_ids"]
        if all(name in layouts for name in names):
            original = [(name, layouts[name][0]) for name in names]
            cached = []
            for name in names:
                meta = cache_metadata(name, layouts[name][1], ldm_sha, vae_sha)
                cached.append(read_entry(cache_path(directory, meta), meta)["maps"])
            maps = torch.cat(cached).to(device)
        else:
            # A narrower manifest can reuse entries produced with a wider batch.
            original = [(sample, path)]
            maps = generate(official, models, params, congestion_input(path, ()).to(device), [sample])
        equivalence = verify_equivalence(official, models, params, original, maps)

    batches = []
    for offset in range(0, len(pending), batch_size):
        batch = pending[offset:offset + batch_size]
        names = [item[0] for item in batch]
        feat = torch.cat([congestion_input(path, ()) for _, path, _, _ in batch]).to(device)
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        sampling_started = time.perf_counter()
        maps = generate(official, models, params, feat, names)
        torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - sampling_started
        stats = {"sampling_decode_batch_seconds": elapsed, "sampling_decode_seconds": elapsed / len(batch),
                 "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device),
                 "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(device),
                 "batch_sample_ids": names}
        batches.append(stats)
        if not torch.isfinite(maps).all():
            raise FloatingPointError(f"Nonfinite generated map in {names}")
        if equivalence is None:
            equivalence = verify_equivalence(official, models, params,
                                             [(sample, path) for sample, path, _, _ in batch], maps)
            print(f"Official equivalence: {equivalence}", flush=True)
        cpu_maps = maps.cpu()
        for i, (sample, _, output, meta) in enumerate(batch):
            atomic_write(output, {"metadata": meta, "maps": cpu_maps[i:i+1].clone(), "profile": stats},
                         tensor=True)
            entries[sample] = {"file": output.name, "bytes": output.stat().st_size,
                               "input_sha256": meta["input_sha256"], **stats}
        print(f"Exported {len(entries)}/{len(layouts)} layouts; batch {len(batch)} in {elapsed:.2f}s",
              flush=True)

    result = {"sampler_tag": SAMPLER_TAG, "ldm_ckpt": str(LDM), "vae": str(VAE), "vae_dir": str(VAE_DIR),
              "ldm_ckpt_sha256": ldm_sha, "vae_sha256": vae_sha, "manifests": {
                  str(path): sha256(path) for path in manifests},
              "layout_count": len(entries), "generated_this_run": len(pending),
              "reused_this_run": len(entries) - len(pending), "batch_size": batch_size,
              "steps": STEPS, "eta": ETA, "cfg_scale": CFG, "z_clip": Z_CLIP, "draws": DRAWS, "seed": SEED,
              "channels": ["gen_mean", "gen_var"], "equivalence": equivalence,
              "wall_seconds": time.perf_counter() - started,
              "sampling_decode_seconds_this_run": sum(x["sampling_decode_batch_seconds"] for x in batches),
              "sampling_decode_seconds_all_entries": sum(x["sampling_decode_seconds"] for x in entries.values()),
              "peak_cuda_allocated_bytes": max(x["peak_cuda_allocated_bytes"] for x in entries.values()),
              "peak_cuda_reserved_bytes": max(x["peak_cuda_reserved_bytes"] for x in entries.values()),
              "cache_bytes": sum(x["bytes"] for x in entries.values()),
              "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
              "gpu": torch.cuda.get_device_name(device), "entries": entries}
    atomic_write(summary_path, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, action="append", help="Defaults to all four Phase 3B manifests")
    parser.add_argument("--gen-cache-dir", "--gen_cache_dir", type=Path, default=DEFAULT_GEN_CACHE)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    export(args.manifest or MANIFESTS, args.gen_cache_dir, args.batch_size)


if __name__ == "__main__":
    main()
