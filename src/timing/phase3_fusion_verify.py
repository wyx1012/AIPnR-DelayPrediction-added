"""Independently verify fusion NPZs, generated maps, and physical GPU activity."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .export_maps import (DEFAULT_GEN_CACHE, LDM, MANIFESTS, PHASE3B, ROOT, SAMPLER, SAMPLER_TAG, VAE,
                          atomic_write, cache_metadata, cache_path, manifest_layouts, read_entry)
from .phase3a_verify import FIELDS, output_identity, verify_run
from .phase3_fusion_run import (ARMS, CONDITIONER_CACHE, LAYOUT_CACHE, SEEDS, SHUFFLED, STAGE_ONE,
                                check_diff, rows_from)
from .runtime import sha256


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_generated():
    summary = read_json(DEFAULT_GEN_CACHE / "gen_cong_summary.json")
    layouts = manifest_layouts(MANIFESTS)
    entries = summary["entries"]
    ldm_sha, vae_sha = sha256(LDM), sha256(VAE)
    equivalence = summary["equivalence"]
    if (len(layouts) != summary["layout_count"] or len(layouts) != 362 or set(entries) != set(layouts)
            or summary["ldm_ckpt_sha256"] != ldm_sha or summary["vae_sha256"] != vae_sha
            or summary["manifests"] != {str(path): sha256(path) for path in MANIFESTS}
            or summary["sampler_tag"] != SAMPLER_TAG or summary["cuda_visible_devices"] != "1"
            or not 0 <= equivalence["max_abs_diff"] <= 1e-6 or not equivalence["sample_ids"]
            or equivalence["reference_sha256"] != sha256(SAMPLER)):
        raise ValueError("Unexpected generated map manifest, model provenance, or equivalence result")

    files, size, minimum_variance, maximum_variance = set(), 0, float("inf"), 0.0
    for sample, (source, expected_sha) in layouts.items():
        actual = sha256(source)
        meta = cache_metadata(sample, actual, ldm_sha, vae_sha)
        path = cache_path(DEFAULT_GEN_CACHE, meta)
        entry = read_entry(path, meta)
        recorded = entries[sample]
        if (actual != expected_sha or recorded["input_sha256"] != actual or recorded["file"] != path.name
                or recorded["bytes"] != path.stat().st_size
                or sample not in entry["profile"]["batch_sample_ids"]
                or entry["profile"]["sampling_decode_seconds"] <= 0):
            raise ValueError(f"{sample}: generated cache has inconsistent provenance or profiling")
        variance = entry["maps"][0, 1]
        minimum_variance = min(minimum_variance, variance.min().item())
        maximum_variance = max(maximum_variance, variance.max().item())
        files.add(path)
        size += recorded["bytes"]
    if files != set(DEFAULT_GEN_CACHE.glob("*.pt")) or size != summary["cache_bytes"]:
        raise ValueError("Generated cache file inventory differs from its summary")
    return {"layout_count": len(files), "cache_bytes": size,
            "variance_range": [minimum_variance, maximum_variance], "equivalence": equivalence}


def verify_gpu(audit, expected_logs):
    jobs = {}
    gpu0 = snapshots = memory = 0
    for line in audit.read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        if rec["event"] == "start":
            jobs[rec["pid"]] = {**rec, "seen_on_gpu1": 0, "snapshots": 0, "snapshot_gap_seconds": 0.0,
                               "last_sample": rec["timestamp"]}
            continue
        if rec["event"] == "finish":
            jobs[rec["pid"]].update(exit_code=rec["exit_code"], wall_seconds=rec["wall_seconds"])
            continue
        job = jobs[rec["job_pid"]]
        snapshots += 1
        job["snapshots"] += 1
        job["snapshot_gap_seconds"] = max(job["snapshot_gap_seconds"], rec["timestamp"] - job["last_sample"])
        job["last_sample"] = rec["timestamp"]
        for uuid, pid, used_mib in rec["processes"]:
            if uuid == job["gpu_uuids"]["0"]:
                gpu0 += 1
            if int(pid) == job["pid"]:
                if uuid != job["gpu_uuids"]["1"]:
                    raise ValueError(f"Registered process ran on a GPU other than physical 1: {rec}")
                job["seen_on_gpu1"] += 1
                memory = max(memory, int(used_mib))
    if gpu0 or not jobs:
        raise ValueError(f"GPU audit failed at {audit}: GPU 0 observations={gpu0}")
    for job in jobs.values():
        if job["devices"] != "1" or job["device_order"] != "PCI_BUS_ID" or "exit_code" not in job:
            raise ValueError(f"Invalid or incomplete GPU audit for {job['log']}")
        if not job["exit_code"] and not job["seen_on_gpu1"]:
            raise ValueError(f"Successful CUDA job was never observed on GPU 1: {job['log']}")
    successful_logs = {Path(job["log"]) for job in jobs.values() if job["exit_code"] == 0}
    if not set(expected_logs).issubset(successful_logs):
        raise ValueError(f"{audit}: no successful GPU 1 audit for {set(expected_logs) - successful_logs}")
    return {"gpu0_compute_observations": gpu0, "snapshots": snapshots, "peak_job_memory_mib": memory,
            "maximum_snapshot_gap_seconds": max(job["snapshot_gap_seconds"] for job in jobs.values()),
            "jobs": list(jobs.values())}


def verify_outputs(directory, reference, rows, *, check_source=True, include_micro_totals=False):
    identity = output_identity(directory)
    result = verify_run(directory, reference, {row["sample_id"]: row for row in rows},
                        check_source=check_source, include_micro_totals=include_micro_totals)
    if output_identity(directory) != identity:
        raise ValueError(f"{directory}: predictions changed during independent recomputation")
    return {**result, "output_identity": identity}


def prediction_archive(directory, sample):
    row, = (row for row in rows_from(directory / "prediction_index.csv") if row["sample_id"] == sample)
    return directory / row["file"]


def verify_legacy(directory, sample):
    old = PHASE3B / "runs/42/route/D_c64/test"
    with (np.load(prediction_archive(directory, sample), allow_pickle=False) as actual,
          np.load(prediction_archive(old, sample), allow_pickle=False) as expected):
        for field in FIELDS:
            if not np.array_equal(actual[field], expected[field], equal_nan=True):
                raise ValueError(f"Legacy Phase 3B D_c64 export changed for {sample}, {field}")
    return {"sample_id": sample, "exact_equal_fields": list(FIELDS), "max_abs_prediction_diff_ns": 0.0}


def verify_live():
    """Compare the eval CLI export to a full live EMA model and the disk-cache control."""
    from types import SimpleNamespace

    from .dataset import TargetTransform
    from .evaluate import predict
    from .layout_cache import load_cached_layout
    from .model import make_model
    from .routing_context import ArcSpatialSampler, ConditionerExtractor, congestion_input, make_context
    from .runtime import Profile, setup

    root = ROOT / "smoke"
    run = root / "CD_c64_ft"
    ckpt = torch.load(run / "train/checkpoint.pt", map_location="cpu", weights_only=True)
    state = ckpt["conditioner_state_dict"]
    device = setup(42, "cuda")
    row, = rows_from(root / "test_manifest.csv")
    sample = row["sample_id"]
    layout = load_cached_layout(row, "keep", "mask", "route", "route", LAYOUT_CACHE)
    graph = layout.batch(np.arange(len(layout.labels_ns)), device, with_context=True)
    model = make_model(**ckpt["model_args"])
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.to(device).eval()
    config = ckpt["context"]
    ema = ConditionerExtractor(config["checkpoint"], "n14", device).model
    ema_state = ema.state_dict()
    expected_names = {name for name in ema_state if name.split(".")[0] == "zero64"
                      or name.split(".")[1] in ("in_conv", "in_norm", "chan_attn", "stage1")}
    if set(state) != expected_names:
        raise ValueError("Fine-tuned state does not contain exactly the used c64 parameters")
    weight_diffs = {name: (value - ema_state[name].cpu()).abs().max().item() for name, value in state.items()}
    if not any(weight_diffs.values()):
        raise ValueError("Fine-tuned weights are identical to EMA initialization")
    metadata = read_json(run / "train/run_metadata.json")
    if (not metadata["deterministic_warn_only"] or not ckpt["finetune_conditioner"]
            or any(not torch.equal(value, torch.tensor(metadata["conditioner_state_dict"][name],
                                                      dtype=value.dtype)) for name, value in state.items())):
        raise ValueError("Fine-tuning metadata and checkpoint disagree")

    ema.load_state_dict({**ema_state, **state}, strict=True)
    raw = congestion_input(row["routing_feature_path"], ()).to(device)
    with torch.no_grad():
        c64, _, _ = ema(raw)
    live = ArcSpatialSampler({"raw": raw, "c64": c64}, layout.context_frame, config["points"])
    options = SimpleNamespace(context_scales="raw,c64", context_points=config["points"], shuffle_context=False,
                              context_checkpoint=Path(config["checkpoint"]), context_cache_dir=CONDITIONER_CACHE)
    frozen_context = make_context(options, "conditioner", [row], device, Profile(device))
    frozen = frozen_context.prepare(row, layout)
    if len(frozen_context.cache_files) != 1:
        raise ValueError("Frozen comparison did not read the Phase 3B c64 cache")
    transform = TargetTransform(**ckpt["target_transform"])
    live_pred = predict(model, graph, transform, 32768, live)
    frozen_pred = predict(model, graph, transform, 32768, frozen)
    with np.load(prediction_archive(run / "test", sample), allow_pickle=False) as exported:
        cli_pred = exported["y_pred"]
    live_diff = float(np.max(np.abs(cli_pred - live_pred)))
    frozen_diff = float(np.max(np.abs(cli_pred - frozen_pred)))
    if live_diff > 1e-6 or frozen_diff <= 1e-6:
        raise ValueError(f"Fine-tuned eval disagrees with live forward or matches frozen cache: {live_diff}, {frozen_diff}")
    summary = read_json(run / "test/timing_summary.json")
    if (summary["context"]["cache_files_bytes"] or "conditioner_cache_load" in summary["stages"]
            or summary["context"]["configuration"]["weight_source"] != "conditioner_state_dict"):
        raise ValueError("Fine-tuned evaluate.py used unexpected context provenance")
    result = {"sample_id": sample, "conditioner_tensors": len(state),
              "conditioner_tensors_updated": sum(value > 0 for value in weight_diffs.values()),
              "max_abs_weight_update": max(weight_diffs.values()), "cli_vs_live_max_abs_diff_ns": live_diff,
              "cli_vs_frozen_max_abs_diff_ns": frozen_diff,
              "c64_live_vs_frozen_max_abs_diff": (c64 - frozen.maps["c64"]).abs().max().item(),
              "frozen_cache_files_used_by_cli": len(summary["context"]["cache_files_bytes"])}
    atomic_write(root / "conditioner_live_verification.json", result)
    print(result, flush=True)


def verify_smoke():
    root = ROOT / "smoke"
    rows = rows_from(root / "test_manifest.csv")
    reference = {}
    runs = {}
    for arm in STAGE_ONE:
        run = root / arm
        record = read_json(run / "train/run_metadata.json")
        check_arm(run / "test", arm, record, seed=42, test_layouts=1)
        if (record["hyperparameters"]["epochs"] != 1 or record["optimizer_steps"] != 2
                or record["train_layouts"] != 2 or record["val_layouts"] != 1):
            raise ValueError(f"{arm}: unexpected smoke training budget")
        runs[arm] = verify_outputs(run / "test", reference, rows)
    legacy = root / "legacy_D_c64/test"
    runs["legacy_D_c64"] = {**verify_outputs(legacy, reference, rows),
                           **verify_legacy(legacy, rows[0]["sample_id"])}
    logs = [root / arm / name for arm in STAGE_ONE for name in ("train.log", "test.log")]
    logs.extend((root / "legacy_D_c64/test.log", root / "conditioner_live.log"))
    return {"runs": runs, "conditioner": read_json(root / "conditioner_live_verification.json"),
            "gpu": verify_gpu(root / "gpu_jobs.jsonl", logs)}


def check_arm(test, arm, train, *, seed, test_layouts, shuffled=False):
    scales, projection, finetune = ARMS[arm]
    summary = read_json(test / "timing_summary.json")
    config = summary["context"]["configuration"]
    expected = {"seed": seed, "graph_stage": "route", "label_stage": "route", "split": "test",
                "model": "conditioner", "layout_count": test_layouts, "export_format": "npz",
                "checkpoint_epoch": train["best_epoch"], "checkpoint_sha256": train["checkpoint_sha256"],
                "manifest_sha256": train["manifest_sha256"], "target_transform": train["target_transform"],
                "zero_policy": "keep", "context_proj_dim": projection, "finetune_conditioner": finetune,
                "cuda_visible_devices": "1", "context_scale_dims": config["scale_dims"]}
    if (any(summary[key] != value for key, value in expected.items())
            or summary["hard_subsets"]["train_quantiles_inclusive"] != train["thresholds"]
            or config["scales"] != scales.split(",") or config["shuffle"] != shuffled
            or config["node"] != "n14" or train["context_proj_dim"] != projection
            or train["finetune_conditioner"] != finetune or train["deterministic_warn_only"] != finetune):
        raise ValueError(f"{test}: evaluation context or protocol mismatch")


def verify_sweep():
    from .stages import manifest_fingerprint

    manifests = MANIFESTS[:3]
    fingerprint = manifest_fingerprint(manifests, sha256)
    fit = read_json(PHASE3B / "train_preprocessing.json")["stages"]["route"]
    rows = rows_from(MANIFESTS[2])
    train_rows = rows_from(MANIFESTS[0])
    baseline = read_json(PHASE3B / "runs/42/route/D_c64/verification.json")
    reference = baseline["arc_signatures"]
    runs = {}
    for seed in SEEDS:
        for arm in ARMS:
            key = f"{seed}/route/{arm}"
            run = ROOT / "runs" / key
            train = read_json(run / "train/run_metadata.json")
            history = rows_from(run / "train/loss_history.csv")
            best = min(history, key=lambda row: float(row["val_loss"]))
            expected = {"seed": seed, "epochs": 15, "width": 64, "layers": 2, "lr": 0.001,
                        "batch_edges": 32768, "loss": "huber", "target_transform": "log1p",
                        "zero_policy": "keep", "missing_positions": "mask", "graph_stage": "route",
                        "label_stage": "route", "device": "cuda", "shuffle_layouts": True,
                        "no_validation": False}
            if (any(train["hyperparameters"][key] != value for key, value in expected.items())
                    or train["loss_huber_delta"] != 1 or len(history) != 15
                    or train["optimizer_steps"] != 3840 or train["train_layouts"] != 256 or train["val_layouts"] != 48
                    or train["best_epoch"] != int(best["epoch"]) or train["best_val_loss"] != float(best["val_loss"])
                    or train["manifest_sha256"] != fingerprint
                    or train["checkpoint_sha256"] != sha256(run / "train/checkpoint.pt")
                    or [row["sample_id"] for row in train["train_inputs"]] != [row["sample_id"] for row in train_rows]
                    or any(train[name] != fit[name] for name in ("target_transform", "thresholds"))):
                raise ValueError(f"{run}: training deviates from the registered Phase 3B route protocol")
            check_arm(run / "test", arm, train, seed=seed, test_layouts=35)
            runs[key] = verify_outputs(run / "test", reference, rows)
            if seed == 42 and arm in SHUFFLED:
                shuffled = run.with_name(arm + "_shuffled") / "test"
                check_arm(shuffled, arm, train, seed=seed, test_layouts=35, shuffled=True)
                runs[key + "_shuffled"] = verify_outputs(shuffled, reference, rows)
            print(f"Verified {key}", flush=True)
    logs = [ROOT / "runs" / key / "test.log" for key in runs]
    logs.extend(ROOT / "runs" / str(seed) / "route" / arm / "train.log" for seed in SEEDS for arm in ARMS)
    return {"runs": runs, "gpu": verify_gpu(ROOT / "runs/gpu_jobs.jsonl", logs)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("live", "stage1", "sweep"))
    args = parser.parse_args()
    check_diff()
    if args.action == "live":
        verify_live()
        check_diff()
        return
    torch.set_num_threads(2)
    result = verify_smoke() if args.action == "stage1" else verify_sweep()
    result["generated_maps"] = verify_generated()
    result["export_gpu"] = verify_gpu(ROOT / "cache/gpu_jobs.jsonl", [ROOT / "cache/export_maps.log"])
    check_diff()
    result["tracked_diff_exit"] = 0
    path = ROOT / ("stage1_verification.json" if args.action == "stage1" else "verification.json")
    atomic_write(path, result)
    print(f"Wrote {path}", flush=True)


if __name__ == "__main__":
    main()
