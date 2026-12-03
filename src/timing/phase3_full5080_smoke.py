"""Stage 1 preprocessing equivalence, context memory check and training runner."""

import argparse
from functools import partial
import math
import resource
import sys
import time
from types import SimpleNamespace

import torch

from . import phase3_full5080_preprocessing as compact, train
from .phase3_full5080_cache import CONDITIONER, LAYOUTS, context_args, open_layout
from .phase3_full5080_data import ROOT, archive, prior
from .runtime import Profile, read_manifest, setup, sha256

SMOKE = ROOT / "smoke"
SPOOL = SMOKE / "preprocessing_work"
TRAIN = ROOT / "train_manifest.csv"
VAL = ROOT / "val_manifest.csv"
OUTPUT = SMOKE / "train"


def audit_fit():
    manifest = prior.ROOT / "train_manifest.csv"
    expected = prior.read_json(prior.ROOT / "train_preprocessing.json")
    rows = read_manifest(manifest)
    if len(rows) != expected["training_layouts"] or sha256(manifest) != expected["manifest_sha256"]:
        raise ValueError("The 256-layout Phase 3B preprocessing manifest changed")
    results = {}
    for graph_stage, reference in expected["stages"].items():
        args = SimpleNamespace(zero_policy="keep", missing_positions="mask", graph_stage=graph_stage,
                               label_stage="route", layout_cache_dir=prior.ROOT / "cache/layouts", seed=42)
        make_samples = partial(train.load_samples, rows, args, None, "train")
        start = time.perf_counter()
        legacy = train.fit_preprocessing(make_samples(), "log1p", 0.9)
        legacy_seconds = time.perf_counter() - start
        start = time.perf_counter()
        volume = {}
        current = compact.fit_preprocessing(make_samples(), "log1p", 0.9, SPOOL, volume)
        compact_seconds = time.perf_counter() - start
        if legacy != current:
            raise ValueError(f"{graph_stage}: compact preprocessing differs from existing train.fit_preprocessing")
        transform, thresholds, inputs, _ = current
        if (volume["supervised_arcs"] != reference["supervised_arcs"] or
                volume["positive_scalars"] != reference["positive_scalar_labels"]):
            raise ValueError(f"{graph_stage}: supervised arc count differs from Phase 3B")
        actual = {**vars(transform), **thresholds}
        previous = {**reference["target_transform"], **reference["thresholds"]}
        diff = max(abs(actual[k] - v) for k, v in previous.items() if k != "kind")
        if actual["kind"] != previous["kind"] or diff > 1e-6:
            raise ValueError(f"{graph_stage}: compact preprocessing differs from archived statistics")
        results[graph_stage] = dict(max_abs_diff=diff, target_transform=vars(transform), thresholds=thresholds,
                                    legacy_seconds=legacy_seconds, compact_seconds=compact_seconds, **volume)
        print(f"256-layout preprocessing {graph_stage}: maximum difference {diff}", flush=True)
    archive.write_json(SMOKE / "preprocessing_equivalence.json", {
        "manifest_sha256": expected["manifest_sha256"], "layouts": len(rows), "stages": results,
        "legacy_and_compact_identical": True, "max_abs_diff": max(r["max_abs_diff"] for r in results.values())})


def context_pass(context, rows, tag):
    started = time.monotonic()
    current = torch.cuda.memory_allocated()
    resident = 0
    for index, row in enumerate(rows, 1):
        layout = open_layout(row)
        sampler = context.prepare(row, layout)
        resident += sum(t.numel() * t.element_size() for t in sampler.maps.values())
        del sampler, layout
        if index % 500 == 0:
            print(f"{tag}: {index}/{len(rows)} layouts", flush=True)
    torch.cuda.synchronize()
    kept = [value for _, sampler in context.ready.values() for value in sampler.maps.values()]
    return dict(seconds=time.monotonic() - started, layouts=len(rows),
                retained_cuda_tensor_bytes=sum(t.numel() * t.element_size() for t in kept if t.is_cuda),
                cumulative_map_tensor_bytes=resident, retained_layouts=len(context.ready),
                cuda_allocated_delta_bytes=torch.cuda.memory_allocated() - current,
                cuda_allocated_bytes=torch.cuda.memory_allocated(),
                cuda_reserved_bytes=torch.cuda.memory_reserved(), **context.profile.summary())


def compare_context(resident=False):
    rows = read_manifest([TRAIN, VAL])
    device = setup(42, "cuda")
    context = train.make_context(context_args("raw,c64", resident), "conditioner", rows, device, Profile(device))
    suffix = "resident_probe" if resident else "stream"
    evidence = context_pass(context, rows, suffix)
    assert_residency(evidence, len(rows) if resident else 0)
    archive.write_json(SMOKE / f"context_{suffix}.json", evidence)


def assert_residency(evidence, expected_layouts):
    expected_bytes = evidence["cumulative_map_tensor_bytes"] if expected_layouts else 0
    overhead = evidence["cuda_allocated_delta_bytes"] - expected_bytes
    evidence["cuda_allocator_overhead_bytes"] = overhead
    if (evidence["retained_layouts"] != expected_layouts or
            evidence["retained_cuda_tensor_bytes"] != expected_bytes or
            overhead < 0 or (not expected_layouts and overhead != 0) or
            evidence["cuda_allocated_bytes"] > evidence["cuda_reserved_bytes"]):
        raise ValueError(f"Context residency mismatch: measured {evidence!r}")


def fit_with_evidence(samples, transform, quantile, name):
    started = time.monotonic()
    start_hwm = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    volume = {}
    value = compact.fit_preprocessing(samples, transform, quantile, SPOOL, volume)
    archive.write_json(SMOKE / name, {
        **volume, "started_monotonic": started, "finished_monotonic": time.monotonic(),
        "hwm_before_bytes": start_hwm, "hwm_at_finish_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        "layouts": len(value[2]), "target_transform": vars(value[0]), "thresholds": value[1]})
    print(f"Preprocessing for {len(value[2])} layouts finished in {time.monotonic() - started:.2f}s", flush=True)
    return value


def preprocessing_probe():
    rows = read_manifest(TRAIN)
    args = SimpleNamespace(zero_policy="keep", missing_positions="mask", graph_stage="route",
                           label_stage="route", layout_cache_dir=LAYOUTS, seed=42)
    fit_with_evidence(train.load_samples(rows, args, None, "train"), "log1p", 0.9,
                      "preprocessing_probe.json")


def benchmark():
    def fit(samples, transform, quantile):
        return fit_with_evidence(samples, transform, quantile, "preprocessing.json")

    original_context = train.make_context
    original_fit = train.fit_preprocessing

    def warm(args, model, rows, device, profile):
        context = original_context(args, model, rows, device, profile)
        if context is None or not context.keep_in_memory:
            raise ValueError("The smoke benchmark needs all selected context maps in GPU memory")
        with torch.no_grad():
            evidence = context_pass(context, rows, "resident context")
        assert_residency(evidence, len(rows))
        archive.write_json(SMOKE / "context_warmup.json", evidence)
        return context

    sys.argv[1:] = [
        "--manifest", str(TRAIN), "--manifest", str(VAL), "--output-dir", str(OUTPUT),
        "--device", "cuda", "--model", "conditioner", "--context_scales", "raw,c64",
        "--context_proj_dim", "64", "--width", "64", "--layers", "2", "--batch_edges", "32768",
        "--lr", "0.001", "--loss", "huber", "--target_transform", "log1p", "--zero_policy", "keep",
        "--missing-positions", "mask", "--shuffle-layouts", "--cache_context_in_memory",
        "--graph_stage", "route", "--label_stage", "route", "--epochs", "1",
        "--layout_cache_dir", str(LAYOUTS), "--context_cache_dir", str(CONDITIONER),
        "--context_checkpoint", str(context_args("raw,c64").context_checkpoint),
    ]
    train.fit_preprocessing = fit
    train.make_context = warm
    try:
        train.main()
        meta_path = OUTPUT / "run_metadata.json"
        metadata = prior.read_json(meta_path)
        metadata["train_cli_arguments"] = sys.argv[1:]
        metadata["command"] = f"{sys.executable} -m src.timing.phase3_full5080_smoke train"
        metadata["preprocessing_backend"] = "disk-backed-float32-exact"
        metadata["context_warmup"] = "full-train-plus-primary-validation"
        archive.write_json(meta_path, metadata)
    finally:
        train.make_context = original_context
        train.fit_preprocessing = original_fit


def evaluate_smoke():
    from . import evaluate
    rows = read_manifest(VAL)
    row = min(rows, key=lambda r: int(r["timing_route_net_edges_bytes"]))
    sys.argv[1:] = [
        "--manifest", str(TRAIN), "--manifest", str(VAL), "--checkpoint", str(OUTPUT / "checkpoint.pt"),
        "--output-dir", str(SMOKE / "evaluation"), "--split", "val", "--sample_id", row["sample_id"],
        "--batch_edges", "32768", "--export_format", "npz", "--layout_cache_dir", str(LAYOUTS),
        "--context_cache_dir", str(CONDITIONER), "--device", "cuda",
    ]
    evaluate.main()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("equivalence", "stream", "resident", "preprocess", "train", "evaluate"))
    args = parser.parse_args()
    SMOKE.mkdir(parents=True, exist_ok=True)
    actions = {"equivalence": audit_fit, "stream": compare_context,
               "resident": partial(compare_context, True), "preprocess": preprocessing_probe,
               "train": benchmark, "evaluate": evaluate_smoke}
    actions[args.task]()


if __name__ == "__main__":
    main()
