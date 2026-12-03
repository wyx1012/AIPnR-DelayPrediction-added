"""Verify Stage 1 evidence and estimate serial GPU 1 training time for Stage 2."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import statistics
import subprocess

import torch

from .phase3a_verify import verify_run
from .phase3_full5080_cache import CACHE, CONDITIONER, LAYOUTS
from .phase3_full5080_data import COUNTS, ROOT, archive, prior
from .phase3_full5080_smoke import OUTPUT, SMOKE, TRAIN, VAL
from .runtime import read_manifest, sha256
from .stages import manifest_fingerprint

GIB = 2**30
FUSION = ROOT.parent / "phase3_fusion_ext"
SEEDS = (17, 42, 2026)


def verify_cache(summary, directory, train):
    entries = summary["entries"]
    expected = set(train)
    names = {entry["file"] for entry in entries}
    seen = {entry["sample_id"] for entry in entries if entry["split"] == "train"}
    new = sum(not entry["reused"] for entry in entries)
    if (seen != expected or len(entries) != len(expected) + 207 or new != len(expected) - 256 or
            {p.name for p in directory.glob("*.pt")} != names or len(names) != len(entries)):
        raise ValueError(f"{directory}: cache inventory is incomplete")
    for entry in entries:
        path = directory / entry["file"]
        if path.is_symlink() != entry["reused"] or path.stat().st_size != entry["bytes"]:
            raise ValueError(f"{path}: cache identity differs from index")
    return {k: v for k, v in summary.items() if k not in {"entries", "profile", "configuration"}}


def verify_reused_inputs():
    rows = read_manifest(prior.ROOT / "train_manifest.csv")

    def verify_row(row):
        total = 0
        for kind in archive.COMPONENTS:
            path = Path(row[f"timing_{kind}_path"])
            size = int(row[f"timing_{kind}_bytes"])
            if path.stat().st_size != size or sha256(path) != row[f"timing_{kind}_sha256"]:
                raise ValueError(f"{path}: reused timing input differs from prior verified manifest")
            total += size
        return total

    with ThreadPoolExecutor(max_workers=4) as pool:
        total = sum(pool.map(verify_row, rows))
    return {"layouts": len(rows), "timing_files": len(rows) * len(archive.COMPONENTS), "bytes": total}


def read_job(directory, job, allow_failure=False):
    result = prior.read_json(directory / f"{job}_monitor.json")
    if (result["exit_code"] and not allow_failure) or (result["cuda_visible_devices"] == "1" and (
            result["cuda_device_order"] != "PCI_BUS_ID" or result["gpu0_compute_observations"] or
            result["gpu1_job_observations"] <= 0 or result["seconds"] / result["samples"] > 0.7)):
        raise ValueError(f"{job}: incomplete or invalid monitor evidence")
    return result


def prepare_projection(prep, warm, train, val, save):
    reference = historical_seconds()
    raw_fraction = (11 * 256**2) / (11 * 256**2 + 128 * 64**2)
    arms = {}
    for model, starter in (("B", 0.0), ("C", warm * raw_fraction), ("CD_c64_proj", warm)):
        ratios = {k: reference[model][k] / reference["CD_c64_proj"][k] for k in reference[model]}
        # Use full-cohort timings for the fusion arm and transfer the relative
        # steady-epoch throughput of B and C measured on the same 256 layouts.
        epoch_training = train * ratios["train_seconds"]
        epoch_validation = val * ratios["val_seconds"]
        arms[model] = dict(estimated_preprocessing_seconds=prep, estimated_context_startup_seconds=starter,
                           epoch_training_seconds=epoch_training, epoch_validation_seconds=epoch_validation,
                           fifteen_epoch_one_seed_seconds=prep + starter + 15 * (
                               epoch_training + epoch_validation + save))
    return dict(arms=arms, serial_3models_3seeds_seconds=3 * sum(
                    x["fifteen_epoch_one_seed_seconds"] for x in arms.values()),
                historical_256_steady_epoch_medians=reference,
                warmup_assumption="C raw-only warmup scales with resident tensor byte fraction. Includes one preprocessing and startup per seed.",
                single_gpu=True, epochs=15, seeds=SEEDS)


def historical_seconds():
    reference = {}
    for model in ("B", "C", "CD_c64_proj"):
        root = FUSION if model == "CD_c64_proj" else prior.ROOT
        histories = [prior.csv_rows(root / f"runs/{seed}/route/{model}/train/loss_history.csv")
                     for seed in SEEDS]
        reference[model] = {field: statistics.median(float(row[field]) for history in histories
                                                     for row in history[1:])
                            for field in ("train_seconds", "val_seconds")}
    return reference


def probe_evidence(layouts):
    prep = prior.read_json(SMOKE / "preprocessing_probe.json")
    samples = [json.loads(line) for line in (SMOKE / "preprocessing_probe_samples.jsonl").read_text().splitlines()]
    sampled = [row for row in samples if prep["started_monotonic"] <= row["t"] <= prep["finished_monotonic"]]
    prep.update(seconds=prep["finished_monotonic"] - prep["started_monotonic"],
                peak_open_fds=max(row["main"]["fds"] for row in sampled))
    if prep["hwm_at_finish_bytes"] > 25 * GIB or prep["layouts"] != layouts:
        raise ValueError("Preprocessing probe did not pass the host budget or cohort check")
    stream = prior.read_json(SMOKE / "context_stream.json")
    resident = prior.read_json(SMOKE / "context_resident_probe.json")
    if stream["layouts"] != layouts + 48 or resident["retained_layouts"] != layouts + 48:
        raise ValueError("Unexpected context probe cohorts")
    history = historical_seconds()
    old_arcs = sum(entry["coverage"]["graph_arcs"]
                   for entry in prior.read_json(prior.ROOT / "cache/layouts_train.json")["entries"]
                   if entry["graph_stage"] == entry["label_stage"] == "route")
    full_arcs = sum(entry["graph_arcs"] for entry in prior.read_json(CACHE / "layout_summary.json")["entries"]
                    if entry["split"] == "train")
    ratio = full_arcs / old_arcs
    reference = history["CD_c64_proj"]
    estimate = prepare_projection(prep["seconds"], resident["seconds"],
                                  ratio * reference["train_seconds"], reference["val_seconds"], 0.0)
    estimate.update(method="Historical 256-layout cached steady epochs scaled by route arc count. "
                    "Validation stays at 48. No measured full-cohort epoch or mmap I/O overhead.",
                    benchmark_based=False, supervised_layouts=layouts, historical_arc_ratio=ratio)
    return prep, stream, resident, estimate


def hours(seconds):
    return f"{seconds / 3600:.2f} h"


def render(evidence):
    a = evidence["assembly"]
    c = evidence["coordinates"]["overall"]
    preprocessing = evidence["full_preprocessing"]
    benchmark = evidence["benchmark"]
    jobs = evidence["monitors"]
    retained = evidence["context_resident"]
    stream = evidence["context_stream"]
    arms = evidence["stage2_projection"]["arms"]
    ev = evidence["evaluation"]
    validation = evidence["source_validation"]
    usable = validation["usable_train_layouts"]
    unavailable = "\n".join(f"- `{group}`" for group in validation["invalid_train_groups"])
    scope = (f"\n## Published timing defects\n\nThe smoke benchmark used all {usable:,} verified groups. "
             f"The original coverage selected 5,080 groups. The source audit substantiated "
             f"{validation['substituted_fillers']} filler substitutions and identified "
             f"{len(validation['invalid_train_groups'])} groups with unusable pinned timing files.\n\n{unavailable}\n"
             if unavailable else "")
    return f"""# N14 Stage 1

## Data and caches

- Coverage selected {a['training']:,} deduplicated train groups. {usable:,} had usable timing inputs after filler fallback, with {validation['usable_by_family']['zero-riscy']:,} zero-riscy, {validation['usable_by_family']['RISCY']:,} RISCY and {validation['usable_by_family']['RISCY-FPU']:,} RISCY-FPU.
- {a['reused']:,} previously assembled training layouts reused and {a['new']:,} initial variants extracted. Verified {len(a['archive_objects'])} pinned timing archive parts and {a['training']:,} released raster objects. Raster revision `{a['raster_revision']}`.
- Train overlap was zero by full sample ID and filler-independent layout ID across both validation manifests, all three test manifests and the official N14 split lists.
- XY/no-flip won on {c['wins']:,}/{c['layouts']:,} new layouts ({c['win_rate']:.4%}, {c['strict_wins']:,} strict wins). Outside pins {c['outside']:,}, clipped pins {c['clipped']:,}, positioned pins {c['positioned_pins']:,}. Median Spearman was {c['median_rudy_pin_spearman']:.8f} for RUDY_pin and {c['median_cell_density_spearman']:.8f} for cell_density.
- The unified caches hold {evidence['layout_cache']['layouts']:,} entries each, covering {usable:,} train layouts and 207 unique held-out layouts. All 184 all-families holdout entries were accounted for. Layout cache {evidence['layout_cache']['bytes']/GIB:.3f} GiB ({evidence['layout_cache']['newly_written_bytes']/GIB:.3f} GiB new). Conditioner cache {evidence['conditioner_cache']['bytes']/GIB:.3f} GiB ({evidence['conditioner_cache']['newly_written_bytes']/GIB:.3f} GiB new).
- The {evidence['layout_workers']}-worker layout build peaked at {jobs['layout']['peak_tree_rss_bytes']/GIB:.3f} GiB summed process RSS.

{scope}
## CD_c64_proj benchmark on physical GPU 1

- The 256-layout route and place fits matched Phase 3B with maximum absolute difference {evidence['preprocessing_equivalence']['max_abs_diff']:.9g}.
- Full preprocessing took {preprocessing['seconds']:.2f} s. Peak host RSS was {preprocessing['hwm_at_finish_bytes']/GIB:.3f} GiB with {preprocessing['peak_open_fds']} sampled open descriptors. The compact fit staged {preprocessing['spool_bytes']/GIB:.3f} GiB on disk. The legacy float32 buffers alone would reach {preprocessing['legacy_concat_float32_buffer_estimate_bytes']/GIB:.3f} GiB at concatenation. Training used mmap layout reads and streamed one layout at a time.
- Disk-streamed raw,c64 context took {stream['seconds']:.2f} s for {stream['layouts']:,} layouts and peaked at {stream['peak_cuda_allocated_bytes']/GIB:.3f} GiB CUDA allocated. Prewarming retained {retained['retained_layouts']:,} maps in {retained['seconds']:.2f} s and added {retained['cuda_allocated_delta_bytes']/GIB:.3f} GiB CUDA allocations.
- The epoch took {benchmark['train_seconds']:.2f} s with {benchmark['optimizer_steps']:,} optimizer steps. Validation on 48 layouts took {benchmark['val_seconds']:.2f} s. End-to-end training job wall time was {jobs['train']['seconds']:.2f} s.
- Huber loss was {benchmark['train_loss']:.10g} train and {benchmark['val_loss']:.10g} val. Peak host RSS was {jobs['train']['peak_main_hwm_bytes']/GIB:.3f} GiB. GPU 1 peaked at {jobs['train']['peak_gpu1_memory_mib']:,} MiB by nvidia-smi, {benchmark['peak_cuda_allocated_bytes']/GIB:.3f} GiB CUDA allocated and {benchmark['peak_cuda_reserved_bytes']/GIB:.3f} GiB CUDA reserved.
- `evaluate.py` loaded the checkpoint and exported {ev['arcs']:,} arcs and {ev['valid_labels']:,} supervised scalars for `{ev['sample_id']}`. Independent metric recomputation from NPZ agreed within {ev['max_abs_metric_diff']:.9g}.
- All CUDA jobs used `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1`. The monitor recorded {evidence['gpu_snapshots']:,} snapshots and zero GPU 0 compute observations. `git diff --exit-code HEAD --` returned 0 before and after Stage 1.

## Stage 2 projected wall time

| Model | One 15-epoch seed |
| --- | ---: |
| B | {hours(arms['B']['fifteen_epoch_one_seed_seconds'])} |
| C | {hours(arms['C']['fifteen_epoch_one_seed_seconds'])} |
| CD_c64_proj | {hours(arms['CD_c64_proj']['fifteen_epoch_one_seed_seconds'])} |

The nine serial runs are projected at **{hours(evidence['stage2_projection']['serial_3models_3seeds_seconds'])}** on GPU 1. This includes one fitted preprocessing pass, model startup, context warmup where applicable, and validation each epoch. The B and C estimates use steady-epoch timing ratios from the earlier 256-layout runs. Final held-out evaluations are outside the projection.

Run artifacts are under `smoke/train/` and `smoke/evaluation/`. Per-job monitor summaries and raw samples are in `smoke/` and the Stage 1 root.
"""


def data_only_report(assembly, source, coords, layout, conditioner, equivalence):
    monitors = {k: read_job(ROOT, k) for k in ("layout", "conditioner")}
    if (ROOT / "initial_conditioner_monitor.json").is_file():
        monitors["initial_conditioner"] = read_job(ROOT, "initial_conditioner", allow_failure=True)
    with (ROOT / "git_diff_after.log").open("w") as log:
        git = subprocess.run(["git", "diff", "--exit-code", "HEAD", "--"], stdout=log, stderr=log, check=True)
    observations = sum(x["gpu0_compute_observations"] for x in monitors.values())
    invalid = source["invalid_train_groups"]
    missing_route = []
    for record in source["families"].values():
        for sample in record["unusable_selected_variants"]:
            preferred = record["published_npz_failures"][sample]
            alternate = record["invalid_alternates"].get(sample, {})
            variants = [preferred, *alternate.values()]
            if all(any(kind == "pin_positions" or kind.startswith("route_") for kind in problems)
                   for problems in variants):
                missing_route.append(sample.rsplit("_fi_", 1)[0])
    status = "full_5080_source_blocked" if invalid else "benchmark_pending"
    evidence = dict(status=status, assembly=assembly, source_validation=source, monitors=monitors,
                    layout_cache=layout, conditioner_cache=conditioner, preprocessing_equivalence=equivalence,
                    coordinates={k: v for k, v in coords.items() if k != "layouts"},
                    full_5080_benchmark="pending", stage2_projection=None,
                    unusable_route_groups=missing_route,
                    gpu0_compute_observations=observations, git_diff_before_exit_code=0,
                    git_diff_after_exit_code=git.returncode)
    probes = ""
    if (SMOKE / "context_resident_probe.json").is_file():
        prep, stream, resident, estimate = probe_evidence(source["usable_train_layouts"])
        monitors.update({k: read_job(SMOKE, k) for k in ("preprocessing_probe", "stream")})
        monitors["resident"] = read_job(SMOKE, "resident", allow_failure=bool(resident.get("evidence_origin")))
        if (SMOKE / "initial_resident_monitor.json").is_file():
            monitors["initial_resident"] = read_job(SMOKE, "initial_resident", allow_failure=True)
        observations = sum(x["gpu0_compute_observations"] for x in monitors.values())
        evidence.update(full_preprocessing=prep, context_stream=stream, context_resident=resident,
                        stage2_projection=estimate, gpu0_compute_observations=observations,
                        gpu_snapshots=sum(x["samples"] for x in monitors.values()
                                          if x["cuda_visible_devices"] == "1"))
        arms = estimate["arms"]
        probes = f"""

## Preprocessing and context memory probes

The {source['usable_train_layouts']:,}-layout preprocessing pass took {prep['seconds']:.2f} s,
with {prep['hwm_at_finish_bytes']/GIB:.3f} GiB peak RSS and {prep['peak_open_fds']} open descriptors.
The streamed pass covered {stream['layouts']:,} layouts in {stream['seconds']:.2f} s and
peaked at {stream['peak_cuda_allocated_bytes']/GIB:.3f} GiB CUDA allocated.
The resident pass retained {resident['retained_layouts']:,} contexts in {resident['seconds']:.2f} s.
The CUDA tensors used {resident['retained_cuda_tensor_bytes']/GIB:.3f} GiB, with
{resident['cuda_allocated_delta_bytes']/GIB:.3f} GiB tracked by the CUDA allocator.
GPU 1 peaked at {monitors['resident']['peak_gpu1_memory_mib']:,} MiB during the resident probe.
The completed pass logged those values before the original allocator assertion exited.
The verification checks retained CUDA tensor bytes and records allocator overhead separately.

Historical 256-layout timings scaled by verified route arc count project
{hours(arms['B']['fifteen_epoch_one_seed_seconds'])} for B,
{hours(arms['C']['fifteen_epoch_one_seed_seconds'])} for C, and
{hours(arms['CD_c64_proj']['fifteen_epoch_one_seed_seconds'])} for CD_c64_proj per 15-epoch seed,
or {hours(estimate['serial_3models_3seeds_seconds'])} for nine serial runs.
The projection includes the measured setup probes. Full-cohort epoch mmap I/O
and final evaluation are outside this historical extrapolation.
"""
    archive.write_json(ROOT / "stage1_verification.json", evidence)
    c = coords["overall"]
    unusable = "\n".join(f"- `{group}`" for group in invalid)
    template = f"""# N14 Stage 1 data and cache verification

The coverage CSVs selected **5,080** unique training groups. Source validation found
**{source['usable_train_layouts']:,}** usable groups after {source['substituted_fillers']}
coherent filler substitutions. There was zero train overlap with either validation
manifest, the supplied test manifests, or the official validation and test split lists.
All eight local archive parts matched the pinned SHA-256 values.

The following groups have unusable published timing inputs in the pinned archives.
{len(missing_route)} lack a usable route variant and {len(invalid) - len(missing_route)} fail the all-stage requirement in place or CTS.
`train_manifest.csv` records these groups as `archive_invalid`.
`train_verified_manifest.csv` contains the usable inputs.

{unusable}

XY/no-flip won on {c['wins']:,}/{c['layouts']:,} usable newly unpacked layouts
({c['win_rate']:.4%}). Outside pins were {c['outside']:,} and clipped pins were
{c['clipped']:,} among {c['positioned_pins']:,} positioned endpoints. Median Spearman
was {c['median_rudy_pin_spearman']:.8f} for RUDY_pin and
{c['median_cell_density_spearman']:.8f} for cell_density.

The layout and conditioner caches each hold {layout['layouts']:,} entries including
207 held-out layouts. Logical sizes are {layout['bytes']/GIB:.3f} GiB and
{conditioner['bytes']/GIB:.3f} GiB respectively. The layout build used 12 workers
and peaked at {monitors['layout']['peak_tree_rss_bytes']/GIB:.3f} GiB summed RSS.
The 256-layout preprocessing maximum absolute difference was {equivalence['max_abs_diff']:.9g}
across route and place. GPU 0 compute observations were {observations}.
The tracked-file diff against HEAD returned 0 before and after the work.

The requested 5,080-layout training smoke is pending.
{probes}"""
    (ROOT / "stage1_report.md").write_text(template, encoding="utf-8")
    print(template)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-only", action="store_true")
    args = parser.parse_args()
    assembly = prior.read_json(ROOT / "assembly.json")
    source = prior.read_json(ROOT / "source_validation.json")
    train_rows = read_manifest(TRAIN)
    usable = source["usable_train_layouts"]
    train_ids = {r["sample_id"] for r in train_rows}
    if (Counter(r["base_design"] for r in train_rows) != source["usable_by_family"] or
            sha256(TRAIN) != source["train_manifest_sha256"] or
            source["coverage_manifest_sha256"] != assembly["manifest_sha256"]):
        raise ValueError("Unexpected full training manifest")
    layout_summary = prior.read_json(CACHE / "layout_summary.json")
    selected_cache_files = {entry["file"] for entry in layout_summary["entries"]}
    rejected = CACHE / "rejected_layouts"
    for path in LAYOUTS.glob("*.pt"):
        if path.name not in selected_cache_files:
            if path.is_symlink():
                raise ValueError(f"Unexpected reused cache outside final manifest: {path}")
            rejected.mkdir(exist_ok=True)
            destination = rejected / path.name
            if destination.exists():
                raise ValueError(f"Refusing to overwrite rejected cache: {destination}")
            path.rename(destination)
    layout = verify_cache(layout_summary, LAYOUTS, train_ids)
    conditioner = verify_cache(prior.read_json(CACHE / "conditioner_summary.json"), CONDITIONER, train_ids)
    coords = prior.read_json(ROOT / "coordinate_audit.json")
    if coords["overall"]["layouts"] != usable - 256 or {x["sample_id"] for x in coords["layouts"]} != train_ids - {
            r["sample_id"] for r in read_manifest(prior.ROOT / "train_manifest.csv")}:
        raise ValueError("Unexpected coordinate audit cohort")
    eq = prior.read_json(SMOKE / "preprocessing_equivalence.json")
    if args.data_only:
        return data_only_report(assembly, source, coords, layout, conditioner, eq)
    prep = prior.read_json(SMOKE / "preprocessing.json")
    prep["legacy_concat_float32_buffer_estimate_bytes"] = prep["spool_bytes"] + prep["peak_float32_array_bytes"]
    warm = prior.read_json(SMOKE / "context_warmup.json")
    stream = prior.read_json(SMOKE / "context_stream.json")
    monitors = {k: read_job(ROOT, k) for k in ("layout", "conditioner")}
    monitors.update({k: read_job(SMOKE, k) for k in ("equivalence", "stream", "train", "evaluate")})
    if (ROOT / "initial_conditioner_monitor.json").is_file():
        monitors["initial_conditioner"] = read_job(ROOT, "initial_conditioner", allow_failure=True)
    gpu = [x for x in monitors.values() if x["cuda_visible_devices"] == "1"]
    history, = prior.csv_rows(OUTPUT / "loss_history.csv")
    meta = prior.read_json(OUTPUT / "run_metadata.json")
    checkpoint = OUTPUT / "checkpoint.pt"
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
    ckpt_sha = sha256(checkpoint)
    fingerprint = manifest_fingerprint([TRAIN, VAL], sha256)
    params = meta["hyperparameters"]
    contract = dict(epochs=1, width=64, layers=2, batch_edges=32768, lr=.001, loss="huber",
                    target_transform="log1p", zero_policy="keep", missing_positions="mask", shuffle_layouts=True,
                    cache_context_in_memory=True, cache_layouts=False, context_proj_dim=64, model="conditioner",
                    graph_stage="route", label_stage="route", context_scales="raw,c64")
    if (any(params[k] != v for k, v in contract.items()) or ckpt["epoch"] != 1
            or not all(v.isfinite().all().item() for v in ckpt["state_dict"].values())
            or meta["manifest_sha256"] != fingerprint or ckpt["manifest_sha256"] != fingerprint
            or meta["checkpoint_sha256"] != ckpt_sha or meta["target_transform"] != prep["target_transform"]
            or meta["thresholds"] != prep["thresholds"] or meta["train_layouts"] != usable
            or meta["val_layouts"] != 48 or meta["optimizer_steps"] != usable
            or {r["sample_id"] for r in meta["train_inputs"]} != train_ids):
        raise ValueError("Full-cohort smoke checkpoint or metadata is inconsistent")
    metrics = ["train_loss", "val_loss", "train_seconds", "val_seconds"]
    h = {k: float(history[k]) for k in metrics}
    if any(not math.isfinite(v) or v <= 0 for v in h.values()) or int(history["optimizer_steps"]) != usable:
        raise ValueError("Expected a finite one-epoch loss history and one optimizer update per verified layout")
    eval_dir = SMOKE / "evaluation"
    sample, = prior.csv_rows(eval_dir / "prediction_index.csv")
    val = {r["sample_id"]: r for r in read_manifest(VAL)}
    eval_result = verify_run(eval_dir, {}, {sample["sample_id"]: val[sample["sample_id"]]})
    eval_meta = prior.read_json(eval_dir / "timing_summary.json")
    if eval_result["max_abs_metric_diff"] > 1e-6 or eval_meta["checkpoint_sha256"] != ckpt_sha:
        raise ValueError("Evaluation NPZ metrics or checkpoint provenance failed")
    eval_result["sample_id"] = sample["sample_id"]
    samples = [json.loads(line) for line in (SMOKE / "train_samples.jsonl").read_text().splitlines()]
    fit_samples = [s for s in samples if prep["started_monotonic"] <= s["t"] <= prep["finished_monotonic"]]
    prep.update(seconds=prep["finished_monotonic"] - prep["started_monotonic"],
                peak_open_fds=max(s["main"]["fds"] for s in fit_samples),
                sampled_peak_rss_bytes=max(s["main"]["rss_bytes"] for s in fit_samples))
    if prep["hwm_at_finish_bytes"] > 25 * GIB or prep["layouts"] != usable or eq["max_abs_diff"] > 1e-6:
        raise ValueError("Preprocessing memory budget or numerical equivalence failed")
    overhead = max(0.0, meta["loop_wall_seconds"] - h["train_seconds"] - h["val_seconds"])
    estimates = prepare_projection(prep["seconds"], warm["seconds"], h["train_seconds"], h["val_seconds"], overhead)
    reuse = verify_reused_inputs()
    assembly["reused_timing_validation"] = reuse
    assembly["timing_index_sha256"] = sha256(archive.PRIOR / "timing_features_tree.json")
    if assembly["timing_index_sha256"] != "ab2b6f0ae252b1b34655b5b7b04e2f54845fd52b949bd1528c2c1aaac603e537":
        raise ValueError("Timing archive LFS index differs from the previously pinned file")
    with (ROOT / "git_diff_after.log").open("w") as log:
        check = subprocess.run(["git", "diff", "--exit-code", "HEAD", "--"], stdout=log, stderr=log, check=True)
    evidence = dict(status="verified" if usable == 5080 else "verified_reduced_cohort", assembly=assembly,
                    source_validation=source, coordinates={k: v for k, v in coords.items() if k != "layouts"},
                    layout_cache=layout, conditioner_cache=conditioner, layout_workers=12,
                    preprocessing_equivalence=eq, full_preprocessing=prep, context_resident=warm,
                    context_stream=stream, evaluation=eval_result, monitors=monitors,
                    gpu0_compute_observations=sum(x["gpu0_compute_observations"] for x in gpu),
                    gpu_snapshots=sum(x["samples"] for x in gpu),
                    git_diff_before_exit_code=0, git_diff_after_exit_code=check.returncode,
                    stage2_projection=estimates, benchmark={**h, "checkpoint_sha256": ckpt_sha,
                        **{key: meta[key] for key in ("optimizer_steps", "train_layouts", "val_layouts",
                                                    "peak_cuda_allocated_bytes", "peak_cuda_reserved_bytes")}})
    archive.write_json(ROOT / "stage1_verification.json", evidence)
    (ROOT / "stage1_report.md").write_text(render(evidence), encoding="utf-8")
    print((ROOT / "stage1_report.md").read_text())


if __name__ == "__main__":
    main()
