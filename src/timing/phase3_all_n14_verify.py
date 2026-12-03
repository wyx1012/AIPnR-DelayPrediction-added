"""Verify Item 2 coverage, cache identity, GPU placement, and recomputed NPZ metrics."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
import json
from multiprocessing import get_context
from pathlib import Path

import torch

from .export_maps import (CFG, DRAWS, ETA, LDM, SAMPLER, SAMPLER_TAG, SEED, STEPS, VAE, Z_CLIP,
                          cache_metadata, cache_path, manifest_layouts, read_entry)
from .phase3_all_n14_data import (ROOT, CACHE, CONDITIONER_CACHE, GEN_CACHE, LEGACY, MANIFESTS, NEW, PHASE3B,
                                archive_objects, manifest_path, read_json, write_json)
from .phase3_all_n14_run import (FAMILIES, GEN_REFERENCE, GEN_SUMMARY, MODELS, SEEDS, SMOKE, SMOKE_MANIFEST,
                               SWEEP, checkpoint)
from .phase3_fusion_run import check_diff, rows_from
from .phase3_fusion_verify import verify_gpu, verify_outputs
from .runtime import sha256


def verify_coverage():
    summary = read_json(ROOT / "coverage_summary.json")
    transfers = read_json(ROOT / "timing_download.json")
    rows = rows_from(ROOT / "all_eligible_coverage.csv")
    selected = defaultdict(list)
    for row in rows:
        if row["selected"] == "True":
            if row["eligible"] != "True" or row["eligibility_reasons"] or not row["verified_routing_feature_path"]:
                raise ValueError(f"{row['sample_id']}: selected row failed eligibility")
            selected[row["base_design"]].append(row)
    if set(summary) != set(FAMILIES) or set(selected) != set(FAMILIES):
        raise ValueError("Coverage audit and manifests must contain exactly five families")
    for family in FAMILIES:
        family_rows = [r for r in rows if r["base_design"] == family]
        manifest = rows_from(manifest_path(family))
        eligible = [r for r in family_rows if r["eligible"] == "True"]
        expected = {}
        for row in sorted(eligible, key=lambda r: (r["filler_variant"] != "fi_ar", r["sample_id"])):
            if not row["verified_routing_feature_path"]:
                raise ValueError(f"{row['sample_id']}: eligible raster SHA-256 was not verified")
            expected.setdefault(row["base_layout_id"], row)
        wanted = {r["sample_id"]: r for r in selected[family]}
        if (set(wanted) != {r["sample_id"] for r in expected.values()}
                or len(wanted) != len(selected[family]) or len(manifest) != len(wanted)
                or summary[family]["selected"] != len(manifest)
                or summary[family]["routing_sha256_verified"] != len(eligible)):
            raise ValueError(f"{family}: split coverage or filler selection differs")
        for item in manifest:
            if (item["routing_feature_release_sha256"] != wanted[item["sample_id"]]["congestion_input_sha256"]
                    or item["split"] != FAMILIES[family]):
                raise ValueError(f"{item['sample_id']}: manifest provenance differs from coverage")
        if family in LEGACY:
            split, count = LEGACY[family]
            if len(manifest) != count or manifest != rows_from(PHASE3B / f"{split}_manifest.csv"):
                raise ValueError(f"{family}: frozen Phase 3B cohort changed")
        else:
            objects = archive_objects(family)
            if (not summary[family]["gzip_crc_tar_eof_verified_this_stage"]
                    or summary[family]["archive_objects"] != objects
                    or summary[family]["extracted_components"] != 7 * len(manifest)):
                raise ValueError(f"{family}: archive EOF, gzip CRC or extracted components are unverified")
            for obj in objects:
                transfer = transfers["objects"][obj["filename"]]
                if (transfer["bytes"], transfer["sha256"]) != (obj["bytes"], obj["lfs_sha256"]):
                    raise ValueError(f"{obj['filename']}: verified transfer differs from pinned metadata")
    for split, path in zip(("val", "test"), MANIFESTS):
        expected = [row for family, key in FAMILIES.items() if key == split for row in rows_from(manifest_path(family))]
        if rows_from(path) != expected:
            raise ValueError(f"{path}: consolidated cohort differs from family manifests")
    return summary


def verify_caches(coverage):
    layouts = read_json(CACHE / "layout_summary.json")
    conditions = read_json(CACHE / "conditioner_summary.json")
    coordinates = read_json(ROOT / "coordinate_audit.json")
    all_rows = {r["sample_id"]: r for path in MANIFESTS for r in rows_from(path)}
    for family, layout in layouts.items():
        if layout["layouts"] != coverage[family]["selected"] or layout["layouts"] != len(layout["entries"]):
            raise ValueError(f"{family}: incomplete layout cache")
        for entry in layout["entries"]:
            path = Path(entry["path"])
            if path.stat().st_size != entry["bytes"] or path.is_symlink() != (family in LEGACY):
                raise ValueError(f"{path}: layout cache changed")
    audits = coordinates["layouts"]
    expected = {sample for sample, row in all_rows.items() if row["base_design"] in NEW}
    if len(audits) != len(expected) or {r["sample_id"] for r in audits} != expected:
        raise ValueError("Incomplete new-family coordinate audit")
    if any(len(r["orientations"]) != 8 for r in audits):
        raise ValueError("Coordinate audit must score all eight orientations")
    config = conditions["configuration"]
    if (conditions["layouts"] != len(all_rows)
            or conditions["reused"] != sum(count for _, count in LEGACY.values())
            or config["scales"] != ["c64", "c32", "c16"] or config["weight_source"] != "ema.cond"
            or conditions["input_sha256"] != {k: r["routing_feature_release_sha256"] for k, r in all_rows.items()}
            or len(conditions["cache_files_bytes"]) != len(all_rows)):
        raise ValueError("Frozen conditioner cache protocol, scales or inputs differ")
    for name, size in conditions["cache_files_bytes"].items():
        path = Path(name)
        if path.parent != CONDITIONER_CACHE or path.stat().st_size != size:
            raise ValueError(f"{name}: frozen conditioner cache changed")
    return layouts, coordinates["summary"], conditions


def verify_generated():
    summary = read_json(GEN_SUMMARY)
    layouts = manifest_layouts(MANIFESTS)
    reference = [r["sample_id"] for r in rows_from(GEN_REFERENCE)]
    equivalence = summary["equivalence"]
    ldm_sha, vae_sha = sha256(LDM), sha256(VAE)
    expected = {"layout_count": len(layouts), "manifests": {str(path): sha256(path) for path in MANIFESTS},
                "steps": STEPS, "eta": ETA, "cfg_scale": CFG, "z_clip": Z_CLIP, "draws": DRAWS,
                "seed": SEED, "sampler_tag": SAMPLER_TAG, "channels": ["gen_mean", "gen_var"],
                "ldm_ckpt_sha256": ldm_sha, "vae_sha256": vae_sha, "cuda_visible_devices": "1"}
    if (any(summary[k] != v for k, v in expected.items()) or set(summary["entries"]) != set(layouts)
            or equivalence["sample_ids"] != reference or equivalence["batch_size"] != 2
            or not 0 <= equivalence["max_abs_diff"] <= 1e-6 or equivalence["reference_sha256"] != sha256(SAMPLER)):
        raise ValueError("Generated-map provenance or official two-family batch equivalence differs")
    families = {row["sample_id"]: row["base_design"] for path in MANIFESTS for row in rows_from(path)}
    if {families[sample] for sample in reference} != {"nvdla-large", "openc910-1"}:
        raise ValueError("Group E equivalence batch must cover both new test families")
    stats = {family: {"entries": 0, "reused": 0, "bytes": 0, "sample_seconds": 0.0,
                      "minimum_mean": 1.0, "maximum_mean": 0.0,
                      "minimum_variance": 1.0, "maximum_variance": 0.0} for family in FAMILIES}
    files = set()
    for sample, (source, expected_sha) in layouts.items():
        actual_sha = sha256(source)
        meta = cache_metadata(sample, actual_sha, ldm_sha, vae_sha)
        path = cache_path(GEN_CACHE, meta)
        entry = read_entry(path, meta)
        recorded = summary["entries"][sample]
        profile = entry["profile"]
        family = families[sample]
        if (actual_sha != expected_sha or recorded["file"] != path.name or recorded["bytes"] != path.stat().st_size
                or recorded["input_sha256"] != actual_sha or path.is_symlink() != (family in LEGACY)
                or profile["sampling_decode_seconds"] <= 0 or sample not in profile["batch_sample_ids"]
                or sample in reference and profile["batch_sample_ids"] != reference):
            raise ValueError(f"{sample}: generated cache identity, provenance or profiling differs")
        group = stats[family]
        group["entries"] += 1
        group["reused"] += path.is_symlink()
        group["bytes"] += recorded["bytes"]
        group["sample_seconds"] += profile["sampling_decode_seconds"]
        for channel, field in enumerate(("mean", "variance")):
            maps = entry["maps"][0, channel]
            group[f"minimum_{field}"] = min(group[f"minimum_{field}"], maps.min().item())
            group[f"maximum_{field}"] = max(group[f"maximum_{field}"], maps.max().item())
        files.add(path)
    if files != set(GEN_CACHE.glob("*.pt")) or summary["cache_bytes"] != sum(r["bytes"] for r in stats.values()):
        raise ValueError("Generated map directory contains missing or unregistered caches")
    return {"protocol": expected, "cache_bytes": summary["cache_bytes"], "families": stats,
            "equivalence": equivalence, "batch_size": summary["batch_size"],
            "export_wall_seconds": summary["wall_seconds"],
            "peak_cuda_allocated_bytes": summary["peak_cuda_allocated_bytes"],
            "peak_cuda_reserved_bytes": summary["peak_cuda_reserved_bytes"]}


def verify_eval(path, seed, family, model, manifest, rows, signatures, *, reused=False,
                check_source=True, include_micro_totals=False):
    summary = read_json(path / "timing_summary.json")
    ckpt = checkpoint(seed, model)
    meta = read_json(ckpt.with_name("run_metadata.json"))
    _, name, scales, projection = MODELS[model]
    expected = {"seed": seed, "layout_count": len(rows), "model": name, "graph_stage": "route", "label_stage": "route",
                "split": FAMILIES[family], "checkpoint_sha256": meta["checkpoint_sha256"],
                "checkpoint_epoch": meta["best_epoch"], "manifest_sha256": meta["manifest_sha256"],
                "target_transform": meta["target_transform"],
                "zero_policy": "keep", "export_format": "npz", "cuda_visible_devices": "1",
                "hard_subsets": {"train_quantiles_inclusive": meta["thresholds"]}}
    if not reused:
        expected["evaluation_manifest_sha256"] = {str(manifest): sha256(manifest)}
    context = summary["context"]
    if (sha256(ckpt) != meta["checkpoint_sha256"] or any(summary[k] != v for k, v in expected.items())
            or summary.get("context_proj_dim", 0) != projection or summary.get("finetune_conditioner", False)
            or (scales and (context["configuration"]["scales"] != list(scales)
                            or context["configuration"]["shuffle"]))
            or (not scales and context is not None)):
        raise ValueError(f"{path}: checkpoint, evaluation, or context provenance differs")
    if not reused and scales:
        verified = {r["sample_id"]: r["routing_feature_release_sha256"] for r in rows}
        if context["input_sha256"] != verified:
            raise ValueError(f"{path}: evaluated context input hashes differ")
        conditioner = any(scale.startswith("c") for scale in scales)
        if conditioner and ("conditioner_extract" in summary["stages"] or "conditioner_cache_load" not in summary["stages"]):
            raise ValueError(f"{path}: expected only prebuilt frozen conditioner maps")
        if model == "E_cd_gen" and ("gen_cache_load" not in summary["stages"]
                                    or Path(context["configuration"]["gen_cache_dir"]) != GEN_CACHE.resolve()):
            raise ValueError(f"{path}: generated context cache provenance differs")
    result = verify_outputs(path, signatures, rows, check_source=check_source,
                            include_micro_totals=include_micro_totals)
    if reused:
        source = ckpt.parents[1] / "test"
        if not path.is_symlink() or not path.samefile(source):
            raise ValueError(f"{path}: old N14 test export is not reused by identity")
        for relative in result["output_identity"]:
            if not (path / relative).samefile(source / relative):
                raise ValueError(f"{path / relative}: prior export is not byte-identical")
        result["legacy_max_abs_prediction_diff_ns"] = 0.0
    return {**result, "eval_wall_seconds": summary["eval_wall_seconds"],
            "peak_cuda_allocated_bytes": summary["peak_cuda_allocated_bytes"],
            "peak_cuda_reserved_bytes": summary["peak_cuda_reserved_bytes"]}


def verify_eval_task(task, check_source, include_micro_totals):
    path, seed, family, model, manifest, rows = task
    signatures = {}
    result = verify_eval(path, seed, family, model, manifest, rows, signatures,
                         reused=family == "nvdla-small", check_source=check_source,
                         include_micro_totals=include_micro_totals)
    return result, signatures


def verify_evaluations(tasks, *, include_micro_totals=False):
    """Check each family against the source graph once, and every run against its peers."""
    source_checks = []
    seen = set()
    for _, _, family, _, _, _ in tasks:
        source_checks.append(family not in seen)
        seen.add(family)

    references = {}
    with ProcessPoolExecutor(max_workers=8, mp_context=get_context("spawn"),
                             initializer=torch.set_num_threads, initargs=(2,)) as pool:
        results = pool.map(verify_eval_task, tasks, source_checks, repeat(include_micro_totals))
        verified = {}
        for (path, seed, family, model, _, rows), (result, signatures) in zip(tasks, results, strict=True):
            if signatures.keys() != {row["sample_id"] for row in rows}:
                raise ValueError(f"{path}: verified input signatures differ from the manifest")
            reference = references.setdefault(family, signatures)
            if signatures != reference:
                mismatches = [sample for sample in reference if signatures.get(sample) != reference[sample]]
                raise ValueError(f"{path}: differing arc, pin, geometry, truth or mask signatures for {mismatches}")
            if family == "nvdla-small" and result.get("legacy_max_abs_prediction_diff_ns") != 0.0:
                raise ValueError(f"{path}: legacy predictions are not identical")
            verified[seed, family, model] = result
            print(f"Verified {path}", flush=True)
    return verified


def gpu_evidence(root, logs):
    audit = root / "gpu_jobs.jsonl"
    gpu = verify_gpu(audit, logs)
    peaks = defaultdict(int)
    for line in audit.read_text().splitlines():
        record = json.loads(line)
        if record["event"] == "sample":
            pid = record["job_pid"]
            for _, observed, memory in record["processes"]:
                if int(observed) == pid:
                    peaks[pid] = max(peaks[pid], int(memory))
    gpu["peak_process_mib_by_log"] = {job["log"]: peaks[job["pid"]] for job in gpu["jobs"] if job["exit_code"] == 0}
    return gpu


def verify_stage1():
    check_diff()
    torch.set_num_threads(2)
    coverage = verify_coverage()
    layouts, coordinates, conditions = verify_caches(coverage)
    generated = verify_generated()
    rows = rows_from(SMOKE_MANIFEST)
    if Counter(row["base_design"] for row in rows) != dict.fromkeys(NEW, 1):
        raise ValueError("Stage 1 requires exactly one smoke layout from each newly added family")
    tasks = []
    logs = [CACHE / name for name in ("conditioner.log", "gen_reference.log", "gen_export.log")]
    for row in rows:
        family = row["base_design"]
        observed = next(entry for entry in layouts[family]["entries"] if entry["sample_id"] == row["sample_id"])
        if observed["arcs"] != layouts[family]["peak"]["arcs"]["count"]:
            raise ValueError(f"{family}: smoke layout does not exercise the largest arc count")
        for model in MODELS:
            path = SMOKE / "42" / family / model
            tasks.append((path, 42, family, model, SMOKE_MANIFEST, [row]))
            logs.append(path.with_suffix(".log"))
    evaluations = verify_evaluations(tasks)
    runs = {f"{family}/{model}": {"family": family, "model": model, "sample_id": selected[0]["sample_id"],
                                "log": str(path.with_suffix(".log")), **evaluations[seed, family, model]}
            for path, seed, family, model, _, selected in tasks}
    gpu = gpu_evidence(ROOT, logs)
    for result in runs.values():
        result["peak_nvidia_smi_mib"] = gpu["peak_process_mib_by_log"][result["log"]]
    check_diff()
    result = {"tracked_diff_exit": 0, "coverage": coverage, "layout_cache": {
                  family: {k: v for k, v in layout.items() if k != "entries"}
                  for family, layout in layouts.items()},
              "coordinates": coordinates, "conditioner": {
                  k: conditions[k] for k in ("layouts", "reused", "new", "cache_bytes", "configuration", "wall_seconds")},
              "group_e": generated, "gpu": gpu, "runs": runs}
    write_json(ROOT / "stage1_verification.json", result)
    return result


def verify_sweep():
    check_diff()
    verify_coverage()
    manifests = {family: manifest_path(family) for family in FAMILIES}
    cohorts = {family: rows_from(manifest) for family, manifest in manifests.items()}
    tasks = [(SWEEP / str(seed) / family / model, seed, family, model, manifests[family], cohorts[family])
             for seed in SEEDS for family in FAMILIES for model in MODELS]
    evaluations = verify_evaluations(tasks, include_micro_totals=True)
    runs = {f"{seed}/{family}/{model}": result for (seed, family, model), result in evaluations.items()}
    logs = [path.with_suffix(".log") for path, _, family, _, _, _ in tasks if family != "nvdla-small"]
    gpu = gpu_evidence(SWEEP, logs)
    check_diff()
    result = {"tracked_diff_exit": 0, "runs": runs, "gpu": gpu}
    write_json(ROOT / "sweep_verification.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("stage1", "sweep"))
    args = parser.parse_args()
    (verify_stage1 if args.action == "stage1" else verify_sweep)()


if __name__ == "__main__":
    main()
