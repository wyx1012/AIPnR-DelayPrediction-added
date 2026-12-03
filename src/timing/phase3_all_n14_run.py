"""Run Item 2 on GPU 1. A three-seed sweep requires the explicit sweep action."""

import argparse
from contextlib import contextmanager
import fcntl
from pathlib import Path

from .export_maps import ALL_N14_CACHE
from .phase3_all_n14_data import (ROOT, CACHE, CONDITIONER_CACHE, GEN_CACHE, LAYOUT_CACHE, LEGACY,
                                MANIFESTS, NEW, PHASE3B, TRAINING_MANIFESTS, manifest_path,
                                read_json, write_json)
from .phase3_fusion_run import GPUJobs, SEEDS, check_diff, rows_from
from .runtime import sha256
from .stages import manifest_fingerprint
from .phase3a_data import write_csv

FUSION = ROOT.with_name("phase3_fusion_ext")
MODELS = {
    "B": (PHASE3B, "graph_only", (), 0),
    "C": (PHASE3B, "raw_raster", ("raw",), 0),
    "D_c64": (PHASE3B, "conditioner", ("c64",), 0),
    "D_all": (PHASE3B, "conditioner", ("c64", "c32", "c16"), 0),
    "CD_c64_proj": (FUSION, "conditioner", ("raw", "c64"), 64),
    "E_cd_gen": (FUSION, "conditioner", ("raw", "c64", "gen"), 64),
}
FAMILIES = {**{family: split for family, (split, _) in LEGACY.items()}, **NEW}
SMOKE = ROOT / "smoke"
SWEEP = ROOT / "runs"
SMOKE_MANIFEST = SMOKE / "manifest.csv"
GEN_REFERENCE = ROOT / "group_e_reference_manifest.csv"
GEN_SUMMARY = GEN_CACHE / "gen_cong_summary.json"


@contextmanager
def lock():
    with (ROOT / "stage_controller.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def checkpoint(seed, model):
    base = MODELS[model][0]
    return base / "runs" / str(seed) / "route" / model / "train/checkpoint.pt"


def check_checkpoints():
    expected_manifest = manifest_fingerprint(TRAINING_MANIFESTS, sha256)
    records = {}
    for seed in SEEDS:
        for model in MODELS:
            path = checkpoint(seed, model)
            train = read_json(path.with_name("run_metadata.json"))
            params = train["hyperparameters"]
            checksum = sha256(path)
            if (train["checkpoint_sha256"] != checksum or train["manifest_sha256"] != expected_manifest
                    or params["seed"] != seed or params["graph_stage"] != "route"
                    or params["label_stage"] != "route" or (train["train_layouts"], train["val_layouts"]) != (256, 48)):
                raise ValueError(f"{seed}/{model}: checkpoint or Phase 3B training provenance differs")
            records[f"{seed}/{model}"] = {"path": str(path), "sha256": checksum, "epoch": train["best_epoch"],
                                         "protocol_manifest_sha256": expected_manifest}
    write_json(ROOT / "checkpoint_inventory.json", records)


def prepare_smoke():
    from .phase3_all_n14_cache import npz_shape

    def route_size(row):
        arcs, columns = npz_shape(row["timing_route_net_edges_path"], "net_edges")
        if columns != 6:
            raise ValueError(f"{row['sample_id']}: unexpected route arc format")
        return arcs, row["sample_id"]

    rows = [max(rows_from(manifest_path(family)), key=route_size) for family in NEW]
    SMOKE.mkdir(exist_ok=True)
    for path, selected in ((SMOKE_MANIFEST, rows), (GEN_REFERENCE, [row for row in rows if row["split"] == "test"])):
        if path.is_file():
            if rows_from(path) != selected:
                raise ValueError(f"{path}: prior Stage 1 smoke cohort differs")
        else:
            write_csv(path, selected)
    return rows


def evaluate(jobs, manifest, family, model, seed, *, sample=None):
    root = SMOKE if sample else SWEEP
    output = root / str(seed) / family / model
    if (output / "timing_summary.json").is_file():
        return
    args = [part for path in TRAINING_MANIFESTS for part in ("--manifest", path)]
    args += ["--evaluation-manifest", manifest, "--checkpoint", checkpoint(seed, model), "--output-dir", output,
             "--device", "cuda", "--split", FAMILIES[family], "--seed", seed, "--model", MODELS[model][1],
             "--graph_stage", "route", "--label_stage", "route", "--zero_policy", "keep",
             "--batch_edges", 32768, "--export_format", "npz", "--layout_cache_dir", LAYOUT_CACHE,
             "--context_cache_dir", CONDITIONER_CACHE, "--context_proj_dim", MODELS[model][3]]
    if model == "E_cd_gen":
        args += ["--gen_cache_dir", GEN_CACHE]
    if sample:
        args += ["--sample_id", sample]
    jobs.run("evaluate", args, output.with_suffix(".log"))


def same_symlink(target, source):
    if not source.is_dir():
        raise FileNotFoundError(source)
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.is_symlink() and not target.exists():
        target.symlink_to(source.absolute(), target_is_directory=True)
    if not target.is_symlink() or not target.samefile(source):
        raise ValueError(f"{target}: expected a read-only symlink to {source}")


def precompute_generated(jobs, rows, batch_size):
    from .phase3_all_n14_cache import reuse_generated

    reuse_generated()
    reference = [row["sample_id"] for row in rows if row["split"] == "test"]
    summary = read_json(GEN_SUMMARY) if GEN_SUMMARY.is_file() else {}
    if summary.get("equivalence", {}).get("sample_ids") != reference:
        jobs.run("export_maps", ["--manifest", GEN_REFERENCE, "--gen-cache-dir", ALL_N14_CACHE,
                                 "--batch-size", len(reference)], CACHE / "gen_reference.log")
        summary = read_json(GEN_SUMMARY)
    if summary["equivalence"]["sample_ids"] != reference:
        raise ValueError("Group E equivalence must cover both new N14 test families in one real batch")
    manifests = {str(path): sha256(path) for path in MANIFESTS}
    if summary["manifests"] != manifests:
        args = [part for path in MANIFESTS for part in ("--manifest", path)]
        jobs.run("export_maps", [*args, "--gen-cache-dir", ALL_N14_CACHE, "--batch-size", batch_size],
                 CACHE / "gen_export.log")


def stage1(batch_size):
    from .phase3_all_n14_report import stage1_report
    from .phase3_all_n14_verify import verify_stage1

    check_checkpoints()
    rows = prepare_smoke()
    jobs = GPUJobs(ROOT)
    if not (CACHE / "conditioner_summary.json").is_file():
        jobs.run("phase3_all_n14_cache", ["conditioner"], CACHE / "conditioner.log")
    precompute_generated(jobs, rows, batch_size)
    for row in rows:
        for model in MODELS:
            evaluate(jobs, SMOKE_MANIFEST, row["base_design"], model, 42, sample=row["sample_id"])
    stage1_report(verify_stage1())


def sweep():
    from .phase3_all_n14_report import sweep_report
    from .phase3_all_n14_verify import verify_sweep

    if not (ROOT / "stage1_verification.json").is_file():
        raise ValueError("A verified Stage 1 is required to run the full sweep")
    jobs = GPUJobs(SWEEP)
    for seed in SEEDS:
        for family in FAMILIES:
            for model in MODELS:
                if family == "nvdla-small":
                    same_symlink(SWEEP / str(seed) / family / model, checkpoint(seed, model).parents[1] / "test")
                else:
                    evaluate(jobs, manifest_path(family), family, model, seed)
    sweep_report(verify_sweep())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("export", "stage1", "sweep"))
    parser.add_argument("--batch-size", type=int, default=16, help="Group E sampling batch size")
    args = parser.parse_args()
    if args.batch_size < 2:
        parser.error("--batch-size must be at least 2")
    with lock():
        check_diff()
        if args.action == "stage1":
            stage1(args.batch_size)
        elif args.action == "export":
            precompute_generated(GPUJobs(ROOT), prepare_smoke(), args.batch_size)
        else:
            sweep()
        check_diff()


if __name__ == "__main__":
    main()
