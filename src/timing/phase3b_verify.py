"""Independently rehash inputs and recompute every Phase 3B test export."""
import argparse
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import subprocess
import time

from . import phase3a_verify as metrics
from .phase3a_data import ARCHIVES, COMPONENTS, RASTER_REV, REV, write_json
from .phase3b_data import PRIOR, ROOT, csv_rows, read_json, release_files

SEEDS = (17, 42, 2026)
ROUTE = {"A": "geometry_mlp", "B": "graph_only", "C": "raw_raster",
         "D_c64": "conditioner", "D_all": "conditioner", "D_shuffled": "conditioner"}
PLACE = {k: ROUTE[k] for k in ("B", "D_all")}
SENSITIVITY = {"B_all58": "B", "D_all58": "D_all"}


def runs():
    for seed in SEEDS:
        for stage, groups in (("route", ROUTE), ("place", PLACE)):
            for name, model in groups.items():
                yield seed, stage, name, model
        if seed == 42:
            for name, trained in SENSITIVITY.items():
                yield seed, "route", name, ROUTE[trained]


def digest(path):
    with Path(path).open("rb") as source:
        checksum = hashlib.sha256()
        for block in iter(lambda: source.read(4 * 2**20), b""):
            checksum.update(block)
        return checksum.hexdigest()


def pinned_file(path, size, sha):
    actual = Path(path).stat().st_size
    if actual != int(size) or digest(path) != sha:
        raise ValueError(f"Unexpected size or SHA-256: {path}")
    return actual


def object_identity(path):
    stat = path.stat()
    return [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]


def archive_inputs():
    started = time.monotonic()
    index_path = PRIOR.parent / "n14_verify/timing_features_tree.json"
    tree = {Path(x["path"]).name: x for x in read_json(index_path)}
    objects = {name: tree[name] for name in (f"{family}-part-{part}"
               for family in ("RISCY", "RISCY-FPU") for part in ("aa", "ab", "ac"))}
    download = read_json(ROOT / "timing_download.json")
    if download["revision"] != REV or set(download["objects"]) != set(objects):
        raise ValueError("Downloaded objects differ from the requested pinned objects")

    def verify_object(item):
        name, obj = item
        recorded = download["objects"][name]
        sha = obj["lfs"]["oid"]
        path = ARCHIVES / name
        identity = object_identity(path)
        size = pinned_file(path, obj["size"], sha)
        if (object_identity(path) != identity or sha != recorded["sha256"] or size != recorded["bytes"]
                or not recorded["source"].startswith(
                    f"https://hf-mirror.com/datasets/CircuitNet/CircuitNet/resolve/{REV}/")):
            raise ValueError(f"Invalid transfer provenance or changed object for {name}")
        print(f"{name}: independently SHA-256 verified", flush=True)
        return name, {"bytes": size, "sha256": sha, "identity": identity}

    with ThreadPoolExecutor(max_workers=4) as pool:
        archive_objects = dict(pool.map(verify_object, objects.items()))
    write_json(ROOT / "archive_sha256_audit.json", {
        "archive_objects": archive_objects, "timing_revision": REV,
        "pinned_index_sha256": digest(index_path),
        "verification_wall_seconds": time.monotonic() - started,
    })


def inputs():
    started = time.monotonic()
    archive_evidence = ROOT / "archive_sha256_audit.json"
    if not archive_evidence.is_file():
        archive_inputs()
    archives = read_json(archive_evidence)
    acquired = archives["archive_objects"]
    index_path = PRIOR.parent / "n14_verify/timing_features_tree.json"
    if (archives["timing_revision"] != REV or len(acquired) != 6
            or archives["pinned_index_sha256"] != digest(index_path)
            or any(record["identity"] != object_identity(ARCHIVES / name) for name, record in acquired.items())):
        raise ValueError("Archive inputs or index changed since independent verification")
    release = release_files()
    paths = [ROOT / f"{split}_manifest.csv" for split in ("train", "val", "test", "test_all58")]
    manifest = {path.name: digest(path) for path in paths}
    for split, count in (("val", 48), ("test", 35)):
        name = f"{split}_manifest.csv"
        if digest(PRIOR / name) != manifest[name] or len(csv_rows(ROOT / name)) != count:
            raise ValueError(f"Phase 3A {split} manifest changed")
    layout_rows = [row for i in (0, 1, 3) for row in csv_rows(paths[i])]
    if len(layout_rows) != 362 or len({r["sample_id"] for r in layout_rows}) != 362:
        raise ValueError("Unexpected number of unique input layouts")

    def verify_layout(row):
        if row["source_revision"] != REV or row["routing_source_revision"] != RASTER_REV:
            raise ValueError(f"Unexpected input revision for {row['sample_id']}")
        size = sum(pinned_file(row[f"timing_{part}_path"], row[f"timing_{part}_bytes"],
                               row[f"timing_{part}_sha256"]) for part in COMPONENTS)
        obj = release[row["routing_feature_published_path"]]
        if obj["lfs"]["sha256"] != row["routing_feature_release_sha256"] or obj["size"] != int(row["routing_feature_bytes"]):
            raise ValueError(f"Raster manifest differs from pinned release: {row['sample_id']}")
        raster = pinned_file(row["routing_feature_path"], obj["size"], obj["lfs"]["sha256"])
        return size, raster

    with ThreadPoolExecutor(max_workers=6) as pool:
        sizes = list(pool.map(verify_layout, layout_rows))
    write_json(ROOT / "input_sha256_audit.json", {
        "timing_revision": REV, "raster_revision": RASTER_REV, "archive_objects": acquired,
        "archive_verified_bytes": sum(v["bytes"] for v in acquired.values()), "layouts": len(layout_rows),
        "timing_npz_files": len(layout_rows) * len(COMPONENTS), "raster_files": len(layout_rows),
        "timing_npz_bytes": sum(s for s, _ in sizes), "raster_bytes": sum(r for _, r in sizes),
        "manifest_sha256": manifest, "layout_verification_wall_seconds": time.monotonic() - started,
        "archive_verification_wall_seconds": archives["verification_wall_seconds"],
        "verification_wall_seconds": time.monotonic() - started + archives["verification_wall_seconds"],
    })


def follow(controller):
    metrics.RUN = ROOT
    queue = list(runs())
    test = {r["sample_id"]: r for r in csv_rows(ROOT / "test_manifest.csv")}
    full = {r["sample_id"]: r for r in csv_rows(ROOT / "test_all58_manifest.csv")}
    references = {"route": {}, "place": {}}
    while queue:
        ready = []
        for item in queue:
            seed, stage, group, _ = item
            name = f"{seed}/{stage}/{group}"
            if (ROOT / "runs" / name / "test.complete").is_file():
                result = audited_run(name, references[stage], full if group in SENSITIVITY else test)
                print(name, result, flush=True)
                ready.append(item)
        if ready:
            queue = [item for item in queue if item not in ready]
        elif not controller_running(controller):
            raise RuntimeError(f"Training controller ended with {len(queue)} test verifications pending")
        else:
            time.sleep(10)


def controller_running(pid):
    result = subprocess.run(["ps", "-p", str(pid), "-o", "stat="], capture_output=True, text=True)
    status = result.stdout.strip()
    return bool(status and not status.startswith("Z"))


def audited_run(name, reference, test):
    directory = ROOT / "runs" / name / "test"
    evidence = directory.parent / "verification.json"
    identity = metrics.output_identity(directory)
    if evidence.is_file() and read_json(evidence)["output_identity"] == identity:
        return metrics.run_record(name, reference, test, True)
    return metrics.run_record(name, reference, test, False)


def check_train(seed, stage, group, model, run, train_fit, manifest_hash):
    record = read_json(run / "train/run_metadata.json")
    expected = dict(seed=seed, epochs=15, width=64, layers=2, lr=0.001, batch_edges=32768, loss="huber",
                    target_transform="log1p", hard_quantile=0.9, zero_policy="keep", export_format="npz",
                    shuffle_layouts=True, graph_stage=stage, label_stage="route", train_split="train",
                    no_validation=False, missing_positions="mask", model=model, device="cuda")
    actual = record["hyperparameters"]
    history = csv_rows(run / "train/loss_history.csv")
    if any(actual[key] != x for key, x in expected.items()) or record["loss_huber_delta"] != 1:
        raise ValueError(f"{run}: training differs from registered settings")
    if ([int(e["epoch"]) for e in history] != list(range(1, 16))
            or [int(e["optimizer_steps"]) for e in history] != [e * 256 for e in range(1, 16)]
            or (record["train_layouts"], record["val_layouts"], record["optimizer_steps"]) != (256, 48, 3840)):
        raise ValueError(f"{run}: wrong training budget")
    epoch = min(history, key=lambda e: float(e["val_loss"]))
    if (record["best_epoch"] != int(epoch["epoch"]) or record["best_val_loss"] != float(epoch["val_loss"])
            or record["manifest_sha256"] != manifest_hash
            or record["checkpoint_sha256"] != digest(run / "train/checkpoint.pt")
            or any(record[k] != train_fit[k] for k in ("target_transform", "thresholds"))):
        raise ValueError(f"{run}: preprocessing or selected checkpoint differs from the protocol")
    check_context(record, group, model)
    if [x["sample_id"] for x in record["train_inputs"]] != [
            row["sample_id"] for row in csv_rows(ROOT / "train_manifest.csv")]:
        raise ValueError(f"{run}: incorrect recorded train-only input cohort")
    return record


def check_context(test, group, model):
    observed = None if test["context"] is None else test["context"]["configuration"]
    if model in {"geometry_mlp", "graph_only"}:
        if observed is not None:
            raise ValueError("A or B used raster context")
        return
    scales = ["raw"] if model == "raw_raster" else (
        ["c64"] if group == "D_c64" else ["c64", "c32", "c16"])
    if (observed is None or observed["scales"] != scales or observed["shuffle"] != (group == "D_shuffled")
            or observed["node"] != "n14"):
        raise ValueError(f"Wrong spatial context for {group}")
    if model == "conditioner":
        from .phase3a_cache import CHECKPOINT_SHA
        if observed["checkpoint_sha256"] != CHECKPOINT_SHA or observed["weight_source"] != "ema.cond":
            raise ValueError(f"Wrong frozen EMA weights for {group}")


def finish():
    from . import phase3a_audit as legacy_gpu

    legacy_gpu.RUN = ROOT
    legacy_gpu.gpu_audit()
    monitor = ROOT / "runs/gpu_snapshot_times.txt"
    stamps = [datetime.fromisoformat(line.strip()[:26] + "+00:00")
              for line in monitor.read_text().splitlines() if line.strip()]
    gaps = [(b - a).total_seconds() for a, b in zip(stamps, stamps[1:])]
    if not gaps or min(gaps) <= 0:
        raise ValueError("GPU audit contains missing or non-increasing snapshot timestamps")
    gpu = read_json(ROOT / "gpu_audit.json")
    gpu["maximum_snapshot_gap_seconds"] = max(gaps)
    gpu["first_snapshot_utc"] = stamps[0].isoformat()
    gpu["last_snapshot_utc"] = stamps[-1].isoformat()
    write_json(ROOT / "gpu_audit.json", gpu)
    protocol = read_json(ROOT / "protocol.json")
    for name, sha in protocol["base_implementation_sha256"].items():
        if digest(Path("src/timing") / name) != sha:
            raise ValueError(f"Preregistered implementation changed: {name}")
    manifest_names = [ROOT / f"{split}_manifest.csv" for split in ("train", "val", "test")]
    pinned_manifest = hashlib.sha256("\n".join(map(digest, manifest_names)).encode()).hexdigest()
    fit = read_json(ROOT / "train_preprocessing.json")
    if fit["training_layouts"] != 256 or fit["manifest_sha256"] != digest(manifest_names[0]):
        raise ValueError("Train-only preprocessing record differs from the fixed training manifest")
    report, references = {}, {"route": {}, "place": {}}
    for seed, stage, group, model in runs():
        name = f"{seed}/{stage}/{group}"
        directory = ROOT / "runs" / name
        source = SENSITIVITY.get(group, "D_all" if group == "D_shuffled" else group)
        trained = ROOT / "runs" / f"{seed}/{stage}/{source}"
        if trained == directory:
            train = check_train(seed, stage, group, model, trained, fit["stages"][stage], pinned_manifest)
        else:
            train = read_json(trained / "train/run_metadata.json")
        test = read_json(directory / "test/timing_summary.json")
        is_extended = group in SENSITIVITY
        expected = dict(seed=seed, model=model, graph_stage=stage, label_stage="route", split="test",
                        layout_count=58 if is_extended else 35, export_format="npz",
                        manifest_sha256=pinned_manifest, checkpoint_epoch=train["best_epoch"],
                        checkpoint_sha256=train["checkpoint_sha256"], target_transform=train["target_transform"])
        if any(test[k] != x for k, x in expected.items()) or test["hard_subsets"]["train_quantiles_inclusive"] != train["thresholds"]:
            raise ValueError(f"{name}: test settings differ from the registered protocol or checkpoint")
        if is_extended and test["sensitivity_manifest_sha256"] != digest(ROOT / "test_all58_manifest.csv"):
            raise ValueError(f"{name}: sensitivity manifest fingerprint differs")
        check_context(test, group, model)
        evidence = read_json(directory / "verification.json")
        expected_files = {entry for entry in evidence["output_identity"] if entry.endswith(".npz")}
        test_dir = directory / "test"
        actual_files = {str(path.relative_to(test_dir)) for path in test_dir.rglob("*.npz")}
        if expected_files != actual_files or evidence["output_identity"] != metrics.output_identity(test_dir):
            raise ValueError(f"{name}: export changed after independent verification")
        for sample, signatures in evidence["arc_signatures"].items():
            if references[stage].setdefault(sample, signatures) != signatures:
                raise ValueError(f"{name}/{sample}: inconsistent supervision, arc keys or masks")
        result = evidence["runs"][name]
        if result["max_abs_metric_diff"] > 1e-6:
            raise ValueError(f"{name}: metric tolerance exceeded")
        report[name] = result
    git = subprocess.run(["git", "diff", "--exit-code", "HEAD", "--"], capture_output=True, text=True)
    (ROOT / "git_diff_verified.log").write_text(git.stdout + git.stderr)
    if git.returncode:
        raise ValueError("Tracked files differ from HEAD")
    write_json(ROOT / "verification.json", {
        "runs": report, "max_abs_metric_diff": max(r["max_abs_metric_diff"] for r in report.values()),
        "protocol_verified": True, "tracked_diff_exit": git.returncode,
        "stage_common_arc_counts": {stage: len(ids) for stage, ids in references.items()},
        "inputs_verified": bool(read_json(ROOT / "input_sha256_audit.json")["archive_objects"]),
        "gpu_audit": "gpu_audit.json",
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("archives", "inputs", "follow", "finish"))
    parser.add_argument("controller", type=int, nargs="?")
    args = parser.parse_args()
    if args.task == "follow":
        follow(args.controller)
    elif args.task == "archives":
        archive_inputs()
    elif args.task == "inputs":
        inputs()
    else:
        finish()


if __name__ == "__main__":
    main()
