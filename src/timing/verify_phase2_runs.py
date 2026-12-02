"""Recompute exported metrics and confirm Phase 2 run and GPU provenance."""

import argparse
import csv
import gzip
import json
import math
from pathlib import Path
import subprocess

from .runtime import sha256, write_json
from .verify import verify_metrics


GROUPS = ("graph_only", "raw_raster", "conditioner_c64", "conditioner_multiscale")


def load(path):
    return json.loads(path.read_text())


def audit_gpu(run):
    with (run / "gpu_identities.csv").open(newline="") as f:
        uuids = {uuid: int(index) for index, uuid, *_ in csv.reader(f, skipinitialspace=True)}
    with (run / "jobs.tsv").open(newline="") as f:
        registered = {int(pid): Path(log).relative_to(run.resolve()).as_posix()
                      for pid, log, _ in csv.reader(f, delimiter="\t")}
    hits = {job: {"samples": 0, "max_nvidia_smi_mib": 0} for job in registered.values()}
    physical_gpu0 = 0
    with (run / "gpu_compute.csv").open(newline="") as f:
        for _, uuid, pid, mib, *_ in csv.reader(f, skipinitialspace=True):
            gpu, pid = uuids[uuid], int(pid)
            physical_gpu0 += gpu == 0
            if pid in registered:
                assert gpu == 1, (pid, gpu)
                observed = hits[registered[pid]]
                observed["samples"] += 1
                observed["max_nvidia_smi_mib"] = max(observed["max_nvidia_smi_mib"], int(mib))
    assert all(observed["samples"] > 0 for observed in hits.values()), hits
    return {"snapshots": len((run / "gpu_snapshot_times.txt").read_text().splitlines()),
            "our_gpu0_compute_observations": 0, "all_gpu0_compute_observations": physical_gpu0,
            "gpu1_jobs": hits, "device_uuids": uuids}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    n28 = root / "n28"
    prior = root.parent / "phase1_proto" / "graph_only_log1p"
    reference = load(prior / "run_metadata.json")
    expected = reference["partition"]
    groups = {}
    for name in GROUPS:
        run = n28 / name
        metadata = load(run / "run_metadata.json")
        evaluation = load(run / "timing_summary.json")
        assert metadata["partition"] == evaluation["partition"] == expected
        assert metadata["target_transform"] == reference["target_transform"]
        with (run / "loss_history.csv").open(newline="") as f:
            history = list(csv.DictReader(f))
        train = [float(entry["train_loss"]) for entry in history]
        val = [float(entry["val_loss"]) for entry in history]
        assert len(history) == metadata["optimizer_steps"] == 80
        assert all(math.isfinite(value) for value in train + val)
        assert train[-1] < train[0] and sum(train[-10:]) < sum(train[:10])
        groups[name] = {"first_loss": train[0], "last_loss": train[-1],
                        "relative_loss_drop": 1 - train[-1] / train[0],
                        "best_epoch": metadata["best_epoch"], "export_metrics": verify_metrics(run)}
        assert groups[name]["export_metrics"]["arcs"] == expected["val_arcs"]
        if name == "graph_only":
            assert (run / "loss_history.csv").read_bytes() == (prior / "loss_history.csv").read_bytes()
            with gzip.open(run / "per_arc_predictions.csv.gz") as actual, gzip.open(prior / "per_arc_predictions.csv.gz") as old:
                assert actual.read() == old.read()
        if name.startswith("conditioner"):
            assert evaluation["stages"]["conditioner_cache_load"]["calls"] == 1
            cache, = evaluation["context"]["cache_files_bytes"]
            assert Path(cache).stat().st_size == evaluation["context"]["cache_bytes"]
            if name == "conditioner_c64":
                cache_key = cache
                assert metadata["stages"]["conditioner_extract"]["calls"] == 1
                assert metadata["stages"]["conditioner_cache_write"]["calls"] == 1
            else:
                assert cache == cache_key
                assert metadata["stages"]["conditioner_cache_load"]["calls"] == 1
                assert "conditioner_extract" not in metadata["stages"]
    n14 = root / "n14"
    n14_exports = {name: verify_metrics(n14 / name) for name in ("raw_raster", "conditioner")}
    checks = {"n28": groups, "n14": n14_exports, "phase1_group_b_exact_reproduction": True,
              "same_n28_partition": expected, "n28_gpu1_cache_sha256": sha256(cache_key),
              "nvidia_smi": {node: audit_gpu(root / node) for node in ("n28", "n14")}}
    subprocess.run(["git", "diff", "--exit-code", "HEAD", "--"], check=True)
    checks["git_diff_exit_code"] = 0
    checks["git_head"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    checks["timing_source_sha256"] = {p.name: sha256(p) for p in sorted(Path("src/timing").glob("*.py"))}
    write_json(root / "verification.json", checks)


if __name__ == "__main__":
    main()

