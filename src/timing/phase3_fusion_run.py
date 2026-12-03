"""Run the Phase 3 fusion GPU-1 export, stage-one smoke tests, or explicit sweep."""

import argparse
from contextlib import contextmanager
import csv
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from .export_maps import DEFAULT_GEN_CACHE, LDM, MANIFESTS, PHASE3B, ROOT
from .runtime import read_manifest, sha256

SEEDS = (17, 42, 2026)
ARMS = {
    "D_c64_proj": ("c64", 64, False),
    "CD_c64": ("raw,c64", 0, False),
    "CD_c64_proj": ("raw,c64", 64, False),
    "CD_c64_ft": ("raw,c64", 64, True),
    "E_cd_gen": ("raw,c64,gen", 64, False),
}
SHUFFLED = ("CD_c64_proj", "E_cd_gen")
STAGE_ONE = ("CD_c64_proj", "CD_c64_ft", "E_cd_gen")
LAYOUT_CACHE = PHASE3B / "cache/layouts"
CONDITIONER_CACHE = PHASE3B / "cache/conditioner"


def rows_from(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def check_diff():
    subprocess.run(["git", "diff", "--exit-code", "HEAD", "--"], check=True)


def gpu_query(field, properties):
    result = subprocess.check_output(["nvidia-smi", f"--query-{field}={properties}",
                                      "--format=csv,noheader,nounits"], text=True)
    return [[item.strip() for item in row] for row in csv.reader(result.splitlines()) if row]


class GPUJobs:
    """Launch one registered CUDA job at a time and sample physical GPU processes."""

    def __init__(self, output):
        self.output = output
        output.mkdir(parents=True, exist_ok=True)
        self.ids = {int(index): uuid for index, uuid in gpu_query("gpu", "index,uuid")}
        if 0 not in self.ids or 1 not in self.ids:
            raise RuntimeError("Expected GPU indices 0 and 1 on gpu03")
        self.env = {**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": "1",
                    "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "3", "OPENBLAS_NUM_THREADS": "2"}
        self.audit = output / "gpu_jobs.jsonl"

    def record(self, data):
        with self.audit.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"timestamp": time.time(), **data}) + "\n")

    def run(self, module, args, log):
        check_diff()
        command = [sys.executable, "-u", "-m", f"src.timing.{module}", *map(str, args)]
        log.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["nvidia-smi"], check=True, stdout=subprocess.DEVNULL)
        initial = gpu_query("compute-apps", "gpu_uuid,pid,used_gpu_memory")
        if any(uuid in (self.ids[0], self.ids[1]) for uuid, *_ in initial):
            raise RuntimeError(f"Expected idle GPUs 0 and 1 before job: {initial}")
        started = time.time()
        with log.open("w", encoding="utf-8") as handle:
            with subprocess.Popen(command, env=self.env, stdout=handle, stderr=subprocess.STDOUT) as job:
                self.record({"event": "start", "pid": job.pid, "gpu_uuids": self.ids, "command": command,
                             "log": str(log), "devices": self.env["CUDA_VISIBLE_DEVICES"],
                             "device_order": self.env["CUDA_DEVICE_ORDER"]})
                try:
                    while True:
                        snapshot = gpu_query("compute-apps", "gpu_uuid,pid,used_gpu_memory")
                        self.record({"event": "sample", "job_pid": job.pid, "processes": snapshot})
                        if any(uuid == self.ids[0] or (int(pid) == job.pid and uuid != self.ids[1])
                               for uuid, pid, _ in snapshot):
                            raise RuntimeError(f"Unexpected GPU compute process: {snapshot}")
                        if job.poll() is not None:
                            break
                        time.sleep(0.5)
                finally:
                    if job.poll() is None:
                        job.terminate()
                        job.wait()
                    self.record({"event": "finish", "pid": job.pid, "exit_code": job.returncode,
                                 "wall_seconds": time.time() - started})
        check_diff()
        if job.returncode:
            raise subprocess.CalledProcessError(job.returncode, command)
        print(f"Completed {log}", flush=True)


@contextmanager
def lock():
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / "controller.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def common(manifests):
    return [part for path in manifests for part in ("--manifest", path)] + [
        "--device", "cuda", "--batch_edges", 32768, "--graph_stage", "route", "--label_stage", "route",
        "--export_format", "npz", "--layout_cache_dir", LAYOUT_CACHE,
        "--context_cache_dir", CONDITIONER_CACHE,
    ]


def evaluate(jobs, checkpoint, output, manifests, *, options=()):
    if not (output / "timing_summary.json").is_file():
        jobs.run("evaluate", [*common(manifests), "--checkpoint", checkpoint, "--split", "test",
                              "--output-dir", output, *options], output.with_suffix(".log"))


def run_arm(jobs, root, arm, seed, manifests, epochs):
    scales, projection, finetune = ARMS[arm]
    output = root / arm
    if not (output / "train/run_metadata.json").is_file():
        cache = ["--finetune_conditioner", "--conditioner_lr", 1e-4] if finetune else [
            "--cache_context_in_memory"
        ]
        jobs.run("train", [*common(manifests), "--seed", seed, "--model", "conditioner",
                           "--context_checkpoint", LDM, "--context_scales", scales,
                           "--context_proj_dim", projection, *cache, "--width", 64, "--layers", 2,
                           "--lr", 0.001, "--epochs", epochs, "--loss", "huber",
                           "--target_transform", "log1p", "--zero_policy", "keep",
                           "--missing-positions", "mask", "--cache-layouts", "--shuffle-layouts",
                           "--output-dir", output / "train"], output / "train.log")
    evaluate(jobs, output / "train/checkpoint.pt", output / "test", manifests)


def smoke_manifests(root):
    coverage = {row["sample_id"]: int(row["graph_arcs"]) for row in rows_from(PHASE3B / "stage_coverage.csv")
                if row["graph_stage"] == "route"}
    paths = []
    for source, count in zip(MANIFESTS, (2, 1, 1)):
        rows = read_manifest(source)
        subset = sorted(rows, key=lambda row: coverage[row["sample_id"]])[:count]
        path = root / source.name
        if path.is_file():
            if rows_from(path) != subset:
                raise ValueError(f"Previously selected smoke layouts differ: {path}")
        else:
            with path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(subset)
        paths.append(path)
    return paths


def smoke():
    root = ROOT / "smoke"
    jobs = GPUJobs(root)
    manifests = smoke_manifests(root)
    for arm in STAGE_ONE:
        run_arm(jobs, root, arm, 42, manifests, 1)
    sample = rows_from(manifests[2])[0]["sample_id"]
    evaluate(jobs, PHASE3B / "runs/42/route/D_c64/train/checkpoint.pt", root / "legacy_D_c64/test",
             MANIFESTS[:3], options=("--sample_id", sample))
    if not (root / "conditioner_live_verification.json").is_file():
        jobs.run("phase3_fusion_verify", ["live"], root / "conditioner_live.log")


def sweep():
    jobs = GPUJobs(ROOT / "runs")
    for seed in SEEDS:
        root = ROOT / "runs" / str(seed) / "route"
        for arm in ARMS:
            run_arm(jobs, root, arm, seed, MANIFESTS[:3], 15)
            if seed == 42 and arm in SHUFFLED:
                evaluate(jobs, root / arm / "train/checkpoint.pt", root / f"{arm}_shuffled/test",
                         MANIFESTS[:3], options=("--shuffle_context",))


def export_ready():
    summary = DEFAULT_GEN_CACHE / "gen_cong_summary.json"
    if not summary.is_file():
        return False
    record = json.loads(summary.read_text(encoding="utf-8"))
    return (record["layout_count"] == 362
            and record["manifests"] == {str(path): sha256(path) for path in MANIFESTS})


def run_cpu(module, *args):
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "OPENBLAS_NUM_THREADS": "2",
           "OMP_NUM_THREADS": "2", "CUDA_VISIBLE_DEVICES": ""}
    subprocess.run([sys.executable, "-u", "-m", f"src.timing.{module}", *args], check=True, env=env)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("export", "smoke", "stage1", "sweep"),
                        help="Only the sweep action launches any 15-epoch training")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    with lock():
        check_diff()
        if args.action == "export" or (args.action in ("stage1", "sweep") and not export_ready()):
            jobs = GPUJobs(ROOT / "cache")
            jobs.run("export_maps", ["--batch-size", args.batch_size], ROOT / "cache/export_maps.log")
        if args.action in ("smoke", "stage1"):
            smoke()
        if args.action == "stage1":
            run_cpu("phase3_fusion_verify", "stage1")
        elif args.action == "sweep":
            sweep()
            run_cpu("phase3_fusion_verify", "sweep")
            run_cpu("phase3_fusion_report")
        check_diff()


if __name__ == "__main__":
    main()
