"""Sample physical GPUs and Linux process memory during each Stage 1 job."""

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import time

from .phase3_full5080_data import archive


def query(kind, fields):
    output = subprocess.check_output(["nvidia-smi", f"--query-{kind}={fields}",
                                      "--format=csv,noheader,nounits"], text=True, timeout=3)
    return [line.strip().split(", ") for line in output.splitlines()]


def proc_tree(root):
    pending = [root]
    found = {}
    while pending:
        pid = pending.pop()
        if pid in found:
            continue
        path = Path(f"/proc/{pid}")
        try:
            status = dict(line.split(":", 1) for line in (path / "status").read_text().splitlines())
            rss = int(status.get("VmRSS", "0").split()[0]) * 1024
            hwm = int(status.get("VmHWM", "0").split()[0]) * 1024
            fds = sum(1 for _ in (path / "fd").iterdir())
            found[pid] = {"rss_bytes": rss, "hwm_bytes": hwm, "fds": fds}
            for thread in (path / "task").iterdir():
                try:
                    pending.extend(int(child) for child in (thread / "children").read_text().split())
                except ProcessLookupError:
                    continue
                except FileNotFoundError:
                    continue
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
    return found


def mem_available():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024
    raise RuntimeError("MemAvailable missing")


def run(name, files, gpu, command):
    files.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES="1" if gpu else "",
               PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1")
    started = time.monotonic()
    result = dict(command=command, cuda_visible_devices=env["CUDA_VISIBLE_DEVICES"],
                  cuda_device_order=env["CUDA_DEVICE_ORDER"], samples=0, max_gap_seconds=0,
                  gpu0_compute_observations=0, gpu1_job_observations=0,
                  peak_gpu1_memory_mib=0, peak_gpu1_job_memory_mib=0, peak_tree_rss_bytes=0,
                  peak_main_rss_bytes=0, peak_main_hwm_bytes=0, peak_main_fds=0,
                  min_mem_available_bytes=mem_available())
    uuids = {int(index): uuid for index, uuid in query("gpu", "index,uuid")} if gpu else {}
    result["gpu_uuids"] = uuids
    if gpu and (set(uuids) != {0, 1} or query("compute-apps", "gpu_uuid,pid,used_gpu_memory")):
        raise RuntimeError("Expected both physical GPUs and an idle compute baseline")
    with (files / f"{name}.log").open("w") as log, (files / f"{name}_samples.jsonl").open("w") as stream:
        child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                 start_new_session=True, env=env)
        result["pid"] = child.pid
        last = started
        try:
            while child.poll() is None:
                now = time.monotonic()
                task = proc_tree(child.pid)
                main = task.get(child.pid, {"rss_bytes": 0, "hwm_bytes": 0, "fds": 0})
                total = sum(p["rss_bytes"] for p in task.values())
                available = mem_available()
                memory = {index: int(mib) for index, mib in query("gpu", "index,memory.used")} if gpu else {}
                apps = query("compute-apps", "gpu_uuid,pid,used_gpu_memory") if gpu else []
                result["max_gap_seconds"] = max(result["max_gap_seconds"], now - last)
                result["samples"] += 1
                result["peak_tree_rss_bytes"] = max(result["peak_tree_rss_bytes"], total)
                for key, metric in (("rss_bytes", "peak_main_rss_bytes"), ("hwm_bytes", "peak_main_hwm_bytes"),
                                    ("fds", "peak_main_fds")):
                    result[metric] = max(result[metric], main[key])
                result["min_mem_available_bytes"] = min(result["min_mem_available_bytes"], available)
                if gpu:
                    result["peak_gpu1_memory_mib"] = max(result["peak_gpu1_memory_mib"], memory["1"])
                    result["gpu0_compute_observations"] += sum(uuid == uuids[0] for uuid, _, _ in apps)
                    for uuid, pid, mib in apps:
                        if uuid == uuids[1] and int(pid) in task:
                            result["gpu1_job_observations"] += 1
                            result["peak_gpu1_job_memory_mib"] = max(result["peak_gpu1_job_memory_mib"], int(mib))
                print(json.dumps(dict(t=now, elapsed=now - started, pid=child.pid, rss_tree_bytes=total,
                                      main=main, descendants=len(task), available_bytes=available,
                                      gpu_memory_mib=memory, compute_apps=apps)), file=stream, flush=True)
                if result["gpu0_compute_observations"]:
                    raise RuntimeError("Observed a physical GPU 0 compute process")
                if available < 5 * 2**30 or total > 42 * 2**30:
                    raise MemoryError("Stopped Stage 1 job before exhausting host RAM")
                last = now
                time.sleep(max(0, 0.5 - (time.monotonic() - now)))
        finally:
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGTERM)
            result["exit_code"] = child.wait()
            result["seconds"] = time.monotonic() - started
            archive.write_json(files / f"{name}_monitor.json", result)
    if gpu and result["exit_code"] == 0 and not result["gpu1_job_observations"]:
        raise RuntimeError(f"No GPU 1 observations for successful CUDA job {name}")
    return result["exit_code"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--files", type=Path, required=True)
    parser.add_argument("name")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    raise SystemExit(run(args.name, args.files, args.gpu, args.command))


if __name__ == "__main__":
    main()
