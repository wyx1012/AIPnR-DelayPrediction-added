"""Backfill approved FPU ranges in reverse order while the primary downloader advances."""
from concurrent.futures import ThreadPoolExecutor
import os
import time

from . import phase3a_download as download
from .phase3a_data import write_json
from .phase3b_data import ROOT, staged_objects


def prefetch(task):
    name, start, end, obj = task
    canonical = download.ARCHIVES / f".{name}.ranges"
    target = canonical / str(start)
    finished = download.ARCHIVES / name
    if finished.is_file() or target.is_file() or target.with_suffix(".partial").exists():
        return 0
    directory = download.ARCHIVES / f".{name}.prefetch"
    directory.mkdir(exist_ok=True)
    chunk = download.fetch_range(obj["source"], directory, start, end, obj["bytes"])
    try:
        os.link(chunk, target)
    except (FileExistsError, FileNotFoundError):
        return 0
    finally:
        chunk.unlink(missing_ok=True)
        chunk.with_suffix(".headers").unlink(missing_ok=True)
    return end - start + 1


def main():
    started = time.monotonic()
    tasks = []
    objects = staged_objects()
    for suffix in ("ac", "ab", "aa"):
        name = f"RISCY-FPU-part-{suffix}"
        obj = objects[name]
        size = obj["bytes"]
        for start in reversed(range(0, size, download.BLOCK)):
            tasks.append((name, start, min(start + download.BLOCK, size) - 1, obj))
    with ThreadPoolExecutor(max_workers=12) as pool:
        total = sum(pool.map(prefetch, tasks))
    for name in {task[0] for task in tasks}:
        directory = download.ARCHIVES / f".{name}.prefetch"
        if directory.is_dir():
            directory.rmdir()
    write_json(ROOT / "prefetch_summary.json", {"supplied_bytes": total,
               "wall_seconds": time.monotonic() - started})


if __name__ == "__main__":
    main()
