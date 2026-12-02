"""Resumable, SHA-256 verified transfer of the two approved timing objects."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time

ROOT = Path("reproduction/timing")
ARCHIVES = ROOT / "n14_data/archives"
RUN = ROOT / "phase3_zero_riscy"
REV = "df74f33e302f927bf0548dc0d7936ca43b634f2a"
OBJECTS = ("zero-riscy-part-aa", "zero-riscy-part-ab")
ENDPOINT = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com")
BLOCK = 512 * 2**20


def digest(path):
    with path.open("rb") as source:
        sha = hashlib.sha256()
        for block in iter(lambda: source.read(8 * 2**20), b""):
            sha.update(block)
        return sha.hexdigest()


def fetch_range(url, directory, start, end, total):
    target = directory / str(start)
    length = end - start + 1
    if target.is_file() and target.stat().st_size == length:
        return target
    part = target.with_suffix(".partial")
    headers = target.with_suffix(".headers")
    for attempt in range(4):
        # The resolve query prevents proxy reuse of a signed URL for a different range.
        result = subprocess.run([
            "curl", "-fLsS", "--connect-timeout", "15", "--max-time", "900",
            "--speed-limit", "131072", "--speed-time", "45",
            "--range", f"{start}-{end}", "-D", str(headers), "-o", str(part),
            f"{url}?download=true&phase3a_range={start}-{end}",
        ])
        if result.returncode == 0:
            seen = re.findall(r"^content-range:\s*bytes (\d+)-(\d+)/(\d+)",
                              headers.read_text(), flags=re.I | re.M)
            if seen and tuple(map(int, seen[-1])) == (start, end, total) and part.stat().st_size == length:
                part.replace(target)
                print(f"{directory.name} verified byte range {start}-{end}", flush=True)
                return target
        print(f"{directory.name} retry {start}-{end} attempt {attempt + 1} (curl {result.returncode})", flush=True)
        time.sleep(2 ** attempt)
    raise RuntimeError(f"Mirror could not deliver exact range {start}-{end} for {url}")


def main():
    started = time.monotonic()
    ARCHIVES.mkdir(parents=True, exist_ok=True)
    RUN.mkdir(parents=True, exist_ok=True)
    index = {Path(row["path"]).name: row for row in json.loads(
        (ROOT / "n14_verify/timing_features_tree.json").read_text())}
    verified = {}
    pending = {}
    with ThreadPoolExecutor(max_workers=12) as pool:
        for name in OBJECTS:
            row = index[name]
            url = f"{ENDPOINT}/datasets/CircuitNet/CircuitNet/resolve/{REV}/{row['path']}"
            target = ARCHIVES / name
            expected = row["lfs"]["oid"]
            size = row["size"]
            directory = ARCHIVES / f".{name}.ranges"
            verified[name] = {"bytes": size, "sha256": expected, "source": url}
            if target.is_file():
                if target.stat().st_size != size or digest(target) != expected:
                    raise RuntimeError(f"Existing archive failed validation: {target}")
                continue
            directory.mkdir(exist_ok=True)
            pending[name] = [
                pool.submit(fetch_range, url, directory, start, min(start + BLOCK, size) - 1, size)
                for start in range(0, size, BLOCK)
            ]
        for name, futures in pending.items():
            chunks = [future.result() for future in futures]
            target = ARCHIVES / name
            partial = target.with_suffix(".assembling")
            sha = hashlib.sha256()
            with partial.open("wb") as handle:
                for chunk in chunks:
                    with chunk.open("rb") as source:
                        for data in iter(lambda: source.read(8 * 2**20), b""):
                            sha.update(data)
                            handle.write(data)
            if partial.stat().st_size != verified[name]["bytes"] or sha.hexdigest() != verified[name]["sha256"]:
                raise RuntimeError(f"LFS SHA-256 or size mismatch: {target}")
            partial.replace(target)
            shutil.rmtree(chunks[0].parent)
            print(f"{target} LFS SHA-256 OK", flush=True)
    record = {"revision": REV, "objects": verified, "wall_seconds": time.monotonic() - started}
    (RUN / "timing_download.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    main()
