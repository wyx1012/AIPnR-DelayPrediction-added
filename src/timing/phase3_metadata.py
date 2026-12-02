"""Bounded CircuitNet prefix reads and local N14 feature inventory."""

import gzip
from io import BytesIO
import json
import os
from pathlib import Path
import tarfile
from urllib.parse import quote

import numpy as np
import requests

from .build_manifest import index_routing_release, read_splits, write_csv
from .runtime import sha256, write_json

ROOT = Path("reproduction/timing/n14_verify")
WORK = Path("reproduction/timing/phase3_preflight")
TREE = ROOT / "timing_features_tree.json"
RELEASE = Path("reproduction/gpu03-2026-12-01/dataset-repo.json")
LOCAL = Path("reproduction/test_eval/data/CircuitNet-N14/training_set_expanded")
REVISION = "df74f33e302f927bf0548dc0d7936ca43b634f2a"
DESIGN = "nvdla-small"


def scan():
    paths = sorted((LOCAL / "congestion/feature").glob(f"{DESIGN}_*.npy"))
    _, released = index_routing_release(RELEASE, "N14", "congestion")
    rows = []
    for path in paths:
        raster = np.load(path, allow_pickle=False, mmap_mode="r")
        if raster.shape != (256, 256, 11) or raster.dtype != np.float32 or not np.isfinite(raster).all():
            raise ValueError(f"Unexpected raw raster: {path}, {raster.shape}, {raster.dtype}")
        macro, boundary = raster[..., 0], raster[..., 6]
        digest = sha256(path)
        release_sha = (released.get(path.stem, {}).get("lfs") or {}).get("sha256", "")
        rows.append(dict(sample_id=path.stem, input_path=str(path.resolve()), sha256=digest,
                         release_sha256=release_sha, hash_matches_release=digest == release_sha,
                         macro_min=float(macro.min()), macro_max=float(macro.max()),
                         macro_nonzero_pixels=int(np.count_nonzero(macro)),
                         macro_gt_half_pixels=int(np.count_nonzero(macro > 0.5)),
                         macro_nonconstant=bool(np.ptp(macro)),
                         macro_boundary_min=float(boundary.min()), macro_boundary_max=float(boundary.max()),
                         macro_boundary_nonzero_pixels=int(np.count_nonzero(boundary)),
                         macro_boundary_nonconstant=bool(np.ptp(boundary))))
    if not rows:
        raise ValueError("No local nvdla-small inputs")
    write_csv(ROOT / "nvdla_small_local_macro_scan.csv", rows[0].keys(), rows)
    print("scanned", len(rows), "matching release", sum(r["hash_matches_release"] for r in rows),
          "nonconstant macro/boundary", sum(r["macro_nonconstant"] for r in rows),
          sum(r["macro_boundary_nonconstant"] for r in rows), flush=True)


def bounded_prefix(entry, byte_limit=8 << 20):
    url = (f"{os.environ['HF_ENDPOINT']}/datasets/CircuitNet/CircuitNet/resolve/{REVISION}/"
           f"{quote(entry['path'])}")
    byte_range = f"bytes=0-{byte_limit - 1}"
    evidence = dict(path=entry["path"], advertised_bytes=entry["size"],
                    requested_range=byte_range, bytes_read=0, headers=[])
    try:
        with requests.get(url, headers={"Range": byte_range, "Accept-Encoding": "identity"},
                          timeout=(12, 25), stream=True) as response:
            evidence.update(status=response.status_code, content_range=response.headers.get("Content-Range"))
            wanted = f"bytes 0-{byte_limit - 1}/{entry['size']}"
            if response.status_code != 206 or evidence["content_range"] != wanted:
                raise ValueError("Expected a matching 206 byte range. Response body was skipped.")
            payload = response.raw.read(byte_limit, decode_content=False)
            evidence["bytes_read"] = len(payload)
        evidence["magic_hex"] = payload[:8].hex()
        with gzip.GzipFile(fileobj=BytesIO(payload)) as unpacked:
            with tarfile.open(fileobj=unpacked, mode="r|") as archive:
                for member in archive:
                    evidence["headers"].append(dict(path=member.name, member_bytes=member.size,
                                                     kind="directory" if member.isdir() else "file"))
    except (requests.RequestException, OSError, EOFError, tarfile.TarError, ValueError) as exc:
        evidence["stop"] = f"{type(exc).__name__}: {exc}"
    return evidence


def prefixes():
    from concurrent.futures import ThreadPoolExecutor

    entries = json.loads(TREE.read_text())
    wanted = ("RISCY-part-aa", "RISCY-FPU-part-aa", "zero-riscy-part-aa")
    first_parts = [e for e in entries if Path(e["path"]).name in wanted]
    if len(first_parts) != len(wanted):
        raise ValueError("Pinned timing tree omitted a requested part")
    with ThreadPoolExecutor(max_workers=3) as workers:
        evidence = list(workers.map(bounded_prefix, first_parts))
    write_json(WORK / "train_prefix_audit.json", evidence)
    for row in evidence:
        print(row["path"], row["bytes_read"], row.get("stop"), len(row["headers"]), flush=True)


if __name__ == "__main__":
    import sys

    {"scan": scan, "prefixes": prefixes}[sys.argv[1]]()
