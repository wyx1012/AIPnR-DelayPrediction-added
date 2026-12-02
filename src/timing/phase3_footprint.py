"""Read a bounded DEF prefix and calculate the frozen N14 storage envelope."""

from collections import defaultdict
import gzip
from io import BytesIO
import json
import os
from pathlib import Path
import re
import tarfile
from urllib.parse import quote
import zlib

import requests

from .build_manifest import index_routing_release, read_splits
from .phase3_metadata import LOCAL, RELEASE, REVISION, TREE, WORK
from .runtime import write_json

PROVENANCE = WORK / "provenance"


def def_prefix():
    entries = json.loads((PROVENANCE / "def_tree.json").read_text())
    entry = next(x for x in entries if x["path"].endswith("/nvdla-small.tar.gz"))
    cap = 4 << 20
    path = entry["path"]
    url = f"{os.environ['HF_ENDPOINT']}/datasets/CircuitNet/CircuitNet/resolve/{REVISION}/{quote(path)}"
    evidence = {"path": path, "bytes_read": 0, "max_bytes": cap, "headers": []}
    try:
        with requests.get(url, stream=True, timeout=(12, 25),
                          headers={"Range": f"bytes=0-{cap-1}", "Accept-Encoding": "identity"}) as resp:
            evidence.update(status=resp.status_code, content_range=resp.headers.get("Content-Range"))
            if resp.status_code != 206 or evidence["content_range"] != f"bytes 0-{cap-1}/{entry['size']}":
                raise ValueError("Unexpected byte range. Response body skipped.")
            raw = resp.raw.read(cap, decode_content=False)
            evidence["bytes_read"] = len(raw)
        with gzip.GzipFile(fileobj=BytesIO(raw)) as unpack:
            with tarfile.open(fileobj=unpack, mode="r|") as archive:
                for member in archive:
                    evidence["headers"].append(dict(name=member.name, bytes=member.size))
                    if member.isfile():
                        with archive.extractfile(member) as source:
                            data = source.read(min(member.size, 512 << 10))
                        if data.startswith(bytes.fromhex("1f8b")):
                            data = zlib.decompressobj(wbits=31).decompress(data, 1 << 20)
                        lines = data.decode("utf-8", errors="replace").splitlines()
                        evidence["first_file_geometry_lines"] = [line.strip() for line in lines
                            if re.match(r"\s*(VERSION|DESIGN|UNITS|DIEAREA|GCELLGRID|COMPONENTS|NETS)\b", line)][:35]
                        evidence["first_file_prefix_lines"] = lines[:12]
                        break
    except (requests.RequestException, OSError, EOFError, tarfile.TarError, ValueError, zlib.error) as exc:
        evidence["error"] = f"{type(exc).__name__}: {exc}"
    write_json(PROVENANCE / "bounded_nvdla_def.json", evidence)
    print(evidence, flush=True)


def footprint():
    entries = json.loads(TREE.read_text())
    stages = defaultdict(dict)
    for item in entries:
        name = Path(item["path"]).name
        stem = name.split("-part-", 1)[0].removesuffix(".tar.gz")
        if item["type"] == "file" and (".tar.gz" in name or "-part-" in name):
            stages[stem][name] = item["size"]
    families = defaultdict(lambda: defaultdict(lambda: dict(split_rows=0, published_rasters=0,
                                                              published_bytes=0, present_local_rasters=0)))
    revision, rasters = index_routing_release(RELEASE, "N14", "congestion")
    local_keys = {p.stem for p in (LOCAL / "congestion/feature").glob("*.npy")}
    local_keys.update(p.parent.name for p in (WORK.parent / "n14_verify/layouts").glob("*/input.npy"))
    for row in read_splits(Path("data/splits"), "N14"):
        st = families[row["split"]][row["base_design"]]
        sample = row["sample_id"]
        st["split_rows"] += 1
        st["present_local_rasters"] += sample in local_keys
        if sample in rasters:
            st["published_rasters"] += 1
            st["published_bytes"] += rasters[sample]["size"]
    write_json(WORK / "footprint.json", dict(archive_bytes_by_family={
        stem: {"bytes": sum(files.values()), "objects": files} for stem, files in stages.items()},
        congestion_release=revision, congestion_by_split=dict(families)))


if __name__ == "__main__":
    footprint()
    def_prefix()
