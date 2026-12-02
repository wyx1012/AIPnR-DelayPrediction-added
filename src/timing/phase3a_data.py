"""Audit pinned N14 archives and assemble the three Phase 3A cohorts."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import tarfile
import time

from .phase3a_download import ARCHIVES, ENDPOINT, OBJECTS, REV, ROOT, RUN

DATA = ROOT / "n14_data"
PRIOR = ROOT / "n14_verify"
RASTERS = Path("reproduction/test_eval/data/CircuitNet-N14/training_set_expanded/congestion/feature")
INDEX = Path("reproduction/gpu03-2026-12-01/dataset-repo.json")
RASTER_REV = "baf74afb63b8a0e82d378bf859be6ddab0bac596"
FAMILIES = {"train": "zero-riscy", "val": "Vortex-small", "test": "nvdla-small"}
STAGES = ("place", "cts", "route")
COMPONENTS = ["pin_positions", *(f"{s}_{c}" for s in STAGES for c in ("nodes", "net_edges"))]
AXES = ("freq", "mp", "fpu", "fpa", "p")
CONFIG = re.compile(r"_freq_(\d+)_mp_(\d+)_fpu_(\d+)_fpa_([\d.]+)_p_(\d+)_fi_(ar|ap)$")


def sha256(path):
    checksum = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 2**20), b""):
            checksum.update(block)
    return checksum.hexdigest()


def write_csv(path, records):
    temp = path.with_suffix(".writing")
    with temp.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    temp.replace(path)


def write_json(path, value):
    temp = path.with_suffix(".writing")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temp.replace(path)


def component(name, family):
    pieces = PurePosixPath(name).parts
    if not pieces or pieces[0] != family or any(x == ".." for x in pieces):
        raise ValueError(f"Unexpected archive member: {name}")
    if pieces[-1].endswith(".npz"):
        sample = PurePosixPath(pieces[-1]).stem
        if not sample.startswith(family + "_") or CONFIG.search(sample) is None:
            raise ValueError(f"Unexpected sample ID: {name}")
        kind = "_".join(pieces[1:-1])
        if kind not in COMPONENTS:
            raise ValueError(f"Unexpected timing component: {name}")
        return sample, kind
    return "", ""


def destination(sample, kind):
    path = DATA / "layouts" / sample
    if kind == "pin_positions":
        return path / "pin_positions.npz"
    stage, part = kind.split("_", 1)
    return path / stage / (part + ".npz")


def scan_archives(paths, family, selected):
    """Read both logical tar terminators, all padding, and the gzip CRC trailer."""
    started = time.monotonic()
    rows, observed, extracted = [], set(), {}
    reader = subprocess.Popen(["cat", *map(str, paths)], stdout=subprocess.PIPE)
    gzip = subprocess.Popen(["pigz", "-dc", "-p", "3"], stdin=reader.stdout, stdout=subprocess.PIPE)
    reader.stdout.close()
    try:
        with tarfile.open(fileobj=gzip.stdout, mode="r|", bufsize=1024 * 1024) as archive:
            for item in archive:
                sample, kind = component(item.name, family)
                if item.name in observed or (item.isfile() != bool(kind)) or not (item.isdir() or item.isfile()):
                    raise ValueError(f"Unsupported or duplicate member {item.name}")
                observed.add(item.name)
                rows.append({"member": item.name, "type": "file" if item.isfile() else "dir",
                             "bytes": item.size, "sample_id": sample, "component": kind})
                if sample in selected:
                    output = destination(sample, kind)
                    output.parent.mkdir(parents=True, exist_ok=True)
                    temp = output.with_suffix(".extracting")
                    checksum = hashlib.sha256()
                    with archive.extractfile(item) as source, temp.open("wb") as target:
                        for data in iter(lambda: source.read(1024 * 1024), b""):
                            checksum.update(data)
                            target.write(data)
                    if temp.stat().st_size != item.size:
                        raise ValueError(f"Truncated member {item.name}")
                    temp.replace(output)
                    extracted[sample, kind] = (item.size, checksum.hexdigest())
            padding = 0
            for block in iter(lambda: archive.fileobj.read(1024 * 1024), b""):
                if block.strip(b"\0"):
                    raise ValueError(f"{family}: nonzero data after tar EOF")
                padding += len(block)
            if padding < 512 or padding % 512:
                raise ValueError(f"{family}: absent second tar terminator or malformed padding")
    finally:
        gzip.stdout.close()
        status = gzip.wait(), reader.wait()
    if status != (0, 0):
        raise RuntimeError(f"{family}: pigz/cat validation failed with {status}")
    print(f"{family}: {len(rows)} members, extracted {len(extracted)}, verified EOF in "
          f"{time.monotonic() - started:.1f}s", flush=True)
    return rows, extracted, time.monotonic() - started


def index_members(rows, family):
    result = defaultdict(dict)
    for row in rows:
        name = row["member"]
        sample, kind = component(name, family)
        if sample:
            if kind in result[sample]:
                raise ValueError(f"Duplicate {sample}/{kind}")
            result[sample][kind] = name
    return result


def build_coverage(split, family, members, release):
    with Path(f"data/splits/n14_{split}.csv").open() as handle:
        split_ids = {Path(a).stem: (i, a, b) for i, (a, b) in enumerate(csv.reader(handle), 1)
                     if Path(a).stem.startswith(family + "_")}
    rows = []
    for sample in sorted(members.keys() | split_ids.keys()):
        number, source_input, source_label = split_ids.get(sample, (None, "", ""))
        grouped = sample.rsplit("_fi_", 1)
        values = CONFIG.search(sample).groups()
        files = members.get(sample, {})
        row = {"sample_id": sample, "base_layout_id": grouped[0], "base_design": family,
               "split": split, "split_row": number, "split_input": source_input, "split_label": source_label,
               "archive_present": bool(files), "filler_variant": "fi_" + grouped[1],
               **dict(zip(AXES, values[:5])), **{c: files.get(c, "") for c in COMPONENTS}}
        for stage in STAGES:
            row[f"{stage}_complete"] = all(c in files for c in ("pin_positions", f"{stage}_nodes", f"{stage}_net_edges"))
        row["all_stages_complete"] = all(c in files for c in COMPONENTS)
        for kind, store in (("congestion_input", "congestion/feature"), ("congestion_label", "congestion/label"),
                            ("drc_input", "DRC/feature"), ("drc_label", "DRC/label")):
            path = f"n14/{store}/{sample}.npy"
            obj = release.get(path)
            row[kind] = path if obj else ""
            row[kind + "_sha256"] = obj["lfs"]["sha256"] if obj else ""
        local = (RASTERS / f"{sample}.npy") if split == "test" else PRIOR / "layouts" / sample / "input.npy"
        row["local_congestion_input"] = str(local.resolve()) if local.is_file() else ""
        row["eligible"] = bool(number and row["all_stages_complete"] and row["congestion_input"]
                               and (split != "test" or row["local_congestion_input"]))
        rows.append(row)
    return rows


def seeded_order(sample):
    return hashlib.sha256(("42:" + sample).encode()).digest()


def select(rows, limit):
    groups = {}
    for row in sorted(rows, key=lambda row: (row["filler_variant"] != "fi_ar", row["sample_id"])):
        if row["eligible"]:
            groups.setdefault(row["base_layout_id"], row)
    candidates = list(groups.values())
    if limit and len(candidates) < limit:
        raise ValueError(f"Only {len(candidates)} eligible groups for requested {limit}")
    if not limit:
        return sorted(candidates, key=lambda row: row["sample_id"])
    # Deterministic marginal stratification. At each pick minimize the next
    # increase in squared deviations from the cohort's proportional marginals.
    population = Counter((axis, row[axis]) for row in candidates for axis in AXES)
    order = sorted(candidates, key=lambda row: seeded_order(row["base_layout_id"]))
    taken = Counter()
    chosen = []
    for n in range(1, limit + 1):
        def cost(row):
            return sum((taken[axis, row[axis]] + .5 - n * population[axis, row[axis]] / len(candidates))
                       / population[axis, row[axis]] for axis in AXES)
        row = min(order, key=cost)
        order.remove(row)
        taken.update((axis, row[axis]) for axis in AXES)
        chosen.append(row)
    return sorted(chosen, key=lambda row: row["sample_id"])


def raster(row, release):
    sample = row["sample_id"]
    entry = release[row["congestion_input"]]
    source = row["local_congestion_input"]
    output = Path(source) if source else (DATA / "layouts" / sample / "input.npy").resolve()
    fetched = 0
    if not source and not output.is_file():
        output.parent.mkdir(parents=True, exist_ok=True)
        temp = output.with_suffix(".downloading")
        url = f"{ENDPOINT}/datasets/kiranthorat/CLDRoute-dataset/resolve/{RASTER_REV}/{row['congestion_input']}"
        subprocess.run(["curl", "-fLsS", "--retry", "4", "--connect-timeout", "15",
                        "--max-time", "120", "-o", str(temp), url + "?download=true"], check=True)
        if temp.stat().st_size != entry["size"] or sha256(temp) != entry["lfs"]["sha256"]:
            raise ValueError(f"{sample}: downloaded congestion raster failed release validation")
        temp.replace(output)
        fetched = entry["size"]
    if output.stat().st_size != entry["size"] or sha256(output) != entry["lfs"]["sha256"]:
        raise ValueError(f"{sample}: existing congestion raster failed release validation")
    return str(output), fetched, entry["size"]


def metrics(rows):
    return {**{key: sum(bool(r[key]) for r in rows) for key in (
        "archive_present", "split_row", *COMPONENTS, *(s + "_complete" for s in STAGES),
        "all_stages_complete", "congestion_input", "congestion_label", "drc_input", "drc_label",
        "local_congestion_input", "eligible")},
        "total_ids": len(rows),
        "congestion_and_drc_inputs": sum(bool(r["congestion_input"] and r["drc_input"]) for r in rows),
        "complete_with_congestion_input": sum(bool(r["all_stages_complete"] and r["congestion_input"]) for r in rows),
        "complete_with_local_input": sum(bool(r["all_stages_complete"] and r["local_congestion_input"]) for r in rows),
        "place_route_with_local_input": sum(bool(r["place_complete"] and r["route_complete"] and r["local_congestion_input"]) for r in rows),
        "eligible_groups": len({r["base_layout_id"] for r in rows if r["eligible"]})}


def assemble(split, release, timing_index):
    family = FAMILIES[split]
    started = time.monotonic()
    if split == "train":
        paths = [ARCHIVES / name for name in OBJECTS]
        transfer = json.loads((RUN / "timing_download.json").read_text())
        for path in paths:
            if path.stat().st_size != transfer["objects"][path.name]["bytes"]:
                raise ValueError(f"Archive differs from verified transfer: {path}")
        rows, _, audit_wall = scan_archives(paths, family, set())
        objects = transfer["objects"]
    else:
        filename = family + ".tar.gz"
        paths = [PRIOR / filename]
        checksum = timing_index[filename]["lfs"]["oid"]
        size = timing_index[filename]["size"]
        if paths[0].stat().st_size != size or sha256(paths[0]) != checksum:
            raise ValueError(f"Existing pinned archive differs: {paths[0]}")
        with (PRIOR / (filename + "_members.csv")).open() as handle:
            rows = list(csv.DictReader(handle))
        audit_wall = 0
        objects = {filename: {"bytes": size, "sha256": checksum, "local_path": str(paths[0])}}
    members = index_members(rows, family)
    coverage = build_coverage(split, family, members, release)
    cohort = select(coverage, 96 if split == "train" else None)
    eligible_base = {r["base_layout_id"] for r in coverage if r["eligible"]}
    chosen = {row["sample_id"] for row in cohort}
    for row in coverage:
        row["selected"] = row["sample_id"] in chosen
        row["selection_status"] = ("selected" if row["selected"] else
                                   "other_eligible_variant_or_unsampled_group" if row["eligible"] else
                                   "no_eligible_variant" if row["base_layout_id"] not in eligible_base else
                                   "variant_ineligible")
    write_csv(RUN / f"{family.replace('-', '_')}_coverage.csv", coverage)
    summary = {
        "family": family, "split": split, "archive_objects": objects, "audit_wall_seconds": audit_wall,
        "overall": metrics(coverage),
        "archive_ids_only": metrics([r for r in coverage if r["archive_present"]]),
        "split_joined": metrics([r for r in coverage if r["split_row"] and r["archive_present"]]),
        "by_filler": {variant: metrics([r for r in coverage if r["filler_variant"] == variant])
                      for variant in ("fi_ap", "fi_ar")},
        "selected": len(cohort), "selected_fillers": dict(Counter(r["filler_variant"] for r in cohort)),
        "sampling": "seed 42, proportional marginal stratification over all five axes" if split == "train" else "all eligible groups",
        "eligible_group_marginals": {axis: dict(Counter(r[axis] for r in select(coverage, None))) for axis in AXES},
        "selected_marginals": {axis: dict(Counter(r[axis] for r in cohort)) for axis in AXES},
        "members": len(rows), "npz_members": sum(len(x) for x in members.values()),
    }
    if split == "train":
        write_csv(RUN / "zero_riscy_archive_members.csv", rows)
        summary["gzip_and_tar_eof_verified"] = True
        write_json(RUN / "zero_riscy_archive_summary.json", summary)
    print(f"{family}: {summary['overall']['eligible_groups']} eligible groups, {len(cohort)} selected", flush=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        pending = [pool.submit(raster, row, release) for row in cohort]
        scanned, extracted, extract_wall = scan_archives(paths, family, chosen)
        rasters = [job.result() for job in pending]
    if index_members(scanned, family) != members or len(extracted) != len(cohort) * len(COMPONENTS):
        raise ValueError(f"{family}: archive members differed from inventory")
    manifest = []
    for row, (path, fetched, file_size) in zip(cohort, rasters):
        sample = row["sample_id"]
        result = {"sample_id": sample, "base_design": family, "base_layout_id": row["base_layout_id"],
                  "node": "N14", "split": split, "split_row": row["split_row"],
                  "feature_stage": "post_route_graph_shared_pin_positions", "label_stage": "post_route",
                  "raster_feature_stage": "released_n14_placements_plus_GR_and_eGR",
                  "source_revision": REV, "routing_source_revision": RASTER_REV, "timing_status": "complete",
                  "routing_feature_path": path, "routing_feature_bytes": file_size,
                  "routing_feature_release_sha256": row["congestion_input_sha256"],
                  "routing_feature_published_path": row["congestion_input"],
                  "context_grid": "observed_physical_xy"}
        for kind in COMPONENTS:
            size, checksum = extracted[sample, kind]
            result[f"timing_{kind}_path"] = str(destination(sample, kind).resolve())
            result[f"timing_{kind}_sha256"] = checksum
            result[f"timing_{kind}_bytes"] = size
        for part in ("nodes", "net_edges"):
            result[f"timing_{part}_path"] = result[f"timing_route_{part}_path"]
        manifest.append(result)
    write_csv(RUN / f"{split}_manifest.csv", manifest)
    summary.update(gzip_and_tar_eof_verified=True, extraction_wall_seconds=extract_wall,
                   extracted_timing_bytes=sum(size for size, _ in extracted.values()),
                   selected_raster_bytes=sum(s for _, _, s in rasters),
                   newly_transferred_raster_bytes=sum(f for _, f, _ in rasters),
                   raster_sha256_verified=len(rasters), assembly_wall_seconds=time.monotonic() - started)
    write_json(RUN / f"{family.replace('-', '_')}_archive_summary.json", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("splits", nargs="+", choices=tuple(FAMILIES))
    args = parser.parse_args()
    RUN.mkdir(parents=True, exist_ok=True)
    index = json.loads(INDEX.read_text())
    if index["sha"] != RASTER_REV:
        raise ValueError("CLDRoute release index differs from the approved commit")
    release = {r["rfilename"]: r for r in index["siblings"] if "lfs" in r}
    timing_index = {Path(r["path"]).name: r for r in json.loads((PRIOR / "timing_features_tree.json").read_text())}
    with ThreadPoolExecutor(max_workers=len(args.splits)) as pool:
        for future in [pool.submit(assemble, split, release, timing_index) for split in args.splits]:
            future.result()
    paths = [RUN / f"{family.replace('-', '_')}_coverage.csv" for family in FAMILIES.values()]
    if all(path.is_file() for path in paths):
        coverage = []
        for path in paths:
            with path.open() as handle:
                coverage.extend(csv.DictReader(handle))
        write_csv(RUN / "cohort_coverage.csv", coverage)


if __name__ == "__main__":
    main()
