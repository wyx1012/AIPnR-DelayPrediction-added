"""Assemble the complete deduplicated N14 cohort from release-verified inputs."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time

from . import phase3a_data as archive
from . import phase3b_data as prior

ROOT = archive.ROOT / "phase3_full5080"
ALL = archive.ROOT / "phase3_all_n14_families"
COUNTS = {"zero-riscy": 1693, "RISCY": 1687, "RISCY-FPU": 1700}
HELD_OUT = {
    "val_manifest.csv": (prior.ROOT, 48),
    "val_all_families_manifest.csv": (ALL, 79),
    "test_manifest.csv": (prior.ROOT, 35),
    "test_all58_manifest.csv": (prior.ROOT, 58),
    "test_all_families_manifest.csv": (ALL, 105),
}


def stem(family):
    return family.lower().replace("-", "_")


def link(source, destination):
    if not destination.is_symlink() and not destination.exists():
        destination.symlink_to(source.absolute())
    if not destination.is_symlink() or not destination.samefile(source):
        raise ValueError(f"Unexpected link at {destination}")


def build_plan():
    previous = {row["sample_id"]: row for row in prior.csv_rows(prior.ROOT / "train_manifest.csv")}
    selected = {}
    coverage_hashes = {}
    for family, count in COUNTS.items():
        path = prior.ROOT / f"{stem(family)}_coverage.csv"
        rows = prior.csv_rows(path)
        for row in rows:
            flag = row["eligible"]
            if flag not in {"True", "False"}:
                raise ValueError(f"Invalid coverage boolean: {flag}")
            row["eligible"] = flag == "True"
        selected[family] = archive.select(rows, None)
        if len(selected[family]) != count:
            raise ValueError(f"Unexpected eligible training group count for {family}")
        coverage_hashes[family] = archive.sha256(path)

    train = [r for rows in selected.values() for r in rows]
    ids = {r["sample_id"] for r in train}
    groups = {r["base_layout_id"] for r in train}
    if len(ids) != 5080 or len(groups) != 5080 or len(previous) != 256 or not previous.keys() <= ids:
        raise ValueError("Training selection does not match the requested cohort")
    if any(r["sample_id"].rsplit("_fi_", 1)[0] != r["base_layout_id"] for r in train):
        raise ValueError("Training base layout IDs do not match filler-independent sample IDs")
    overlap = {}
    for name, (directory, count) in HELD_OUT.items():
        source = directory / name
        rows = prior.csv_rows(source)
        if len(rows) != count:
            raise ValueError(f"Unexpected held-out count for {source}: {len(rows)}")
        base_overlap = groups & {r["base_layout_id"] for r in rows}
        filler_overlap = groups & {r["sample_id"].rsplit("_fi_", 1)[0] for r in rows}
        sample_overlap = ids & {r["sample_id"] for r in rows}
        if base_overlap or filler_overlap or sample_overlap:
            raise ValueError(f"Train/held-out leakage in {name}")
        link(source, ROOT / name)
        overlap[name] = dict(rows=count, base_layout_overlap=0, filler_independent_overlap=0, sample_overlap=0)
    for split in ("val", "test"):
        import csv
        with Path(f"data/splits/n14_{split}.csv").open(newline="") as handle:
            official_ids = {Path(row[0]).stem for row in csv.reader(handle)}
        if groups & {name.rsplit("_fi_", 1)[0] for name in official_ids}:
            raise ValueError(f"Train/official-{split} filler overlap")
        overlap[f"official_{split}"] = dict(rows=len(official_ids), filler_independent_overlap=0)
    archive.write_json(ROOT / "cohort_plan.json", {
        "training": len(train), "families": COUNTS, "reused": len(previous),
        "new": len(train) - len(previous), "fillers": dict(Counter(r["filler_variant"] for r in train)),
        "coverage_sha256": coverage_hashes, "held_out": overlap})
    return selected, previous


def verify_part(task):
    path, obj = task
    before = path.stat()
    digest = archive.sha256(path)
    after = path.stat()
    identity = lambda st: (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
    if identity(before) != identity(after) or after.st_size != obj["bytes"] or digest != obj["sha256"]:
        raise ValueError(f"{path}: timing archive differs from the pinned LFS object")
    print(f"Verified archive {path.name}", flush=True)
    return path.name, {"bytes": after.st_size, "sha256": digest, "identity": identity(after)}


def extract(family, paths, selected):
    rows, files, elapsed = archive.scan_archives(paths, family, selected)
    inventory = (prior.PRIOR if family == "zero-riscy" else prior.ROOT) / f"{stem(family)}_archive_members.csv"
    canonical = [{**r, "bytes": int(r["bytes"])} for r in prior.csv_rows(inventory)]
    if rows != canonical:
        raise ValueError(f"{family}: archive inventory differs from the previously audited tar")
    if files.keys() != {(s, k) for s in selected for k in archive.COMPONENTS}:
        raise ValueError(f"{family}: extraction did not supply every selected component")
    return files, elapsed


def verify_raster(task):
    row, release, previous, existing_data = task
    sample = row["sample_id"]
    obj = release[row["congestion_input"]]
    if obj["lfs"]["sha256"] != row["congestion_input_sha256"] or obj["lfs"]["size"] != obj["size"]:
        raise ValueError(f"{sample}: coverage differs from pinned raster release")
    paths = [previous[sample]["routing_feature_path"]] if sample in previous else [
        row["local_congestion_input"], existing_data / "layouts" / sample / "input.npy"]
    local = next((str(Path(p).resolve()) for p in paths if p and Path(p).is_file()), "")
    return archive.raster({**row, "local_congestion_input": local}, release)


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    selected, previous = build_plan()
    release = prior.release_files()
    index = prior.staged_objects()
    parts = {family: sorted(archive.ARCHIVES.glob(f"{family}-part-*")) for family in COUNTS}
    for family, paths in parts.items():
        expected = {name for name in index if name.startswith(f"{family}-part-")}
        if {p.name for p in paths} != expected or not expected:
            raise ValueError(f"{family}: missing or unexpected timing archive parts")
    existing_data = archive.DATA
    archive.DATA = ROOT
    selected_ids = {f: {r["sample_id"] for r in rows} - previous.keys() for f, rows in selected.items()}
    started = time.monotonic()
    with ThreadPoolExecutor(3) as extraction, ThreadPoolExecutor(4) as hashing, ThreadPoolExecutor(20) as downloads:
        hashes = [hashing.submit(verify_part, (path, index[path.name]))
                  for paths in parts.values() for path in paths]
        jobs = {f: extraction.submit(extract, f, paths, selected_ids[f]) for f, paths in parts.items()}
        rasters = {r["sample_id"]: downloads.submit(verify_raster, (r, release, previous, existing_data))
                   for rows in selected.values() for r in rows}
        manifest, transferred, reused_rasters, timing_bytes, seconds = [], 0, 0, 0, {}
        checks = dict(job.result() for job in hashes)
        for index_in_cohort, (family, rows) in enumerate(selected.items(), 1):
            files, seconds[family] = jobs[family].result()
            timing_bytes += sum(size for size, _ in files.values())
            family_manifest = []
            for idx, row in enumerate(rows, 1):
                sample = row["sample_id"]
                path, fetched, size = rasters[sample].result()
                transferred += fetched
                reused_rasters += not fetched
                if sample in previous:
                    result = previous[sample]
                    if (result["base_layout_id"], result["routing_feature_release_sha256"],
                            result["routing_feature_path"]) != (row["base_layout_id"], row["congestion_input_sha256"], path):
                        raise ValueError(f"{sample}: previous manifest differs from verified release")
                else:
                    result = prior.make_row(row, path, size, files)
                family_manifest.append(result)
                if idx % 250 == 0:
                    print(f"Verified {family} manifest rows: {idx}/{len(rows)}", flush=True)
            manifest.extend(family_manifest)
            archive.write_csv(ROOT / f"{stem(family)}_train_manifest.csv", family_manifest)
            print(f"Completed family {index_in_cohort}/{len(selected)}: {family}", flush=True)
    archive.write_csv(ROOT / "train_manifest.csv", manifest)
    archive.write_json(ROOT / "assembly.json", {
        **prior.read_json(ROOT / "cohort_plan.json"),
        "archive_objects": checks, "gzip_and_tar_eof_verified": True,
        "extraction_seconds": seconds, "new_timing_bytes": timing_bytes,
        "raster_revision": archive.RASTER_REV, "raster_index_sha256": archive.sha256(archive.INDEX),
        "raster_endpoint": archive.ENDPOINT, "raster_transport_bytes_this_run": transferred,
        "rasters_present_before_transfer_this_run": reused_rasters,
        "manifest_sha256": archive.sha256(ROOT / "train_manifest.csv"),
        "assembly_seconds": time.monotonic() - started})


if __name__ == "__main__":
    main()
