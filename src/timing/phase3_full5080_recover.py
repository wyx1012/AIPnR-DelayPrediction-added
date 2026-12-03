"""Resume an interrupted raster transfer using already verified local extraction."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import re
import subprocess
from tempfile import NamedTemporaryFile
import time

from .phase3_full5080_data import ROOT, archive, build_plan, prior, stem
from .phase3_full5080_data import verify_raster


def raster_retry(row, release, previous, old_data):
    sample = row["sample_id"]
    destination = ROOT / "layouts" / sample / "input.npy"
    local = [destination, old_data / "layouts" / sample / "input.npy"]
    if row["local_congestion_input"]:
        local.append(Path(row["local_congestion_input"]))
    if sample in previous or any(p.is_file() for p in local):
        return verify_raster((row, release, previous, old_data))
    obj = release[row["congestion_input"]]
    if obj["lfs"]["sha256"] != row["congestion_input_sha256"] or obj["size"] != obj["lfs"]["size"]:
        raise ValueError(f"{sample}: pinned raster identity mismatch")
    destination.parent.mkdir(parents=True, exist_ok=True)
    url = (f"{archive.ENDPOINT}/datasets/kiranthorat/CLDRoute-dataset/resolve/"
           f"{archive.RASTER_REV}/{row['congestion_input']}?download=true")
    with NamedTemporaryFile(dir=destination.parent, suffix=".retrying", delete=False) as handle:
        temp = Path(handle.name)
    try:
        if destination.is_file():
            return verify_raster((row, release, previous, old_data))
        subprocess.run(["curl", "-fLsS", "--http1.1", "--retry", "6", "--retry-all-errors",
                        "--connect-timeout", "12", "--max-time", "50", "-o", str(temp), url], check=True)
        if temp.stat().st_size != obj["size"] or archive.sha256(temp) != obj["lfs"]["sha256"]:
            raise ValueError(f"{sample}: retried raster failed LFS validation")
        try:
            os.link(temp, destination)
        except FileExistsError:
            return verify_raster((row, release, previous, old_data))
        print(f"Recovered raster {sample}", flush=True)
        return str(destination.resolve()), obj["size"], obj["size"]
    finally:
        temp.unlink(missing_ok=True)


def extract_provenance(selected, previous):
    # The original extractor hashes and publishes outputs atomically. Its EOF
    # log is emitted after all selected components and gzip CRC are checked.
    log = (ROOT / "assembly.log").read_text()
    extraction_seconds, tasks = {}, []
    for family, rows in selected.items():
        new = {row["sample_id"] for row in rows} - previous.keys()
        match = re.search(rf"^{family}: (\d+) members, extracted (\d+), verified EOF in ([\d.]+)s$", log, re.M)
        canonical = (prior.PRIOR if family == "zero-riscy" else prior.ROOT) / f"{stem(family)}_archive_members.csv"
        inventory = prior.csv_rows(canonical)
        if (match is None or int(match[1]) != len(inventory) or
                int(match[2]) != len(new) * len(archive.COMPONENTS)):
            raise ValueError(f"{family}: original extraction has no verifiable completion record")
        extraction_seconds[family] = float(match[3])
        entries = [(r["sample_id"], r["component"], int(r["bytes"])) for r in inventory if r["sample_id"] in new]
        if {(s, k) for s, k, _ in entries} != {(s, k) for s in new for k in archive.COMPONENTS}:
            raise ValueError(f"{family}: canonical archive members do not cover staged inputs")
        tasks.extend(entries)
    return extraction_seconds, tasks


def rehash(task):
    sample, kind, size = task
    path = archive.destination(sample, kind)
    if path.stat().st_size != size:
        raise ValueError(f"{path}: wrong size for successfully extracted archive member")
    return (sample, kind), (size, archive.sha256(path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefetch", action="store_true",
                        help="Recover missing rasters in reverse order while the main transfer is running")
    args = parser.parse_args()
    if not args.prefetch and (ROOT / "assembly.exit").is_file() and (ROOT / "assembly.exit").read_text().strip() == "0":
        raise ValueError("Original assembly already completed")
    selected, previous = build_plan()
    release = prior.release_files()
    old_data = archive.DATA
    archive.DATA = ROOT
    started = time.monotonic()
    if args.prefetch:
        rows = [r for r in reversed(selected["RISCY-FPU"]) if r["sample_id"] not in previous and
                not (ROOT / "layouts" / r["sample_id"] / "input.npy").is_file()]
        with ThreadPoolExecutor(8) as pool:
            jobs = [pool.submit(raster_retry, r, release, previous, old_data) for r in rows]
            total = failures = 0
            for job in jobs:
                try:
                    total += job.result()[1]
                except (subprocess.CalledProcessError, ValueError) as error:
                    failures += 1
                    print(f"Raster prefetch transfer failed: {error}", flush=True)
        archive.write_json(ROOT / "raster_prefetch.json", {"bytes": total, "failed_transfers": failures,
                                                          "seconds": time.monotonic() - started})
        return
    extraction_seconds, tasks = extract_provenance(selected, previous)
    objects = prior.staged_objects()
    archive_paths = [p for family in selected for p in sorted(archive.ARCHIVES.glob(f"{family}-part-*"))]
    if any(f"Verified archive {p.name}\n" not in (ROOT / "assembly.log").read_text() for p in archive_paths):
        raise ValueError("Original timing archive SHA check did not complete")
    prior_identities = prior.read_json(prior.ROOT / "archive_sha256_audit.json")["archive_objects"]
    checks = {}
    for path in archive_paths:
        st = path.stat()
        identity = [st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns]
        known = prior_identities.get(path.name)
        if st.st_size != objects[path.name]["bytes"] or (known and identity != known["identity"]):
            raise ValueError(f"{path}: timing archive changed after successful verification")
        checks[path.name] = {"bytes": st.st_size, "sha256": objects[path.name]["sha256"],
                             "identity": identity, "sha256_verified_by_initial_stage1_attempt": True}
    family_manifests = [ROOT / f"{stem(family)}_train_manifest.csv" for family in selected]
    published = {r["sample_id"]: r for path in family_manifests if path.is_file()
                 for r in prior.csv_rows(path)}
    with ThreadPoolExecutor(12) as extracted_pool, ThreadPoolExecutor(12) as raster_pool:
        extracted = extracted_pool.map(rehash, (task for task in tasks if task[0] not in published))
        raster_rows = [row for rows in selected.values() for row in rows]
        rasters = [raster_pool.submit(raster_retry, row, release, previous, old_data) for row in raster_rows]
        files = dict(extracted)
        manifest, recovered = [], 0
        for family, rows in selected.items():
            family_manifest = []
            for row in rows:
                sample = row["sample_id"]
                destination, fetched, size = rasters[len(manifest) + len(family_manifest)].result()
                recovered += fetched
                result = published.get(sample, previous.get(sample))
                if result is not None:
                    if destination != result["routing_feature_path"] or row["congestion_input_sha256"] != result["routing_feature_release_sha256"]:
                        raise ValueError(f"{sample}: previous manifest differs from verified release")
                else:
                    result = prior.make_row(row, destination, size, files)
                family_manifest.append(result)
            path = ROOT / f"{stem(family)}_train_manifest.csv"
            if path.is_file():
                if [{k: str(v) for k,v in r.items()} for r in family_manifest] != prior.csv_rows(path):
                    raise ValueError(f"{family}: recovered cohort differs from published manifest")
            else:
                archive.write_csv(path, family_manifest)
            manifest.extend(family_manifest)
    archive.write_csv(ROOT / "train_manifest.csv", manifest)
    archive.write_json(ROOT / "assembly.json", {
        **prior.read_json(ROOT / "cohort_plan.json"), "archive_objects": checks,
        "gzip_and_tar_eof_verified": True, "extraction_seconds": extraction_seconds,
        "new_timing_bytes": sum(size for _, _, size in tasks),
        "raster_revision": archive.RASTER_REV, "raster_index_sha256": archive.sha256(archive.INDEX),
        "raster_endpoint": archive.ENDPOINT, "raster_transport_bytes_this_run": recovered,
        "raster_retry_recovery": True, "recovery_seconds": time.monotonic() - started,
        "manifest_sha256": archive.sha256(ROOT / "train_manifest.csv")})
    (ROOT / "assembly.exit").write_text("0\n")


if __name__ == "__main__":
    main()
