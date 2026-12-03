"""Audit published NPZ containers and try coherent filler fallback."""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import BadZipFile, ZipFile
import argparse
import json

from .phase3_full5080_data import COUNTS, ROOT, archive, prior, stem
from .phase3_full5080_recover import raster_retry


def inspect(path):
    try:
        with ZipFile(path) as data:
            members = data.infolist()
            if not members or any(not x.filename.endswith(".npy") or not x.file_size for x in members):
                return "missing required NPY payload"
    except BadZipFile as error:
        return str(error)
    return None


def invalid_rows(rows):
    def audit(row):
        failed = {}
        for kind in archive.COMPONENTS:
            path = Path(row[f"timing_{kind}_path"])
            error = inspect(path)
            if error:
                checksum = archive.sha256(path)
                if checksum != row[f"timing_{kind}_sha256"]:
                    raise ValueError(f"{path}: extracted member changed since archive verification")
                failed[kind] = {"archive_bytes": path.stat().st_size, "sha256": checksum, "error": error,
                                "path": str(path)}
        return row["sample_id"], failed
    with ThreadPoolExecutor(16) as pool:
        return {sample: failed for sample, failed in pool.map(audit, rows) if failed}


def alternate(rows, bad, family):
    candidates = defaultdict(list)
    for row in prior.csv_rows(prior.ROOT / f"{stem(family)}_coverage.csv"):
        if row["eligible"] == "True":
            candidates[row["base_layout_id"]].append(row)
    results = {}
    for row in rows:
        if row["sample_id"] not in bad:
            continue
        chosen = [r for r in candidates[row["base_layout_id"]] if r["sample_id"] != row["sample_id"]]
        results[row["sample_id"]] = chosen[0] if chosen else None
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", choices=COUNTS)
    args = parser.parse_args()
    family = args.family
    original = ROOT / f"{stem(family)}_train_manifest.csv"
    rows = prior.csv_rows(original)
    bad = invalid_rows(rows)
    archive.write_json(ROOT / f"{stem(family)}_published_npz_audit.json", {
        "family": family, "selected_layouts": len(rows), "invalid": bad})
    print(f"{family}: {len(bad)} selected variants with malformed NPZ members", flush=True)
    old_data = archive.DATA
    archive.DATA = ROOT
    alternatives = alternate(rows, bad, family)
    retry_ids = {r["sample_id"] for r in alternatives.values() if r}
    release = prior.release_files()
    replacements, invalid_alternates = {}, {}
    if retry_ids:
        with ThreadPoolExecutor(10) as pool:
            raster_jobs = {
                r["sample_id"]: pool.submit(raster_retry, r, release, {}, old_data)
                for r in alternatives.values() if r
            }
            parts = sorted(archive.ARCHIVES.glob(f"{family}-part-*"))
            _, files, elapsed = archive.scan_archives(parts, family, retry_ids)
            if set(files) != {(s, k) for s in retry_ids for k in archive.COMPONENTS}:
                raise ValueError("Fallback extraction did not find every expected archive component")
            for sample, row in alternatives.items():
                if row:
                    path, _, size = raster_jobs[row["sample_id"]].result()
                    record = prior.make_row(row, path, size, files)
                    alternate_bad = invalid_rows([record])
                    if alternate_bad:
                        invalid_alternates[sample] = alternate_bad
                    else:
                        replacements[sample] = record
    usable = [replacements.get(r["sample_id"], r) for r in rows
              if r["sample_id"] not in bad or r["sample_id"] in replacements]
    invalid = [r for r in rows if r["sample_id"] in bad and r["sample_id"] not in replacements]
    archive.write_csv(ROOT / f"{stem(family)}_verified_train_manifest.csv", usable)
    archive.write_json(ROOT / f"{stem(family)}_source_validation.json", {
        "family": family, "coverage_selected": len(rows), "verified_layouts": len(usable),
        "published_npz_failures": bad, "fallbacks": {k: v["sample_id"] for k,v in replacements.items()},
        "unusable_base_layouts": [r["base_layout_id"] for r in invalid],
        "unusable_selected_variants": [r["sample_id"] for r in invalid],
        "invalid_alternates": invalid_alternates})
    print(f"{family}: {len(usable)}/{len(rows)} valid, {len(replacements)} coherent filler fallbacks", flush=True)


if __name__ == "__main__":
    main()
