"""Publish the audited training manifest with explicit unusable-source rows."""

from collections import Counter
from pathlib import Path
import time

from .phase3_full5080_data import COUNTS, ROOT, archive, prior, stem


def finalize():
    planned_path = ROOT / "train_coverage_selected_manifest.csv"
    current_path = ROOT / "train_manifest.csv"
    if not planned_path.is_file():
        planned_path.write_bytes(current_path.read_bytes())
    original = prior.csv_rows(planned_path)
    if len(original) != 5080 or Counter(row["base_design"] for row in original) != COUNTS:
        raise ValueError("Full coverage manifest differs from the audited cohort")
    paths = [ROOT / f"{stem(family)}_source_validation.json" for family in COUNTS]
    reports = {family: prior.read_json(path) for family, path in zip(COUNTS, paths)}
    valid_rows = {row["base_layout_id"]: row for f in COUNTS
                  for row in prior.csv_rows(ROOT / f"{stem(f)}_verified_train_manifest.csv")}
    invalid = {r for report in reports.values() for r in report["unusable_base_layouts"]}
    if {r["base_layout_id"] for r in original} != set(valid_rows) | invalid or set(valid_rows) & invalid:
        raise ValueError("Source audit does not account for every planned training group")
    final = []
    for row in original:
        group = row["base_layout_id"]
        if group in invalid:
            final.append({**row, "timing_status": "archive_invalid"})
        else:
            final.append(valid_rows[group])
    by_group = {row["base_layout_id"]: row for row in final}
    for report in reports.values():
        for sample, replacement in report["fallbacks"].items():
            row = by_group[sample.rsplit("_fi_", 1)[0]]
            if row["sample_id"] != replacement or row["split"] != "train" or row["timing_status"] != "complete":
                raise ValueError(f"Inconsistent fallback for {sample}")
    archive.write_csv(ROOT / "train_verified_manifest.csv", list(valid_rows.values()))
    archive.write_csv(current_path, final)
    archive.write_json(ROOT / "source_validation.json", {
        "planned_train_layouts": len(original), "usable_train_layouts": len(valid_rows),
        "usable_by_family": dict(Counter(r["base_design"] for r in valid_rows.values())),
        "invalid_train_groups": sorted(invalid),
        "substituted_fillers": sum(len(r["fallbacks"]) for r in reports.values()),
        "families": reports, "coverage_manifest_sha256": archive.sha256(planned_path),
        "train_manifest_sha256": archive.sha256(current_path),
        "verified_train_manifest_sha256": archive.sha256(ROOT / "train_verified_manifest.csv"),
    })
    print(f"Verified {len(valid_rows)}/{len(original)} training layouts", flush=True)


def main():
    while not all((ROOT / f"{stem(family)}_source_validation.json").is_file() for family in COUNTS):
        if (ROOT / "assembly.exit").is_file() and (ROOT / "assembly.exit").read_text().strip() != "0":
            raise RuntimeError("Timing/raster assembly did not recover")
        time.sleep(5)
    finalize()


if __name__ == "__main__":
    main()
