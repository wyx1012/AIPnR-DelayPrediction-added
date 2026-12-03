"""Verify archives, join exact layout names, and assemble the Item 2 cohorts."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import subprocess
import time

from . import phase3a_data as phase3a
from .phase3b_data import ROOT as PHASE3B, csv_rows, make_row, release_files

ROOT = phase3a.ROOT / "phase3_all_n14_families"
CACHE = ROOT / "cache"
AUDIT = phase3a.ROOT / "phase1_proto/n14_coverage_audit.json"
NEW = {"Vortex-large": "val", "nvdla-large": "test", "openc910-1": "test"}
LEGACY = {"Vortex-small": ("val", 48), "nvdla-small": ("test", 35)}
MANIFESTS = tuple(ROOT / f"{split}_all_families_manifest.csv" for split in ("val", "test"))
TRAINING_MANIFESTS = tuple(PHASE3B / f"{split}_manifest.csv" for split in ("train", "val", "test"))
LAYOUT_CACHE, CONDITIONER_CACHE, GEN_CACHE = (CACHE / name for name in ("layouts", "conditioner", "gen_cong"))


def read_json(path):
    return json.loads(path.read_text())


def manifest_path(family):
    return ROOT / f"{family}_manifest.csv"


def write_json(path, record):
    phase3a.write_json(path, record)


def confirm_file(path, size, checksum):
    if not path.is_file() or path.stat().st_size != int(size) or phase3a.sha256(path) != checksum:
        raise ValueError(f"Pinned file integrity mismatch: {path}")


def raster(row, release, previous):
    sample = row["sample_id"]
    entry = release[row["congestion_input"]]
    size, checksum = entry["size"], entry["lfs"]["sha256"]
    candidates = [
        phase3a.RASTERS / f"{sample}.npy",
        Path(previous["routing_feature_path"]) if previous else phase3a.destination(sample, "pin_positions").with_name("input.npy"),
        phase3a.PRIOR / "layouts" / sample / "input.npy",
        ROOT / "rasters" / f"{sample}.npy",
    ]
    mismatches = []
    for path in dict.fromkeys(candidates):
        if not path.is_file():
            continue
        if path.stat().st_size == size and phase3a.sha256(path) == checksum:
            origin = "stage1_existing" if path == candidates[-1] else "verified_local"
            return str(path.resolve()), size, origin, mismatches
        mismatches.append(str(path))
    output = candidates[-1]
    output.parent.mkdir(exist_ok=True)
    temporary = output.with_suffix(".downloading")
    url = (f"{phase3a.ENDPOINT}/datasets/kiranthorat/CLDRoute-dataset/resolve/"
           f"{phase3a.RASTER_REV}/{row['congestion_input']}?download=true")
    subprocess.run(["curl", "-fLsS", "--retry", "4", "--retry-all-errors",
                    "--connect-timeout", "15", "--max-time", "180", "-o", str(temporary), url], check=True)
    confirm_file(temporary, size, checksum)
    temporary.replace(output)
    return str(output.resolve()), size, "pinned_mirror", mismatches


def archive_objects(family):
    audit = read_json(AUDIT)
    if audit["hf_revision"] != phase3a.REV:
        raise ValueError("Timing archive audit pins a different revision")
    return audit["timing_archives"][family]["files"]


def wait_for_archive(paths):
    pid_file = ROOT / "download.pid"
    while not all(path.is_file() for path in paths):
        if not pid_file.is_file():
            raise FileNotFoundError("Start the pinned archive download first")
        pid = int(pid_file.read_text())
        status = Path(f"/proc/{pid}/stat")
        if not status.is_file() or status.read_text().rsplit(")", 1)[-1].split()[0] == "Z":
            raise RuntimeError(f"Download stopped before these objects were delivered: {paths}")
        time.sleep(5)


def verify_layout_inputs(row):
    for kind in phase3a.COMPONENTS:
        confirm_file(Path(row[f"timing_{kind}_path"]), row[f"timing_{kind}_bytes"],
                     row[f"timing_{kind}_sha256"])


def require_split_identity(rows, family, split):
    ids = []
    with Path(f"data/splits/n14_{split}.csv").open(newline="") as handle:
        for features, labels in csv.reader(handle):
            sample = Path(features).stem
            if sample.startswith(family + "_"):
                if Path(labels).stem != sample:
                    raise ValueError(f"{sample}: feature and label basenames differ")
                ids.append(sample)
    if len(set(ids)) != len(ids) or set(ids) != {r["sample_id"] for r in rows if r["split_row"]}:
        raise ValueError(f"{family}: missing or duplicate exact split names")
    other = "val" if split == "test" else "test"
    with Path(f"data/splits/n14_{other}.csv").open(newline="") as handle:
        if any(Path(features).stem.startswith(family + "_") for features, _ in csv.reader(handle)):
            raise ValueError(f"{family}: unexpected rows in the other held-out split")


def coverage(family, split, members, release, previous):
    rows = phase3a.build_coverage(split, family, members, release)
    require_split_identity(rows, family, split)
    prior = {}
    if family in LEGACY:
        path = phase3a.ROOT / "phase3_zero_riscy" / f"{family.replace('-', '_')}_coverage.csv"
        prior = {r["sample_id"]: r for r in csv_rows(path)}
        if prior.keys() != {r["sample_id"] for r in rows}:
            raise ValueError(f"{family}: legacy inventory differs from Phase 3A")
    for row in rows:
        sample = row["sample_id"]
        reasons = []
        if not row["split_row"]:
            reasons.append("absent_from_official_split")
        if not row["archive_present"]:
            reasons.append("absent_from_timing_archive")
        elif not row["all_stages_complete"]:
            missing = [part for part in phase3a.COMPONENTS if not row[part]]
            reasons.append("missing_timing_components:" + "+".join(missing))
        if not row["congestion_input"]:
            reasons.append("absent_from_pinned_congestion_release")
        if not reasons and prior and prior[sample]["eligible"] != "True":
            if split == "test" and not prior[sample]["local_congestion_input"]:
                reasons.append("missing_local_raster_required_by_frozen_phase3b_test")
            else:
                reasons.append("excluded_by_phase3b_legacy_cohort_rule")
        row["eligible"] = not reasons
        row["eligibility_reasons"] = ";".join(reasons)
        row["verified_routing_feature_path"] = ""
        row["verified_raster_origin"] = ""
        row["rejected_local_raster_paths"] = ""
    eligible = [row for row in rows if row["eligible"]]
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(raster, row, release, previous.get(row["sample_id"])) for row in eligible]
        for row, job in zip(eligible, futures):
            path, _, origin, mismatches = job.result()
            row["verified_routing_feature_path"] = path
            row["verified_raster_origin"] = origin
            row["rejected_local_raster_paths"] = ";".join(mismatches)
    return rows


def assemble(family):
    started = time.monotonic()
    release = release_files()
    split = NEW[family] if family in NEW else LEGACY[family][0]
    objects = archive_objects(family)
    previous = {}
    if family in NEW:
        paths = [phase3a.ARCHIVES / obj["filename"] for obj in objects]
        wait_for_archive(paths)
        for path, obj in zip(paths, objects):
            confirm_file(path, obj["bytes"], obj["lfs_sha256"])
            print(f"{path.name}: {obj['bytes']} bytes, SHA-256 {obj['lfs_sha256']}", flush=True)
        inventory, _, scan_wall = phase3a.scan_archives(paths, family, set())
    else:
        path = phase3a.PRIOR / (objects[0]["filename"] + "_members.csv")
        inventory, scan_wall = csv_rows(path), 0.0
        previous = {r["sample_id"]: r for r in csv_rows(PHASE3B / f"{split}_manifest.csv")}
        if len(previous) != LEGACY[family][1] or {r["base_design"] for r in previous.values()} != {family}:
            raise ValueError(f"{family}: unexpected frozen Phase 3B manifest")
    members = phase3a.index_members(inventory, family)
    print(f"{family}: {len(inventory)} archive members, {len(members)} layout basenames", flush=True)
    phase3a.write_csv(ROOT / f"{family}_archive_members.csv", inventory)
    rows = coverage(family, split, members, release, previous)
    chosen = phase3a.select(rows, None)
    selected = {r["sample_id"] for r in chosen}
    if previous and set(previous) != selected:
        raise ValueError(f"{family}: cohort differs from the frozen Phase 3B manifest")
    if not chosen:
        raise ValueError(f"{family}: no eligible layout")
    for row in rows:
        row["selected"] = row["sample_id"] in selected
        row["selection_status"] = ("selected" if row["selected"] else
                                   "filler_duplicate" if row["eligible"] else "ineligible")
    phase3a.write_csv(ROOT / f"{family}_coverage.csv", rows)
    print(f"{family}: {len(chosen)} selected from {sum(r['eligible'] for r in rows)} eligible variants", flush=True)
    if previous:
        manifest, extracted, extract_wall = list(previous.values()), {}, 0.0
        verified_by_id = {r["sample_id"]: r for r in chosen}
        for row in manifest:
            matched = verified_by_id[row["sample_id"]]
            if (row["routing_feature_release_sha256"] != matched["congestion_input_sha256"]
                    or Path(row["routing_feature_path"]).stat().st_size != int(row["routing_feature_bytes"])
                    or not Path(row["routing_feature_path"]).samefile(matched["verified_routing_feature_path"])
                    and phase3a.sha256(Path(row["routing_feature_path"])) != matched["congestion_input_sha256"]):
                raise ValueError(f"{row['sample_id']}: frozen manifest raster differs from release")
    else:
        again, extracted, extract_wall = phase3a.scan_archives(paths, family, selected)
        if again != inventory or set(extracted) != {(sample, part) for sample in selected for part in phase3a.COMPONENTS}:
            raise ValueError(f"{family}: extraction did not match complete timing inventory")
        manifest = [make_row(row, row["verified_routing_feature_path"],
                             release[row["congestion_input"]]["size"], extracted) for row in chosen]
        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(verify_layout_inputs, manifest))
    phase3a.write_csv(manifest_path(family), manifest)
    report = {"family": family, "split": split, **phase3a.metrics(rows), "selected": len(chosen),
              "selected_fillers": dict(Counter(r["filler_variant"] for r in chosen)),
              "split_count": sum(bool(r["split_row"]) for r in rows),
              "joined_split_archive": sum(bool(r["split_row"] and r["archive_present"]) for r in rows),
              "exclusion_reasons": dict(Counter(reason for r in rows for reason in r["eligibility_reasons"].split(";") if reason)),
              "routing_sha256_verified": sum(bool(r["verified_routing_feature_path"]) for r in rows),
              "raster_origins": dict(Counter(r["verified_raster_origin"] for r in rows if r["eligible"])),
              "archive_member_count": len(inventory), "archive_objects": objects,
              "gzip_crc_tar_eof_verified_this_stage": family in NEW,
              "extracted_components": len(extracted), "extracted_bytes": sum(size for size, _ in extracted.values()),
              "scan_wall_seconds": scan_wall, "extract_wall_seconds": extract_wall,
              "assembly_wall_seconds": time.monotonic() - started}
    write_json(ROOT / f"{family}_coverage_summary.json", report)
    print(f"{family}: verified assembly finished in {report['assembly_wall_seconds']:.1f}s", flush=True)


def merge():
    families = {**{family: split for family, (split, _) in LEGACY.items()}, **NEW}
    summary = {family: read_json(ROOT / f"{family}_coverage_summary.json") for family in families}
    for split, manifest in zip(("val", "test"), MANIFESTS):
        rows = [row for family, key in families.items() if key == split for row in csv_rows(manifest_path(family))]
        if len({row["base_layout_id"] for row in rows}) != len(rows) or any(row["split"] != split for row in rows):
            raise ValueError(f"{split}: duplicate base layout or split mismatch")
        phase3a.write_csv(manifest, rows)
    phase3a.write_csv(ROOT / "all_eligible_coverage.csv",
                      [row for family in families for row in csv_rows(ROOT / f"{family}_coverage.csv")])
    write_json(ROOT / "coverage_summary.json", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=(*NEW, *LEGACY, "merge"))
    args = parser.parse_args()
    if args.action == "merge":
        merge()
    else:
        assemble(args.action)


if __name__ == "__main__":
    main()
