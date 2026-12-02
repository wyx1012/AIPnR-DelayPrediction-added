"""Audit N14 archives and fix the Phase 3B cohorts before training."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import argparse
import csv
import fcntl
import json
from pathlib import Path
import shutil
import time

from . import phase3a_data as a

ROOT = a.ROOT / "phase3_multifamily"
PRIOR = a.ROOT / "phase3_zero_riscy"
COUNTS = {"zero-riscy": 86, "RISCY": 85, "RISCY-FPU": 85}


def csv_rows(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def read_json(path):
    return json.loads(path.read_text())


def release_files():
    index = read_json(a.INDEX)
    if index["sha"] != a.RASTER_REV:
        raise ValueError("Unexpected CLDRoute dataset revision")
    return {r["rfilename"]: r for r in index["siblings"] if "lfs" in r}


def make_row(row, raster_path, raster_size, extracted):
    sample = row["sample_id"]
    result = {"sample_id": sample, "base_design": row["base_design"],
              "base_layout_id": row["base_layout_id"], "node": "N14", "split": row["split"],
              "split_row": row["split_row"], "feature_stage": "post_route_graph_shared_pin_positions",
              "label_stage": "post_route", "raster_feature_stage": "released_n14_placements_plus_GR_and_eGR",
              "source_revision": a.REV, "routing_source_revision": a.RASTER_REV,
              "timing_status": "complete", "routing_feature_path": raster_path,
              "routing_feature_bytes": raster_size,
              "routing_feature_release_sha256": row["congestion_input_sha256"],
              "routing_feature_published_path": row["congestion_input"],
              "context_grid": "observed_physical_xy"}
    for kind in a.COMPONENTS:
        size, checksum = extracted[sample, kind]
        result[f"timing_{kind}_path"] = str(a.destination(sample, kind).resolve())
        result[f"timing_{kind}_sha256"] = checksum
        result[f"timing_{kind}_bytes"] = size
    for part in ("nodes", "net_edges"):
        result[f"timing_{part}_path"] = result[f"timing_route_{part}_path"]
    return result


def assemble(coverage, existing, paths, family, release, archive_members):
    started = time.monotonic()
    by_id = {row["sample_id"]: row for row in coverage}
    missing = set(by_id) - existing.keys()
    download_seconds = extract_seconds = 0
    rasters = {}
    extracted = {}
    if missing:
        def transfer():
            before = time.monotonic()
            with ThreadPoolExecutor(max_workers=8) as workers:
                result = dict(zip(sorted(missing), workers.map(a.raster, (by_id[s] for s in sorted(missing)),
                                                              (release for _ in missing))))
            return result, time.monotonic() - before

        with ThreadPoolExecutor(max_workers=1) as workers:
            future = workers.submit(transfer)
            rows, extracted, extract_seconds = a.scan_archives(paths, family, missing)
            if a.index_members(rows, family) != archive_members:
                raise ValueError(f"{family}: extraction stream differs from the audited inventory")
            if set(extracted) != {(s, c) for s in missing for c in a.COMPONENTS}:
                raise ValueError(f"{family}: extraction did not complete the selected cohort")
            rasters, download_seconds = future.result()
    manifest = []
    for row in coverage:
        sample = row["sample_id"]
        if sample in existing:
            prior = existing[sample]
            if (prior["base_layout_id"] != row["base_layout_id"]
                    or prior["routing_feature_release_sha256"] != row["congestion_input_sha256"]):
                raise ValueError(f"{sample}: Phase 3A manifest differs from the pinned index")
            manifest.append(prior)
        else:
            path, _, size = rasters[sample]
            manifest.append(make_row(row, path, size, extracted))
    stats = {"layout_count": len(manifest), "reused_layouts": len(manifest) - len(missing),
             "extracted_layouts": len(missing),
             "extracted_timing_bytes": sum(size for size, _ in extracted.values()),
             "selected_raster_bytes": sum(int(row["routing_feature_bytes"]) for row in manifest),
             "newly_transferred_raster_bytes": sum(fetched for _, fetched, _ in rasters.values()),
             "extraction_wall_seconds": extract_seconds, "raster_transfer_wall_seconds": download_seconds,
             "assembly_wall_seconds": time.monotonic() - started}
    return manifest, stats


def joined_training(family, release, objects):
    stem = family.lower().replace("-", "_")
    if family == "zero-riscy":
        prior_summary = read_json(PRIOR / "zero_riscy_archive_summary.json")
        rows = csv_rows(PRIOR / "zero_riscy_archive_members.csv")
        previous = {r["sample_id"]: r for r in csv_rows(PRIOR / "train_manifest.csv")}
        audit_seconds = prior_summary["audit_wall_seconds"]
        paths = []
        relevant = prior_summary["archive_objects"]
    else:
        names = [f"{family}-part-{part}" for part in ("aa", "ab", "ac")]
        paths = [a.ARCHIVES / name for name in names]
        relevant = {name: objects[name] for name in names}
        for path in paths:
            if path.stat().st_size != relevant[path.name]["bytes"]:
                raise ValueError(f"{path}: differs from the verified transfer")
        rows, _, audit_seconds = a.scan_archives(paths, family, set())
        a.write_csv(ROOT / f"{stem}_archive_members.csv", rows)
        previous = {}
    members = a.index_members(rows, family)
    coverage = a.build_coverage("train", family, members, release)
    selected = a.select(coverage, COUNTS[family])
    chosen = {r["sample_id"] for r in selected}
    if family == "zero-riscy" and not chosen <= previous.keys():
        raise ValueError("The stratified zero-riscy selection should reuse the Phase 3A inputs")
    for row in coverage:
        row["selected"] = row["sample_id"] in chosen
    a.write_csv(ROOT / f"{stem}_coverage.csv", coverage)
    summary = {
        "family": family, "split": "train", "archive_objects": relevant,
        "ordered_parts": list(relevant), "gzip_and_tar_eof_verified": True,
        "audit_reused_from_phase3a": family == "zero-riscy", "audit_wall_seconds": audit_seconds,
        "members": len(rows), "npz_members": sum(map(len, members.values())),
        "overall": a.metrics(coverage),
        "split_joined": a.metrics([r for r in coverage if r["archive_present"] and r["split_row"]]),
        "archive_only": sum(not r["split_row"] and r["archive_present"] for r in coverage),
        "split_only": sum(bool(r["split_row"]) and not r["archive_present"] for r in coverage),
        "by_filler": {v: a.metrics([r for r in coverage if r["filler_variant"] == v]) for v in ("fi_ap", "fi_ar")},
        "selected": len(selected), "selected_fillers": dict(Counter(r["filler_variant"] for r in selected)),
        "selected_marginals": {axis: dict(Counter(r[axis] for r in selected)) for axis in a.AXES},
        "eligible_group_marginals": {axis: dict(Counter(r[axis] for r in a.select(coverage, None)))
                                     for axis in a.AXES}}
    a.write_json(ROOT / f"{stem}_archive_summary.json", summary)
    manifest, stats = assemble(selected, previous, paths, family, release, members)
    summary.update(stats)
    a.write_json(ROOT / f"{stem}_archive_summary.json", summary)
    a.write_csv(ROOT / f"{stem}_train_manifest.csv", manifest)
    print(f"{family}: {len(selected)} / {summary['overall']['eligible_groups']} groups, {stats}", flush=True)
    return summary


def held_out(release):
    for split, count in (("val", 48), ("test", 35)):
        source = PRIOR / f"{split}_manifest.csv"
        if len(csv_rows(source)) != count:
            raise ValueError(f"Unexpected Phase 3A {split} cohort")
        temp = ROOT / f"{split}_manifest.writing"
        shutil.copyfile(source, temp)
        temp.replace(ROOT / source.name)
    family = "nvdla-small"
    archive = a.PRIOR / f"{family}.tar.gz"
    refs = read_json(PRIOR / "nvdla_small_archive_summary.json")["archive_objects"]
    if archive.stat().st_size != refs[archive.name]["bytes"] or a.sha256(archive) != refs[archive.name]["sha256"]:
        raise ValueError("NVDLA archive differs from pinned LFS object")
    members = a.index_members(csv_rows(a.PRIOR / f"{archive.name}_members.csv"), family)
    coverage = a.build_coverage("test", family, members, release)
    chosen = [r for r in coverage if r["eligible"]]
    primary = {r["sample_id"]: r for r in csv_rows(ROOT / "test_manifest.csv")}
    if len(chosen) != 58 or set(primary) != {r["sample_id"] for r in a.select(coverage, None)}:
        raise ValueError("Unexpected NVDLA full overlap or primary deduplication")
    manifest, stats = assemble(chosen, primary, [archive], family, release, members)
    if stats["newly_transferred_raster_bytes"] != 0:
        raise ValueError("NVDLA sensitivity should use release-verified local rasters")
    a.write_json(ROOT / "nvdla_sensitivity_summary.json", stats)
    a.write_csv(ROOT / "test_all58_manifest.csv", manifest)
    print(f"{family}: {stats}", flush=True)


def prepare_family(family, release, objects):
    stem = family.lower().replace("-", "_")
    with (ROOT / f"{stem}_assembly.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (ROOT / f"{stem}_train_manifest.csv").is_file():
            summary = read_json(ROOT / f"{stem}_archive_summary.json")
            if family != "zero-riscy" and any(objects[name] != obj for name, obj in summary["archive_objects"].items()):
                raise ValueError(f"{family}: staged archive metadata differs from the completed download")
            return summary
        return joined_training(family, release, objects)


def staged_objects():
    index = read_json(a.PRIOR / "timing_features_tree.json")
    return {Path(row["path"]).name: {
        "bytes": row["size"], "sha256": row["lfs"]["oid"],
        "source": f"{a.ENDPOINT}/datasets/CircuitNet/CircuitNet/resolve/{a.REV}/{row['path']}",
    } for row in index if "lfs" in row}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("held_out", "train", *COUNTS))
    args = parser.parse_args()
    release = release_files()
    if args.task == "held_out":
        held_out(release)
        return
    if args.task in COUNTS:
        prepare_family(args.task, release, staged_objects())
        return
    started = time.monotonic()
    transfer = read_json(ROOT / "timing_download.json")
    if transfer["revision"] != a.REV:
        raise ValueError("Unexpected CircuitNet timing dataset revision")
    with ThreadPoolExecutor(max_workers=3) as workers:
        results = list(workers.map(prepare_family, COUNTS, (release for _ in COUNTS),
                                   (transfer["objects"] for _ in COUNTS)))
    train = [row for family in COUNTS
             for row in csv_rows(ROOT / f"{family.lower().replace('-', '_')}_train_manifest.csv")]
    if len({r["base_layout_id"] for r in train}) != 256 or Counter(r["base_design"] for r in train) != COUNTS:
        raise ValueError("Unexpected multi-family training cohort")
    a.write_json(ROOT / "n14_train_3family_summary.json",
                 {"families": dict(zip(COUNTS, results)), "training_groups": len(train),
                  "sampling_seed": 42, "sampling": "proportional marginal stratification across freq, mp, fpu, fpa and p",
                  "assembly_wall_seconds": time.monotonic() - started, "download": transfer})
    a.write_csv(ROOT / "train_manifest.csv", train)


if __name__ == "__main__":
    main()
