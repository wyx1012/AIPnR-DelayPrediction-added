"""Join saved N14 publisher metadata and bounded archive evidence to CLDRoute splits."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path, PurePosixPath
import re

from .build_manifest import SPLITS, read_splits


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-sources", type=Path, required=True)
    parser.add_argument("--splits-dir", type=Path, default=Path("data/splits"))
    parser.add_argument("--dataset-repo", type=Path, required=True)
    parser.add_argument("--local-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    sources = args.audit_sources
    hf = read_json(sources / "hf_revision.json")
    tree = read_json(sources / "hf_n14_tree.json")
    probes = read_json(sources / "hf_timing_prefix_probe.json")
    code = read_json(sources / "github_tree.json")
    release_bytes = args.dataset_repo.read_bytes()
    release = json.loads(release_bytes)
    rows = list(read_splits(args.splits_dir, "N14"))
    known = {row["sample_id"]: row for row in rows}

    timing = {}
    graphs = []
    for item in tree:
        path = item["path"]
        if "/graph_features/" in path and item.get("lfs"):
            graphs.append(item)
        if "/timing_features/" not in path or not item.get("lfs"):
            continue
        filename = PurePosixPath(path).name
        family = re.sub(r"(?:-part-[a-z]{2}|\.tar\.gz)$", "", filename)
        timing.setdefault(family, []).append(item)
    readme = (sources / "timing_features_readme.md").read_bytes()
    readme_path = "CircuitNet-N14/timing_features/README.md"
    tree_readme = next(item for item in tree if item["path"] == readme_path)
    readme_oid = hashlib.sha1(f"blob {len(readme)}".encode() + bytes(1) + readme).hexdigest()
    if tree_readme["oid"] != readme_oid:
        raise ValueError("Timing README bytes differ from the pinned tree")
    grouped = {}
    for family, files in sorted(timing.items()):
        parts = sorted(files, key=lambda item: item["path"])
        grouped[family] = {
            "packaging": "byte-split tar.gz; concatenate aa, ab, ac as present" if len(parts) > 1 else "tar.gz",
            "total_bytes": sum(item["size"] for item in parts),
            "files": [{"filename": PurePosixPath(item["path"]).name, "path": item["path"],
                       "bytes": item["size"], "lfs_sha256": item["lfs"]["oid"]}
                      for item in parts],
        }

    observed = {}
    for probe in probes:
        for member in probe.get("observed_members", []):
            path = PurePosixPath(member["name"])
            if member["type"] != "0" or path.parent.name != "pin_positions" or path.suffix != ".npz":
                continue
            row = known.get(path.stem)
            observed[path.stem] = {"member": member["name"], "member_bytes": member["size"],
                                   "archive": probe["path"], "family": path.parts[0],
                                   "split": row["split"] if row else None,
                                   "exact_basename_match": row is not None}

    asset_sets, by_local = {}, {}
    local_files = [file for file in args.local_root.rglob("*") if file.is_file()]
    for task in ("congestion", "DRC"):
        for category in ("feature", "label"):
            key = f"{task}/{category}"
            prefix = f"n14/{key}/"
            release_files = [x for x in release["siblings"] if x["rfilename"].startswith(prefix)]
            asset_sets[key] = {PurePosixPath(x["rfilename"]).stem for x in release_files}
            by_local[key] = {p.stem for p in local_files if p.parent.name == category
                             and p.parent.parent.name == task and p.suffix == ".npy"}

    report = {}
    for split in SPLITS:
        parts = [row for row in rows if row["split"] == split]
        ids = {row["sample_id"] for row in parts}
        candidate = {row["sample_id"] for row in parts if row["base_design"] in timing}
        lower_bound = ids & observed.keys()
        families = dict(sorted(Counter(row["base_design"] for row in parts).items()))
        release_overlap, local_overlap = {}, {}
        for task in ("congestion", "DRC"):
            for dest, assets in ((release_overlap, asset_sets), (local_overlap, by_local)):
                feature, label = assets[f"{task}/feature"], assets[f"{task}/label"]
                dest[task] = {
                    "features": len(ids & feature), "labels": len(ids & label),
                    "complete_routability_pairs": len(ids & feature & label),
                    "candidate_timing_and_features_upper_bound": len(candidate & feature),
                    "observed_pin_and_features_lower_bound": len(lower_bound & feature),
                }
        report[split] = {
            "split_layouts": len(ids), "families": families,
            "timing_archive_candidate_families": sorted(set(families) & timing.keys()),
            "observed_pin_families": sorted({observed[key]["family"] for key in lower_bound}),
            "candidate_timing_layouts_upper_bound": len(candidate),
            "candidate_timing_layout_fraction_upper_bound": len(candidate) / len(ids),
            "exact_observed_pin_layouts_lower_bound": len(lower_bound),
            "observed_pin_layout_ids": sorted(lower_bound),
            "exact_complete_timing_triplet_overlap": None,
            "locally_available_timing_triplets": 0,
            "published_routability": release_overlap, "local_routability": local_overlap,
        }

    upstream_files = {item["path"]: item["sha"] for item in code["tree"]
                      if item["type"] == "blob" and item["path"].startswith("net_delay_prediction/")}
    output = {
        "hf_repo": hf["id"], "hf_endpoint": "https://hf-mirror.com", "hf_revision": hf["sha"],
        "timing_archives": grouped, "timing_archive_object_count": sum(map(len, timing.values())),
        "timing_archive_total_bytes": sum(group["total_bytes"] for group in grouped.values()),
        "timing_readme": {"path": readme_path, "git_blob_oid": readme_oid, "supplies_member_list": False},
        "graph_archive_metadata": graphs,
        "graph_archive_role": "Separate graph_features collection; content and equivalence to timing triplets unverified",
        "archive_listing_method": {
            "bytes_read": sum(result.get("bytes_read", 0) for result in probes),
            "max_bytes_per_timing_family": 524288, "max_inflated_bytes_per_prefix": 4194304,
            "method": "Range-only first gzip part per family; parse leading tar headers",
            "full_archives_downloaded": 0,
            "limit": "gzip tar lacks a central directory. Metadata, LFS and README expose no per-layout member list.",
        },
        "observed_pin_members": observed, "split_coverage": report,
        "split_csvs": {split: str(args.splits_dir / f"n14_{split}.csv") for split in SPLITS},
        "cldroute_release": {"path": str(args.dataset_repo), "id": release["id"], "revision": release["sha"],
                             "metadata_sha256": hashlib.sha256(release_bytes).hexdigest(),
                             "indexed_timing_components": [
                                 x["rfilename"] for x in release["siblings"]
                                 if {"pin_positions", "nodes", "net_edges", "timing_features"}
                                 & set(PurePosixPath(x["rfilename"]).parts)]},
        "local_inventory": {"root": str(args.local_root), "file_count": len(local_files),
                            "other_files": [str(p) for p in local_files
                                            if p.suffix != ".npy" or
                                            f"{p.parent.parent.name}/{p.parent.name}" not in by_local],
                            "routability_layouts_by_role": {k: len(v) for k, v in by_local.items()}},
        "source_artifacts": [str(path) for path in sorted(sources.iterdir())],
        "upstream_code": {
            "revision": code["sha"], "tree_entries": len(code["tree"]), "truncated": code["truncated"],
            "net_delay_prediction_git_blobs": upstream_files,
            "zero_policy": "Retain all values. Zero maps to log(0.0001) + 9.211, about 0.0006596.",
            "node_features": "Pin box left, bottom, right, top in microns, float32, no scaling or normalization.",
            "target": "Four float32 SDF delay columns in ns, transformed using ln(delay_ns + 0.0001) + 9.211.",
            "loss": "MSE on transformed values over all edges/columns. Adam accumulates gradients across the sampled layouts.",
            "metric": "Per-layout flattened sklearn r2_score(prediction, truth) in log space, with prediction mistakenly used as reference.",
            "validation_loss": "Average graph MSE over the sampled upstream test subset.",
            "inverse_unit_metrics": False,
        },
        "conclusion": {
            "n14_pin_held_out_families_confirmed": all(
                set(report[split]["observed_pin_families"]) == set(report[split]["families"])
                for split in ("val", "test")),
            "exact_triplet_or_fusion_overlap_confirmed": False,
            "scope": "Candidate upper bounds assume every split ID in a named archive family is present. "
                     "Confirmed lower bounds only count parsed pin-position member headers, not complete timing triplets.",
        },
    }
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
