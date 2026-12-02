"""Inventory the verified held-out archive and prepare the Phase 3 pilot paths."""

from collections import Counter
import csv
import json
from pathlib import Path, PurePosixPath
import shutil

from .audit_n14_archive import archive_stream
from .build_manifest import index_routing_release, read_splits, write_csv
from .phase3_metadata import DESIGN, LOCAL, RELEASE, REVISION, ROOT, WORK
from .runtime import write_json

STAGES = ("place", "cts", "route")
PARTS = ("nodes", "net_edges")
COMPONENTS = ("pin_positions", *(f"{stage}_{part}" for stage in STAGES for part in PARTS))


def choose_samples(scanned, splits):
    candidates = [r for r in scanned if r["sample_id"] in splits and r["hash_matches_release"] == "True"]

    def score(row):
        n = int(row["macro_nonzero_pixels"])
        return min(n, 65536 - n)

    ranked = sorted(candidates, key=lambda row: (-score(row), row["sample_id"]))
    by_name = {r["sample_id"]: r for r in ranked}
    first = next(r for r in ranked if r["sample_id"].endswith("_ap") and
                 r["sample_id"][:-3] + "_ar" in by_name and score(r) > 0)
    name = first["sample_id"]
    mate = name[:-3] + "_ar"
    frequency = name.split("_freq_")[1].split("_")[0]
    third = next(r["sample_id"] for r in ranked if r["sample_id"].endswith("_ar")
                 and r["sample_id"].split("_freq_")[1].split("_")[0] != frequency and score(r) > 0)
    return {x: by_name[x] for x in (name, mate, third)}


def member_part(path):
    if len(path.parts) == 3 and path.parts[1] == "pin_positions":
        return "pin_positions"
    if len(path.parts) == 4 and path.parts[1] in STAGES and path.parts[2] in PARTS:
        return f"{path.parts[1]}_{path.parts[2]}"
    raise ValueError(f"Unexpected timing member {path}")


def extract_inventory(archive_path, pilots):
    inventory, members = [], {}
    with archive_stream(archive_path) as archive:
        for ordinal, item in enumerate(archive):
            path = PurePosixPath(item.name)
            row = dict(ordinal=ordinal, member=item.name, bytes=item.size,
                       type="file" if item.isfile() else "dir" if item.isdir() else "other",
                       folder=str(path.parent), sample_id="", component="", variant="")
            inventory.append(row)
            if item.isdir():
                continue
            if not item.isfile() or path.suffix != ".npz" or path.parts[0] != DESIGN:
                raise ValueError(f"Unexpected archive member {item.name}")
            sample, component = path.stem, member_part(path)
            _, sep, variant = sample.rpartition("_fi_")
            if not sep or variant not in ("ap", "ar"):
                raise ValueError(f"Unexpected timing ID {sample}")
            row.update(sample_id=sample, component=component, variant=f"fi_{variant}")
            catalog = members.setdefault(sample, {})
            if component in catalog:
                raise ValueError(f"Repeated {sample}/{component}")
            catalog[component] = item.name
            if sample in pilots:
                destination = ROOT / "layouts" / sample / "/".join(path.parts[1:-2])
                destination.mkdir(parents=True, exist_ok=True)
                output = destination / f"{path.parent.name}.npz"
                temporary = output.with_suffix(".partial")
                with archive.extractfile(item) as stream, temporary.open("wb") as handle:
                    shutil.copyfileobj(stream, handle)
                if temporary.stat().st_size != item.size:
                    raise ValueError(f"Truncated archive member {item.name}")
                temporary.replace(output)
    return inventory, members


def main():
    split_rows = {r["sample_id"]: r for r in read_splits(Path("data/splits"), "N14")
                  if r["base_design"] == DESIGN}
    scanned = list(csv.DictReader((ROOT / "nvdla_small_local_macro_scan.csv").open()))
    pilots = choose_samples(scanned, split_rows)
    print("held-out pilots", *pilots, sep="\n", flush=True)
    inventory, catalog = extract_inventory(ROOT / "nvdla-small.tar.gz", pilots)
    write_csv(ROOT / "nvdla-small.tar.gz_members.csv", inventory[0].keys(), inventory)

    route_revision, _ = index_routing_release(RELEASE, "N14", "congestion")
    release = json.loads(RELEASE.read_text())
    by_path = {r["rfilename"]: r for r in release["siblings"]}
    rows = []
    for sample in sorted(set(split_rows) | set(catalog)):
        origin = split_rows.get(sample, {})
        row = dict(sample_id=sample, base_design=DESIGN, node="N14", split=origin.get("split", ""),
                   split_row=origin.get("split_row", ""), source_revision=REVISION,
                   routing_source_revision=route_revision, filler_variant=sample.rsplit("_", 2)[-1],
                   filler_group=sample.rsplit("_fi_", 1)[0], pilot=sample in pilots)
        row.update({key: origin.get(key, "") for key in
                    ("split_original_feature_path", "split_original_label_path")})
        for component in COMPONENTS:
            row[f"{component}_member"] = catalog.get(sample, {}).get(component, "")
        for stage in STAGES:
            row[f"{stage}_complete"] = all(row[f"{p}_member"] for p in
                                           ("pin_positions", f"{stage}_nodes", f"{stage}_net_edges"))
        for task in ("congestion", "DRC"):
            for kind in ("feature", "label"):
                key = f"{task}_{kind}"
                local = LOCAL / task / kind / f"{sample}.npy"
                published = f"n14/{task}/{kind}/{sample}.npy"
                item = by_path.get(published, {})
                row[f"{key}_local"] = str(local.resolve()) if local.is_file() else ""
                row[f"{key}_hf"] = published if item else ""
                row[f"{key}_sha256"] = (item.get("lfs") or {}).get("sha256", "")
        rows.append(row)
    write_csv(ROOT / "nvdla_small_manifest.csv", rows[0].keys(), rows)

    vortex = list(csv.DictReader((ROOT / "Vortex-small.tar.gz_members.csv").open()))
    first_folder_order = lambda items: list(dict.fromkeys(
        r["folder"].split("/", 1)[1] for r in items if r["type"] == "file"))
    counts = ("congestion_feature", "congestion_label", "DRC_feature", "DRC_label")
    summary = {
        "archive": str((ROOT / "nvdla-small.tar.gz").resolve()),
        "member_types": dict(Counter(r["type"] for r in inventory)),
        "variant_counts_by_component": {key: dict(Counter(
            r["variant"] for r in inventory if r["component"] == key)) for key in COMPONENTS},
        "first_member_folder_order": {DESIGN: first_folder_order(inventory),
                                      "Vortex-small": first_folder_order(vortex)},
        "first_12_members": {DESIGN: [r["member"] for r in inventory[:12]],
                             "Vortex-small": [r["member"] for r in vortex[:12]]},
        "split_only_ids": sorted(set(split_rows) - set(catalog)),
        "archive_only_ids": sorted(set(catalog) - set(split_rows)),
        "rows": len(rows),
        "overlap": {},
        "pilots": list(pilots),
    }
    for variant in ("all", "ap", "ar"):
        selected = [r for r in rows if variant == "all" or r["filler_variant"] == variant]
        complete = [r for r in selected if all(r[f"{stage}_complete"] for stage in STAGES)]
        summary["overlap"][variant] = {
            "rows": len(selected), "archive_all_stages": len(complete),
            "test_and_all_stages": sum(r["split"] == "test" for r in complete),
            **{f"{key}_{src}": sum(bool(r[f"{key}_{src}"]) for r in complete)
               for key in counts for src in ("local", "hf")},
            **{f"both_features_{src}": sum(bool(r[f"congestion_feature_{src}"] and r[f"DRC_feature_{src}"])
                                            for r in complete) for src in ("local", "hf")},
        }
    write_json(ROOT / "nvdla_small_inventory.json", summary)
    print("member types", summary["member_types"], "overlap", summary["overlap"], flush=True)
    for sample in pilots:
        if sample not in catalog or set(catalog[sample]) != set(COMPONENTS):
            raise ValueError(f"Incomplete pilot {sample}")


if __name__ == "__main__":
    main()
