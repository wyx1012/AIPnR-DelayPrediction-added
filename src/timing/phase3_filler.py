"""Compare published route graphs between filler variants without retaining extra layouts."""

from collections import Counter
import csv
from hashlib import blake2b
from io import BytesIO
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

import numpy as np

from .audit_n14_archive import archive_stream
from .build_manifest import index_routing_release, write_csv
from .dataset import normalize_pin
from .phase3_metadata import DESIGN, LOCAL, RELEASE, ROOT, WORK
from .runtime import write_json
from .stages import arc_keys


def name_ids(names):
    # A fixed 128-bit identity makes temporary per-pin data small enough to stream.
    keys = np.fromiter((blake2b(normalize_pin(n).encode(), digest_size=16).digest()
                        for n in names), dtype="V16", count=len(names))
    if len(np.unique(keys)) != len(keys):
        raise ValueError("Duplicate normalized pin or digest within a source table")
    return keys


def pack_positions(pins):
    names = name_ids(list(pins))
    corners = np.asarray(list(pins.values()), dtype=np.float64)[:, :4].reshape(-1, 2, 2)
    boxes = np.c_[corners.min(1), corners.max(1)]
    order = names.argsort()
    return names[order], boxes[order]


def extract_derived(path, wanted, scratch):
    usable = {"pin_positions": "pin_positions", "route/nodes": "nodes", "route/net_edges": "net_edges"}
    with archive_stream(path) as archive:
        for member in archive:
            p = PurePosixPath(member.name)
            key = usable.get("/".join(p.parts[1:-1]))
            if not member.isfile() or p.stem not in wanted or not key:
                continue
            with archive.extractfile(member) as stream, np.load(
                    BytesIO(stream.read()), allow_pickle=key == "pin_positions") as data:
                values = data[key]
            prefix = str(scratch / p.stem)
            if key == "pin_positions":
                names, boxes = pack_positions(values.item())
                np.savez(prefix + ".pins.npz", ids=names, boxes=boxes)
            elif key == "nodes":
                np.save(prefix + ".nodes.npy", name_ids(values))
            else:
                np.save(prefix + ".edges.npy", values)


def route_arrays(root, sample):
    prefix = str(root / sample)
    names = np.load(prefix + ".nodes.npy")
    raw = np.load(prefix + ".edges.npy")
    endpoints = raw[:, :2]
    if not (np.isfinite(endpoints).all() and (endpoints == np.floor(endpoints)).all()
            and (endpoints >= 0).all() and (endpoints < len(names)).all()):
        raise ValueError(f"Invalid endpoints for {sample}")
    return names, endpoints.astype(np.int64).T, raw[:, 2:]


def pair_geometry(root, sample_a, sample_b, active_a, active_b):
    pa, pb = (root / f"{sample}.pins.npz" for sample in (sample_a, sample_b))
    if not pa.is_file() or not pb.is_file():
        return dict(both_pin_tables=False, full_geometry_equal=None,
                    common_route_pins=0, common_route_pins_with_both_boxes=0,
                    common_route_pins_equal_boxes=0, all_common_route_geometry_equal=None,
                    identical_routed_geometry_and_topology=None, max_center_displacement_um=None)
    with np.load(pa) as ap, np.load(pb) as ar:
        ai, ab, bi, bb = ap["ids"], ap["boxes"], ar["ids"], ar["boxes"]
    shared = np.intersect1d(active_a, active_b, assume_unique=True)
    located = np.intersect1d(np.intersect1d(shared, ai, assume_unique=True), bi, assume_unique=True)
    a = ab[np.searchsorted(ai, located)]
    b = bb[np.searchsorted(bi, located)]
    equal = (a == b).all(1)
    complete_equal = len(shared) > 0 and len(located) == len(shared) and equal.all()
    return dict(both_pin_tables=True,
                full_geometry_equal=bool(np.array_equal(ai, bi) and np.array_equal(ab, bb)),
                common_route_pins=len(shared), common_route_pins_with_both_boxes=len(located),
                common_route_pins_equal_boxes=int(equal.sum()),
                all_common_route_geometry_equal=bool(complete_equal),
                identical_routed_geometry_and_topology=None,
                max_center_displacement_um=float(np.linalg.norm(
                    (a[:, :2] + a[:, 2:] - b[:, :2] - b[:, 2:]) / 2, axis=1).max()) if len(a) else None)


def compare_pair(scratch, group, released, local):
    ap, ar = group + "_fi_ap", group + "_fi_ar"
    a, ae, al = route_arrays(scratch, ap)
    b, be, bl = route_arrays(scratch, ar)
    x, y = arc_keys(a, ae, b), arc_keys(b, be, a)
    unique_x, unique_y = np.unique(x), np.unique(y)
    dup_x, dup_y = len(x)-len(unique_x), len(y)-len(unique_y)
    shared = np.intersect1d(unique_x, unique_y, assume_unique=True)
    # Compare targets only for pairs unique in both variants.
    ux, ix, cx = np.unique(x, return_index=True, return_counts=True)
    uy, iy, cy = np.unique(y, return_index=True, return_counts=True)
    _, u, v = np.intersect1d(ux[cx == 1], uy[cy == 1], assume_unique=True, return_indices=True)
    pred_a, pred_b = al[ix[cx == 1][u]], bl[iy[cy == 1][v]]
    finite = np.isfinite(pred_a) & np.isfinite(pred_b)
    delta = np.abs(pred_a - pred_b)
    deltas = delta[finite]
    exact_topology = not dup_x and not dup_y and len(shared) == len(x) == len(y)
    geometry = pair_geometry(scratch, ap, ar, np.unique(a[ae]), np.unique(b[be]))
    if geometry["both_pin_tables"]:
        geometry["identical_routed_geometry_and_topology"] = bool(
            exact_topology and geometry["all_common_route_geometry_equal"])
    return dict(filler_group=group, ap=ap, ar=ar,
                both_hf_congestion_features=ap in released and ar in released,
                both_local_congestion_features=ap in local and ar in local,
                identical_hf_congestion_lfs=bool(ap in released and ar in released
                    and released[ap]["lfs"]["sha256"] == released[ar]["lfs"]["sha256"]),
                ap_arcs=len(x), ar_arcs=len(y), shared_named_pairs=len(shared),
                ap_only_named_pairs=len(unique_x)-len(shared), ar_only_named_pairs=len(unique_y)-len(shared),
                ap_duplicate_named_pairs=dup_x, ar_duplicate_named_pairs=dup_y,
                topology_equal=exact_topology, **geometry, finite_delay_scalars=len(deltas),
                differing_finite_delay_scalars=int(np.count_nonzero(deltas)),
                differing_finite_delay_arcs=int(((delta != 0) & finite).any(1).sum()),
                both_zero_scalars=int(((pred_a == 0) & (pred_b == 0)).sum()),
                zero_status_changed_scalars=int((((pred_a == 0) != (pred_b == 0)) & finite).sum()),
                mean_absolute_delay_delta_ns=float(deltas.mean()) if len(deltas) else None,
                max_absolute_delay_delta_ns=float(deltas.max()) if len(deltas) else None)


def main():
    _, released = index_routing_release(RELEASE, "N14", "congestion")
    local = {p.stem for p in (LOCAL / "congestion/feature").glob("*.npy")}
    local.update(p.parent.name for p in (ROOT / "layouts").glob("Vortex-small*/input.npy"))
    results = {}
    for design in ("Vortex-small", DESIGN):
        inventory = ROOT / f"{design}.tar.gz_members.csv"
        with inventory.open() as handle:
            files = [PurePosixPath(r["member"]) for r in csv.DictReader(handle) if r["type"] == "file"]
        routes = [{p.stem for p in files if p.parts[1:-1] == ("route", component)}
                  for component in ("nodes", "net_edges")]
        available = routes[0] & routes[1]
        groups = sorted({s[:-6] for s in available if s.endswith("_fi_ap") and s[:-6] + "_fi_ar" in available})
        with TemporaryDirectory(dir=WORK, prefix="filler-scratch-") as temp:
            scratch = Path(temp)
            extract_derived(ROOT / f"{design}.tar.gz", {g+v for g in groups for v in ("_fi_ap", "_fi_ar")}, scratch)
            rows = [compare_pair(scratch, group, released, local) for group in groups]
        output = ROOT / f"{design.lower().replace('-', '_')}_filler_pair_audit.csv"
        write_csv(output, rows[0].keys(), rows)
        results[design] = {}
        for name, subset in (("all_route_pairs", rows), ("hf_congestion_pairs", [r for r in rows if r["both_hf_congestion_features"]]),
                             ("local_congestion_pairs", [r for r in rows if r["both_local_congestion_features"]])):
            results[design][name] = {"pairs": len(subset), **{key: sum(bool(r[key]) for r in subset) for key in
                ("both_pin_tables", "full_geometry_equal", "topology_equal",
                 "identical_routed_geometry_and_topology", "identical_hf_congestion_lfs")},
                "pairs_with_changed_finite_delays": sum(r["differing_finite_delay_scalars"] > 0 for r in subset),
                "pairs_with_duplicate_named_arcs": sum(bool(r["ap_duplicate_named_pairs"] or r["ar_duplicate_named_pairs"]) for r in subset),
                "shared_finite_delay_scalars": sum(r["finite_delay_scalars"] for r in subset),
                "changed_finite_delay_scalars": sum(r["differing_finite_delay_scalars"] for r in subset)}
        print(design, results[design], flush=True)
    write_json(ROOT / "phase3_filler_summary.json", results)


if __name__ == "__main__":
    main()
