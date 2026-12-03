#!/usr/bin/env python3
import bisect
import gzip
import io
import json
import os
import pathlib
import re
import tarfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests

ROOT = pathlib.Path("/home/yxwang1/AIPnR/CLDRoute")
WORK_DIR = pathlib.Path("/tmp/n28_rebuild_work")
ARC_DIR = WORK_DIR / "archives"
DATA_DIR = ROOT / "reproduction/timing/n28_757/data"
REBUILD_DIR = ROOT / "reproduction/timing/n28_pin_rebuild"
REV = "181814720a0b91ccfb71b01f2df5780b1dd1cff4"
BASE_URL = f"https://hf-mirror.com/datasets/sylcjl/circuitnet/resolve/{REV}"

# Import clean helpers from n28_step1_manifest
import sys
sys.path.insert(0, str(ROOT / "src/timing"))
from n28_step1_manifest import parallel_download, parse_lef_clean, reconstruct_pin_positions, extract_id_from_name

def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    (DATA_DIR / "nodes").mkdir(exist_ok=True)
    (DATA_DIR / "net_edges").mkdir(exist_ok=True)
    (DATA_DIR / "pin_positions_post_route").mkdir(exist_ok=True)
    (DATA_DIR / "pin_positions_place").mkdir(exist_ok=True)

    df = pd.read_csv(ROOT / "reproduction/timing/phase0/layout_manifest.csv")
    node_idx = json.loads((REBUILD_DIR / "nodes_index.json").read_text())
    edge_idx = json.loads((REBUILD_DIR / "net_edges_index.json").read_text())
    has_cong = df["congestion_feature_published_path"].notna() & (df["congestion_feature_published_path"].astype(str) != "")
    c757 = df[df["sample_id"].isin(set(node_idx.keys()) & set(edge_idx.keys())) & has_cong].copy()
    c757.to_csv(ROOT / "reproduction/timing/n28_757/cohort_757.csv", index=False)
    wanted = set(c757["sample_id"])
    print(f"Cohort 757 saved ({len(wanted)} layouts)", flush=True)

    # 1. Extract all 757 nodes and net_edges locally in parallel tar extract
    if len(list((DATA_DIR / "nodes").glob("*.npz"))) < 757:
        t0 = time.time()
        rev_node = {v: k for k, v in node_idx.items() if k in wanted}
        with tarfile.open(ARC_DIR / "nodes-018.tar.gz", "r:gz") as tf:
            for m in tf:
                if m.name in rev_node:
                    sid = rev_node[m.name]
                    dst = DATA_DIR / "nodes" / f"{sid}.npz"
                    if not dst.exists():
                        dst.write_bytes(tf.extractfile(m).read())
        print(f"Extracted {len(list((DATA_DIR / 'nodes').glob('*.npz')))} nodes in {time.time()-t0:.1f}s", flush=True)

    if len(list((DATA_DIR / "net_edges").glob("*.npz"))) < 757:
        t0 = time.time()
        rev_edge = {v: k for k, v in edge_idx.items() if k in wanted}
        with tarfile.open(ARC_DIR / "net_edges-001.tar.gz", "r:gz") as tf:
            for m in tf:
                if m.name in rev_edge:
                    sid = rev_edge[m.name]
                    dst = DATA_DIR / "net_edges" / f"{sid}.npz"
                    if not dst.exists():
                        dst.write_bytes(tf.extractfile(m).read())
        print(f"Extracted {len(list((DATA_DIR / 'net_edges').glob('*.npz')))} net_edges in {time.time()-t0:.1f}s", flush=True)

    # 2. Download DEF-place-0-059.tar.gz & pin_positions-RISCY-a-0-061.tar.gz
    parallel_download("DEF-place-0-059.tar.gz", 2862972560, ARC_DIR / "DEF-place-0-059.tar.gz", n_workers=12)
    parallel_download("pin_positions-RISCY-a-0-061.tar.gz", 2250507856, ARC_DIR / "pin_positions-RISCY-a-0-061.tar.gz", n_workers=12)

    # Extract matching post_route pin_positions from pin_positions-RISCY-a-0-061.tar.gz
    pp_cnt = 0
    with tarfile.open(ARC_DIR / "pin_positions-RISCY-a-0-061.tar.gz", "r:gz") as tf:
        for m in tf:
            if m.isfile():
                sid = extract_id_from_name(m.name)
                if sid in wanted:
                    dst = DATA_DIR / "pin_positions_post_route" / f"{sid}.npz"
                    if not dst.exists():
                        dst.write_bytes(tf.extractfile(m).read())
                    pp_cnt += 1
    print(f"Extracted {pp_cnt} post_route pin_positions from pin_positions-RISCY-a-0", flush=True)

    # Inspect DEF-place header & test 5 matched samples
    lef = parse_lef_clean(REBUILD_DIR / "circuitnet.lef", 2000.0)
    probe_results = []
    header_sample = []
    with tarfile.open(ARC_DIR / "DEF-place-0-059.tar.gz", "r:gz") as tf:
        for m in tf:
            if not m.isfile():
                continue
            sid = extract_id_from_name(m.name)
            if sid not in wanted:
                continue
            if len(probe_results) >= 5:
                break
            raw_gz = tf.extractfile(m).read()
            with gzip.open(io.BytesIO(raw_gz), "rt") as gf:
                lines = gf.readlines()
            if not header_sample:
                for l in lines[:80]:
                    if any(k in l for k in ("VERSION", "DESIGN", "UNITS", "DIEAREA", "GCELLGRID", "COMPONENTS", "SOURCE")):
                        header_sample.append(l.strip())
                header_sample.append(f"GCELLGRID count={sum(1 for l in lines if l.lstrip().startswith('GCELLGRID'))}")
                header_sample.append(f"SOURCE lines count={sum(1 for l in lines if 'SOURCE' in l)}")

            # Parse place DEF (notice if GCELLGRID missing, derive bbox from DIEAREA and normalized 256 grid or dummy gcell)
            def parse_place_def(def_lines):
                gcell_x, gcell_y, GX, GY = [], [], [], []
                inst_dict, pin_dict = {}, {}
                read_gcell = read_comp = read_pins = False
                unit = 2000.0
                die = None
                cur_pin = None
                src_counts = Counter()
                for line in def_lines:
                    s = line.lstrip()
                    if s.startswith("UNITS DISTANCE MICRONS"):
                        unit = float(s.split()[3])
                    elif s.startswith("DIEAREA"):
                        nums = [int(x) for x in re.findall(r"-?\d+", s)]
                        die = (nums[0], nums[1], nums[2], nums[3])
                    elif s.startswith("COMPONENTS"):
                        read_comp = True
                    elif s.startswith("END COMPONENTS"):
                        read_comp = False
                    elif s.startswith("NETS") or s.startswith("SPECIALNETS"):
                        break
                    elif s.startswith("PIN"):
                        read_pins = True
                    elif s.startswith("END PINS"):
                        read_pins = False
                    elif s.startswith("GCELLGRID"):
                        read_gcell = True
                    elif s.startswith("VIAS"):
                        read_gcell = False
                        if GX and GY:
                            if int(GX[0][0]) < int(GX[-1][0]):
                                GX.reverse(); GY.reverse()
                            top = GY.pop()
                            for i in range(top[1]-1): gcell_y.append(top[0]+(i+1)*top[2])
                            for _ in range(len(GY)):
                                top = GY.pop()
                                for _ in range(top[1]): gcell_y.append(gcell_y[-1]+top[2])
                            top = GX.pop()
                            for i in range(top[1]-1): gcell_x.append(top[0]+(i+1)*top[2])
                            for _ in range(len(GX)):
                                top = GX.pop()
                                for _ in range(top[1]): gcell_x.append(gcell_x[-1]+top[2])
                    if read_gcell:
                        tok = s.split()
                        if len(tok) == 8:
                            gc = [int(tok[2]), int(tok[4]), int(tok[6])]
                            if "Y" in s: GY.append(gc)
                            elif "X" in s: GX.append(gc)
                    elif read_comp and ("FIXED" in s or "PLACED" in s):
                        tok = s.split()
                        l = tok.index("(")
                        x, y = int(tok[l+1]), int(tok[l+2])
                        ori = tok[l+4]
                        sk = tok[tok.index("SOURCE")+1] if "SOURCE" in tok else "NONE"
                        src_counts[sk] += 1
                        if sk == "TIMING":
                            x, y = round(x * 1.5), round(y * 1.5)
                        elif sk == "DIST":
                            x = round(x * 1.5)
                        inst_dict[tok[1].replace("\\", "")] = (tok[2], (x, y), ori)
                    elif read_pins:
                        if s.startswith("-"): cur_pin = s.split()[1]
                        elif s.startswith("+ LAYER") and cur_pin:
                            pr = re.findall(r"-?\d+", s)
                            pin_dict[cur_pin] = {"rect": [int(pr[-4]), int(pr[-3]), int(pr[-2]), int(pr[-1])]}
                        elif s.startswith("+ PLACED") and cur_pin:
                            d = s.split()
                            pin_dict[cur_pin]["loc"] = [int(d[3]), int(d[4])]
                            pin_dict[cur_pin]["ori"] = d[6]
                return inst_dict, pin_dict, gcell_x, gcell_y, die, unit, dict(src_counts)

            inst_dict, pin_dict, gcell_x, gcell_y, die, unit, src_counts = parse_place_def(lines)
            from n28_step1_manifest import DIR_MAP
            place_um = {}
            for cname, (ctype, (ix, iy), ori) in inst_dict.items():
                if ctype not in lef: continue
                d = DIR_MAP[ori]
                sx, sy = lef[ctype]["size"]
                bx = ix + d[8]*sx + d[9]*sy
                by = iy + d[10]*sx + d[11]*sy
                for pname, pc in lef[ctype]["pin"].items():
                    pl = bx + pc[0]*d[4] + pc[1]*d[5] + pc[2]*d[0] + pc[3]*d[1]
                    pb = by + pc[0]*d[6] + pc[1]*d[7] + pc[2]*d[2] + pc[3]*d[3]
                    pr = bx + pc[2]*d[4] + pc[3]*d[5] + pc[0]*d[0] + pc[1]*d[1]
                    pt = by + pc[2]*d[6] + pc[3]*d[7] + pc[0]*d[2] + pc[1]*d[3]
                    place_um[f"{cname}/{pname}"] = [pl/unit, pb/unit, pr/unit, pt/unit]
            for pname, pf in pin_dict.items():
                if "loc" not in pf: continue
                d = DIR_MAP[pf["ori"]]
                lx, ly = pf["loc"]
                pc = pf["rect"]
                pl = lx + pc[0]*d[4] + pc[1]*d[5] + pc[2]*d[0] + pc[3]*d[1]
                pb = ly + pc[0]*d[6] + pc[1]*d[7] + pc[2]*d[2] + pc[3]*d[3]
                pr = lx + pc[2]*d[4] + pc[3]*d[5] + pc[0]*d[0] + pc[1]*d[1]
                pt = ly + pc[2]*d[6] + pc[3]*d[7] + pc[0]*d[2] + pc[1]*d[3]
                place_um[pname] = [pl/unit, pb/unit, pr/unit, pt/unit]

            # Match against nodes and post_route pin_positions
            nodes = np.load(DATA_DIR / "nodes" / f"{sid}.npz", allow_pickle=False)["nodes"].astype(str)
            nodes_clean = [n.replace("\\", "") for n in nodes]
            edges = np.load(DATA_DIR / "net_edges" / f"{sid}.npz", allow_pickle=False)["net_edges"][:, :2].astype(np.int64)
            pp_pr_path = DATA_DIR / "pin_positions_post_route" / f"{sid}.npz"
            pp_pr = np.load(pp_pr_path, allow_pickle=True)["pin_positions"].item() if pp_pr_path.exists() else {}
            pp_pr_clean = {k.replace("\\", ""): v for k, v in pp_pr.items()}

            n_hit_place = sum(1 for n in nodes_clean if n in place_um)
            n_hit_pr = sum(1 for n in nodes_clean if n in pp_pr_clean)
            in_place_arr = np.array([n in place_um for n in nodes_clean])
            arc_both_place = int((in_place_arr[edges[:, 0]] & in_place_arr[edges[:, 1]]).sum())

            # Displacement place vs post_route on common graph pins
            shifts = []
            for n in nodes_clean:
                if n in place_um and n in pp_pr_clean:
                    px = 0.5*(place_um[n][0] + place_um[n][2])
                    py = 0.5*(place_um[n][1] + place_um[n][3])
                    rx = 0.5*(pp_pr_clean[n][0] + pp_pr_clean[n][2])
                    ry = 0.5*(pp_pr_clean[n][1] + pp_pr_clean[n][3])
                    shifts.append(np.hypot(px - rx, py - ry))
            shifts = np.array(shifts) if shifts else np.array([0.0])

            rec = {
                "sample_id": sid,
                "die_um": [x / unit for x in die] if die else None,
                "has_gcellgrid": len(gcell_x) > 0,
                "src_counts": src_counts,
                "total_nodes": len(nodes_clean),
                "total_arcs": len(edges),
                "nodes_in_post_route": n_hit_pr,
                "nodes_in_place_def": n_hit_place,
                "node_match_rate_place": round(n_hit_place / len(nodes_clean), 4),
                "arcs_both_in_place_def": arc_both_place,
                "arc_match_rate_place": round(arc_both_place / len(edges), 4),
                "shift_um_p50": round(float(np.percentile(shifts, 50)), 3),
                "shift_um_p90": round(float(np.percentile(shifts, 90)), 3),
                "shift_um_p99": round(float(np.percentile(shifts, 99)), 3),
                "shift_um_max": round(float(shifts.max()), 3),
            }
            print("PROBE:", rec, flush=True)
            probe_results.append(rec)

    out = {"header_sample": header_sample, "probes": probe_results}
    (ROOT / "reproduction/timing/n28_757/place_probe.json").write_text(json.dumps(out, indent=2))
    print("DONE place_probe.json!", flush=True)

if __name__ == "__main__":
    main()
