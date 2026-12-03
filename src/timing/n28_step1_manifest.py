#!/usr/bin/env python3
import bisect
import gzip
import json
import os
import pathlib
import re
import tarfile
import time
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests

ROOT = pathlib.Path("/home/yxwang1/AIPnR/CLDRoute")
OUT_DIR = ROOT / "reproduction/timing/n28_pin_rebuild"
WORK_DIR = pathlib.Path("/tmp/n28_rebuild_work")
ARC_DIR = WORK_DIR / "archives"
LEF_PATH = OUT_DIR / "circuitnet.lef"
REV = "181814720a0b91ccfb71b01f2df5780b1dd1cff4"
BASE_URL = f"https://hf-mirror.com/datasets/sylcjl/circuitnet/resolve/{REV}"

TARGETS = [
    ("nodes-018.tar.gz", 2385572149),
    ("net_edges-001.tar.gz", 4055304082),
    ("CircuitNet-N28-20240608T010531Z-075.zip", 1342363273),
    ("DEF-route-14-079.tar.gz", 4878403222),
    ("DEF-route-19-073.tar.gz", 2735341441),
]


def parallel_download(filename: str, expected_size: int, dest: pathlib.Path, n_workers: int = 10) -> None:
    if dest.exists() and dest.stat().st_size == expected_size:
        print(f"[SKIP] {filename} already complete ({expected_size} bytes)", flush=True)
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    url = f"{BASE_URL}/{filename}"
    head = requests.head(url, allow_redirects=True, timeout=20)
    head.raise_for_status()
    total = int(head.headers["Content-Length"])
    assert total == expected_size, f"{filename}: size mismatch {total} != {expected_size}"

    with open(part, "wb") as f:
        f.truncate(total)

    chunk_sz = 32 * 1024 * 1024
    ranges = [(i, min(total - 1, i + chunk_sz - 1)) for i in range(0, total, chunk_sz)]
    t0 = time.time()
    done_bytes = [0]

    def fetch_range(idx_rng):
        idx, (s, e) = idx_rng
        for attempt in range(6):
            try:
                resp_head = requests.head(url, allow_redirects=True, timeout=15) if attempt > 0 else head
                cur_url = resp_head.url
                r = requests.get(cur_url, headers={"Range": f"bytes={s}-{e}"}, stream=True, timeout=(15, 60))
                if r.status_code not in (200, 206):
                    raise RuntimeError(f"HTTP {r.status_code}")
                buf = bytearray()
                for c in r.iter_content(chunk_size=1024 * 1024):
                    if c:
                        buf.extend(c)
                if len(buf) != (e - s + 1):
                    raise RuntimeError(f"short read {len(buf)} != {e - s + 1}")
                with open(part, "r+b") as f:
                    f.seek(s)
                    f.write(buf)
                done_bytes[0] += len(buf)
                return
            except Exception as exc:
                if attempt == 5:
                    raise RuntimeError(f"{filename} chunk {idx} failed: {exc}") from exc
                time.sleep(1.5 * (attempt + 1))

    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        for i, _ in enumerate(ex.map(fetch_range, enumerate(ranges)), 1):
            if i % max(1, len(ranges) // 8) == 0 or i == len(ranges):
                dt = max(1e-3, time.time() - t0)
                print(f"  [{filename}] {i}/{len(ranges)} chunks ({done_bytes[0]/1e9:.2f}/{total/1e9:.2f} GB, {done_bytes[0]/1e6/dt:.2f} MB/s)", flush=True)

    assert part.stat().st_size == expected_size
    part.rename(dest)
    dt = time.time() - t0
    print(f"[DONE] {filename} in {dt:.1f}s ({total/1e6/max(dt,1e-3):.2f} MB/s)", flush=True)


def list_tar_members(tar_path: pathlib.Path) -> list[str]:
    names = []
    with tarfile.open(tar_path, "r:gz") as tf:
        for m in tf:
            if m.isfile():
                names.append(m.name)
    return names


def extract_id_from_name(member_name: str) -> str | None:
    base = os.path.basename(member_name)
    for suf in (".def.gz", ".npz", ".npy"):
        if base.endswith(suf):
            base = base[:-len(suf)]
            break
    if re.match(r"^\d+-(RISCY|RISCY-FPU|zero-riscy)-[ab]-", base):
        return base
    return None


def parse_lef_clean(path: pathlib.Path, unit: float = 2000.0) -> dict:
    lef = {}
    cell = None
    pin = None
    in_pin = False
    rects = []
    with open(path) as f:
        for line in f:
            s = line.strip()
            if s.startswith("MACRO "):
                cell = s.split()[1]
                lef[cell] = {"pin": {}, "size": [0.0, 0.0]}
                in_pin = False
                rects = []
            elif cell is not None:
                if s.startswith("SIZE "):
                    tok = s.split()
                    lef[cell]["size"] = [unit * float(tok[1]), unit * float(tok[3])]
                elif s.startswith("PIN "):
                    pin = s.split()[1]
                    in_pin = True
                    rects = []
                elif in_pin and s.startswith("RECT "):
                    tok = s.split()
                    rects.append([float(tok[1]), float(tok[2]), float(tok[3]), float(tok[4])])
                elif in_pin and s.startswith(f"END {pin}"):
                    if rects:
                        lef[cell]["pin"][pin] = [
                            min(r[0] for r in rects) * unit,
                            min(r[1] for r in rects) * unit,
                            max(r[2] for r in rects) * unit,
                            max(r[3] for r in rects) * unit,
                        ]
                    in_pin = False
                    rects = []
                elif s.startswith(f"END {cell}"):
                    cell = None
    return lef


DIR_MAP = {
    "N":  (0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0),
    "S":  (-1, 0, 0, -1, 0, 0, 0, 0, 1, 0, 0, 1),
    "W":  (0, -1, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0),
    "E":  (0, 0, -1, 0, 0, 1, 0, 0, 0, 0, 1, 0),
    "FN": (-1, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0),
    "FS": (0, 0, 0, -1, 1, 0, 0, 0, 0, 0, 0, 1),
    "FW": (0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0),
    "FE": (0, -1, -1, 0, 0, 0, 0, 0, 0, 1, 1, 0),
}


def reconstruct_pin_positions(def_stream, lef: dict, restore_source_15x: bool = True) -> tuple[dict, dict]:
    gcell_x, gcell_y, GX, GY = [], [], [], []
    inst_dict, pin_dict = {}, {}
    read_gcell = read_comp = read_pins = False
    unit = 2000.0
    cur_pin = None
    src_counts = Counter()

    for line in def_stream:
        s = line.lstrip()
        if s.startswith("UNITS DISTANCE MICRONS"):
            unit = float(s.split()[3])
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
            if int(GX[0][0]) < int(GX[-1][0]):
                GX.reverse()
                GY.reverse()
            top = GY.pop()
            for i in range(top[1] - 1):
                gcell_y.append(top[0] + (i + 1) * top[2])
            for _ in range(len(GY)):
                top = GY.pop()
                for _ in range(top[1]):
                    gcell_y.append(gcell_y[-1] + top[2])
            top = GX.pop()
            for i in range(top[1] - 1):
                gcell_x.append(top[0] + (i + 1) * top[2])
            for _ in range(len(GX)):
                top = GX.pop()
                for _ in range(top[1]):
                    gcell_x.append(gcell_x[-1] + top[2])

        if read_gcell:
            tok = s.split()
            if len(tok) == 8:
                gc = [int(tok[2]), int(tok[4]), int(tok[6])]
                if "Y" in s:
                    GY.append(gc)
                elif "X" in s:
                    GX.append(gc)
        elif read_comp and ("FIXED" in s or "PLACED" in s):
            tok = s.split()
            l = tok.index("(")
            x, y = int(tok[l + 1]), int(tok[l + 2])
            ori = tok[l + 4]
            sk = tok[tok.index("SOURCE") + 1] if "SOURCE" in tok else "NONE"
            src_counts[sk] += 1
            if restore_source_15x:
                if sk == "TIMING":
                    x = round(x * 1.5)
                    y = round(y * 1.5)
                elif sk == "DIST":
                    x = round(x * 1.5)
            inst_dict[tok[1].replace("\\", "")] = (tok[2], (x, y), ori)
        elif read_pins:
            if s.startswith("-"):
                cur_pin = s.split()[1]
            elif s.startswith("+ LAYER") and cur_pin:
                pr = re.findall(r"-?\d+", s)
                pin_dict[cur_pin] = {"rect": [int(pr[-4]), int(pr[-3]), int(pr[-2]), int(pr[-1])]}
            elif s.startswith("+ PLACED") and cur_pin:
                d = s.split()
                pin_dict[cur_pin]["loc"] = [int(d[3]), int(d[4])]
                pin_dict[cur_pin]["ori"] = d[6]

    rec = {}
    nx, ny = len(gcell_x), len(gcell_y)
    for cname, (ctype, (ix, iy), ori) in inst_dict.items():
        if ctype not in lef:
            continue
        d = DIR_MAP[ori]
        sx, sy = lef[ctype]["size"]
        bx = ix + d[8] * sx + d[9] * sy
        by = iy + d[10] * sx + d[11] * sy
        for pname, pc in lef[ctype]["pin"].items():
            pl = bx + pc[0] * d[4] + pc[1] * d[5] + pc[2] * d[0] + pc[3] * d[1]
            pb = by + pc[0] * d[6] + pc[1] * d[7] + pc[2] * d[2] + pc[3] * d[3]
            pr = bx + pc[2] * d[4] + pc[3] * d[5] + pc[0] * d[0] + pc[1] * d[1]
            pt = by + pc[2] * d[6] + pc[3] * d[7] + pc[0] * d[2] + pc[1] * d[3]
            gx1 = min(bisect.bisect_left(gcell_x, pl), nx - 1)
            gx2 = min(bisect.bisect_left(gcell_x, pr), nx - 1)
            gy1 = min(bisect.bisect_left(gcell_y, pb), ny - 1)
            gy2 = min(bisect.bisect_left(gcell_y, pt), ny - 1)
            rec[f"{cname}/{pname}"] = [
                round(pl / unit, 2), round(pb / unit, 2), round(pr / unit, 2), round(pt / unit, 2),
                gx1, gy1, gx2, gy2,
            ]
    for pname, pf in pin_dict.items():
        if "loc" not in pf:
            continue
        d = DIR_MAP[pf["ori"]]
        lx, ly = pf["loc"]
        pc = pf["rect"]
        pl = lx + pc[0] * d[4] + pc[1] * d[5] + pc[2] * d[0] + pc[3] * d[1]
        pb = ly + pc[0] * d[6] + pc[1] * d[7] + pc[2] * d[2] + pc[3] * d[3]
        pr = lx + pc[2] * d[4] + pc[3] * d[5] + pc[0] * d[0] + pc[1] * d[1]
        pt = ly + pc[2] * d[6] + pc[3] * d[7] + pc[0] * d[2] + pc[1] * d[3]
        gx1 = min(bisect.bisect_left(gcell_x, pl), nx - 1)
        gx2 = min(bisect.bisect_left(gcell_x, pr), nx - 1)
        gy1 = min(bisect.bisect_left(gcell_y, pb), ny - 1)
        gy2 = min(bisect.bisect_left(gcell_y, pt), ny - 1)
        rec[pname] = [
            round(pl / unit, 2), round(pb / unit, 2), round(pr / unit, 2), round(pt / unit, 2),
            gx1, gy1, gx2, gy2,
        ]
    return rec, {"unit": unit, "nx": nx, "ny": ny, "src_counts": dict(src_counts), "instances": len(inst_dict), "io_pins": len(pin_dict)}


def compare_pin_dicts(off: dict, rec: dict, label: str) -> dict:
    ok = set(off.keys())
    rk = set(rec.keys())
    common = list(ok & rk)
    ctr_d = np.array([
        max(abs(0.5 * (off[k][0] + off[k][2]) - 0.5 * (rec[k][0] + rec[k][2])),
            abs(0.5 * (off[k][1] + off[k][3]) - 0.5 * (rec[k][1] + rec[k][3])))
        for k in common
    ])
    gc_d = np.array([max(abs(off[k][i] - rec[k][i]) for i in range(4, 8)) for k in common])
    res = {
        "label": label,
        "official_pins": len(ok),
        "rebuilt_pins": len(rk),
        "common_pins": len(common),
        "missing_from_rebuilt": len(ok - rk),
        "extra_in_rebuilt": len(rk - ok),
        "center_um_p50": float(np.percentile(ctr_d, 50)),
        "center_um_p90": float(np.percentile(ctr_d, 90)),
        "center_um_p95": float(np.percentile(ctr_d, 95)),
        "center_um_p99": float(np.percentile(ctr_d, 99)),
        "center_um_max": float(ctr_d.max()),
        "center_um_gt5": int((ctr_d > 5.0).sum()),
        "gcell_p50": float(np.percentile(gc_d, 50)),
        "gcell_p90": float(np.percentile(gc_d, 90)),
        "gcell_p95": float(np.percentile(gc_d, 95)),
        "gcell_max": int(gc_d.max()),
    }
    print(f"[{label}] common={len(common)}/{len(ok)}, ctr_um p50={res['center_um_p50']:.4f} p95={res['center_um_p95']:.4f} p99={res['center_um_p99']:.4f} max={res['center_um_max']:.4f}, gc_max={res['gcell_max']}", flush=True)
    return res


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ARC_DIR.mkdir(parents=True, exist_ok=True)

    for fname, sz in TARGETS:
        parallel_download(fname, sz, ARC_DIR / fname, n_workers=12)

    # Extract DEF-route-20.tar.gz from zip 075
    def20_tar = ARC_DIR / "DEF-route-20.tar.gz"
    if not def20_tar.exists():
        with zipfile.ZipFile(ARC_DIR / "CircuitNet-N28-20240608T010531Z-075.zip") as zf:
            for n in zf.namelist():
                if n.endswith("DEF-route-20.tar.gz"):
                    with zf.open(n) as src, open(def20_tar, "wb") as dst:
                        while True:
                            b = src.read(4 * 1024 * 1024)
                            if not b:
                                break
                            dst.write(b)
        print(f"Extracted DEF-route-20.tar.gz ({def20_tar.stat().st_size} bytes)", flush=True)

    # Load N28 layout_manifest.csv
    df = pd.read_csv(ROOT / "reproduction/timing/phase0/layout_manifest.csv")
    df["family"] = df["base_design"].astype(str) + "-" + df["macro_variant"].astype(str)

    # Scan tar members
    print("Scanning nodes & net_edges & downloaded DEF-route shards...", flush=True)
    node_members = list_tar_members(ARC_DIR / "nodes-018.tar.gz")
    edge_members = list_tar_members(ARC_DIR / "net_edges-001.tar.gz")
    def14_members = list_tar_members(ARC_DIR / "DEF-route-14-079.tar.gz")
    def19_members = list_tar_members(ARC_DIR / "DEF-route-19-073.tar.gz")
    def20_members = list_tar_members(def20_tar)

    node_ids = {extract_id_from_name(m): m for m in node_members if extract_id_from_name(m)}
    edge_ids = {extract_id_from_name(m): m for m in edge_members if extract_id_from_name(m)}
    def_sample_ids = {}
    for sname, mems in [("DEF-route-14", def14_members), ("DEF-route-19", def19_members), ("DEF-route-20", def20_members)]:
        for m in mems:
            sid = extract_id_from_name(m)
            if sid:
                def_sample_ids[sid] = (sname, m)

    coverage = {}
    for (sp, fam), g in df.groupby(["split", "base_design", "macro_variant"] if False else ["split", "base_design"]):
        pass
    for sp, g in df.groupby("split"):
        sids = list(g["sample_id"])
        in_nodes = sum(1 for s in sids if s in node_ids)
        in_edges = sum(1 for s in sids if s in edge_ids)
        in_both = sum(1 for s in sids if s in node_ids and s in edge_ids)
        in_def_scanned = sum(1 for s in sids if s in def_sample_ids)
        coverage[sp] = {
            "total": len(sids),
            "nodes": in_nodes,
            "net_edges": in_edges,
            "nodes_and_edges": in_both,
            "def_in_shards_14_19_20": in_def_scanned,
        }
        print(f"SPLIT {sp:5s}: total={len(sids)}, nodes={in_nodes}, net_edges={in_edges}, both={in_both}, def(14,19,20)={in_def_scanned}", flush=True)

    # Also breakdown by base_design + macro_variant
    fam_cov = {}
    df["fam_base"] = df["base_design"] + "-" + df["macro_variant"].astype(str)
    for (sp, fb), g in df.groupby(["split", "fam_base"]):
        sids = list(g["sample_id"])
        fam_cov[f"{sp}/{fb}"] = {
            "total": len(sids),
            "nodes": sum(1 for s in sids if s in node_ids),
            "net_edges": sum(1 for s in sids if s in edge_ids),
            "both": sum(1 for s in sids if s in node_ids and s in edge_ids),
            "def_14_19_20": sum(1 for s in sids if s in def_sample_ids),
        }

    # Save member indices to OUT_DIR
    (OUT_DIR / "nodes_index.json").write_text(json.dumps(node_ids, indent=2))
    (OUT_DIR / "net_edges_index.json").write_text(json.dumps(edge_ids, indent=2))

    # Validation 1 & 2: ID 1 (RISCY-a) and ID 7100 (zero-riscy-a inside DEF-route-14)
    lef = parse_lef_clean(LEF_PATH, 2000.0)
    bench = []

    # ID 1
    def1_path = ROOT / "reproduction/timing/phase0/source_indices/github_sources/feature_extraction/data/1-RISCY-a-1-c2-u0.7-m1-p1-f0/detailed_route.def.gz"
    off1 = np.load(ROOT / "reproduction/timing/phase0/pilot_timing/pin_positions/1-RISCY-a-1-c2-u0.7-m1-p1-f0.npz", allow_pickle=True)["pin_positions"].item()
    with gzip.open(def1_path, "rt") as f:
        rec1_fix, meta1 = reconstruct_pin_positions(f, lef, restore_source_15x=True)
    bench.append({"sample": "1-RISCY-a-1-c2-u0.7-m1-p1-f0", "meta": meta1, **compare_pin_dicts(off1, rec1_fix, "1-RISCY-a_with_1.5x_fix")})

    # ID 7100 from DEF-route-14-079.tar.gz
    sid7100 = "7100-zero-riscy-a-1-c2-u0.7-m1-p4-f0"
    if sid7100 in def_sample_ids:
        with tarfile.open(ARC_DIR / "DEF-route-14-079.tar.gz", "r:gz") as tf:
            mem = tf.getmember(def_sample_ids[sid7100][1])
            raw_gz = tf.extractfile(mem).read()
        tmp_7100 = WORK_DIR / f"{sid7100}.def.gz"
        tmp_7100.write_bytes(raw_gz)
        off7100 = np.load(ROOT / "reproduction/timing/phase0/pilot_timing/pin_positions/7100-zero-riscy-a-1-c2-u0.7-m1-p4-f0.npz", allow_pickle=True)["pin_positions"].item()
        with gzip.open(tmp_7100, "rt") as f:
            rec7100_raw, meta7100 = reconstruct_pin_positions(f, lef, restore_source_15x=False)
        with gzip.open(tmp_7100, "rt") as f:
            rec7100_fix, _ = reconstruct_pin_positions(f, lef, restore_source_15x=True)
        bench.append({"sample": sid7100, "mode": "no_fix", "meta": meta7100, **compare_pin_dicts(off7100, rec7100_raw, "7100-zero-riscy-a_no_fix")})
        bench.append({"sample": sid7100, "mode": "with_1.5x_fix", "meta": meta7100, **compare_pin_dicts(off7100, rec7100_fix, "7100-zero-riscy-a_with_1.5x_fix")})

    report = {
        "node_members_count": len(node_members),
        "edge_members_count": len(edge_members),
        "split_coverage": coverage,
        "family_coverage": fam_cov,
        "def_shard_14_count": len(def14_members),
        "def_shard_19_count": len(def19_members),
        "def_shard_20_count": len(def20_members),
        "benchmarks": bench,
    }
    (OUT_DIR / "step1_report.json").write_text(json.dumps(report, indent=2))
    print("WROTE step1_report.json successfully!", flush=True)


if __name__ == "__main__":
    main()
