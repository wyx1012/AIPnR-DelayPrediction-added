#!/usr/bin/env python3
"""Prepare complete 757 N28 -a four-modality cohort: CLDRoute rasters, post_route pin_positions, and DEF-place pin_positions."""
import bisect
import gzip
import hashlib
import io
import json
import os
import pathlib
import re
import tarfile
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests

import sys
ROOT = pathlib.Path("/home/yxwang1/AIPnR/CLDRoute")
sys.path.insert(0, str(ROOT / "src/timing"))
from n28_step1_manifest import DIR_MAP, extract_id_from_name, parallel_download, parse_lef_clean

WORK_DIR = pathlib.Path("/tmp/n28_rebuild_work")
ARC_DIR = WORK_DIR / "archives"
N28_DIR = ROOT / "reproduction/timing/n28_757"
DATA_DIR = N28_DIR / "data"
REBUILD_DIR = ROOT / "reproduction/timing/n28_pin_rebuild"
CLD_REV = "baf74afb63b8a0e82d378bf859be6ddab0bac596"
SYL_REV = "181814720a0b91ccfb71b01f2df5780b1dd1cff4"

LEF_GLOBAL = None
def init_worker(lef_path_str):
    global LEF_GLOBAL
    LEF_GLOBAL = parse_lef_clean(pathlib.Path(lef_path_str), 2000.0)


def process_one_place_def(item):
    sid, raw_gz, out_path_str = item
    out_path = pathlib.Path(out_path_str)
    if out_path.exists():
        return sid, "cached", {}
    lef = LEF_GLOBAL
    gcell_x, gcell_y, GX, GY = [], [], [], []
    inst_dict, pin_dict = {}, {}
    read_gcell = read_comp = read_pins = False
    unit = 2000.0
    die = [0, 0, 0, 0]
    cur_pin = None
    with gzip.open(io.BytesIO(raw_gz), "rt", errors="replace") as f:
        for line in f:
            s = line.lstrip()
            if s.startswith("UNITS DISTANCE MICRONS"):
                unit = float(s.split()[3])
            elif s.startswith("DIEAREA"):
                nums = [int(x) for x in re.findall(r"-?\d+", s)]
                if len(nums) >= 4:
                    die = nums[:4]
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
                if "SOURCE" in tok:
                    sk = tok[tok.index("SOURCE") + 1]
                    if sk == "TIMING":
                        x, y = round(x * 1.5), round(y * 1.5)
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

    nx, ny = len(gcell_x), len(gcell_y)
    assert nx > 0 and ny > 0, f"{sid}: missing GCELLGRID"
    pp = {}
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
            if pl > pr: pl, pr = pr, pl
            if pb > pt: pb, pt = pt, pb
            gx1 = min(max(0, bisect.bisect_left(gcell_x, pl)), nx - 1)
            gx2 = min(max(0, bisect.bisect_left(gcell_x, pr)), nx - 1)
            gy1 = min(max(0, bisect.bisect_left(gcell_y, pb)), ny - 1)
            gy2 = min(max(0, bisect.bisect_left(gcell_y, pt)), ny - 1)
            if gx1 > gx2: gx1, gx2 = gx2, gx1
            if gy1 > gy2: gy1, gy2 = gy2, gy1
            pp[f"{cname}/{pname}"] = [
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
        if pl > pr: pl, pr = pr, pl
        if pb > pt: pb, pt = pt, pb
        gx1 = min(max(0, bisect.bisect_left(gcell_x, pl)), nx - 1)
        gx2 = min(max(0, bisect.bisect_left(gcell_x, pr)), nx - 1)
        gy1 = min(max(0, bisect.bisect_left(gcell_y, pb)), ny - 1)
        gy2 = min(max(0, bisect.bisect_left(gcell_y, pt)), ny - 1)
        if gx1 > gx2: gx1, gx2 = gx2, gx1
        if gy1 > gy2: gy1, gy2 = gy2, gy1
        pp[pname] = [
            round(pl / unit, 2), round(pb / unit, 2), round(pr / unit, 2), round(pt / unit, 2),
            gx1, gy1, gx2, gy2,
        ]
    tmp_out = out_path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp_out, pin_positions=pp)
    tmp_out.rename(out_path)
    return sid, "built", {"nx": nx, "ny": ny, "pins": len(pp), "die_um": [c / unit for c in die]}


def fetch_cld_inputs(c757: pd.DataFrame):
    cld_dir = DATA_DIR / "cldroute_inputs"
    cld_dir.mkdir(parents=True, exist_ok=True)
    pilot_dir = ROOT / "reproduction/timing/phase0/pilot_timing/cldroute_inputs"

    def one(row):
        sid = row["sample_id"]
        exp_sha = row["congestion_feature_release_sha256"]
        dst = cld_dir / sid / "input.npy"
        if dst.exists() and dst.stat().st_size == 2883712 and hashlib.sha256(dst.read_bytes()).hexdigest() == exp_sha:
            return "cached"
        pilot = pilot_dir / sid / "input.npy"
        if pilot.exists() and pilot.stat().st_size == 2883712 and hashlib.sha256(pilot.read_bytes()).hexdigest() == exp_sha:
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(pilot.read_bytes())
            return "reused"
        url = f"https://hf-mirror.com/datasets/kiranthorat/CLDRoute-dataset/resolve/{CLD_REV}/{row['congestion_feature_published_path']}"
        for attempt in range(5):
            try:
                r = requests.get(url, timeout=(10, 45))
                r.raise_for_status()
                data = r.content
                assert len(data) == 2883712 and hashlib.sha256(data).hexdigest() == exp_sha
                dst.parent.mkdir(parents=True, exist_ok=True)
                tmp = dst.with_suffix(".part")
                tmp.write_bytes(data)
                tmp.rename(dst)
                return "downloaded"
            except Exception:
                if attempt == 4:
                    raise
                time.sleep(1.5 * (attempt + 1))

    t0 = time.time()
    rows = c757.to_dict("records")
    counts = {}
    with ThreadPoolExecutor(max_workers=12) as ex:
        for res in ex.map(one, rows):
            counts[res] = counts.get(res, 0) + 1
    print(f"[CLDRoute inputs] {counts} in {time.time()-t0:.1f}s", flush=True)


def extract_needed_from_tar(tar_path: pathlib.Path, wanted_missing: set, out_dir: pathlib.Path) -> int:
    hits = 0
    with tarfile.open(tar_path, "r:gz") as tf:
        for m in tf:
            if not m.isfile():
                continue
            sid = extract_id_from_name(m.name)
            if sid in wanted_missing:
                dst = out_dir / f"{sid}.npz"
                if not dst.exists():
                    tmp = dst.with_suffix(".tmp.npz")
                    tmp.write_bytes(tf.extractfile(m).read())
                    tmp.rename(dst)
                wanted_missing.discard(sid)
                hits += 1
    return hits


def fetch_post_route_pins(wanted: set):
    pr_dir = DATA_DIR / "pin_positions_post_route"
    pr_dir.mkdir(parents=True, exist_ok=True)
    missing = {s for s in wanted if not (pr_dir / f"{s}.npz").exists()}
    print(f"[post_route pin_positions] already present={len(wanted)-len(missing)}, missing={len(missing)}", flush=True)
    if not missing:
        return

    syl = {item["path"]: item["size"] for item in json.loads((ROOT / "reproduction/timing/phase0/source_indices/hf_repo_sylcjl__circuitnet").read_text())}
    direct_shards = [
        "pin_positions-RISCY-a-0-061.tar.gz", "pin_positions-RISCY-a-1-062.tar.gz",
        "pin_positions-RISCY-a-2-063.tar.gz", "pin_positions-RISCY-a-3-064.tar.gz",
        "pin_positions-RISCY-a-4-065.tar.gz",
        "pin_positions-RISCY-FPU-a-0-041.tar.gz", "pin_positions-RISCY-FPU-a-1-040.tar.gz",
        "pin_positions-RISCY-FPU-a-2-042.tar.gz", "pin_positions-RISCY-FPU-a-3-043.tar.gz",
    ]
    zip_shards = [
        ("CircuitNet-N28-20240608T041339Z-035.zip", "zero-riscy-a-0", "-zero-riscy-a-"),
        ("CircuitNet-N28-20240608T041339Z-033.zip", "zero-riscy-a-1", "-zero-riscy-a-"),
        ("CircuitNet-N28-20240608T041339Z-037.zip", "zero-riscy-a-2", "-zero-riscy-a-"),
        ("CircuitNet-N28-20240608T041339Z-038.zip", "zero-riscy-a-3", "-zero-riscy-a-"),
        ("CircuitNet-N28-20240608T041339Z-039.zip", "zero-riscy-a-4", "-zero-riscy-a-"),
        ("CircuitNet-N28-20240608T041339Z-029.zip", "RISCY-a-5", "-RISCY-a-"),
        ("CircuitNet-N28-20240608T041339Z-066.zip", "RISCY-FPU-a-4", "-RISCY-FPU-a-"),
        ("CircuitNet-N28-20240608T041339Z-031.zip", "zero-riscy-a-5", "-zero-riscy-a-"),
    ]

    for fn in direct_shards:
        fam_tok = "-RISCY-FPU-a-" if "RISCY-FPU" in fn else "-RISCY-a-"
        if not any(fam_tok in s for s in missing):
            continue
        tp = ARC_DIR / fn
        parallel_download(fn, syl[fn], tp, n_workers=12)
        hits = extract_needed_from_tar(tp, missing, pr_dir)
        print(f"  [{fn}] extracted {hits}, remaining missing={len(missing)}", flush=True)
        tp.unlink(missing_ok=True)

    for zfn, tag, fam_tok in zip_shards:
        if not any(fam_tok in s for s in missing):
            continue
        zp = ARC_DIR / zfn
        parallel_download(zfn, syl[zfn], zp, n_workers=12)
        hits = 0
        with zipfile.ZipFile(zp) as zf:
            for nm in zf.namelist():
                if nm.endswith(".tar.gz") and "pin_positions" in nm:
                    ext_tp = ARC_DIR / pathlib.Path(nm).name
                    with zf.open(nm) as src, open(ext_tp, "wb") as dst:
                        while True:
                            b = src.read(4 * 1024 * 1024)
                            if not b: break
                            dst.write(b)
                    hits += extract_needed_from_tar(ext_tp, missing, pr_dir)
                    ext_tp.unlink(missing_ok=True)
        print(f"  [{zfn}/{tag}] extracted {hits}, remaining missing={len(missing)}", flush=True)
        zp.unlink(missing_ok=True)

    assert not missing, f"Still missing {len(missing)} post_route pin_positions: {sorted(missing)[:5]}"


def fetch_and_build_place_pins(wanted: set):
    pl_dir = DATA_DIR / "pin_positions_place"
    pl_dir.mkdir(parents=True, exist_ok=True)
    missing = {s for s in wanted if not (pl_dir / f"{s}.npz").exists()}
    print(f"[place pin_positions] already built={len(wanted)-len(missing)}, missing={len(missing)}", flush=True)
    if not missing:
        return

    syl = {item["path"]: item["size"] for item in json.loads((ROOT / "reproduction/timing/phase0/source_indices/hf_repo_sylcjl__circuitnet").read_text())}
    shards = [
        ("DEF-place-0-059.tar.gz", "-RISCY-a-"),
        ("DEF-place-1-058.tar.gz", "-RISCY-a-"),
        ("DEF-place-2-045.tar.gz", "-RISCY-a-"),
        ("DEF-place-3-044.tar.gz", "-RISCY-a-"),
        ("DEF-place-7-088.tar.gz", "-RISCY-FPU-a-"),
        ("DEF-place-8-089.tar.gz", "-RISCY-FPU-a-"),
        ("DEF-place-9-050.tar.gz", "-RISCY-FPU-a-"),
        ("DEF-place-10-055.tar.gz", "-RISCY-FPU-a-"),
        ("DEF-place-11-054.tar.gz", "-RISCY-FPU-a-"),
        ("DEF-place-14-052.tar.gz", "-zero-riscy-a-"),
        ("DEF-place-15-056.tar.gz", "-zero-riscy-a-"),
        ("DEF-place-16-048.tar.gz", "-zero-riscy-a-"),
        ("DEF-place-17-047.tar.gz", "-zero-riscy-a-"),
    ]
    meta_map = {}
    lef_str = str(REBUILD_DIR / "circuitnet.lef")
    with ProcessPoolExecutor(max_workers=16, initializer=init_worker, initargs=(lef_str,)) as pool:
        for fn, fam_tok in shards:
            if not any(fam_tok in s for s in missing):
                continue
            tp = ARC_DIR / fn
            parallel_download(fn, syl[fn], tp, n_workers=12)
            tasks = []
            with tarfile.open(tp, "r:gz") as tf:
                for m in tf:
                    if not m.isfile():
                        continue
                    sid = extract_id_from_name(m.name)
                    if sid in missing:
                        tasks.append((sid, tf.extractfile(m).read(), str(pl_dir / f"{sid}.npz")))
            if tasks:
                for sid, status, info in pool.map(process_one_place_def, tasks):
                    missing.discard(sid)
                    if info:
                        meta_map[sid] = info
            print(f"  [{fn}] built {len(tasks)} place pin_positions, remaining missing={len(missing)}", flush=True)
            tp.unlink(missing_ok=True)

    assert not missing, f"Still missing {len(missing)} place pin_positions: {sorted(missing)[:5]}"
    (N28_DIR / "place_pin_build_meta.json").write_text(json.dumps(meta_map, indent=2))


def main():
    c757 = pd.read_csv(N28_DIR / "cohort_757.csv")
    wanted = set(c757["sample_id"])
    print(f"=== Starting 757 N28 4-modality prep on gpu04 ===", flush=True)
    fetch_cld_inputs(c757)
    fetch_post_route_pins(wanted)
    fetch_and_build_place_pins(wanted)
    print("=== ALL 757 CLDRoute + post_route + place pin_positions READY ===", flush=True)


if __name__ == "__main__":
    main()
