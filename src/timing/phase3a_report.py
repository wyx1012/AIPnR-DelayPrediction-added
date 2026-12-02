"""Render the Phase 3A Markdown report from verified machine-readable run evidence."""

import argparse
import csv
import json
from pathlib import Path
import subprocess

import numpy as np

from .phase3a_download import ARCHIVES, ROOT, RUN
from .phase3a_verify import RUNS

LABELS = {
    "route/A": "A · geometry MLP", "route/B": "B · graph only", "route/C": "C · raw raster",
    "route/D_c64": "D · c64", "route/D_all": "D · c64/c32/c16",
    "route/D_shuffled": "D · shuffled c64/c32/c16",
    "place/B": "B · graph only", "place/D_all": "D · c64/c32/c16",
}
SCOPES = ("positive_delay", "all_zero", "mask_all_zero", "long_wire", "high_fanout")


def read(path):
    return json.loads(path.read_text()) if path.is_file() and path.stat().st_size else {}


def cell(value, n=4):
    return f"{value:.{n}f}" if value is not None else "—"


def pair(scope, key, n=4):
    return " / ".join(cell(scope[group].get(key), n) for group in ("micro", "macro_per_layout"))


def mib(bytes):
    return bytes / 2**20


def gib(bytes):
    return bytes / 2**30


def coverage_table(section):
    fields = ("archive_present", "pin_positions", "place_nodes", "place_net_edges", "place_complete",
              "cts_nodes", "cts_net_edges", "cts_complete", "route_nodes", "route_net_edges",
              "route_complete", "all_stages_complete", "congestion_input", "congestion_label",
              "drc_input", "drc_label", "congestion_and_drc_inputs", "complete_with_congestion_input", "eligible")
    out = ["| Count | All archive IDs | fi_ap | fi_ar |", "| --- | ---: | ---: | ---: |"]
    for field in fields:
        out.append("| " + " | ".join([field.replace("_", " "),
                   str(section["archive_ids_only"][field]), str(section["by_filler"]["fi_ap"][field]),
                   str(section["by_filler"]["fi_ar"][field])]) + " |")
    return out


def aggregates(path):
    keys = ("graph_arcs", "label_arcs", "matched_arcs", "place_only_arcs", "route_only_arcs",
            "missing_pos_arcs", "matched_missing_pos_arcs", "supervised_arcs")
    with path.open() as handle:
        rows = list(csv.DictReader(handle))
    return [sum(int(row[key]) for row in rows) for key in keys]


def cross_val_coverage():
    path = RUN / "cache/layouts_val_test.json"
    if not path.is_file():
        return []
    keys = ("graph_arcs", "label_arcs", "matched_arcs", "place_only_arcs", "route_only_arcs",
            "missing_pos_arcs", "matched_missing_pos_arcs", "supervised_arcs")
    rows = [x["coverage"] for x in read(path)["entries"] if x["split"] == "val" and x["graph_stage"] == "place"]
    return [sum(row[key] for row in rows) for key in keys]


def paired_difference(primary, secondary):
    def per_layout(name):
        with (RUN / "runs" / name / "test/per_layout_metrics.csv").open() as handle:
            return {r["sample_id"]: float(r["mae_ps"]) for r in csv.DictReader(handle) if r["scope"] == "overall"}
    a, b = per_layout(primary), per_layout(secondary)
    delta = np.array([a[k] - b[k] for k in sorted(a)])
    samples = np.random.default_rng(42).choice(delta, (10000, len(delta)), replace=True).mean(1)
    low, high = np.quantile(samples, [.025, .975])
    return delta.mean(), low, high, int((delta < 0).sum()), len(delta)


def render():
    download = read(RUN / "timing_download.json")
    archive = read(RUN / "zero_riscy_archive_summary.json")
    cohorts = {split: read(RUN / f"{family}_archive_summary.json") for split, family in
               (("train", "zero_riscy"), ("val", "Vortex_small"), ("test", "nvdla_small"))}
    pilot = read(RUN / "export_pilot/verification.json")
    cache = {label: read(RUN / f"cache/layouts_{suffix}.json") for label, suffix in
             (("Train", "train"), ("Validation + test", "val_test"))}
    cond = read(RUN / "cache/conditioner_summary.json")
    coord = read(RUN / "coordinate_audit.json")
    gpu = read(RUN / "gpu_audit.json")
    verification = read(RUN / "verification.json").get("runs", {})
    results = {name: read(RUN / "runs" / name / "test/timing_summary.json") for name in RUNS}
    training = {name: read(RUN / "runs" / name / "train/run_metadata.json") for name in RUNS if "shuffled" not in name}
    git_path = RUN / "git_diff_exit.txt"
    git_exit = git_path.read_text().strip() if git_path.is_file() else None
    complete = all(results.values()) and len(verification) == len(RUNS) and gpu and git_exit == "0" and pilot
    text = ["# CLDRoute Phase 3A · zero-riscy cross-design benchmark", "",
            f"**gpu03 · Seed 42 · {'Complete' if complete else 'In progress'}**", "",
            "The benchmark uses zero-riscy for training, Vortex-small for checkpoint selection, "
            "and nvdla-small for a final held-out evaluation. The underlying timing release is "
            "`df74f33e302f927bf0548dc0d7936ca43b634f2a` and the CLDRoute raster release is "
            "`baf74afb63b8a0e82d378bf859be6ddab0bac596`.", "", "## Acquisition and cohorts", ""]
    if download:
        text += ["| Object | Bytes | Verified LFS SHA-256 |", "| --- | ---: | --- |"]
        for name, obj in download["objects"].items():
            text.append(f"| {name} | {obj['bytes']:,} | `{obj['sha256']}` |")
        seconds = download["wall_seconds"]
        size = sum(o["bytes"] for o in download["objects"].values())
        text += ["", f"The transfers and LFS verification took {seconds/60:.2f} min for {gib(size):.2f} GiB "
                 f"({mib(size)/seconds:.1f} MiB/s aggregate).", ""]
    else:
        text += ["The two-part download is in progress. LFS verification of both parts is pending.", ""]
    if archive:
        a = archive["overall"]
        j = archive["split_joined"]
        text += [f"The ordered gzip stream passed CRC and tar EOF checks. It contained {archive['members']:,} tar members "
                 f"and {archive['npz_members']:,} NPZ members. The exact-ID join matched {j['total_ids']:,} of "
                 f"{a['archive_present']:,} archive IDs against {a['split_row']:,} zero-riscy training split rows. "
                 f"There were {a['archive_present']-j['total_ids']:,} archive-only IDs and "
                 f"{a['split_row']-j['total_ids']:,} split-only IDs. "
                 f"{j['complete_with_congestion_input']:,} joined IDs had all seven timing components and a published congestion input.", "",
                 *coverage_table(archive), "",
                 f"Cohort selection used seed 42 and proportional marginals across frequency, mp, fpu, fpa and p. "
                 f"It selected {archive['selected']} out of {a['eligible_groups']:,} eligible filler groups. "
                 f"The selected parameter counts were {json.dumps(archive['selected_marginals'], sort_keys=True)}.", ""]
    text += ["| Split | Family | Eligible layouts / groups | Selected | fi_ar / fi_ap | Timing extracted GiB | "
             "Raster MiB selected / transferred | Verified rasters |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for split, obj in cohorts.items():
        if obj.get("raster_sha256_verified") is not None:
            cov, fill = obj["overall"], obj["selected_fillers"]
            text.append(f"| {split} | {obj['family']} | {cov['eligible']} / {cov['eligible_groups']} | {obj['selected']} | "
                        f"{fill.get('fi_ar', 0)} / {fill.get('fi_ap', 0)} | {gib(obj['extracted_timing_bytes']):.3f} | "
                        f"{mib(obj['selected_raster_bytes']):.3f} / {mib(obj['newly_transferred_raster_bytes']):.3f} | "
                        f"{obj['raster_sha256_verified']} |")
    test = cohorts["test"]
    if test:
        text += ["", f"NVDLA-small had {test['overall']['complete_with_local_input']} layouts with all three timing "
                 f"stages, shared pins and a local raster. Deduplication yielded {test['selected']} groups. "
                 f"Using placement and route completeness alone gives {test['overall']['place_route_with_local_input']} "
                 "layouts before filler deduplication. Test raster files were read in place. "
                 "Timing NPZ hashes in each manifest verify the extracted bytes."]
    text += ["", "## Export and caching", ""]
    if pilot:
        text += [f"The preflight layout `{pilot['sample_id']}` exported {pilot['arcs']:,} arcs. "
                 f"NPZ took {pilot['npz_seconds']:.3f} s and gzip CSV took {pilot['csv_gz_seconds']:.3f} s "
                 f"({pilot['speedup']:.1f}× speedup). Exact IDs and masks matched, with a maximum absolute "
                 f"floating-point discrepancy of {pilot['max_abs_diff']:.3g}. "
                 f"Files were {mib(pilot['npz_bytes']):.2f} MiB and {mib(pilot['csv_gz_bytes']):.2f} MiB, respectively.", ""]
    text += ["| Decoded aligned caches | Layouts × stage pairs | Bytes | Cache open p50 / p90 ms | "
             "Full read + hash MiB/s | Build wall min |",
             "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for label, obj in cache.items():
        if obj:
            text.append(f"| {label} | {obj['layouts']} × 2 | {obj['bytes']:,} | "
                        f"{obj['cache_open_ms_p50']:.2f} / {obj['cache_open_ms_p90']:.2f} | "
                        f"{obj['cache_full_read_and_hash_MiB_per_second']:.1f} | {obj['wall_seconds']/60:.2f} |")
    if cond:
        extraction = cond["first_pass"]["stages"].get("conditioner_extract", {})
        text += ["", f"The frozen N14 EMA conditioner cached c64, c32 and c16 for all {cond['layouts']} layouts. "
                 f"The cache occupies {cond['cache_bytes']:,} bytes ({gib(cond['cache_bytes']):.3f} GiB). "
                 f"The GPU extraction stage took {extraction.get('wall_seconds', 0):.2f} s for "
                 f"{extraction.get('calls', 0)} calls. End-to-end extraction plus readback took "
                 f"{cond['wall_seconds']:.2f} s. Readback ran at {cond['readback_MiB_per_second']:.1f} MiB/s "
                 "including deserialization and device transfer. The optimizer uses in-memory reuse of loaded context maps.", ""]
    equivalence = read(RUN / "cache/layout_equivalence.json")
    if equivalence:
        text += ["", "A Vortex-small layout produced identical CPU batch tensors through the original loader and "
                 "the decoded cache for both stage pairs. Original decode took "
                 f"{equivalence['route']['old_decode_seconds']:.2f} / {equivalence['place']['old_decode_seconds']:.2f} s. "
                 f"Cache open took {1000*equivalence['route']['cache_open_seconds']:.2f} / "
                 f"{1000*equivalence['place']['cache_open_seconds']:.2f} ms in that check.", ""]
    text += ["## Protocol and inference boundary", "",
             "The protocol fixes width 64, seed 42, 15 epochs, Adam at 0.001, "
             "Huber delta 1 on train-median-scaled log1p delays and 32,768-edge decoder chunks. "
             "B–D used two bidirectional message-passing layers. Decoder parameter counts differ with context width. "
             "Each epoch evaluates the fixed Vortex-small split for validation Huber loss. Minimum validation loss "
             "selects the checkpoint, with equal losses retaining the earlier checkpoint. All methods use the same "
             "layout order and supervision for their graph/label pair. Finite all-zero vectors are included in training "
             "and primary reporting. The four SDF delay columns are early rise, late rise, early fall and late fall.", "",
             "Route → route is a post-route graph proxy. Place → route matches placement and route arcs by normalized "
             "driver/sink name, using shared pin positions with unverified stage provenance. Full N14 context includes "
             "GR utilization and eGR overflow, so the supplementary comparison measures placement topology with that "
             "context and shared geometry. The alignment ablation periodically rolls the maps by the same "
             "deterministic normalized shift at every scale. A prospective placement-only interpretation requires placement-stage pin "
             "coordinates and placement-available inputs. The observed pin bounding box approximates the raster frame. "
             "The provenance of the frozen conditioner's training split remains unverified.", ""]
    if coord:
        for split in ("train", "val", "test"):
            group = [r for r in coord["layouts"] if r["split"] == split]
            matches = sum(r["best"]["axis_order"] == "xy" and not r["best"]["flip_x"] and not r["best"]["flip_y"] for r in group)
            text.append(f"- {split} orientation audit favored XY with no flips on {matches}/{len(group)} layouts.")
        text.append("")
    text += ["Each table cell with a pair is micro / equal-layout macro. MAE and RMSE are in ps below. "
             "Linked timing summaries retain ns and per-column metrics. R² is dimensionless. Top-1% recall ranks "
             "per-layout true and predicted means across valid columns. Micro recall pools hits and k across layouts.", ""]
    for stage, title in (("route", "Route → route"), ("place", "Place → route")):
        text += [f"## {title}", "",
                 "| Group | Val-selected epoch | Val Huber | MAE ps | RMSE ps | R² | Top-1% recall | Train min | Test min | Parameters |",
                 "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for name in (n for n in RUNS if n.startswith(stage + "/")):
            r = results[name]
            t = training.get(name) or (training.get("route/D_all", {}) if "shuffled" in name else {})
            if r:
                m = r["metrics"]["overall"]
                text.append(f"| {LABELS[name]} | {r['checkpoint_epoch']} | {cell(t.get('best_val_loss'),6)} | "
                            f"{pair(m,'mae_ps')} | {pair(m,'rmse_ps')} | {pair(m,'r2')} | {pair(m,'top1_recall')} | "
                            f"{'shared' if 'shuffled' in name else cell(t.get('train_wall_seconds',0)/60,2)} | "
                            f"{r['eval_wall_seconds']/60:.2f} | {t.get('model_parameters',0):,} |")
            else:
                text.append(f"| {LABELS[name]} | Pending | — | — | — | — | — | — | — | — |")
        range_audit = read(RUN / "runs/route/A/test/export_range_audit.json") if stage == "route" else {}
        if range_audit:
            text += ["", f"The geometry MLP reached {range_audit['max_pred_ns']:.3f} ns on a held-out arc "
                     f"with driver fanout {range_audit['max_arc']['fanout']:,}. The largest held-out target was "
                     f"{range_audit['max_true_ns']:.3f} ns. These values are in the verified export."]
        text += ["", "| Group | Scope | Valid scalar labels | MAE ps | RMSE ps | R² | Top-1% recall |",
                 "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
        for name in (n for n in RUNS if n.startswith(stage + "/") and results[n]):
            for scope in SCOPES:
                m = results[name]["metrics"][scope]
                text.append(f"| {LABELS[name]} | {scope} | {m['micro']['valid_labels']:,} | "
                            f"{pair(m,'mae_ps')} | {pair(m,'rmse_ps')} | {pair(m,'r2')} | {pair(m,'top1_recall')} |")
        text += [""]
        if stage == "place":
            dir = RUN / "runs/place/B"
            train = dir / "train/training_stage_coverage.csv"
            testpath = dir / "test/evaluation_stage_coverage.csv"
            text += ["| Split | Place arcs | Route arcs | Matched | Place only | Route only | Missing coordinates | "
                     "Matched missing coordinates | Supervised |",
                     "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
            for split, values in (("train", aggregates(train) if train.is_file() else []),
                                  ("val", cross_val_coverage()),
                                  ("test", aggregates(testpath) if testpath.is_file() else [])):
                if values:
                    text.append("| " + " | ".join([split, *(f"{v:,}" for v in values)]) + " |")
            text += [""]
    text += ["## Verification", ""]
    if verification:
        text += ["| Run | Exported arcs | Valid scalar labels | Maximum metric discrepancy |",
                 "| --- | ---: | ---: | ---: |"]
        for name, item in verification.items():
            text.append(f"| {name} | {item['arcs']:,} | {item['valid_labels']:,} | {item['max_abs_metric_diff']:.3g} |")
        text += ["", "Independent recomputation compared per-layout, pooled and equal-layout metrics and checked exact "
                 "arc, geometry, target and mask identity across runs of each stage pair. The verifier checked "
                 "all 15-epoch budgets, common hyperparameters, and selection by minimum validation loss.", ""]
    input_audit = read(RUN / "input_sha256_audit.json")
    if input_audit:
        text += [f"An independent manifest pass read and SHA-256 verified all "
                 f"{input_audit['timing_npz_files']:,} extracted timing NPZs and "
                 f"{input_audit['raster_files']} rasters ({input_audit['verified_bytes']:,} bytes).", ""]
    if gpu:
        text += [f"All {len(gpu['jobs'])} CUDA PIDs were observed only on physical GPU 1 across {gpu['snapshots']:,} "
                 f"compute-app snapshots. GPU 0 recorded {gpu['gpu0_ours']} Phase 3A process observations. "
                 f"Peak sampled job memory was {gpu['peak_job_memory_mib']:,} MiB.", ""]
    if git_exit is not None:
        text += [f"`git diff --exit-code HEAD --` returned **{git_exit}**.", ""]
    if complete:
        allocated = subprocess.check_output(["du", "-s", "-B1", str(ROOT / "n14_data"), str(RUN)], text=True)
        apparent = subprocess.check_output(["du", "-s", "--apparent-size", "-B1", str(ROOT / "n14_data"), str(RUN)], text=True)
        text += ["| Phase 3A area | Allocated bytes | Apparent bytes |", "| --- | ---: | ---: |"]
        for line, logical in zip(allocated.splitlines(), apparent.splitlines()):
            n, path = line.split("\t")
            a, _ = logical.split("\t")
            text.append(f"| `{Path(path).name}` | {int(n):,} | {int(a):,} |")
        text += [""]
    text += ["## Next acquisition decision", ""]
    if complete:
        fitted = ["route/A", "route/B", "route/C", "route/D_c64", "route/D_all"]
        baseline = min(fitted[:3], key=lambda k: results[k]["metrics"]["overall"]["macro_per_layout"]["mae_ps"])
        learned = min(fitted[3:], key=lambda k: results[k]["metrics"]["overall"]["macro_per_layout"]["mae_ps"])
        diff, low, high, wins, count = paired_difference(learned, baseline)
        shuffle, slo, shi, _, _ = paired_difference("route/D_all", "route/D_shuffled")
        text += [f"{LABELS[learned]} minus {LABELS[baseline]} yielded {diff:+.3f} ps equal-layout MAE across "
                 f"{count} NVDLA-small groups ({wins} layout wins, paired layout bootstrap 95% interval "
                 f"{low:+.3f} to {high:+.3f} ps). Aligned D-all minus shuffled D-all was {shuffle:+.3f} ps "
                 f"({slo:+.3f} to {shi:+.3f} ps). The intervals describe sensitivity to these held-out layouts.",
                 ""]
        b = results["route/B"]["metrics"]
        all_scales = results["route/D_all"]["metrics"]
        text += [f"Compared with graph-only B, D-all changed the positive-delay MAE from "
                 f"{b['positive_delay']['micro']['mae_ps']:.3f} to {all_scales['positive_delay']['micro']['mae_ps']:.3f} ps, "
                 f"long-wire MAE from {b['long_wire']['micro']['mae_ps']:.3f} to "
                 f"{all_scales['long_wire']['micro']['mae_ps']:.3f} ps, and high-fanout MAE from "
                 f"{b['high_fanout']['micro']['mae_ps']:.3f} to {all_scales['high_fanout']['micro']['mae_ps']:.3f} ps.", ""]
        if high < 0 and shi < 0:
            text += ["Proceed to the incremental RISCY and RISCY-FPU coverage audit and the registered three-seed "
                     "proxy benchmark. The one-seed, one-test-family result supports testing generalization across families.", ""]
        else:
            text += ["Defer the additional archive transfer for now. This pilot has yet to show both a stable "
                     "conditioner gain against the strongest baseline and a stable alignment effect. "
                     "Use the existing cohorts to diagnose the limiting comparison before allocating the full multi-family budget.", ""]
        rate = download["wall_seconds"] / 3600 / 31.59
        audit = (archive["audit_wall_seconds"] + archive["extraction_wall_seconds"]) / 3600 / 31.59 * 98.19
        train_h = sum(training[k]["training_only_seconds"] * (256 / 96) + training[k]["validation_seconds"]
                      + max(0, training[k]["train_wall_seconds"] - training[k]["loop_wall_seconds"]) for k in fitted) * 3 / 3600
        test_h = sum(results[k]["eval_wall_seconds"] for k in fitted) * 3 / 3600
        decode_h = cache["Train"]["wall_seconds"] / 3600 * 160 / 96
        verify_h = sum(x["verification_seconds"] for x in verification.values()) * 15 / len(RUNS) / 3600
        cond_h = cond["wall_seconds"] / 3600 * 160 / 179
        total = 98.19 * rate + audit + train_h + test_h + decode_h + verify_h + cond_h
        text += [f"At the measured Phase 3A rates, 98.19 GiB of additional archive transfer and LFS verification "
                 f"would take about {98.19*rate:.2f} h, additional stream audits/extraction {audit:.2f} h, "
                 f"incremental decoded and conditioner caches {decode_h + cond_h:.2f} h, five model configurations "
                 f"× three seeds of training/validation on 256 train groups {train_h:.2f} h, and 15 test "
                 f"evaluations plus verification {test_h + verify_h:.2f} h. The serial estimate is "
                 f"**{total:.1f} h**, subject to mirror throughput, added-family graph sizes and eligible group counts.", ""]
    else:
        text += ["The transfer recommendation and measured full-benchmark projection are pending completion of the "
                 "aligned, shuffled and baseline runs. The remaining timing transfer budget is 98.19 GiB.", ""]
    text += ["## Evidence", "",
             "Remote paths are relative to `reproduction/timing/phase3_zero_riscy/` on gpu03.", "",
             "- `zero_riscy_coverage.csv`, `zero_riscy_archive_members.csv` and `zero_riscy_archive_summary.json` hold the split, archive and release audit.",
             "- `train_manifest.csv`, `val_manifest.csv`, `test_manifest.csv` and `cohort_coverage.csv` fix the cohorts and data hashes. `input_sha256_audit.json` records their verification.",
             "- `export_pilot/verification.json`, `cache/` and `coordinate_audit.json` hold export, cache and orientation evidence.",
             "- `runs/<stage>/<group>/{train,test}/` holds selection metadata, coverage, per-layout metrics and prediction files.",
             "- `verification.json`, `gpu_audit.json`, `runs/jobs.tsv`, `runs/gpu_compute.csv` and `git_diff_exit.txt` hold independent checks.", ""]
    return "\n".join(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stdout", action="store_true")
    args = parser.parse_args()
    result = render()
    if args.stdout:
        print(result)
    else:
        (RUN / "phase3a_zeroriscy_report.md").write_text(result)


if __name__ == "__main__":
    main()
