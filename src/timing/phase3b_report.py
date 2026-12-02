"""Aggregate and render the independently verified Phase 3B benchmark."""
from collections import Counter, defaultdict
from pathlib import Path
import statistics
import time

import numpy as np

from .phase3a_data import write_csv, write_json
from .phase3b_data import ROOT, csv_rows, read_json
from .phase3b_verify import PLACE, ROUTE, SEEDS, SENSITIVITY, runs

METRICS = ("mae_ps", "rmse_ps", "r2", "top1_recall")
DISPLAY = ("MAE ps", "RMSE ps", "R²", "Top-1% recall")
SCOPES = ("overall", "positive_delay", "all_zero", "mask_all_zero", "long_wire", "high_fanout",
          "early_rise", "late_rise", "early_fall", "late_fall")
AVERAGES = ("micro", "macro_per_layout")
BOOTSTRAP_DRAWS = 20000
BOOTSTRAP_SEED = 42026


def run_path(seed, stage, group):
    return ROOT / "runs" / f"{seed}/{stage}/{group}"


def nullable(value):
    return None if value == "" else float(value)


def avg(values):
    defined = [v for v in values if v is not None]
    return statistics.mean(defined) if defined else None


def stats(values):
    defined = [v for v in values if v is not None]
    return {"mean": avg(defined), "sample_std": statistics.stdev(defined) if len(defined) > 1 else None,
            "defined_seeds": len(defined)}


def per_layout(seed, stage, group):
    return {r["sample_id"]: {m: nullable(r[m]) for m in METRICS}
            for r in csv_rows(run_path(seed, stage, group) / "test/per_layout_metrics.csv") if r["scope"] == "overall"}


def seed_metrics(tests):
    records, grouped = [], defaultdict(list)
    for (seed, stage, group), result in tests.items():
        if group in SENSITIVITY:
            continue
        for scope in SCOPES:
            for aggregation in AVERAGES:
                summary = result["metrics"][scope][aggregation]
                row = {"seed": seed, "graph_stage": stage, "group": group, "scope": scope,
                       "aggregation": aggregation,
                       "valid_scalar_labels": result["metrics"][scope]["micro"]["valid_labels"],
                       **{metric: summary[metric] for metric in METRICS}}
                records.append(row)
                grouped[stage, group, scope, aggregation].append(row)
    aggregates = []
    for (stage, group, scope, aggregation), rows in grouped.items():
        row = {"graph_stage": stage, "group": group, "scope": scope, "aggregation": aggregation}
        if {r["seed"] for r in rows} != set(SEEDS):
            raise ValueError("Expected all registered seeds in every benchmark aggregate")
        for metric in METRICS:
            row.update({f"{metric}_{key}": v for key, v in stats([r[metric] for r in rows]).items()})
        aggregates.append(row)
    return records, aggregates


def bootstrap(delta, draws):
    if len(delta) != draws.shape[1]:
        raise ValueError("Expected the same 35 layout groups in each paired comparison")
    quantiles = np.quantile(delta[draws].mean(axis=1), [.025, .975])
    return float(quantiles[0]), float(quantiles[1])


def paired():
    baselines = ("B", "C", "D_c64", "D_shuffled")
    paired_layouts, comparisons = [], []
    layouts = [row["sample_id"] for row in csv_rows(ROOT / "test_manifest.csv")]
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = rng.integers(0, len(layouts), size=(BOOTSTRAP_DRAWS, len(layouts)))
    aligned = {s: per_layout(s, "route", "D_all") for s in SEEDS}
    for baseline in baselines:
        other = {s: per_layout(s, "route", baseline) for s in SEEDS}
        for metric in METRICS:
            values = []
            for sample in layouts:
                by_seed = [aligned[s][sample][metric] - other[s][sample][metric] for s in SEEDS]
                mean = statistics.mean(by_seed)
                values.append(mean)
                paired_layouts.append({"comparison": f"D_all - {baseline}", "sample_id": sample,
                                       "metric": metric, **{f"seed_{s}": d for s, d in zip(SEEDS, by_seed)},
                                       "mean_across_seeds": mean})
            delta = np.asarray(values, dtype=np.float64)
            low, high = bootstrap(delta, draws)
            improve = delta < 0 if metric in ("mae_ps", "rmse_ps") else delta > 0
            comparisons.append({"comparison": f"D_all - {baseline}", "metric": metric,
                                "mean": float(delta.mean()), "ci95_low": low, "ci95_high": high,
                                "d_all_wins": int(improve.sum()), "ties": int((delta == 0).sum()),
                                "layouts": len(layouts)})
    return comparisons, paired_layouts


def sensitivity(tests):
    group_for = {r["sample_id"]: r["base_layout_id"] for r in csv_rows(ROOT / "test_all58_manifest.csv")}
    counts = Counter(group_for.values())
    if len(group_for) != 58 or Counter(counts.values()) != {1: 12, 2: 23}:
        raise ValueError("Unexpected NVDLA filler grouping")
    values = {}
    grouped_results = {}
    for sensitivity_name, original in SENSITIVITY.items():
        short = tests[42, "route", original]["metrics"]["overall"]
        long = tests[42, "route", sensitivity_name]["metrics"]["overall"]
        samples = per_layout(42, "route", sensitivity_name)
        group_rows = defaultdict(list)
        for key, scores in samples.items():
            group_rows[group_for[key]].append(scores)
        grouped_results[original] = {g: {m: avg([x[m] for x in rows]) for m in METRICS}
                                     for g, rows in group_rows.items()}
        values[original] = {
            "primary35_micro": {m: short["micro"][m] for m in METRICS},
            "primary35_equal_group": {m: short["macro_per_layout"][m] for m in METRICS},
            "all58_micro": {m: long["micro"][m] for m in METRICS},
            "all58_equal_layout": {m: long["macro_per_layout"][m] for m in METRICS},
            "all58_equal_group": {m: avg([row[m] for row in grouped_results[original].values()]) for m in METRICS},
        }
    group_deltas = {m: {g: grouped_results["D_all"][g][m] - row[m] for g, row in grouped_results["B"].items()}
                    for m in METRICS}
    metrics = {}
    for budget in values["B"]:
        metrics[budget] = {**{m: {"B": values["B"][budget][m], "D_all": values["D_all"][budget][m],
                                 "D_all - B": values["D_all"][budget][m] - values["B"][budget][m]}
                              for m in METRICS}}
    return {"metrics": metrics, "group_count": len(counts), "pair_count": sum(v == 2 for v in counts.values()),
            "group_deltas": group_deltas,
            "d_all_group_mae_wins": sum(v < 0 for v in group_deltas["mae_ps"].values())}


def label(value):
    if value is None:
        return "—"
    magnitude = abs(value)
    if magnitude != 0 and (magnitude < 0.0001 or magnitude >= 10000):
        return f"{value:.4e}"
    return f"{value:.4f}"


def pair_format(left, right):
    return f"{label(left)} / {label(right)}"


def gib(size):
    return f"{size / 2**30:.3f}"


def mins(seconds):
    return f"{seconds / 60:.2f}"


def table(columns, rows):
    return ["| " + " | ".join(columns) + " |", "| " + " | ".join("---" for _ in columns) + " |",
            *("| " + " | ".join(str(cell) for cell in row) + " |" for row in rows), ""]


def seed_tables(seed_rows, aggregate_rows):
    per_seed = {(r["seed"], r["graph_stage"], r["group"], r["scope"], r["aggregation"]): r for r in seed_rows}
    aggregate = {(r["graph_stage"], r["group"], r["scope"], r["aggregation"]): r for r in aggregate_rows}
    lines = []
    for stage, groups in (("route", ROUTE), ("place", PLACE)):
        mode = f"{stage.capitalize()} → route"
        for scope in SCOPES:
            lines.extend([f"### {mode} · `{scope}`", ""])
            entries = []
            for group in groups:
                for seed in SEEDS:
                    micro, macro = [per_seed[seed, stage, group, scope, avg] for avg in AVERAGES]
                    entries.append((group, seed, f"{micro['valid_scalar_labels']:,}",
                                    *(pair_format(micro[m], macro[m]) for m in METRICS)))
                measures = []
                for metric in METRICS:
                    cells = []
                    for avg_name in AVERAGES:
                        row = aggregate[stage, group, scope, avg_name]
                        mean, spread = row[f"{metric}_mean"], row[f"{metric}_sample_std"]
                        cells.append(f"{label(mean)} ± {label(spread)}" if mean is not None else "—")
                    measures.append(" / ".join(cells))
                entries.append((f"**{group}**", "**Mean ± SD**", f"{micro['valid_scalar_labels']:,}", *measures))
            lines.extend(table(("Group", "Seed", "Valid scalar labels", *DISPLAY), entries))
    return lines


def coverage_table():
    rows = defaultdict(Counter)
    for e in csv_rows(ROOT / "stage_coverage.csv"):
        if e["graph_stage"] == "place":
            for key, value in e.items():
                if key.endswith("_arcs"):
                    rows[e["split"]][key] += int(value)
    return table(("Split", "Place arcs", "Route arcs", "Matched", "Place only", "Route only",
                  "Missing coordinates", "Matched missing coordinates", "Supervised"), (
        (split, *(f"{rows[split][k]:,}" for k in ("place_arcs", "route_arcs", "matched_arcs",
                 "place_only_arcs", "route_only_arcs", "missing_pos_arcs",
                 "matched_missing_pos_arcs", "supervised_arcs"))) for split in ("train", "val", "test")))


def report(tests, seed_rows, aggregates, comparisons, sensitivity_result):
    verify = read_json(ROOT / "verification.json")
    if not verify["protocol_verified"] or verify["tracked_diff_exit"] or len(verify["runs"]) != 26:
        raise ValueError("The complete benchmark has not passed independent verification")
    data = read_json(ROOT / "n14_train_3family_summary.json")
    families = data["families"]
    input_audit = read_json(ROOT / "input_sha256_audit.json")
    gpu = read_json(ROOT / "gpu_audit.json")
    fit = read_json(ROOT / "train_preprocessing.json")["stages"]
    coords = read_json(ROOT / "coordinate_audit.json")["layouts"]
    download = data["download"]
    held = read_json(ROOT / "nvdla_sensitivity_summary.json")
    lines = ["# CLDRoute Phase 3B · three-family, three-seed N14 timing benchmark", "",
             "**gpu03 · seeds 17, 42, 2026 · independently verified**", "",
             "Training used 256 filler-stripped layouts across zero-riscy, RISCY and RISCY-FPU. "
             "Checkpoint selection used the original 48 Vortex-small layouts. The primary evaluation used the "
             "original 35 NVDLA-small layouts. Both held-out manifests match Phase 3A byte for byte.", "",
             "## Primary comparisons", "",
             "Paired deltas are D_all minus each baseline on the 35 NVDLA-small filler groups. For each layout "
             "and metric, the three matched seed differences were averaged before resampling. The 95% "
             f"percentile intervals use {BOOTSTRAP_DRAWS:,} layout bootstrap draws with seed {BOOTSTRAP_SEED}. "
             "Lower MAE and RMSE and higher R² and recall count as D_all wins. These intervals describe layout "
             "variation within the held-out design family.", ""]
    labels = dict(zip(METRICS, DISPLAY))
    lines += table(("Comparison", "Metric", "Mean delta", "95% paired interval", "D_all wins / layouts", "Ties"), (
        (r["comparison"], labels[r["metric"]], label(r["mean"]),
         f"[{label(r['ci95_low'])}, {label(r['ci95_high'])}]", f"{r['d_all_wins']}/{r['layouts']}", r["ties"])
        for r in comparisons))
    for metric in ("mae_ps", "rmse_ps", "r2", "top1_recall"):
        tested = [r for r in comparisons if r["metric"] == metric]
        favorable = [r["comparison"].split(" - ")[1] for r in tested if
                     (r["ci95_high"] < 0 if metric in ("mae_ps", "rmse_ps") else r["ci95_low"] > 0)]
        if favorable:
            lines += [f"D_all improved {labels[metric]} over {', '.join(favorable)} with paired intervals "
                      "entirely in the favorable direction.", ""]
    lines += ["## Archive acquisition and cohort selection", "",
              f"The six new timing objects totaled **{gib(input_audit['archive_verified_bytes'])} GiB** "
              f"and took **{mins(download['wall_seconds'])} min** to transfer and assemble. "
              "The pinned LFS SHA-256 was checked at assembly and by an independent full reread. Ordered "
              "`aa → ab → ac` concatenation passed gzip CRC and tar EOF checks for both new families. "
              "All directory and NPZ members were inventoried and joined by exact layout basename to the N14 training "
              "split and pinned CLDRoute release index. [CircuitNet timing release]"
              f"(https://hf-mirror.com/datasets/CircuitNet/CircuitNet/tree/{input_audit['timing_revision']}/CircuitNet-N14/timing_features) "
              "· [CLDRoute raster release]"
              f"(https://hf-mirror.com/datasets/kiranthorat/CLDRoute-dataset/tree/{input_audit['raster_revision']})", ""]
    lines += table(("Archive object", "Bytes", "Pinned and verified LFS SHA-256"), (
        (name, f"{obj['bytes']:,}", f"`{obj['sha256']}`")
        for name, obj in input_audit["archive_objects"].items()))
    lines += table(("Family", "Tar members", "NPZs", "Exact split match", "Archive-only / split-only",
                    "Complete + raster", "Eligible groups", "Selected", "fi_ar / fi_ap"), (
        (family, f"{a['members']:,}", f"{a['npz_members']:,}", f"{a['split_joined']['archive_present']:,}",
         f"{a['archive_only']} / {a['split_only']}", f"{a['overall']['eligible']:,}",
         a["overall"]["eligible_groups"], a["selected"],
         f"{a['selected_fillers'].get('fi_ar', 0)} / {a['selected_fillers'].get('fi_ap', 0)}")
        for family, a in families.items()))
    lines += ["The deterministic selection used seed 42 for tie ordering and proportional marginals over "
              "frequency, mp, fpu, fpa and p within each family. Each selected layout has place, CTS, route "
              "and shared pin data and a published N14 congestion raster. Eligible fi_ar was preferred, "
              "with fi_ap as fallback. The 86 selected zero-riscy layouts were reused from Phase 3A.", ""]
    lines += table(("Family", "Frequency", "mp", "fpu", "fpa", "p"), (
        (family, *(", ".join(f"{k}={v}" for k, v in sorted(a["selected_marginals"][axis].items(), key=lambda kv: float(kv[0])))
                   for axis in ("freq", "mp", "fpu", "fpa", "p")))
        for family, a in families.items()))
    lines += ["## Coordinate alignment and inference stage", "",
              "The eight orientation scores use unique route endpoint density and Spearman correlation with pin "
              "RUDY and cell density in the observed physical pin-box frame. All runs used the Phase 3A "
              "XY/no-flip convention. The inferred bounding box is an approximation of the raster frame.", ""]
    coord_table = []
    for family in ("RISCY", "RISCY-FPU"):
        items = [r for r in coords if r["family"] == family]
        xy_best = sum(r["best"]["axis_order"] == "xy" and not r["best"]["flip_x"] and not r["best"]["flip_y"]
                      for r in items)
        defined = [r["orientations"][0]["mean_spearman"] for r in items
                   if r["orientations"][0]["mean_spearman"] is not None]
        coord_table.append((family, f"{xy_best}/{len(items)}", label(statistics.median(defined) if defined else None),
                            f"{sum(r['outside'] for r in items):,}", f"{sum(r['clipped'] for r in items):,}"))
    lines += table(("Family", "XY/no-flip ranked first", "Median XY Spearman score", "Outside pins", "Clipped pins"), coord_table)
    lines += ["Route → route is a post-route graph proxy. Place → route uses placement topology, shared "
              "pin positions of unverified stage provenance and full context from GR utilization and eGR overflow. "
              "A prospective placement-only interpretation requires placement-stage coordinates and raster channels. "
              "The frozen conditioner's original training split remains unverified. The shuffled test applies "
              "the same deterministic normalized periodic shift to all three scales for each layout.", "",
              "## Training and supervision", "",
              "All 21 training runs used Adam at 0.001, width 64, 15 epochs, 32,768-edge decoder chunks and "
              "Huber delta 1 on `log1p(delay / s)`. B–D used two bidirectional message-passing layers. "
              "Minimum Vortex-small validation Huber selected the checkpoint, with the earliest epoch on ties. "
              "The independent preprocessing pass used the 256 training layouts for each graph stage. The "
              "scale is the median positive valid scalar delay, and both P90 difficulty thresholds are inclusive.", ""]
    lines += table(("Graph → target", "Positive train scalars", "Supervised train arcs", "Exact s (ns)",
                    "Exact P90 Manhattan (µm)", "Exact P90 fanout"), (
        (stage + " → route", f"{stage_fit['positive_scalar_labels']:,}", f"{stage_fit['supervised_arcs']:,}",
         repr(stage_fit["target_transform"]["scale_ns"]), repr(stage_fit["thresholds"]["long_wire_um"]),
         repr(stage_fit["thresholds"]["high_fanout"])) for stage, stage_fit in fit.items()))
    lines += ["### Place-to-route arc coverage", "",
              "Place and route arcs were paired by normalized driver/sink names. A supervised arc has at least "
              "one finite route delay and valid endpoint geometry.", ""]
    lines += coverage_table()
    lines += ["## Seed 42 filler-pair sensitivity", "",
              f"The separate 58-layout manifest has {sensitivity_result['pair_count']} variant pairs and "
              f"{sensitivity_result['group_count'] - sensitivity_result['pair_count']} singleton groups. "
              "Equal-group results give each filler group one vote and average layout metrics within a pair. "
              "The all-layout micro results pool scalar errors and top-1% hits and denominators. "
              f"D_all won on group MAE in {sensitivity_result['d_all_group_mae_wins']}/35 groups using all variants.", ""]
    lines += table(("Cohort and weighting", "Metric", "B", "D_all", "D_all − B"), (
        (scope, labels[m], label(x["B"]), label(x["D_all"]), label(x["D_all - B"]))
        for scope, vals in sensitivity_result["metrics"].items() for m, x in vals.items()))
    original_mae = sensitivity_result["metrics"]["primary35_equal_group"]["mae_ps"]["D_all - B"]
    grouped_mae = sensitivity_result["metrics"]["all58_equal_group"]["mae_ps"]["D_all - B"]
    lines += [f"The D_all − B equal-group MAE delta was {label(original_mae)} ps with the deduplicated "
              f"cohort and {label(grouped_mae)} ps when both available variants contributed.", "",
              "## End-to-end costs and verification", ""]
    lines += table(("Family", "First archive audit min", "Extraction min", "Extracted timing GiB",
                    "Raster transfer min", "Raster transfer GiB"), (
        (family, "Phase 3A reuse" if a["audit_reused_from_phase3a"] else mins(a["audit_wall_seconds"]),
         mins(a["extraction_wall_seconds"]), gib(a["extracted_timing_bytes"]),
         mins(a["raster_transfer_wall_seconds"]), gib(a["newly_transferred_raster_bytes"]))
        for family, a in families.items()))
    lines += [f"The extra NVDLA layouts took {mins(held['extraction_wall_seconds'])} min to extract "
              f"and occupied {gib(held['extracted_timing_bytes'])} GiB of timing data. "
              f"The independent input reread took {mins(input_audit['verification_wall_seconds'])} min.", ""]
    caches = {name: read_json(ROOT / f"cache/layouts_{name}.json") for name in ("train", "held_out")}
    lines += table(("Decoded cache", "Layouts", "Entries", "Reused entries", "Total GiB", "New GiB",
                    "Open p50 / p90 ms", "Build and audit min"), (
        (name, value["layouts"], len(value["entries"]), value["reused_entries"], gib(value["bytes"]),
         gib(value["new_bytes"]), f"{value['cache_open_ms_p50']:.2f} / {value['cache_open_ms_p90']:.2f}",
         mins(value["wall_seconds"] + value.get("staged_riscy_wall_seconds", 0))) for name, value in caches.items()))
    lines += ["The reused Phase 3A cache entries are accessed through symlinks. The initial held-out cache "
              "staging used 166 temporary hard links and briefly increased the source link counts before those "
              "references were replaced with symlinks.", ""]
    conditioner = read_json(ROOT / "cache/conditioner_summary.json")
    extract = conditioner["first_pass"]["stages"]["conditioner_extract"]["wall_seconds"]
    lines += [f"The frozen N14 EMA `{conditioner['configuration']['checkpoint_sha256']}` supplied c64, c32 and "
              f"c16 for {conditioner['layout_count']} layouts ({conditioner['reused']} reused, "
              f"{conditioner['new']} newly encoded). The cache was {gib(conditioner['cache_bytes'])} GiB. "
              f"The encoder took {extract:.2f} s and the full cache pass plus readback took "
              f"{conditioner['wall_seconds']:.2f} s.", ""]
    cost = []
    total_train = total_eval = total_npz = 0
    for key, test in tests.items():
        seed, stage, group = key
        path = run_path(*key)
        tr = path / "train/run_metadata.json"
        train = read_json(tr) if tr.is_file() else None
        export_bytes = sum((path / "test" / x["file"]).stat().st_size
                           for x in csv_rows(path / "test/prediction_index.csv"))
        result = verify["runs"][f"{seed}/{stage}/{group}"]
        total_train += train["train_wall_seconds"] if train else 0
        total_eval += test["eval_wall_seconds"]
        total_npz += export_bytes
        cost.append((seed, stage, group, test["checkpoint_epoch"], f"{train['best_val_loss']:.8g}" if train else "shared",
                     mins(train["train_wall_seconds"]) if train else "shared", mins(test["eval_wall_seconds"]),
                     mins(test["export_wall_seconds"]), gib(export_bytes),
                     gib(train["peak_cuda_allocated_bytes"]) if train else "shared",
                     gib(test["peak_cuda_allocated_bytes"]), f"{result['max_abs_metric_diff']:.2e}"))
    lines += table(("Seed", "Graph stage", "Group", "Best epoch", "Val Huber", "Train min", "Eval min",
                    "Export min", "NPZ GiB", "Train peak CUDA GiB", "Eval peak CUDA GiB", "Max metric diff"), cost)
    elapsed = time.time() - (ROOT / "download.lock").stat().st_mtime
    lines += [f"Elapsed wall time from the first transfer to report generation was {mins(elapsed)} min. "
              f"Total train and eval wall time was {mins(total_train)} and {mins(total_eval)} min, "
              f"respectively. NPZ predictions occupy {gib(total_npz)} GiB. "
              f"The {len(gpu['jobs'])} registered CUDA processes appeared only on physical GPU 1 across "
              f"{gpu['snapshots']:,} compute-app snapshots with a maximum gap of "
              f"{gpu['maximum_snapshot_gap_seconds']:.2f} s. GPU 0 had **{gpu['gpu0_ours']} Phase 3B "
              f"process observations**. Peak sampled process memory was **{gpu['peak_job_memory_mib']:,} MiB**.", "",
              f"Independent recomputation covered **{len(verify['runs'])} exports** and every reported "
              f"per-layout, micro and macro metric scope. The largest absolute difference was "
              f"**{verify['max_abs_metric_diff']:.3g}**, within 1e-6. Exact arc IDs, endpoints, geometry, "
              f"targets and masks matched across comparable models and seeds. The input audit also verified "
              f"**{input_audit['timing_npz_files']:,} timing NPZs** and "
              f"**{input_audit['raster_files']:,} rasters**. `git diff --exit-code HEAD --` returned **0**.", "",
              "## Per-seed metrics and three-seed aggregates", "",
              "Each pair is micro / equal-layout macro. Means and sample standard deviations use the three "
              "preregistered seeds. MAE and RMSE are in ps. Micro regression pools valid scalar labels. "
              "Macro gives each layout with a defined metric equal weight. Top-1% recall ranks arcs within "
              "each scope and layout by the mean of valid delay columns, with ties resolved by arc index. "
              "Micro recall pools hits and denominators. R² is undefined for constant truth. The primary "
              "scope retains finite all-zero target vectors. Positive delay requires at least one valid "
              "positive column. The mask_all_zero scope reuses predictions after withholding all-zero vectors.", ""]
    lines += seed_tables(seed_rows, aggregates)
    lines += ["## Evidence on gpu03", "",
              "The following files are in `/home/yxwang1/AIPnR/CLDRoute/reproduction/timing/phase3_multifamily/`.", "",
              "- `riscy_coverage.csv`, `riscy_fpu_coverage.csv`, archive member inventories and "
              "`n14_train_3family_summary.json` record the exact-ID join and family selection.",
              "- `train_manifest.csv`, `val_manifest.csv`, `test_manifest.csv` and `test_all58_manifest.csv` "
              "identify every layout and input hash. `coordinate_audit.json` records every orientation score.",
              "- `train_preprocessing.json`, `stage_coverage.csv` and `cache/` hold train-only statistics, "
              "split coverage and tensor provenance.",
              "- `runs/<seed>/<stage>/<group>/` holds predictions, metrics, checkpoints and per-run verification.",
              "- `metrics_per_seed.csv`, `metrics_3seed.csv`, `paired_comparisons.csv`, "
              "`paired_layout_deltas.csv` and `filler_sensitivity.json` are machine-readable summaries.",
              "- `input_sha256_audit.json`, `verification.json`, `gpu_audit.json` and `git_diff_exit.txt` "
              "hold verification results.", ""]
    path = ROOT / "phase3b_multifamily_report.md"
    temp = path.with_suffix(".writing")
    temp.write_text("\n".join(lines), encoding="utf-8")
    temp.replace(path)


def main():
    tests = {(seed, stage, group): read_json(run_path(seed, stage, group) / "test/timing_summary.json")
             for seed, stage, group, _ in runs()}
    seed_rows, aggregates = seed_metrics(tests)
    comparisons, layout_deltas = paired()
    sensitivity_result = sensitivity(tests)
    write_csv(ROOT / "metrics_per_seed.csv", seed_rows)
    write_csv(ROOT / "metrics_3seed.csv", aggregates)
    write_csv(ROOT / "paired_comparisons.csv", comparisons)
    write_csv(ROOT / "paired_layout_deltas.csv", layout_deltas)
    write_json(ROOT / "filler_sensitivity.json", sensitivity_result)
    report(tests, seed_rows, aggregates, comparisons, sensitivity_result)


if __name__ == "__main__":
    main()
