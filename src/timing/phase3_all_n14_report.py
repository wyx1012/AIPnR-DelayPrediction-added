"""Write verified Item 2 Stage 1 and three-seed benchmark reports."""

import argparse
from collections import defaultdict
from math import fsum
import statistics

import numpy as np

from .phase3_all_n14_data import ROOT, manifest_path, read_json
from .phase3_all_n14_run import FAMILIES, MODELS, SEEDS, SWEEP
from .phase3_fusion_run import check_diff, rows_from
from .evaluate import METRICS
from .phase3a_data import write_csv
from .phase3a_verify import MICRO_TOTALS, metrics as micro_metrics, output_identity
from .phase3b_report import (BOOTSTRAP_DRAWS, BOOTSTRAP_SEED, DISPLAY, METRICS as DISPLAY_METRICS,
                             avg, bootstrap, nullable, stats)

GIB = 2**30
SCOPES = ("overall", "positive_delay", "long_wire", "high_fanout")
AVERAGES = ("micro", "macro_per_layout")
SPLITS = {"val_2fam": ("val", 79), "test_3fam": ("test", 105)}
COMPARISONS = (
    ("C", "B"), ("D_c64", "B"), ("D_all", "B"), ("D_c64", "C"), ("D_all", "C"),
    ("CD_c64_proj", "B"), ("CD_c64_proj", "C"), ("CD_c64_proj", "D_c64"), ("CD_c64_proj", "D_all"),
    ("E_cd_gen", "B"), ("E_cd_gen", "C"), ("E_cd_gen", "D_c64"), ("E_cd_gen", "D_all"),
    ("E_cd_gen", "CD_c64_proj"),
)


def table(headings, rows):
    return ["| " + " | ".join(headings) + " |",
            "| " + " | ".join("---" for _ in headings) + " |",
            *("| " + " | ".join(map(str, row)) + " |" for row in rows), ""]


def publish(name, lines):
    output = ROOT / name
    temporary = output.with_suffix(".writing")
    temporary.write_text("\n".join(lines) + "\n", encoding="utf-8")
    temporary.replace(output)


def stage1_report(verified):
    groups = verified["coverage"]
    maps = verified["group_e"]
    gpu = verified["gpu"]
    cache = verified["conditioner"]
    smoke = verified["runs"].values()
    results = [{k: v for k, v in row.items() if k not in ("output_identity", "log")} for row in smoke]
    write_csv(ROOT / "smoke_timing_vram.csv", results)
    lines = ["# CLDRoute N14 held-out timing benchmark Stage 1", "",
             f"The working tree passed the tracked-file diff check. Across {gpu['snapshots']:,} "
             "GPU process snapshots there were zero compute observations on GPU 0.", "",
             "The smoke evaluated the largest route graph by arc count from each new family using "
             "the six frozen seed-42 checkpoints. Validation layouts include the original "
             "checkpoint-selection cohort from Phase 3B.", "",
             "## Verified timing archives", ""]
    lines += table(("Object", "Exact bytes", "SHA-256"), (
        (obj["filename"], f"{obj['bytes']:,}", f"`{obj['lfs_sha256']}`")
        for group in groups.values() if group["gzip_crc_tar_eof_verified_this_stage"]
        for obj in group["archive_objects"]))
    lines += ["All three streams passed gzip CRC and tar end-of-archive validation. The two nvdla-large "
              "parts were read in aa/ab order.", "", "## Cohort coverage", ""]
    lines += table(("Family", "Split", "Split rows", "Timing archive IDs", "Eligible variants",
                    "Selected layouts", "fi_ar", "fi_ap"), (
        (family, group["split"], group["split_count"], group["archive_present"], group["eligible"],
         group["selected"], group["selected_fillers"].get("fi_ar", 0), group["selected_fillers"].get("fi_ap", 0))
        for family, group in groups.items()))
    for family, group in groups.items():
        excluded = ", ".join(f"{reason} ({count})" for reason, count in group["exclusion_reasons"].items())
        origins = ", ".join(f"{origin} ({count})" for origin, count in group["raster_origins"].items())
        lines += [f"- **{family}** verified {group['routing_sha256_verified']} eligible raster hashes. "
                  f"Raster sources were {origins}. Exclusion reasons were {excluded or 'absent'}."]
    lines += ["", "## Graph size and coordinate orientation", ""]
    lines += table(("Family", "Peak arcs", "Peak compact nodes", "Peak published nodes", "Peak decoded file GiB"), (
        (family, f"{data['peak']['arcs']['count']:,}", f"{data['peak']['compact_nodes']['count']:,}",
         f"{data['peak']['published_nodes']['count']:,}", f"{data['peak']['bytes']['count']/GIB:.3f}")
        for family, data in verified["layout_cache"].items()))
    lines += table(("Family", "XY/no-flip wins", "Median pin RUDY ρ", "Median cell density ρ",
                    "Outside pins", "Clipped pins", "Minimum score margin"), (
        (family, f"{value['xy_no_flip_wins']}/{value['layouts']}",
         f"{value['median_pin_rudy_spearman']:.4f}", f"{value['median_cell_density_spearman']:.4f}",
         f"{value['outside']:,}", f"{value['clipped']:,}", f"{value['minimum_xy_margin']:.6f}")
        for family, value in verified["coordinates"].items()))
    for family, value in verified["coordinates"].items():
        if value["alternative_winners"]:
            lines += [f"- **{family}** alternative orientation ranked first for "
                      + ", ".join(f"`{sample}`" for sample in value["alternative_winners"]) + "."]
    lines += ["", "## Frozen conditioner and Group E maps", "",
              f"The c64, c32 and c16 cache has {cache['layouts']} layouts, "
              f"including {cache['new']} new and {cache['reused']} read-only links, totaling {cache['cache_bytes']/GIB:.3f} GiB.",
              "", "Group E used 100 DDIM steps, eta 0.0, CFG 0.0, z-clip 3.0, "
              "eight draws, and seed 1234.", "",
              f"Official sampler equivalence on the new nvdla-large and openc910-1 batch was "
              f"{maps['equivalence']['max_abs_diff']:.3g} maximum absolute error.",
              "", f"The map cache contains {maps['protocol']['layout_count']} entries "
              f"({maps['cache_bytes']:,} bytes). Export took {maps['export_wall_seconds']:.2f} s "
              f"for the consolidated manifest pass and peaked at {maps['peak_cuda_allocated_bytes']/GIB:.3f} GiB allocated.", ""]
    lines += table(("Family", "New maps", "Reused maps", "Bytes", "Map mean range", "Map variance range"), (
        (family, value["entries"] - value["reused"], value["reused"], f"{value['bytes']:,}",
         f"{value['minimum_mean']:.5g} to {value['maximum_mean']:.5g}",
         f"{value['minimum_variance']:.5g} to {value['maximum_variance']:.5g}")
        for family, value in maps["families"].items()))
    lines += ["## Seed-42 smoke timing and GPU memory", "",
              "Evaluation wall time includes checkpoint and cache loading, forward inference, "
              "NPZ export, and metric computation. NVIDIA SMI peaks come from process snapshots.", ""]
    lines += table(("Family", "Model", "Arcs", "Wall s", "Allocated GiB", "Reserved GiB",
                    "NVIDIA SMI MiB", "NPZ metric max Δ"), (
        (row["family"], row["model"], f"{row['arcs']:,}", f"{row['eval_wall_seconds']:.3f}",
         f"{row['peak_cuda_allocated_bytes']/GIB:.3f}", f"{row['peak_cuda_reserved_bytes']/GIB:.3f}",
         f"{row['peak_nvidia_smi_mib']:,}", f"{row['max_abs_metric_diff']:.3g}") for row in results))
    lines += ["### Smoke layouts", ""]
    lines += [f"- **{row['family']}** `{row['sample_id']}`" for row in results if row["model"] == "B"]
    publish("stage1_report.md", lines)


def summarize(records, keys):
    grouped = defaultdict(list)
    for record in records:
        grouped[tuple(record[key] for key in keys)].append(record)
    results = []
    for group, rows in grouped.items():
        if sorted(row["seed"] for row in rows) != sorted(SEEDS):
            raise ValueError(f"{group}: expected one result for each benchmark seed")
        result = {**dict(zip(keys, group)), "layouts": rows[0]["layouts"]}
        for metric in METRICS:
            result.update({f"{metric}_{key}": value for key, value in stats([row[metric] for row in rows]).items()})
        results.append(result)
    return results


def layout_metrics(path, layouts):
    by_scope = defaultdict(dict)
    for row in rows_from(path / "per_layout_metrics.csv"):
        scope, sample = row["scope"], row["sample_id"]
        if scope in SCOPES:
            if sample in by_scope[scope]:
                raise ValueError(f"{path}: duplicate {scope} metrics for {sample}")
            by_scope[scope][sample] = {metric: nullable(row[metric]) for metric in METRICS}
    for scope in SCOPES:
        if tuple(by_scope[scope]) != layouts:
            raise ValueError(f"{path}: {scope} layouts differ from the fixed manifest")
    return by_scope


def pooled_seed_metrics(family_metrics, per_layout, totals, split_families, cohorts):
    for split, families in split_families.items():
        for seed in SEEDS:
            for model in MODELS:
                for scope in SCOPES:
                    keys = [(seed, family, model, scope) for family in families]
                    micro = micro_metrics(np.asarray([fsum(totals[key][field] for key in keys)
                                                      for field in MICRO_TOTALS], dtype=np.float64))
                    layouts = [row for key in keys for row in per_layout[key].values()]
                    macro_layout = {metric: avg([row[metric] for row in layouts]) for metric in METRICS}
                    macro_family = {metric: avg([family_metrics[key][metric] for key in keys])
                                    for metric in METRICS}
                    for average, values in (("micro", micro), ("macro_per_layout", macro_layout),
                                            ("macro_per_family", macro_family)):
                        yield {"split": split, "seed": seed, "model": model, "scope": scope,
                               "average": average, "layouts": len(cohorts[split]),
                               **{metric: values[metric] for metric in METRICS}}


def paired_comparisons(cohorts, per_layout):
    results = []
    for cohort, layouts in cohorts.items():
        rng = np.random.default_rng(BOOTSTRAP_SEED)
        draws = rng.integers(0, len(layouts), size=(BOOTSTRAP_DRAWS, len(layouts)))
        for left, right in COMPARISONS:
            for metric in DISPLAY_METRICS:
                deltas = []
                for family, sample in layouts:
                    matches = []
                    for seed in SEEDS:
                        a = per_layout[seed, family, left, "overall"][sample][metric]
                        b = per_layout[seed, family, right, "overall"][sample][metric]
                        if a is None or b is None:
                            raise ValueError(f"{cohort}/{sample}/{seed}: undefined {metric} for {left} vs {right}")
                        matches.append(a - b)
                    deltas.append(statistics.mean(matches))
                values = np.asarray(deltas, dtype=np.float64)
                if not np.isfinite(values).all():
                    raise ValueError(f"{cohort}: nonfinite paired {metric} for {left} vs {right}")
                low, high = bootstrap(values, draws)
                wins = values < 0 if metric in ("mae_ps", "rmse_ps") else values > 0
                results.append({"cohort": cohort, "scope": "overall", "left": left, "right": right,
                                "comparison": f"{left} - {right}", "metric": metric, "mean": float(values.mean()),
                                "ci95_low": low, "ci95_high": high, "left_wins": int(wins.sum()),
                                "ties": int((values == 0).sum()), "layouts": len(layouts)})
    return results


def metric_cell(row, metric):
    mean = row[f"{metric}_mean"]
    sd = row[f"{metric}_sample_std"]
    if mean is None:
        return "—"
    if sd is None:
        return f"{mean:.5g} ± —"
    return f"{mean:.5g} ± {sd:.5g}"


def metrics_table(records):
    return table(("Scope", "Aggregation", "Model", *DISPLAY), (
        (row["scope"], row["average"], f"`{row['model']}`",
         *(metric_cell(row, metric) for metric in DISPLAY_METRICS)) for row in records))


def comparison_cell(row):
    interval = f"{row['mean']:+.5g} [{row['ci95_low']:+.5g}, {row['ci95_high']:+.5g}]"
    record = f"{row['left_wins']}/{row['layouts']} wins"
    if row["ties"]:
        record += f", {row['ties']} ties"
    return f"{interval}<br>{record}"


def comparison_tables(records, cohorts):
    lookup = {(row["cohort"], row["left"], row["right"], row["metric"]): row for row in records}
    lines = []
    for name, layouts in cohorts.items():
        lines += [f"### {name} ({len(layouts)} layouts)", ""]
        lines += table(("Left − right", *DISPLAY), (
            (f"`{left}` − `{right}`", *(comparison_cell(lookup[name, left, right, metric])
                                        for metric in DISPLAY_METRICS)) for left, right in COMPARISONS))
    return lines


def sweep_report(verified):
    if verified["tracked_diff_exit"] or verified["gpu"]["gpu0_compute_observations"]:
        raise ValueError("Sweep did not pass tracked-diff and GPU verification")
    layouts = {family: tuple(row["sample_id"] for row in rows_from(manifest_path(family))) for family in FAMILIES}
    cohorts = {family: tuple((family, sample) for sample in samples) for family, samples in layouts.items()}
    split_families = {}
    for name, (split, expected) in SPLITS.items():
        split_families[name] = tuple(family for family in FAMILIES if FAMILIES[family] == split)
        cohorts[name] = tuple(pair for family in split_families[name] for pair in cohorts[family])
        if len(cohorts[name]) != expected or len(set(cohorts[name])) != expected:
            raise ValueError(f"{name}: expected {expected} unique layouts")

    records, family_metrics, per_layout, totals = [], {}, {}, {}
    thresholds = None
    for seed in SEEDS:
        for family, split in FAMILIES.items():
            for model in MODELS:
                path = SWEEP / str(seed) / family / model
                evidence = verified["runs"][f"{seed}/{family}/{model}"]
                if output_identity(path) != evidence["output_identity"]:
                    raise ValueError(f"{path}: benchmark outputs changed after verification")
                summary = read_json(path / "timing_summary.json")
                run_thresholds = summary["hard_subsets"]["train_quantiles_inclusive"]
                if thresholds is None:
                    thresholds = run_thresholds
                if run_thresholds != thresholds:
                    raise ValueError(f"{path}: hard-subset thresholds differ across the sweep")
                layout = layout_metrics(path, layouts[family])
                for scope, metrics in summary["metrics"].items():
                    key = seed, family, model, scope
                    for average in AVERAGES:
                        records.append({"split": split, "family": family, "model": model, "seed": seed,
                                        "scope": scope, "average": average, "layouts": summary["layout_count"],
                                        **{metric: metrics[average][metric] for metric in METRICS}})
                    if scope in SCOPES:
                        family_metrics[key] = metrics["macro_per_layout"]
                        per_layout[key] = layout[scope]
                        totals[key] = evidence["micro_totals"][scope]

    aggregates = summarize(records, ("split", "family", "model", "scope", "average"))
    pooled = summarize(pooled_seed_metrics(family_metrics, per_layout, totals, split_families, cohorts),
                       ("split", "model", "scope", "average"))
    paired = paired_comparisons(cohorts, per_layout)
    for filename, rows in (("metrics_per_seed.csv", records), ("metrics_3seed.csv", aggregates),
                           ("pooled_metrics_3seed.csv", pooled), ("paired_comparisons.csv", paired)):
        write_csv(ROOT / filename, rows)

    lines = ["# CLDRoute N14 held-out timing benchmark", "",
             f"Route-to-route evaluation used frozen checkpoints from seeds {SEEDS[0]}, {SEEDS[1]}, and {SEEDS[2]}. "
             "The validation split includes the original checkpoint-selection cohort. "
             "The nvdla-small test exports were reused by file identity.", "",
             "Metrics are three-seed means ± sample standard deviations. An em dash denotes an undefined statistic. "
             "Micro aggregates pool scalar errors and recall hits across layouts, with R² computed from pooled "
             "target variance. Layout macro equally weights layouts with defined metrics. Family macro equally "
             "weights the defined family layout means. MAE and RMSE are in ps and recall is a fraction.", "",
             f"Long-wire and high-fanout scopes use inclusive training thresholds of "
             f"{thresholds['long_wire_um']:.6g} µm and {thresholds['high_fanout']:.6g}. "
             "Positive-delay arcs have at least one valid positive timing label.", "",
             "## Per-family results", ""]
    for family, split in FAMILIES.items():
        lines += [f"### {family} ({split}, {len(cohorts[family])} layouts)", ""]
        lines += metrics_table(row for scope in SCOPES for row in aggregates
                               if row["family"] == family and row["scope"] == scope)

    lines += ["## Pooled results", ""]
    for split, families in split_families.items():
        lines += [f"### {split} ({len(cohorts[split])} layouts)", "", ", ".join(families), ""]
        lines += metrics_table(row for scope in SCOPES for row in pooled
                               if row["split"] == split and row["scope"] == scope)

    lines += ["## Paired overall comparisons", "",
              "Each comparison averages the three matched seed differences within each layout before resampling. "
              f"Intervals are 95% percentile intervals from {BOOTSTRAP_DRAWS:,} paired layout draws with seed "
              f"{BOOTSTRAP_SEED}. A win for the left model is a decrease in MAE or RMSE, or an increase in "
              "R² or recall. The pooled comparisons give each layout equal weight.", ""]
    lines += comparison_tables(paired, cohorts)
    lines += ["## Data files", "",
              "- [Per-family metrics by seed](metrics_per_seed.csv)",
              "- [Three-seed per-family metrics across all scopes](metrics_3seed.csv)",
              "- [Three-seed pooled metrics](pooled_metrics_3seed.csv)",
              "- [Paired differences, intervals, wins and ties](paired_comparisons.csv)", ""]
    publish("sweep_report.md", lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("stage1", "sweep"))
    args = parser.parse_args()
    check_diff()
    if args.action == "stage1":
        stage1_report(read_json(ROOT / "stage1_verification.json"))
    else:
        sweep_report(read_json(ROOT / "sweep_verification.json"))
    check_diff()


if __name__ == "__main__":
    main()
