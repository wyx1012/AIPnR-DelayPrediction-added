"""Report paired route-to-route results for the verified three-seed fusion sweep."""

import statistics

import numpy as np

from .export_maps import MANIFESTS, PHASE3B, ROOT, atomic_write
from .phase3_fusion_run import ARMS, SEEDS, SHUFFLED, check_diff, rows_from
from .phase3_fusion_verify import read_json
from .phase3a_data import write_csv
from .phase3a_verify import output_identity
from .phase3b_report import (BOOTSTRAP_DRAWS, BOOTSTRAP_SEED, DISPLAY, METRICS, bootstrap, label,
                             seed_metrics, table)

BASELINES = ("B", "C", "D_c64", "D_all")
PAIRWISE = (("CD_c64_proj", "C"), ("CD_c64_proj", "CD_c64"),
            ("CD_c64_ft", "CD_c64_proj"), ("E_cd_gen", "CD_c64_proj"))
COMPARISONS = tuple(dict.fromkeys([*((arm, baseline) for arm in ARMS for baseline in BASELINES), *PAIRWISE]))
ALIGNMENT = tuple((arm, arm + "_shuffled") for arm in SHUFFLED)


def test_path(seed, group):
    root = PHASE3B if group in BASELINES else ROOT
    return root / "runs" / str(seed) / "route" / group / "test"


def per_layout(seed, group, layouts):
    path = test_path(seed, group) / "per_layout_metrics.csv"
    rows = [row for row in rows_from(path) if row["scope"] == "overall"]
    if [row["sample_id"] for row in rows] != list(layouts):
        raise ValueError(f"{path}: layout order differs from the fixed test manifest")
    return {row["sample_id"]: {metric: float(row[metric]) for metric in METRICS} for row in rows}


def paired(layouts, pairs, seeds):
    """Average matched seed deltas per layout, then resample the layout pairs."""
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = rng.integers(0, len(layouts), size=(BOOTSTRAP_DRAWS, len(layouts)))
    names = dict.fromkeys(group for pair in pairs for group in pair)
    data = {(s, name): per_layout(s, name, layouts) for s in seeds for name in names}
    results, details = [], []
    for left, right in pairs:
        for metric in METRICS:
            comparison = f"{left} - {right}"
            deltas = []
            for sample in layouts:
                matched = [data[s, left][sample][metric] - data[s, right][sample][metric] for s in seeds]
                delta = statistics.mean(matched)
                deltas.append(delta)
                details.append({"comparison": comparison, "sample_id": sample, "metric": metric,
                                **{f"seed_{s}": v for s, v in zip(seeds, matched)}, "mean_across_seeds": delta})
            values = np.asarray(deltas, dtype=np.float64)
            if not np.isfinite(values).all():
                raise ValueError(f"{comparison}: expected finite paired layout metrics for {metric}")
            lo, hi = bootstrap(values, draws)
            wins = values < 0 if metric in ("mae_ps", "rmse_ps") else values > 0
            results.append({"comparison": comparison, "metric": metric, "mean": float(values.mean()),
                            "ci95_low": lo, "ci95_high": hi, "left_wins": int(wins.sum()),
                            "ties": int((values == 0).sum()), "layouts": len(layouts)})
    return results, details


def comparison_table(records):
    labels = dict(zip(METRICS, DISPLAY))
    return table(("Paired comparison", "Metric", "Mean delta", "95% interval", "Wins / layouts", "Ties"), (
        (row["comparison"], labels[row["metric"]], label(row["mean"]),
         f"[{label(row['ci95_low'])}, {label(row['ci95_high'])}]",
         f"{row['left_wins']}/{row['layouts']}", row["ties"])
        for row in records))


def main():
    import argparse

    argparse.ArgumentParser(description=__doc__).parse_args()
    check_diff()
    verified = read_json(ROOT / "verification.json")
    expected = {(seed, group) for seed in SEEDS for group in ARMS}
    expected.update((42, group + "_shuffled") for group in SHUFFLED)
    if verified["tracked_diff_exit"] or verified["gpu"]["gpu0_compute_observations"]:
        raise ValueError("The fusion sweep did not pass tracked diff and GPU verification")
    for seed, group in expected:
        identity = verified["runs"][f"{seed}/route/{group}"]["output_identity"]
        if output_identity(test_path(seed, group)) != identity:
            raise ValueError(f"{seed}/{group}: current exports differ from verified exports")
    layouts = [row["sample_id"] for row in rows_from(MANIFESTS[2])]
    if len(layouts) != 35 or len(set(layouts)) != 35:
        raise ValueError("Expected 35 unique held-out layouts")
    tests = {(seed, "route", group): read_json(test_path(seed, group) / "timing_summary.json")
             for seed in SEEDS for group in (*ARMS, *BASELINES)}
    seed_rows, aggregates = seed_metrics(tests)
    comparisons, details = paired(layouts, COMPARISONS, SEEDS)
    alignment, alignment_details = paired(layouts, ALIGNMENT, (42,))
    for filename, records in (("metrics_per_seed.csv", seed_rows), ("metrics_3seed.csv", aggregates),
                              ("paired_comparisons.csv", comparisons), ("paired_layout_deltas.csv", details),
                              ("alignment_comparisons.csv", alignment), ("alignment_layout_deltas.csv", alignment_details)):
        write_csv(ROOT / filename, records)
    lines = ["# CLDRoute Phase 3 fusion extension", "",
             "Training used 256 layouts, checkpoint selection used 48 layouts, and the test used 35 layouts. "
             "All primary comparisons pair the route-to-route results for seeds 17, 42 and 2026.", "",
             "For each metric, the three paired seed differences are averaged within each layout. "
             f"The 95% percentile intervals use {BOOTSTRAP_DRAWS:,} paired layout draws with seed "
             f"{BOOTSTRAP_SEED}. A win favors the left arm when MAE or RMSE decreases or R² or recall increases.", "",
             "## Primary paired comparisons", "", *comparison_table(comparisons),
             "## Seed 42 spatial alignment", "",
             "Each shuffled evaluation uses the aligned checkpoint and rolls all selected spatial maps "
             "by the same normalized offset within a layout.", "", *comparison_table(alignment),
             "Per-seed metrics, three-seed aggregates and individual layout deltas are available in the accompanying CSV files.",
             ""]
    report = ROOT / "phase3_fusion_report.md"
    temporary = report.with_suffix(".writing")
    temporary.write_text("\n".join(lines), encoding="utf-8")
    temporary.replace(report)
    atomic_write(ROOT / "report_protocol.json", {
        "seeds": list(SEEDS), "bootstrap_draws": BOOTSTRAP_DRAWS, "bootstrap_seed": BOOTSTRAP_SEED,
        "primary_layouts": len(layouts), "comparison_count": len(COMPARISONS), "alignment_seed": 42})
    check_diff()


if __name__ == "__main__":
    main()
