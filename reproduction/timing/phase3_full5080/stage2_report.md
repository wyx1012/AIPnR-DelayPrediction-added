# N14 Full `5,069`-Layout Scaling Experiment Report (`seed=42`, Option 1)

> **Scope**: Scaling training from the stratified `256`-layout N14 subset (`~5%`) to **all `5,069` verified deduplicated N14 training layouts** (`RISCY 1,676`, `RISCY-FPU 1,700`, `zero-riscy 1,693`) for **`B` (`graph_only`), `C` (`raw_raster`), and `CD_c64_proj`** (`seed=42`, `15 epochs`, `route → route`), evaluated across all **5 N14 validation & held-out test families (`184` layouts)**. Seeds `43` and `44` follow in the next run for 3-seed variance quantification.

---

## 1. Data Verification, Caching & Memory Engineering

- **Source & Overlap Audit** ([`source_validation.json`](../../reproduction/timing/phase3_full5080/source_validation.json), [`cohort_plan.json`](../../reproduction/timing/phase3_full5080/cohort_plan.json)):
  - Coverage CSVs selected `5,080` deduplicated training groups (`RISCY 1,687`, `RISCY-FPU 1,700`, `zero-riscy 1,693`; `4,468 fi_ar + 612 fi_ap`), with **`0` base-layout or filler-independent overlap** against all validation/test manifests (`val_manifest 48`, `val_all_families 79`, `test_manifest 35`, `test_all58 58`, `test_all_families 105`, official `val 170` / `test 260`).
  - Applied `13` coherent filler substitutions (`fi_ar → fi_ap`) and excluded `11` `RISCY` groups whose upstream archive members are corrupt/incomplete across stages, yielding **`5,069` all-stage-valid training layouts** (`train_verified_manifest.csv`).
- **Coordinate & Cache Integrity** ([`stage1_report.md`](../../reproduction/timing/phase3_full5080/stage1_report.md)):
  - `5,276` pre-decoded layout cache entries (`160.119 GiB`) + `5,276` N14 `MultiScaleConditioner` cache entries (`18.045 GiB`).
  - Coordinate alignment audit passed `XY/no-flip` on `4,735 / 4,813` newly unpacked usable layouts (`98.3794%`), with **`0` out-of-frame** and **`0` clipped endpoints** across `872,019,382` positioned pins (median `RUDY_pin` Spearman `0.7409`, `cell_density` `0.6062`).
- **Compact Disk-Spooled Preprocessing (`src/timing/phase3_full5080_preprocessing.py`)**:
  - Replaced in-RAM accumulation to fit within `62 GiB` host RAM without `--cache-layouts`. Verified `max_abs_diff = 0.0` vs legacy preprocessing across both `place` and `route` on the `256`-layout cohort (`preprocessing_equivalence.json`).
  - During Stage 2 on GPU 1 (`RTX PRO 6000`), all `18` monitored train/eval jobs completed with **`gpu0_compute_observations = 0`**, `peak_main_hwm <= 11.1 GB`, and **`git diff = 0`**.

---

## 2. Results: `5,069` Layouts vs. `256` Layouts (`seed=42`, Micro-Averaged Across All 5 N14 Families)

Training/validation setup: `train_verified_manifest.csv` (`5,069` layouts) + `val_manifest.csv` (`48` `Vortex-small` layouts), `15 epochs`, `batch_edges=32768`, `width=64`, `layers=2`, `huber`, `log1p`. Source files: [`stage2_seed42_summary.csv`](../../reproduction/timing/phase3_full5080/stage2_seed42_summary.csv) and [`phase3_all_n14_families/metrics_per_seed.csv`](../../reproduction/timing/phase3_all_n14_families/metrics_per_seed.csv).

| Family (Split, Layouts) | Model | `256` Layouts: `MAE (ps) / R² / Top-1% / LW R²` | **`5,069` Layouts: `MAE (ps) / R² / Top-1% / LW R² / Pos R²`** | Best Ep (5069) |
| :--- | :--- | :---: | :---: | :---: |
| **`Vortex-small`** (val, 48) | `B` (`graph_only`) | `4.754 / 0.7275 / 39.33% / 0.5572` | `4.487 / 0.7592 / 43.33% / 0.6094 / 0.7565` | 14 |
| | `C` (`raw_raster`) | `4.821 / 0.7360 / 40.60% / 0.5910` | **`4.242 / 0.7790 / 46.22% / 0.6479 / 0.7764`** | 12 |
| | `CD_c64_proj` | `4.747 / 0.7480 / 41.42% / 0.6187` | `4.244 / 0.7745 / 44.48% / 0.6442 / 0.7720` | 12 |
| **`Vortex-large`** (val, 31) | `B` (`graph_only`) | `2.764 / 0.7688 / 48.73% / 0.6112` | `15.156 / -68.5999 / 11.78% / -139.4960 / 0.7659` | 14 |
| | `C` (`raw_raster`) | `2.812 / 0.7708 / 47.50% / 0.6196` | **`2.761 / 0.8028 / 56.82% / 0.6734 / 0.8068`** | 12 |
| | `CD_c64_proj` | `2.795 / 0.7824 / 48.90% / 0.6436` | `2.822 / 0.7986 / 56.67% / 0.6635 / 0.8071` | 12 |
| **`nvdla-small`** (test, 35) | `B` (`graph_only`) | `6.395 / 0.7073 / 41.52% / 0.5482` | `26.523 / -21.5804 / 0.00% / -42.4858 / 0.7912` | 14 |
| | `C` (`raw_raster`) | `6.195 / 0.7365 / 43.20% / 0.6005` | **`5.791 / 0.7929 / 50.98% / 0.7068 / 0.7949`** | 12 |
| | `CD_c64_proj` | `6.067 / 0.7496 / 44.40% / 0.6250` | `5.973 / 0.7814 / 48.88% / 0.6892 / 0.7867` | 12 |
| **`nvdla-large`** (test, 24) | `B` (`graph_only`) | `7.855 / 0.5732 / 22.26% / 0.2589` | `20.224 / -17.3864 / 7.06% / -33.0212 / 0.6445` | 14 |
| | `C` (`raw_raster`) | `7.437 / 0.6249 / 29.89% / 0.3542` | `6.555 / 0.7069 / 37.56% / 0.4985 / 0.7096` | 12 |
| | **`CD_c64_proj`** | `6.977 / 0.6744 / 37.34% / 0.4460` | **`6.446 / 0.7156 / 40.81% / 0.5137 / 0.7222`** | 12 |
| **`openc910-1`** (test, 46) | `B` (`graph_only`) | `13.770 / 0.5820 / 16.77% / 0.2105` | `11.808 / 0.6900 / 14.53% / 0.4199 / 0.6894` | 14 |
| | `C` (`raw_raster`) | `12.305 / 0.6657 / 26.52% / 0.3721` | `10.227 / 0.7770 / 36.67% / 0.5960 / 0.7753` | 12 |
| | **`CD_c64_proj`** | `11.471 / 0.7169 / 39.47% / 0.4752` | **`9.642 / 0.8076 / 40.87% / 0.6597 / 0.8074`** | 12 |

---

## 3. Key Findings

1. **Spatial context prevents OOD scaling collapse of pure-graph models**: Scaling training steps ~20× causes pure graph (`B: graph_only`) to suffer severe zero-inflation over-prediction on unseen denser/larger IPs (`overall R² = -68.60 / -21.58 / -17.39` on `Vortex-large`, `nvdla-small`, `nvdla-large`), even while positive-delay-only `R²` remains `0.645–0.791`. Adding spatial features (`C` and `CD_c64_proj`) eliminates this collapse and lifts `overall R²` across **5/5** families above the `256`-layout regime (`0.707–0.808`).
2. **`CD_c64_proj` retains the clearest lead on the hardest unseen IP shifts**: On `Vortex-small`, `Vortex-large`, and `nvdla-small`, `20×` more training layouts let raw spatial rasters (`C`) catch up to or slightly edge past `CD_c64_proj` (`+0.004–0.012 R²`). However, on the largest unseen architecture/scale shifts—**`openc910-1`** (`MAE 9.642 vs 10.227 ps`, `R² 0.8076 vs 0.7770`, `Top-1 40.87% vs 36.67%`, `LW R² 0.6597 vs 0.5960`) and **`nvdla-large`** (`MAE 6.446 vs 6.555 ps`, `R² 0.7156 vs 0.7069`, `Top-1 40.81% vs 37.56%`, `LW R² 0.5137 vs 0.4985`)—pretrained CLDRoute multi-scale conditioning (`CD_c64_proj`) remains strictly best across all headline metrics.
3. **Training runtimes (`gpu03` GPU 1, 15 epochs)**: `train_B_s42` `6322.9s` (`peak 6,016 MiB`), `train_C_s42` `8244.9s` (`peak 19,816 MiB`), `train_CD_c64_proj_s42` `10662.9s` (`peak 29,848 MiB`).
