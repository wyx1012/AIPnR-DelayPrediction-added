# N14 Full `5,069`-Layout Scaling Experiment Report (3 Seeds: `42, 43, 44`)

> **Scope**: Scaling training from the stratified `256`-layout N14 subset (`~5%`) to **all `5,069` verified deduplicated N14 training layouts** (`RISCY 1,676`, `RISCY-FPU 1,700`, `zero-riscy 1,693`) for **`B` (`graph_only`), `C` (`raw_raster`), and `CD_c64_proj`** across **3 random seeds (`42, 43, 44`, `15 epochs`, `route → route`)**, evaluated across all **5 N14 validation & held-out test families (`184` layouts)**.

---

## 1. Data Verification, Caching & Memory Engineering

- **Source & Overlap Audit** ([`source_validation.json`](../../reproduction/timing/phase3_full5080/source_validation.json), [`cohort_plan.json`](../../reproduction/timing/phase3_full5080/cohort_plan.json)):
  - Coverage CSVs selected `5,080` deduplicated training groups (`RISCY 1,687`, `RISCY-FPU 1,700`, `zero-riscy 1,693`; `4,468 fi_ar + 612 fi_ap`), with **`0` base-layout or filler-independent overlap** against all validation/test manifests (`val_manifest 48`, `val_all_families 79`, `test_manifest 35`, `test_all58 58`, `test_all_families 105`, official `val 170` / `test 260`).
  - Applied `13` coherent filler substitutions (`fi_ar → fi_ap`) and excluded `11` `RISCY` groups whose upstream archive members are corrupt/incomplete across stages, yielding **`5,069` all-stage-valid training layouts** (`train_verified_manifest.csv`).
- **Coordinate & Cache Integrity** ([`stage1_report.md`](../../reproduction/timing/phase3_full5080/stage1_report.md)):
  - `5,276` pre-decoded layout cache entries (`160.119 GiB`) + `5,276` N14 `MultiScaleConditioner` cache entries (`18.045 GiB`).
  - Coordinate alignment audit passed `XY/no-flip` on `4,735 / 4,813` newly unpacked usable layouts (`98.3794%`), with **`0` out-of-frame** and **`0` clipped endpoints** across `872,019,382` positioned pins (median `RUDY_pin` Spearman `0.7409`, `cell_density` `0.6062`).
- **Compact Disk-Spooled Preprocessing (`src/timing/phase3_full5080_preprocessing.py`)**:
  - Replaced in-RAM accumulation to fit cleanly within host RAM without `--cache-layouts`. Verified `max_abs_diff = 0.0` vs legacy preprocessing across both `place` and `route` on the `256`-layout cohort (`preprocessing_equivalence.json`).
  - Across all `54` monitored Stage 2 jobs (`3 seeds × 3 models × (1 train + 5 evals)`), **`gpu0_compute_observations = 0` on 54 / 54 jobs**, `peak_main_hwm <= 11.1 GB`, and **`git diff = 0`**.

---

## 2. 3-Seed Results (`42, 43, 44`, Mean ± SD, Micro-Averaged Across All 5 N14 Families)

Training/validation setup: `train_verified_manifest.csv` (`5,069` layouts) + `val_manifest.csv` (`48` `Vortex-small` layouts), `15 epochs`, `batch_edges=32768`, `width=64`, `layers=2`, `huber`, `log1p`. Source files: [`stage2_3seed_mean_sd.csv`](../../reproduction/timing/phase3_full5080/stage2_3seed_mean_sd.csv), [`stage2_3seed_stratified_mean_sd.csv`](../../reproduction/timing/phase3_full5080/stage2_3seed_stratified_mean_sd.csv), and [`stage2_3seed_per_seed.csv`](../../reproduction/timing/phase3_full5080/stage2_3seed_per_seed.csv).

Because scaling to `~76,035` optimizer steps with `zero_policy="keep"` introduces seed-dependent extrapolation spikes on **`all_zero` (`0 ns`) boundary arcs** specifically on unseen `nvdla` families, reporting **both `overall` and `positive_delay` / `all_zero` strata** gives the complete picture:

| Family (Split, Layouts) | Model | `overall`: `MAE (ps) / R² / Top-1%` (3-Seed Mean ± SD) | **`positive_delay` (`Pos`): `MAE (ps) / R² / Top-1%`** (3-Seed Mean ± SD) | `all_zero` MAE (ps) |
| :--- | :--- | :---: | :---: | ---: |
| **`Vortex-small`** (val, 48) | `B` | `4.410±0.067 / 0.7611±0.0030 / 43.78%±0.63%` | `4.582±0.070 / 0.7584±0.0030 / 42.85%±0.64%` | `0.494±0.055` |
| | `C` | `4.329±0.110 / 0.7696±0.0104 / 44.87%±1.22%` | `4.507±0.117 / 0.7669±0.0106 / 43.83%±1.23%` | `0.290±0.043` |
| | **`CD_c64_proj`** | **`4.283±0.095 / 0.7728±0.0096 / 45.09%±0.55%`** | **`4.453±0.095 / 0.7702±0.0097 / 44.06%±0.56%`** | `0.421±0.097` |
| **`Vortex-large`** (val, 31) | `B` | `7.390±6.731 / -22.484±39.938 / 34.24%±21.09%` | `2.784±0.136 / 0.7864±0.0178 / 53.69%±0.39%` | `91.656±127.467` |
| | `C` | **`2.780±0.151 / 0.7903±0.0249 / 57.31%±1.16%`** | **`2.657±0.085`** `/ 0.8107±0.0034 / 56.21%±1.37%` | `5.025±3.279` |
| | `CD_c64_proj` | `3.233±0.550 / 0.5370±0.4325 / 50.68%±11.14%` | `2.703±0.089 /` **`0.8116±0.0066 / 56.33%±0.81%`** | `12.924±12.213` |
| **`nvdla-small`** (test, 35) | `B` | `16.841±9.841 / -9.014±11.411 / 13.57%±23.51%` | `6.043±0.201 / 0.7702±0.0217 / 43.17%±1.89%` | `215.270±194.373` |
| | `C` | `13.001±7.830 / -4.114±6.495 / 17.55%±28.96%` | `5.954±0.125 / 0.7806±0.0123 /` **`49.42%±1.68%`** | `142.507±149.873` |
| | **`CD_c64_proj`** | `20.565±12.658 / -16.636±15.200 / 16.29%±28.22%` | **`5.828±0.082 / 0.7921±0.0073`** `/ 48.91%±0.89%` | `291.400±246.671` |
| **`nvdla-large`** (test, 24) | `B` | `14.415±5.940 / -7.219±9.180 / 8.35%±3.88%` | `7.610±0.266 / 0.6062±0.0341 / 19.64%±2.56%` | `168.022±145.305` |
| | `C` | `10.993±4.862 / -3.062±4.969 / 23.50%±12.17%` | `6.759±0.120 / 0.6938±0.0137 / 35.66%±1.14%` | `106.577±112.432` |
| | **`CD_c64_proj`** | `16.170±8.693 / -15.020±15.200 / 26.22%±12.64%` | **`6.530±0.090 / 0.7119±0.0091 / 38.29%±1.73%`** | `233.802±203.155` |
| **`openc910-1`** (test, 46) | `B` | `12.591±0.680 / 0.6423±0.0415 / 12.92%±1.45%` | `13.009±0.713 / 0.6400±0.0431 / 12.55%±1.45%` | `0.812±0.388` |
| | `C` | `10.593±0.318 / 0.7580±0.0164 / 35.11%±2.30%` | `10.939±0.321 / 0.7571±0.0158 / 34.55%±2.26%` | `0.873±0.222` |
| | **`CD_c64_proj`** | **`9.824±0.321 / 0.7971±0.0188 / 41.82%±2.02%`** | **`10.136±0.332 / 0.7975±0.0187 / 41.21%±2.02%`** | `1.055±0.067` |

*(Per-seed values: Seed 42 [`stage2_seed42_summary.csv`](../../reproduction/timing/phase3_full5080/stage2_seed42_summary.csv), Seed 43 [`stage2_seed43_summary.csv`](../../reproduction/timing/phase3_full5080/stage2_seed43_summary.csv), Seed 44 [`stage2_seed44_summary.csv`](../../reproduction/timing/phase3_full5080/stage2_seed44_summary.csv). Compare `256`-layout 3-seed baseline in [`phase3_all_n14_families/metrics_3seed.csv`](../../reproduction/timing/phase3_all_n14_families/metrics_3seed.csv).)*

---

## 3. Key Scientific Conclusions Across 3 Seeds

1. **Non-zero interconnect delay prediction improves cleanly and monotonically across ALL `5 / 5` families with `CD_c64_proj` #1**:
   - On `positive_delay` (`Pos R²`), `CD_c64_proj` achieves the highest 3-seed mean on **every single family** (`Vortex-small 0.7702`, `Vortex-large 0.8116`, `nvdla-small 0.7921`, `nvdla-large 0.7119`, `openc910-1 0.7975`), with low inter-seed SD (`0.0066–0.0187`) and lowest `Pos MAE` on `4 / 5` families.
   - Comparing against the `256`-layout 3-seed `CD_c64_proj` baseline on **`openc910-1`** (`46` held-out RISC-V SoC layouts), scaling to `5,069` layouts yields a massive improvement: overall `MAE` drops from `11.396 ps` to **`9.824 ± 0.321 ps` (`-13.8%`)** and overall `R²` jumps from `0.7239` to **`0.7971 ± 0.0188` (`+0.0732`)** (`Top-1% 41.82%`).
2. **Multi-seed runs uncovered an `all_zero`-arc extrapolation hazard that single-seed checks miss**:
   - On `Vortex-small` (validation) and `openc910-1`, `all_zero` MAE stays `≤ 1.1 ps` across all seeds and models.
   - On **`nvdla-small` and `nvdla-large`**, however, `zero_policy="keep"` + long training (`~76,035` steps) + checkpoint selection on `Vortex-small` causes **every model family (`B`, `C`, and `CD_c64_proj`) to spike on `all_zero` boundary arcs on 2 out of 3 seeds** (`AZ MAE = 120–448 ps`: `B` spikes on seeds `42, 43`; `C` spikes on seeds `43, 44`; `CD_c64_proj` spikes on seeds `43, 44`), turning `overall R²` negative even when `positive_delay R²` on the exact same checkpoints is `0.68–0.80`.
   - **Actionable implication**: Future full-scale N14 runs should explicitly pair `5,069`-layout training with `zero_policy="mask_all_zero"`, fanout/zero-arc gating, or cross-IP validation safeguards rather than relying solely on `Vortex-small` `val_loss`.
