# Phase 3 Boundary Ablation Report (Channel Stripping, Fanout/Geom Clamping, `all_zero` Gating, & Early-STA Residual Learning)

> **Scope**: Resolves the remaining boundary questions in [`DELAY_PREDICTION_PROGRESS_AND_ROADMAP.md`](../DELAY_PREDICTION_PROGRESS_AND_ROADMAP.md) §4.1 across four controlled empirical tracks on **CircuitNet-N28 (`753` layouts, 3-fold LOFO)** and **CircuitNet-N14 (`256`-cohort & full `5,069`-cohort, 3 seeds `42, 43, 44`, 5 families / `184` evaluation layouts)**:
> 1. **Track 1 — Placement-Only Channel Stripping**: How much of `C` / `CD_c64_proj` accuracy comes from `GR_util` / `eGR_overflow` vs placement-only features + `PlaceCNN_c64_proj`?
> 2. **Track 2 — Group A Fanout Extrapolation Cure**: Does train-fitted fanout clamping (`max_fanout = 324`) eliminate Group A's catastrophic polynomial OOD blowup on unseen N14 families?
> 3. **Track 3 — Early-STA `d_place` & Signed `asinh` Residual Learning (`place → route`)**: How does learning `d_route - d_place` compare against zero-parameter early-STA `d_place` and direct `place → route` training?
> 4. **Track 4 — Full `5,069`-Layout (`~76k`-step) `all_zero` Extrapolation Cure**: Testing `--zero-gate`, `--zero-policy mask_all_zero`, `--clamp-fanout`, and `--clamp-geom` across seeds `42, 43, 44`.
>
> All upstream tracked files remain untouched (`git diff --exit-code HEAD --` = `0`); ablation code lives in [`src/timing/ablation_models.py`](../../src/timing/ablation_models.py) and [`src/timing/ablation_engine.py`](../../src/timing/ablation_engine.py).

---

## 1. Track 1: Stripping `GR_util` & `eGR_overflow` Routing Congestion Channels

### 1.1 CircuitNet-N28 (`753` `DEF-place` Layouts, 3-Fold LOFO, `seed=42`)

On CircuitNet-N28 (`10` active channels after `CONGESTION_DROP`), `select_place_channels(..., "n28")` keeps only the first `6` strict placement channels (`raw[:, :6]`), removing the final `4` channels (`GR_util_H/V`, `eGR_overflow_H/V`). All runs use genuine `DEF-place` pin coordinates (`0` post-route coordinate leakage) and evaluate on the exact same **`98,311,375` `common_arcs`** (`RISCY-a 36,043,241` + `RISCY-FPU-a 33,068,816` + `zero-riscy-a 29,199,318`, i.e., `393,245,500` scalar labels).

Source files: [`n28_place_channels_summary.csv`](../../reproduction/timing/phase3_boundary_ablation/n28_place_channels/n28_place_channels_summary.csv) and [`n28_757/lofo_paired_common_arcs.csv`](../../reproduction/timing/n28_757/lofo_paired_common_arcs.csv).

| Model | Spatial Channels | ControlNet | `RISCY-a` (`274`): `MAE / R² / Top-1%` | `RISCY-FPU-a` (`189`): `MAE / R² / Top-1%` | `zero-riscy-a` (`290`): `MAE / R² / Top-1%` | **3-Fold Mean**: `MAE / R² / Top-1%` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `B` (`place`, baseline) | None (0ch) | None | `4.672 / 0.7189 / 67.64%` | `6.227 / 0.5846 / 54.24%` | `5.252 / 0.6456 / 84.35%` | `5.384 / 0.6497 / 68.74%` |
| `C` (`place`, baseline) | All 10ch | None | `4.288 / 0.7066 / 68.73%` | `5.603 / 0.6260 / 59.03%` | `5.017 / 0.6304 / 84.82%` | `4.969 / 0.6543 / 70.86%` |
| **`CD_c64_proj`** (`place`, baseline) | All 10ch | Pretrained `c64` | **`4.030 / 0.7205 / 69.64%`** | **`5.059 / 0.6827 / 63.32%`** | **`4.497 / 0.7081 / 85.50%`** | **`4.529 / 0.7038 / 72.82%`** |
| `C_place_only` | Place-only 6ch | None | `4.550 / 0.7296 / 68.19%` | `6.053 / 0.6074 / 57.93%` | `4.942 / 0.6841 / 85.01%` | `5.181 / 0.6737 / 70.38%` |
| `CD_c64_proj_nogr_mask` | 6ch + 4 zeroed | Pretrained `c64` | `4.429 / 0.7318 / 68.73%` | `5.977 / 0.5883 / 59.39%` | `4.824 / 0.7161 / 85.01%` | `5.077 / 0.6787 / 71.05%` |
| **`PlaceCNN_c64_proj`** | Place-only 6ch | Fresh ResNet (`c64`) | **`4.115 / 0.7219 / 69.16%`** | **`5.841 / 0.6035 / 60.20%`** | `4.835 / 0.6826 /` **`85.24%`** | **`4.931`** `/ 0.6694 /` **`71.53%`** |

**Findings (N28)**:
1. Even with all `GR_util`/`eGR_overflow` channels removed, placement-only spatial encoders outperform `graph_only` `B` in every LOFO fold (`C_place_only` `-0.203 ps` MAE / `+0.0240 R²` / `+1.64 pp` Top-1%; `PlaceCNN_c64_proj` `-0.453 ps` MAE / `+2.79 pp` Top-1% and even beats full 10ch `place/C` on MAE and Top-1%).
2. Zeroing the final 4 channels in `CD_c64_proj` (`CD_c64_proj_nogr_mask`) raises 3-fold `MAE` from `4.529` to `5.077 ps` (`-0.0251 R²`, `-1.77 pp` Top-1%), isolating the genuine contribution of CLDRoute's early/global routing congestion features (`~0.40–0.55 ps` MAE and `+0.025–0.034 R²`).

---

### 1.2 CircuitNet-N14 (`256`-Cohort, 3 Seeds `42, 43, 44`, Mean ± SD Across All 5 Families)

On N14 (`11` channels), `select_place_channels(..., "n14")` retains `raw[:, :7]` and strips the final `4` GR/eGR channels. Source: [`n14_place_channels_3seed_mean_sd.csv`](../../reproduction/timing/phase3_boundary_ablation/n14_place_channels/n14_place_channels_3seed_mean_sd.csv) vs full-channel 3-seed baselines in [`metrics_3seed.csv`](../../reproduction/timing/phase3_all_n14_families/metrics_3seed.csv).

| Family (Split, Layouts) | Model (`256`-Cohort) | `overall` MAE (ps) ↓ | `overall` R² ↑ | `overall` Top-1% ↑ | `all_zero` MAE (ps) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **`Vortex-small`** (val, 48) | `B` / `C` / `CD_c64_proj` (11ch baseline) | `4.741 / 4.739 / 4.800` | `0.7336 / 0.7447 / 0.7436` | `39.91% / 42.40% / 40.63%` | `0.296 / 0.279 / 0.265` |
| | `C_place_only` (7ch) | `4.879 ± 0.102` | **`0.7309 ± 0.0117`** | **`40.68%`** | `0.259` |
| | `CD_c64_proj_nogr_mask` (7ch+0) | **`4.784 ± 0.046`** | `0.7300 ± 0.0106` | `40.04%` | `0.259` |
| | `PlaceCNN_c64_proj` (7ch) | `4.876 ± 0.115` | `0.7144 ± 0.0168` | `39.83%` | `0.299` |
| **`Vortex-large`** (val, 31) | `B` / `C` / `CD_c64_proj` (11ch baseline) | `2.822 / 2.787 / 2.831` | `0.7639 / 0.7737 / 0.7812` | `48.86% / 49.98% / 49.85%` | `0.680 / 0.377 / 0.219` |
| | `C_place_only` (7ch) | `2.829 ± 0.073` | **`0.7729 ± 0.0115`** | **`49.40%`** | `0.329` |
| | `CD_c64_proj_nogr_mask` (7ch+0) | **`2.822 ± 0.026`** | `0.7710 ± 0.0105` | `48.73%` | `0.254` |
| | `PlaceCNN_c64_proj` (7ch) | `2.853 ± 0.047` | `0.7591 ± 0.0108` | `48.40%` | `0.501` |
| **`nvdla-small`** (test, 35) | `B` / `C` / `CD_c64_proj` (11ch baseline) | `6.332 / 6.140 / 6.023` | `0.7215 / 0.7418 / 0.7609` | `42.15% / 45.95% / 45.46%` | `1.589 / 0.599 / 0.304` |
| | `C_place_only` (7ch) | **`6.243 ± 0.114`** | **`0.7317 ± 0.0156`** | **`42.18%`** | `0.430` |
| | `CD_c64_proj_nogr_mask` (7ch+0) | `6.436 ± 0.189` | `0.7069 ± 0.0262` | `41.63%` | `0.299` |
| | `PlaceCNN_c64_proj` (7ch) | `6.613 ± 0.307` | `0.6881 ± 0.0495` | `40.87%` | `1.006` |
| **`nvdla-large`** (test, 24) | `B` / `C` / `CD_c64_proj` (11ch baseline) | `7.762 / 7.312 / 6.911` | `0.5811 / 0.6352 / 0.6880` | `21.83% / 32.25% / 39.47%` | `0.831 / 0.422 / 0.281` |
| | `C_place_only` (7ch) | `7.741 ± 0.183` | `0.5858 ± 0.0226` | `20.62%` | `0.336` |
| | `CD_c64_proj_nogr_mask` (7ch+0) | **`7.698 ± 0.350`** | **`0.5859 ± 0.0439`** | **`24.69%`** | `0.272` |
| | `PlaceCNN_c64_proj` (7ch) | `8.131 ± 0.441` | `0.5386 ± 0.0623` | `16.76%` | `0.581` |
| **`openc910-1`** (test, 46) | `B` / `C` / `CD_c64_proj` (11ch baseline) | `13.384 / 12.055 / 11.396` | `0.5994 / 0.6796 / 0.7239` | `15.09% / 30.96% / 40.79%` | `0.308 / 0.290 / 0.298` |
| | `C_place_only` (7ch) | **`13.146 ± 0.187`** | **`0.6121 ± 0.0188`** | `17.45%` | `0.278` |
| | `CD_c64_proj_nogr_mask` (7ch+0) | `13.490 ± 0.809` | `0.6042 ± 0.0424` | **`25.35%`** | `0.247` |
| | `PlaceCNN_c64_proj` (7ch) | `14.211 ± 1.488` | `0.5495 ± 0.0901` | `13.59%` | `0.253` |

**Findings (N14)**:
- All `45/45` channel-stripped runs completed cleanly with `0` extrapolation spikes (`all_zero` MAE `0.247–1.006 ps`).
- Unlike small/mid-size designs, on large unseen N14 designs (`nvdla-large`, `openc910-1`), stripping GR/eGR drops `Top-1%` recall sharply (`CD_c64_proj 39.47%/40.79%` → `CD_c64_proj_nogr_mask 24.69%/25.35%` → `C_place_only 20.62%/17.45%`), and training a fresh 128-ch CNN (`PlaceCNN_c64_proj`) from scratch on only `256` layouts overfits (`16.76%/13.59%`). Thus on large N14 SoCs, **early/global routing congestion maps + pretrained ControlNet `c64` features are critical for detecting long-wire critical arcs**, while the pretrained `ConditionerExtractor` still preserves `+4.07 pp` (`nvdla-large`) and `+7.90 pp` (`openc910-1`) Top-1% advantage over `C_place_only` even when GR/eGR inputs are masked.

---

## 2. Track 2: Group A Extreme Fanout OOD Clamping (`256`-Cohort, 3 Seeds `42, 43, 44`)

`GeometryMLP` (`Group A`) computes nonlinear terms over `(fanout, fanout^2, log1p(fanout), driver_out_degree)`. `train_manifest.csv` (`256` layouts) has `train_max_fanout = 324`, whereas unseen N14 families contain high-fanout nets (`> 324`). [`n14_group_a_3seed_mean_sd.csv`](../../reproduction/timing/phase3_boundary_ablation/n14_group_a/n14_group_a_3seed_mean_sd.csv) compares `A_unclamped` vs `A_clamped` (`--clamp-fanout`):

| Family (Split, Layouts) | `A_unclamped`: `OV MAE / R² / Top-1% / AZ MAE` (3-Seed Mean ± SD) | **`A_clamped` (`max_fo=324`): `OV MAE / R² / Top-1% / AZ MAE`** |
| :--- | :---: | :---: |
| **`Vortex-small`** (val, 48) | `6.043±0.285 / 0.6228±0.0383 / 38.92% / 1.398±0.144` | `5.994±0.279 / 0.6236±0.0382 / 38.92% /` **`0.254±0.006`** |
| **`Vortex-large`** (val, 31) | `15.669±7.129 / -41.1884±44.8731 / 0.00% / 235.975±133.879` | **`3.467±0.190 / 0.6582±0.0543 / 46.79% / 0.522±0.070`** |
| **`nvdla-small`** (test, 35) | `2465.016±1500.109 / -402127.4±459434.8 / 0.00% / 47638.9±29072.7` | **`33.380±3.958`** `/ -40.5080±13.1366 / 0.00% /` **`520.686±81.328`** (`-91×`) |
| **`nvdla-large`** (test, 24) | `2931.589±2010.912 / -1199776.0±1496542.4 / 7.28% / 68912.0±47414.4` | **`26.747±3.675`** `/ -38.8586±17.1427 / 7.29% /` **`431.053±93.906`** (`-160×`) |
| **`openc910-1`** (test, 46) | `13.987±1.144 / 0.5893±0.0609 / 21.53% / 2.390±0.265` | `13.987±1.144 / 0.5893±0.0609 / 21.53% / 2.390±0.265` |

**Conclusion**: Train-fitted fanout clamping completely cures Group A on `Vortex-large` (`R² -41.19 → +0.6582`, `Top-1% 0% → 46.79%`, `AZ 235.98 → 0.522 ps`) and suppresses `nvdla` OOD error by **`91×–160×`**, confirming that quadratic `fanout` OOD blowup was the dominant failure mode—while residual `all_zero` error on `nvdla` (`431–521 ps`) reflects Group A's lack of spatial/graph context for long OOD spans.

---

## 3. Track 3: Early-STA `d_place` Baseline & Signed `asinh` Residual Learning (`place → route`)

Using `match_stages` to align each layout's `place` graph (`pin_positions` = placement pins) with post-route ground truth `d_route`, we evaluate:
- **`STA_d_place`**: Zero-parameter engineering baseline directly outputting raw placement STA arc delay `d_place`.
- **`*_direct`**: Predicting `d_route` directly from the `place` graph (`log1p`).
- **`*_residual`**: Predicting residual `Δd = d_route - d_place` via `ResidualTransform(scale_ns)` (`z = asinh((d_route - d_place) / scale_ns)`) and reconstructing `max(0, d_place + Δd_pred)`.

> **Dataset note**: All 5 N14 families were evaluated on matched `(place, route)` layouts from the `256`-cohort (`seeds 42, 43, 44`, `90/90` direct/residual runs + `5/5` `STA_d_place` runs). `nvdla-large` contains **`23 / 24` valid layouts** (`356,995,480` scalar labels), because upstream `nvdla-large_freq_500_mp_1_fpu_55_fpa_1.0_p_4_fi_ap` has an empty `(0,) float64` `timing_place_nodes_path` archive member.

Source: [`sta_d_place_summary.csv`](../../reproduction/timing/phase3_residual_sta/sta_d_place_summary.csv) and [`n14_residual_sta_3seed_mean_sd.csv`](../../reproduction/timing/phase3_residual_sta/n14_residual_sta_3seed_mean_sd.csv).

| Family (Layouts) | Method (`place → route`) | `overall` MAE (ps) ↓ | `overall` R² ↑ | `overall` Top-1% ↑ | `all_zero` MAE (ps) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **`Vortex-small`** (`48`) | `STA_d_place` (zero-param baseline) | `4.174` | `0.7723` | `48.49%` | `0.273` |
| | `B_direct` / **`B_residual`** | `4.429±0.027` → **`3.798±0.036`** | `0.7456` → **`0.8117`** | `38.40%` → `47.92%` | `0.274` → **`0.207`** |
| | `C_direct` / **`C_residual`** | `4.396±0.024` → `3.834±0.033` | `0.7603` → `0.8091` | `40.51%` → `48.45%` | `0.275` → `0.219` |
| | `CD_c64_proj_direct` / **`CD_c64_proj_residual`** | `4.395±0.094` → `3.889±0.021` | `0.7609` → `0.8048` | `38.92%` → **`48.72%`** | `0.272` → `0.240` |
| **`Vortex-large`** (`31`) | `STA_d_place` (zero-param baseline) | `3.081` | `0.7103` | **`53.17%`** | `0.162` |
| | `B_direct` / `B_residual` | `2.702±0.050` → `2.699±0.060` | `0.7666` → `0.7824` | `47.30%` → `52.66%` | `0.523` → **`0.118`** |
| | `C_direct` / `C_residual` | `2.627±0.032` → `2.669±0.041` | `0.7887` → `0.7969` | `49.33%` → `51.54%` | `0.399` → `0.135` |
| | `CD_c64_proj_direct` / **`CD_c64_proj_residual`** | `2.705±0.083` → **`2.623±0.016`** | `0.7837` → **`0.8022`** | `47.31%` → `52.30%` | `0.455` → `0.137` |
| **`nvdla-small`** (`35`) | `STA_d_place` (zero-param baseline) | **`5.276`** | **`0.8307`** | **`47.85%`** | `0.185` |
| | `B_direct` / `B_residual` | `6.394±0.187` → `5.469±0.192` | `0.7250` → `0.8182` | `39.75%` → `46.59%` | `0.719` → **`0.138`** |
| | `C_direct` / `C_residual` | `6.087±0.118` → `6.276±0.193` | `0.7584` → `0.7731` | `42.69%` → `45.60%` | `0.539` → `0.150` |
| | `CD_c64_proj_direct` / `CD_c64_proj_residual` | `5.998±0.129` → `6.006±0.174` | `0.7745` → `0.7906` | `43.67%` → `47.64%` | `0.976` → `0.155` |
| **`nvdla-large`** (`23`) | `STA_d_place` (zero-param baseline) | **`5.613`** | **`0.8230`** | `45.83%` | `0.231` |
| | `B_direct` / `B_residual` | `8.143±0.211` → `5.755±0.166` | `0.5667` → `0.8057` | `15.29%` → `42.99%` | `0.534` → **`0.179`** |
| | `C_direct` / `C_residual` | `7.569±0.110` → `6.150±0.134` | `0.6273` → `0.7865` | `24.39%` → `45.78%` | `0.419` → `0.197` |
| | `CD_c64_proj_direct` / **`CD_c64_proj_residual`** | `6.876±0.209` → `5.724±0.075` | `0.6998` → `0.8090` | `38.06%` → **`46.32%`** | `0.610` → `0.209` |
| **`openc910-1`** (`46`) | `STA_d_place` (zero-param baseline) | **`9.165`** | **`0.8287`** | `38.22%` | `0.282` |
| | `B_direct` / `B_residual` | `13.813±0.274` → `9.882±0.362` | `0.5764` → `0.7953` | `10.58%` → `36.22%` | `0.330` → **`0.218`** |
| | `C_direct` / `C_residual` | `12.348±0.045` → `10.326±0.148` | `0.6621` → `0.7813` | `21.36%` → `37.93%` | `0.293` → `0.262` |
| | `CD_c64_proj_direct` / **`CD_c64_proj_residual`** | `10.930±0.725` → `9.787±0.132` | `0.7516` → `0.8030` | `40.10%` → **`39.56%`** | `0.346` → `0.256` |

**Conclusions (Track 3)**:
1. **`STA_d_place` is an essential sanity baseline**: On held-out `nvdla-small`, `nvdla-large`, and `openc910-1`, raw `d_place` already achieves `R² = 0.8230–0.8307` and beats all `direct` neural regressors trained from scratch on `256` layouts (`openc910-1` `9.165` vs `10.930 ps`).
2. **Signed `asinh` residual learning unlocks dramatic gains over direct prediction**: Across all `5/5` families, `CD_c64_proj_residual` lifts `R²` above `0.79` (`0.7906–0.8090`, improving `+0.0161` to `+0.1092` over `CD_c64_proj_direct`), reduces `all_zero` MAE to `0.137–0.256 ps` (`0` spikes), improves MAE over `STA_d_place` on `Vortex-small` (`4.174 → 3.889 ps`, `B_residual 3.798 ps`) and `Vortex-large` (`3.081 → 2.623 ps`, `R² 0.7103 → 0.8022`), and achieves the highest `Top-1%` recall among learned models on `4/5` families. Notably, on `nvdla-small` and `openc910-1` (`256` training layouts), predicting residual perturbations still struggles to beat raw `STA_d_place` MAE globally because small systematic congestion shifts can add mild bias where `d_place` is already near-unbiased (`Vortex` has larger deterministic post-route optimization shift).

---

## 4. Track 4: Full `5,069`-Layout (`~76k`-Step) `all_zero` Extrapolation Cure Ablations

In [`phase3_full5080_report.md`](phase3_full5080_report.md), scaling training to `5,069` layouts (`~76,035` steps) yielded the strongest non-zero delay (`Pos R²`) models across all 5 families, but introduced severe seed-dependent `all_zero` (`0 ns`) arc extrapolation spikes on unseen `nvdla` families and `Vortex-large`. Here we evaluate four targeted interventions ([`full5080_ablation_per_seed.csv`](../../reproduction/timing/phase3_full5080_ablation/full5080_ablation_per_seed.csv), [`full5080_ablation_3seed_mean_sd.csv`](../../reproduction/timing/phase3_full5080_ablation/full5080_ablation_3seed_mean_sd.csv)):

### 4.1 Hypotheses That Failed: `zero_gate` & `mask_all_zero` (Seed 42/43 Diagnostics)

Both gating/masking variants **exacerbate** OOD `all_zero` spikes rather than suppressing them:

| Seed & Variant | `Vortex-small` AZ MAE | `Vortex-large` OV R² / AZ MAE | `nvdla-small` OV R² / AZ MAE | `nvdla-large` OV R² / AZ MAE |
| :--- | ---: | :---: | :---: | :---: |
| `s43` `CD_c64_proj_clamp_gate` (`--zero-gate`) | `0.279` | `-8.6982 / 98.704 ps` | `-1.5577 / 125.402 ps` | `-0.6188 / 79.227 ps` |
| `s43` `CD_c64_proj_mask_az_clamp` (`mask_all_zero`) | **`38.981`** | `-15.2366 / 157.212 ps` | `-2.0622 / 141.689 ps` | `-1.7195 / 111.690 ps` |
| `s43` `B_clamp_gate` / `s42` `B_clamp_gate` | `0.221 / 0.312` | `0.8053 (0.13) / -12.39 (133.2)` | `-0.5510 (83.6) / -2.475 (154.3)` | `-0.0386 (50.6) / -1.052 (96.2)` |
| `s43` `C_clamp_gate` | `0.219` | `-13.8953 / 145.717 ps` | `-1.2829 / 115.094 ps` | `-0.5010 / 75.227 ps` |
| `s43` `A_5069`: `unclamped → clamped → clamp_geom` | `0.211 → 0.204 → 0.213` | `-2.90 (59.5) → 0.747 (0.30) → 0.747 (0.13)` | `-6.33 (173.0) → -2.14 (137.3) → -2.49 (147.2)` | `-1.21 (77.1) → -4.39 (162.4) → -0.47 (76.0)` |

**Why it fails**: `zero_policy="mask_all_zero"` removes regression targets on `y=0` arcs, while soft gating multiplies predictions by `σ(gate)` but removes direct `y=0` anchoring when the gate underfits unseen `nvdla` structural patterns (`is_top_level` ports / short boundary stubs), causing the positive regressor to predict large arbitrary constants on OOD zero-delay arcs.

### 4.2 Clamping Extrapolated Features (`CD_c64_proj_clamp` & `CD_c64_proj_clamp_geom`, 3 Seeds `42, 43, 44`)

| Family (Split, Layouts) | Variant (`5,069`-Cohort, 3-Seed Mean ± SD) | `overall`: `MAE / R² / Top-1%` | `Pos R²` | **`all_zero` MAE (ps)** |
| :--- | :--- | :---: | ---: | ---: |
| **`Vortex-small`** (val, 48) | `CD_c64_proj_unclamped` | `4.283±0.095 / 0.7728±0.0096 / 45.09%` | `0.7702` | `0.421±0.097` |
| | `CD_c64_proj_clamp` (`fanout`) | `4.249±0.114 / 0.7772±0.0120 / 45.78%` | `0.7746` | `0.229±0.007` |
| | **`CD_c64_proj_clamp_geom`** (`fanout+geom`) | **`4.244±0.107 / 0.7771±0.0121 / 46.50%`** | `0.7746` | **`0.221±0.008`** |
| **`Vortex-large`** (val, 31) | `CD_c64_proj_unclamped` | `3.233±0.550 / 0.5370±0.4325 / 50.68%` | `0.8116` | `12.924±12.213` |
| | `CD_c64_proj_clamp` (`fanout`) | `2.598±0.083 / 0.8082±0.0051 / 57.02%` | `0.8069` | `0.860±0.260` |
| | **`CD_c64_proj_clamp_geom`** (`fanout+geom`) | **`2.576±0.069 / 0.8095±0.0051 / 57.48%`** | `0.8078` | **`0.218±0.016`** |
| **`nvdla-small`** (test, 35) | `CD_c64_proj_unclamped` | `20.565±12.658 / -16.636±15.200 / 16.29%` | `0.7921` | `291.400±246.671` |
| | **`CD_c64_proj_clamp`** (`fanout`, s44 `R²=0.7263`) | **`9.575±2.936 / -0.399±1.083`** `/ 15.36%` | `0.7823` | **`77.496±56.927`** (`-3.8×`) |
| | `CD_c64_proj_clamp_geom` (`fanout+geom`) | `10.403±1.378 / -0.505±0.570 / 3.97%` | `0.7807` | `92.681±25.868` |
| **`nvdla-large`** (test, 24) | `CD_c64_proj_unclamped` | `16.170±8.693 / -15.020±15.200 / 26.22%` | `0.7119` | `233.802±203.155` |
| | `CD_c64_proj_clamp` (`fanout`, s44 `R²=0.6367`) | **`8.514±1.381`** `/ 0.004±0.607 /` **`26.68%`** | `0.7097` | **`53.018±34.103`** (`-4.4×`) |
| | `CD_c64_proj_clamp_geom` (`fanout+geom`) | `8.642±0.539 /` **`0.156±0.184`** `/ 20.43%` | `0.7028` | `54.684±8.863` |
| **`openc910-1`** (test, 46) | `CD_c64_proj_unclamped` | **`9.824±0.321 / 0.7971±0.0188`** `/ 41.82%` | `0.7975` | `1.055±0.067` |
| | `CD_c64_proj_clamp` (`fanout`) | `10.068±0.004 / 0.7864±0.0016 /` **`42.47%`** | `0.7860` | **`0.931±0.142`** |
| | `CD_c64_proj_clamp_geom` (`fanout+geom`) | `10.234±0.286 / 0.7786±0.0130 / 41.94%` | `0.7787` | `1.016±0.221` |

**Per-seed note on `nvdla` residual spikes**: With `--clamp-fanout`, **`seed=44`** eliminates OOD failure across all 5 families (`Vortex-small 0.7861`, `Vortex-large 0.8134 / Top1 58.34%`, `nvdla-small 6.336 / 0.7263 / AZ=14.485 ps`, `nvdla-large 6.966 / 0.6367 / AZ=15.278 ps`, `openc910-1 10.065 / 0.7846`), and across 3 seeds `Vortex-large` `R²` improves from `0.5370 → 0.8095` (`clamp_geom`, `AZ = 0.218 ps`) and `nvdla` `AZ` drops `3.8×–4.4×`. However, seeds `42/43` still hit `AZ=62–125 ps` on `nvdla` when selecting checkpoints after `76k` steps on single-family `Vortex-small` validation—confirming that residual learning (`Track 3`, `AZ ≤ 0.26 ps` everywhere) or multi-family early stopping is a stronger structural fix than input clamping alone.
