# Phase 4 Extensions Report (§8.1 Endpoint Timing Closure, §8.2 Generative Timing Risk Map, & §8.3 Quantile Uncertainty + CQR)

> **Scope**: Implements and evaluates all three Phase 4 second-stage extensions specified in [`CLDRoute_延时预测扩展实施方案.md`](../CLDRoute_延时预测扩展实施方案.md) §8 across all **5 CircuitNet-N14 evaluation families (`184` layouts)** (`Vortex-small`, `Vortex-large`, `nvdla-small`, `nvdla-large`, `openc910-1`):
> - **§8.1 ([`src/timing/phase4_closure.py`](../../src/timing/phase4_closure.py))**: Topological FF/Q → FF/D combinational DAG arrival/WNS/TNS reconstruction (`wire_only` vs `cell_proxy`) and 25%-delay-relief critical-arc intervention proxy.
> - **§8.2 ([`src/timing/phase4_risk_map.py`](../../src/timing/phase4_risk_map.py))**: Full `5,253`-layout 256×256 tile-P95 timing-risk map generation, dedicated `TimingVAE` (`40 ep`), `DeterministicRiskUNet` (`20 ep`), and `task=timing` `TimingControlNet` (`35 ep`, `DDIM-50`, 4 draws).
> - **§8.3 ([`src/timing/phase4_uncertainty.py`](../../src/timing/phase4_uncertainty.py))**: `P10 / P50 / P90` pinball quantile regression + Split Conformalized Quantile Regression (`CQR`) + correlated split-normal Monte Carlo path-level CI propagation (`CD_quantile` vs `CD_quantile_gen`).

---

## 1. §8.1 Endpoint Setup Slack, WNS/TNS & Timing Closure Proxy (`10` Layouts/Family, Seed `42`)

### 1.1 Methodology & Proxy Definition
Using exported `route → route` arc-delay predictions from `phase3_full5080` (`seed=42`: `B`, `C`, `CD_c64_proj`) on `10` representative layouts per family (`50` layouts total), `build_dag_topology` extracts combinational FF/Q → FF/D waves (`up to 24` topological levels, `max(delays_ns)` per arc) and runs longest-path relaxation in two variants:
1. **`wire_only` (`cell_proxy=False`)**: Wire interconnect arrival only (`cell delay = 0`).
2. **`cell_proxy` (`cell_proxy=True`)**: Explicit `14nm` FO4 proxy per combinational cell stage (`0.015 + 0.006 * log1p(fanout) ns`), since raw CircuitNet archives omit Liberty cell arcs and SDC constraints.

For each layout, clock period proxy $T_{\text{clk}}$ is calibrated at the **95th percentile** of Oracle endpoint arrivals ($\sim 5\%$ critical negative-slack endpoints). For closed-loop intervention (`trace_critical_arcs`), the top-5% worst predicted endpoints backtrace their critical net edges, grant a **25% delay reduction (`0.75×`)** on those flagged arcs in the true Oracle post-route graph, and measure true realized **`WNS Gain %`** and **`TNS Gain %`**.

### 1.2 Cross-Family Results (`wire_only` & `cell_proxy`)

Source: [`closure_all_families_wire_only.csv`](../../reproduction/timing/phase4_closure/closure_all_families_wire_only.csv) and [`closure_all_families_cell_proxy.csv`](../../reproduction/timing/phase4_closure/closure_all_families_cell_proxy.csv).

| Family (`10` layouts) | Model | `wire_only`: `Arr MAE (ps) / R² / ρ` | `wire_only`: `WNS Err (ps) / F1 / Crit Jacc` | **`wire_only`: `WNS Gain / TNS Gain`** | `cell_proxy`: `Arr MAE (ps) / R² / F1` | **`cell_proxy`: `WNS Err (ps) / WNS Gain / TNS Gain`** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`Vortex-small`** | `B` | `8.59 / 0.6359 / 0.9703` | `124.4 / 0.406 / 0.278` | `3.38% / 21.65%` | `8.58 / 0.8201 / 0.608` | `71.8 / 3.35% / 13.26%` |
| | `C` | `7.77 / 0.6712 / 0.9757` | `123.1 / 0.506 / 0.304` | `3.28% / 24.90%` | `7.76 / 0.8367 / 0.669` | `67.6 / 3.35% / 16.59%` |
| | **`CD_c64_proj`** | **`7.40 / 0.6907 / 0.9766`** | **`121.1 / 0.512 / 0.314`** | **`4.64% / 26.39%`** | **`7.40 / 0.8456 / 0.675`** | **`65.0 / 3.87% / 16.90%`** |
| **`Vortex-large`** | `B` | `9.64 / -0.5333 / 0.9873` | `2242.9 / 0.665 / 0.445` | `10.67% / 30.31%` | `9.61 / 0.3434 / 0.758` | `2212.1 / 10.28% / 24.42%` |
| | `C` | **`7.56 / 0.7395`** `/ 0.9876` | `640.7 /` **`0.681 / 0.503`** | **`16.26% / 33.58%`** | **`7.54 / 0.8867 / 0.771`** | `530.3 /` **`13.71% / 26.68%`** |
| | `CD_c64_proj` | `7.79 / 0.7180 / 0.9871` | **`630.5`** `/ 0.669 / 0.500` | `15.57% / 33.07%` | `7.76 / 0.8777 / 0.761` | **`524.6`** `/ 12.17% / 25.43%` |
| **`nvdla-small`** | `B` | `16.45 / 0.8912 / 0.9848` | `157.2 / 0.531 / 0.555` | **`29.28%`** `/ 73.45%` | `16.44 / 0.9407 / 0.670` | `133.1 /` **`28.94%`** `/ 67.28%` |
| | `C` | `18.62 / 0.8646 / 0.9864` | `185.1 / 0.384 / 0.603` | `26.84% / 75.69%` | `18.62 / 0.9261 / 0.558` | `161.4 / 27.52% /` **`68.39%`** |
| | **`CD_c64_proj`** | `18.59 / 0.8682 / 0.9857` | `167.4 / 0.441 /` **`0.609`** | `26.96% /` **`75.92%`** | `18.58 / 0.9282 / 0.584` | `154.5 / 28.76% / 68.21%` |
| **`nvdla-large`** | `B` | `37.95 / 0.6230 / 0.9776` | `861.8 / 0.151 / 0.280` | `0.50% / 46.19%` | `37.92 / 0.7554 / 0.426` | `719.8 / 3.45% / 46.31%` |
| | `C` | **`32.31 / 0.7129 / 0.9832`** | `808.8 / 0.186 /` **`0.405`** | **`9.25% / 56.85%`** | **`32.29 / 0.8137`** `/ 0.460` | `669.3 /` **`4.94% / 48.86%`** |
| | `CD_c64_proj` | `33.00 / 0.7031 / 0.9828` | **`739.6 / 0.199`** `/ 0.399` | `8.25% / 55.68%` | `32.98 / 0.8076 /` **`0.474`** | **`642.8`** `/ 4.75% / 48.81%` |
| **`openc910-1`** | `B` | `40.49 / 0.5779 / 0.9556` | `401.9 / 0.091 / 0.232` | `9.06% / 24.79%` | `40.35 / 0.6996 / 0.174` | `338.7 / 3.85% / 20.69%` |
| | `C` | **`33.37`** `/ 0.7135 / 0.9723` | `399.1 / 0.170 / 0.343` | `10.54% / 31.80%` | **`33.26`** `/ 0.7961 / 0.274` | `347.8 / 5.54% / 25.39%` |
| | **`CD_c64_proj`** | `33.52 /` **`0.7263 / 0.9731`** | **`389.9 / 0.236 / 0.365`** | **`11.75% / 32.87%`** | `33.40 /` **`0.8051 / 0.316`** | `351.5 /` **`7.18% / 26.11%`** |

**Conclusions (§8.1)**:
1. Even when propagating predicted arc delays up to 24 combinational hops, **endpoint arrival ranking correlates very strongly with post-route Oracle STA (`ρ = 0.973–0.988` across all families)**.
2. **Spatial context translates directly into superior endpoint timing closure on large unseen designs**: On `nvdla-large`, pure graph `B` misses critical paths (`WNS Gain = 0.50%`, `F1 = 0.151`, `Crit Jacc = 0.280`), while `C` and `CD_c64_proj` recover **`8.25%–9.25%` WNS gain** (`+16×`), cut `WNS Err` by `122 ps` (`CD_c64_proj`), and lift `TNS Gain` from `46.19% → 55.68%–56.85%`. On `openc910-1`, `CD_c64_proj` lifts violation `F1` from `0.091 → 0.236` (`wire_only`) / `0.174 → 0.316` (`cell_proxy`) and achieves top `WNS Gain` (**`11.75%` / `7.18%`**) and `TNS Gain` (**`32.87%` / `26.11%`**).
3. On `Vortex-large`, `B`'s `seed=42` `all_zero` spike (`91.7 ps`) corrupts arrival `R²` (`-0.5333`) and `WNS Err` (`2242.9 ps`), whereas `C`/`CD_c64_proj` keep `R² = 0.718–0.740` (`0.878–0.887` `cell_proxy`) and cut `WNS Err` by `~3.5×` (`525–631 ps`).

---

## 2. §8.2 Generative 256×256 Timing Risk Map (`5,253` Layouts, Seed `42`)

Using `_tile_p95_map` (`np.lexsort` projection of valid `route` pin-to-pin arc P95 delays onto active 256×256 tiles, `scale_ns = 0.016261125`, `z_max = 2.393567`), we exported all **`5,253`** layouts (`5,069` train + `184` val/test) and trained:
- **`TimingVAE`** (`CongestionVAE(C_label=1, latent_ch=8, base_ch=64)`, `40 epochs`, `val_l1 = 0.05812`, `min_ch_std = 1.4060`, `mean_ch_std = 1.5782`).
- **`DeterministicRiskUNet`** (`in_ch=11, base=48`, `20 epochs`, weighted `masked_hotspot_l1`).
- **`TimingControlNet` (`task=timing`)** (`LatentUNet(base=128)` + `MultiScaleConditioner(in_ch=11, base=128)`, `35 epochs`, v-prediction MSE, evaluated with `DDIM-50` over `N=4` draws).

Source: [`risk_map_comparison.json`](../../reproduction/timing/phase4_risk_map/risk_map_comparison.json) and [`vae_eval_summary.json`](../../reproduction/timing/phase4_risk_map/timing_vae/vae_eval_summary.json).

| Family (Layouts) | `TimingVAE` Oracle Recon: `MAE (ps) / ρ / Top-10%` | `DetRiskUNet` (20 ep): `MAE (ps) / ρ / Top-10% / Top-5%` | `TimingControlNet` DDIM-50 (35 ep, N=4): `MAE (ps) / ρ / Top-10% / Top-5%` |
| :--- | :---: | :---: | :---: |
| **`Vortex-small`** (`48`) | `9.20 / 0.8771 / 78.97%` | **`26.74 / 0.3173`** `/ 13.57% / 7.57%` | `27.50 / 0.2797 /` **`13.70% / 7.67%`** |
| **`Vortex-large`** (`31`) | `10.04 / 0.8753 / 81.64%` | **`28.45 / 0.2350 / 15.95% / 8.19%`** | `30.01 / 0.1121 / 12.33% / 5.54%` |
| **`nvdla-small`** (`35`) | `13.78 / 0.8919 / 75.60%` | **`39.46 / 0.3544 / 24.73% / 12.79%`** | `42.85 / 0.2439 / 22.50% / 12.62%` |
| **`nvdla-large`** (`24`) | `29.10 / 0.8825 / 55.26%` | **`48.27 / 0.3320 / 25.82% / 15.18%`** | `56.46 / 0.0993 / 18.69% / 10.99%` |
| **`openc910-1`** (`46`) | `68.94 / 0.8750 / 31.72%` | **`62.11 / 0.3955`** `/ 21.83% / 12.33%` | `78.45 / 0.2563 /` **`22.26% / 13.60%`** |

**Honest Findings (§8.2)**:
- **VAE compression succeeds cleanly**: `TimingVAE` reconstructs tile P95 risk maps with `ρ = 0.875–0.892` across all 5 families (`0` posterior collapse). Note `openc910-1` recon `MAE = 68.94 ps` reflects clipping (`z_max = 2.3936`) on extreme out-of-distribution delay tails beyond the training 99th-percentile scale.
- **Pure 2D image-to-image timing risk prediction is fundamentally weaker than edge-graph prediction (`CD_c64_proj`)**: Neither `DetRiskUNet` (`ρ = 0.235–0.396`, `Top-10% 13.6%–25.8%`) nor the unmasked latent diffusion `TimingControlNet` (`ρ = 0.099–0.280`, `Top-10% 12.3%–22.5%`) comes close to edge-graph timing accuracy (`R² = 0.72–0.81`). In addition, unconditional pixel/latent loss on sparse non-rectangular masks (`mask` only applied at evaluation for LDM, not inside latent diffusion MSE) makes generative LDM slightly underperform `DetRiskUNet` (`MAE 27.5–78.5 ps` vs `26.7–62.1 ps`), while marginally tying/improving `Top-10%/Top-5%` recall on `Vortex-small` and `openc910-1`. Physically, two overlapping wires occupying the same spatial tile can have vastly different delays depending on **netlist fanout and driver topology**, which are absent from 2D raster maps alone.

---

## 3. §8.3 Quantile Uncertainty, Conformalized Quantile Regression (`CQR`), & Path-Level CI (`256`-Cohort, Seed `42`)

`QuantileGraphTimingNet` replaces the 4-channel point head with `4 × 3` quantiles `[P10, P50, P90]` trained via monotonic quantile regression (`pinball loss`, `15 ep`) with `clamp_fanout`, calibrated on `48` `Vortex-small` validation layouts via Split CQR (targeted **80% coverage**) and Monte Carlo path propagation (`512` split-normal draws per path, `up to 150` top paths/layout across the first `3` layouts/family = `450` paths/family).

- **`CD_quantile` Calibration**: `cqr_delta_all_z = +0.01124`, `cqr_delta_pos_z = +0.00616`, `empirical_rho_layout = 0.05` (`1,200,000` samples).
- **`CD_quantile_gen` Calibration** (adding `[gen_mean, gen_var]` from `463` cached N14 Congestion DDIM maps): `cqr_delta_all_z = -0.00349`, `cqr_delta_pos_z = -0.01251`, `empirical_rho_layout = 0.05`.

Source: [`CD_quantile/uncertainty_summary.json`](../../reproduction/timing/phase4_uncertainty/CD_quantile/uncertainty_summary.json) and [`CD_quantile_gen/uncertainty_summary.json`](../../reproduction/timing/phase4_uncertainty/CD_quantile_gen/uncertainty_summary.json).

| Family (Layouts) | Arm | `P50`: `MAE (ps) / R² / Top-1%` | Edge 80% Cov (`raw → cal`) | Cal Width (ps) | `Pos` Cal Cov | **`Top-1%` Arc Cal Cov** | Path 80% CI (`ind → corr`) |
| :--- | :--- | :---: | :---: | ---: | ---: | ---: | :---: |
| **`Vortex-small`** (`48`) | `CD_quantile` | **`4.861`** `/ 0.7249 / 37.52%` | `77.0% → 80.0%` | **`13.73`** | `80.0%` | `48.2%` | `55.1% → 55.3%` |
| | **`CD_quantile_gen`** | `4.886 /` **`0.7318 / 39.09%`** | `80.9% → 80.0%` | `15.36` | `80.0%` | **`63.5%`** | **`55.3% → 55.3%`** |
| **`Vortex-large`** (`31`) | `CD_quantile` | **`2.825`** `/ 0.7644 /` **`48.89%`** | `77.2% → 80.8%` | **`8.65`** | `81.2%` | `64.3%` | `0.0% → 0.0%` |
| | **`CD_quantile_gen`** | `2.893 /` **`0.7648`** `/ 46.72%` | `82.7% → 81.6%` | `10.23` | `81.1%` | **`76.1%`** | `0.0% →` **`0.7%`** |
| **`nvdla-small`** (`35`) | `CD_quantile` | `6.215 / 0.7401 / 42.33%` | `76.0% → 79.0%` | `15.60` | `80.1%` | `16.0%` | `30.4% → 39.6%` |
| | **`CD_quantile_gen`** | **`5.960 / 0.7687 / 45.32%`** | `81.8% →` **`81.0%`** | `18.40` | `81.5%` | **`46.5%`** | **`42.7% → 55.3%`** |
| **`nvdla-large`** (`24`) | `CD_quantile` | `7.623 / 0.6094 / 29.62%` | `73.3% → 76.6%` | `15.47` | `76.5%` | `2.7%` | `0.0% → 0.0%` |
| | **`CD_quantile_gen`** | **`7.076 / 0.6694 / 39.36%`** | `79.8% →` **`79.0%`** | `17.98` | **`78.2%`** | **`26.2%`** | `0.0% → 0.0%` |
| **`openc910-1`** (`46`) | `CD_quantile` | `12.448 / 0.6626 / 32.75%` | `74.2% → 76.8%` | `23.75` | `76.5%` | `0.4%` | `0.0% → 0.0%` |
| | **`CD_quantile_gen`** | **`10.910 / 0.7527 / 41.53%`** | `82.7% →` **`82.1%`** | `30.06` | **`81.5%`** | **`31.3%`** | **`3.1% → 6.7%`** |

**Conclusions (§8.3)**:
1. **CQR calibrates edge-level 80% coverage across unseen SoCs**: `CD_quantile_gen` achieves **`79.0%–82.1%` calibrated 80% edge coverage** across all 5 families (`Vortex-small 80.0%`, `Vortex-large 81.6%`, `nvdla-small 81.0%`, `nvdla-large 79.0%`, `openc910-1 82.1%`).
2. **Generative congestion variance maps (`[gen_mean, gen_var]`) act as a powerful tail-uncertainty signal**: Adding `gen_cong` raises unseen-family `P50` accuracy (`nvdla-large` `R² 0.6094 → 0.6694`, `openc910-1` `0.6626 → 0.7527`) and **dramatically rescues `Top-1%` critical-tail interval coverage** on every single family (`nvdla-small` `16.0% → 46.5%`, `nvdla-large` **`2.7% → 26.2%`**, `openc910-1` **`0.4% → 31.3%`**).
3. **Path-level CI limitation identified transparently**: While within-layout residual correlation adjustment helps where paths are shorter/unbiased (`nvdla-small`: `CD_quantile 30.4% → 39.6%`, `CD_quantile_gen 42.7% → 55.3%`; `openc910-1`: `3.1% → 6.7%`), deep multi-hop critical paths on large SoCs (`Vortex-large`, `nvdla-large`, `openc910-1`) have near-`0%` raw path-sum coverage because summing along correlated tail arcs amplifies any edge tail under-coverage (`Top-1%` cov `26%–31%`) and systematic inter-hop correlation exceeds `rho_layout = 0.05`. Future work should calibrate path-level conformal intervals directly at path granularity rather than edge-only CQR.
