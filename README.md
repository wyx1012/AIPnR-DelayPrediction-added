<div align="center">

# DiffTiming

### Transferring Diffusion-Pretrained Routability Representations for Data-Efficient Interconnect Delay Prediction

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge)](LICENSE)
[![HuggingFace Checkpoints](https://img.shields.io/badge/🤗_Checkpoints-DiffTiming--checkpoints-orange?style=for-the-badge)](https://huggingface.co/yongxiao1012/DiffTiming-checkpoints)
[![HuggingFace Dataset](https://img.shields.io/badge/🤗_Dataset-DiffTiming--dataset-orange?style=for-the-badge)](https://huggingface.co/datasets/yongxiao1012/DiffTiming-dataset)

</div>

---

## Overview

**DiffTiming** studies whether 2D spatial representations pretrained for routability/congestion prediction can transfer to arc-level post-route interconnect delay prediction (`driver → sink`, 4-channel SDF: `early-rise`, `late-rise`, `early-fall`, `late-fall`) **without reverse diffusion at inference (`Zero-DDIM`)**.

- **DDIM-free transfer interface (`src/timing/routing_context.py`, `src/timing/unified_timing.py`)**: A frozen CLDRoute `MultiScaleConditioner` maps input layout rasters to `c64 ∈ ℝ^{128×64×64}` in one forward pass (`3.18–3.72 ms` on RTX 4090, `<0.3%` of end-to-end latency). Ordered **9-point bilinear sampling** (driver, sink, two one-bend elbows, midpoint, and four net bounding-box probes) aligns raw rasters and `c64` maps to directed arcs without post-route Steiner trees, fused via endpoint-queried **`SpatialCrossAttnFusion`** (`V=K`, scale-wise `LayerNorm`, `d_a=48`).
- **Pluggable across four GNN backbones (`src/timing/external_baselines.py`, `src/timing/hetero_dag_model.py`)**: `CircuitNet2GNN`, `TimingGCN`, `PreRoutGNN`, and our **`DT-GNN`** hybrid heterogeneous DAG model (multi-aggregator fusion, gated virtual global node, `WaveSweep`, NNLS Elmore `asinh` residual, and `detach()`-decoupled point/interval heads; implemented as `DTGNNTimingModel = UnifiedV2TimingModel` in `src/timing/unified_timing.py` for checkpoint compatibility).
- **Two operating modes**: **`DiffTiming-Fast` (`+cond_full`)** uses `{raw, c64}` deterministically with zero DDIM steps (default); **`Gen` (`+cond_gen`)** optionally appends pixel-wise mean/variance `[μ_gen, σ²_gen]` from `N=8` DDIM congestion samples.

> **快速导航与完整报告**：
> - 综合评审与路线图：[`p0_to_p2_comprehensive_experimental_review.md`](docs/timing_reports/p0_to_p2_comprehensive_experimental_review.md) · [`DELAY_PREDICTION_PROGRESS_AND_ROADMAP.md`](docs/DELAY_PREDICTION_PROGRESS_AND_ROADMAP.md) · [`CLDRoute_延时预测扩展实施方案.md`](docs/CLDRoute_延时预测扩展实施方案.md) · [`difftiming_evidence_audit_and_roadmap.md`](docs/timing_reports/difftiming_evidence_audit_and_roadmap.md)（[`.html`](docs/timing_reports/difftiming_evidence_audit_and_roadmap.html)）
> - 核心对比报告：[`DT-GNN 全量结果 (.md)`](docs/timing_reports/unified_v2_comparison_and_conclusions.md)（[`.html`](docs/timing_reports/unified_v2_comparison_and_conclusions.html) / [`.pdf`](docs/timing_reports/unified_v2_comparison_and_conclusions.pdf)）· [`Phase 5 Plan B (.md)`](docs/timing_reports/phase5_comparison_and_conclusions.md)（[`.html`](docs/timing_reports/phase5_comparison_and_conclusions.html) / [`.pdf`](docs/timing_reports/phase5_comparison_and_conclusions.pdf)）
> - 汇报材料：[`21 页汇报 PPT`](docs/timing_reports/CLDRoute_Phase5_汇报.pptx) · [`逐页详解 (.html)`](docs/timing_reports/CLDRoute_Phase5_V2_PPT每页详细讲解.html)
> - 汇总 CSV/JSON：[`aggregated_v2/`](reproduction/timing/phase5_unified/aggregated_v2/) · [`step5_p0_closure/`](reproduction/timing/phase5_unified/step5_p0_closure/) · [`step6_iccad_closure/`](reproduction/timing/phase5_unified/step6_iccad_closure/)

---

## Final Benchmark Results Summary

All metrics are computed per design (pooling valid delay scalars across that design's layouts) and averaged unweighted across designs. Unless labeled as upstream-seed audits, SDs reflect downstream timing seeds `42/43/44`. **`Unseen-3`** (`105` layouts: `NVDLA-s 35`, `NVDLA-l 24`, `OpenC910 46`) is the primary zero-overlap benchmark; **`Extended-4`** (`136` layouts) adds `Vortex-l (31)` (appears in official `CLD_10368` upstream val only; `0` overlap with `CLD_4688` / `SupCond_4688`).

### 1. Cross-Backbone Transfer on 14nm `Full-5069` (12 ep, 3 downstream seeds)

Injecting frozen CLDRoute spatial conditioning (`Fast, CLD_10368`) improves `Unseen-3` macro MAE for **12/12** backbone–seed pairs (`-9.1%` to `-15.4%`) and lifts Top-1% high-delay tail recall by `+10.6` to `+19.2 pp`.

| Backbone / Variant | Pretrain Pairs | Unseen-3 MAE (ps) ↓ | Unseen-3 $R^2$ ↑ | Unseen-3 Top-1% ↑ | Extended-4 MAE (ps) ↓ | Extended-4 $R^2$ ↑ | Extended-4 Top-1% ↑ | Extended-4 AZ (ps) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| CircuitNet2GNN (`none`) | — | 10.387 ± 0.339 | 0.2695 | 8.66% | 8.440 ± 0.241 | 0.4024 | 20.21% | 31.269 |
| CircuitNet2GNN (`Fast, CLD_10368`) | 10,368 | 9.446 ± 0.482 | 0.3940 | 23.83% | 7.702 ± 0.359 | 0.4974 | 32.04% | 27.673 |
| PreRoutGNN (`none`) | — | 8.343 ± 0.345 | 0.6151 | 25.62% | 6.908 ± 0.250 | 0.6627 | 32.93% | 10.084 |
| PreRoutGNN (`Fast, CLD_10368`) | 10,368 | 7.225 ± 0.190 | 0.7461 | 44.81% | 5.997 ± 0.147 | 0.7638 | 48.34% | 8.083 |
| TimingGCN (`none`) | — | 7.930 ± 0.005 | 0.7016 | 28.98% | 6.604 ± 0.046 | 0.7239 | 36.33% | 5.803 |
| TimingGCN (`Fast, CLD_10368`) | 10,368 | 6.711 ± 0.213 | 0.7741 | 44.40% | 5.607 ± 0.142 | 0.7853 | 48.25% | 0.404 |
| **DT-GNN (`none`)** | — | 7.328 ± 0.176 | 0.7428 | 36.14% | 6.112 ± 0.115 | 0.7611 | 41.64% | 0.179 |
| DT-GNN (`PlaceCNN-7ch`) | — | 7.309 ± 0.205 | 0.7450 | 38.96% | 6.082 ± 0.167 | 0.7631 | 43.73% | 1.384 |
| DT-GNN (`RawFull-11ch`) | — | 6.625 ± 0.060 | 0.7893 | 42.49% | 5.568 ± 0.038 | 0.7982 | 46.43% | **0.247** |
| DT-GNN (`ScratchCond-11ch`) | — | 6.669 ± 0.079 | 0.7884 | 45.68% | 5.589 ± 0.073 | 0.7973 | 49.21% | 1.031 |
| DT-GNN (`SupCond_4688`) | 4,688 | 6.461 ± 0.112 | 0.7929 | 46.44% | 5.421 ± 0.080 | 0.8013 | 49.84% | 0.852 |
| DT-GNN (`Fast, CLD_10368`) | 10,368 | 6.507 ± 0.250 | 0.7949 | **46.76%** | 5.457 ± 0.187 | 0.8025 | **50.10%** | 1.641 |
| DT-GNN (`Fast, CLD_4688`) | 4,688 | **6.445 ± 0.186** | 0.7921 | 44.51% | **5.408 ± 0.155** | 0.8007 | 48.32% | 2.101 |
| DT-GNN (`Gen, CLD_10368`) | 10,368 | 6.463 ± 0.084 | **0.7960** | 45.62% | 5.419 ± 0.069 | **0.8051** | 49.24% | 0.596 |

*(AZ bold excludes `none` and `A1`; `PlaceCNN-7ch` uses 7 placement channels; `RawFull-11ch` / `ScratchCond-11ch` are matched 11-channel from-scratch controls including GR/eGR.)*

### 2. Matched-4688 Pretraining (`CLD_4688` vs `SupCond_4688`) & Equal-Epoch Upstream-Seed Audit

**Fixed upstream checkpoint (3 downstream seeds `42/43/44`, `ΔMAE = Sup − CLD`, `+` favors CLD):**

| Backbone / Budget (ep) | SupCond Unseen-3 | CLD_4688 Unseen-3 | MAE Red. | Extended-4 (Sup → CLD) | U3 Seed Wins | NVDLA-s / NVDLA-l / OpenC910 Δ (ps) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| DT-GNN, 256 (15 ep†) | 7.505 ± 0.255 | 7.103 ± 0.166 | +5.36% | 6.294 → 5.984 | 3/3 | +0.179 / +0.135 / +0.892 |
| TimingGCN, 256 (15 ep†) | 7.563 ± 0.156 | 7.241 ± 0.125 | +4.25% | 6.295 → 6.049 | 3/3 | — |
| DT-GNN, 512 (12 ep) | 7.015 ± 0.177 | 6.759 ± 0.046 | +3.65% | 5.891 → 5.688 | 3/3 | +0.015 / −0.037 / +0.790 |
| DT-GNN, 1,024 (12 ep) | 6.631 ± 0.113 | **6.438 ± 0.031** | +2.92% | 5.577 → 5.420 | 3/3 | +0.083 / −0.064 / +0.562 |
| DT-GNN, 5,069 (12 ep) | 6.461 ± 0.112 | 6.445 ± 0.186 | +0.25% | 5.421 → 5.408 | 1/3 | −0.202 / −0.188 / +0.439 |

*(†Legacy 15-ep 256-layout batch, distinct from the nested 12-ep curve. With the fixed upstream checkpoint, `CLD_4688` trained on `1,024` timing-labeled layouts reaches `6.438 ps` on `Unseen-3` — close to full `5,069` (`6.445 ps`) and below both full-data 11-channel scratch controls (`6.625` / `6.669 ps`). Low-label budgets count downstream timing labels only.)*

**Equal-epoch `100 ep` 3-upstream-seed audit (`dn=42`, fixed VAE; equal epochs ≠ equal wall-clock cost):**

| Protocol (SD source) | Budget | Split | SupCond (ps) | CLD_4688 (ps) | ΔMAE (ps) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 100 ep (3 up seeds, `dn=42`) | 512 | U3 | 7.049 ± 0.037 | **6.954 ± 0.131** | +0.095 |
| 100 ep (3 up seeds, `dn=42`) | 512 | E4 | 5.925 ± 0.034 | **5.845 ± 0.106** | +0.080 |
| 100 ep (3 up seeds, `dn=42`) | 1,024 | U3 | 6.660 ± 0.118 | 6.673 ± 0.197 | −0.013 |
| 100 ep (3 up seeds, `dn=42`) | 1,024 | E4 | 5.609 ± 0.094 | 5.592 ± 0.156 | +0.017 |
| Single-seed ref (`dn=42`): `RawFull-11ch` / `ScratchCond-11ch` | 5,069 | U3 | `6.603` / `6.631` | — | — |

At downstream seed `42`, the `1,024`-layout `CLD_4688` mean across three upstream seeds (`6.673 ± 0.197 ps`) sits slightly above both single-seed full-data scratch controls (`6.603` / `6.631 ps`), demonstrating that the fixed-checkpoint low-label advantage is sensitive to upstream initialization.

**Cross-design post-hoc physical bucketing (`n=1,024`, 3 dn seeds; overlapping buckets; uses `n=512` Elmore prior, max `ΔMAE` offset `≤0.001 ps` @ `1,024` / `0.017 ps` @ `5,069`):**

| Design (Total Δ) | Long Wire (`≥66.53 µm`) Share / ΔMAE | High Congestion (`≥0.75`) Share / ΔMAE | Heavy Tail (`>50 ps`) Share / ΔMAE |
| :--- | :---: | :---: | :---: |
| `OpenC910` (+0.563 ps) | **19.5%** / **+2.850 ps** | **54.7%** / +1.014 ps | **20.3%** / +3.135 ps |
| `NVDLA-s` (+0.082 ps) | 12.0% / +0.422 ps | 24.6% / +0.163 ps | 10.4% / +0.444 ps |
| `NVDLA-l` (−0.064 ps) | 12.3% / −0.535 ps | 28.1% / −0.229 ps | 10.2% / −0.621 ps |

### 3. 28nm Placement-Only Double-Strict 3-Fold CV (`753` layouts, DEF-place pins, GR/eGR masked)

| Metric (9 runs/arm) | `I0_none` | `I1_raw` (6ch) | `I2_CNN` | `I3_sup` | `I4_cld` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Macro MAE (ps) ↓** | 5.259 | 5.137 | 5.185 | **5.091** | 5.113 |
| **Macro $R^2$ ↑** | 0.6685 | **0.6851** | 0.6794 | 0.6817 | 0.6829 |
| **Macro Top-1% ↑** | 69.37% | 70.71% | **71.60%** | 71.18% | 71.06% |
| **Macro LW-$R^2$ ↑** | 0.6119 | **0.6340** | 0.6265 | 0.6293 | 0.6304 |

`I4_cld` wins `2/3` held-out folds over `I3_sup`, yet macro MAE reaches near parity (`Δ = 0.022 ps`) and simple 6-channel raw rasters (`I1_raw`) lead macro $R^2$ and LW-$R^2$.

### 4. Spatial Interface Ablation, RTX 4090 Profiling & FO4 Endpoint Arrival-Time Proxy

**`2×2` spatial interface ablation (`N14-512`, `CLD_4688`, 12 ep, Extended-4, 3 seeds):**

| Variant | MAE (ps) ↓ | $R^2$ ↑ | Top-1% ↑ | OpenC910 (ps) ↓ |
| :--- | :---: | :---: | :---: | :---: |
| `A_2pt_mean` (2-pt + mean) | 5.783 ± 0.110 | 0.7797 | 45.12% | 9.054 |
| `B_2pt_attn` (2-pt + attn) | 5.760 ± 0.017 | 0.7837 | 44.64% | 9.011 |
| `C_9pt_mean` (9-pt + mean) | **5.684 ± 0.066** | **0.7861** | 45.80% | 8.815 |
| `D_9pt_attn` (9-pt + attn) | 5.688 ± 0.035 | 0.7860 | **46.07%** | **8.791** |

**RTX 4090 inference profiling (`OpenC910`, `2.21M` arcs; frozen conditioner `3.18–3.72 ms`, `<0.3%`):**

| Model / Mode | Trainable / Frozen | Latency (ms) | VRAM (GB) |
| :--- | :---: | :---: | :---: |
| PreRoutGNN (`Fast`) | 337K / 1.39M | **1,162.0** | 10.09 |
| TimingGCN (`Fast`) | 332K / 1.39M | 1,212.9 | **9.25** |
| DT-GNN (`none`, separate run) | 512K / 0 | 2,218.9 | 12.59 |
| DT-GNN (`Fast`, Zero-DDIM) | 551K / 1.39M | 1,904.9 | 12.76 |
| DT-GNN (`Gen`, DDIM-100, additive est.) | 565K / 26.37M | 13,195.0 (`~6.9×`) | 12.77 |

**14nm FO4 endpoint arrival-time proxy (`Unseen-3`, 105 layouts; 95th-pct clock; not signoff STA; 3-seed bold):**

| Model / Mode | Arr MAE (ps) ↓ | $R^2$ ↑ | Viol F1 ↑ | Regret@5% (ps) ↓ |
| :--- | :---: | :---: | :---: | :---: |
| CircuitNet2GNN (`none`, 3 seeds) | 31.26 ± 0.06 | 0.7912 | 0.365 | 53.9 |
| CircuitNet2GNN (`Fast`, 3 seeds) | 30.67 ± 1.14 (−1.9%) | 0.8133 | 0.352 | 39.7 |
| PreRoutGNN (`none`, 3 seeds) | 32.03 ± 1.32 | 0.7845 | 0.323 | 53.6 |
| PreRoutGNN (`Fast`, 3 seeds) | 28.96 ± 1.38 (−9.6%) | 0.8294 | 0.436 | 39.0 |
| TimingGCN (`none`, 3 seeds) | 31.38 ± 1.21 | 0.7901 | 0.401 | 52.2 |
| TimingGCN (`Fast`, 3 seeds) | 28.39 ± 1.16 (−9.5%) | 0.8352 | 0.454 | **37.0** |
| TimingGCN (`Gen`, s42 ref) | 27.15 | 0.8485 | 0.478 | 36.6 |
| DT-GNN (`Fast`, 3 seeds) | 25.92 ± 0.81 | 0.8551 | 0.518 | 39.3 |
| DT-GNN (`Gen`, 3 seeds) | **25.55 ± 0.09** | **0.8594** | **0.531** | 38.8 |

Across `fo4_scale ∈ {0.0, 0.5, 1.0, 2.0}` (3-seed means `42/43/44`), `Fast` improved all four endpoint metrics over `none` on both **TimingGCN** (`≥2.99 ps` MAE, `≥12.1 ps` Regret@5%, `+0.0314` $R^2$, `+0.049` Viol F1) and **PreRoutGNN** (`≥3.05 ps` MAE, `≥12.1 ps` Regret@5%, `+0.0305` $R^2$, `+0.092` Viol F1); on **CircuitNet2GNN**, `Fast` improved MAE (`≥0.59 ps`), Regret@5% (`≥11.0 ps`), and $R^2$ (`≥+0.0162`) across all four scales while Viol F1 shifted `−0.001` to `−0.016`. Across all four FO4 scales, `DT-GNN (Gen)` led on arrival-time MAE, $R^2$, and violation F1, while `TimingGCN (Fast)` led on Regret@5% among 3-seed arms.

---

## Scope & Validity Boundaries

1. **Input stage & channel parity**: N14 uses route-stage pin coordinates and 11-channel rasters (incl. GR/eGR); matched 11-channel scratch controls (`RawFull-11ch`, `ScratchCond-11ch`) isolate pretraining gains from GR/eGR channels on N14, while placement-only claims rest on N28.
2. **Single-design concentration**: Matched diffusion gains over supervised pretraining concentrate on long, heavily congested, heavy-tail `OpenC910` arcs; downstream seeds do not expand independent held-out architectures.
3. **Pretraining budget & upstream variance**: Main curves train `CLD_4688` longer than 40-ep `SupCond_4688` with one upstream checkpoint. The equal-epoch `100 ep` 3-upstream-seed audit (fixed VAE; equal epochs ≠ equal wall-clock cost) retains lower mean MAE for diffusion at `512` layouts but reaches near parity with wider upstream-seed variance at `1,024`. Low-label budgets count downstream timing labels only.
4. **Dev-exposure & adaptation**: `NVDLA-small` error inspection motivated our gated virtual global node (dev-exposed); external backbones share our unified Smooth-$\ell_1$ recipe.
5. **Uncertainty & proxy STA**: Raw `[Q10, Q90]` Tail-PICP (`17.9%–25.4%` on N14-256) serves purely as diagnostic ablation; Liberty/SDC signoff libraries remain unavailable, so FO4 endpoint propagation validates error aggregation rather than signoff STA.

---

## Repository Structure, Scripts & External Dependencies

This standalone **DiffTiming** repository contains **no** upstream CLDRoute source code, figures (`assets/`), or unrelated DRC/baseline scripts.

- **`src/timing/`**: Core pipeline (`build_manifest.py`, `dataset.py`, `stages.py`, `layout_cache.py`, `routing_context.py`, `model.py`), `DT-GNN` / legacy `Unified-V1` (`hetero_dag_model.py`, `unified_timing.py`), external adapters (`external_baselines.py`), Phase 3/4/5 scripts (`ablation_models.py`, `ablation_engine.py`, `phase4_{closure,risk_map,uncertainty}.py`, `path_cqr.py`), and the **5 sanitized Step 6 ICCAD closure scripts**:
  - `run_step6_p0_2x2_spatial_ablation.py` — `2×2` probe × attention ablation (`N14-512`, `CLD_4688`)
  - `run_step6_p0_11ch_controls.py` — matched 11-channel `RawFull-11ch` & `ScratchCond-11ch` controls
  - `run_step6_p1_openc910_bucketing.py` — cross-design long-wire / congestion / heavy-tail post-hoc bucketing
  - `run_step6_p1_fo4_sensitivity.py` — multi-FO4 (`0.0–2.0×`) endpoint arrival-time proxy sweep
  - `run_step6_p2_pretrain_and_resamples.py` — `draw_r1/r2` resamples, `SupCond_100ep`, and 3-upstream-seed `LDM_4688`
- **`docs/`**: Design specs, roadmap, phase reports, interactive HTML audits, and presentation slides.
- **`reproduction/timing/`**: Aggregated CSV/JSON metrics and audit artifacts (incl. [`step5_p0_closure/`](reproduction/timing/phase5_unified/step5_p0_closure/) and [`step6_iccad_closure/`](reproduction/timing/phase5_unified/step6_iccad_closure/)).

### External Upstream Dependency (CLDRoute, Not Vendored)

Only two upstream CLDRoute components are referenced at runtime if you regenerate features/maps from scratch:
1. **Congestion `MultiScaleConditioner`** (`src/ldm_control/models.py`): called by `routing_context.py`, `run_step2_supervised_cond.py`, and `run_step3_p0_4_n28_island.py`.
2. **Congestion VAE & DDIM sampler (optional)** (`src/n14/cong_vae`, `src/n14/ldm_control/latent_sampler.py`, `src/cong_vae`, `src/ldm_control`): called only by `export_maps.py`, `phase4_risk_map.py`, and `verify_context.py`.

If you reuse our released feature caches and weights directly, no upstream source clone is required. To run online extraction or Step 6 scripts from scratch:

```bash
git clone https://github.com/kiranthorat3/CLDRoute.git /path/to/CLDRoute
git -C /path/to/CLDRoute checkout 383281f9f7eca0f037d511a24749dca6cdd74837

ln -s "$(pwd)/src/timing" /path/to/CLDRoute/src/timing
export PYTHONPATH="/path/to/CLDRoute:${PYTHONPATH}"
export DIFFTIMING_ROOT="/path/to/CLDRoute"
export DIFFTIMING_PYTHON="$(which python)"
```

### Released Artifacts & Upstream Datasets (Acknowledgments)

- **DiffTiming checkpoints (this project)**: [`huggingface.co/yongxiao1012/DiffTiming-checkpoints`](https://huggingface.co/yongxiao1012/DiffTiming-checkpoints) (`326/326` deduplicated `.pt` checkpoints, `2.98 GiB`)
- **DiffTiming derived features & splits (this project)**: [`huggingface.co/datasets/yongxiao1012/DiffTiming-dataset`](https://huggingface.co/datasets/yongxiao1012/DiffTiming-dataset) (`20` shards, `39,307` files / `52.457 GiB` + `62` split tables)
- **Upstream CLDRoute (MIT License, not redistributed here)**: [`kiranthorat3/CLDRoute`](https://github.com/kiranthorat3/CLDRoute/tree/383281f9f7eca0f037d511a24749dca6cdd74837) (`383281f9f7eca0f037d511a24749dca6cdd74837`) · [Pretrained Weights](https://huggingface.co/kiranthorat/CLDRoute) · [Raster Dataset](https://huggingface.co/datasets/kiranthorat/CLDRoute-dataset/tree/baf74afb63b8a0e82d378bf859be6ddab0bac596) (`baf74afb63b8a0e82d378bf859be6ddab0bac596`)
- **CircuitNet-N14 Timing (8 designs)**: [`huggingface.co/datasets/CircuitNet/CircuitNet`](https://huggingface.co/datasets/CircuitNet/CircuitNet/tree/df74f33e302f927bf0548dc0d7936ca43b634f2a/CircuitNet-N14/timing_features) (`df74f33e302f927bf0548dc0d7936ca43b634f2a` · [HF-Mirror Timing](https://hf-mirror.com/datasets/CircuitNet/CircuitNet/tree/df74f33e302f927bf0548dc0d7936ca43b634f2a/CircuitNet-N14/timing_features) · [HF-Mirror Graph](https://hf-mirror.com/datasets/CircuitNet/CircuitNet/tree/df74f33e302f927bf0548dc0d7936ca43b634f2a/CircuitNet-N14/graph_features))
- **CircuitNet-N28 Timing**: [`hf-mirror.com/datasets/sylcjl/circuitnet`](https://hf-mirror.com/datasets/sylcjl/circuitnet/tree/181814720a0b91ccfb71b01f2df5780b1dd1cff4) (`181814720a0b91ccfb71b01f2df5780b1dd1cff4`) · [Official Download](https://circuitnet.github.io/intro/download.html)
- **CircuitNet source & docs**: [`circuitnet/CircuitNet`](https://github.com/circuitnet/CircuitNet/tree/41ade1d7e913a418b4495b6b13630b26b0ff7279) (`41ade1d7e913a418b4495b6b13630b26b0ff7279`) · [Timing Features](https://circuitnet.github.io/feature/timing%20features.html) · [Net Delay Tutorial](https://circuitnet.github.io/tutorial/experiment_tutorial.html#Net_Delay)

---

<details>
<summary><b>Chronological Research Archive (Phase 0 → Step 6)</b></summary>

1. **Phase 0 – Phase 3 Fusion & All-N14 (`256` layouts, `CD_c64_proj` / `E_cd_gen`)** — 分尺度 `LayerNorm` 瓶颈融合 `CD_c64_proj` 在 `nvdla-small`（35 布局）达 `6.0230 ± 0.0633 ps` / `R² 0.7609`，在 `test_3fam`（105 布局）达 `8.757 ± 0.151 ps` / `R² 0.7206` / `Top-1% 40.71%`。详见 [`phase3_fusion_report.md`](docs/timing_reports/phase3_fusion_report.md)、[`reproduction/timing/phase3_fusion_ext/`](reproduction/timing/phase3_fusion_ext/)、[`phase3_all_n14_sweep_report.md`](docs/timing_reports/phase3_all_n14_sweep_report.md)、[`reproduction/timing/phase3_all_n14_families/`](reproduction/timing/phase3_all_n14_families/)。
2. **N14 Full-`5,069` Stage 2 (3 seeds `42/43/44`)** — 流式紧凑预处理扩训至全部 `5,069` 去重布局，5/5 族 `Pos R²` 第 1（`openc910-1 0.7975 ± 0.0187`），并定位长训 `all_zero` 尖峰外推风险。详见 [`phase3_full5080_report.md`](docs/timing_reports/phase3_full5080_report.md)、[`reproduction/timing/phase3_full5080/`](reproduction/timing/phase3_full5080/)。
3. **N28 `753` 样本 3 折 LOFO (`DEF-place` vs `post_route`)** — 修复 LEF `OBS` 与 `1.5×` 缩放因子（中位误差 `0.00 um`），证明真实 `DEF-place` 下无未来引脚泄漏仍有 `~68–80%` 增益。详见 [`n28_757_lofo_report.md`](docs/timing_reports/n28_757_lofo_report.md)、[`reproduction/timing/n28_757/`](reproduction/timing/n28_757/)。
4. **Phase 3 Boundary Ablations (4 tracks)** — 去 `GR/eGR` 剥离、Group A 扇出限幅（`max_fanout=324`）、早期 STA `d_place` + `asinh` 残差、`5,069` 长训 `--clamp-fanout/+geom` 修复。详见 [`phase3_boundary_ablation_report.md`](docs/timing_reports/phase3_boundary_ablation_report.md)。
5. **Phase 4 Extensions (§8.1 Endpoint / §8.2 Risk Map / §8.3 Quantile CQR)** — 拓扑 Endpoint WNS/TNS（[`phase4_closure.py`](src/timing/phase4_closure.py)）、`5,253` 张 `256×256` P95 风险图与 `TimingControlNet`（[`phase4_risk_map.py`](src/timing/phase4_risk_map.py)）、分位数不确定性与 Split CQR（[`phase4_uncertainty.py`](src/timing/phase4_uncertainty.py)）。详见 [`phase4_extensions_report.md`](docs/timing_reports/phase4_extensions_report.md)。
6. **Phase 5 Plan B (`Unified-V1` + 外部 SOTA 正交矩阵 + `Path-CQR`)** — 统一异构主干、CircuitNet `80/20`、N28 `753 DEF-place` 与分跳路径级 CQR（[`path_cqr.py`](src/timing/path_cqr.py)）。详见 [`phase5_unified_plan_b_report.md`](docs/timing_reports/phase5_unified_plan_b_report.md)、[`phase5_comparison_and_conclusions.md`](docs/timing_reports/phase5_comparison_and_conclusions.md)、[`reproduction/timing/phase5_unified/aggregated/`](reproduction/timing/phase5_unified/aggregated/)。
7. **DT-GNN (Hybrid Hetero-DAG + `detach()` 双头解耦 + Full-`5,069`)** — `CircuitNet 80/20` 达 `MAE 4.636 ps / Top-1% 59.62%`，N14 All-5 宏均 `5.075 ps / R² 0.8046 / Top-1% 50.03%`。详见 [`unified_v2_comparison_and_conclusions.md`](docs/timing_reports/unified_v2_comparison_and_conclusions.md)、[`reproduction/timing/phase5_unified/aggregated_v2/`](reproduction/timing/phase5_unified/aggregated_v2/)。
8. **Step 5 P0/P1 Multi-Seed Closure (`2026-12-26`)** — 等量 `4,688` 预训练对照、四架构 `Full-5069` 3-seed 全闭环、`P2-1` 嵌套曲线与 N28 双严格 3 折孤岛（`45/45`）。详见 [`step5_p0_closure/`](reproduction/timing/phase5_unified/step5_p0_closure/) 与 [`p0_to_p2_comprehensive_experimental_review.md`](docs/timing_reports/p0_to_p2_comprehensive_experimental_review.md)。
9. **Step 6 ICCAD Closure (`2026-12-28`, 100% Complete)** — `2×2` 空间接口消融、11 通道从零对照、`OpenC910` 物理分桶、多 FO4 端点灵敏度、`draw_r1/r2` 重采样与 `100 ep` 3 上游种子审计。汇总 CSV 见 [`step6_iccad_closure/`](reproduction/timing/phase5_unified/step6_iccad_closure/)，对应运行脚本已全部同步至 `src/timing/run_step6_*.py`。

</details>
