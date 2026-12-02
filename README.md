<div align="center">

# CLDRoute + Delay Prediction Extension

### Conditional Latent Diffusion & Edge-Level Net Delay Prediction in Physical Design

[![Upstream CLDRoute](https://img.shields.io/badge/Upstream-kiranthorat3%2FCLDRoute%40383281f-blue?style=for-the-badge)](https://github.com/kiranthorat3/CLDRoute/tree/383281f9f7eca0f037d511a24749dca6cdd74837)
[![ICCAD 2026](https://img.shields.io/badge/ICCAD-2026-blue?style=for-the-badge)](https://iccad.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge)](LICENSE)
[![HuggingFace Models](https://img.shields.io/badge/🤗_Models-CLDRoute-orange?style=for-the-badge)](https://huggingface.co/kiranthorat/CLDRoute)
[![HuggingFace Dataset](https://img.shields.io/badge/🤗_Dataset-CLDRoute--dataset-orange?style=for-the-badge)](https://huggingface.co/datasets/kiranthorat/CLDRoute-dataset)

</div>

---

## Delay Prediction Extension (Edge-Level Driver → Sink Net Delay)

> **进度说明与完整路线图**：详见 [`docs/DELAY_PREDICTION_PROGRESS_AND_ROADMAP.md`](docs/DELAY_PREDICTION_PROGRESS_AND_ROADMAP.md)、[`docs/CLDRoute_延时预测扩展实施方案.md`](docs/CLDRoute_延时预测扩展实施方案.md) 与各阶段验证报告 [`docs/timing_reports/`](docs/timing_reports/)。

本仓库在 [`kiranthorat3/CLDRoute`](https://github.com/kiranthorat3/CLDRoute/tree/383281f9f7eca0f037d511a24749dca6cdd74837) 的基础上新增了独立的时序延时预测模块 [`src/timing/`](src/timing/)，实现了从 **布局特征读取 → 双向 Pin 时序图构建 → 空间特征（原始物理栅格 / 冻结 CLDRoute Congestion `MultiScaleConditioner` 多尺度残差 `c64/c32/c16`）沿弧与 L 形路径双线性采样池化 → 4 路 SDF `driver → sink` 互连延时回归（`early-rise`, `late-rise`, `early-fall`, `late-fall`）** 的完整流水线，并系统检验了引入 CLDRoute 空间上下文对未见设计族泛化的实际价值。

### 已完成成果摘要（Phase 0 – Phase 3B）

- **代码实现（[`src/timing/`](src/timing/)）**：完成资产配对（`build_manifest.py`）、时序图/跨阶段配对数据集（`dataset.py`、`stages.py`、`layout_cache.py`）、冻结 N14/N28 `MultiScaleConditioner` 提取与沿弧 L 形路径采样器（`routing_context.py`，与官方 `ddim_sample` fp32 `max_abs_diff = 0`）、几何与双向图回归模型（`model.py`：Group A `GeometryMLP`、Group B `GraphTimingNet`、Group C `raw_raster`、Group D `conditioner`）、确定性训练/评估与 `.npz` 导出重算校验工具（`train.py`、`evaluate.py` 等）。
- **三设计族、三随机种子跨设计正式基准（CircuitNet-N14 · `seeds = 17, 42, 2026`）**：
  - 划分：训练集 **`256`** 组（`86 zero-riscy` + `85 RISCY` + `85 RISCY-FPU`，`34,217,060` 条 `route` 弧），验证集 **`48`** 组 `Vortex-small`，测试集 **`35`** 组未见设计 `nvdla-small`（`26,507,035` 条弧 / `106,028,140` 个有效标量；另做全部 **`58`** 布局 filler 敏感性检验）。
  - 主口径 `route → route` 结论（详见 [`phase3b_multifamily_report.md`](docs/timing_reports/phase3b_multifamily_report.md) 与 [`reproduction/timing/phase3_multifamily/metrics_3seed.csv`](reproduction/timing/phase3_multifamily/metrics_3seed.csv)）：
    - **空间特征明确有效**：融入 11 通道物理栅格的 **Group C (`raw_raster`)** 在回归精度上全面最优（MAE **`6.1403 ± 0.2194 ps`** vs 纯图 **B** `6.3324 ± 0.0835 ps`，R² **`0.7418`** vs `0.7215`，Top-1% 召回 `45.95%` vs `42.15%`）；
    - **空间对齐真实起效**：`D_all`（冻结 `c64/c32/c16`）相比空间打乱对照 `D_shuffled` 在 **35/35** 测试布局上 MAE 更低（`-0.1067 ps`），Top-1% 召回在 **29/35** 布局更高（`+2.34%`）；
    - **冻结拥塞残差与原栅格对比**：直接拼接高维冻结全尺度特征 `D_all`（MAE `6.4344 ps`）未胜过原栅格 `C`，但紧凑单尺度 **`D_c64` 取得全组最高的 Top-1% 高延时弧召回率（`47.34% ± 2.19%`）**。
  - 补充跨阶段口径 `place → route`（`97,137,364` 个对齐标量）：`D_all` Top-1% 召回持续高于 B（`41.53% ± 0.14%` vs `40.08% ± 0.35%`），MAE 为 `6.3671 ps` vs `6.3417 ps`。

### 使用的数据集与固定版本链接

- **CLDRoute 基线代码与划分**：[`kiranthorat3/CLDRoute`](https://github.com/kiranthorat3/CLDRoute/tree/383281f9f7eca0f037d511a24749dca6cdd74837)（commit `383281f9f7eca0f037d511a24749dca6cdd74837`）
- **CLDRoute 预训练模型**：[`huggingface.co/kiranthorat/CLDRoute`](https://huggingface.co/kiranthorat/CLDRoute)（N14 / N28 Congestion ControlNet）
- **CLDRoute 物理栅格特征**：[`huggingface.co/datasets/kiranthorat/CLDRoute-dataset`](https://huggingface.co/datasets/kiranthorat/CLDRoute-dataset/tree/baf74afb63b8a0e82d378bf859be6ddab0bac596)（revision `baf74afb63b8a0e82d378bf859be6ddab0bac596` · [HF-Mirror](https://hf-mirror.com/datasets/kiranthorat/CLDRoute-dataset/tree/baf74afb63b8a0e82d378bf859be6ddab0bac596)）
- **CircuitNet-N14 时序数据（主实验 `RISCY` / `RISCY-FPU` / `zero-riscy` / `Vortex-small` / `nvdla-small`）**：[`huggingface.co/datasets/CircuitNet/CircuitNet`](https://huggingface.co/datasets/CircuitNet/CircuitNet/tree/df74f33e302f927bf0548dc0d7936ca43b634f2a/CircuitNet-N14/timing_features)（revision `df74f33e302f927bf0548dc0d7936ca43b634f2a` · [HF-Mirror Timing](https://hf-mirror.com/datasets/CircuitNet/CircuitNet/tree/df74f33e302f927bf0548dc0d7936ca43b634f2a/CircuitNet-N14/timing_features) · [HF-Mirror Graph](https://hf-mirror.com/datasets/CircuitNet/CircuitNet/tree/df74f33e302f927bf0548dc0d7936ca43b634f2a/CircuitNet-N14/graph_features)）
- **CircuitNet-N28 时序镜像（Phase 0–2 试配/冒烟）**：[`hf-mirror.com/datasets/sylcjl/circuitnet`](https://hf-mirror.com/datasets/sylcjl/circuitnet/tree/181814720a0b91ccfb71b01f2df5780b1dd1cff4)（revision `181814720a0b91ccfb71b01f2df5780b1dd1cff4`）与 [CircuitNet 官方下载页](https://circuitnet.github.io/intro/download.html)
- **CircuitNet 上游源码与时序文档**：[`circuitnet/CircuitNet`](https://github.com/circuitnet/CircuitNet/tree/41ade1d7e913a418b4495b6b13630b26b0ff7279)（commit `41ade1d7e913a418b4495b6b13630b26b0ff7279`）· [Timing Features](https://circuitnet.github.io/feature/timing%20features.html) · [Net Delay Tutorial](https://circuitnet.github.io/tutorial/experiment_tutorial.html#Net_Delay)

### 仍未完成与后续扩展记录（详细展开见 [`docs/DELAY_PREDICTION_PROGRESS_AND_ROADMAP.md`](docs/DELAY_PREDICTION_PROGRESS_AND_ROADMAP.md)）

- **首版“边级延时预测”内仍未完成或有边界限制的环节（4 项）**：
  1. 尚未拉取测试 N14 其余大型 held-out 设计族（`Vortex-large`、`nvdla-large`、`openc910-1`）及扩展至全量 5,080 训练组；
  2. N28 正式跨布局训练尚未展开（公开 N28 缺 `-b` val/test `pin_positions` 资产，目前仅 N28 单布局校验）；
  3. 尚未实施可选 **Group E**（DDIM 生成拥塞均值/方差图条件 `export_maps.py`）、严格 **placement-only**（不含 GR/eGR 与共享 `pin_positions` 重训编码器）及 **STA/早期 RC 残差基线**；
  4. 尚未基于 Phase 3B 发现继续优化融合结构（如 `C + D_c64` 联合输入、conditioner 降维投影/轻量化微调，以及 Group A 极端扇出外推抑制）。
- **方案后续扩展阶段 Phase 4 & §8（3 项，尚未开始）**：
  1. **Endpoint Setup Slack / WNS / TNS 预测与实际 EDA Timing Closure 闭环**（需补齐 cell arcs、Liberty、SDC 与 OpenSTA/布线联动）；
  2. **将 Delay / 时序风险转化为 CLDRoute 第三类 `256×256` 二维生成地图**（新增 `task=timing` 专用 VAE 与扩散分支）；
  3. **延时不确定性估计**（基于 pinball loss 的 P10/P50/P90 分位数预测头及路径置信区间传播）。

---

<div align="center">

# CLDRoute (Upstream Base Documentation)

### Conditional Latent Diffusion for Routability Map Generation in Physical Design

[![ICCAD 2026](https://img.shields.io/badge/ICCAD-2026-blue?style=for-the-badge)](https://iccad.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge)](LICENSE)
[![HuggingFace Models](https://img.shields.io/badge/🤗_Models-CLDRoute-orange?style=for-the-badge)](https://huggingface.co/kiranthorat/CLDRoute)
[![HuggingFace Dataset](https://img.shields.io/badge/🤗_Dataset-CLDRoute--dataset-orange?style=for-the-badge)](https://huggingface.co/datasets/kiranthorat/CLDRoute-dataset)

**Accepted at ICCAD 2026**

</div>

---

## Abstract

Accurate routability estimation during physical design is important for reducing costly post-routing iterations. Prior learning-based methods treat this task as deterministic prediction, mapping placement-stage features to a single congestion or DRC outcome. We instead formulate routability estimation as a *conditional generation* problem, where both routing congestion and DRC violations are modeled as spatially structured *routability fields*.

Our framework, **C**onditional **L**atent **D**iffusion for **Route**ability estimation (**CLDRoute**), uses physics-aware conditioning and task-specific latent modeling to handle the different characteristics of congestion and DRC maps. This allows our method to support sample-based inference, producing both a mean prediction and a spatial uncertainty estimate for the same input design.

On CircuitNet 2.0 (N28), CLDRoute achieves for DRC violation generation an SSIM of **0.9678**, MAE of **0.0028**, and TopK@1% of **0.3494**; for congestion generation an SSIM of **0.9031**, MAE of **0.0286**, and NZ-Pearson of **0.3692**. Overall, our framework provides a more practical view of routability at placement by generating both the expected outcome and its uncertainty.

---

## Framework Overview

![CLDRoute Overview](assets/overview.png)

CLDRoute is a two-stage pipeline:

1. **Task-specific VAE** — DRC maps (95% zeros, sparse) and congestion maps (99.8% active, dense) are encoded into separate latent spaces: **12×64×64** for DRC (focal loss γ=20 + hotspot MSE, β=0.05) and **8×64×64** for congestion (L1 + free-bits KL λ=0.5, β=0.005).

2. **Conditional LDM** — A U-Net denoises in latent space over T=1000 cosine DDIM steps. Physics-aware routing control features (demand · supply · geometry) are injected at three spatial scales (64×64, 32×32, 16×16) via multi-scale ControlNet + ZeroConv. **N=8 samples** at inference yield a mean map and a per-pixel uncertainty map.

---

## Results

All metrics averaged over **3 seeds** {1234, 2345, 3456}, **N=8 DDIM samples**, η=0.

### N28 — DRC Violation Map

| Method | MAE ↓ | SSIM ↑ | Pearson ↑ | TopK@1% ↑ | F1@0.1 ↑ | Uncertainty |
|--------|-------:|-------:|----------:|----------:|---------:|------------:|
| Pixel Diffusion (9 ch) | 0.01961 | 0.5927 | 0.2899 | 0.2207 | 0.1537 | 0.7835 |
| LDM (15 ch) | 0.00292 | 0.9647 | 0.5048 | 0.3384 | 0.4025 | 0.5954 |
| **LDM + ControlNet (15 ch)** | **0.00280** | **0.9678** | **0.5248** | **0.3494** | **0.4420** | 0.5735 |

### N28 — Congestion Map

| Method | MAE ↓ | SSIM ↑ | Pearson ↑ | NZ-Pearson ↑ | Spatial Bias | Uncertainty |
|--------|-------:|-------:|----------:|-------------:|-------------:|------------:|
| Pixel Diffusion (3 ch) | 0.02730 | 0.9199 | 0.3077 | 0.3088 | 0.0071 | 0.2411 |
| LDM (10 ch) | 0.02915 | 0.9122 | 0.3313 | 0.3317 | −0.0126 | 0.2123 |
| **LDM + ControlNet (10 ch)** | **0.02859** | **0.9031** | **0.3687** | **0.3692** | **−0.0044** | **0.3592** |

### N14

| Task | Best method | MAE ↓ | SSIM ↑ | TopK@1% ↑ | Pearson ↑ |
|------|-------------|-------:|-------:|----------:|----------:|
| DRC | LDM | 0.00627 | 0.7136 | 0.0125 | 0.0874 (NZ) |
| Congestion | LDM | 0.03416 | 0.7678 | — | 0.0369 |

---

## Pretrained Models & Dataset

| Resource | Link | Size |
|----------|------|-----:|
| All checkpoints (VAE + LDM, N28 + N14) | [🤗 kiranthorat/CLDRoute](https://huggingface.co/kiranthorat/CLDRoute) | ~2.5 GB |
| Physics-aware routing features | [🤗 kiranthorat/CLDRoute-dataset](https://huggingface.co/datasets/kiranthorat/CLDRoute-dataset) | ~152 GB |

```bash
# Download checkpoints
python -c "
from huggingface_hub import snapshot_download
snapshot_download('kiranthorat/CLDRoute', local_dir='./ckpts')
"

# Download dataset
python -c "
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id='kiranthorat/CLDRoute-dataset',
    repo_type='dataset',
    local_dir='./data/features'
)
"
```

**Checkpoint files:**

| File | Description |
|------|-------------|
| `checkpoints/n28/vae_DRC_best_ldm.pt` | N28 DRC VAE (35 MB) |
| `checkpoints/n28/vae_Cong_best_ldm.pt` | N28 Congestion VAE (35 MB) |
| `checkpoints/n28/ldm_DRC_control_best_gen.pt` | N28 LDM+ControlNet DRC (347 MB) |
| `checkpoints/n28/ldm_Cong_control_best_gen.pt` | N28 LDM+ControlNet Congestion (347 MB) |
| `checkpoints/n28/ldm_DRC_unified_best_gen.pt` | N28 LDM DRC — no ControlNet (327 MB) |
| `checkpoints/n28/ldm_Cong_unified_best_gen.pt` | N28 LDM Congestion — no ControlNet (327 MB) |
| `checkpoints/n14/` | N14 equivalents (same naming) |

---

## Reproducing Paper Results

### Setup

```bash
git clone https://github.com/kiranthorat3/CLDRoute.git
cd CLDRoute
pip install -r requirements.txt
# Tested: Python 3.10 · PyTorch 2.1 · CUDA 12.1 · NVIDIA A6000 48 GB
```

---

### Evaluate with pretrained checkpoints

**N28 DRC — Tables 7 & 8** (MAE=0.00280, SSIM=0.9678, TopK@1%=0.3494)

```bash
python src/ldm_control/latent_sampler.py \
    --ckpt      ./ckpts/checkpoints/n28/ldm_DRC_control_best_gen.pt \
    --vae_dir   ./ckpts/checkpoints/n28/vae_DRC_best_ldm.pt \
    --split     test  --steps 200  --eta 0.0  --cfg_scale 1.5 \
    --N 8  --seeds 1234 2345 3456  --out_dir ./results/drc_n28
```

**N28 Congestion — Tables 9 & 10** (MAE=0.02859, SSIM=0.9031, NZ-Pearson=0.3692)

```bash
python src/ldm_control/latent_sampler.py \
    --ckpt      ./ckpts/checkpoints/n28/ldm_Cong_control_best_gen.pt \
    --vae_dir   ./ckpts/checkpoints/n28/vae_Cong_best_ldm.pt \
    --split     test  --steps 100  --eta 0.0  --cfg_scale 0.0 \
    --N 8  --seeds 1234 2345 3456  --out_dir ./results/cong_n28
```

**N14 DRC — Table 11** (MAE=0.00627, SSIM=0.7136)

```bash
python src/n14/ldm_unified/latent_sampler.py \
    --ckpt      ./ckpts/checkpoints/n14/ldm_DRC_unified_best_gen.pt \
    --vae_dir   ./ckpts/checkpoints/n14/vae_DRC_best_ldm.pt \
    --split     test  --steps 200  --eta 0.0 \
    --N 8  --seeds 1234 2345 3456  --out_dir ./results/drc_n14
```

**N14 Congestion — Table 12** (MAE=0.03416, SSIM=0.7678)

```bash
python src/n14/ldm_unified/latent_sampler.py \
    --ckpt      ./ckpts/checkpoints/n14/ldm_Cong_unified_best_gen.pt \
    --vae_dir   ./ckpts/checkpoints/n14/vae_Cong_best_ldm.pt \
    --split     test  --steps 100  --eta 0.0 \
    --N 8  --seeds 1234 2345 3456  --out_dir ./results/cong_n14
```

---

### Train from scratch

> **Before LDM training:** set `_EXPANDED_ROOT` in `src/ldm_control/latent_config.py` (and `src/ldm_unified/latent_config.py`) to your local data path.

**Step 1 — Train DRC VAE** (~6 h, one A6000)

```bash
bash scripts/train/train_drc_vae_n28.sh \
    /path/to/CircuitNet-N28/training_set_expanded \
    ./runs/vae_DRC_N28
# Explicit: latent_ch=12, beta=0.05, free_bits=0.5, focal_gamma=20, epochs=150, bs=32, lr=1e-3
# Checkpoint: ./runs/vae_DRC_N28/best_ldm.pt
```

**Step 2 — Train Congestion VAE** (~6 h, one A6000)

```bash
bash scripts/train/train_cong_vae_n28.sh \
    /path/to/CircuitNet-N28/training_set_expanded \
    ./runs/vae_Cong_N28
# Explicit: latent_ch=8, beta=0.005, free_bits=0.5, epochs=150, bs=32, lr=1e-3
# Checkpoint: ./runs/vae_Cong_N28/best_ldm.pt
```

**Step 3 — Train LDM + ControlNet, DRC** (~10 h, one A6000)

```bash
bash scripts/train/train_ldm_drc_n28_control.sh \
    ./runs/vae_DRC_N28 \
    ./runs/ldm_DRC_N28_control
# Explicit: epochs=200, bs=16, lr=1e-4, cfg_drop=0.1, T=1000 cosine, v-pred, min-SNR γ=5
# Checkpoint: ./runs/ldm_DRC_N28_control/best_gen.pt
```

**Step 4 — Train LDM + ControlNet, Congestion** (~10 h, one A6000)

```bash
bash scripts/train/train_ldm_cong_n28_control.sh \
    ./runs/vae_Cong_N28 \
    ./runs/ldm_Cong_N28_control
# Checkpoint: ./runs/ldm_Cong_N28_control/best_gen.pt
```

N14 counterparts follow the same steps — see `scripts/train/train_*_n14_*.sh`.

---

## Repository Layout

```
CLDRoute/
├── src/
│   ├── drc_vae/            # N28 DRC VAE (vae_train.py, vae_model.py, ...)
│   ├── cong_vae/           # N28 Congestion VAE
│   ├── ldm_control/        # N28 LDM + ControlNet (latent_trainer.py, latent_sampler.py, ...)
│   ├── ldm_unified/        # N28 LDM without ControlNet
│   ├── baseline/           # Pixel-space diffusion baseline
│   ├── n14/                # N14 counterparts (same structure)
│   └── timing/             # Edge-level delay prediction extension (Phase 1-3B)
├── docs/
│   ├── DELAY_PREDICTION_PROGRESS_AND_ROADMAP.md
│   ├── CLDRoute_延时预测扩展实施方案.md
│   └── timing_reports/     # Phase 0-3B verified engineering reports
├── reproduction/timing/
│   └── phase3_multifamily/ # Machine-readable 3-seed metrics, manifests & audits
├── scripts/
│   ├── train/              # 12 training shell scripts
│   └── eval/               # 8 evaluation shell scripts
├── data/splits/            # Train / val / test CSV splits (N28 and N14)
└── assets/                 # Paper figures (PDF)
```

---

## Citation

```bibtex
@inproceedings{cldroute2026,
  title     = {{CLDRoute}: Conditional Latent Diffusion for Routability Map
               Generation in Physical Design},
  booktitle = {Proceedings of the IEEE/ACM International Conference on
               Computer-Aided Design (ICCAD)},
  year      = {2026}
}
```

---

## Acknowledgements

We use the [CircuitNet 2.0](https://circuitnet.github.io/) dataset.
Diffusion backbone inspired by [LDM](https://github.com/CompVis/latent-diffusion) and [ControlNet](https://github.com/lllyasviel/ControlNet).
