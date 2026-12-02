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
