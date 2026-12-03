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

### 已完成成果摘要（Phase 0 – Phase 3B + 融合增强对照 + N14 全验证/测试族扩展）

- **代码实现（[`src/timing/`](src/timing/)）**：
  - 核心流水线：资产配对（`build_manifest.py`）、时序图/跨阶段配对数据集（`dataset.py`、`stages.py`、`layout_cache.py`）、冻结/可微调 N14 & N28 `MultiScaleConditioner` 提取与沿弧 L 形路径双线性采样器（`routing_context.py`，与官方 `ddim_sample` fp32 `max_abs_diff = 0`）、几何与双向图回归模型（`model.py`：Group A `GeometryMLP`、Group B `GraphTimingNet`、Group C `raw_raster`、Group D `conditioner`、带分尺度 `LayerNorm` 瓶颈融合的 `ContextProjector`）。
  - 扩散拥塞导出与可扩展评测：官方 DDIM 拥塞均值/方差图导出器（`export_maps.py`，`steps=100, eta=0.0, cfg_scale=0.0, z_clip=3.0, N=8, seed=1234`，fp32 与官方采样器 `max_abs_diff = 0`）、Item 1 融合消融编排与校验（`phase3_fusion_{run,verify,report}.py`）以及 Item 2 N14 全验证/测试族数据组装、缓存、8 进程并行 `.npz` 重算校验与配对 Bootstrap 报告（`phase3_all_n14_{data,cache,run,verify,report}.py`）。
- **核心结论 1 · 融合增强与生成拥塞对照（Item 1 · `35` 组未见 `nvdla-small` · `route → route` · 3 种子 `17, 42, 2026`）**：
  - 分尺度 `LayerNorm` + 瓶颈投影 **`CD_c64_proj`**（`raw + c64 → 64-d`，`135,324` 参数）全面打破了 Phase 3B 直接拼接高维冻结特征的瓶颈：MAE 从 `B` 的 `6.3324 ps` / `C` 的 `6.1403 ps` / `D_c64` 的 `6.4563 ps` 降至 **`6.0230 ± 0.0633 ps`**，R² 升至 **`0.7609 ± 0.0098`**，在 **35/35** 布局胜过 `B`/`D_c64`/`D_all`/`CD_c64`，**34/35** 布局胜过纯原始栅格 `C`（`ΔMAE = -0.1173 ps`, 95% CI `[-0.1325, -0.1020]`）。
  - 可微调 conditioner 分支 **`CD_c64_ft`**（训练均值 `626.8s` vs `CD_c64_proj` `274.9s`）MAE 为 `6.0542 ps`（仅 `10/35` 布局胜过 `CD_c64_proj`），收益不及冻结投影。
  - 引入 DDIM 生成拥塞均值/方差图的 **`E_cd_gen`**（`137,676` 参数）在 `nvdla-small` 上取得最高的 Top-1% 召回 **`47.86% ± 1.94%`**（`32/35` 布局高于 `CD_c64_proj`，长线 Top-1% `24.23%`、高扇出 `33.80%`），而整体 MAE `6.0940 ps` 略逊于 `CD_c64_proj`。
  - 空间错位检验（Seed 42）：`CD_c64_proj` 与 `E_cd_gen` 在 **35/35** 布局上 MAE 显著优于空间平移对照（`-0.2629 ps` / `-0.3512 ps`）。（详见 [`phase3_fusion_report.md`](docs/timing_reports/phase3_fusion_report.md) 与 [`reproduction/timing/phase3_fusion_ext/`](reproduction/timing/phase3_fusion_ext/)）
- **核心结论 2 · N14 全部未见测试族与双验证族评测（Item 2 · `79` 验证 + `105` 未见测试布局 · **9.45 亿**测试延时标量）**：
  - 补全拉取并校验 `Vortex-large.tar.gz`、`nvdla-large-part-aa/ab` 与 `openc910-1.tar.gz`（合计 `68.83 GB`），将测试集由单一 `nvdla-small` 扩展为 **N14 全部 3 个未见测试族 `105` 组去重布局**（`35 nvdla-small` + `24 nvdla-large` + `46 openc910-1`，共 `236,184,443` 条弧 / `944,737,772` 个有效标量）与 **2 个验证族 `79` 组布局**（`48 Vortex-small` + `31 Vortex-large`，`79,421,260` 条弧）。全部 `101` 组新增布局坐标系检验 `XY/no-flip` `101/101` 全胜（`0` 越界），`90` 组 3 种子测试 `.npz` 独立重算最大偏差 `1.48e-12`。
  - **在更大、更难的跨架构设计上，CLDRoute 空间融合优势成倍放大**（详见 [`phase3_all_n14_sweep_report.md`](docs/timing_reports/phase3_all_n14_sweep_report.md) 与 [`reproduction/timing/phase3_all_n14_families/`](reproduction/timing/phase3_all_n14_families/)）：
    - **`test_3fam` 汇总（`105` 布局 · Micro 平均）**：`B`（纯图）MAE `10.039 ps` / R² `0.6095` / Top-1% `21.19%` → `C`（原栅格）MAE `9.238 ps` / R² `0.6759` / Top-1% `33.23%` → **`CD_c64_proj` MAE `8.757 ± 0.151 ps` / R² `0.7206 ± 0.0095` / Top-1% `40.71% ± 4.81%`**（对 `B`、`D_c64`、`D_all` **105/105** 全胜；对 `C` MAE **104/105** 胜、RMSE/R² **105/105** 全胜、Top-1% **81/105** 胜）。
    - **`nvdla-large`（24 组，单图峰值 458 万弧）**：纯图 `B` Top-1% 召回跌至 `21.83%`（长线仅 `2.17%`），`C` 升至 `32.25%`，**`CD_c64_proj` 全面最优（MAE `6.911 ps` / R² `0.6880` / Top-1% `39.47%` / 长线 Top-1% `10.70%`），在所有指标上 `24/24` 布局全胜 `B`、`C`、`D_c64`、`D_all` 与 `E_cd_gen`**。
    - **`openc910-1`（46 组，大型 RISC-V 乱序核）**：纯图 `B` MAE `13.384 ps` / Top-1% 仅 `15.09%`，`C` 提升至 `12.055 ps` / `30.96%`，**`CD_c64_proj` 进一步降至 MAE `11.396 ps` / R² `0.7239` / Top-1% `40.79%`（相对 `B` 召回提升 +25.71 个百分点，MAE 下降 1.99 ps），在所有核心指标上 `46/46` 布局全胜 `B`/`C`/`D_c64`/`D_all`**。
    - **`E_cd_gen` 跨家族表现分化**：在校验集 `val_2fam`（`Vortex`）与 `nvdla-small` 上表现积极，但在大型跨架构设计 `nvdla-large`（`0/24` 胜 `CD_c64_proj`）与 `openc910-1`（`0/46` MAE 胜、`5/46` Top-1% 胜）上稳定弱于 `CD_c64_proj`，表明在跨架构泛化中直接融合理性物理特征与冻结多尺度拥塞表示（`CD_c64_proj`）显著比附加生成式 DDIM 拥塞图更稳健。

### 使用的数据集与固定版本链接

- **CLDRoute 基线代码与划分**：[`kiranthorat3/CLDRoute`](https://github.com/kiranthorat3/CLDRoute/tree/383281f9f7eca0f037d511a24749dca6cdd74837)（commit `383281f9f7eca0f037d511a24749dca6cdd74837`）
- **CLDRoute 预训练模型**：[`huggingface.co/kiranthorat/CLDRoute`](https://huggingface.co/kiranthorat/CLDRoute)（N14 / N28 Congestion ControlNet）
- **CLDRoute 物理栅格特征**：[`huggingface.co/datasets/kiranthorat/CLDRoute-dataset`](https://huggingface.co/datasets/kiranthorat/CLDRoute-dataset/tree/baf74afb63b8a0e82d378bf859be6ddab0bac596)（revision `baf74afb63b8a0e82d378bf859be6ddab0bac596` · [HF-Mirror](https://hf-mirror.com/datasets/kiranthorat/CLDRoute-dataset/tree/baf74afb63b8a0e82d378bf859be6ddab0bac596)）
- **CircuitNet-N14 时序数据（已覆盖全部 8 个设计族：`RISCY` / `RISCY-FPU` / `zero-riscy` / `Vortex-small` / `Vortex-large` / `nvdla-small` / `nvdla-large` / `openc910-1`）**：[`huggingface.co/datasets/CircuitNet/CircuitNet`](https://huggingface.co/datasets/CircuitNet/CircuitNet/tree/df74f33e302f927bf0548dc0d7936ca43b634f2a/CircuitNet-N14/timing_features)（revision `df74f33e302f927bf0548dc0d7936ca43b634f2a` · [HF-Mirror Timing](https://hf-mirror.com/datasets/CircuitNet/CircuitNet/tree/df74f33e302f927bf0548dc0d7936ca43b634f2a/CircuitNet-N14/timing_features) · [HF-Mirror Graph](https://hf-mirror.com/datasets/CircuitNet/CircuitNet/tree/df74f33e302f927bf0548dc0d7936ca43b634f2a/CircuitNet-N14/graph_features)）
- **CircuitNet-N28 时序镜像（Phase 0–2 试配/冒烟）**：[`hf-mirror.com/datasets/sylcjl/circuitnet`](https://hf-mirror.com/datasets/sylcjl/circuitnet/tree/181814720a0b91ccfb71b01f2df5780b1dd1cff4)（revision `181814720a0b91ccfb71b01f2df5780b1dd1cff4`）与 [CircuitNet 官方下载页](https://circuitnet.github.io/intro/download.html)
- **CircuitNet 上游源码与时序文档**：[`circuitnet/CircuitNet`](https://github.com/circuitnet/CircuitNet/tree/41ade1d7e913a418b4495b6b13630b26b0ff7279)（commit `41ade1d7e913a418b4495b6b13630b26b0ff7279`）· [Timing Features](https://circuitnet.github.io/feature/timing%20features.html) · [Net Delay Tutorial](https://circuitnet.github.io/tutorial/experiment_tutorial.html#Net_Delay)

### 仍未完成与后续扩展记录（详细展开见 [`docs/DELAY_PREDICTION_PROGRESS_AND_ROADMAP.md`](docs/DELAY_PREDICTION_PROGRESS_AND_ROADMAP.md)）

- **首版“边级延时预测”内已完成补强 vs 仍留边界限制的环节**：
  - ✅ **已补完**：（1）融合增强对照（`D_c64_proj` / `CD_c64` / `CD_c64_proj` / `CD_c64_ft`）与 **Group E**（DDIM 采样生成拥塞图 `E_cd_gen`）；（2）N14 全部未见测试/验证族（`Vortex-large`、`nvdla-large`、`openc910-1` 共 `184` 组评估布局）全面评测。
  - ⏳ **仍留边界限制（3 项）**：
    1. 训练集仍为从三族 `5,080` 个去重布局中分层抽取的 `256` 组（`~5%`），尚未全量扩训验证上限；
    2. N28 正式跨布局训练尚未展开（公开 N28 缺 `-b` val/test `pin_positions` 资产，目前仅 N28 单布局校验）；
    3. 严格 **placement-only**（剥离 `GR_util`/`eGR_overflow` 并使用纯 placement pin 坐标重训）与 **STA/早期 RC 残差基线**（外加 Group A 极端扇出外推限幅）尚未实施。
- **方案后续扩展阶段 Phase 4 & §8（3 项，尚未开始）**：
  1. **Endpoint Setup Slack / WNS / TNS 预测与实际 EDA Timing Closure 闭环**（需补齐 cell arcs、Liberty、SDC 与 OpenSTA/布线联动）；
  2. **将 Delay / 时序风险转化为 CLDRoute 第三类 `256×256` 二维生成地图**（新增 `task=timing` 专用 VAE 与扩散分支）；
  3. **延时不确定性估计**（基于 pinball loss 的 P10/P50/P90 分位数预测头及路径置信区间传播）。
