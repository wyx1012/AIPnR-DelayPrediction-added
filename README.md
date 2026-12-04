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

### 已完成成果摘要（Phase 0 – Phase 3B + 融合增强 + N14 全族与 5,069 全量扩训 + N28 753 LOFO）

- **代码实现（[`src/timing/`](src/timing/)）**：
  - 核心流水线：资产配对（`build_manifest.py`）、时序图/跨阶段配对数据集（`dataset.py`、`stages.py`、`layout_cache.py`）、冻结/可微调 N14 & N28 `MultiScaleConditioner` 提取与沿弧 L 形路径双线性采样器（`routing_context.py`，与官方 `ddim_sample` fp32 `max_abs_diff = 0`）、几何与双向图回归模型（`model.py`：Group A `GeometryMLP`、Group B `GraphTimingNet`、Group C `raw_raster`、Group D `conditioner`、带分尺度 `LayerNorm` 瓶颈融合的 `ContextProjector`）。
  - 扩散拥塞导出、全量扩训与 N28 重建脚本：官方 DDIM 拥塞均值/方差图导出器（`export_maps.py`）、Item 1 融合消融（`phase3_fusion_{run,verify,report}.py`）、Item 2 N14 全验证/测试族扩展（`phase3_all_n14_{data,cache,run,verify,report}.py`）、N14 全量 `5,069` 布局校验与流式训练编排（`phase3_full5080_{sources,data,cache,preprocessing,smoke,monitor,verify,stage2_run,stage2_worker}.py`）、N28 LEF+DEF placement 引脚重建与 3 折 LOFO 对比管线（`n28_step1_manifest.py`、`n28_757_{probe_place,prepare,build,lofo_run}.py`）。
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
- **核心结论 3 · N14 全量 `5,069` 布局规模化训练（Stage 2 · 3 种子 `42, 43, 44` · 全 5 族 `184` 布局 · 详见 [`phase3_full5080_report.md`](docs/timing_reports/phase3_full5080_report.md) 与 [`reproduction/timing/phase3_full5080/`](reproduction/timing/phase3_full5080/)）**：
  - 将训练集从 `256`（`~5%`）扩展至全部 `5,069` 个全阶段有效去重布局（`5,080` 审核后剔除 `11` 个上游损坏样本，含 `13` 处一致 filler 替换；单轮流式紧凑预处理仅占峰值 `10.36–11.12 GB` 主机内存，256 集等价 `max_abs_diff = 0.0`），并完成 `B` / `C` / `CD_c64_proj` **全部 3 随机种子（`42, 43, 44`）** 在全 5 个 N14 验证/测试族上的完整评测（`54` 项受监控任务 **`gpu0_violations = 0`**）。
  - **在全部真实非零延时边（`positive_delay`）上 3 种子结果极其稳健且 `CD_c64_proj` 5/5 族 R² 全部排名第 1**：3 种子均值 `Pos R²` 达 `Vortex-small 0.7702` / `Vortex-large 0.8116` / `nvdla-small 0.7921±0.0073` / `nvdla-large 0.7119±0.0091` / **`openc910-1 0.7975±0.0187`**；在大型未见 CPU `openc910-1`（46 布局）上全量整体表现较 `256` 布局大幅跃升（整体 **`MAE 9.824±0.321 ps`** vs `11.396`, **`R² 0.7971±0.0188`** vs `0.7239`, **`Top-1% 41.82%±2.02%`**）。
  - **3 种子分层审计揭示 `all_zero` 边界弧长训外推风险**：在 `~76,035` 步长训及仅以 `Vortex-small`（`AZ MAE <= 0.5 ps`）早停选优的协议下，`B`（seed 42/43）、`C`（seed 43/44）与 `CD_c64_proj`（seed 43/44）均会在部分种子对 `nvdla` 家族的 `0 ns`（`all_zero`）边界弧产生 `120–448 ps` 尖峰，拉低 `overall R²`（即使同权重下 `Pos R²` 稳定高达 `0.68–0.80`），直接指明全量长训需配套 `zero_policy` 门控或极端扇出稳健早停策略。
- **核心结论 4 · N28 `753` 样本 3 折 LOFO 与真实 `DEF-place` vs Post-Route 引脚消融（`18` 组实验 · `98,311,375` 条严格共享有效边 · 详见 [`n28_757_lofo_report.md`](docs/timing_reports/n28_757_lofo_report.md) 与 [`reproduction/timing/n28_757/`](reproduction/timing/n28_757/)）**：
  - 普查公开 CircuitNet-N28 `nodes`/`net_edges` 确认 `-b` 家族公开无真值，对 `-a` 家族全齐 `757` 剔除 4 组损坏文件后保留 **`753`** 布局（`RISCY-a 274` / `RISCY-FPU-a 189` / `zero-riscy-a 290`）；修复 LEF `OBS` 矩形溢出（506 对 macro/pin）及 CircuitNet NDA `1.5×` 缩放因子（官方 `DEF-route` 验证中位 pin 中心误差 **`0.00 um`**），并用真 **`DEF-place`** 重建纯布局阶段引脚坐标（`753/753` 通过 `XY/no-flip` 与 `0` 越界校验，`RUDY_pin` Spearman `0.833–0.858` 高于 `post_route` `0.802–0.841`）。
  - **在严格共享边交集（`83.3%` 边）上 3 折均值证明“增益非路由坐标泄漏”**：在完全无 post-route 引脚泄漏的真 **`DEF-place`** 下，**`CD_c64_proj`（`MAE 4.529 ps / R² 0.7038 / Top-1% 72.82%`）** 在 **3/3** 折稳定优于 `B`（`5.384 / 0.6497 / 68.74%`）与 `C`（`4.969 / 0.6543 / 70.86%`），并且**全面反超使用未来 `post_route` 引脚的基线 `B`（`5.082 / 0.6655`）与 `C`（`4.773 / 0.6740`）**；从 `post_route`（`4.013 / 0.7361 / 73.67%`）切至 `DEF-place` 带来 `+0.515 ps MAE / -0.0324 R²` 几何差，约 68–80% 收益在真实布局阶段即已确立。

### 使用的数据集与固定版本链接

- **CLDRoute 基线代码与划分**：[`kiranthorat3/CLDRoute`](https://github.com/kiranthorat3/CLDRoute/tree/383281f9f7eca0f037d511a24749dca6cdd74837)（commit `383281f9f7eca0f037d511a24749dca6cdd74837`）
- **CLDRoute 预训练模型**：[`huggingface.co/kiranthorat/CLDRoute`](https://huggingface.co/kiranthorat/CLDRoute)（N14 / N28 Congestion ControlNet）
- **CLDRoute 物理栅格特征**：[`huggingface.co/datasets/kiranthorat/CLDRoute-dataset`](https://huggingface.co/datasets/kiranthorat/CLDRoute-dataset/tree/baf74afb63b8a0e82d378bf859be6ddab0bac596)（revision `baf74afb63b8a0e82d378bf859be6ddab0bac596` · [HF-Mirror](https://hf-mirror.com/datasets/kiranthorat/CLDRoute-dataset/tree/baf74afb63b8a0e82d378bf859be6ddab0bac596)）
- **CircuitNet-N14 时序数据（已覆盖全部 8 个设计族：`RISCY` / `RISCY-FPU` / `zero-riscy` / `Vortex-small` / `Vortex-large` / `nvdla-small` / `nvdla-large` / `openc910-1`）**：[`huggingface.co/datasets/CircuitNet/CircuitNet`](https://huggingface.co/datasets/CircuitNet/CircuitNet/tree/df74f33e302f927bf0548dc0d7936ca43b634f2a/CircuitNet-N14/timing_features)（revision `df74f33e302f927bf0548dc0d7936ca43b634f2a` · [HF-Mirror Timing](https://hf-mirror.com/datasets/CircuitNet/CircuitNet/tree/df74f33e302f927bf0548dc0d7936ca43b634f2a/CircuitNet-N14/timing_features) · [HF-Mirror Graph](https://hf-mirror.com/datasets/CircuitNet/CircuitNet/tree/df74f33e302f927bf0548dc0d7936ca43b634f2a/CircuitNet-N14/graph_features)）
- **CircuitNet-N28 时序镜像（Phase 0–2 试配/冒烟）**：[`hf-mirror.com/datasets/sylcjl/circuitnet`](https://hf-mirror.com/datasets/sylcjl/circuitnet/tree/181814720a0b91ccfb71b01f2df5780b1dd1cff4)（revision `181814720a0b91ccfb71b01f2df5780b1dd1cff4`）与 [CircuitNet 官方下载页](https://circuitnet.github.io/intro/download.html)
- **CircuitNet 上游源码与时序文档**：[`circuitnet/CircuitNet`](https://github.com/circuitnet/CircuitNet/tree/41ade1d7e913a418b4495b6b13630b26b0ff7279)（commit `41ade1d7e913a418b4495b6b13630b26b0ff7279`）· [Timing Features](https://circuitnet.github.io/feature/timing%20features.html) · [Net Delay Tutorial](https://circuitnet.github.io/tutorial/experiment_tutorial.html#Net_Delay)

### 仍未完成与后续扩展记录（详细展开见 [`docs/DELAY_PREDICTION_PROGRESS_AND_ROADMAP.md`](docs/DELAY_PREDICTION_PROGRESS_AND_ROADMAP.md)）

- **首版“边级延时预测”内已完成补强 vs 仍留边界限制的环节**：
  - ✅ **已补完**：（1）融合增强对照与 **Group E**（`CD_c64_proj` / `E_cd_gen`）；（2）N14 全部未见测试/验证族评测（`184` 布局）；（3）**N14 全量 `5,069` 去重训练布局扩训（3 随机种子 `42, 43, 44` 全量完成）**；（4）**N28 `753` 样本 3 折 LOFO 与真实 `DEF-place` vs `post_route` 引脚几何对比**（彻底排除 post-route 引脚泄漏质疑）。
  - ⏳ **仍留边界限制（1 项）**：
    1. 剥离 `input.npy` 内 `GR_util`/`eGR_overflow` 通道、**STA/早期 RC 残差基线**及 `5,069` 长训下 `all_zero` 边界弧稳定门控（外加 Group A 极端扇出外推限幅）尚未实施。
- **方案后续扩展阶段 Phase 4 & §8（3 项，尚未开始）**：
  1. **Endpoint Setup Slack / WNS / TNS 预测与实际 EDA Timing Closure 闭环**（需补齐 cell arcs、Liberty、SDC 与 OpenSTA/布线联动）；
  2. **将 Delay / 时序风险转化为 CLDRoute 第三类 `256×256` 二维生成地图**（新增 `task=timing` 专用 VAE 与扩散分支）；
  3. **延时不确定性估计**（基于 pinball loss 的 P10/P50/P90 分位数预测头及路径置信区间传播）。
