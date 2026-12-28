<div align="center">

# DiffTiming (AIPnR-DelayPrediction)

### Physics-Aware Diffusion-Conditioned Edge-Level Net Delay Prediction in Physical Design

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge)](LICENSE)
[![HuggingFace Checkpoints](https://img.shields.io/badge/🤗_Checkpoints-DiffTiming--checkpoints-orange?style=for-the-badge)](https://huggingface.co/yongxiao1012/DiffTiming-checkpoints)
[![HuggingFace Dataset](https://img.shields.io/badge/🤗_Dataset-DiffTiming--dataset-orange?style=for-the-badge)](https://huggingface.co/datasets/yongxiao1012/DiffTiming-dataset)

</div>

---

## Overview (Edge-Level Driver → Sink Net Delay Prediction)

> **进度说明与完整路线图**：详见 [`docs/DELAY_PREDICTION_PROGRESS_AND_ROADMAP.md`](docs/DELAY_PREDICTION_PROGRESS_AND_ROADMAP.md)、[`docs/CLDRoute_延时预测扩展实施方案.md`](docs/CLDRoute_延时预测扩展实施方案.md) 与各阶段验证报告 [`docs/timing_reports/`](docs/timing_reports/)。
>
> **Phase 5 Plan B 核心对比与结论总览（多格式直接查阅）**：[`Markdown 版`](docs/timing_reports/phase5_comparison_and_conclusions.md) · [`HTML 排版版`](docs/timing_reports/phase5_comparison_and_conclusions.html) · [`PDF 打印版`](docs/timing_reports/phase5_comparison_and_conclusions.pdf) · [`PPT 汇报版`](docs/timing_reports/CLDRoute_Phase5_汇报.pptx)
>
> **Unified-V2（混合异构 DAG + 双头梯度解耦 + Full-5069）最新全量结果**：[`Markdown 版`](docs/timing_reports/unified_v2_comparison_and_conclusions.md) · [`HTML 排版版`](docs/timing_reports/unified_v2_comparison_and_conclusions.html) · [`PDF 打印版`](docs/timing_reports/unified_v2_comparison_and_conclusions.pdf) · [`全量汇总 CSV/JSON`](reproduction/timing/phase5_unified/aggregated_v2/)
>
> **DiffTiming 全阶段总览与 `P0–P2` 综合闭环（`Phase 0 → Unified-V2 → P0-1~5 · P1-1~4 · P2-1`）**：[`全阶段实验与 P0–P2 综合评估报告`](docs/timing_reports/p0_to_p2_comprehensive_experimental_review.md) · [`证据核查与路线图 (.md)`](docs/timing_reports/difftiming_evidence_audit_and_roadmap.md) · [`交互式审查网页 (.html)`](docs/timing_reports/difftiming_evidence_audit_and_roadmap.html) · [`21 页汇报 PPT`](docs/timing_reports/CLDRoute_Phase5_汇报.pptx) · [`21 页逐页详解 (.html)`](docs/timing_reports/CLDRoute_Phase5_V2_PPT每页详细讲解.html) · [`各专项分报告`](docs/timing_reports/)

本仓库仅收录自研的边级时序延时预测代码 [`src/timing/`](src/timing/)、实验报告 [`docs/`](docs/) 与汇总指标 [`reproduction/timing/`](reproduction/timing/)，实现了从 **布局特征读取 → 双向 Pin 时序图构建 → 空间特征（原始物理栅格 / 外部 CLDRoute Congestion `MultiScaleConditioner` 多尺度残差 `c64/c32/c16`）沿弧与 L 形路径双线性采样池化 → 4 路 SDF `driver → sink` 互连延时回归（`early-rise`, `late-rise`, `early-fall`, `late-fall`）** 的完整流水线，并系统检验了引入扩散可布线性空间上下文对未见设计族泛化的实际价值。

> **模型权重与衍生特征仓库**：预训练及下游去重权重已发布至 [`yongxiao1012/DiffTiming-checkpoints`](https://huggingface.co/yongxiao1012/DiffTiming-checkpoints)；条件特征缓存、关键路径缓存、N28 Island 拥塞子集与划分表已发布至 [`yongxiao1012/DiffTiming-dataset`](https://huggingface.co/datasets/yongxiao1012/DiffTiming-dataset)。

### 已完成成果摘要（Phase 0 – Phase 5 Plan B · 统一强主模型 & 外部 SOTA 正交基准）

- **代码实现（[`src/timing/`](src/timing/)）**：
  - 核心流水线：资产配对（`build_manifest.py`）、时序图/跨阶段配对数据集（`dataset.py`、`stages.py`、`layout_cache.py`）、冻结/可微调 N14 & N28 `MultiScaleConditioner` 提取与沿弧 L 形路径双线性采样器（`routing_context.py`，与官方 `ddim_sample` fp32 `max_abs_diff = 0`）、几何与双向图回归模型（`model.py`：Group A `GeometryMLP`、Group B `GraphTimingNet`、Group C `raw_raster`、Group D `conditioner`、带分尺度 `LayerNorm` 瓶颈融合的 `ContextProjector`）。
  - 扩散拥塞导出、全量扩训与 N28 重建脚本：官方 DDIM 拥塞均值/方差图导出器（`export_maps.py`）、Item 1 融合消融（`phase3_fusion_{run,verify,report}.py`）、Item 2 N14 全验证/测试族扩展（`phase3_all_n14_{data,cache,run,verify,report}.py`）、N14 全量 `5,069` 布局校验与流式训练编排（`phase3_full5080_{sources,data,cache,preprocessing,smoke,monitor,verify,stage2_run,stage2_worker}.py`）、N28 LEF+DEF placement 引脚重建与 3 折 LOFO 对比管线（`n28_step1_manifest.py`、`n28_757_{probe_place,prepare,build,lofo_run}.py`）。
  - Phase 3 边界消融、Phase 4 二期扩展与 Phase 5 / Unified-V2 架构：边界消融引擎与模型（`ablation_models.py`、`ablation_engine.py`）、§8.1/§8.2/§8.3 二期模块（`phase4_closure.py`、`phase4_risk_map.py`、`phase4_uncertainty.py`）、V1 异构 20 波主干与 **Unified-V2 混合异构主干（`[mean, max, log1p_sum, attn]` + 门控 Virtual Global Node，`hetero_dag_model.py`）**、`UnifiedV2TimingModel`（NNLS `Elmore` `gate_src_port` 残差 + 9 点交叉注意力 + **`detach()` 双头梯度解耦 `[p50_head, interval_head]`**，`unified_timing.py`）、外部文献 SOTA 正交适配器（`CircuitNet2GNN` / `TimingGCN` / `PreRoutGNN`，`external_baselines.py`）、分跳路径级 Split CQR（`path_cqr.py`）、全量缓存准备（`prepare_v2_5069_caches.py`）及汇总器（`aggregate_phase5.py`、`aggregate_v2.py`）。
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
- **核心结论 5 · Phase 3 边界消融（4 条受控轨道 · 详见 [`phase3_boundary_ablation_report.md`](docs/timing_reports/phase3_boundary_ablation_report.md)）**：
  - **去 `GR/eGR` 通道剥离**：在 `N28 753` (`DEF-place`, `98.3M` 共享弧) 上，纯 6 通道放置特征 `C_place_only`（`5.181 ps / 0.6737`）与从头训练的 **`PlaceCNN_c64_proj`（`4.931 ps / 0.6694 / Top-1 71.53%`）** 均超越 `B`（`5.384 / 0.6497`）及全通道 `place/C`；而在大型 N14 族 **`nvdla-large` / `openc910-1`**（`256`-队列 3 种子）上，剥离 `GR/eGR` 会使 `CD_c64_proj` 的 `Top-1%` 由 `39.47% / 40.79%` 降至 `24.69% / 25.35%`（`C_place_only 20.62% / 17.45%`），实证早期全局布线拥塞图在大型 SoC 上的关键贡献。
  - **Group A 扇出外推限幅（`256`-队列 `max_fanout = 324`）**：彻底治愈 `Vortex-large` 崩溃（`MAE 15.669 → 3.467 ps`, `R² -41.19 → 0.6582`, `Top-1 0% → 46.79%`），并将 `nvdla-small/large` `all_zero` 外推误差压低 **`91× / 160×`**。
  - **早期 STA `d_place` + 有符号 `asinh` 残差学习（`place → route`，3 种子）**：`STA_d_place` 在未见族已有 `R² = 0.710–0.831`；引入残差预测 `d_route - d_place` 后，**`CD_c64_proj_residual` 在全 5/5 族 `R² > 0.79`**（`0.7906–0.8090`，`nvdla-large 23/24` 有效、`R² 0.8090`），且全族 `all_zero MAE ≤ 0.256 ps`（零尖峰）。
  - **`5,069` 长训（`~76k` 步）`all_zero` 修复消融**：实证 `--zero-gate` 与 `mask_all_zero` 会失去零延时回归锚点而**恶化** OOD 尖峰（Seed 43 `AZ = 79–157 ps`）；采用 `--clamp-fanout` / `--clamp-geom` 则彻底治愈 `Vortex-large`（3 种子 `R² 0.5370 → 0.8095±0.0051`, `AZ 12.924 → 0.218±0.016 ps`, `Top-1 57.48%`），并将 `nvdla-small/large` 3 种子平均 `AZ` 误差降低 **`3.8× / 4.4×`**（Seed 44 下全 5 族 `R²` 均为正：`0.7861 / 0.8134 / 0.7263 / 0.6367 / 0.7846`）。
- **核心结论 6 · Phase 4 & §8 全部三项二期扩展（N14 全 5 族 · 详见 [`phase4_extensions_report.md`](docs/timing_reports/phase4_extensions_report.md)）**：
  - **§8.1 拓扑 Endpoint WNS/TNS 与 25% 关键路径优化代理**：跨 24 级 `FF/Q → FF/D` 波形传播下，endpoint arrival Spearman 相关系数达 **`0.973–0.988`**；对 `nvdla-large`，纯图 `B` 的 `WNS Gain` 仅 `0.50%`，而 `C / CD_c64_proj` 恢复至 **`9.25% / 8.25%`**，在 `openc910-1` 上 `CD_c64_proj` 取得最高 `WNS Gain`（`11.75%`）与 `TNS Gain`（`32.87%`）。
  - **§8.2 `256×256` P95 时序风险图（全量 `5,253` 布局）**：`TimingVAE` 实现全 5 族 `ρ = 0.875–0.892` 高保真重建（无后验坍塌）；对照试验实证纯 2D 栅格图（`DetRiskUNet ρ = 0.235–0.396`, `TimingControlNet DDIM-50 ρ = 0.099–0.280`）因缺乏网表扇出与驱动拓扑而显著弱于边级图模型。
  - **§8.3 分位数不确定性与 Split CQR + 路径相关性置信区间**：叠加生成拥塞均值/方差图（`[gen_mean, gen_var]`）的 **`CD_quantile_gen`** 在全部 5 族取得 **`79.0%–82.1%`** 校准 80% 边级覆盖率（`Vortex-small 80.0% / Vortex-large 81.6% / nvdla-small 81.0% / nvdla-large 79.0% / openc910-1 82.1%`），且将极端关键边 **`Top-1%` 区间覆盖率** 相对无生成上下文基线拉升至 **`63.5% / 76.1% / 46.5% / 26.2% / 31.3%`**（`nvdla-large +9.7×`、`openc910-1 +78×`），同时在未见大型族明显提升 `P50` 精度（`nvdla-large R² 0.6094→0.6694`，`openc910-1 0.6626→0.7527`）。
- **核心结论 7 · Phase 5 Plan B（统一强主模型、外部 SOTA 正交对照、CircuitNet `80/20` 与 Path-Level Split CQR · 详见 [`phase5_comparison_and_conclusions.md`](docs/timing_reports/phase5_comparison_and_conclusions.md) [ [`.html`](docs/timing_reports/phase5_comparison_and_conclusions.html) / [`.pdf`](docs/timing_reports/phase5_comparison_and_conclusions.pdf) ]、[`phase5_unified_plan_b_report.md`](docs/timing_reports/phase5_unified_plan_b_report.md) 与 [`reproduction/timing/phase5_unified/aggregated/`](reproduction/timing/phase5_unified/aggregated/)）**：
  - **跨未见大芯片（N14 `256` 跨 5 族 · 3 种子 `42, 43, 44`）**：`Unified_HeteroDAG (cond_gen)` 全 5 族零负 R²、`AZ <= 0.28 ps`，未见 `test_3fam` 宏均值达 **`MAE 7.470 ps / R² 0.7677 / Top-1% 45.19%`**（`cond_full s42` 达 **`7.386 ps / 0.7818 / 45.57%`**，其中 `openc910-1 R² 0.8088`、`nvdla-large R² 0.7365 / Top-1% 43.90%`），在大型未见 SoC 的 `R²` 与 `Top-1%` 上明显领先三篇文献基线（原版与 `+cond_gen` 版 `TimingGCN` / `PreRoutGNN` / `CircuitNet2GNN`）。
  - **全部测试床上的“空间上下文正交提分”与胜负边界**：
    - **CircuitNet `80/20`**（`88` 测试布局）：`+cond_gen` 提升 **4/4** 架构（`CircuitNet2GNN R² 0.8115→0.8611 / MAE 6.264→5.381 ps`，`PreRoutGNN R² 0.8731→0.8940 / MAE 4.787→4.433 ps`，`TimingGCN R² 0.8721→0.8959 / MAE 4.755→4.396 ps / log1p R² 0.9747`，`Unified R² 0.8554→0.8732 / MAE 5.635→5.248 ps`）；`Unified+cond_gen` 获全场最高 **`Top-1% 58.92%`**（`rawCov80 79.7%`），而同分布纯点 `MAE/R²` 由 `TimingGCN+cond_gen` 与 `PreRoutGNN+cond_gen` 领先。
    - **N28 `753 DEF-place`** 3 折 LOFO（零布线泄漏）：`+cond_full` 对 **3/3** 架构在全 3 折均一致提分；横向对比上三家 `R²` 与 `Top-1%` 处于同一梯队（`PreRoutGNN 0.7207`, `Unified 0.7163`, `TimingGCN 0.7120`；`Top-1% 72.46%–73.66%`），3 折均值 `MAE` 上 `TimingGCN`（`4.396 ps`）与 `PreRoutGNN`（`4.405 ps`）优于 `Unified`（`4.986 ps`）。
  - **学术新意定位与演进方向**：明确区隔纯网表图线（`TimingGCN` / `PreRoutGNN`）与常规物理栅格 CNN 多模态工作（如 `PRO-TIME` 类思路），确立本工作的核心原创点为**首次将预训练条件潜空间扩散可布线性模型（CLDRoute `c64` + `[gen_mean, gen_var]`）跨任务迁移至边级延时与尾部风险预测**，并通过分尺度 `LayerNorm` 瓶颈融合（破解特征淹没、稳定胜过纯栅格 `C`）、9 点 Net-BBox Steiner 坐标采样、`SpatialCrossAttnFusion` 交叉注意力与 `cond_nogr_mask` 去泄漏表征实现模型无关通用正交增益；未来可采用“全局点回归骨干 + 梯度隔离（`detach()`）分位数偏置头 + 全量 `5,069` 布局扩训”构建统一全能版 `Unified-V2`。
  - **分跳路径级 Split CQR（[`path_cqr.py`](src/timing/path_cqr.py)）**：`Vortex-small` 同域路径级 80% 覆盖率由 `62.1%` 提至 **`87.0%–88.8%`**，`few_shot_3` 使 `Vortex-large` / `nvdla-large` 恢复至 `92.8% / 88.3%`（`Unified`）与 `98.4% / 90.7%`（`P4_v2`），零样本跨大芯片外推与全 5 族 `R² > 0.80` 目标边界见总览报告审计。
- **核心结论 8 · Unified-V2（混合异构 DAG + 双头梯度解耦 + Full-5069 · 详见 [`unified_v2_comparison_and_conclusions.md`](docs/timing_reports/unified_v2_comparison_and_conclusions.md) [ [`.html`](docs/timing_reports/unified_v2_comparison_and_conclusions.html) / [`.pdf`](docs/timing_reports/unified_v2_comparison_and_conclusions.pdf) ] 与 [`reproduction/timing/phase5_unified/aggregated_v2/`](reproduction/timing/phase5_unified/aggregated_v2/)）**：
  - **Hybrid 骨干 + `detach()` 双头梯度隔离（严格同数据集验证）**：在完全相同的 **`CircuitNet 80/20`** 划分下，`Unified-V2 +cond_gen` 相比 `Unified-V1 +cond_gen` 将 `MAE` 由 `5.248 ps` 骤降至 **`4.636 ps`（`-0.612 ps`，缩减与 `TimingGCN` 差距 72%）**、`R²` 由 `0.8732` 升至 **`0.8919`**、并以 **`Top-1% = 59.62%` 登顶全场第 1**（超越 `TimingGCN+cond_gen 58.85%`、`PreRoutGNN+cond_gen 58.66%`）；在 **`N28 753 DEF-Place` 3 折 LOFO** 下，`Unified-V2 cond_full` 3 折平均 `MAE` 由 `4.986 ps` 降至 **`4.576 ps`**（`-0.410 ps`），而 `--vnode-gate --w-tail 2.0 --smooth-beta 0.25` 进一步将 `Top-1%` 3 折均值提至 `73.23%`（`zero-riscy-a` 达 **`86.38%`** 全场最佳）。
  - **N14 Full-`5,069` + `--vnode-gate` 实现跨全部 5 族全面领跑**：补齐全 `5,069` 布局缓存并开启门控虚拟全局节点后（治愈未门控版在 `nvdla-small` 的 `AZ 6.027 → 0.641 ps` 漂移），**`Unified-V2 Full-5069`** 在全 5 族（`Vortex-small/large` + 未见 `nvdla-small/large` + 未见 `openc910-1`）取得 **All-5 宏均 `MAE = 5.075 ps / R² = 0.8046 / Top-1% = 50.03%`**（`Vortex-small 3.957 / 0.7989 / 55.70%`、`Vortex-large 2.280 / 0.8336 / 60.58%`、`nvdla-small 4.780 / 0.8201 / 48.71%`、`nvdla-large 5.601 / 0.7467 / 41.39%`、`openc910-1 8.757 / 0.8239 / 43.79%`），**5/5 家族全面胜过同规模全量基线 `CD_c64_proj`（`5.826 ps / 0.7755 / 46.34%`）**；下游 **§8.1 Endpoint Closure V2** 在 `Vortex-large` 与全部 3 个未见家族全面击败 `CD_c64_proj` 与 `Unified-V1`；**Path-CQR V2** 在保持 `~80%` 校准边覆盖的同时将 5 族校准区间宽度整体收紧 **`15.8%–22.3%`**（`Vortex-large few_shot_3` 路径覆盖 **`95.0%`**、`nvdla-large` **`89.6%`**）。
  - **`+cond_full` vs `+cond_gen` 底层机制补充**：在确定性点预测场景（N14 `256`-队列同种子 `s42` 与 Phase 3 `E_cd_gen vs CD_c64_proj`）中，单次前向的 `+cond_full`（`raw + c64`）点精度与推理速度更优（`7.386 / 0.7818` vs `7.562 / 0.7589`），而叠加生成式方差 `[gen_mean, gen_var]` 的 `+cond_gen` 是挽救跨大芯片 `Top-1%` 关键尾部置信区间（Phase 4 §8.3 由 `16.0%/2.7%/0.4% → 46.5%/26.2%/31.3%`）的核心信号；`Unified-V2` 通过 `detach()` 双头解耦兼取二者之长。

### 仓库结构与外部上游依赖说明（CLDRoute / CircuitNet）

本仓库为 **DiffTiming** 独立代码库，**不包含** 上游 CLDRoute 源码、论文图表（`assets/`）、训练脚本（`scripts/`）或 DRC/baseline 等无关模块。仓库结构如下：

- `src/timing/`：全部自研边级延时预测、异构 DAG 模型（`Unified-V1` / `Unified-V2`）、外部基线适配器（`TimingGCN` / `PreRoutGNN` / `CircuitNet2GNN`）、路径级 Split CQR、风险图与消融脚本。
- `docs/`：设计方案、路线图、各阶段实验报告、审查网页与汇报材料。
- `reproduction/timing/`：各阶段汇总指标 CSV/JSON 与审计产物。

**仅作为外部上游依赖使用的 CLDRoute 部分组件**：

1. **Congestion `MultiScaleConditioner`**（上游 `src/ldm_control/models.py`）：仅在在线提取多尺度空间条件特征（`c64/c32/c16`）或重训监督式拥塞编码器时调用（涉及 `src/timing/routing_context.py`、`src/timing/run_step2_supervised_cond.py`、`src/timing/run_step3_p0_4_n28_island.py`）。
2. **Congestion VAE 与 DDIM 采样器（可选）**（上游 `src/n14/cong_vae`、`src/n14/ldm_control/latent_sampler.py`、`src/cong_vae`、`src/ldm_control`）：仅在重新生成 DDIM 拥塞均值/方差图、运行 Phase 4 风险图或从头重训 N28 3-Fold Island LDM 时调用（涉及 `src/timing/export_maps.py`、`src/timing/phase4_risk_map.py`、`src/timing/verify_context.py`）。

> 若直接复用已预提取的条件特征缓存（[`yongxiao1012/DiffTiming-dataset`](https://huggingface.co/datasets/yongxiao1012/DiffTiming-dataset)）及已训练权重（[`yongxiao1012/DiffTiming-checkpoints`](https://huggingface.co/yongxiao1012/DiffTiming-checkpoints)），无需在仓库内复制任何 CLDRoute 源码。如需从头在线提取特征或重采样 DDIM 拥塞图，请单独获取上游 CLDRoute 并在运行时通过 `PYTHONPATH` 引入：
>
> ```bash
> # 单独克隆外部上游依赖 CLDRoute（本仓库不包含其源码）
> git clone https://github.com/kiranthorat3/CLDRoute.git /path/to/CLDRoute
> git -C /path/to/CLDRoute checkout 383281f9f7eca0f037d511a24749dca6cdd74837
>
> # 将本仓库的 src/timing 挂载或加入 PYTHONPATH 后运行特征提取/采样脚本
> ln -s "$(pwd)/src/timing" /path/to/CLDRoute/src/timing
> export PYTHONPATH="/path/to/CLDRoute:${PYTHONPATH}"
> ```

### 发布产物与数据集参考（致谢）

- **DiffTiming 模型权重（本项目）**：[`huggingface.co/yongxiao1012/DiffTiming-checkpoints`](https://huggingface.co/yongxiao1012/DiffTiming-checkpoints)
- **DiffTiming 衍生特征与划分表（本项目）**：[`huggingface.co/datasets/yongxiao1012/DiffTiming-dataset`](https://huggingface.co/datasets/yongxiao1012/DiffTiming-dataset)
- **外部上游依赖 · CLDRoute（MIT License，未随本仓库分发）**：[`kiranthorat3/CLDRoute`](https://github.com/kiranthorat3/CLDRoute/tree/383281f9f7eca0f037d511a24749dca6cdd74837)（commit `383281f9f7eca0f037d511a24749dca6cdd74837`）· [预训练权重](https://huggingface.co/kiranthorat/CLDRoute) · [物理栅格特征集](https://huggingface.co/datasets/kiranthorat/CLDRoute-dataset/tree/baf74afb63b8a0e82d378bf859be6ddab0bac596)（revision `baf74afb63b8a0e82d378bf859be6ddab0bac596`）
- **CircuitNet-N14 时序数据（全部 8 个设计族：`RISCY` / `RISCY-FPU` / `zero-riscy` / `Vortex-small` / `Vortex-large` / `nvdla-small` / `nvdla-large` / `openc910-1`）**：[`huggingface.co/datasets/CircuitNet/CircuitNet`](https://huggingface.co/datasets/CircuitNet/CircuitNet/tree/df74f33e302f927bf0548dc0d7936ca43b634f2a/CircuitNet-N14/timing_features)（revision `df74f33e302f927bf0548dc0d7936ca43b634f2a` · [HF-Mirror Timing](https://hf-mirror.com/datasets/CircuitNet/CircuitNet/tree/df74f33e302f927bf0548dc0d7936ca43b634f2a/CircuitNet-N14/timing_features) · [HF-Mirror Graph](https://hf-mirror.com/datasets/CircuitNet/CircuitNet/tree/df74f33e302f927bf0548dc0d7936ca43b634f2a/CircuitNet-N14/graph_features)）
- **CircuitNet-N28 时序镜像**：[`hf-mirror.com/datasets/sylcjl/circuitnet`](https://hf-mirror.com/datasets/sylcjl/circuitnet/tree/181814720a0b91ccfb71b01f2df5780b1dd1cff4)（revision `181814720a0b91ccfb71b01f2df5780b1dd1cff4`）与 [CircuitNet 官方下载页](https://circuitnet.github.io/intro/download.html)
- **CircuitNet 上游源码与时序文档**：[`circuitnet/CircuitNet`](https://github.com/circuitnet/CircuitNet/tree/41ade1d7e913a418b4495b6b13630b26b0ff7279)（commit `41ade1d7e913a418b4495b6b13630b26b0ff7279`）· [Timing Features](https://circuitnet.github.io/feature/timing%20features.html) · [Net Delay Tutorial](https://circuitnet.github.io/tutorial/experiment_tutorial.html#Net_Delay)

### 全部阶段闭环状态与留存探索前沿（详细展开见 [`docs/DELAY_PREDICTION_PROGRESS_AND_ROADMAP.md`](docs/DELAY_PREDICTION_PROGRESS_AND_ROADMAP.md)）

- **首版“边级延时预测”与边界消融闭环**：
  - ✅ **已全量完成**：（1）融合增强对照与 **Group E**（`CD_c64_proj` / `E_cd_gen`）；（2）N14 全部未见测试/验证族评测（`184` 布局）；（3）N14 全量 `5,069` 去重训练布局扩训（3 随机种子 `42, 43, 44` 全量完成）；（4）N28 `753` 样本 3 折 LOFO 与真实 `DEF-place` vs `post_route` 引脚几何对比；（5）**Phase 3 边界消融 4 条轨道**（去 `GR/eGR` 通道剥离、Group A 极端扇出限幅、早期 STA `d_place` + 有符号 `asinh` 残差、`5,069` 长训 `--clamp-fanout/+geom` 与 `--zero-gate`/`mask_all_zero` 对照，见 [`phase3_boundary_ablation_report.md`](docs/timing_reports/phase3_boundary_ablation_report.md)）。
- **方案后续扩展阶段 Phase 4 & §8 全部 3 项已完成基线闭环（见 [`phase4_extensions_report.md`](docs/timing_reports/phase4_extensions_report.md)）**：
  1. ✅ **Endpoint Setup Slack / WNS / TNS 预测与优化代理（§8.1 · [`phase4_closure.py`](src/timing/phase4_closure.py)）**：`wire_only` 与 `14nm FO4 cell_proxy` 双口径验证完成（后续若接入外部 Liberty `.lib`/SDC 与 OpenROAD/OpenSTA，可直接衔接物理综合）；
  2. ✅ **`256×256` 生成式时序风险图与 `task=timing` ControlNet（§8.2 · [`phase4_risk_map.py`](src/timing/phase4_risk_map.py)）**：完成全量 `5,253` 张图导出、`TimingVAE`、`DetRiskUNet` 与 `TimingControlNet` 基准评测；
  3. ✅ **分位数延时不确定性与 Split CQR + 路径相关性区间（§8.3 · [`phase4_uncertainty.py`](src/timing/phase4_uncertainty.py)）**：完成全 5 族 CQR 校准与 Monte Carlo 路径 CI 评测。
- **Phase 5 Plan B（统一强主模型、外部 SOTA 正交对照与路径级 Split CQR · 见 [`phase5_unified_plan_b_report.md`](docs/timing_reports/phase5_unified_plan_b_report.md)）**：
  1. ✅ **`Unified_HeteroDAG` 统一主模型与 N14 `256` 3 种子评测**：`test_3fam` 3 种子均值 `R² 0.7677 / Top-1% 45.19%`，零负 `R²`、`AZ <= 0.28 ps`。
  2. ✅ **外部文献 SOTA 正交矩阵 & CircuitNet `80/20` & N28 `753 DEF-place`**：`CircuitNet2GNN` / `TimingGCN` / `PreRoutGNN` 在全部测试床上均被 CLDRoute 空间上下文一致提升。
  3. ✅ **分跳路径级 Split CQR & §8.1 复评**：`Vortex-small` 同域路径覆盖率 `87.0%–88.8%`，`few_shot_3` 恢复大芯片覆盖率至 `60.3%–98.5%`。
- **Step 6 ICCAD 增补闭环（✅ 2026-12-28 100% 全量闭环）**：
  - 已完成全部 5 条增补轨道并落盘汇总 CSV（[`step6_iccad_closure/`](reproduction/timing/phase5_unified/step6_iccad_closure/)）：（1）**9 点×注意力 2×2 消融**（`9/9`，3 种子 × 5 家族：`A_2pt_mean 5.7826±0.1099` → `C_9pt_mean 5.6839±0.0655` / `D_9pt_attn 5.6876±0.0346`, `Top-1% 46.07%`）；（2）**11 通道同输入从零对照**（`18/18`：`n=5069` `RawFull-11ch 5.568` / `ScratchCond-11ch 5.589` vs `CLD_4688 n=1024 5.420` & `n=5069 5.408`）；（3）**`openc910-1` 物理分桶**（`>94%` 净增益来自 `>66.53µm` 长线、`≥0.75` 高拥塞与 `>50ps` 重尾，全部 `3/3` 种子全胜）；（4）**多 FO4 灵敏度**（`0.0×–2.0×`，纯互连 `0.0×` 下排序与收益完全稳健）；（5）**`P2` 多种子闭环**（`14/14` 下游 + `5/5` 上游：`n=512` `CLD_4688 5.845±0.106` 优于满 100-ep `SupCond 5.925±0.034`，`n=1024` 趋于持平 `5.592±0.156` vs `5.609±0.094`）。详见 [`p0_to_p2_comprehensive_experimental_review.md`](docs/timing_reports/p0_to_p2_comprehensive_experimental_review.md)。
- **Unified-V2 全面整合突破（混合骨干 + `detach()` 双头梯度解耦 + Full-`5,069` · 见 [`unified_v2_comparison_and_conclusions.md`](docs/timing_reports/unified_v2_comparison_and_conclusions.md)）**：
  1. ✅ **混合骨干与双头梯度隔离上线**：`[mean, max, log1p_sum, attn]` + 门控 Virtual Global Node（`--vnode-gate`）+ `detach()` 梯度隔离 `interval_head`，同训练集 `CircuitNet 80/20` MAE 骤降 `0.612 ps` 并登顶全场最高 `Top-1% = 59.62%`，`N28 753 DEF-Place` 3 折 MAE 降至 `4.576 ps`（门控版本 `Top-1% 73.23%`）。
  2. ✅ **Full-`5,069` 全量训练 + 5 家族/Path-CQR/§8.1 Closure 全线收尾**：N14 All-5 宏均 `MAE = 5.075 ps / R² = 0.8046 / Top-1% = 50.03%`，5/5 家族完胜 `CD_c64_proj`，`§8.1` 闭合在 4/5 家族反超教师基线，Path-CQR 边级校准区间再收紧 `15.8%–22.3%`。
- **`Step 5` P0/P1 多种子全闭环收官（2026-12-26 终版 · 汇总 CSV 见 [`reproduction/timing/phase5_unified/step5_p0_closure/`](reproduction/timing/phase5_unified/step5_p0_closure/) · 详见 [`p0_to_p2_comprehensive_experimental_review.md`](docs/timing_reports/p0_to_p2_comprehensive_experimental_review.md)）**：
  1. ✅ **严格等量 `4,688` 预训练对照（`Phase A/B/C + Full-5069`）**：`CLD_4688` 在全部 4 档 N14 规模与 `TimingGCN` 上 3-seed MAE 全部胜过 `SupCond_4688`（`256: 5.983 vs 6.294` · `512: 5.688 vs 5.891` · `1024: 5.420 vs 5.577` · `5069: 5.408 vs 5.421 ps`）。
  2. ✅ **`Full-5069` 四架构 3-seed 全闭环（`18/18` 外部基线 + `15/15` V2 + `3/3` `A1`）**：`+cond_full` 在 `Unseen-3` 上一致提升全部 3 个外部基线（`TimingGCN 7.930→6.711`、`PreRoutGNN 8.343→7.225`、`CircuitNet2GNN 10.387→9.446 ps`），`Unified-V2` 稳居第一（`CLD_4688: U4 5.408±0.155` / `10K: 5.457±0.187` / `cond_gen: 5.419±0.069`）。
  3. ✅ **`P2-1` 3-seed 曲线（`48/48` + `draw_r1/r2 12/12`）与 `N28 3-Fold` 双严格孤岛（`45/45`）**：`512` 标注 `cld_4688/10k/sup` 均优于 `5,069` 标注 `none/place_cnn`（`9.90×` 下游标注缩减）；N28 3 折宏均值 `I3_sup 5.091` 与 `I4_cld 5.113` 基本打平（`I4` 赢 2/3 折），均胜 `I0_none 5.259`。
  4. ✅ **开源模型与数据集发布**：[DiffTiming-checkpoints](https://huggingface.co/yongxiao1012/DiffTiming-checkpoints)（`326/326` 去重 `.pt` 权重，`2.98 GiB`）· [DiffTiming-dataset](https://huggingface.co/datasets/yongxiao1012/DiffTiming-dataset)（`20` 分卷，`39,307` 文件 / `52.457 GiB` + `62` 划分表）。
