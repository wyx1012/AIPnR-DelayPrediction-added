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
>
> **Phase 5 Plan B 核心对比与结论总览（多格式直接查阅）**：[`Markdown 版`](docs/timing_reports/phase5_comparison_and_conclusions.md) · [`HTML 排版版`](docs/timing_reports/phase5_comparison_and_conclusions.html) · [`PDF 打印版`](docs/timing_reports/phase5_comparison_and_conclusions.pdf) · [`PPT 汇报版`](docs/timing_reports/CLDRoute_Phase5_汇报.pptx)
>
> **Unified-V2（混合异构 DAG + 双头梯度解耦 + Full-5069）最新全量结果**：[`Markdown 版`](docs/timing_reports/unified_v2_comparison_and_conclusions.md) · [`HTML 排版版`](docs/timing_reports/unified_v2_comparison_and_conclusions.html) · [`PDF 打印版`](docs/timing_reports/unified_v2_comparison_and_conclusions.pdf) · [`全量汇总 CSV/JSON`](reproduction/timing/phase5_unified/aggregated_v2/)

本仓库在 [`kiranthorat3/CLDRoute`](https://github.com/kiranthorat3/CLDRoute/tree/383281f9f7eca0f037d511a24749dca6cdd74837) 的基础上新增了独立的时序延时预测模块 [`src/timing/`](src/timing/)，实现了从 **布局特征读取 → 双向 Pin 时序图构建 → 空间特征（原始物理栅格 / 冻结 CLDRoute Congestion `MultiScaleConditioner` 多尺度残差 `c64/c32/c16`）沿弧与 L 形路径双线性采样池化 → 4 路 SDF `driver → sink` 互连延时回归（`early-rise`, `late-rise`, `early-fall`, `late-fall`）** 的完整流水线，并系统检验了引入 CLDRoute 空间上下文对未见设计族泛化的实际价值。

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

### 使用的数据集与固定版本链接

- **CLDRoute 基线代码与划分**：[`kiranthorat3/CLDRoute`](https://github.com/kiranthorat3/CLDRoute/tree/383281f9f7eca0f037d511a24749dca6cdd74837)（commit `383281f9f7eca0f037d511a24749dca6cdd74837`）
- **CLDRoute 预训练模型**：[`huggingface.co/kiranthorat/CLDRoute`](https://huggingface.co/kiranthorat/CLDRoute)（N14 / N28 Congestion ControlNet）
- **CLDRoute 物理栅格特征**：[`huggingface.co/datasets/kiranthorat/CLDRoute-dataset`](https://huggingface.co/datasets/kiranthorat/CLDRoute-dataset/tree/baf74afb63b8a0e82d378bf859be6ddab0bac596)（revision `baf74afb63b8a0e82d378bf859be6ddab0bac596` · [HF-Mirror](https://hf-mirror.com/datasets/kiranthorat/CLDRoute-dataset/tree/baf74afb63b8a0e82d378bf859be6ddab0bac596)）
- **CircuitNet-N14 时序数据（已覆盖全部 8 个设计族：`RISCY` / `RISCY-FPU` / `zero-riscy` / `Vortex-small` / `Vortex-large` / `nvdla-small` / `nvdla-large` / `openc910-1`）**：[`huggingface.co/datasets/CircuitNet/CircuitNet`](https://huggingface.co/datasets/CircuitNet/CircuitNet/tree/df74f33e302f927bf0548dc0d7936ca43b634f2a/CircuitNet-N14/timing_features)（revision `df74f33e302f927bf0548dc0d7936ca43b634f2a` · [HF-Mirror Timing](https://hf-mirror.com/datasets/CircuitNet/CircuitNet/tree/df74f33e302f927bf0548dc0d7936ca43b634f2a/CircuitNet-N14/timing_features) · [HF-Mirror Graph](https://hf-mirror.com/datasets/CircuitNet/CircuitNet/tree/df74f33e302f927bf0548dc0d7936ca43b634f2a/CircuitNet-N14/graph_features)）
- **CircuitNet-N28 时序镜像（Phase 0–2 试配/冒烟）**：[`hf-mirror.com/datasets/sylcjl/circuitnet`](https://hf-mirror.com/datasets/sylcjl/circuitnet/tree/181814720a0b91ccfb71b01f2df5780b1dd1cff4)（revision `181814720a0b91ccfb71b01f2df5780b1dd1cff4`）与 [CircuitNet 官方下载页](https://circuitnet.github.io/intro/download.html)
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
- **Unified-V2 全面整合突破（混合骨干 + `detach()` 双头梯度解耦 + Full-`5,069` · 见 [`unified_v2_comparison_and_conclusions.md`](docs/timing_reports/unified_v2_comparison_and_conclusions.md)）**：
  1. ✅ **混合骨干与双头梯度隔离上线**：`[mean, max, log1p_sum, attn]` + 门控 Virtual Global Node（`--vnode-gate`）+ `detach()` 梯度隔离 `interval_head`，同训练集 `CircuitNet 80/20` MAE 骤降 `0.612 ps` 并登顶全场最高 `Top-1% = 59.62%`，`N28 753 DEF-Place` 3 折 MAE 降至 `4.576 ps`（门控版本 `Top-1% 73.23%`）。
  2. ✅ **Full-`5,069` 全量训练 + 5 家族/Path-CQR/§8.1 Closure 全线收尾**：N14 All-5 宏均 `MAE = 5.075 ps / R² = 0.8046 / Top-1% = 50.03%`，5/5 家族完胜 `CD_c64_proj`，`§8.1` 闭合在 4/5 家族反超教师基线，Path-CQR 边区间再收紧 `15.8%–22.3%`。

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
│   └── timing/             # Edge-level delay prediction extension (Phase 1-3B + Fusion/All-N14)
├── docs/
│   ├── DELAY_PREDICTION_PROGRESS_AND_ROADMAP.md
│   ├── CLDRoute_延时预测扩展实施方案.md
│   └── timing_reports/     # Phase 0-3B, Fusion Ext & All-N14 engineering reports
├── reproduction/timing/
│   ├── phase3_multifamily/     # Phase 3B 3-seed metrics, manifests & audits
│   ├── phase3_fusion_ext/      # Item 1: ContextProjector, CD_c64_ft & Group E 3-seed results
│   ├── phase3_all_n14_families/# Item 2: All N14 val/test families (184 layouts) 3-seed results
│   ├── phase3_full5080/        # Full 5,069 N14 training audits, smoke & seed=42 5-family summary
│   ├── n28_pin_rebuild/        # CircuitNet-N28 DEF+LEF rebuild & source index audit
│   ├── n28_757/                # N28 753-layout 3-fold LOFO & placement-vs-route paired summary
│   └── phase5_unified/         # Plan B: Unified_HeteroDAG, external SOTA 80/20 & cross-family, N28 LOFO, Path CQR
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
