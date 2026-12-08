# CLDRoute Delay Prediction Extension · Progress, Datasets, and Future Roadmap

> Based on [`kiranthorat3/CLDRoute`](https://github.com/kiranthorat3/CLDRoute) (`383281f9f7eca0f037d511a24749dca6cdd74837`) and documented in [`docs/CLDRoute_延时预测扩展实施方案.md`](CLDRoute_延时预测扩展实施方案.md).

---

## 1. 项目进度汇总（Phase 0 – Phase 3B + 融合增强 + N14 全测试/验证族扩展）

本项目在 CLDRoute 既有布线拥塞/DRC 潜空间扩散框架上，新增了一套独立的边级互连延时预测分支（[`src/timing/`](../src/timing/)），用于预测未见设计布局上每条 **`driver pin → sink pin`** 弧的 4 路 SDF 互连延时（`early-rise`, `late-rise`, `early-fall`, `late-fall`，单位 `ns` / `ps`），并系统检验：**在冻结（或微调 / 生成采样）CLDRoute 空间上下文支持下，多尺度拥塞表示能否相对几何基线、纯时序图基线与原始物理栅格特征改善未见设计的互连延时预测。**

全程保持上游 CLDRoute 原始代码、权重与划分零篡改（`git diff --exit-code HEAD --` 始终为 `0`；扩展内容全部位于 [`src/timing/`](../src/timing/)、`docs/` 与 [`reproduction/timing/`](../reproduction/timing/)）。

| 阶段 | 核心内容 | 核心结论与产物 | 详细报告 |
| :--- | :--- | :--- | :--- |
| **Phase 0** · 数据可行性审计 | 核查 N28 时序特征入口、命名划分覆盖、坐标到 256×256 栅格映射、零延时分布 | 确认物理坐标直接 `[X, Y]` 无翻转最优（N28 `RUDY_pin` Spearman `0.82–0.86`）；查明公开 N28 `pin_positions` 仅含 3 个 `-a` 训练族，缺少原 `val`（`RISCY-FPU-b`）与 `test`（`zero-riscy-b`） | [`phase0_feasibility_report.md`](timing_reports/phase0_feasibility_report.md) |
| **Phase 1 原型 + N14 审计** | 实现 Group A（几何 MLP）& Group B（PyTorch 原生双向 GNN），核查 CircuitNet 官方口径及 N14 全拆分覆盖 | 跑通 N28 单布局 GPU 冒烟测试与 `.csv.gz` 独立重算校验；证实 HuggingFace `CircuitNet-N14/timing_features` 覆盖 CLDRoute N14 原划分全部 **8 个设计族**（`train` / `val` / `test`） | [`phase1_proto_report.md`](timing_reports/phase1_proto_report.md) |
| **Phase 2 空间融合 + N14 实包核验** | 验证 `Vortex-small.tar.gz`（2.87 GiB）；实现 `src/timing/routing_context.py`（Group C/D + `c64/c32/c16` 缓存及沿弧/L 形路径双线性采样） | `Vortex-small` 96/96 含 `place/cts/route` 三阶段图与共享 `pin_positions`；提取器与官方 N28/N14 `ddim_sample` conditioner 在 fp32 下 **`max_abs_diff = 0`** | [`phase2_n14_verify_report.md`](timing_reports/phase2_n14_verify_report.md) |
| **Phase 3 预检** | 验证 held-out `nvdla-small.tar.gz`（6.165 GiB）、含宏区域对齐、跨阶段 `place → route` 对齐、`fi_ap/fi_ar` 变体配对与多布局干跑 | 含宏样本定量验证 `macro_region` 空洞（腐蚀核内 `0.12–0.18` pins/px vs 外部 `24.02–24.26`）；建立去 filler 后缀分组策略；`Vortex-small → nvdla-small` 多布局干跑通过 | [`phase3_preflight_report.md`](timing_reports/phase3_preflight_report.md) |
| **Phase 3A** | 渐进拉取 `zero-riscy`（31.59 GiB）、落地 `.npz` 快速导出（**142.3×** 加速）与预解码/conditioner 缓存，完成单族 seed 42 基准 | `zero-riscy` 3,456/3,456 全阶段完备；`96` 组训练 → `48` 组 `val` → `35` 组 `test` 全流程跑通并完成 `.npz` 重算校验 | [`phase3a_zeroriscy_report.md`](timing_reports/phase3a_zeroriscy_report.md) |
| **Phase 3B（3 族基线定稿）** | 增量拉取 `RISCY`（41.02 GiB）+ `RISCY-FPU`（57.17 GiB），在 `256 / 48 / 35`（外加 58 布局敏感性）上完成 3 随机种子（`17, 42, 2026`）对照 | `D_all` MAE `6.4344 ps` 未胜过 `C`（`6.1403 ps`），但 `D_c64` 取得当时最高 Top-1% 召回 `47.34%`；揭示高维冻结特征未归一化拼接存在瓶颈 | [`phase3b_multifamily_report.md`](timing_reports/phase3b_multifamily_report.md) |
| **扩展第一项（融合增强 + Group E）** | 新增 `ContextProjector`（分尺度 `LayerNorm` + 瓶颈投影）、可微调 `ConditionerExtractor(live=True)` 与 DDIM 生成拥塞地图导出（`src/timing/export_maps.py`），在同批 `256 / 48 / 35` 上训练评估 `D_c64_proj` / `CD_c64` / `CD_c64_proj` / `CD_c64_ft` / `E_cd_gen`（3 种子）及 Seed 42 空间错位检验 | **`CD_c64_proj` 在 `nvdla-small` 降 MAE 至 `6.0230 ps`、升 R² 至 `0.7609`（35/35 胜 B/D，34/35 胜 C）**；`CD_c64_ft`（耗时 `2.28×`）未超越冻结投影；`E_cd_gen` 取得 `nvdla-small` 最高 Top-1% `47.86%`；全部 17 次评测 `.npz` 重算偏差 `≤ 2.84e-13` | [`phase3_fusion_report.md`](timing_reports/phase3_fusion_report.md) |
| **扩展第二项（N14 全测试/验证族扩展）** | 拉取校验 `Vortex-large`、`nvdla-large`、`openc910-1`（`68.83 GB`），将评测扩展至 N14 **全部 2 个验证族（`79` 组布局）与全部 3 个未见测试族（`105` 组布局，共 `236,184,443` 条弧 / `944,737,772` 个延时标量）**，对 `B, C, D_c64, D_all, CD_c64_proj, E_cd_gen` 做 90 组 `.npz` 全量核验 | 在大型未见设计 `nvdla-large` 与 `openc910-1` 上，纯图 `B` Top-1% 召回跌至 `21.83%` 与 `15.09%`，而 **`CD_c64_proj` 稳定升至 `39.47%` 与 `40.79%`，汇总 105 测试布局上 MAE `8.7566 ps`（对 B/D `105/105` 全胜，对 C `104/105` 胜）**；全部 90 次评测 `.npz` 偏差 `≤ 1.48e-12` | [`phase3_all_n14_stage1_report.md`](timing_reports/phase3_all_n14_stage1_report.md) · [`phase3_all_n14_sweep_report.md`](timing_reports/phase3_all_n14_sweep_report.md) |
| **扩展第三项（N14 全量 `5,069` 布局扩训 · 3 种子 `42, 43, 44`）** | 对 `5,080` 去重训练布局全量审计并剔除 `11` 组上游损坏档案，落地紧凑流式预处理（256 等价 `max_abs_diff = 0.0`、`peak_rss <= 11.12 GiB`），完成 `B / C / CD_c64_proj` 全部 **3 随机种子（`42, 43, 44`, 15 epochs）** 训练及全 5 族 `184` 布局评测 | 非零延时弧（`Pos R²`）上 **`CD_c64_proj` 5/5 族均值第 1**（`Vortex-small 0.7702` / `Vortex-large 0.8116` / `nvdla-small 0.7921` / `nvdla-large 0.7119` / **`openc910-1 0.7975±0.0187`**，整体 MAE 降至 **`9.824 ps`**）；同时暴露长训下 `nvdla` `all_zero` 边界弧跨种子外推风险（`54` 任务 `gpu0_obs=0`） | [`phase3_full5080_report.md`](timing_reports/phase3_full5080_report.md) · [`stage1_report.md`](../reproduction/timing/phase3_full5080/stage1_report.md) |
| **扩展第四项（N28 `753` 样本 3 折 LOFO & `DEF-place` vs Post-Route）** | 修复 CircuitNet LEF `OBS` 溢位与 NDA `1.5×` 缩放，基于 `DEF-place` 重建全齐 `753` 组 N28 `-a` 样本纯布局阶段引脚，跑通 `3 折 × 2 阶段 × 3 模型 = 18` 组实验并做 `98.3M` 共享边交集配对检验 | 在无 post-route 坐标泄漏的 **`DEF-place`** 下，3 折均值 **`CD_c64_proj`（`MAE 4.529 ps / R² 0.7038 / Top-1 72.82%`）在 3/3 折一致胜过 `B`/`C`，且反超带未来 `post_route` 引脚的 `B`（`5.082 / 0.6655`）与 `C`（`4.773 / 0.6740`）** | [`n28_757_lofo_report.md`](timing_reports/n28_757_lofo_report.md) |
| **Phase 3 边界消融（4 条受控轨道）** | 在 `N28 753` (`DEF-place`) 与 `N14`（`256` 队列 3 种子 + `5,069` 队列）上完成：① 去 `GR/eGR` 通道剥离与 `PlaceCNN_c64_proj`；② Group A 极值扇出限幅；③ 匹配 `place→route` 早期 STA `d_place` + 有符号 `asinh` 残差；④ `5,069` 长训 `all_zero` 门控与特征限幅消融 | ① 去 `GR/eGR` 后 `CD_c64_proj` 在大型 N14 族 `Top-1%` 由 `39.5%/40.8%` 降至 `24.7%/25.4%`，实证早期布线拥塞的不可替代性；② Fanout 限幅治愈 Group A 在 `Vortex-large` 的崩溃（`R² -41.19→0.6582`）并压降 `nvdla` 外推 `91×–160×`；③ **`CD_c64_proj_residual` 5/5 族 `R² > 0.79`**（`0.7906–0.8090`，`AZ ≤ 0.256 ps`）；④ 验证 `--zero-gate`/`mask_all_zero` 会恶化长训 `all_zero`，`--clamp-fanout/+geom` 完全治愈 `Vortex-large`（`R² 0.8095 / AZ 0.218 ps`）并将 `nvdla AZ` 压降 `3.8×–4.4×` | [`phase3_boundary_ablation_report.md`](timing_reports/phase3_boundary_ablation_report.md) |
| **Phase 4 扩展（§8.1 / §8.2 / §8.3）** | 在 N14 全 5 族（`184` 评估布局 / `5,253` 全风险图）上实现与评测：① §8.1 拓扑 DAG arrival/WNS/TNS（`wire_only` 与 `14nm FO4 cell_proxy`）与 `25%` 关键路径减延代理优化；② §8.2 `256×256` P95 时序风险图、`TimingVAE`、`DetRiskUNet` 与 `TimingControlNet` (`DDIM-50`)；③ §8.3 `P10/P50/P90` 分位数回归 + Split CQR + 路径相关性蒙特卡洛 CI | ① §8.1 endpoint arrival `ρ = 0.973–0.988`，`CD_c64_proj` 在 `openc910-1`/`nvdla-large` 实现 **`11.75%`/`8.25%` WNS 收益**（远胜 `B` 在 `nvdla-large` 的 `0.50%`）；② §8.2 `TimingVAE` 还原 `ρ = 0.875–0.892`，实证纯 2D 风险图弱于图边预测（`DetRiskUNet ρ 0.235–0.396`）；③ §8.3 `CD_quantile_gen` 全 5 族校准 80% 覆盖率 **`79.0%–82.1%`** 且大幅拉升 `Top-1%` 尾部覆盖（`nvdla-large 2.7%→26.2%`, `openc910-1 0.4%→31.3%`） | [`phase4_extensions_report.md`](timing_reports/phase4_extensions_report.md) |
| **Phase 5（Plan B · 统一强主模型与外部 SOTA 正交矩阵）** | 实现 `Unified_HeteroDAG`（`net_edge + cell_edge` 20 波交互 + NNLS Elmore `gate_src_port` 残差 + 空间交叉注意力 + `[P10,P50,P90]` 联合头）、3 个文献 SOTA 基线（`CircuitNet2GNN` / `TimingGCN` / `PreRoutGNN` × `none / +cond_gen / +cond_full`）与分跳路径级 Split CQR，完成 N14 `256` 跨 5 族（`184` 布局）、CircuitNet `80/20`（`88` 测试布局）、N28 `753 DEF-place` 3 折 LOFO 与 §8.1/Path-CQR 评测 | ① **`Unified_HeteroDAG (cond_gen)`** 在 N14 `256` 3 种子全部 5 族零负 R²、`AZ <= 0.28 ps`（`test_3fam` 均值 `MAE 7.470 ps / R² 0.7677 / Top-1% 45.19%`，`cond_full s42` `R² 0.7818`，`openc910-1 R² 0.8088`），未见大型族明显领先最强外部基线 `TimingGCN+cond_gen`；② **`+cond_gen`/`+cond_full` 在所有基线全部测试床上 100% 一致提分**：`80/20` 提升 `4/4` 架构（`TimingGCN+cond_gen R² 0.8721→0.8959`、`log1p R² 0.9747`，`Unified+cond_gen Top-1% 58.92%` 居首）；N28 `753 DEF-place` 3 折提升 `3/3` 架构（`PreRoutGNN 0.7207`, `TimingGCN 0.7120`, `Unified 0.7163`）；③ 分跳 `Path-CQR` 将 `Vortex-small` 路径覆盖率从 `62.1%` 提升至 `87.0%–88.8%`（`few_shot_3` 使 `Vortex-large/nvdla-large` 达 `92.8%/88.3%`） | [`phase5_unified_plan_b_report.md`](timing_reports/phase5_unified_plan_b_report.md) · [`总览对比(.md)`](timing_reports/phase5_comparison_and_conclusions.md) / [`(.html)`](timing_reports/phase5_comparison_and_conclusions.html) / [`(.pdf)`](timing_reports/phase5_comparison_and_conclusions.pdf) |

---

## 2. 实验结果汇总

### 2.1 第一项 · 融合增强与生成式拥塞条件对照（`nvdla-small` 35 布局 · `route → route` · 3 种子 Mean ± SD）

- **训练配置**：`256` 组 N14 训练布局（`86 zero-riscy + 85 RISCY + 85 RISCY-FPU`，`34,217,060` 条弧），`48` 组 `Vortex-small` 验证选优，`35` 组未见 `nvdla-small`（`26,507,035` 条弧 / `106,028,140` 个有效标量）测试。`ContextProjector` 对每个输入尺度先独立做 `LayerNorm(d_s) → Linear(d_s, 32) → SiLU`，再拼接映射至 `64` 维紧凑表示并做末端 `LayerNorm`。
- **Group E (`E_cd_gen`) 采样口径**：复用 `src/n14/ldm_control/latent_sampler.py` 冻结 N14 Congestion ControlNet（`ldm_Cong_control_best_gen.pt` + `vae_Cong_best_ldm.pt`），`steps=100, eta=0.0, cfg_scale=0.0, z_clip=3.0, N=8, seed=1234`（fp32 官方等价 `max_abs_diff = 0.0`），导出 `[gen_mean, gen_var]` 2 通道特征图并沿弧做同样 4 点/2 L 路径池化（`8` 维）。

| 组别 | 空间输入与融合方式 | 参数量 | 训练耗时 (均值) | Overall MAE (ps) ↓ | RMSE (ps) ↓ | R² ↑ | Top-1% 召回 ↑ | Long-wire MAE / Top-1% | High-fanout MAE / Top-1% |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **B (`graph_only`)** | 无空间特征（2 层双向 Pin GNN） | 99,268 | Phase 3B | `6.3324 ± 0.0835` | `17.8512 ± 0.3911` | `0.7215 ± 0.0123` | `42.15% ± 0.57%` | `22.221 / 19.88%` | `21.610 / 29.03%` |
| **C (`raw_raster`)** | 11 通道物理栅格直接拼接（44d） | 102,084 | Phase 3B | `6.1403 ± 0.2194` | `17.1717 ± 1.0117` | `0.7418 ± 0.0301` | `45.95% ± 4.07%` | `21.093 / 20.82%` | `21.352 / 29.32%` |
| **D_c64** | 冻结单尺度 `c64` 直接拼接（768d） | 148,420 | Phase 3B | `6.4563 ± 0.2044` | `18.3153 ± 0.8135` | `0.7065 ± 0.0262` | `47.34% ± 2.19%` | `22.970 / 22.43%` | `22.283 / 31.74%` |
| **D_all** | 冻结全尺度 `c64/c32/c16` 拼接（5376d） | 443,332 | Phase 3B | `6.4344 ± 0.1046` | `18.2716 ± 0.1510` | `0.7083 ± 0.0048` | `42.19% ± 2.73%` | `22.566 / 20.41%` | `22.160 / 29.25%` |
| **D_c64_proj** | 冻结 `c64` + 分尺度 LN 投影（64d） | 131,748 | `255.8s` | `6.2153 ± 0.1201` | `17.4640 ± 0.3829` | `0.7334 ± 0.0117` | `44.13% ± 1.02%` | `21.447 / 22.50%` | `21.368 / 31.32%` |
| **CD_c64** | `raw` + `c64` 直接拼接（812d） | 151,236 | `240.9s` | `6.2153 ± 0.2329` | `17.4389 ± 0.7093` | `0.7340 ± 0.0218` | `45.53% ± 2.81%` | `21.506 / 23.32%` | `21.533 / 32.65%` |
| **CD_c64_proj** | `raw` + `c64` + `ContextProjector`（64d） | 135,324 | `274.9s` | **`6.0230 ± 0.0633`** | **`16.5395 ± 0.3388`** | **`0.7609 ± 0.0098`** | `45.46% ± 1.77%` | **`20.174`** `/ 22.01%` | **`21.097`** `/ 30.90%` |
| **CD_c64_ft** | `CD_c64_proj` + 微调 `c64` 分支 | — | `626.8s` | `6.0542 ± 0.1343` | `16.8480 ± 0.4539` | `0.7519 ± 0.0133` | `46.18% ± 2.01%` | `20.504 / 21.37%` | `21.213 / 28.79%` |
| **E_cd_gen** | `raw` + `c64` + 生成拥塞 `gen` + 投影 | 137,676 | `290.2s` | `6.0940 ± 0.3426` | `16.9150 ± 1.2119` | `0.7492 ± 0.0357` | **`47.86% ± 1.94%`** | `20.968 /` **`24.23%`** | `21.142 /` **`33.80%`** |

- **配对统计显著性（20,000 次布局 Bootstrap · 详情见 [`phase3_fusion_report.md`](timing_reports/phase3_fusion_report.md)）**：
  - `CD_c64_proj - B`：MAE **`-0.3095 ps`**（`[-0.3296, -0.2899]`，`35/35` 胜），R² `+0.0392`（`35/35` 胜），Top-1% `+3.30%`（`34/35` 胜）。
  - `CD_c64_proj - C`：MAE **`-0.1173 ps`**（`[-0.1325, -0.1020]`，`34/35` 胜），RMSE **`-0.6294 ps`**（`35/35` 胜），R² `+0.0190`（`35/35` 胜）。
  - `CD_c64_proj - CD_c64`：MAE **`-0.1923 ps`**（`35/35` 胜），证实分尺度 `LayerNorm` + 投影瓶颈本身是解决高维特征淹没的关键，而非单纯叠加输入。
  - `CD_c64_ft - CD_c64_proj`：MAE `+0.0313 ps`（仅 `10/35` 胜），且训练耗时由 `274.9s` 增至 `626.8s`，故后续全家族基准未采用微调分支。
  - Seed 42 空间对齐消融：相对将所有空间图做同偏移随机循环错位的对照，`CD_c64_proj` 在 `35/35` 布局 MAE 低 **`-0.2629 ps`**（`34/35` Top-1% 更高 `+5.36%`）；`E_cd_gen` 在 `35/35` 布局 MAE 低 **`-0.3512 ps`**（`35/35` Top-1% 更高 `+5.67%`）。

### 2.2 第二项 · N14 全部未见测试族与双验证族泛化结果（184 布局 · 9.45 亿测试标量）

- **数据覆盖审计（详见 [`stage1_report.md`](timing_reports/phase3_all_n14_stage1_report.md) 与 [`coverage_summary.json`](../reproduction/timing/phase3_all_n14_families/coverage_summary.json)）**：
  - **验证集 `val_2fam`（`79` 布局 / `79,421,260` 弧）**：`Vortex-small`（`48` 布局，`14,455,384` 弧）+ `Vortex-large`（`31` 布局，`64,965,876` 弧）。
  - **测试集 `test_3fam`（`105` 布局 / `236,184,443` 弧 / `944,737,772` 标量）**：`nvdla-small`（`35` 布局，`26,507,035` 弧）+ `nvdla-large`（`24` 布局，`107,250,829` 弧，单图峰值 `4,584,769` 弧）+ `openc910-1`（`46` 布局，`102,426,579` 弧，单图峰值 `2,241,813` 弧）。
  - **101 组新增布局坐标系校验**：`Vortex-large`（`31/31`）、`nvdla-large`（`24/24`）、`openc910-1`（`46/46`）全部为 `XY/no-flip` 最优，`0` 越界 pin、`0` 裁剪端点。

- **按未见测试族与汇总对比（`overall` · Micro Mean ± SD · 详见 [`sweep_report.md`](timing_reports/phase3_all_n14_sweep_report.md) 与 [`pooled_metrics_3seed.csv`](../reproduction/timing/phase3_all_n14_families/pooled_metrics_3seed.csv)）**：

| 评测子集（布局数） | 指标 | `B` (纯图) | `C` (原栅格) | `D_c64` | `D_all` | **`CD_c64_proj`** | `E_cd_gen` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`nvdla-small`** (test, 35) | MAE ↓ / R² ↑ / Top-1% ↑ | `6.332 / 0.7215 / 0.4215` | `6.140 / 0.7418 / 0.4595` | `6.456 / 0.7065 / 0.4734` | `6.434 / 0.7083 / 0.4220` | **`6.023 / 0.7609`** `/ 0.4546` | `6.094 / 0.7492 /` **`0.4786`** |
| **`nvdla-large`** (test, 24) | MAE ↓ / R² ↑ / Top-1% ↑ | `7.762 / 0.5811 / 0.2183` | `7.312 / 0.6352 / 0.3225` | `7.455 / 0.6139 / 0.3279` | `7.492 / 0.6183 / 0.3214` | **`6.911 / 0.6880 / 0.3947`** | `7.141 / 0.6518 / 0.3604` |
| **`nvdla-large`** · Long-wire | MAE ↓ / Top-1% ↑ | `33.069 / 0.0217` | `30.448 / 0.0661` | `31.634 / 0.0737` | `31.352 / 0.0734` | **`27.810 / 0.1070`** | `29.747 / 0.0980` |
| **`openc910-1`** (test, 46) | MAE ↓ / R² ↑ / Top-1% ↑ | `13.384 / 0.5994 / 0.1509` | `12.055 / 0.6796 / 0.3096` | `13.482 / 0.6091 / 0.2867` | `12.460 / 0.6614 / 0.3083` | **`11.396 / 0.7239 / 0.4079`** | `12.037 / 0.6934 / 0.3913` |
| **`openc910-1`** · Long-wire | MAE ↓ / Top-1% ↑ | `39.713 / 0.0448` | `35.327 / 0.1183` | `39.891 / 0.1081` | `36.549 / 0.1084` | **`32.923 / 0.1583`** | `35.035 / 0.1571` |
| **`test_3fam` 汇总** (105, Micro) | MAE ↓ / RMSE ↓ / R² ↑ / Top-1% ↑ | `10.039 / 29.204 / 0.6095 / 0.2119` | `9.238 / 26.565 / 0.6759 / 0.3323` | `9.957 / 28.588 / 0.6250 / 0.3264` | `9.528 / 27.330 / 0.6576 / 0.3270` | **`8.757 / 24.704 / 0.7206 / 0.4071`** | `9.147 / 25.958 / 0.6900 / 0.3871` |
| **`test_3fam` 汇总** (Family Macro) | MAE ↓ / RMSE ↓ / R² ↑ / Top-1% ↑ | `9.160 / 25.856 / 0.6378 / 0.2637` | `8.503 / 23.827 / 0.6887 / 0.3639` | `9.131 / 25.510 / 0.6467 / 0.3627` | `8.796 / 24.670 / 0.6661 / 0.3506` | **`8.110 / 22.306 / 0.7270 / 0.4192`** | `8.424 / 23.326 / 0.7009 / 0.4102` |
| **`val_2fam` 汇总** (79, Micro) | MAE ↓ / R² ↑ / Top-1% ↑ | `3.171 / 0.7578 / 0.4723` | `3.142 / 0.7679 / 0.4860` | `3.129 / 0.7616 /` **`0.4980`** | `3.136 / 0.7660 / 0.4863` | `3.189 /` **`0.7732`** `/ 0.4817` | **`3.134`** `/ 0.7731 / 0.4927` |

- **汇总配对统计（`test_3fam` `105` 个未见测试布局，20,000 次配对 Bootstrap）**：
  - **`CD_c64_proj` − `B`（纯图基线）**：MAE **`-1.1686 ps`**（`[-1.3258, -1.0222]`，`105/105` 全胜），RMSE `-3.7964 ps`（`105/105`），R² **`+0.0910`**（`105/105`），Top-1% 召回 **`+16.40%`**（`104/105` 胜）。
  - **`CD_c64_proj` − `C`（仅 11 通道物理栅格）**：MAE **`-0.4197 ps`**（`[-0.4742, -0.3680]`，`104/105` 胜），RMSE `-1.5635 ps`（`105/105`），R² **`+0.0375`**（`105/105`），Top-1% 召回 **`+5.80%`**（`81/105` 胜；其中在 `nvdla-large` 上 `24/24` 全胜且 `+7.23%`，在 `openc910-1` 上 `46/46` 全胜且 `+9.83%`）。
  - **`CD_c64_proj` − `D_c64` / `D_all`（未投影冻结特征）**：对 `D_c64` MAE **`-1.1826 ps`**（`105/105` 全胜）、R² `+0.0846`（`105/105`）；对 `D_all` MAE **`-0.7359 ps`**（`105/105` 全胜）、R² `+0.0601`（`105/105`）。
  - **`E_cd_gen` − `CD_c64_proj`（生成拥塞图是否进一步有效）**：虽然 `E_cd_gen` 稳定胜过 `B`（`105/105`）和 `C`（MAE `80/105`、Top-1% `100/105`），但在 `test_3fam` 上相对 **`CD_c64_proj` 退步**（MAE `+0.3568 ps`，仅 `3/105` 胜；`nvdla-large` `0/24` 胜、`openc910-1` `0/46` 胜），仅在较接近训练集尺寸的 `nvdla-small`（Top-1% `32/35`）与同族 `val_2fam` 上有优势。

*(机器可读汇总指标详见 [`reproduction/timing/phase3_multifamily/`](../reproduction/timing/phase3_multifamily/)、[`reproduction/timing/phase3_fusion_ext/`](../reproduction/timing/phase3_fusion_ext/) 与 [`reproduction/timing/phase3_all_n14_families/`](../reproduction/timing/phase3_all_n14_families/)。)*

---

## 3. 使用的数据集、模型权重与参考来源

> 仓库内不上传大型 `.tar.gz`、`.pt` 权重、`.npy` 栅格或 `.npz` 预测二进制文件，全部原始输入可通过以下固定版本链接重新获取与校验（国内服务器下载使用 `HF_ENDPOINT=https://hf-mirror.com`）。

| 类别 | 资源名称 | 固定版本 / Commit / Revision | 链接 | 本项目用途 |
| :--- | :--- | :--- | :--- | :--- |
| **基线仓库** | `kiranthorat3/CLDRoute` | `383281f9f7eca0f037d511a24749dca6cdd74837` | [GitHub](https://github.com/kiranthorat3/CLDRoute/tree/383281f9f7eca0f037d511a24749dca6cdd74837) | 原始 VAE/ControlNet 架构、`data/splits/` 与特征通道协议 |
| **预训练权重** | `kiranthorat/CLDRoute` | 官方发布（见各报告 SHA-256 记录） | [HuggingFace Model](https://huggingface.co/kiranthorat/CLDRoute) · [HF-Mirror](https://hf-mirror.com/kiranthorat/CLDRoute) | 冻结/微调 N14 & N28 Congestion ControlNet (`ldm_Cong_control_best_gen.pt`) 与 `vae_Cong_best_ldm.pt` |
| **物理栅格数据集** | `kiranthorat/CLDRoute-dataset` | `baf74afb63b8a0e82d378bf859be6ddab0bac596` | [HuggingFace Dataset](https://huggingface.co/datasets/kiranthorat/CLDRoute-dataset/tree/baf74afb63b8a0e82d378bf859be6ddab0bac596) · [HF-Mirror](https://hf-mirror.com/datasets/kiranthorat/CLDRoute-dataset/tree/baf74afb63b8a0e82d378bf859be6ddab0bac596) | N14（11 通道）/ N28（去第 6 通道留 10 通道）拥塞输入栅格 `input.npy` |
| **N14 时序数据集（全部 8 族）** | `CircuitNet/CircuitNet` (`CircuitNet-N14/timing_features` & `graph_features`) | `df74f33e302f927bf0548dc0d7936ca43b634f2a` | [Timing Features](https://huggingface.co/datasets/CircuitNet/CircuitNet/tree/df74f33e302f927bf0548dc0d7936ca43b634f2a/CircuitNet-N14/timing_features) · [HF-Mirror Timing](https://hf-mirror.com/datasets/CircuitNet/CircuitNet/tree/df74f33e302f927bf0548dc0d7936ca43b634f2a/CircuitNet-N14/timing_features) · [HF-Mirror Graph](https://hf-mirror.com/datasets/CircuitNet/CircuitNet/tree/df74f33e302f927bf0548dc0d7936ca43b634f2a/CircuitNet-N14/graph_features) | 训练 `zero-riscy`/`RISCY`/`RISCY-FPU`；验证 `Vortex-small`/`Vortex-large`；测试 `nvdla-small`/`nvdla-large`/`openc910-1`（Item 2 新拉取 4 个档案及 SHA-256 见 [`timing_download.json`](../reproduction/timing/phase3_all_n14_families/timing_download.json)） |
| **N28 时序镜像（试配/冒烟）** | `sylcjl/circuitnet` & 官方 Baidu 分享 | `181814720a0b91ccfb71b01f2df5780b1dd1cff4` | [HF-Mirror `sylcjl/circuitnet`](https://hf-mirror.com/datasets/sylcjl/circuitnet/tree/181814720a0b91ccfb71b01f2df5780b1dd1cff4) · [CircuitNet 官方下载页](https://circuitnet.github.io/intro/download.html) | Phase 0–2 N28 单布局试点（含 `7100-zero-riscy-a` 全三件套及 `-a` 族目录核查） |
| **CircuitNet 上游代码与文档** | `circuitnet/CircuitNet` & CircuitNet 2.0 论文 | `41ade1d7e913a418b4495b6b13630b26b0ff7279` | [GitHub](https://github.com/circuitnet/CircuitNet/tree/41ade1d7e913a418b4495b6b13630b26b0ff7279) · [Net Delay 教程](https://circuitnet.github.io/tutorial/experiment_tutorial.html#Net_Delay) · [Timing 格式说明](https://circuitnet.github.io/feature/timing%20features.html) · [ICLR 2024 论文](https://proceedings.iclr.cc/paper_files/paper/2024/file/464917b6103e074e1f9df7a2bf3bf6ba-Paper-Conference.pdf) | 上游 `net_edges` 字段/单位（`ns`）、`build_graph.py` 与零值语义核对 |
| **CLDRoute 原论文** | *CLDRoute: Conditional Latent Diffusion...* | arXiv `2607.16674v1` | [arXiv HTML](https://arxiv.org/html/2607.16674v1) | 多尺度 ControlNet 与通道物理意义（Table 2） |

---

## 4. 已闭环与仍留探索前沿说明

以下清单根据最新完成情况更新：§4.1 边界消融与 §4.2 方案 Phase 4 & §8 全部三项核心扩展均已完成代码实现、全族实测与报告归档。

### 4.1 首版“边级延时预测”及边界消融完成情况

- **已补完环节（Item 1 – Item 4 + Boundary Ablations 全部关闭）**：
  - ✅ **N14 全未见测试/验证族扩展**：已完成 `Vortex-large`（31）、`nvdla-large`（24）、`openc910-1`（46）下载与评测，全部 8 个 N14 设计族均已纳入正式基准；
  - ✅ **融合结构优化与瓶颈突破**：`C + D_c64`（`CD_c64`）、分尺度 `LayerNorm` + 瓶颈投影（`D_c64_proj` / `CD_c64_proj`）与可微调 `CD_c64_ft` 已完成 3 种子评测；
  - ✅ **Group E 验证**：已完成官方 DDIM 拥塞均值/方差图导出器（`src/timing/export_maps.py`）与全家族 `E_cd_gen` 对照；
  - ✅ **N14 全量 `5,069` 去重训练扩训（3 随机种子 `42, 43, 44`）**：验证流式预处理（`0.0` 等价误差）并完成 `B` / `C` / `CD_c64_proj` 全 5 族 3 种子统计，实证 `positive_delay` 上 `CD_c64_proj` 5/5 族第 1（见 [`phase3_full5080_report.md`](timing_reports/phase3_full5080_report.md)）；
  - ✅ **N28 `753` 样本 3 折 LOFO 与真 `DEF-place` 引脚消融**：完成 `753` 组 `-a` 样本 LEF+DEF 重建与双阶段共享边配对实验，实证在真实 placement 引脚下 `CD_c64_proj` 仍大幅领先且超越 post-route 基线（见 [`n28_757_lofo_report.md`](timing_reports/n28_757_lofo_report.md)）；
  - ✅ **Phase 3 边界消融（4 轨完成，见 [`phase3_boundary_ablation_report.md`](timing_reports/phase3_boundary_ablation_report.md)）**：① 完成 `N28 753` + `N14 256` 去 `GR/eGR` 通道剥离与 `PlaceCNN_c64_proj`；② 验证 `--clamp-fanout` 治愈 Group A 在 `Vortex-large` 的灾难性外推；③ 实证早期 STA `d_place` + 有符号 `asinh` 残差将 `CD_c64_proj` 在 N14 全 5 族推升至 `R² > 0.79`（`0.7906–0.8090`）；④ 实证 `--zero-gate`/`mask_all_zero` 恶化长训 `all_zero`，而 `--clamp-fanout` / `--clamp-geom` 完全治愈 `Vortex-large`（`R² 0.8095 / AZ 0.218 ps`）并将 `nvdla AZ` 压降 `3.8×–4.4×`。

### 4.2 “后续扩展阶段（Phase 4 & §8）”全部 3 项已完成基线闭环（[`phase4_extensions_report.md`](timing_reports/phase4_extensions_report.md)）

1. ✅ **Endpoint Setup Slack、WNS/TNS 与闭环优化代理（§7 阶段 4 & §8.1 · [`src/timing/phase4_closure.py`](../src/timing/phase4_closure.py)）**：
   - 基于 CircuitNet `FF/Q → FF/D` 拓扑波次图实现 `wire_only` 与 `14nm FO4 cell_proxy` 双口径静态传播（arrival `ρ = 0.973–0.988`）及 `25%` 关键路径减延干预代理（`CD_c64_proj` 在 `nvdla-large` 与 `openc910-1` 取得 `8.25%` 与 `11.75%` WNS 收益）。*未覆盖物理工具链外延*：原始归档不含 Liberty `.lib` 与 SDC，故真实 OpenROAD/OpenSTA physical re-synthesis 需外部 PDK 接入。
2. ✅ **256×256 时序风险图与 `task=timing` ControlNet（§8.2 · [`src/timing/phase4_risk_map.py`](../src/timing/phase4_risk_map.py)）**：
   - 完成全量 `5,253` 张 P95 风险图导出、`TimingVAE`（重建 `ρ = 0.875–0.892`）、`DeterministicRiskUNet` 与 `TimingControlNet` (`DDIM-50`, N=4) 全 5 族评估，实证纯 2D 栅格图因缺网表扇出拓扑而显著弱于图边预测（`DetRiskUNet ρ 0.235–0.396`）。
3. ✅ **分位数延时不确定性与 Split CQR + 路径 CI（§8.3 · [`src/timing/phase4_uncertainty.py`](../src/timing/phase4_uncertainty.py)）**：
   - 实现单调 `P10/P50/P90` 分位数回归、`Vortex-small` 验证集 Split CQR 校准与相关性蒙特卡洛路径 CI；全 5 族评测显示 `CD_quantile_gen`（叠加生成拥塞方差图）校准覆盖率稳定达 **`79.0%–82.1%`** 并大幅挽救 `Top-1%` 关键尾部覆盖（`nvdla-large 2.7%→26.2%`, `openc910-1 0.4%→31.3%`）。

### 4.3 Phase 5 Plan B（统一强主模型、外部 SOTA 正交矩阵与 Path-Level Split CQR · [`phase5_unified_plan_b_report.md`](timing_reports/phase5_unified_plan_b_report.md)）

1. ✅ **统一主模型 `Unified_HeteroDAG`（[`src/timing/hetero_dag_model.py`](../src/timing/hetero_dag_model.py) · [`src/timing/unified_timing.py`](../src/timing/unified_timing.py)）**：结合 `net_edge + cell_edge` 20 波 `[mean, max, attn]` 传播、NNLS `Elmore`（`gate_src_port=True`）有符号残差、空间交叉注意力与 `[P10, P50, P90]` 联合头，在 N14 `256` 3 种子跨全 5 族实现零负 R² 与 `AZ <= 0.28 ps`（`test_3fam` 3 种子宏均值 `MAE 7.470 ps / R² 0.7677 / Top-1% 45.19%`，`cond_full s42` `R² 0.7818`，`openc910-1 R² 0.8088`）。
2. ✅ **外部文献 SOTA 正交对照与 CircuitNet `80/20`（[`src/timing/external_baselines.py`](../src/timing/external_baselines.py)）**：`CircuitNet2GNN`、`TimingGCN` 与 `PreRoutGNN` 在 N14 `256` 跨 5 族、CircuitNet `80/20`（`88` 测试布局：`TimingGCN+cond_gen` 线性 `R² 0.8959`、`log1p R² 0.9747`、`Unified+cond_gen` `Top-1% 58.92%`）及 N28 `753 DEF-place` 3 折 LOFO（`PreRoutGNN+cond_full R² 0.7207`、`TimingGCN+cond_full R² 0.7120 / Top-1% 73.66%`、`Unified+cond_full R² 0.7163`）均取得 100% 一致的 CLDRoute 空间正交增益。
3. ✅ **分跳路径级 Split CQR 与 §8.1 复评（[`src/timing/path_cqr.py`](../src/timing/path_cqr.py) · [`reproduction/timing/phase5_unified/aggregated/`](../reproduction/timing/phase5_unified/aggregated/)）**：`Vortex-small` 同域路径级 80% 覆盖率达 **`87.0%–88.8%`**，`few_shot_3` 仅用 3 个目标布局使 `Vortex-large` / `nvdla-large` 恢复至 `92.8% / 88.3%`（`Unified`）与 `98.4% / 90.7%`（`P4_v2`）。
