# DiffTiming（CLDRoute 时序迁移扩展）全阶段研究与 `P0–P2` 多种子闭环综合评估报告
### （`Phase 0 → Phase 5 Plan B → Unified-V2 → Step 1–5 P0–P2 多种子收官` · 2026-12-26 终版）

> **文档目的**：整合项目立项以来**从头至尾的全部研发脉络与实验事实**——涵盖 **第一部分（`Phase 0` 至 `Unified-V2` 主线演进）** 与 **第二部分（`Step 1–5` 针对投稿前审核意见的全部 `P0–P2` 多种子闭环）**。所有数据结构、样本量与量化指标均直接核对自集群原始 `timing_summary.json`、本地汇总 CSV 与专项分报告，已按投稿前审核建议逐项修正表述与口径（`c64` 维度、`9.90×` 样本效率、`nvdla-small` 开发暴露披露、N28 `1,065` 样本账、`Unseen-3` 配对 Bootstrap 与 `14nm FO4` 代理边界）。

---

## 第一部分：前置研究全脉络、数据契约与核心架构演进（`Phase 0 → Unified-V2`）

### 一、全生命周期实验演进总览（`Phase 0 → Unified-V2 → P0–P2`）

| 研发阶段 | 核心科学问题与里程碑 | 数据规模与阶段契约 | 关键架构 / 方法演进 | 核心实证结论与边界 | 对应专项报告 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`Phase 0`** | N28 资产摸底与图-栅格坐标系对齐 | N28 pilot 19 组 + 全三联体 `ID 7100` (`124,047` arcs) | `XY/no-flip` 坐标方向核验；`RUDY_pin` 相关性校验 | `XY/no-flip` 最优（`RUDY_pin ρ=0.735–0.855`）；确定 CLDRoute 官方 val/test 无 timing label | [`phase0_feasibility_report.md`](phase0_feasibility_report.md) |
| **`Phase 1`** | 端到端原型链路与特征对齐基线 | `ID 7100` (`17,349 train / 5,406 val` WCC 切分)；N14 下载估算（8 组 `202.92 GiB`） | [`src/timing/`](../../src/timing/) 初版：`Group A`（纯几何 MLP）vs `Group B`（双向时序图网） | 80-step smoke 上 `B`（`0.999 ps / R² 0.8035`）优于 `A`（`R² 0.6801`）；重算误差 `3.33e-16` | [`phase1_proto_report.md`](phase1_proto_report.md) |
| **`Phase 2`** | N14 三阶段数据解耦与冻结特征等价性验证 | `Vortex-small`（96 套布局，`~304,945` route arcs）+ N28 `ConditionerExtractor` | 冻结 `MultiScaleConditioner` (`fp32`) + 沿弧 L 形路径双线性采样器 | `fp32` 与官方 `ddim_sample` **`max_abs_diff = 0.0`**；N28 smoke 中 `C/D_c64` 优于纯图 `B` | [`phase2_n14_verify_report.md`](phase2_n14_verify_report.md) |
| **`Phase 3A`** | N14 首组跨设计族（未见 `nvdla-small`）基线与暴露缺陷 | `96 zero-riscy train / 48 Vortex-s val / 35 nvdla-s test`（`26.5M` route arcs） | `Group A / B / C / D_c64 / D_all / D_shuffled` | `Group A` 出现 `fo=13,652` 灾难爆炸（`MAE 2200.3 ps`）；`D_c64` 发生高维特征淹没 | [`phase3a_zeroriscy_report.md`](phase3a_zeroriscy_report.md) |
| **`Phase 3 Fusion (Item 1)`** | 解决高维冻结特征淹没并验证 DDIM 生成特征 | `256 train / 48 val / 35 test nvdla-s`（3 seeds × 20,000 bootstrap） | **`ContextProjector`**（分尺度 LN + 瓶颈投影）与 `E_cd_gen`（`[μ_gen, σ²_gen]`） | `CD_c64_proj` (`6.0230 ps`) **`35/35`** 胜 `B/D`、`34/35` 胜 `C`；`E_cd_gen` `Top-1% 47.86%` | [`phase3_fusion_report.md`](phase3_fusion_report.md) |
| **`Phase 3 All-N14 (Item 2)`** | N14 全双验证 + 全未见三测试族系统推广 | `256 train / 79 val / 105 unseen test`（`236.2M` arcs = **`9.45 亿`标量**，3 seeds） | 固化 `B, C, D, CD_c64_proj, E_cd_gen` 跨域长线与泛化对比 | `test_3fam`: `B 10.039 → C 9.238 → CD_c64_proj 8.757 ps`（`R² .7206`, `Top1 40.71%`） | [`phase3_all_n14_sweep_report.md`](phase3_all_n14_sweep_report.md) |
| **`Phase 3 Full-5069`** | 从 `256` 扩训至 N14 全量 `5,069` 并暴露长尾边界 | **`5,069` train**（`5,080` 剔除 11 损坏）/ `5,276` 盘缓冲（`178.17 GiB`, RAM≤`11.1 GB`） | 3 seeds (`42/43/44`) 流式全量训练 `B / C / CD_c64_proj` | 正非零 `Pos R²` `CD_c64_proj` 5/5 族 #1；暴露长训 `all_zero` `120–448 ps` OOD 尖峰 | [`phase3_full5080_report.md`](phase3_full5080_report.md) |
| **`N28 753 LOFO`** | 真实 `DEF-place` 纯布局引脚重建与 3 折留一族测试 | N28 `753` 组（`RISCY-a 274 / FPU-a 189 / zero-a 290`，共有弧 `98.3M`） | `LEF OBS` + `NDA 1.5×` 坐标修复（pin 误差 `p50=0.00 µm`）+ 3-fold LOFO | `DEF-place CD_c64_proj` (`4.529 ps / .7038 / 72.82%`) 超越未来 `post_route B/C` | [`n28_757_lofo_report.md`](n28_757_lofo_report.md) |
| **`Phase 3 边界消融`** | 四轨道消融：纯布局去 GR、扇出截断、Early-STA 残差与 `AZ` 根治 | Track 1–4 分别覆盖 N28 `753` 与 N14 `256/5069` | `cond_nogr_mask`、`PlaceCNN`、`max_fo=324` 截断、`d_place+asinh`、`--clamp-fanout/geom` | N28 纯布局可行；N14 大核去 GR 致 `Top-1%` 跌 `15 pp`；`clamp` 根治 `5,069` `AZ` | [`phase3_boundary_ablation_report.md`](phase3_boundary_ablation_report.md) |
| **`Phase 4`** | 二期扩展：端点关闭代理、空间风险图谱与分位不确定性 | §8.1 (`10`/fam)、§8.2 (`5,253` P95 risk maps)、§8.3 (`256` CQR + MC path) | `TimingVAE` / `DetRiskUNet` / `CD_quantile_gen` + Split CQR | §8.1 WNS Gain `nvdla-l 8.25%`；2D 图直预弱（`ρ≤0.396`）；CQR 仅救回近半 `Top-1%` 覆盖 | [`phase4_extensions_report.md`](phase4_extensions_report.md) |
| **`Phase 5 Plan B`** | `Unified_HeteroDAG V1` 与 3 篇外部图模型 SOTA 正交对决 | `N14 80/20` + `N14 256` + `N28 753` | `CircuitNet2GNN / PreRoutGNN / TimingGCN` 正交注入 `+cond_full/+gen` | CLD 外挂 **10/10 组全胜**；V1 长线强劲但短线 MAE 落后（`5.248 vs 4.396 ps`） | [`phase5_comparison_and_conclusions.md`](phase5_comparison_and_conclusions.md) |
| **`Unified-V2`** | 混合异构主干、门控全局节点与 `detach()` 双头解耦 | 全面覆盖 `80/20`、`N14 256`、`N28 753` 与 `Full-5069`（RSS `3.8–5.0 GiB`） | `HybridAgg [mean,max,log1p_sum,attn]` + `--vnode-gate` + 梯度隔离 | `80/20 Top1 59.62%`；`Full-5069 All-5 5.075 / .8046`、`AZ` 压低 **`10.3×`**；引出 `P0–P2` | [`unified_v2_comparison_and_conclusions.md`](unified_v2_comparison_and_conclusions.md) |
| **`Step 1–5 (P0–P2)`** | 投稿前最严苛补强与多种子全闭环：`4,688` 等量预训练、四架构 `Full-5069` 3-seed、`P2-1` `48/48` + `draw_r1/r2`、N28 3-Fold `45/45` 孤岛与 `A1` 全量复验 | 参见下文第二部分全表（`6,798` 样本审计 · `18/18` 外部全量 · `45/45` N28 孤岛 · `48/48` 学习曲线 · `12/12` 重抽样） | `VAE/LDM_4688` 等量重训、`SupCond` 同构对照、`G0–G3` 2×2、V2 `A0–A3` 拆解与 `A1 Full-5069` | 等量 `4,688` 下 `CLD` 全 4 档 MAE 胜 `SupCond`；`Full-5069` 四架构均获显著正交提分；确立 `9.90×` 下游标注效率与 `DiffTiming-Fast (+cond_full)`；界定近域/跨域边界 | 见本文**第二部分** |

---

### 二、基础数据资产、双模态数据结构与 `Phase 0–2` 验证

1. **原始跨工艺物理版图资产与坐标对齐契约（`Phase 0–2`）**：
   - **N28 官方与补充资产（[`phase0_feasibility_report.md`](phase0_feasibility_report.md)）**：CLDRoute 公开 N28 拥塞划分为 `7,872 train / 1,248 val / 1,122 test`（官方 val/test 无 timing pin）；先导核验包含 `19` 组样本及完整三联体 `ID 7100`（`124,047` 条 `driver → sink` 互连弧，`17,349 train / 5,406 val` 弱连通分量切分）。经 `ID 1 / 3880 / 7100` 空间自检，确认 **`XY/no-flip`** 坐标映射到 `[256, 256]` 拥塞网格与 `RUDY_pin` 相关性最高（Spearman `0.735–0.855`）。
   - **N14 时序发布全量盘点与三阶段解耦（`Phase 1–2`）**：N14 原始发布包含 `8` 个设计族归档、`14` 个数据对象（总量 `202.92 GiB`，理论上界 `10,368 train / 170 val / 260 test`）。在 `Vortex-small`（`96` 组 × `place/cts/route` + `84 cong` + `94 drc`，抽样单图 `~304,945` / `296,607` route arcs）上验证：`pin_positions` 的 GCell 末 4 列在 N14 全为零占位，`XY/no-flip` 与 `RUDY_pin` Spearman 为 `0.594–0.708`。
   - **早期回归标签契约与等价性审计**：
     - 复现 CircuitNet 官方 DGL 契约 `ln(delay_ns + 0.0001) + 9.211` 时，反向还原重算数值误差仅 **`3.33e-16`**；后统一采用 `4` 通道物理单位（`early_rise, late_rise, early_fall, late_fall`）。
     - 在 `ID 7100` `80-step` Adam 烟测中：纯几何 `Group A` 仅达 `val R² = 0.68013`（raw `0.77692`），双向图 `Group B` 达 `MAE 0.999 ps / R² 0.80351`（raw `1.225 ps / 0.80518`）。
     - `ConditionerExtractor`（`fp32` 冻结 `MultiScaleConditioner`）在 N28 `[1, 10, 256, 256]` 与 N14 `[1, 11, 256, 256]` 的 `raw / c64 / c32 / c16` 全尺度张量上与官方 `ddim_sample` 逐元素对齐，**`max_abs_diff = 0.0`**（冷启动单图特征提取 `184.3 ms`）。在 GPU 1 N28 smoke 中，接入空间栅格后较 `B`（`0.999 / .8035`）提升至 `C`（`0.964 / .8218`）与 `D_c64`（`0.984 / .8221`，`D_all` `Top-1% 35/55`）。

---

### 三、`Phase 3`：跨设计族基线、融合消融、N14 全 5 族扩展与 `Full-5069`

#### 3.1 `Phase 3A`：首组未见跨设计族基准与两大关键问题发现（`zero-riscy 96 → Vortex-s 48 → nvdla-s 35`）
- 数据规模：从 `zero-riscy`（`31.59 GiB`, `3,456` IDs, `2,970` 张含拥塞输入）按配对条件抽 `96` 张训练、`48` 张 `Vortex-small` 验证、`35` 张全未见 **`nvdla-small`** 测试（共 `26.5M` route arcs = `106M` 有效标量）。
- 实测规律（`route → route`）：
  1. **纯几何模型遇到大扇出彻底崩塌**：`Group A` 在未见 `nvdla-small`（最大扇出高达 `fo = 13,652`）发生灾难性外推爆炸（`MAE = 2,200.3 ps`，全零延时弧误差 `AZ = 42,505.9 ps`）；
  2. **未投影直拼触发维度淹没**：`B`（`7.115 / .6390 / 30.5%`）、`C`（`7.107 / .6368 / 25.9%`）、直接拼接 64 维冻结 `D_c64` 反而恶化至 `7.237 / .6145 / 32.8%`，`D_all`（`7.042 / .6374 / 36.1%`）与随机打乱通路对照 `D_shuffled`（`7.072 / .6348 / 34.5%`）之间点误差仅差 `-0.030 ps`（`D_all - C = -0.065 ps`），证明**不经归一化瓶颈直拼高维冻结卷积特征会导致原始物理几何被淹没**。

#### 3.2 `Phase 3 Fusion (Item 1)`：`ContextProjector` 破局与 DDIM 生成均值/方差对照（`nvdla-s 35` · 3 seeds）
- 面向问题 2 引入 **`ContextProjector`**（分尺度 `LayerNorm` 消除 `raw` 与 `c64` 量级差 + 64 维压缩瓶颈），在 `256 train / 48 val / 35 test nvdla-small` 上以 `3 seeds (17, 42, 2026)` × `20,000` 次配对 Bootstrap 检验：
  - **`CD_c64_proj`**（`135,324` 参数）：取得 **`MAE = 6.0230 ± 0.0633 ps / R² = 0.7609 ± 0.0098`**，在 **35/35** 版图胜过 `B`（`6.3324`）、`D_c64`（`6.4563`, `-0.4333 ps`）与 `D_all`（`-0.4115 ps`），在 **34/35** 版图胜过纯栅格 `C`（`6.1403`, `ΔMAE = -0.1173 ps`, 95% CI `[-0.1325, -0.1020]`），且在 **35/35** 上显著优于空间平移错位对照（`-0.2629 ps`）。
  - **可微调 vs 冻结**：可微调分支 `CD_c64_ft`（耗时 `626.8s` vs 冻结投影 `274.9s`）MAE 为 `6.0542 ps`，仅 `10/35` 胜过 `CD_c64_proj`（反过来后者 `25/35` 胜 `-0.0313 ps`），说明端到端微调在小样本跨域下不仅 2.3× 耗时且易过拟合。
  - **引入生成式扩散输出 `E_cd_gen`（`137,676` 参数）**：`MAE = 6.0940 ps`（仍 `35/35` 显著优于空间打乱 `-0.3512 ps`），**在未见 `nvdla-s` 上刷出最高极端长尾召回 `Top-1% = 47.86 ± 1.94%`**（`32/35` 高于 `CD_c64_proj`；长线 Top-1% `24.23%`、高扇出 `33.80%`）。

#### 3.3 `Phase 3 All-N14 Sweep (Item 2)` & `Stage 2 Full-5069`（N14 全 5 族泛化与大规模隐忧暴露）
- **`Item 2` N14 全面扩展（[`phase3_all_n14_sweep_report.md`](phase3_all_n14_sweep_report.md)）**：同用 `256` 训练集与 `48 val_s`，推演至 **`79` 张双验证集（`Vortex-s/l`）+ `105` 张全未见 3 测试族（`nvdla-s 35 / nvdla-l 24 / openc910-1 46`，总测试弧 `236.2M` = `9.45 亿`标量，3 seeds `17, 42, 2026`）**：
  - `nvdla-large`（24 图）：`B` `7.762 / .581 / 21.8%` → `C` `7.312 / .635 / 32.2%` → **`CD_c64_proj` `6.911 / .688 / 39.5%`**（**24/24** 胜 `B/C/D`，`E_cd_gen` `7.141 / .652 / 36.0%`）；
  - `openc910-1`（46 图，超大规模跨核）：`B` `13.384 / .599 / 15.1%` → `C` `12.055 / .680 / 31.0%` → **`CD_c64_proj` `11.396 / .724 / 40.8%`**（**46/46** 胜 `B/C/D`，`E_cd_gen` `12.037 / .693 / 39.1%`）；
  - **`test_3fam` 105 图宏均值**：`B 10.039/.6095/21.19%` → `C 9.238/.6759/33.23%` → **`CD_c64_proj 8.757 / .7206 / 40.71%`**（对 `B/D` **`105/105`** 胜，对 `C` **`104/105`** MAE 胜出）。
- **`Stage 2 Full-5069`（[`phase3_full5080_report.md`](phase3_full5080_report.md)）**：完成从 `5,080` 候选中剔除 `11` 个损坏 `RISCY` 样本（并记录 `13` 处 filler swap）的真全量 **`5,069`** 训练（`5,276` 盘缓存 `160.12 GiB layouts + 18.05 GiB cond`，`max_abs_diff = 0.0`，峰值内存控于 `≤11.1 GB`），在 `42/43/44` 3 种子上验证：`CD_c64_proj` 的正向非零 **`Pos R²` 在全部 5/5 族排第一**（`0.7702 / 0.8116 / 0.7921 / 0.7119 / 0.7975`），`openc910-1` 总性能冲至 `9.824±0.321 ps / R² 0.7971±0.0188 / Top1 41.82%`；**但同时如实暴露核心故障**：在 `~76k` 长步数与 `zero_policy=keep` 下，`2/3` 种子在未见 `nvdla` 的零延时弧出现 `120–448 ps` 的 `all_zero` OOD 畸高尖峰。

---

### 四、N28 `753 DEF-Place` 3 折 LOFO 与 `Phase 3` 四轨道边界消融

1. **N28 真实纯布局 `DEF-Place` 3 折 LOFO（[`n28_757_lofo_report.md`](n28_757_lofo_report.md)）**：
   - 因公开 N28 `-b` 子集无任何 timing 数据，实际可配对 N28 共 **`753` 组**（`RISCY-a 274 / RISCY-FPU-a 189 / zero-riscy-a 290`）；经 LEF `OBS`（`506` 对）与 NDA `1.5×` 缩放校准，将宏单元引脚对齐误差压至 **`p50 = 0.00 µm`**，`753/753` 版图的 `DEF-place RUDY_pin` Spearman 相关达 **`0.833–0.858`**（甚至高于 `post_route` `0.802–0.841`）。
   - 在配对共有 **`98,311,375` 条弧**（占总弧 `83.3%`）上跑 3 折留一设计族（LOFO）验证：**仅看布局阶段引脚位置的 `DEF-place CD_c64_proj`（`4.529 ps / R² 0.7038 / Top-1% 72.82%`）** 不仅全面超越同阶段 `place B`（`5.384 / .6497 / 68.74%`）和 `place C`（`4.969 / .6543 / 70.86%`），甚至跨阶段击败了偷看未来布线后拓扑的 `post_route B`（`5.082 / .6655`）与 `post_route C`（`4.773 / .6740`）。
2. **`Phase 3` 四轨道专项边界消融（[`phase3_boundary_ablation_report.md`](phase3_boundary_ablation_report.md)）**：
   - **Track 1（剥离 `GR/eGR` 严格布局消融）**：在 N28 `DEF-place` 上，严格屏蔽末 4 路布线拥塞的 `CD_c64_proj_nogr_mask`（`5.077 / .6787 / 71.05%`）与从头 2D `PlaceCNN_c64_proj`（`4.931 / .6694 / 71.53%`）均显著优于纯布局栅格 `C_place_only`（`5.181 / .6737`）；但在 N14 大尺度跨域核（`nvdla-l / openc910-1`）上去掉 `GR/eGR` 会导致 `Top-1%` 召回从 `39.5% / 40.8%` 断崖跌至 `24.7% / 25.4%`（`PlaceCNN` 更严重过拟合至 `16.8% / 13.6%`），清晰划定了 **N28 同规模核纯布局即可成立，而 N14 超大异构核极度依赖 `GR` 特征提供全局拥塞信息**的物理边界。
   - **Track 2（纯几何截断）**：给 `Group A` 加上 `max_fo = 324` 截断上限后，`Vortex-l` 的 `R²` 从 **`-41.19` 修复至 `+0.6582`**，`nvdla` 点误差下降 **`91×–160×`**。
   - **Track 3（Early-STA `d_place` + `asinh` 残差，`23/24 nvdla-l`）**：引入前置静态估计 `STA_d_place` 已能在 `nvdla/openc910` 给出 `R² 0.823–0.831`，在此之上学习残差 `CD_c64_proj_residual` 实现全 5/5 族 `R² = 0.7906–0.8090`（`AZ ≤ 0.256 ps`）。
   - **Track 4（`5,069` `all_zero` 尖峰根治）**：验证 `--zero-gate` 与 `mask_all_zero` **均宣告失败**（`AZ` 仍高居 `79–157 ps`）；唯有 **`--clamp-fanout/geom`** 成功治愈 `Vortex-l`（`R² 0.5370 → 0.8095`, `AZ 0.218 ps`）并将 `nvdla` 的 `AZ` 压低 `3.8×–4.4×`（`s44` 达成 5/5 族全部正 `R²`）。

---

### 五、`Phase 4` 二期能力、外部 SOTA 对决（`Phase 5`）与 `Unified-V2` 跃迁

1. **`Phase 4` 三线探索与能力界限（[`phase4_extensions_report.md`](phase4_extensions_report.md)）**：
   - **§8.1 时序闭包代理（`10`/族，`s42`）**：端点相关达 `ρ = 0.973–0.988`，`CD_c64_proj` 在 `nvdla-l` 实现 `WNS Gain 8.25%`（vs `B 0.50%`），在 `openc910-1` 领跑（`11.75% / TNS 32.87%`）。
   - **§8.2 全局 2D 关键路径风险热图（`5,253` P95 risk maps）**：3D 时序潜空间 `TimingVAE` 还原度 `ρ = 0.875–0.892`；但直接从 2D 物理图端到端预测关键路径风险的纯视觉对照极弱（`DetRiskUNet ρ = 0.235–0.396`，`TimingControlNet ρ = 0.099–0.280`），直接反证了“必须做网表图 × 空间栅格多模态耦合，不能只做 2D 图像回归”。
   - **§8.3 分位数与 Split CQR 不确定性（`256` 队列）**：`CD_quantile_gen` 在边级达成目标 `79.0%–82.1%` 的 80% 名义覆盖，并大幅抬升极难长尾 `Top-1%` 覆盖（`nvdla-l 2.7% → 26.2%`、`openc910-1 0.4% → 31.3%`），但零样本深层路径覆盖仍近 `0%`。
2. **`Phase 5 Plan B`（`Unified_HeteroDAG V1` vs 三篇外部文献 SOTA）与 `Unified-V2`（[`phase5_comparison_and_conclusions.md`](phase5_comparison_and_conclusions.md) · [`unified_v2_comparison_and_conclusions.md`](unified_v2_comparison_and_conclusions.md)）**：
   - **`Phase 5` 核心成果与 V1 短板**：构建了 `CircuitNet2GNN`、`PreRoutGNN`、`TimingGCN` 的正交外挂适配器；在 `N14 80/20`（`4/4` 胜出）、`N14 256`（`3/3` 胜出）与 `N28 753`（`3/3` 胜出）共 **10/10 组架构测试**上，叠加 CLD 空间条件全部稳定增益，同时凝练出 **5 项空间注入组件**（`ContextProjector`、L 形 9 点 `F.grid_sample`、`SpatialCrossAttnFusion + gen_var`、`cond_nogr_mask` 与无侵入插件适配器）。但 V1 主模型暴露了**短线点误差拖累**（`80/20: 5.248 vs 4.396 ps`、`N28: 4.986 vs 4.396 ps`）。
   - **`Unified-V2` 关键架构跃迁**：针对 V1 瓶颈升级 **`HybridHeteroDAGBackbone`（`[mean, max, log1p_sum, attn]` 四聚合并流）**、**`Virtual Global Node` + `--vnode-gate` 主输入端口防漂移门控**、以及 **`detach()` 双头梯度完全隔离**（`grad_check = 0.0`），并支持低内存 `Full-5069` 流式训练（`Max RSS 3.8–5.0 GiB`）：
     - **`N14 80/20`**：点误差由 `V1 5.248` 锐降至 **`4.636 ps`**、`R² 0.8919`、**`Top-1% 59.62%` 全场第一**、均值区间宽缩至 `14.44 ps`；
     - **`N28 753 LOFO`**：由 `V1 4.986` 降至 **`4.576 ps`**（将与 `CD_c64_proj` 短线差距**削去 70%**），门控 `Top-1%` 达 `73.23%`（`zero-riscy-a` 高达 `86.38%`）；
     - **`N14 256`**：总体 MAE `6.173 → 5.765 ps`（同时诚实记下在 `nvdla-s` 观测到单组 `AZ = 6.027 ps` 触发了 `--vnode-gate` 改进）；
     - **`Full-5069`**：**`All-5` 达 `5.075 ps / R² 0.8046 / Top-1% 50.03%`**，**`Unseen-3` 达 `6.379 / 0.7969 / 44.63%`**，在全部 5/5 族胜过前代 `CD_c64_proj` 且把 `AZ` **压低 `10.3×`（至 `0.375 ps`）**；Path-CQR V2 将**边级校准区间宽度**再收窄 `15.8%–22.3%`（与路径级区间分开统计），`fs3` 路径覆盖率最高冲至 `95.0%`。
   - **为何仍需进入第二部分 `P0–P2`（审稿前致命质疑清单）**：尽管 V2 已大幅领先，截至 `Unified-V2` 完成时仍遗留几大硬核审稿人潜在反驳点——① 增益到底来自“CLD 扩散预训练”还是“仅做拥塞监督预训练 (`P0-1`)”；② V2 跑在 `5,069` 而 3 篇外部 SOTA 当时只跑了 `256` (`P0-2`)；③ 数据集交集与 `nvdla-s` 调参曝光合规审计 (`P0-3`)；④ N28 即使用了 `DEF-place` 但上游 CLD 仍见过同类核 (`P0-4`)；⑤ DDIM 生成分支是否只是加了参数 (`P0-5`)，以及开销画像 (`P1-1`)、V2 内部组件真实贡献 (`P1-2`)、80/20 多种子+全量 Bootstrap (`P1-3`)、全量 §8.1 (`P1-4`) 与小样本数据效率曲线 (`P2-1`)。下文第二部分即给出这些专项的逐一实证回答。

---

## 第二部分：`P0–P2` 多种子全闭环补强实验与客观评估（`Step 1–5`）

### 六、全量补强实验执行总览与数据结构地图

#### 6.1 `P0–P2` 专项执行台账（11 项原规划中 10 项已完成全量多种子实测，`P2-2 (V3)` 按预设判定条件暂缓）

| 专项 ID | 阶段 | 实验主题 | 完成度与规模 | 核心产物 CSV（相对 `reproduction/timing/phase5_unified/`） | 详细分报告 |
| :--- | :---: | :--- | :---: | :--- | :--- |
| **`P0-1`** | Step 2B + Step 5 | 非扩散拥塞预训练对照 (`SupCond_4688`) + **`4,688` 等量 `CLD_4688` 全 4 档重训** | ✅ Phase A (`VAE/LDM_4688`) + Phase B (`256`, 3-seed) + Phase C (`512/1024`, 3-seed) + `Full-5069` (3-seed) | `step2_supervised_cond/supervised_vs_diffusion_summary.csv`<br>`step5_p0_closure/matched4688_pretrain_ablation_3seed.csv` | [`step2b_supervised_vs_diffusion_report.md`](step2b_supervised_vs_diffusion_report.md) |
| **`P0-2`** | Step 3 + Step 5 | `Full-5069` **四架构 × 3-seed** 公平基线（含外部 3 架构 `18/18` 与 V2 全臂） | ✅ **`33` 次全量运行**（V2 `15` + 外部 `18` + `cond_gen` 参考 + `A1` `3`） | `step5_p0_closure/full5069_all4arch_3seed_summary.csv`<br>`step3_p0_2_full5069_baselines/full5069_all3baselines_summary.csv`<br>`n14_5069_unified_v2/v2_full5069_summary.csv` | [`step3_p0_2_full5069_report.md`](step3_p0_2_full5069_report.md) |
| **`P0-3`** | Step 1 | 全仓划分交集、特征阶段与模型选择审计（含 `nvdla-small` 开发暴露披露） | ✅ `6,798` 样本账（13 manifest） | `audit_v2/split_manifest.csv`<br>`audit_v2/split_overlap_audit.json` | [`feature_provenance.md`](../../reproduction/timing/phase5_unified/audit_v2/feature_provenance.md) |
| **`P0-4`** | Step 3 + Step 5 | N28 **3 折双重严格孤岛 CV**（`zero-riscy-a` / `RISCY-a` / `RISCY-FPU-a` × 纯 `DEF-place`） | ✅ **`45/45`**（3 折 × 5 臂 × 3 种子 + 3 套独立重训 `VAE/LDM/SupCond`） | `step5_p0_closure/n28_3fold_island_3seed_summary.csv`<br>`step3_p0_4_n28_island/n28_island_summary.csv` | [`step3_p0_4_n28_island_report.md`](step3_p0_4_n28_island_report.md) |
| **`P0-5`** | Step 2A | `Unified-V2` 上 `gen_mean` vs `gen_var` 2×2 因子拆解 | ✅ `75` 行（3 seeds × 5 arms × 5 族） | `step2_gen_2x2/gen_factorial_summary.csv` | [`step2a_gen_factorial_report.md`](step2a_gen_factorial_report.md) |
| **`P1-1`** | Step 3 | RTX 4090 端到端耗时、显存、RSS 与 DDIM 前沿 | ✅ `20` 行 E2E + `4` 行 DDIM | `step3_p1_1_profiling/e2e_profile_gpu04.csv`<br>`step3_p1_1_profiling/ddim_step_tradeoff_gpu04.csv` | [`step3_p1_1_profiling_report.md`](step3_p1_1_profiling_report.md) |
| **`P1-2`** | Step 3 + Step 5 | `Unified-V2` 组件净增量消融（`256 A0–A3` + **`A1 Full-5069` 3-seed**） | ✅ `60` 行 (`256`) + **`3/3` `A1 Full-5069`** | `step3_p1_2_v2_ablation/v2_component_ablation_summary.csv`<br>`step5_p0_closure/full5069_all4arch_3seed_summary.csv` | [`step3_p1_2_v2_ablation_report.md`](step3_p1_2_v2_ablation_report.md) |
| **`P1-3`** | Step 3 | `N14 80/20` V2 3-seed 与 2000 次 Paired Bootstrap（含 `Unseen-3` 分族明细） | ✅ `9` 行 80/20 + `167` 行 Bootstrap | `step3_p1_3_8020/n14_8020_v2_3seed_summary.csv`<br>`step3_p1_3_bootstrap/p1_3_paired_bootstrap_summary.csv` | [`step3_p1_3_8020_and_bootstrap_report.md`](step3_p1_3_8020_and_bootstrap_report.md) |
| **`P1-4`** | Step 3 | 全量无截断 §8.1 端点时序估计 & Regret 曲线（14nm FO4 代理） | ✅ `6,736` 评估记录（`105` 独立 Unseen-3 版图）/ `214` 汇总 / `632` Regret | `step3_p1_4_full_closure/p1_4_full_closure_{per_layout,summary}.csv`<br>`step3_p1_4_full_closure/p1_4_regret_curve_summary.csv` | [`step3_p1_4_full_closure_report.md`](step3_p1_4_full_closure_report.md) |
| **`P2-1`** | Step 4 + Step 5 | `N14` 嵌套低数据效率学习曲线（`256→5069`）**3-seed** + 独立平衡重抽样 | ✅ **`48/48`**（4 档 × 4 臂 × 3 种子）+ `Full-5069` `15/15` + `cld_4688` `9/9` + **`draw_r1/r2` `12/12`** | `step5_p0_closure/p2_1_multiseed_and_resamples_summary.csv`<br>`step4_p2_1_data_efficiency/p2_1_data_efficiency_macro.csv` | [`step4_p2_1_data_efficiency_report.md`](step4_p2_1_data_efficiency_report.md) |
| **`P2-2`** | 条件延展 | `Unified-V3` 确定性/生成双流推理与知识蒸馏 | ⏸ 按预设判定条件暂缓，非投稿阻塞项 | 无（`P0-5` 已确立 `+cond_full` 零采样主用） | 见本文 **9.2 节**说明 |

---

#### 6.2 核心原始数据张量与特征阶段契约（Graph + Spatial + CSV Schema）

1. **网表图张量数据结构（[`src/timing/dataset.py`](../../src/timing/dataset.py) & [`hetero_dag_model.py`](../../src/timing/hetero_dag_model.py)）**：
   - **节点特征 `NODE_FEATURES`（11 维 float32）**：`(x, y, width, height, in_degree, out_degree, is_driver, is_sink, is_top_level, clock_name_hint, reset_name_hint)`。
   - **互连边标量 `ARC_FEATURES`（9 维 float32）**：`(dx, dy, abs_dx, abs_dy, manhattan_um, euclidean_um, driver_fanout, log_fanout, net_hpwl_um)`；另有拓扑级 `HeteroTopology` 记录 `cell_edges` / `net_edges` 及反向 DAG 拓扑波次（`up_waves` / `down_waves`）。
   - **物理先验残差与防漂移边界**：在**仅限训练集**上通过 [`fit_clamps_and_elmore`](../../src/timing/unified_timing.py) 拟合 5 维 NNLS Elmore 基线 `elmore_W`（`[L, L², L·log1p(fo), L·ds_load, hpwl]`）与几何/扇出截断上限（`N14`: `max_fanout=324`，`long_wire_um=66.53 µm` 等）、`P95` 长线/高扇出阈值（`--vnode-gate` 按主输入端口特征对虚拟全局节点广播做显式门控）。
   - **标签目标 `CHANNELS`（4 通道，单位 `ns`）**：`("early_rise", "late_rise", "early_fall", "late_fall")`，配合布尔有效掩码 `label_mask`，全仓所有主指标均以有效标量微平均后按族取宏平均（单位 `ps` = `ns × 1000`）。

2. **空间栅格与条件扩散表征数据结构（`[C, 256, 256]`）**：
   - **N14（11 通道）vs N28（10 通道）**：原始输入为 `[256, 256, 11]`（值域 `[0, 1]`），N28 通过 `CONGESTION_DROP["n28"] = (6,)` 剔除全零死通道 `macro_boundary_distance` 后为 `10` 通道；前 `7`（N14）/ `6`（N28）通道为**Placement 阶段可得需求图**（`macro_region, RUDY, RUDY_pin, cell_density` 等），末 `4` 通道为**早期全局布线 `GR_util_H/V` 与 `eGR_overflow_H/V`**。
   - **特征组合模式对比**：
     - `none`：纯网表图 + Elmore 物理残差（无空间通道）；
     - `place_cnn`：与空间栅格同输入通道的 2D ResNet（随延时任务端到端从头训练）；
     - `sup_cond`：同结构 `MultiScaleConditioner(C_feat, 128)` 接确定性 U-Net 监督回归拥塞标签后冻结提取 `c64`；
     - `cond_full`（`cld_cond_full`）：冻结 CLDRoute `MultiScaleConditioner`（`base=128`）单次前向提取 `[raw, c64]`（耗时 `3.18–3.72 ms`，仅 `1.39M` 冻结参数）。**精确张量形状说明**（核对自上游 `src/ldm_control/models.py`）：`FeatureEncoder f64` 输出 **`64 × 64 × 64`**（`base//2`），经 `ZeroConv` 映射为送入 UNet `h1` 跳跃连接的 **`c64`，维度为 `128 × 64 × 64`**（`C × H × W`, `base=128`）；沿边 9 点双线性采样后的 `[raw, c64]` 再经 `ContextProjector` 投影为 `64-d` 瓶颈特征（与前期资料中 `64-d` 投影输出区分开）；
     - `cond_gen`：在 `cond_full` 基础上叠加 `N=8` 次 DDIM 逆向去噪采样生成的 `[μ_gen, σ²_gen]`（共计 `26.37M` 冻结参数）；
     - `cond_nogr_mask`（N28 纯布局模式）：在送入 `MultiScaleConditioner` 之前用 `zero_gr_egr` 将末 `4` 路 `GR/eGR` 严格置零，下游 `raw` 仅保留纯布局 `6ch`。
   - **关键阶段区别（必须如实区分）**：N14 协议统一使用 `route` 引脚位置与含 `GR/eGR` 的全 11 通道特征（检验**未见设计族跨尺度外推**而非纯布局）；N28 753 LOFO 协议采用真实 **`DEF-place` 引脚位置**，`cond_nogr_mask` 下输入严格属于纯布局阶段。

3. **各产物 CSV 精确字段结构（Schema）清单**：
   - `split_manifest.csv`（**6,798** 行，7 列）：`manifest_name, node, family_id, sample_id, split, feature_stage, label_stage`（涵盖 `n14_5069_train: 5069`, `n28_753_usable: 753`, `n14_8020_train: 311`, `n14_256_train: 256`, `n14_8020_test: 88`, `n14_{256,5069}_val: 48`, `n14_8020_val: 41`, `Vortex-s/l/nvdla-s/l/openc910: 48/31/35/24/46`）。
   - `step2_supervised_cond/supervised_vs_diffusion_summary.csv`（**75** 行，9 列）：`seed, arm, family, mae_ps, rmse_ps, r2, top1_pct, lw_r2, az_mae_ps`。
   - `step2_gen_2x2/gen_factorial_summary.csv`（**75** 行，19 列）：基础 9 列 + `raw_cov80_pct, raw_width_ps, tail_picp_pct, tail_mpiw_ps, cqr_edge_cov_pct, cqr_top1_cov_pct, cqr_edge_width_ps, path_cqr_cov_pct, path_cqr_width_ps, path_fs3_cov_pct`。
   - `step3_p0_2_full5069_baselines/full5069_all3baselines_summary.csv`（**40** 行，11 列）：`seed, arch, spatial_mode, family, mae_ps, rmse_ps, r2, log1p_r2, top1_pct, lw_r2, az_mae_ps`；与 `n14_5069_unified_v2/v2_full5069_summary.csv`（**30** 行，含 `raw_cov80_pct, raw_width_ps`）配对。
   - `step3_p0_4_n28_island/n28_island_summary.csv`（**15** 行，14 列）：`seed, arm, spatial_mode, family, mae_ps, rmse_ps, r2, top1_pct, pos_r2, lw_r2, hf_r2, az_mae_ps, raw_cov80_pct, raw_width_ps`。
   - `step3_p1_1_profiling/e2e_profile_gpu04.csv`（**20** 行，11 列）& `ddim_step_tradeoff_gpu04.csv`（**4** 行，7 列）。
   - `step3_p1_2_v2_ablation/v2_component_ablation_summary.csv`（**60** 行，11 列）：`seed, variant, family, mae_ps, rmse_ps, r2, top1_pct, lw_r2, az_mae_ps, raw_cov80_pct, raw_width_ps`。
   - `step3_p1_3_8020/n14_8020_v2_3seed_summary.csv`（**9** 行，11 列）& `step3_p1_3_bootstrap/p1_3_paired_bootstrap_summary.csv`（**167** 行，12 列：`cohort, comparison, family, metric, n_layouts, mean_a, mean_b, delta_b_minus_a, ci95_lo, ci95_hi, wins_b_over_a, p_boot`）。
   - `step3_p1_4_full_closure/p1_4_full_closure_per_layout.csv`（**6,736** 行，20 列）、`summary.csv`（**214** 行，19 列）、`regret_curve_summary.csv`（**632** 行，8 列）。
   - `step4_p2_1_data_efficiency/p2_1_data_efficiency_macro.csv`（**60** 行，单种子 s42 旧版）& `step5_p0_closure/`（**2026-12-26 终版 4 份多种子汇总 CSV**）：
     - `full5069_all4arch_3seed_summary.csv`（**30** 行，22 列：全 4 架构 `Full-5069` 在 `Unseen-4` 与 `Unseen-3` 上的 `n_seeds, mae/r2/t1/lw/az mean±sd, s42/43/44_mae, per-family mae`）；
     - `matched4688_pretrain_ablation_3seed.csv`（**38** 行，24 列：`4,688` 等量 `CLD_4688` vs `SupCond_4688` vs `CLD_10368_ref` 跨 `256/512/1024/5069` 全 4 档）；
     - `p2_1_multiseed_and_resamples_summary.csv`（**70** 行，22 列：`256–5069` 3-seed 学习曲线 + `cld_4688` + `draw_r1/draw_r2`）；
     - `n28_3fold_island_3seed_summary.csv`（**20** 行，19 列：N28 3 折双重严格孤岛 45 runs + `MACRO_3FOLD`）。

---

### 七、`P0` 级核心立论消融：实测与客观对比

#### 7.1 `P0-1`（Step 2B + Step 5）：非扩散监督预训练 vs **严格等量 `4,688` 扩散预训练（`Phase A/B/C + Full-5069`）**

- **`N14 256` 跨表运行身份核对说明（回应审核 §5.1）**：三组名为 `N14 256` 的历史结果来自**不同运行协议与训练清单，不可合并至同一标签**：
  - `P0-1 (step2_supervised_cond)`：`6.097 ± 0.204 ps` — **15 epochs**，历史 `phase3_multifamily/train_manifest.csv`（含 `V2` + `TimingGCN` 对比）；
  - `P0-5 (step2_gen_2x2 G0_cond_full)`：`6.110 ± 0.260 ps` — **15 epochs**，独立 `G0–G3` 因子实验批次；
  - `P2-1 (step4_p2_1_data_efficiency)`：`6.310 ± 0.279 ps`（`s42 = 6.581`）— **12 epochs**，新建设计族平衡嵌套划分 `splits/train_256.csv`。
- **严格等数据量 `4,688` 预训练（`Phase A`，回应审核 §5.2）**：针对初版 `CLD_10368`（`10,368` 张）与 `SupCond_4688`（`4,688` 张）存在 `2.21×` 预训练数据量差异的质疑，在**完全相同的 `4,688` 训练对（`zero-riscy: 1,563`, `RISCY: 1,557`, `RISCY-FPU: 1,568`）+ `45` 验证对（`Vortex-small`）** 上从零重训 `VAE_4688`（`100 ep, best_ssim=0.9734 @ ep100`）与 `LDM_4688`（`100 ep, best_val=0.116786 @ ep100, best_gen=-0.0187 @ ep80`），并预提取 `cond_cache_4688`（`5,253` 张）；下游均以 `3 seeds (42, 43, 44)` 在相同配置上对齐比较（`Unseen-4`: `Vortex-l, nvdla-s, nvdla-l, openc910-1`）：

| 规模 · 轮数 · 骨干 | `none` MAE | `SupCond_4688` (`4,688`) | **`CLD_4688`（严格等量）** | `CLD_10368`（官方参考） | 等量对照 `CLD_4688` R² / LW-R² / T1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`256 · 15ep · Unified-V2`** | `6.632 ± 0.150` | `6.294 ± 0.207` (`R² .7535`) | **`5.983 ± 0.166`** | `6.097 ± 0.204` | `0.7728` / `0.5563` / `44.39%` |
| **`256 · 15ep · TimingGCN`** | — | `6.295 ± 0.110` (`R² .7332`) | **`6.049 ± 0.094`** | `6.376 ± 0.173` | `0.7446` / `0.4837` / `39.97%` |
| **`512 · 12ep · Unified-V2`** | `6.501 ± 0.196` | `5.891 ± 0.142` (`R² .7737`) | **`5.688 ± 0.035`** | `5.773 ± 0.017` | `0.7860` / `0.5850` / `46.07%` |
| **`1024 · 12ep · Unified-V2`** | `6.207 ± 0.207` | `5.577 ± 0.075` (`R² .7943`) | **`5.420 ± 0.023`** | `5.540 ± 0.104` | **`0.8015`** / **`0.6127`** / `47.19%` |
| **`5069 · 12ep · Unified-V2`** | `6.112 ± 0.115` | `5.421 ± 0.080` (`R² .8013`) | **`5.408 ± 0.155`** | `5.457 ± 0.187` | `0.8007` / `0.6062` / `48.32%` |

- **客观分析与审核裁决（重大证据升级）**：
  1. **排除了“`2.21×` 预训练数据量红利”质疑**：控制预训练样本数完全一致（`4,688` 对）后，**`CLD_4688` 在全部 4 个 N14 下游规模（`256 / 512 / 1024 / 5069`）以及 `TimingGCN` 骨干上的 3 种子 MAE 全部击败 `SupCond_4688`**——尤其在 `256`（`V2: -0.311 ps`、`TGCN: -0.246 ps`）、`512`（`-0.203 ps`）与 `1024`（`-0.157 ps`）上优势稳定且跨种子方差更小（`±0.023–0.035 ps`）。
  2. **客观记录全量收敛与子指标权衡**：到达 `Full-5069` 后，两者 MAE 差距收敛至 `0.013 ps`（`5.408 vs 5.421`），`SupCond_4688` 仍保持更低的 `AZ MAE`（`0.852 vs 2.101 ps`）与略高的 `Top-1%`（`49.84% vs 48.32%`）；官方 `CLD_10368` 在 `Full-5069` 上的 `R²`（`0.8025`）、`Top-1%`（`50.10%`）与 `LW-R²`（`0.6079`）略高于 `CLD_4688`。
  3. **为何 `CLD_4688` 甚至略优于 `CLD_10368`？** `4,688` 子集与下游 `N14` 标注池设计族分布更加对齐（`zero-riscy / RISCY / RISCY-FPU` 均衡采样），也说明早期扩散条件编码器的核心价值来自**目标本身与多尺度去噪表征质量，而非单纯堆叠无标签数量**。

#### 7.2 `P0-5`（Step 2A）：`Unified-V2` 上 `gen_mean` vs `gen_var` 2×2 因子分解

- **参数匹配控制与 3-seed 结果（`N14 256`，`Unseen-4` 均值 ± SD）**：

| 消融臂（均固定 V2 `--vnode-gate`） | MAE (ps ↓) | Linear R² (↑) | Top-1% (↑) | LW-R² (↑) | Tail-PICP (↑) | `Path-CQR / fs3` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`G0_cond_full` (`raw+c64`, 无 DDIM)** | **`6.110 ± 0.260`** | **`0.7702 ± 0.0147`** | `44.73 ± 1.31%` | **`0.5507 ± 0.0327`** | **`25.4 ± 8.5%`** | `20.8% / 66.6%` |
| `G0_matched` (`raw+c64+[0,0]`) | `6.299 ± 0.280` | `0.7622 ± 0.0127` | `43.67 ± 1.30%` | `0.5329 ± 0.0247` | `20.1 ± 1.8%` | `18.7% / 65.1%` |
| `G1_mean_only` (`+[μ, 0]`) | `6.317 ± 0.316` | `0.7607 ± 0.0200` | `44.77 ± 1.29%` | `0.5314 ± 0.0438` | `19.2 ± 4.6%` | `17.8% / 66.6%` |
| `G2_var_only` (`+[0, σ²]`) | `6.398 ± 0.250` | `0.7520 ± 0.0155` | `44.01 ± 0.66%` | `0.5093 ± 0.0323` | `17.9 ± 5.5%` | `24.1% / 63.9%` |
| **`G3_both` (`+[μ_gen, σ²_gen]`)** | `6.160 ± 0.141` | `0.7681 ± 0.0048` | **`44.85 ± 0.63%`** | `0.5437 ± 0.0067` | `21.2 ± 0.9%` | `18.7% / 65.9%` |

- **客观分析与核心裁决**：
  1. **旧版 V1 叙事的重大修正**：升级到解耦的 `Unified-V2` 后，零 DDIM 延迟的 `G0_cond_full` 在 Unseen-4 上反而在 **点误差（6.110）、Linear R²（0.7702）、LW-R²（0.5507）以及平均 `Tail-PICP`（25.4%）全面微优**，不再强依赖 100 步慢速采样即可作为默认主力推理路线 **`DiffTiming-Fast (+cond_full)`**。
  2. **`[μ_gen, σ²_gen]` 的真实机制已证伪“纯增参假说”**：参数量全等的置零对照 `G0_matched` 退化至 `6.299 ps`，单放 `μ` 或单放 `σ²` 更差（`6.317 / 6.398`），惟有 `G3_both` 协同恢复至 `6.160` 并把**跨种子标准差压缩至 `G0` 的 `1/2–1/5`**（R² std `±0.0048`，Tail-PICP std `8.5% → 0.9%`）。
  3. **坦诚局限**：即便在 `V2` 上，`Tail-PICP` 仅达 `21%–25%`（`Path-CQR` 在零样本下 `18%–24%`，需 3 张图 few-shot 校准才恢复至 `64%–67%`），绝不可宣称尾部不确定性已达到 80% 完美校准。

#### 7.3 `P0-2`（Step 3 + Step 5）：`Full-5069` 四架构 **3-Seed 全闭环** 公平对照（`18/18` 外部 + `15/15` V2 + `3/3` `A1`）

- **统一配置**：全部主配置同在 `train_verified_manifest.csv`（**`5,069` 张**，`5,080` 候选剔除 `11` 损坏样本后之真全量）上训练 `12 epochs`，统一 `3 seeds (42, 43, 44)`，并**分别列出 `Unseen-3`（`nvdla-s, nvdla-l, openc910-1`, `105` 图）与 `Unseen-4`（`+Vortex-l`, `136` 图）**：

| 架构 · 臂（`Full-5069 · 12 ep`） | 预训练数据 | `n` | **`Unseen-3`** MAE / R² / T1 / LW-R² | **`Unseen-4`** MAE / R² / T1 / LW-R² / AZ |
| :--- | :---: | :-: | :---: | :---: |
| `CircuitNet2GNN (none)` | — | 3 | `10.387±0.339` / `.2695` / `8.66%` / `-.5749` | `8.440±0.241` / `.4024` / `20.21%` / `-.2710` / `31.269` |
| `CircuitNet2GNN (+cond_full)` | `10K` | 3 | `9.446±0.482` / `.3940` / `23.83%` / `-.2740` | `7.702±0.359` / `.4974` / `32.04%` / `-.0426` / `27.673` |
| `PreRoutGNN (none)` | — | 3 | `8.343±0.345` / `.6151` / `25.62%` / `.1777` | `6.908±0.250` / `.6627` / `32.93%` / `.2924` / `10.084` |
| `PreRoutGNN (+cond_full)` | `10K` | 3 | `7.225±0.190` / `.7461` / `44.81%` / `.4820` | `5.997±0.147` / `.7638` / `48.34%` / `.5243` / `8.083` |
| `TimingGCN (none)` | — | 3 | `7.930±0.005` / `.7016` / `28.98%` / `.3720` | `6.604±0.046` / `.7239` / `36.33%` / `.4258` / `5.803` |
| `TimingGCN (+cond_full)` | `10K` | 3 | `6.711±0.213` / `.7741` / `44.40%` / `.5431` | `5.607±0.142` / `.7853` / `48.25%` / `.5706` / **`0.404`** |
| *`TimingGCN (+cond_gen, ref)`* | `10K` | 1 (`s42`) | *`6.458` / `.7915` / `44.93%` / `.5830`* | *`5.405` / `.7998` / `48.55%` / `.6032` / `0.526`* |
| `Unified-V2 (none)` | — | 3 | `7.328±0.176` / `.7428` / `36.14%` / `.4681` | `6.112±0.115` / `.7611` / `41.64%` / `.5149` / **`0.179`** |
| `Unified-V2 (place_cnn)` | — | 3 | `7.309±0.205` / `.7450` / `38.96%` / `.4737` | `6.082±0.167` / `.7631` / `43.73%` / `.5188` / `1.384` |
| `Unified-V2 (+sup_cond)` | `4,688` | 3 | `6.461±0.112` / `.7929` / `46.44%` / `.5846` | `5.421±0.080` / `.8013` / `49.84%` / `.6065` / `0.852` |
| `Unified-V2 (+cld_cond_full)` | `10K` | 3 | `6.507±0.250` / `.7949` / **`46.76%`** / `.5871` | `5.457±0.187` / `.8025` / **`50.10%`** / `.6079` / `1.641` |
| **`Unified-V2 (+cld_4688)`** | `4,688` | 3 | **`6.445±0.186`** / `.7921` / `44.51%` / `.5843` | **`5.408±0.155`** / `.8007` / `48.32%` / `.6062` / `2.101` |
| **`Unified-V2 (+cld_cond_gen)`** | `10K` | 3 | `6.463±0.084` / **`0.7960`** / `45.62%` / **`0.5889`** | `5.419±0.069` / **`0.8051`** / `49.24%` / **`0.6136`** / `0.596` |
| `Unified-V2 A1 (no-wave/no-vgate)` | `10K` | 3 | `6.521±0.042` / `.7961` / `46.13%` / `.5938` | `5.506±0.045` / `.8016` / `49.01%` / `.6110` / `1.356` |

- **客观分析**：
  1. **3-seed 正交增效全面验证**：在完全一致的 `5,069` 张训练清单与 `3` 个随机种子上，外挂 `+cond_full` 后全部 4 架构均大幅提分（`Unseen-3` 降幅）：`CircuitNet2GNN` **`-0.941 ps` (`-9.06%`, `R² +0.1245`, `T1 +15.17 pp`)**、`PreRoutGNN` **`-1.118 ps` (`-13.40%`, `R² +0.1310`, `T1 +19.19 pp`)**、`TimingGCN` **`-1.219 ps` (`-15.37%`, `R² +0.0725`, `T1 +15.42 pp`)**、`Unified-V2` **`-0.821 ps` (`-11.20%`, `R² +0.0521`, `T1 +10.62 pp`)**。
  2. **`Unified-V2` 在同配置下全面领跑**：无论 `none`（`U4 6.112` vs 次优 `6.604`）还是 `+cond_full`（`U4 CLD_4688 5.408` / `10K 5.457` vs 次优 `TimingGCN 5.607`），`Unified-V2` 均稳居第一；同时客观披露 `CircuitNet2GNN` 在 `nvdla-s/l` 上存在跨全部 3 种子的 `all-zero` 尖峰失稳（`AZ = 27.67–31.27 ps`），驱动整体 `LW-R²` 为负。
  3. **跨种子波动表述修正（回应审核 §5.6）**：`Full-5069` 下 `Unified-V2 +cond_gen` 的 `Unseen-3 R²` 跨种子**标准差**为 **`0.0009`**，对比 `cond_full` 的 **`0.0120`** 约窄 **`13.3×`**（仅基于 `n=3` 个种子，表述为跨种子 SD 收窄而非总体方差统计检验）；`AZ MAE` 在 `cond_gen` 下亦由 `2.132 ± 3.161` 降至 `0.707 ± 0.617 ps`。

#### 7.4 `P0-3`（Step 1）& `P0-4`（Step 3 + Step 5）：合规审计与 **N28 双重严格 3 折孤岛 CV（`45/45`）**

- **`P0-3` 核心核查与开发曝光披露（回应审核 §5.6）**：核实 N14 预训练与 `Unseen-3` 交集为 `0`；**如实说明 `nvdla-small` 在训练中完全未见，但早期对其 `AZ` 尖峰的观察曾启发 `Unified-V2` 增加 `--vnode-gate`（属 dev-exposed 观察，多种子重跑不能恢复其绝对盲测留出资格）**，故同时依托 `N14 80/20` 与 `N28 3-Fold` 双严格孤岛交叉核验。
- **`P0-4` 样本账透明披露（回应审核 §5.6）**：上游 N28 完整配对拥塞池共 **`9,764`** 对：
  - **`zero-riscy-a` 折**：`9,764 = 3,010`（剔除全部 `zero-riscy*`）+ `5,561`（预训练 `train_island`）+ `128`（`val_island`，抽自 `1,193` 张 `RISCY-FPU-b`）+ **`1,065`（未抽入验证集的剩余 `RISCY-FPU-b` 验证池）**；
  - **`RISCY-a` 折**：剔除 **`3,683`** 对（`-RISCY-a-` / `-RISCY-b-`），预训练 `3,949` / 验证 `128`（`LDM gen(128) MAE=0.05283 > trivial=0.03256, SSIM=0.7499`）；
  - **`RISCY-FPU-a` 折**：剔除 **`2,006`** 对（`-RISCY-FPU-a-` / `-RISCY-FPU-b-`），预训练 `5,626` / 验证 `128`（`LDM gen(128) MAE=0.03462, trivial=0.03170, SSIM=0.9054`）。
- **N28 双重严格 3 折孤岛 × 纯 `DEF-place`（屏蔽 GR/eGR）完整结果（`45/45` runs，3 seeds/折）**：

| 折（测试族） | `I0_none` | `I1_raw_place` | `I2_place_cnn` | **`I3_sup_island_nogr`** | **`I4_cld_island_nogr`** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`zero-riscy-a`** (MAE / R² / T1) | `4.962±.025` / `.6949` / `84.9%` | `4.825±.030` / `.7206` / `85.1%` | `4.884±.006` / `.7211` / `85.3%` | **`4.678±.007` / `.7281` / `85.5%`** | `4.859±.021` / `.7181` / `85.2%` |
| **`RISCY-a`** (MAE / R² / T1) | `4.747±.088` / `.7094` / `67.5%` | `4.616±.127` / `.7231` / `67.9%` | `4.762±.157` / `.7089` / `67.9%` | `4.632±.113` / `.7153` / **`68.3%`** | **`4.532±.096` / `.7244` / `68.2%`** |
| **`RISCY-FPU-a`** (MAE / R² / T1) | `6.069±.026` / `.6012` / `55.7%` | `5.970±.036` / **`.6117`** / `59.2%` | **`5.910±.053`** / `.6083` / **`61.6%`** | `5.963±.084` / `.6017` / `59.7%` | `5.948±.071` / `.6062` / `59.8%` |
| **3 折宏均值 (MAE / R² / T1 / LW-R² / AZ)** | `5.259` / `.6685` / `69.37%` / `.6119` / `.121` | `5.137` / **`.6852`** / `70.71%` / **`.6340`** / `.133` | `5.185` / `.6794` / **`71.60%`** / `.6265` / `.129` | **`5.091`** / `.6817` / `71.18%` / `.6293` / **`.114`** | `5.113` / `.6829` / `71.05%` / `.6304` / `.116` |

- **客观分析（3 折视角彻底修正单折偏置）**：
  1. **全部 3 折均验证空间上下文收益**：`I1–I4` 在 3 折宏均值上均显著击败纯图 `I0_none`（`MAE -0.074 ~ -0.168 ps`, `R² +0.0109 ~ +0.0167`, `LW-R² +0.0146 ~ +0.0221`）。
  2. **扩散 vs 监督在 N28 近域纯布局下基本打平**：早期仅看 `zero-riscy-a` 单折时曾得出 `I3_sup >> I4_cld`（`-0.181 ps`）；补齐全部 3 折后可见 **`I4_cld` 实际在 2/3 折（`RISCY-a`、`RISCY-FPU-a`）的 MAE/R² 上优于 `I3_sup`**，3 折宏均值上两者几乎打平（`I3_sup 5.091` vs `I4_cld 5.113`, `Δ = 0.022 ps`；`R² 0.6817 vs 0.6829`, `LW-R² 0.6293 vs 0.6304`），且直接输入 6ch 原始布局栅格 `I1_raw_place` 亦取得最高 `R²`（`0.6852`）与 `LW-R²`（`0.6340`）。这清晰划定了物理规律：**N28 同源近域小规模核上简单拥塞信号即已足够；扩散表征相对监督预训练的清晰胜势集中在 N14 大尺度跨架构偏移（`RISCY → nvdla / openc910`）**。

---

### 八、`P1` 级工程成本、组件解耦、统计检验与下游闭合

#### 8.1 `P1-1`（Step 3）：RTX 4090 推理延迟、显存与参数总账

- **实测环境与重点数值**（单卡 RTX 4090 `24,564 MiB`，详表见 `e2e_profile_gpu04.csv` 与 `ddim_step_tradeoff_gpu04.csv`）：
  - **参数拆分**：`Unified-V2 (none)` 可训练参数 `512,082`；`+cond_full` 为 `550,952` + 冻结 `Conditioner 1,392,592 (1.39M)`；`+cond_gen` 为 `564,774` + 全套冻结管线 `26,367,545 (26.37M)`；外置基线 `TimingGCN / PreRoutGNN (+cond_full)` 可训练 `331,994 / 336,538`。
  - **221 万弧 `openc910-1` 实测推理速度 vs 显存**：
    - `PreRoutGNN (+cond_full)`：**`1,162.0 ms`** / 峰值 `10.09 GB`（最快）；
    - `TimingGCN (+cond_full)`：**`1,212.9 ms`** / 峰值 `9.25 GB`（最省显存）；
    - `Unified-V2 (+cond_full)`：**`1,904.9 ms`**（GPU 前向 `1,744.5 ms`）/ 峰值 `12.76 GB` / Max RSS `2.56 GB`。
  - **在线特征提取开销**：`MultiScaleConditioner` 仅 **`3.18–3.72 ms`**；若开启 `N=8` DDIM 采样，在 `{10, 25, 50, 100}` 步中位耗时分别 **`0.96 s / 2.34 s / 5.68 s / 11.29 s`**（显存均 `226.5 MB`，`10` 步与 `100` 步图的平均像素 L1 仅 `5.74e-4`）。
- **客观工程约束（回应审核 §5.6）**：推理均可控制在 24G 卡上 `≤13 GB`；在**训练阶段**，`nvdla-large` 反向传播实测峰值约 **`~23.5–43 GiB`**（在 24 GiB RTX 4090 上，即使对外部 `cond_full` 基线启用 `saved_tensors_hooks` CPU 卸载——卸载 `2.6–3.7 GiB` 且耗时慢 **`2.4×`**——仍于反向重算缓冲区处触及 `21.06 GiB` 已分配 + 碎片上限），因此工程上建议优先采用 ≥32–48 GB 显卡或进一步拆分微批重算，而非推导“理论上必须 96 GB GPU”。

#### 8.2 `P1-2`（Step 3 + Step 5）：`Unified-V2` 架构组件净增量消融（`256 A0–A3` + **`Full-5069 A1 vs A3` 3-seed**）

| 消融变体（`256 · cond_full · 3 seeds`） | Unseen-4 MAE ↓ | Unseen-4 R² ↑ | Unseen-4 Top-1% ↑ | AZ MAE ↓ | rawCov80 | 单轮耗时/核 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `A0_v1`（旧 V1 架构+耦合损失） | `6.263 ± 0.151` | `0.7704 ± 0.0053` | **`46.29 ± 0.45%`** | `0.325 ± 0.193` | `75.6%` | `~58 min` |
| **`A1_v2_nowave_nogate`**（HybridAgg+VNode+detach） | **`6.055 ± 0.094`** | **`0.7708 ± 0.0062`** | `46.14 ± 0.81%` | `0.196 ± 0.041` | **`77.2%`** | **`~38 min`** |
| `A2_v2_nogate`（`A1 + WaveSweep`, 无门控） | `6.213 ± 0.258` | `0.7602 ± 0.0166` | `44.83 ± 0.28%` | **`0.188 ± 0.023`** | `76.5%` | `~49 min` |
| `A3_v2_gated`（`A2 + --vnode-gate`） | `6.110 ± 0.260` | `0.7702 ± 0.0147` | `44.73 ± 1.31%` | `0.224 ± 0.032` | `71.9%` | `~50 min` |

- **`Full-5069` 复验（`10K CLD · 12 ep · 3 seeds`）**：
  - `A1 Full-5069`（`--no-wave-sweep`, 无门控）：`Unseen-4` **`5.506 ± 0.045 ps / R² 0.8016 / T1 49.01% / LW-R² 0.6110 / AZ 1.356`**（`Unseen-3`: `6.521 ± 0.042`）
  - `A3 Full-5069`（完整 V2：`WaveSweep + --vnode-gate`）：`Unseen-4` **`5.457 ± 0.187 ps / R² 0.8025 / T1 50.10% / LW-R² 0.6079 / AZ 1.641`**（`Unseen-3`: `6.507 ± 0.250`）
- **客观分析**：小样本（`256`）下轻简版 `A1` 省时 34% 且均值最低；扩至 **`Full-5069` 全量后**，`WaveSweep + --vnode-gate`（`A3`）追回并反超 **`-0.050 ps` MAE 与 `+1.09 pp` `Top-1%`**，而 **`A1` 仍保持 `~4×` 更窄的跨种子波动与略高的 `LW-R²`（`0.6110 vs 0.6079`）**，二者分别构成速度/稳定性优先与精度/Top-1% 优先的可选配置。

#### 8.3 `P1-3` & `P1-4`（Step 3）：`80/20` 3-seed、2000 次 Paired Bootstrap（含 `Unseen-3` 分族明细）与全量 §8.1 端点闭合

- **`N14 80/20` (`88` 张 test_8020 × 3 seeds = `9/9`)**：
  - `none`: `MAE 4.971 ± 0.075 ps / RMSE 14.142 ± 0.142 / R² 0.8751 ± 0.0025 / Top-1% 57.93 ± 0.05% / LW-R² 0.7632`
  - `cond_full`: **`4.596 ± 0.051 ps / 13.077 ± 0.093 / 0.8932 ± 0.0015 / 59.95 ± 0.22% / 0.8037`** (`rawCov80 80.0%`)
  - `cond_gen`: `4.605 ± 0.087 ps / 13.114 ± 0.151 / 0.8926 ± 0.0025 / 59.83 ± 0.31% / 0.8029` (`rawCov80 80.0%`)
- **2000 次版图级 Paired Bootstrap（抽样单位 = 单张 layout，`p1_3_paired_bootstrap_summary.csv`, `167` 行）**：
  - **独立列出 `Unseen-3` 三个未见测试族的 `Full-5069 cond_full vs none (s42)` 边级 MAE 配对检验**（不再与包含验证族的 `POOLED_ALL 184` 混谈）：
    - `CircuitNet2GNN`: `nvdla-s` **`-1.226 [-1.446, -1.009]`** (`35/35, p=0.0`) · `nvdla-l` **`-0.937 [-1.037, -0.826]`** (`24/24, p=0.0`) · `openc910-1` **`-1.250 [-1.331, -1.164]`** (`46/46, p=0.0`)
    - `TimingGCN`: `nvdla-s` **`-0.112 [-0.190, -0.039]`** (`21/35, p=0.001`) · `nvdla-l` **`-1.134 [-1.229, -1.030]`** (`24/24, p=0.0`) · `openc910-1` **`-2.305 [-2.413, -2.199]`** (`46/46, p=0.0`)
    - `PreRoutGNN`: `nvdla-s` **`-0.245 [-0.565, +0.072]`** (`14/35, p=0.142`, **单族未达显著**) · `nvdla-l` **`-0.678 [-0.894, -0.456]`** (`23/24, p=0.0`) · `openc910-1` **`-2.619 [-2.731, -2.508]`** (`46/46, p=0.0`)
  - 在全部 `184` 张 `POOLED_ALL` 上（含 79 张验证族），三大外部基线 `+cond vs none` 的边 MAE 胜率为 **`155–184 / 184`**（`p_boot < 0.0005`）；**反常特例披露**：`CircuitNet2GNN +cond` 在 `nvdla-small` 的全局偏置拉高假阳性，致其池内 `viol_F1 Δ = -0.025 ~ -0.033`。
  - 在 `test_8020` 全 3 种子上，`cond_full vs none` 胜出 `70/88, 86/88, 86/88`、`cond_gen vs none` 胜出 `74/88, 77/88, 86/88`（全 `p_boot < 0.0005`）。
- **全量无截断 §8.1 端点时序估计（`6,736` 条 `版图×配置` 评估记录，对应 `105` 张独立 `Unseen-3` 版图，`cell_proxy=1` 14nm FO4）**：
  - 三大外部基线 `none`：`arr_MAE = 31.3–33.1 ps / R² = 0.772–0.791 / Viol F1 = 0.337–0.399 / Top-5% Regret = 53.9–55.5 ps`。
  - `TimingGCN (+cond_gen)`：`arr_MAE = 27.1 ps / R² = 0.848 / Viol F1 = 0.478 / Jaccard = 0.496 / Top-5% Regret = 36.6 ps`。
  - `Unified-V2 (+cond_gen, 3-seed)`：**`arr_MAE = 25.5 ± 0.1 ps / R² = 0.859 ± 0.001 / WNS_err = 409.2 ps / TNS_rel = 0.671 / Viol F1 = 0.531 ± 0.011`**。
  - **口径重申**：§8.1 使用 `14nm FO4` 单元延时代理与分位数构造时钟周期（无真实 Liberty `.lib`/SDC），`Gain/Regret` 仅反映相对拓扑端点估计代理质量，非商用 STA 签核或真实 PnR 时序收敛。

---

### 九、`P2` 级拓展：数据效率曲线实证与后续边界

#### 9.1 `P2-1`（Step 4 + Step 5）：`N14` 嵌套低数据效率学习曲线 **3-Seed 全闭环（`48/48` + `Full-5069 15/15` + `cld_4688 9/9`）+ 独立重抽样（`12/12`）**

- **主嵌套曲线（`Unseen-4`, `Unified-V2 --vnode-gate · 12 ep · 3 seeds: 42, 43, 44`，单位 MAE `ps`）**：

| Scale（占比） | `none` | `place_cnn` | `sup_cond` (`4,688`) | `cld_cond_full` (`10K`) | **`cld_4688`（等量）** |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **`256`** (`5.0%`) | `6.720 ± 0.134` | `6.837 ± 0.180` | **`6.212 ± 0.215`** | `6.310 ± 0.279` | — *(15 ep 另见 §7.1)* |
| **`512`** (`10.1%`) | `6.501 ± 0.196` | `6.523 ± 0.129` | `5.891 ± 0.142` | `5.773 ± 0.017` | **`5.688 ± 0.035`** |
| **`1024`** (`20.2%`) | `6.207 ± 0.207` | `6.093 ± 0.079` | `5.577 ± 0.075` | `5.540 ± 0.104` | **`5.420 ± 0.023`** |
| **`2048`** (`40.4%`) | `6.234 ± 0.035` | `6.111 ± 0.002` | **`5.513 ± 0.038`** | `5.553 ± 0.048` | — |
| **`5069`** (`100%`) | `6.112 ± 0.115` | `6.082 ± 0.167` | `5.421 ± 0.080` | `5.457 ± 0.187` | **`5.408 ± 0.155`** |

- **独立平衡子集重抽样复核（`draw_r1 / draw_r2`, `s44`, `Unseen-4` MAE / R² / Top-1% / LW-R²）**：

| 重抽样批次 | 规模 | `none` | `sup_cond` (`4,688`) | `cld_cond_full` (`10K`) | 胜出方 |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **`draw_r1`** | `512` | `6.746 / .7364 / 41.78% / .4840` | `5.862 / .7775 / 46.68% / .5625` | **`5.818 / .7840 / 46.73% / .5786`** | `CLD` |
| **`draw_r1`** | `1024` | `6.231 / .7549 / 41.52% / .5072` | `5.801 / .7782 / 46.51% / .5586` | **`5.539 / .7985 / 48.94% / .6048`** | `CLD` |
| **`draw_r2`** | `512` | `6.607 / .7276 / 35.29% / .4495` | **`5.891 / .7767 / 44.65% / .5590`** | `5.944 / .7722 / 45.11% / .5510` | **`SupCond`（反转）** |
| **`draw_r2`** | `1024` | `6.412 / .7398 / 39.54% / .4724` | **`5.688 / .7846 / 48.33% / .5734`** | `5.885 / .7715 / 47.06% / .5423` | **`SupCond`（反转）** |

- **客观分析与审核洞察**：
  1. **`9.90×` 下游时序标注缩减稳固成立（修正旧“超过 10×”表述）**：`5,069 ÷ 512 ≈ 9.90`（减少 **89.90%** 下游时序标注版图数）。在 3 种子均值上，仅用 **`512` 张** 时序标注版图的 **`cld_4688` (`5.688±0.035`)、`cld_10k` (`5.773±0.017`) 与 `sup_cond` (`5.891±0.142`) 均显著击败用满 `5,069` 张的 `none` (`6.112±0.115`) 与 `place_cnn` (`6.082±0.167`)**。 *(注：此对比计的是下游时序标注版图数，未计入上游拥塞标签与预训练算力成本。)*
  2. **如实报告抽样波动与平台区**：主嵌套曲线上 `n2048` 处 `sup_cond` (`5.513±0.038`) 与 `cld_10k` (`5.553±0.048`) 基本打平（`Δ = 0.040 ps`）；独立重抽样 `draw_r1` 倾向 `CLD`，而 **`draw_r2` 反转倾向 `SupCond`**，但两路预训练方案在**全部抽样批次**上均大幅碾压纯图 `none`（`-0.53 ~ -0.93 ps`）。

#### 9.2 `P2-2`（条件性规划）：`Unified-V3` 双流推理与知识蒸馏
- **决策状态**：按规划设定的前置判定条件（“仅当 `P0-5` 证实日常推理必须依赖 `gen` 且又不能承担 DDIM 时耗时才立即开发”），由于 `P0-5` 与 `P1-1` 已同时实证 **`+cond_full` (`DiffTiming-Fast`) 不带 DDIM 即达成最高点预测均值精度与仅 `3.72 ms` 空间开销**，因此论文主线已自洽闭环，`P2-2` 明确保留为后续架构演进方向，不构成当前投稿缺口。

#### 9.3 Step 6（ICCAD 增补闭环）全量完成结果（`2026-12-28 终版`）

全部 5 条增补轨道已 100% 闭环（`P0 2×2: 9/9`、`P0 11ch: 18/18`、`P1 FO4: 192` 行汇总、`P1 分桶: 105 版图 × 18 权重`、`P2: 14/14` 下游 + `5/5` 上游预训练，零缺失）。汇总 CSV 位于 [`reproduction/timing/phase5_unified/step6_iccad_closure/`](../../reproduction/timing/phase5_unified/step6_iccad_closure/)。

1. **`P0-A`：9 点 L 形几何 × 空间交叉注意力 2×2 正交消融（`n=512`, `CLD_4688`, 3 种子 `42/43/44` × 全 5 家族）**
   - 汇总 CSV：[`p0_2x2_spatial_ablation_summary.csv`](../../reproduction/timing/phase5_unified/step6_iccad_closure/p0_2x2_spatial_ablation_summary.csv)

| 消融臂 | `Unseen-4` MAE (ps) ↓ | `Unseen-3` MAE (ps) ↓ | `Unseen-4` R² ↑ | `Top-1%` ↑ | `LW-R²` ↑ | `openc910-1` MAE (ps) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`A_2pt_mean`** | `5.7826 ± 0.1099` | `6.8858 ± 0.1441` | `0.7797 ± 0.0066` | `45.12% ± 1.62%` | `0.5710` | `9.0536` |
| **`B_2pt_attn`** | `5.7602 ± 0.0165` | `6.8437 ± 0.0274` | `0.7837 ± 0.0003` | `44.64% ± 0.43%` | `0.5803` | `9.0105` |
| **`C_9pt_mean`** | **`5.6839 ± 0.0655`** | `6.7625 ± 0.0880` | **`0.7861 ± 0.0019`** | `45.80% ± 0.49%` | `0.5844` | `8.8152` |
| **`D_9pt_attn`**（完整版） | `5.6876 ± 0.0346` | **`6.7591 ± 0.0459`** | `0.7860 ± 0.0028` | **`46.07% ± 0.78%`** | **`0.5850`** | **`8.7905`** |

   - **归因结论**：**9 点 L 形几何采样**是主精度来源（`Unseen-4 -0.076 ~ -0.099 ps`、`openc910-1 -0.220 ~ -0.238 ps`）；**空间交叉注意力**显著收敛跨种子方差（SD 缩窄约 `2×–6×`）并在 9 点几何上取得最高 `Top-1%`（`46.07%`）与最低 `openc910-1` MAE（`8.7905 ps`）。

2. **`P0-B`：N14 全量 11 通道从零对照（`RawFull-11ch` & `ScratchCond-11ch` 1.39M 参数同构 `MultiScaleConditioner`，3 种子 × 全 5 家族）**
   - 汇总 CSV：[`step6_11ch_controls_summary.csv`](../../reproduction/timing/phase5_unified/step6_iccad_closure/step6_11ch_controls_summary.csv)

| 规模 | 方法（均含全部 11 通道） | `Unseen-4` MAE (ps) ↓ | `Unseen-3` MAE (ps) ↓ | `Unseen-4` R² ↑ | `nvdla-small` | `nvdla-large` | **`openc910-1`** |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`512`** | `RawFull-11ch` | `6.0064 ± 0.1350` | `7.1326 ± 0.1907` | `0.7742` | `5.1823` | `6.2115` | `10.0039` |
| **`512`** | `ScratchCond-11ch` | `6.0385 ± 0.1842` | `7.1746 ± 0.2469` | `0.7698` | `5.2569` | `6.2397` | `10.0273` |
| **`512`** | **冻结扩散 `CLD_4688`** | **`5.6876 ± 0.0346`** | **`6.7591 ± 0.0459`** | **`0.7860`** | **`5.1380`** | `6.3487` | **`8.7905`** |
| **`1024`** | `RawFull-11ch` | `5.6041 ± 0.0595` | `6.6355 ± 0.0818` | `0.8007` | `4.8210` | `5.7237` | `9.3618` |
| **`1024`** | `ScratchCond-11ch` | `5.6865 ± 0.0429` | `6.7645 ± 0.0539` | `0.7890` | `4.8205` | `5.8831` | `9.5901` |
| **`1024`** | **冻结扩散 `CLD_4688`** | **`5.420`** | — | — | — | — | — |
| **`5069`** | `RawFull-11ch` | `5.5675 ± 0.0376` | `6.6247 ± 0.0601` | `0.7982` | `4.7468` | `5.7028` | `9.4245` |
| **`5069`** | `ScratchCond-11ch` | `5.5890 ± 0.0726` | `6.6692 ± 0.0788` | `0.7973` | `4.7672` | `5.7021` | `9.5385` |
| **`5069`** | **冻结扩散 `CLD_4688`** | **`5.408 ± 0.155`** | — | — | — | — | **`~8.26`** |

   - **核心发现**：即便给足全量 11 通道与同构 1.39M 参数 CNN 从零训练到**满规模 `n=5,069`**（`Unseen-4 = 5.568 / 5.589 ps`、`openc910-1 = 9.425 / 9.539 ps`），依然**弱于仅用 `n=1,024`（~1/5 下游时序标注）的冻结扩散 `CLD_4688`（`5.420 ps`）**，且在最大未见核心 `openc910-1` 上落后超过 `1.1–1.3 ps`，直接排除了“增益仅来自 11 通道输入或编码器参数量”的替代解释。

3. **`P1-A`：`openc910-1` 物理分桶诊断（`SupCond_4688` vs `CLD_4688`，18 权重 × 105 版图）**
   - 汇总 CSV：[`p1_bucketing_summary.csv`](../../reproduction/timing/phase5_unified/step6_iccad_closure/p1_bucketing_summary.csv) · 明细 [`p1_bucketing_per_seed.csv`](../../reproduction/timing/phase5_unified/step6_iccad_closure/p1_bucketing_per_seed.csv)
   - **`CLD_4688` 相对 `SupCond_4688` 的净误差下降高度集中在极难物理子集**（以下为 `Sup - CLD` 均值与加权贡献占比，3 档规模全部 **`3/3` 种子全胜**）：
     - **长线 `>66.53 µm`（仅占 `19.5%` 弧）**：`n=512` `+3.916 ps`（贡献 **`96.9%`** 总增益）· `n=1024` `+2.850 ps`（**`98.9%`**）· `n=5069` `+2.034 ps`（**`94.3%`**）。
     - **高拥塞 `≥0.75`（占 `54.7%` 弧）**：`n=512` `+1.382 ps`（**`95.8%`**）· `n=1024` `+1.014 ps`（**`98.5%`**）· `n=5069` `+0.760 ps`（**`98.6%`**）。
     - **高扇出 `fo>16`（占 `37.5%` 弧）**：`n=512` `+1.523 ps`（**`72.5%`**）· `n=1024` `+0.952 ps`（**`63.5%`**）· `n=5069` `+0.827 ps`（**`73.7%`**）。
     - **重尾延时 `>50 ps`（仅占 `20.3%` 弧）**：`n=512` `+4.124 ps`（**`106.3%`**）· `n=1024` `+3.135 ps`（**`113.3%`**）· `n=5069` `+2.265 ps`（**`109.4%`**），抵消中低延时段 `<0.2 ps` 的微弱波动。

4. **`P1-B`：多 FO4 门延迟代理灵敏度（`fo4_scale ∈ {0.0, 0.5, 1.0, 2.0}`，`MACRO_UNSEEN3` 12 权重）**
   - 汇总 CSV：[`p1_fo4_sensitivity_summary.csv`](../../reproduction/timing/phase5_unified/step6_iccad_closure/p1_fo4_sensitivity_summary.csv)
   - 在完全移除单元门延迟的**纯互连口径（`fo4_scale = 0.0`）**直至 `2.0×` 全区间内，模型排序与扩散空间增益保持完全不变：`Unified-V2 +Fast / +Gen`（3 种子均值）在 `fo4=0.0` 下仍达 **`arrMAE = 25.96 / 25.59 ps`, `R² = 0.7830 / 0.7896`, `Viol F1 = 0.3851 / 0.4040`**（vs `TimingGCN-none 31.84 ps / 0.6785 / 0.2590`）；随 `fo4_scale` 升至 `2.0`，`R²` 升至 `0.9024 / 0.9052`、`Viol F1` 升至 `0.6339 / 0.6418`，排名完全单调稳健。

5. **`P2-A` & `P2-D`：独立重抽样补齐与上游 3 种子预训练对比（`14/14` 下游全 5 家族 + `5/5` 上游权重）**
   - 汇总 CSV：[`p2_resamples_and_upseed_summary.csv`](../../reproduction/timing/phase5_unified/step6_iccad_closure/p2_resamples_and_upseed_summary.csv)
   - **`P2-A`（`draw_r1 / draw_r2` `CLD_4688` `s44`）**：`draw_r1` `n=512 / 1024` 为 `Unseen-4 5.7524 / 5.4937 ps`；`draw_r2` `n=512 / 1024` 为 `Unseen-4 5.9357 / 5.5487 ps`，跨重采样稳健。
   - **`P2-D`（3 独立上游种子 `up42/43/44`：`SupCond_100ep` vs `CLD_4688`, `dn=42`）**：
     - **`n=512`**：`CLD_4688` **`Unseen-4 = 5.8448 ± 0.1055 ps` / `Unseen-3 = 6.9540 ± 0.1311 ps`**，稳定优于满 100-epoch 的 `SupCond_100ep`（**`5.9254 ± 0.0343` / `7.0487 ± 0.0371 ps`**，净领先 `-0.081 / -0.095 ps`）。
     - **`n=1024`**：`CLD_4688` **`Unseen-4 = 5.5916 ± 0.1562 ps` / `Unseen-3 = 6.6731 ± 0.1969 ps`**，与 `SupCond_100ep`（**`5.6092 ± 0.0940` / `6.6604 ± 0.1180 ps`**）趋于打平（`Unseen-4` 略优、`Unseen-3` 略高 `+0.013 ps`），且扩散预训练的上游种子方差高于监督预训练——此边界须如实报告。

---

### 十、全项目综合审核结论（供立论定调与防过度宣称自查）

1. **最硬的可防守核心论点（可直接写入论文 Abstract / Intro / Discussion）**：
   - **跨架构正交通用性（`Full-5069` 3-seed 全闭环）**：在含 route 图与 GR/eGR 特征的 N14 `Full-5069` 上，全部 4 架构外挂 `+cond_full` 均取得显著提分（`Unseen-3` 3-seed MAE 降幅 **`9.06%–15.37%`**、`Top-1%` **`+10.62 ~ +19.19 pp`**）；`N14 80/20`（3-seed）与 `N28 3-Fold` 纯布局孤岛（`45/45`）均一致支持空间上下文收益。
   - **严格等量预训练下的扩散净增益（`4,688` 对）**：`CLD_4688` 在全部 4 个 N14 下游规模（`256 / 512 / 1024 / 5069`）与 `TimingGCN` 上 3 种子 MAE 均优于同构 `SupCond_4688`，排除了早期 `2.21×` 预训练数据量差异的质疑。
   - **`9.90×` 下游时序标注缩减（约 `89.90%`）**：3 种子均值上 `512` 标注的预训练方案（`5.688–5.891 ps`）稳定击败 `5,069` 标注的 `none`（`6.112`）与 `place_cnn`（`6.082`）。
   - **清晰的推理机制分工**：`DiffTiming-Fast (+cond_full)`（`1.39M` 冻结参数、`3.18–3.72 ms` 特征提取、零采样延迟）负责默认高精度点回归；`+cond_gen` 借助 `[μ_gen, σ²_gen]` 将 `Full-5069 Unseen-3 R²` 跨种子标准差收窄至 `0.0009`（vs `0.0120`，约 `13.3×`）并压低 `AZ` 误差。
2. **必须如实写入 Limitation / Discussion 的边界**：
   - **近域 vs 跨域与抽样反转**：N28 3 折双重严格纯布局孤岛上，`I3_sup (5.091)` 与 `I4_cld (5.113)` 宏均值基本打平（`I4` 赢 `2/3` 折，`I3` 在 `zero-riscy-a` 优势更大）；N14 `draw_r2` 重抽样亦出现 `SupCond` 反转领先；`Full-5069` 上 `CLD_4688 (5.408)` 与 `SupCond_4688 (5.421)` 差距收敛至 `0.013 ps` 且 `SupCond` 保持更低 `AZ`。
   - **单族统计与基线失稳**：`PreRoutGNN cond_full vs none (s42)` 在 `nvdla-small` 单族 Bootstrap `p=0.142` 未达显著；`CircuitNet2GNN` 在 `nvdla-s/l` 上跨全部 3 种子出现严重 `all-zero` 尖峰失稳（`AZ = 27.7–31.3 ps`）。
   - **V2 组件净收益来源**：小样本下 `A1` 最稳且快 `34%`；`Full-5069` 下 `WaveSweep + --vnode-gate`（`A3`）追回 `-0.050 ps` MAE 与 `+1.09 pp` `Top-1%`，但 `A1` 跨种子 SD 仍窄 `~4×`。
   - **开发集曝光与阶段边界**：`nvdla-small` 训练未见但曾启发 `--vnode-gate`（dev-exposed）；N14 使用 `route` 图与 `GR/eGR`，纯布局结论仅限定于 N28 `cond_nogr_mask` 3 折孤岛。
   - **不确定性与下游代理边界**：`Tail-PICP` 仅 `21–25%`（`Path-CQR` 依赖 `fs3`）；§8.1 为无 Liberty/SDC 的 `14nm FO4` 拓扑端点代理，非真实商用 STA/PnR Timing Closure。

---

### 十一、已公开发布的开源代码、模型权重与特征仓库

- **GitHub 代码与实验报告仓库**（已彻底清理上游 CLDRoute 源码与历史，仅保留自研 `src/timing/`、`docs/`、`reproduction/timing/` 并标注外部依赖）：[`wyx1012/AIPnR-DelayPrediction-added`](https://github.com/wyx1012/AIPnR-DelayPrediction-added)
- **HuggingFace 模型权重仓库**（**326/326** 去重 `.pt` 权重全齐，总计 **`2.98 GiB`**，含 `pretrain/` 19 个 + `downstream/` 307 个 + `SHA256SUMS.txt` + `CHECKPOINT_INDEX.json`，远端共 330 个文件）：[`yongxiao1012/DiffTiming-checkpoints`](https://huggingface.co/yongxiao1012/DiffTiming-checkpoints)
- **HuggingFace 衍生特征与划分表仓库**（**20** 个独立可解压 `.tar` 分卷，**`39,307`** 文件 / **`52.457 GiB`** + **`62`** 个解引用划分表，含 `cond_cache_4688`、`conditioner_10k`、`conditioner_n28`、`cong_labels_n14`、`paths_n14/n28` 与 `island_cong_data`）：[`yongxiao1012/DiffTiming-dataset`](https://huggingface.co/datasets/yongxiao1012/DiffTiming-dataset)
