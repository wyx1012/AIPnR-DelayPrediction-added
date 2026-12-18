# DiffTiming（CLDRoute 时序迁移扩展）全阶段研究与 `P0–P2` 补强综合评估报告
### （`Phase 0 → Phase 5 Plan B → Unified-V2 → Step 1–4 P0–P2` 全周期数据结构 · 实测结果 · 客观对比）

> **文档目的**：整合项目立项以来**从头至尾的全部研发脉络与实验事实**——涵盖 **第一部分（`Phase 0` 至 `Unified-V2` 主线演进）** 与 **第二部分（`Step 1–4` 针对审稿争议的 `P0–P2` 全部补强闭环）**。所有数据结构、样本量与量化指标均直接核对自对应分报告与本地 CSV 产物，客观记录正向结论、工程边界、负向/平手反例与统计显著性。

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
| **`Step 1–4 (P0–P2)`** | 投稿前最严苛补强：监督预训练对照、公平全量基准、N28 孤岛与样本效率 | 参见下文第二部分全表（`6,798` 样本审计 · `6,736` §8.1 行 · `20/20 P2-1`） | `SupCond` 同构重训、`G0–G3` 2×2、V2 `A0–A3` 拆解、`512–5069` 嵌套曲线 | 确立 `DiffTiming-Fast (+cond_full)`、证 `>10×` 样本效率并界定近域/跨域边界 | 见本文**第二部分** |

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
     - **`Full-5069`**：**`All-5` 达 `5.075 ps / R² 0.8046 / Top-1% 50.03%`**，**`Unseen-3` 达 `6.379 / 0.7969 / 44.63%`**，在全部 5/5 族胜过前代 `CD_c64_proj` 且把 `AZ` **压低 `10.3×`（至 `0.375 ps`）**；Path-CQR V2 将路径区间宽度再收窄 `15.8%–22.3%`，`fs3` 覆盖率最高冲至 `95.0%`。
   - **为何仍需进入第二部分 `P0–P2`（审稿前致命质疑清单）**：尽管 V2 已大幅领先，截至 `Unified-V2` 完成时仍遗留几大硬核审稿人潜在反驳点——① 增益到底来自“CLD 扩散预训练”还是“仅做拥塞监督预训练 (`P0-1`)”；② V2 跑在 `5,069` 而 3 篇外部 SOTA 当时只跑了 `256` (`P0-2`)；③ 数据集交集与 `nvdla-s` 调参曝光合规审计 (`P0-3`)；④ N28 即使用了 `DEF-place` 但上游 CLD 仍见过同类核 (`P0-4`)；⑤ DDIM 生成分支是否只是加了参数 (`P0-5`)，以及开销画像 (`P1-1`)、V2 内部组件真实贡献 (`P1-2`)、80/20 多种子+全量 Bootstrap (`P1-3`)、全量 §8.1 (`P1-4`) 与小样本数据效率曲线 (`P2-1`)。下文第二部分即给出这些专项的逐一实证回答。

---

## 第二部分：`P0–P2` 全部投稿级补强实验与客观评估（`Step 1–4`）

### 六、全量补强实验执行总览与数据结构地图

#### 6.1 `P0–P2` 专项执行台账（`10/11` 全部实测闭环 · `1` 项为非阻塞条件扩展）

| 专项 ID | 阶段 | 实验主题 | 完成度与规模 | 核心产物 CSV（相对 `reproduction/timing/phase5_unified/`） | 详细分报告 |
| :--- | :---: | :--- | :---: | :--- | :--- |
| **`P0-1`** | Step 2B | 非扩散拥塞预训练对照 (`SupervisedConditioner`) | ✅ `75` 行（3 seeds × 5 arms × 5 族） | `step2_supervised_cond/supervised_vs_diffusion_summary.csv` | [`step2b_supervised_vs_diffusion_report.md`](step2b_supervised_vs_diffusion_report.md) |
| **`P0-2`** | Step 3 | `Full-5069` 四架构公平基线 & V2 3-seed | ✅ `40` + `30` 行（含 `10` 组 5,069 全量） | `step3_p0_2_full5069_baselines/full5069_all3baselines_summary.csv`<br>`n14_5069_unified_v2/v2_full5069_summary.csv` | [`step3_p0_2_full5069_report.md`](step3_p0_2_full5069_report.md) |
| **`P0-3`** | Step 1 | 全仓划分交集、特征阶段与模型选择审计 | ✅ `6,798` 样本账（13 manifest） | `audit_v2/split_manifest.csv`<br>`audit_v2/split_overlap_audit.json` | [`feature_provenance.md`](../../reproduction/timing/phase5_unified/audit_v2/feature_provenance.md) |
| **`P0-4`** | Step 3 | N28 零 `zero-riscy` 预训练 × 纯 `DEF-place` 孤岛 | ✅ `15` 行（3 seeds × 5 arms + 3 底座重训） | `step3_p0_4_n28_island/n28_island_summary.csv` | [`step3_p0_4_n28_island_report.md`](step3_p0_4_n28_island_report.md) |
| **`P0-5`** | Step 2A | `Unified-V2` 上 `gen_mean` vs `gen_var` 2×2 拆解 | ✅ `75` 行（3 seeds × 5 arms × 5 族） | `step2_gen_2x2/gen_factorial_summary.csv` | [`step2a_gen_factorial_report.md`](step2a_gen_factorial_report.md) |
| **`P1-1`** | Step 3 | RTX 4090 端到端耗时、显存、RSS 与 DDIM 前沿 | ✅ `20` 行 E2E + `4` 行 DDIM | `step3_p1_1_profiling/e2e_profile_gpu04.csv`<br>`step3_p1_1_profiling/ddim_step_tradeoff_gpu04.csv` | [`step3_p1_1_profiling_report.md`](step3_p1_1_profiling_report.md) |
| **`P1-2`** | Step 3 | `Unified-V2` 组件净增量消融（`A0–A3`） | ✅ `60` 行（3 seeds × 4 变体 × 5 族） | `step3_p1_2_v2_ablation/v2_component_ablation_summary.csv` | [`step3_p1_2_v2_ablation_report.md`](step3_p1_2_v2_ablation_report.md) |
| **`P1-3`** | Step 3 | `N14 80/20` V2 3-seed 与 2000 次 Paired Bootstrap | ✅ `9` 行 80/20 + `167` 行 Bootstrap | `step3_p1_3_8020/n14_8020_v2_3seed_summary.csv`<br>`step3_p1_3_bootstrap/p1_3_paired_bootstrap_summary.csv` | [`step3_p1_3_8020_and_bootstrap_report.md`](step3_p1_3_8020_and_bootstrap_report.md) |
| **`P1-4`** | Step 3 | 全量无截断 §8.1 端点时序估计 & Regret 曲线 | ✅ `6,736` 版图行 / `214` 汇总 / `632` Regret | `step3_p1_4_full_closure/p1_4_full_closure_{per_layout,summary}.csv`<br>`step3_p1_4_full_closure/p1_4_regret_curve_summary.csv` | [`step3_p1_4_full_closure_report.md`](step3_p1_4_full_closure_report.md) |
| **`P2-1`** | Step 4 | `N14` 嵌套低数据效率学习曲线（`256 → 5069`） | ✅ `60` Macro + `100` Per-Family（`20/20`） | `step4_p2_1_data_efficiency/p2_1_data_efficiency_macro.csv`<br>`step4_p2_1_data_efficiency/p2_1_data_efficiency_per_family.csv` | [`step4_p2_1_data_efficiency_report.md`](step4_p2_1_data_efficiency_report.md) |
| **`P2-2`** | 条件延展 | `Unified-V3` 确定性/生成双流推理与知识蒸馏 | ⏸ 条件触发，非投稿阻塞项 | 无（`P0-5` 已确立 `+cond_full` 零采样主用） | 见本文 **9.2 节**说明 |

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
     - `sup_cond`：同结构 `MultiScaleConditioner(C_feat, 128)` 接确定性 U-Net 监督回归拥塞标签后冻结提取 `c64`（`64 × 64 × 64`）；
     - `cond_full`（`cld_cond_full`）：冻结 CLDRoute `MultiScaleConditioner` 单次前向提取 `[raw, c64]`（耗时 `3.18–3.72 ms`，仅 `1.39M` 冻结参数）；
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
   - `step4_p2_1_data_efficiency/p2_1_data_efficiency_macro.csv`（**60** 行，11 列：`scale, mode, seed, cohort, ... , source`）& `per_family.csv`（**100** 行，13 列）。

---

### 七、`P0` 级核心立论消融：实测与客观对比

#### 7.1 `P0-1`（Step 2B）：非扩散监督预训练 `SupervisedConditioner` vs `CLDRoute`

- **实验设置与透明披露**：使用与 `CLDRoute` 官方完全同构的 `MultiScaleConditioner(C_feat=11, base_channels=128)`，接确定性 5 级 U-Net 解码器做拥塞图回归（`L1 + 0.5×MSE`，`40 epochs`，`val_L1 = 0.01805`）。**数据体量边界**：官方 N14 LDM 预训练用过 `10,368` 张 `RISCY/zero-riscy`，而本次因上游 HF `n14/congestion/label/` 仅发布了 `4,733` 个标签（`384` 个 404 缺失），确定性对照用 **`4,688` 张 `RISCY/zero-riscy` 训练 + `45` 张 `Vortex-small` 验证**；二者均做到未见 3 族 `0` 泄漏。下游在 `N14 256`（`3 seeds: 42/43/44`）评测 `Unified-V2` 与 `TimingGCN`。
- **`Unseen-4` 3 种子均值对照表（`Vortex-l, nvdla-s, nvdla-l, openc910-1`）**：

| 组别（N14 `256` 3-seed） | MAE (ps ↓) | RMSE (ps ↓) | Linear R² (↑) | LW-R² (↑) | Top-1% (↑) | AZ MAE (ps ↓) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Unified-V2 (none)` | `6.632 ± 0.150` | `19.014 ± 0.251` | `0.7401 ± 0.0044` | `0.4846 ± 0.0083` | `39.82 ± 0.63%` | `0.233 ± 0.083` |
| `Unified-V2 (+sup_cond)` | `6.294 ± 0.207` | `18.410 ± 0.526` | `0.7535 ± 0.0130` | `0.5129 ± 0.0253` | **`46.14 ± 0.06%`** | `0.195 ± 0.099` |
| **`Unified-V2 (+cld_cond)`** | **`6.097 ± 0.204`** | **`17.731 ± 0.435`** | **`0.7701 ± 0.0115`** | **`0.5491 ± 0.0247`** | `44.94 ± 1.59%` | **`0.180 ± 0.009`** |
| `TimingGCN (+sup_cond)` | `6.295 ± 0.110` | `19.240 ± 0.365` | `0.7332 ± 0.0080` | `0.4548 ± 0.0200` | `40.49 ± 1.43%` | `0.184 ± 0.005` |
| `TimingGCN (+cld_cond)` | `6.376 ± 0.173` | `19.499 ± 0.561` | `0.7274 ± 0.0127` | `0.4401 ± 0.0300` | `38.96 ± 1.55%` | `0.184 ± 0.018` |

- **客观分析与审核结论**：
  1. **拥塞预训练本身贡献基础增益，不可全盘归功于扩散**：在 `TimingGCN` 浅层特征拼接下，确定性 `SupCond`（`6.295 ps / 0.7332`）与 `CLD`（`6.376 ps / 0.7274`）基本打平甚至小优，且在 `Unified-V2` 同分布 `Vortex-small`（`4.541 vs 4.603 ps`）也如此。
  2. **扩散表征 × 空间交叉注意力的净增益清晰成立**：一旦搭配 `Unified-V2`（9-token Cross-Attention），`CLD c64` 在 **3/3 个随机种子** 上稳定胜过同构 `SupCond`（`6.097 vs 6.294 ps`, R² `+0.0166`, LW-R² `+0.0362`），尤其在硬跨域族 `nvdla-large`（`sup R²=0.6740` 低于 `none 0.6778`，而 `CLD` 跃升至 **`0.7020`**）与 `openc910-1`（`10.019 vs 10.370 ps`）差距最明显；**同时需如实说明**：`sup_cond` 的整体 `Top-1%` 高出 `1.20 pp`（`46.14% vs 44.94%`），不可写成 CLD 全项碾压。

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

#### 7.3 `P0-2`（Step 3）：`Full-5069` 同全量外部强基线 & `Unified-V2` 3 种子闭环

- **统一配置**：全部 10 组配置同在 `train_verified_manifest.csv`（**`5,069` 张**，`5,080` 候选剔除 `11` 损坏样本后之真全量）上训练 `12 epochs`，覆盖 `Unseen-3`（`nvdla-s, nvdla-l, openc910-1`, `105` 图）与 `All-5`（`184` 图）：

| 模型与配置（`Full-5069`） | Unseen-3 MAE ↓ | Unseen-3 R² ↑ | Unseen-3 Top-1% ↑ | Unseen-3 LW-R² ↑ | All-5 MAE / R² / Top-1% |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `CircuitNet2GNN (none)` (`s42`) | `10.186` | `0.3432` | `9.27%` | `-0.4115` | `7.535 / 0.5168 / 24.66%` |
| `CircuitNet2GNN (+cond_full)` (`s42`) | `9.049` | `0.5602` | `26.96%` | `0.1048` | `6.784 / 0.6502 / 36.26%` |
| `PreRoutGNN (none)` (`s42`) | `8.346` | `0.6489` | `24.04%` | `0.2551` | `6.285 / 0.7103 / 35.88%` |
| `PreRoutGNN (+cond_full)` (`s42`) | `7.165` | `0.7464` | `44.24%` | `0.4816` | `5.546 / 0.7705 / 49.33%` |
| `TimingGCN (none)` (`s42`) | `7.935` | `0.7010` | `28.88%` | `0.3709` | `6.119 / 0.7280 / 39.17%` |
| `TimingGCN (+cond_full / +cond_gen)` | `6.752 / 6.458` | `0.7720 / 0.7915` | `44.42% / 44.93%` | `0.5375 / 0.5830` | `5.255 / 0.7905` \| `5.090 / 0.8010` |
| **`Unified-V2 (+cond_full, 3-seed)`** | `6.507 ± 0.250` | `0.7949 ± 0.0120` | **`46.76 ± 0.80%`** | `0.5871 ± 0.0268` | `5.148±0.151 / .8024 / 50.93%` |
| **`Unified-V2 (+cond_gen, 3-seed)`** | **`6.463 ± 0.084`** | **`0.7960 ± 0.0009`** | `45.62 ± 1.30%` | **`0.5889 ± 0.0033`** | **`5.126±0.060 / .8042 / 50.36%`** |

- **客观分析**：
  1. 彻底消除了“外部基线只跑 256、V2 跑 5,069”的数据量不公问题；且证明把纯图训练数据扩大 20× 后，三篇 SOTA 的纯图 `none` 仍无法自行弥补空间缺失（`CircuitNet2GNN` 甚至在 `nvdla-small` 崩至负 `R²`），外挂 CLD 后四套架构全线大幅提分。
  2. 同为 `Full-5069` 量级下，`TimingGCN (+cond_gen)`（`6.458 / 0.7915`）已非常接近 `Unified-V2 (+cond_gen)` `s42`（`6.379 / 0.7969`），V2 仍微幅领跑并凭借 3 种子稳固住 `0.8042` 均值与更强 `Top-1% / AZ`；**注意 `AZ MAE` 边界**：`cond_full` 在 `Full-5069` 的 Unseen-3 AZ 均值为 `2.133 ± 3.161`（受 `s42` 漂移影响），而 `cond_gen` 压至 `0.707 ± 0.617` 且将 R² 方差缩窄 **13×**（`±0.0009`）。

#### 7.4 `P0-3`（Step 1）& `P0-4`（Step 3）：合规审计与 N28 “双重严格”孤岛验证

- **`P0-3` 核心核查**：核实了 N14 预训练与 `Unseen-3` 交集为 `0`；厘清 `5,080` 与 `5,069` 同批清单；**公开记录 `nvdla-small` 的 AZ 观察曾经启发 `Unified-V2` 加入 `--vnode-gate`**（故严格按 dev-exposed 披露，并通过独立多种子与 N28 孤岛验证消除针对性过拟合质疑）。
- **`P0-4`（N28 `zero-riscy-a` 零目标家族孤岛 × 纯 `DEF-place` 屏蔽 GR/eGR，3 seeds 15/15）**：
  从上游 `9,764` 组 N28 数据中严格剔除全部 `3,010` 张 `zero-riscy*` 后，在 `5,561 / 128` 孤岛划分上从零重训 `VAE_v2`（`100 ep, SSIM=0.9893`）、`CLDRoute LDM`（`100 ep`）与 `SupCond`（`40 ep`），下游于纯布局 `DEF-place` 折 1 测试全未见的 `zero-riscy-a`：

| `P0-4` 孤岛臂（3 seeds） | MAE (ps ↓) | RMSE (ps ↓) | Linear R² (↑) | Top-1% (↑) | LW-R² (↑) | HF-R² (↑) | AZ MAE (ps ↓) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `I0_none`（纯图/Elmore） | `4.962 ± 0.025` | `37.701 ± 0.075` | `0.6949 ± 0.0012` | `84.93%` | `0.6274` | `0.8235` | `0.123` |
| `I1_raw_place`（6ch 原布局图） | `4.825 ± 0.030` | `36.073 ± 0.248` | `0.7206 ± 0.0038` | `85.07%` | `0.6638` | `0.8264` | `0.142` |
| `I2_place_cnn`（从头 2D CNN） | `4.884 ± 0.006` | `36.045 ± 0.202` | `0.7211 ± 0.0031` | `85.27%` | `0.6640` | `0.8287` | `0.145` |
| **`I3_sup_island_nogr`** | **`4.678 ± 0.007`** | **`35.588 ± 0.084`** | **`0.7281 ± 0.0013`** | **`85.53%`** | **`0.6737`** | **`0.8347`** | **`0.119`** |
| `I4_cld_island_nogr` | `4.859 ± 0.021` | `36.238 ± 0.032` | `0.7181 ± 0.0005` | `85.20%` | `0.6599` | `0.8265` | `0.146` |

- **客观分析（最值得重视的边界对照）**：
  1. 在“零预训练族重叠 + 零布线图与零 `GR/eGR` 泄漏”的最严苛双盲场景下，`I1–I4` 四路空间上下文 **3/3 种子均大幅战胜纯图 `I0_none`**（`R² +0.0232~+0.0332`、`LW-R² +0.0325~+0.0463`、`RMSE -1.46~-2.11 ps`）。
  2. **但此处明确出现与 `P0-1` 相反的组间胜负**：在此同源近域纯布局小域外推（`RISCY → zero-riscy-a`）上，无条件扩散生成的 `I4_cld_island_nogr`（`4.859 ps / 0.7181`）不仅**明显输给监督拥塞回归编码器 `I3_sup_island_nogr`（`4.678 ps / 0.7281`）**，在 MAE/R² 上甚至与直接输入纯布局栅格 `I1_raw_place`（`4.825 ps / 0.7206`）基本持平。**真实物理学解释**：同尺度近邻核下拥塞与密度分布高度相似，直接 L1 拥塞回归提取器（且与下游只隔纯布局 6ch 输入对齐）能给出最锐利的局部拥塞估计；扩散先验的优势主要呈现在 **N14 大尺度跨架构域偏移（`RISCY → nvdla / openc910`）**。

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
- **客观工程约束**：推理均可控制在 24G 卡上 `≤13 GB`，但**训练阶段**中当涉及 `nvdla-large`（~6.5M 节点）的反向传播时，`Unified-V2` 峰值显存达 `~23.5–43 GiB`（取决于是否开启预算块重算），因此大模型训练必须依靠 96G GPU 或梯度重算预算策略。

#### 8.2 `P1-2`（Step 3）：`Unified-V2` 架构组件净增量消融（`N14 256 · cond_full · 3 seeds`）

| 消融变体（60 行闭环） | Unseen-4 MAE ↓ | Unseen-4 R² ↑ | Unseen-4 Top-1% ↑ | AZ MAE ↓ | rawCov80 | 单轮耗时/核 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `A0_v1`（旧 V1 架构+耦合损失） | `6.263 ± 0.151` | `0.7704 ± 0.0053` | **`46.29 ± 0.45%`** | `0.325 ± 0.193` | `75.6%` | `~58 min` |
| **`A1_v2_nowave_nogate`**（HybridAgg+VNode+detach） | **`6.055 ± 0.094`** | **`0.7708 ± 0.0062`** | `46.14 ± 0.81%` | `0.196 ± 0.041` | **`77.2%`** | **`~38 min`** |
| `A2_v2_nogate`（`A1 + WaveSweep`, 无门控） | `6.213 ± 0.258` | `0.7602 ± 0.0166` | `44.83 ± 0.28%` | **`0.188 ± 0.023`** | `76.5%` | `~49 min` |
| `A3_v2_gated`（`A2 + --vnode-gate`） | `6.110 ± 0.260` | `0.7702 ± 0.0147` | `44.73 ± 1.31%` | `0.224 ± 0.032` | `71.9%` | `~50 min` |

- **客观分析（揭示非单调的真实消融真相）**：
  1. `Unified-V2` 相对 `V1` 最稳健的净增益来自 **`HybridAgg + VirtualNode + detach()` 解耦损失（即 `A1`）**，均值最低（`6.055 ps`）、方差最小（`±0.094 ps`）、训练最快（省时 34%）且零延时稳健收敛。
  2. 直接叠加 `WaveSweepV2Pass`（`A2`）是把双刃剑：把同族 `Vortex` 推至最优，但导致最难未见核 `openc910-1` 由 `9.739 → 10.289 ps`；随后 `--vnode-gate`（`A3`）有效修复了 `openc910` 退化并刷出最优单种子上限（`s44: 5.847 ps / 0.7868`），但在 256 小样本下跨种子波动仍大于轻简版 `A1`。

#### 8.3 `P1-3` & `P1-4`（Step 3）：`80/20` 3-seed、2000 次 Paired Bootstrap 与全量 `6,736` 行 §8.1 端点闭合

- **`N14 80/20` (`88` 张 test_8020 × 3 seeds = `9/9`)**：
  - `none`: `MAE 4.971 ± 0.075 ps / RMSE 14.142 ± 0.142 / R² 0.8751 ± 0.0025 / Top-1% 57.93 ± 0.05% / LW-R² 0.7632`
  - `cond_full`: **`4.596 ± 0.051 ps / 13.077 ± 0.093 / 0.8932 ± 0.0015 / 59.95 ± 0.22% / 0.8037`** (`rawCov80 80.0%`)
  - `cond_gen`: `4.605 ± 0.087 ps / 13.114 ± 0.151 / 0.8926 ± 0.0025 / 59.83 ± 0.31% / 0.8029` (`rawCov80 80.0%`)
- **2000 次版图级 Paired Bootstrap（`p1_3_paired_bootstrap_summary.csv`, `167` 行）**：
  - 在全部 `184` 张 Full-5069 上，`+cond_full / +cond_gen vs none` 对 `CircuitNet2GNN / PreRoutGNN / TimingGCN` 的边 MAE 胜率为 **`155–184 / 184`**（均 `p_boot < 0.0005`），对 `PreRoutGNN / TimingGCN` §8.1 端点 `arr_MAE` 与 `viol_F1` 胜率为 `149–156 / 184`（`p_boot < 0.0005`）。**唯一反常特例已披露**：`CircuitNet2GNN +cond` 在 `nvdla-small` 的全局偏置拉高假阳性，致其池内 `viol_F1 Δ = -0.025 ~ -0.033`。
  - 在 `test_8020` 全 3 种子上，`cond_full vs none` 胜出 `70/88, 86/88, 86/88`、`cond_gen vs none` 胜出 `74/88, 77/88, 86/88`（全 `p_boot < 0.0005`）。
- **全量无截断 §8.1 端点时序估计（`6,736` 版图行，`cell_proxy=1` 14nm FO4，`Unseen-3` 105 图）**：
  - 三大外部基线 `none`：`arr_MAE = 31.3–33.1 ps / R² = 0.772–0.791 / Viol F1 = 0.337–0.399 / Top-5% Regret = 53.9–55.5 ps`。
  - `TimingGCN (+cond_gen)`：`arr_MAE = 27.1 ps / R² = 0.848 / Viol F1 = 0.478 / Jaccard = 0.496 / Top-5% Regret = 36.6 ps`。
  - `Unified-V2 (+cond_gen, 3-seed)`：**`arr_MAE = 25.5 ± 0.1 ps / R² = 0.859 ± 0.001 / WNS_err = 409.2 ps / TNS_rel = 0.671 / Viol F1 = 0.531 ± 0.011`**。
  - **结构互补性客观对比**：`TimingGCN +cond` 在 Top-1%/2%/5% 相对路径排序（`Top-5% Recall 71.5% vs 70.4%`, Regret `35.9–36.6 vs 38.8 ps`）与 `Jaccard` 上领先；而 `Unified-V2 +cond` 在绝对端点到达精度（`arr_MAE` 再降 `1.6 ps`）与 `WNS/TNS/Viol F1`（`+5.3 pp`）上明显更准。**口径重申**：§8.1 属于拓扑级端点估计代理（无 Liberty/SDC），非商用 STA 签核。

---

### 九、`P2` 级拓展：数据效率曲线实证与后续边界

#### 9.1 `P2-1`（Step 4）：`N14` 嵌套低数据效率学习曲线（`256 → 5069`，`20/20` 全闭环）

- **嵌套构造与数据结构**：`256 (5.0%) ⊂ 512 (10.1%) ⊂ 1024 (20.2%) ⊂ 2048 (40.4%) ⊂ 5069 (100%)` 按设计家族轮循平衡增量构成；全部 20 组统一跑 `Unified-V2 --vnode-gate --epochs 12 --seed 42`（`5069 cld_cond_full` 复用完全同参数 `s42_v2_cond_full`）。产出 `60` 行 Macro（×3 cohorts `Unseen-4 / Unseen-3 / All-5`）与 `100` 行 Per-Family，零缺失值。

| Scale (占比) | Cohort | `none` (`MAE / R² / T1 / lwR²`) | `place_cnn` (`MAE / R² / T1 / lwR²`) | `sup_cond` (`MAE / R² / T1 / lwR²`) | `cld_cond_full` (`MAE / R² / T1 / lwR²`) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `256` (5%) | Unseen-4 | `6.616 / .7350 / 38.7% / .469` | `6.726 / .7314 / 42.6% / .469` | **`6.364 / .7575 / 44.8% / .522`** | `6.581 / .7406 / 42.8% / .481` |
| `512` (10%) | Unseen-4 | `6.546 / .7338 / 37.0% / .468` | `6.584 / .7296 / 39.9% / .457` | `5.850 / .7754 / 47.0% / .558` | **`5.789 / .7812 / 46.4% / .574`** |
| `1024` (20%) | Unseen-4 | `6.424 / .7426 / 40.1% / .480` | `6.107 / .7599 / 43.4% / .518` | `5.663 / .7867 / 47.8% / .580` | **`5.477 / .8054 / 49.2% / .620`** |
| `2048` (40%) | Unseen-4 | `6.272 / .7493 / 40.6% / .491` | `6.111 / .7620 / 42.8% / .515` | `5.529 / .7908 / 49.0% / .585` | **`5.525 / .7974 / 49.1% / .599`** |
| `5069` (100%) | Unseen-4 | `6.237 / .7492 / 39.6% / .487` | `6.049 / .7637 / 44.3% / .522` | **`5.441 / .8020 / 50.4% / .608`** | `5.645 / .7941 / 49.6% / .590`* |
| `1024` vs `5069` | **Unseen-3** | `1024: 7.694` \| `5069: 7.525` | `1024: 7.320` \| `5069: 7.297` | `1024: 6.760` \| `5069: 6.487` | **`1024: 6.508 (.7992)`** \| `5069: 6.760` |

- **客观分析与审核洞察**：
  1. **>10× 时序标注样本效率成立**：`512`（10%）`cld_cond_full`（`5.789 / R² 0.7812 / LW-R² 0.5744`）全面击败用满 10× 数据（`5,069`）的纯图 `none`（`6.237 / 0.7492`）与从头 2D ResNet `place_cnn`（`6.049 / 0.7637`）。仅靠延时反传无法教会 2D CNN 等效的全局拥塞绕线表征。
  2. **`512–2048` 低中数据区 vs `256` 极微区 vs `5069` 全量区**：
     - 在极微量 `256`（5%）上，有明确拥塞监督目标的 `sup_cond` 起步更快（`6.364 vs 6.581 ps`）；
     - 进入 **`512–2048`（10%–40%）实战低成本迁移区间**后，`cld_cond_full` 在 Unseen-4 的 MAE、R²、RMSE 与长线 LW-R² 上全面领先 `sup_cond`，并于 `1024`（20%）刷出全曲线最高 **`R² = 0.8054 / LW-R² = 0.6202`**；
     - **全量 `5069` 边界诚实注记**：单种子（`seed=42`）下 `5069 sup_cond`（`5.441 / 0.8020`）反超了复用的 `s42 cld_cond_full`（`5.645 / 0.7941`），核查 Per-Family 明细发现主要受 `s42 cld` 在 `nvdla-small` 出现单家族零延时尖峰 **`AZ = 11.317 ps`** 拖累（而在 `P0-2` 3 种子统计中，Full-5069 `cond_full / cond_gen` 的 All-5 R² 为 `0.8024 / 0.8042`、`AZ` 在 `cond_gen` 下回落至 `0.525 ps`）。同时这也客观表明：**若某场景既已具备 ~5,000 张真值拥塞图又具备 ~5,000 张真值延时标签，强监督预训练完全可追平单纯的 `c64` 扩散特征；扩散表征不可替代的价值高度集中在 `10%–40%` 稀缺延时标注迁移、无明确拥塞监督的跨域推理以及多架构通用注入上**。

#### 9.2 `P2-2`（条件性规划）：`Unified-V3` 双流推理与知识蒸馏
- **决策状态**：按规划设定的前置判定条件（“仅当 `P0-5` 证实日常推理必须依赖 `gen` 且又不能承担 DDIM 时耗时才立即开发”），由于 `P0-5` 与 `P1-1` 已同时实证 **`+cond_full` (`DiffTiming-Fast`) 不带 DDIM 即达成最高点预测均值精度与仅 `3.72 ms` 空间开销**，因此论文主线已自洽闭环，`P2-2` 明确保留为后续架构演进方向（将 DDIM 风险通道完全移出主干网络，支持独立轻量风险蒸馏头），不构成当前投稿缺口。

---

### 十、全项目综合审核结论（供立论定调与防过度宣称自查）

1. **最硬的可防守核心论点（可直接写入论文 Abstract / Intro / Discussion）**：
   - **正交通用性**：跨 N14 `80/20`（3-seed）、N14 `Full-5069` 四架构、N28 纯布局 `DEF-place` LOFO 与 N28 零目标家族孤岛（15/15），CLDRoute 冻结条件表征一致提供高显著性增效（全 184 图 & 全 88 图配对 Bootstrap 均 `p < 0.0005`）。
   - **超越纯图与端到端 CNN 的 `>10×` 样本效率**：`512 (10%) CLD > 5069 (100%) none & PlaceCNN`；`1024 (20%) CLD` 达全曲线峰值 `R² = 0.8054 / LW-R² = 0.6202`。
   - **清晰的推理机制分工**：`DiffTiming-Fast (+cond_full)`（`1.39M` 冻结参数、`3.7 ms` 特征提取、零采样延迟）负责默认高精度点回归；`+cond_gen` 借助 `[μ_gen, σ²_gen]` 协同稳态器将 Full-5069 跨种子方差压低 `3×–13×`、零延时误报压低 `3×` 并在 §8.1 14nm FO4 端点到达（`25.5 ps / Viol F1 0.531`）与长尾稳定性最优。
2. **必须如实写入 Limitation / Discussion 的五条边界（审稿加分项）**：
   - **近域 vs 跨域对照分化**：N14 强跨域（`RISCY → nvdla / openc910`）下 `CLD + V2` 交叉注意力 `3/3` 种子胜过 `SupCond`（`P0-1`）；但在同源近域短线孤岛 N28 `zero-riscy-a`（`P0-4`）以及足量 `5069` 样本单种子点回归（`P2-1`）上，`SupCond` 表现相当或更优。
   - **V2 组件净收益来源**：V2 相对 V1 的稳健提升主要由 `HybridAgg + VirtualNode + detach()`（`A1`）驱动，而非 `WaveSweep`（其需 `--vnode-gate` 保护方不伤害 `openc910`）。
   - **开发集曝光透明**：`nvdla-small` 早期 AZ 观察直接启发 `--vnode-gate` 设计，已在文中公开追溯并由 80/20、N28 孤岛与 3 种子验证交叉护航。
   - **阶段差异**：N14 系列协议使用 `route` 图与 11 通道（非 placement-only）；真正纯布局输入严格对应 N28 `cond_nogr_mask` 与 `P0-4`。
   - **不确定性与下游代理边界**：`Tail-PICP` 仅 `21–25%`（`Path-CQR` 依赖 `fs3`）；§8.1 为无 Liberty/SDC 的 14nm FO4 拓扑端点代理，非真实商用 STA/PnR Timing Closure。
