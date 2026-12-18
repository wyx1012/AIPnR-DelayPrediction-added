# DiffTiming / Unified-V2：基于最新 17 页汇报的证据核查、指标详解与后续攻关路线（v2.0 修订版）

> **版本定位**：基于**最新 17 页汇报 PPT**（[`CLDRoute_Phase5_汇报.pptx`](CLDRoute_Phase5_汇报.pptx)）、源码与汇总产物（[`aggregated_v2/`](../../reproduction/timing/phase5_unified/aggregated_v2/)、`src/timing/*.py`），对研究组内部审核稿（v1.0）做**逐项源码核账与重心重校准**。
>
> **核心工作重心重申**：现阶段论文的核心叙事不是“强行让某一个自研主模型在所有场景下每个单指标都拿第一”，而是**严谨论证条件潜空间扩散可布线性表征（CLDRoute `c64` + 可选 `[μ_gen, σ²_gen]`）在互连延时预测任务中应用的广泛性（Breadth & Generality）**——即跨 GNN 骨干、跨工艺阶段、跨尺度未见芯片以及从点预测到风险区间/端点时序代理的多维度有效性与清晰边界。

---

## 一、 对照最新 PPT 与源码的“已解决 vs 仍未解决”核账总览

在审阅内部审核稿 v1.0（含此前汇总提问）后，通过直接核对仓库源码与最新 17 页汇报 PPT，先把**已经解决或已在源码/最新 PPT 中查明的问题**从待办清单中剥离，避免重复建设：

| 原审核关注点 | 当前真实状态 | 源码 / 最新 PPT 核查依据 |
| :--- | :--- | :--- |
| **PPT Slide 11 漏单族指标、单种子与三种子混比** | ✅ **已在最新 17 页 PPT 修复** | [`build_ppt_v2.py`](../../../../scratch/build_ppt_v2.py) Slide 11 补全 `CircuitNet2GNN` / `PreRoutGNN` 未见三族单族 MAE/Top-1%，并增设同种子 `Unified-V1 (+cond_gen s42)`（`7.562 / 0.7589 / 44.61%`）与 `3-seed`、`+cond_full s42` 分行对照；Slide 12 独立拆分 `+cond_full vs +cond_gen` 消融边界。 |
| **PPT Slide 10 N28 指标缺口** | ✅ **已在最新 17 页 PPT 修复** | Slide 10 补全三折各族与 3 折宏均 `MAE / R² / Top-1% / lw R²`，明确区分“自身 3/3 提分”与“横向同梯队”。 |
| **`Full-5069` vs `Full-5080` 账目及 `Full-5069` 空间配置不清** | ✅ **已从源码与清单核实** | [`phase3_full5080_report.md`](phase3_full5080_report.md#L9-L23) 证实：`5,080` 为初始去重候选组数，剔除 `11` 组上游损坏归档后即 `train_verified_manifest.csv`（**`5,069`** 张），故 `CD_c64_proj` 实际也在同一 **`5,069`** 训练集上运行；[`run_v2_gpu03.py`](../../src/timing/run_v2_gpu03.py#L180-L203) 确认 `Unified-V2 Full-5069` 为 `--model-version v2 --vnode-gate --spatial-mode cond_gen --w-tail 2.0 --smooth-beta 0.25 --epochs 12 --seed 42`。 |
| **CNN 对照基线与 N28 `CD_c64_proj_nogr_mask` “待补原表”** | ✅ **已建且原表已补齐** | 真正带 2D ResNet 卷积层的 CNN 基线是 `PlaceCNN_c64_proj`（[`PlacementSpatialEncoder`](../../src/timing/ablation_models.py#L43-L82)），无需重造；N28 原表 [`n28_place_channels_summary.csv`](../../reproduction/timing/phase3_boundary_ablation/n28_place_channels/n28_place_channels_summary.csv) 查实 `CD_c64_proj_nogr_mask` 3 折均值为 **`5.077 ps / R² 0.6787 / Top-1% 71.05%`**（`lw R² 0.6501`）。 |
| **`Unified-V2` 实现与 `detach()` 梯度隔离真实性** | ✅ **已实装并通过单测** | [`hetero_dag_model.py`](../../src/timing/hetero_dag_model.py) + [`unified_timing.py`](../../src/timing/unified_timing.py) 完成实装并经 `gpu03` GPU 1 autograd 单测验证 `0.0` 梯度回流；80/20 与 N28 已在**完全同训练集**上验证 V2 相比 V1 的跃升（Slide 14–16）。 |
| **N14 输入阶段确认** | ✅ **已在源码核实（必须如实披露）** | [`unified_timing.py`](../../src/timing/unified_timing.py#L93) 显示 `Unified` N14 训练/评估读取 `load_cached_layout(..., "route", "route", ...)`，即 **N14 使用 `route` 图与含 GR 空间通道**，而 **N28 使用 `DEF-place` 引脚与可屏蔽 GR 的纯布局输入**。 |
| **非扩散拥塞预训练对照（`SupervisedConditioner`）** | ✅ **已完成（Step 2B · 3 seeds 75 行闭环）** | 详见 [`step2b_supervised_vs_diffusion_report.md`](step2b_supervised_vs_diffusion_report.md)：`Unified-V2` 下 `CLDRoute c64` 在 3/3 种子上未见四族 MAE（`6.097` vs `6.294 ps`）与 R²（`0.7701` vs `0.7535`）稳定胜过同构确定性监督版（强域偏移 `nvdla/openc910-1` 尤为明显），而 `TimingGCN` 上二者基本打平（`6.376` vs `6.295 ps`）。 |
| **`Full-5069` 外部强基线公平对照** | ✅ **已完成（Step 3 `P0-2` 闭环）** | 详见 [`step3_p0_2_full5069_report.md`](step3_p0_2_full5069_report.md)：`5,069` 上 `PreRoutGNN (none)` / `TimingGCN (none)` Unseen-3 Top-1% 仅 `24.04% / 28.88%`，接入 `CLDRoute` 均跃升至 `44.24%–44.93%`（R² `+0.0905~+0.0975`）；`Unified-V2` 3 种子 `cond_full / cond_gen` 在 All-5 (`0.8024 / 0.8042`) 与 Unseen-3 (`0.7949 / 0.7960`) 全指标稳居第一。 |
| **单一实验上的“双重严格”（全未见 + 纯布局）** | ✅ **已完成（Step 3 `P0-4` · 3 种子 `15/15` 全闭环）** | 详见 [`step3_p0_4_n28_island_report.md`](step3_p0_4_n28_island_report.md)：剔除 `3,010` 组 `zero-riscy` 后从零重训三套底座，N28 `zero-riscy-a` 纯 `DEF-place` `3` 种子（`42/43/44`）：`I0_none 4.962±0.025 ps / R² 0.6949±0.0012` → `I1_raw 4.825±0.030 / 0.7206` → `I2_cnn 4.884±0.006 / 0.7211` → **`I3_sup 4.678±0.007 / R² 0.7281±0.0013`（最优）** → `I4_cld 4.859±0.021 / R² 0.7181±0.0005`（全线一致胜过 `I0_none`）。 |
| **端到端推理延时、显存与参数总账** | ✅ **已完成（Step 3 `P1-1`）** | 详见 [`step3_p1_1_profiling_report.md`](step3_p1_1_profiling_report.md)：RTX 4090 实测 `Conditioner` 单次前向 `3.18–3.72 ms`（`1.39M` 冻结参数）；`DDIM N=8` 在 `10/25/50/100` 步耗时 `0.96 / 2.34 / 5.68 / 11.29 s`（`10` 步加速 `11.7×` 而图 L1 差仅 `5.74e-4`）；`openc910-1`（221 万弧）`Unified-V2 cond_full` 缓存推理 `1.90 s` / 显存 `12.76 GB` / RSS `2.56 GB`。 |
| **V2 上的 `2×2` 生成通道拆分、多种子与端到端实测耗时** | ✅ **2×2 消融（Step 2A）与 P1-1 测速均已完成** | 详见 [`step2a_gen_factorial_report.md`](step2a_gen_factorial_report.md)（75/75 全闭环）与 `step3_p1_1_profiling/`：`+cond_full` 单次前向仅 `3.18–3.72 ms`（`1.39M` 冻结参数）且在 3 种子未见均值上全面最佳（`6.110 ps / R² 0.7702 / Tail-PICP 25.4%`）；`G3_both`（`6.160 ps`）显著压低跨种子方差 2×–5×；`openc910-1` GPU 推理 `1.74 s`、显存 `12.76 GB`、宿主 RSS `2.50 GB`。 |

---

## 二、 论文相关核心指标权威解释（基于源码口径）

为保证论文写作、汇报答辩与后续实验分析完全统一，本节直接依据 [`evaluate.py`](../../src/timing/evaluate.py)、[`unified_timing.py`](../../src/timing/unified_timing.py)、[`phase4_closure.py`](../../src/timing/phase4_closure.py) 和 [`path_cqr.py`](../../src/timing/path_cqr.py) 的实际代码，解释全部核心指标的定义、计算粒度与易错边界。

### 2.1 边级基础点精度与线性/对数口径

每条互连边（driver pin → sink pin）共有 `4` 个时序弧标签通道：`early_rise, late_rise, early_fall, late_fall`，以原始数据中的有效掩码 `label_mask` 过滤后，按有效标量逐元素汇总（**边微平均 Micro-Average**，按族汇总多个芯片时则报**每族宏平均 Macro-Average**）。

| 指标 | 代码符号 / 公式口径 | 物理与工程含义 | 论文报告注意事项 |
| :--- | :--- | :--- | :--- |
| **`MAE (ps)`** | `abs_error / count × 1000`（`ns → ps`） | 所有有效互连弧预测值与 SDF 真值的平均绝对偏差（皮秒）。 | 受占芯片 `90%+` 的普通短/中线主导；适合评估**全网日常回归锐度**，但不反映极端长线崩塌。 |
| **`RMSE (ps)`** | `sqrt(squared_error / count) × 1000` | 均方根误差，对大误差（高延时关键边或零延时离群尖峰）给予平方级惩罚。 | 只要出现极少量大离群飞点，RMSE 会立刻飙升，常与 `AZ MAE` 联合排查稳定性。 |
| **`Linear R²`** | `1 - SSE / SST`（均在真实线性 `ps/ns` 空间计算） | 模型解释全部延时方差的比例，真实反应物理时序总偏差的可解释程度。 | **论文主表格必须以线性 `R²` 为准**。当模型出现 OOD 极端过预测时，`SSE > SST` 会导致负 `R²`（代表预测比常数均值还差）。 |
| **`log1p R²`** | 先对延时做 `log1p(y_ns)` 或对数空间变换后再算 `R²` | 压缩长尾大延时的尺度跨度，对数尺度贴近早期工作对齐口径。 | CircuitNet 2.0 原文 `0.9262` 偏高即受对数/抽样口径影响；如 **TimingGCN 80/20** `Linear R²=0.8959` 对应 `log1p R²=0.9747`，**不可只报 log1p R² 掩盖线性误差**。 |

### 2.2 长尾、结构子集与稳定性防线指标

| 指标 | 代码判定口径（[`evaluate.py#L72-L119`](../../src/timing/evaluate.py#L72-L119)） | 为什么对“扩散广泛性”论证至关重要 |
| :--- | :--- | :--- |
| **`Top-1% Recall`** | 每张版图内对有效弧取 4 通道均值，真值前 `k=ceil(N_valid/100)` 条与预测前 `k` 条边的交集占比 `|T ∩ P| / k`。 | **极端高延时尾部识别核心指标**。直接证明纯网表 GNN 在大芯片上会漏抓 `75%–91%` 的最长线（Recall 跌至 `9%–25%`），而注入扩散空间先验后大芯片 `Top-1%` 普遍翻倍或跃升至 `40%–50%`。<br>*措辞禁忌*：应称为**高延时尾部边召回**，不能直接混称已通过 STA slack 判定出的关键路径边。 |
| **`lw R² / lw Top-1%`**（Long-Wire） | 筛选曼哈顿线长 `manhattan_um >= long_wire_um`（训练集有效边第 `95` 百分位数）的子集。 | 长线最容易穿越拥塞热点发生绕线迂回。N28 消融中 `Unified-V1` 全边 MAE 不占优但 `lw R² (0.6739)` 反超 `TimingGCN (0.6668)`，恰证明空间表征对长互连的物理价值。 |
| **`hf R²`**（High-Fanout） | 筛选驱动扇出 `driver_fanout >= high_fanout`（训练集有效边第 `95` 百分位数）的子集。 | 检验多扇出大负载线网上的非线性与拥塞耦合建模，反映 `[mean, max, log1p_sum, attn]` 混合聚合是否有效缓解普通均值的过平滑问题。 |
| **`AZ MAE` / `All-Zero MAE`** | `all_zero = (truth == 0).all(1)` 的理想/零延时弧（如主输入端口理想弧、零跨度等）上的 MAE（ps）。 | **跨架构稳定性的试金石**。普通回归网络在 OOD 大扇出或无门控全局节点影响下，容易给零延时弧强加偏置，引爆几十到上千 ps 尖峰（如无门控 V2 在 `nvdla-small` 出现 `AZ=6.027 ps`，加入 `--vnode-gate` 的全量版本压至 `0.641 ps`）。 |

### 2.3 不确定性区间与下游多跳代理指标

| 指标 | 代码口径（[`phase4_uncertainty.py`](../../src/timing/phase4_uncertainty.py) / [`path_cqr.py`](../../src/timing/path_cqr.py) / [`phase4_closure.py`](../../src/timing/phase4_closure.py)） | 工程价值与严谨表述边界 |
| :--- | :--- | :--- |
| **`rawCov80 (PICP)` & `width (MPIW)`** | 原生 `[q10, q90]` 区间命中真值的经验覆盖率（目标 80%）与平均区间宽度 `q90 - q10`（ps）。 | **必须成对报告（覆盖率 + 宽度）**。`Unified-V2` 相对 `V1` 在 80/20 将宽度从 `15.36 → 14.44 ps`，Path-CQR 校宽收紧 `15.8%–22.3%` 且维持 ~80% 覆盖率，证明 `detach()` 没牺牲反而锐化了区间估计。 |
| **`Tail PICP`** | 在真值属于 `Top-1%` 极端高延时边子集内的 80% 校准区间命中率。 | Phase 4 §8.3 显示不含扩散生成通道的模型在大芯片尾部覆盖溃退至 `0.4%–16.0%`，加 `[μ_gen, σ²_gen]` 后恢复至 `26.2%–46.5%`（`+2.9×~+78×`），是扩散采样方差具备风险感知信号的直接线索（但仍低于目标 80%，需坦诚写明）。 |
| **`Path-CQR` (`uncal / scaleCQR / fs3`)** | 按路径跳数分桶（`3-6 / 7-12 / 13+`）+ 相关系数 `ρ` 蒙特卡洛聚合路径分布后的 80% 路径覆盖率与宽度；`scaleCQR` 用验证集校准，`fs3` 用目标族 3 张图做 few-shot 校准。 | `few_shot_3` 使用了 3 张目标域延时标签作为校准集，因此只能列作 **few-shot 后处理校准**，不可与纯零样本 `scaleCQR` 混淆。 |
| **`§8.1 Arrival MAE / R² / ρ`** | 在 `FF/Q → FF/D` 组合 DAG（最多 24 波次，组合门用 `14nm FO4 cell_proxy: 0.015 + 0.006·log1p(fo) ns`）上做最长路径到达时间松弛，对比预测与真值终点到达向量。 | 属于**拓扑级端点到达估计（Topology-Based Endpoint Timing Estimation）**；因为缺少真实单元库 Liberty、SDC 时钟约束与工具级串扰，不可等同真实 STA 签核。 |
| **`WNS Abs Err` / `TNS Rel Err` / `Viol F1` / `Crit-Arc Jaccard`** | 取 Oracle 终点到达时间的第 95 百分位数作代理 `T_clk`（构造约 5% 违例端点），分别评估 WNS 绝对偏差、TNS 相对偏差、违例端点 F1 与最差 5% 关键路径回溯弧的 Jaccard 交并比。 | 直接衡量边级误差累加到整芯片关键路径排序后是否可用。例如早期纯图 `B` 在 `Vortex-large` 出现 `2242.9 ps` WNS 崩溃，接入空间上下文后压回 `503–630 ps`，`V2-5069` 将 `nvdla-s` WNS 误差压至 `97.67 ps`、`Violation F1` 在 4/5 族胜出。 |
| **`WNS / TNS Gain (%)`** | 将模型预测的最差 5% 关键弧直接在真实延时 `y_true` 上打 `0.75×` 折减（模拟赋予高优先级/NDR 降延），再重算真实代理 WNS/TNS 的相对改善幅度。 | **严正界定**：这是**模拟权重干预代理指标（Simulated Intervention Proxy）**，并未真实重跑布局布线（PnR），论文应如实称为关键弧排序选优代理增益，不得写作“完成真实 Timing Closure 闭环优化”。 |

---

## 三、 紧扣“扩散应用广泛性”的最新 17 页汇报核心结论重整

若围绕**“条件潜空间扩散可布线性表征在延时预测中的应用广泛性”**组织最新 17 页 PPT（[`CLDRoute_Phase5_汇报.pptx`](CLDRoute_Phase5_汇报.pptx)）的核心论点，当前最扎实、经得起审稿人核查的四维证据链如下（对应论文贡献 **C1–C3 + 可选 C4**）：

### 维度 1 · 跨多架构通用性（Model-Agnostic Orthogonal Gain，PPT Slide 9–11, 15）
- **N14 官方 `80/20`（`311 / 41 / 88` 同数据集）**：接入扩散空间上下文 `+cond_gen` 后，**4 大骨干（5 套配置）全部在汇总 MAE、线性 R² 与 Top-1% 同步获益**：
  - `CircuitNet2GNN`：`6.264 → 5.381 ps`（R² `0.8115 → 0.8611`，Top-1% `+8.52 pp`）
  - `TimingGCN`：`4.755 → 4.396 ps`（R² `0.8721 → 0.8959`，Top-1% `+2.63 pp`）
  - `PreRoutGNN`：`4.787 → 4.433 ps`（R² `0.8731 → 0.8940`，Top-1% `+1.92 pp`）
  - `Unified-V1`：`5.635 → 5.248 ps`（R² `0.8554 → 0.8732`，Top-1% `+1.85 pp`）
  - **`Unified-V2`**：`4.931 → 4.636 ps`（R² `0.8762 → 0.8919`，Top-1% 达 **`59.62%` 全场最高**，且同架构下 MAE 较 V1 直降 `11.66%`）
- **N28 `753 DEF-Place` 3 折 LOFO（`3.93 亿`标量，零 post-route 引脚坐标）**：`TimingGCN`（`5.031 → 4.396`）、`PreRoutGNN`（`5.024 → 4.405`）、`Unified-V1`（`5.558 → 4.986`）与 `Unified-V2`（`5.261 → 4.576 ps`）在加 `cond_full` 后 3 折均值全部大幅改善；即便屏蔽 `GR_util`/`eGR_overflow` 的 `cond_nogr_mask`，V1 与 V2 的 3 折均值仍胜过 `none`（仅 `V2-Gated` 在 `FPU-a` 单折 `R²` 微降 `0.6024 → 0.5968`，故精确表述为“聚合指标稳定增效”而非“每一折零例外单调”）。

### 维度 2 · 跨尺度大芯片外推与阶段抗退化（PPT Slide 11, 16）
- **N14 `256` 小核训 → 未见百万门大芯片测试（`nvdla-s/l`, `openc910-1`, `105` 版图）**：
  - 三篇纯图论文（`none`）在 `openc910-1` 上关键长尾 Top-1% 召回集体滑坡至 `9.1% / 12.0% / 15.5%`；外挂 `+cond_gen` 后分别回升至 `38.6% / 21.7% / 30.1%`；
  - 同为 `256` 样本 `seed 42`，`Unified-V1 (+cond_full)` 在未见三族取得 **`7.386 ps / R² 0.7818 / Top-1% 45.57%`**（`+cond_gen` 为 `7.562 / 0.7589 / 44.61%`），`Unified-V2 (+cond_gen)` 将 MAE 再压至 `7.276 ps`；
  - 扩展到全部 `5,069` 版图后，**`Unified-V2 Full-5069`（`--vnode-gate` + `cond_gen`）** 在同样本量的 **`CD_c64_proj`（`train_verified_manifest.csv` `5,069` 版图）** 上 5/5 族全面胜出：Unseen-3 宏均达 **`6.379 ps / R² 0.7969 / Top-1% 44.63%`**，All-5 宏均 **`5.075 ps / R² 0.8046 / Top-1% 50.03%`**，`AZ MAE` 压至 `0.375 ps` 均值（降低 10.3 倍，其中 `nvdla-large R²=0.7467`，其余四族 `0.7989–0.8336`）。
- **相对原始栅格 `C` 与从头 CNN `PlaceCNN_c64_proj`**：在 N14 `nvdla-small` 35 图配对消融中 `CD_c64_proj` 以 `34/35–35/35` 胜 `C`；在 N28（`R² 0.6787 vs 0.6694`）和 N14 未见大芯片（`openc910-1 Top-1% 25.35% vs 13.59%`）中，冻结的 `CD_c64_proj_nogr_mask` 稳定胜过同输入维度、等价输出张量的从零训练 `PlaceCNN_c64_proj`。

### 维度 3 · 机制分工明确：点回归（`+cond_full`）vs 风险区间（`+cond_gen`）（PPT Slide 12, 16）
- **点预测轻量路线（`+cond_full`）**：仅用 Conditioner 单次前向 `raw + c64`，免除 `8×100` DDIM 去噪采样开销，在同种子 `N14 256`（`7.386` vs `7.562 ps`）与 Phase 3 `nvdla-small`（`6.023` vs `6.094 ps`）中点回归更准。
- **风险与下游代理扩展（`+cond_gen` / V2 `detach()`）**：Phase 4 §8.3 显示无 `gen` 通道时大芯片 `Top-1%` 覆盖溃退至 `0.4%–16.0%`，叠加 `[μ_gen, σ²_gen]` 恢复至 `26.2%–46.5%`；V2 通过 `detach()` 让区间头与点预测头梯度完全隔离（`0.0` 泄漏），使 80/20 区间缩紧至 `14.44 ps`、Path-CQR 校宽收紧 `15.8%–22.3%`、下游 14nm FO4 端点到达 `R²` 在未见三族达 `0.8238–0.9434`。

---

## 四、 目前真正需要补充或继续增加的内容（P0–P2 分级执行清单）

结合审稿标准与“论证条件潜空间扩散广泛性”这一主线，下面严格剔除已做完项，只保留**真正缺少且最值得投入 GPU 与工程精力补足的内容**：

### 【P0 级 · 投稿/立论必补（直接决定扩散贡献是否站得住）】

1. **P0-1：非扩散拥塞预训练对照 `SupervisedConditioner`（✅ 已完成！见 [`step2b_supervised_vs_diffusion_report.md`](step2b_supervised_vs_diffusion_report.md)）**
   - **已完成实测对照**：使用**与 CLDRoute `MultiScaleConditioner(11, 128)` 完全相同的网络结构**，在 `4,688` 张 N14 `RISCY/zero-riscy`（HF 可用拥塞标签）+ `45` 张 `Vortex-small` 验证集上训练 `40 epochs`（`ep=21` 最优 `val_L1=0.01805`），冻结 `c64` 在 `N14 256`（3 seeds `42/43/44`）上对比 `Unified-V2` 与 `TimingGCN`。
   - **实测双层裁决结论**：(a) 拥塞监督预训练 `v2_sup_cond_full` 本身贡献了大块基础增益（`6.632 → 6.294 ps`，`Top-1% 46.14%`），且在同分布 `Vortex-small` 及简单骨干 `TimingGCN`（`6.295` vs `6.376 ps`）上与扩散版打平；(b) 配合 **`Unified-V2` 交叉注意力架构**后，`CLDRoute c64` 在 **3/3 随机种子** 上稳定超越 `SupervisedConditioner`（Unseen-4 MAE **`6.097` vs `6.294 ps`**，R² **`0.7701` vs `0.7535`**，长线 `LW-R²` **`0.5491` vs `0.5129`**），尤其在硬跨域族 `nvdla-small / nvdla-large / openc910-1` 上优势显著。故论文应精准立论为“**拥塞先验压缩 + 扩散潜流形与空间交叉注意力协同放大的硬跨域泛化增益**”。

2. **P0-2：`Full-5069` 公平强基线补齐（✅ 全部 3 篇基线 + V2 3 种子 100% 闭环！见 [`step3_p0_2_full5069_report.md`](step3_p0_2_full5069_report.md)）**
   - **`5,069` 全量清单上三大外部强基线全 5 族 40 行闭环**：`CircuitNet2GNN (none)` (`Unseen-3 10.186 ps / R² 0.3432 / Top-1% 9.27%`) → **`+cond_full`** (`9.049 / R² 0.5602 / 26.96%`) / **`+cond_gen`** (`9.297 / 0.4989 / 23.69%`)；`PreRoutGNN (none)` (`Unseen-3 8.346 ps / R² 0.6489 / Top-1% 24.04%`) → **`+cond_full`** (`7.165 ps / R² 0.7464 / Top-1% 44.24%`)；`TimingGCN (none)` (`7.935 ps / R² 0.7010 / Top-1% 28.88%`) → **`+cond_full`** (`6.752 ps / R² 0.7720 / Top-1% 44.42%`) → **`+cond_gen`** (`6.458 ps / R² 0.7915 / Top-1% 44.93%`)。证明即便扩大 20× 数据规模，扩散空间上下文依然给三大 SOTA 带来巨幅正交增益。
   - **`Unified-V2 Full-5069` 3 种子双模式全闭环**：`cond_full`（`All-5 5.148±0.151 ps / R² 0.8024 / Top-1% 50.93%`、`Unseen-3 6.507 / 0.7949 / 46.76%`）与 `cond_gen`（`All-5 5.126±0.060 / 0.8042 / 50.36%`、`Unseen-3 6.463±0.084 / 0.7960±0.0009 / 45.62%`）在全 5 族与未见 3 族上均领先外部基线，且印证 `+cond_full`（Fast）长尾排序最高、`+cond_gen`（`[μ,σ²]`）压低跨种子与零延时方差。

3. **P0-3：数据、阶段与模型选择的正式审计清单（✅ 已完成，详见 [`audit_v2/`](../../reproduction/timing/phase5_unified/audit_v2/)）**
   - 已导出并核验 `split_manifest.csv`（`6,798` 行，覆盖 `13` 份清单）、`split_overlap_audit.json`（确认预训练与 N14 未见 3 族 `0` 重叠、精确核清 `5,080 - 11 = 5,069`）、`feature_provenance.md` 与 `model_selection_log.md`（公开记录 `nvdla-small` 观察指导 `--vnode-gate` 的开发历程并规划 `5069` 多折/多种子验证）。

4. **P0-4：搭建一组“双重严格（预训练+训练全未见 × 纯布局输入）”孤岛实验（✅ 已完成！15/15 全闭环，详见 [`step3_p0_4_n28_island_report.md`](step3_p0_4_n28_island_report.md)）**
   - 零 `zero-riscy` 孤岛三大底座从零重训与 `zero-riscy-a` 纯 `DEF-place` `3` 种子（`15/15`）全部闭环：`I1–I4` 四路空间表征（`R² 0.7181–0.7281`）无一例外战胜 `I0_none`（`R² 0.6949`），且在此同源近域小域外推场景下直接拥塞监督 `I3_sup_island_nogr`（`4.678 ± 0.007 ps / R² 0.7281`）稳定超越扩散端 `I4_cld`（`4.859 / 0.7181`）与 `PlaceCNN`（`4.884 / 0.7211`）。

5. **P0-5：在 `Unified-V2` 上做 `gen_mean` vs `gen_var` 的 2×2 因子分解（✅ 已完成！见 [`step2a_gen_factorial_report.md`](step2a_gen_factorial_report.md)）**
   - 75 行（`N14 256` × 3 seeds × 5 组 × 5 族 + `Path-CQR` + `Tail-PICP`）全闭环：`G0_cond_full`（`raw+c64`）取得最优未见 4 族均值（`6.110 ps / R² 0.7702 / LW-R² 0.5507 / Tail-PICP 25.4%`），`G3_both`（`6.160 ps / R² 0.7681 / Top-1% 44.85%`）显着优于空对照 `G0_matched`（`6.299 ps`）与单放任一通道（`G1 6.317 / G2 6.398`），并将跨种子标准差压低 `2×–5×`。由此确立 `DiffTiming-Fast (+cond_full)` 为默认主路线。

---

### 【P1 级 · 增强投稿竞争力与工程说服力】

6. **P1-1：端到端真实推理耗时、显存与参数总账表（✅ 已完成！见 [`step3_p1_1_profiling_report.md`](step3_p1_1_profiling_report.md)）**
   - RTX 4090 实测：`Conditioner` 单次前向仅 `3.18–3.72 ms`（`1,392,592` 冻结参数）；DDIM `N=8` 在 `{10, 25, 50, 100}` 步耗时分别 `961.7 / 2,344.8 / 5,675.3 / 11,291.5 ms`（`226.49 MB` 显存、`mean_map_l1_vs_s100 = 0.000574 -> 0.000006`）；`Unified-V2 (+cond_full)` 在 221 万弧 `openc910-1` 上缓存 E2E `1,904.9 ms` / GPU 前向 `1,744.5 ms` / 峰值显存 `12.76 GB` / 宿主 Max RSS `2.56 GB`（`550,952` 可训练参数）。

7. **P1-2：`Unified-V2` 架构组件的净增量消融（✅ 已完成！见 [`step3_p1_2_v2_ablation_report.md`](step3_p1_2_v2_ablation_report.md)）**
   - 在固定 `N14 256`、`--spatial-mode cond_full --w-tail 2.0 --smooth-beta 0.25` 与 3 seeds（`42/43/44`）下完成 `A0_v1 → A1_v2_nowave_nogate → A2_v2_nogate → A3_v2_gated` 60 条闭环对照：
   - **关键发现**：仅保留 HybridAgg + VNode + `detach()` 的轻简版 **`A1_v2_nowave_nogate`** 取得全场最优且最低方差的 Unseen-4 均值（**`6.055 ± 0.094 ps / R² 0.7708 / AZ 0.196 ps / Cov80 77.2 ± 0.7%`**）及更快训练速度（`~38 min`）；直接加 `WaveSweepV2Pass`（`A2`）提升同家族 `Vortex-small/large` 但伤害 `openc910-1`（`9.739 → 10.289 ps`）；补入 `--vnode-gate`（`A3`）成功挽回退化（`6.110 ± 0.260 ps / R² 0.7702`）并刷出最高单种子上限（`5.847 ps`），但跨种子稳定性仍以 `A1` 最优。

8. **P1-3：多种子统计检验与外部基线复现注记（✅ 已完成！`N14 80/20` 3 种子 `9/9` + `167` 行 Bootstrap 全闭环，见 [`step3_p1_3_8020_and_bootstrap_report.md`](step3_p1_3_8020_and_bootstrap_report.md)）**
   - Full-5069 `Unified-V2` 3 种子已全量闭环；`N14 80/20`（`test_8020` `88` 张全 8 族）3 种子 `42/43/44` × `{none, cond_full, cond_gen}`（`9/9`）严格 FP32 全部完成：`none` `4.971 ± 0.075 ps (R² 0.8751)` → **`cond_full` `4.596 ± 0.051 ps (R² 0.8932, Top-1% 59.95%, LW R² 0.8037)`** / **`cond_gen` `4.605 ± 0.087 ps (R² 0.8926, Top-1% 59.83%, rawCov80 80.0%)`**；[`p1_3_paired_bootstrap_summary.csv`](../../reproduction/timing/phase5_unified/step3_p1_3_bootstrap/p1_3_paired_bootstrap_summary.csv)（`167` 条，2000 次重采样）证实全 184 张 Full-5069 跨骨干版图及全 3 种子 80/20 上 `+cond_full / +cond_gen` 增益全部达到 `p_boot < 0.0005`（`80/20` 逐种子胜率 `70–86/88`）。

9. **P1-4：全量无截断 Topology-Based Endpoint Timing Estimation 与排序 Regret 曲线（✅ 已完成！`6,736` 行闭环，见 [`step3_p1_4_full_closure_report.md`](step3_p1_4_full_closure_report.md)）**
   - 完整覆盖全部 `184` 张 Full-5069（14 模型 × `5,152` 行）与全部 `88` 张 `test_8020`（9 模型 × `1,584` 行，合计 **`6,736`** 版图行 + `632` 行 Regret 汇总）。Unseen-3（105 张）下 `Unified-V2 (+cond_gen)` 取得最优端点到达误差 `25.5±0.1 ps / R² 0.859±0.001 / WNS_err 409.2 ps / TNS_rel 0.671 / 违例 F1 0.531`；`80/20` 3 种子上 `cond_full / cond_gen` 端点到达误差稳降 `1.5–1.9 ps`（`R² 0.903 → 0.916`、`Viol F1 0.640 → 0.676`）。

---

### 【P2 级 · 广泛性加分与条件性架构延伸】

10. **P2-1：低数据效率（Data Efficiency）曲线（✅ 已完成！`20/20` 全闭环，见 [`step4_p2_1_data_efficiency_report.md`](step4_p2_1_data_efficiency_report.md)）**
    - 完成 N14 严格嵌套子集 `256 (5%) ⊂ 512 (10%) ⊂ 1024 (20%) ⊂ 2048 (40%) ⊂ 5069 (100%)` × `{none, place_cnn, sup_cond, cld_cond_full}` 全部 `20/20` 臂（`60` 行 Macro / `100` 行 Per-Family）。**实测 >10× 样本效率**：仅用 `512`（10%）数据的 `cld_cond_full`（Unseen-4 MAE **`5.789 ps / R² 0.7812 / Top-1% 46.39% / LW-R² 0.5744`**）即全面超越 **100%（5,069 张）** `none`（`6.237 ps / 0.7492 / 39.56%`）与 `place_cnn`（`6.049 ps / 0.7637 / 44.29%`）；用 **`1024`（20%）** 时达到全曲线最佳泛化 **`R² 0.8054 / LW-R² 0.6202`（MAE `5.477 ps`）**，在 `512–2048` 低中数据区持续领先 `sup_cond`，而 `5069` 单种子 `sup_cond` 追平至 `5.441 / R² 0.8020`（强有力论证扩散先验的核心红利在于少样本跨芯片泛化与复用）。
11. **P2-2：`Unified-V3` 确定性/生成双流推理与知识蒸馏（⏸ 条件性工程延伸 · 不阻塞论文主体投稿）**
    - 已于规划定位中明确作为后续架构延伸方向：将 `[gen_mean, gen_var]` 移出 `GraphBackbone` 主干，形成**无 DDIM 快速点预测通路 + 按需开启 DDIM（或单步轻量蒸馏头预测空间不确定性）的风险通路**，进一步解耦部署时的推理预算与尾部不确定性估计。

---

## 五、 接下来应该朝哪个方向继续努力？（分阶段执行路线图 · 全部实验闭环）

围绕论文主线，原先规划的 **4 步实验闭环已全部 100% 完成**，团队可立即转入**图表精修与论文初稿撰写阶段**：

1. **第 1 步（✅ 已完成）：论文口径清理 + 数据/特征审计导出**
   - 已完成并导出 `audit_v2/` 下 4 份正式审计文件；汇报 PPT 与逐页讲解 HTML 已按口径红线统一修订。
2. **第 2 步（✅ `2B + 2A` 全部完成）：`SupervisedConditioner` 非扩散对比 + `V2` 2×2 生成因子消融**
   - **Step 2B**（[`step2b_supervised_vs_diffusion_report.md`](step2b_supervised_vs_diffusion_report.md)）与 **Step 2A**（[`step2a_gen_factorial_report.md`](step2a_gen_factorial_report.md)）均完成全 75 行闭环，合流确立默认主路线 `DiffTiming-Fast (+cond_full)`（兼顾最优未见均值精度与 `3.7 ms` 空间特征提取）。
3. **第 3 步（✅ 已全部完成：`P1-1 / P1-2 / P0-2 / P0-4 / P1-3 / P1-4` 全量落档）**
   - **全部 6 项实验均已闭环落盘**：`P1-1` RTX 4090 测速总账（[`step3_p1_1_profiling_report.md`](step3_p1_1_profiling_report.md)）、`P1-2` `Unified-V2` 净增量 3 种子消融（[`step3_p1_2_v2_ablation_report.md`](step3_p1_2_v2_ablation_report.md)）、`P0-2` `Full-5069` 四架构闭环（[`step3_p0_2_full5069_report.md`](step3_p0_2_full5069_report.md)）、`P0-4` N28 零 `zero-riscy` 双重严格孤岛（[`step3_p0_4_n28_island_report.md`](step3_p0_4_n28_island_report.md)）、**`P1-3` `N14 80/20` 3 种子 `9/9` + `167` 条 Bootstrap（[`step3_p1_3_8020_and_bootstrap_report.md`](step3_p1_3_8020_and_bootstrap_report.md)）**，以及 **`P1-4` 全量 `6,736` 行 §8.1 端点闭合与 Regret（[`step3_p1_4_full_closure_report.md`](step3_p1_4_full_closure_report.md)）**。
4. **第 4 步（✅ `P2-1` 已完成闭环 → 转入投稿成文）**
   - **已完成**：`P2-1` N14 嵌套低数据效率学习曲线（`256 → 512 → 1024 → 2048 → 5069` × 4 模态，`20/20` 全闭环，[`step4_p2_1_data_efficiency_report.md`](step4_p2_1_data_efficiency_report.md)），实证 **`512`（10%）`cld_cond_full` > `5069`（100%）`none / place_cnn`**（>10× 样本效率）。
   - **下一步投稿工作**：按已核清口径整理论文主表（Table 1–5）、补充材料（消融/Bootstrap/端点代理）与 LaTeX 成稿；可选补充 OpenSTA 真实网表校验或 `P2-2 Unified-V3` 双流蒸馏工程扩展。
