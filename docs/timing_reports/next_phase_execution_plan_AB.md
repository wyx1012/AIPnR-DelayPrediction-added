# Phase 5 改进与投稿收束执行方案（方案 A vs 方案 B）

> **目的**：整合审稿战略定位（针对 **IEEE TCAD / DATE / ASP-DAC** 与 **DAC / ICCAD** 不同投稿要求）与架构级算法优化路线，形成面向现有代码库 [`src/timing/`](../../src/timing/) 与集群环境（`gpu03` 96 GiB PRO6000、`gpu04` 24 GiB RTX 4090）的可直接执行方案，并明确投稿顺序与学术规范边界。

---

## 一、 统一战略立意（解决“无 `.lib/.sdc`”质疑）

- **标题与核心 Claim 精准收敛**：
  > ***Placement-Stage Interconnect Timing Prediction and Risk-Aware Critical-Path Identification via Multi-Scale Diffusion Congestion Conditioning***
- **物理边界透明声明**：不虚宣在无完整 Liberty `.lib` / SDC 下的真实 Sign-off OpenSTA closure；将 [`src/timing/phase4_closure.py`](../../src/timing/phase4_closure.py) 定位为 **Pre-Route 关键路径排序与 25% 减延优先权代理验证**（`wire_only` 与 `14nm FO4 cell_proxy` 双口径）。
- **可零成本直接复用的现有资产**：
  - 集群预解码缓存：[`reproduction/timing/phase3_full5080/cache/layouts`](../../reproduction/timing/phase3_full5080/)（`5,276` 张 N14 布局）与 `gen_cong`（`463` 张导出扩散均值/方差图）。
  - 拓扑与语义资产：N14 `nodes.npz` 已自带 `inst/term` 命名（如 `FE_OFC0_n1/I`、`FE_OFC0_n1/Z`，可直接解析 **`cell_edges`** 与引脚终端角色 `I/Z/ZN/A*/D/Q/CK`，无需额外下载全量 `graph_features`）；N28 `753` 队列已通过 `circuitnet.lef` + `DEF` 重建精确实例 macro 型号。
  - 残差基准验证：Track 3 已实证 `asinh` 残差学习可令 `CD_c64_proj` 在 N14 全 5 族站上 **`R² = 0.791–0.809`** 且全族 `all_zero MAE <= 0.256 ps`。

---

## 二、 方案 A：最小闭环收束方案（面向“先投会议 DATE/ICCAD/DAC”或独立成文投 IEEE TCAD，约 3–5 天）

适用于 **不重做大规模网络重写、以最短周期补齐硬伤并成文** 的节奏，聚焦以下 3 项精准手术式补强：

### Step A1 · §8.3 路径粒度 Split Conformal Calibration（约 2 小时 GPU+CPU）
- **改造文件**：[`src/timing/phase4_uncertainty.py`](../../src/timing/phase4_uncertainty.py)
- **解决痛点**：目前仅在单边做 Split CQR 再经 `rho_layout = 0.05` 蒙特卡洛求和，导致多跳深路径在 `Vortex-large`/`nvdla-large` 上路径 80% 覆盖率为 `0%`。
- **具体实现**：
  1. 沿用 `extract_top_paths_from_layout`，在 `48` 个 `Vortex-small` 验证布局的候选长路径上按跳数分桶（`[3–6]`, `[7–12]`, `[13+]` hops）。
  2. 直接计算每条真实路径和 $y_{\text{path}}$ 与模型独立/相关性累加区间 $[q_{10}^{\text{path}}, q_{90}^{\text{path}}]$ 的路径级非一致性分数：
     $$s_{\text{path}} = \max\big(q_{10}^{\text{path}} - y_{\text{path}},\; y_{\text{path}} - q_{90}^{\text{path}}\big)$$
     或相对尺度分式分数 $s_{\text{path}} / \max(w_{\text{path}}, \epsilon)$，在分桶内取 $80\%$ 保形分位数 $\Delta_{\text{path}}^{(b)}$。
  3. 导出 `calibration_paths.json`，在全 5 族测试路径上验证校准后路径级 80% CI 稳定收敛至 `~80%`。

### Step A2 · 补齐同台外部 SOTA 时序 GNN 基线与正交增量对比（约 2–3 天）
- **新增脚本**：`src/timing/external_baselines.py`（实现 / 对齐文献标准拓扑基线）
- **纳入方法**：
  1. **CircuitNet 2.0 官方 GNN**（*ICLR 2024* / `Yang et al.` DGL 构图契约）
  2. **TimingGCN (`TimingPredict`, *DAC 2022*)**（STA 启发的拓扑层序单向/双向消息传递 + `max/mean/sum` 聚合 + `cell_edge` 与 `net_edge`）
  3. **PreRoutGNN (*AAAI 2024* 核心结构对照)**（全局自编码/拓扑保序 + 局部残差）
- **统一验证划分与双口径报告**：
  - 切分 1：**`CircuitNet 2.0` 官方 `80/20` 划分**（同时报告官方对数空间检查与我们线性 `ns/ps` 真值方差口径 `R² / MAE / Top-1%`，清晰解释文献 `0.9262` 的口径差异）。
  - 切分 2：**N14 `256`-队列跨全 5 族评测（184 布局）** + **N28 `753` `DEF-place` 3 折 LOFO**。
- **核心消融对照矩阵**：
  - 对比 `{TimingGCN, PreRoutGNN}`（纯图原版） vs **`{TimingGCN, PreRoutGNN} + CLDRoute Context (CD_c64_proj & gen_var)`**，验证 CLDRoute 多尺度空间上下文对任何最强纯图 SOTA 均具有正交提分效应。

### Step A3 · 成文与图表收口
- 若先投顶会（推荐路径，见第五节伦理规范）：精选 Core Story（N14 跨架构 + N28 去泄漏 `DEF-place` + 外部 SOTA 正交增量 + 路径级 CQR）。
- 若只投期刊（一次性完整长文投 TCAD，不反投会议）：全量并入 `5,069` 3 种子审计、4 轨边界消融与 §8.1/§8.2/§8.3 全貌。

---

## 三、 方案 B：统一强主模型升级方案（正面刷新全部指标，约 10–14 天）

旨在把 **Net+Cell 异构图深度推理**、**早期估算残差**、**CLDRoute 多尺度空间上下文+方差** 与 **路径校准分位数** 合拢为一个毫无短板的单一强架构，彻底消除 `5,069` 长训的负 `R²` 与 `all_zero` 尾巴。

### Milestone 1（第 1–3 天）：异构 DAG 主干 + Terminal 物理语义（`src/timing/hetero_dag_model.py`）
1. **构建 `net_edge` + `cell_edge` 异构双边图**：
   - 在 [`dataset.py`](../../src/timing/dataset.py) / [`layout_cache.py`](../../src/timing/layout_cache.py) 加载时，按 `inst` 匹配同实例非时序引脚 `in_pin → out_pin` 生成 **`cell_edge`**，与跨线网 `driver → sink` 的 **`net_edge`** 构成统一异构图（N14 零额外下载直接可用；N28 附加 LEF+DEF 精确驱动强度等级）。
2. **补充零成本网表特征**：
   - 节点新增 Terminal 类型 Embedding（`I/A*/Z/ZN/D/Q/QN/CK/SI/SE`）与优化单元提示（如 Innovus `FE_OFC` 缓冲器标记）及下游 1 跳负载扇出和代理。
3. **混合层级化 DAG 消息传递**：
   - `L=2` 异构局部双向交互后，复用 `phase4_closure.py` 的 24 级拓扑 wave 做前向驱动流与反向关键度传播，聚合由纯 `mean` 改为 **`[mean, max, attn]` 拼接**，显式捕捉组合路径 `max` 主导特性。

### Milestone 2（第 4–6 天）：统一残差 + 空间交叉注意力 + 分位数主头（`src/timing/unified_timing.py`）
1. **默认启用残差目标**：
   - `(place, route)` 模式：沿用 Track 3 有符号 `asinh((d_route - d_place) / scale)`。
   - 纯 placement 无 `d_place` 时：以解析 Elmore 几何基线 $d_{\text{elmore}}(u,v) \propto L \cdot (\frac{1}{2}L + \text{fanout}_{\text{sink}})$ 构成粗基准，预测 `d_route - d_elmore`。同时默认开启 `--clamp-fanout` 与 `--clamp-geom`。
2. **空间融合升级**：
   - 将 `ArcSpatialSampler` 固定 7 点池化扩展为 **Net Bounding-Box 多点/Steiner 覆盖区 + `ContextProjector` 交叉注意力**，并将 `c64`（多尺度确定性残差）与 `gen_cong`（扩散均值/方差 `[gen_mean, gen_var]`）通过分尺度 `LayerNorm` 共同接入解码器。
3. **单一输出头 + 复合损失 + 多族稳健早停**：
   - 主头直接输出 4 路 `[P10, P50, P90]` 分位数（`P50` 即主点预测），取消“独立点模型 + 独立不确定性模型”的割裂。
   - 损失函数：`Pinball/Huber(P10, P50, P90) + w_tail * Top-5%-Arc Weighted Loss + λ * Sampled-Path-Sum MSE`。
   - 早停校验在 `Vortex-small` + 微型跨拓扑探针子集上联合选优，并在 `gpu03` (96 GiB) 跑通 3 随机种子验证。

### Milestone 3（第 7–10 天）：Path-Level CQR + `2×3` 正交矩阵 + §8.1 复跑（`gpu03` + `gpu04` 并行）
1. 在 **CircuitNet 2.0 80/20**、**N14 全 5 族** 与 **N28 `753 DEF-place`** 上跑完 `{CircuitNet 2.0 GNN, TimingGCN, PreRoutGNN, Unified-HeteroDAG}` × `{Pure Graph, + CLDRoute (c64 + gen_var) + Residual}` 完整矩阵表。
2. 基于新 `Unified` 模型的 `P50` 与 `[P10, P90]` 运行 **Path-level Split CQR**，并更新 §8.1 WNS/TNS 优先权收益曲线。

### Milestone 4（第 11–14 天）：代码与报告定稿冻结
- 在全 5 族实现：无负 `R²`、全族 `R² > 0.80`、Top-1% 召回领先全部纯图基线、边级与多跳路径级 80% CI 双达标。

---

## 四、 核心对比：方案 A vs 方案 B

| 维度 | **方案 A（最小闭环收束）** | **方案 B（统一强主模型）** |
| :--- | :--- | :--- |
| **新增代码工程量** | 低（Patch `phase4_uncertainty.py` + 外部基线适配器） | 中高（新建异构 DAG + 残差分支 + 复合损失联合训练） |
| **预计耗时** | **3–5 天** | **10–14 天** |
| **模型最大短板消除程度** | 保留原主干（主推 `CD_c64_proj` / `CD_c64_proj_residual` / `CD_quantile_gen` 分开报告），但补齐 Path CQR 与 SOTA 同台对比 | 单一主模型同时拿下最强点精度、最高 Top-1%、零负 R² 与边/路径双校准 CI |
| **适配目标期刊/会议** | 快速出稿投 **DATE / ASP-DAC**（随后用 B 扩成 TCAD），或合并全量审计直接投 **IEEE TCAD** | 直接正面冲击 **DAC / ICCAD**，之后扩写成顶刊 **IEEE TCAD** 长文 |

---

## 五、 学术伦理与投稿顺序红线（回答“先用 A 投期刊，再用 B 投会议是否学术不端？”）

### 1. 严谨判定：**强烈不建议“先用 A 投期刊，后续再用 B 投会议”，存在高风险学术不端与直接拒稿隐患**

对照 IEEE（PSPB Operations Manual / CEDA / TCAD）与 ACM（DAC / ICCAD Co-sponsor）官方政策：

1. **审稿期交叉双投绝对违规（Simultaneous / Dual Submission）**：
   - IEEE TCAD 与 DAC / ICCAD **严禁一稿多投或将存在显著内容重合的稿件同时送审**。TCAD 一轮及修回周期常达 6–12 个月；只要 A 仍在期刊审稿流程中，期间把共享相同问题设定、相同 CLDRoute 拥塞上下文动机与同一批 CircuitNet 数据发现的 B 投给 DAC/ICCAD，直接构成违规双投。
2. **已发表期刊后再反向用同题升级版 B 投顶会（Journal → Conference）几乎不被允许**：
   - IEEE 与 ACM 官方明确支持且鼓励的是 **“先会议，后期刊（Conference → Journal）”** 的演化模型（要求期刊扩展版相对会议版有显著新增技术内容——EDA 社区通常约定 **≥30%–40%** 实质性扩展，且必须在 Cover Letter 和引言/首页脚注中明确引用并提交原会议论文）。
   - **反之（Journal → Same-Topic Conference）违反顶会的原创性与未发表原则（Prior Publication / Novelty Requirement）**：在本计划中，方案 B 与方案 A 共享同一核心科学命题（*用 CLDRoute 多尺度空间拥塞表征与生成方差改善布局期互连延时预测及尾部风险校准*），B 实质上是 A 的架构升级与合并收束版本。若先发了期刊 A，再以 B 投 DAC/ICCAD：
     - 若**隐瞒或不充分披露** A，在查重与双盲评审阶段即涉嫌 **Self-Plagiarism / Redundant Publication（重复发表/一鱼两吃学术不端）**；
     - 若**如实引用披露** A，PC 与审稿人会判定核心思想已在期刊发表，B 属于渐进式架构叠加（Incremental Work），通常会被认为不满足顶会的新颖性门槛而拒稿。

### 2. 合法且学术回报最大化的正确投稿路径

| 你的目标 | 合规且最优执行顺序 | 合规要点 |
| :--- | :--- | :--- |
| **顶会 + 顶刊都要拿（标准最优解）** | **先投顶会（DAC / ICCAD / DATE） → 录用后再扩写投 IEEE TCAD** | ① 会议版严格控制在 6–8 页，聚焦最核心创新（**例如：方案 A 的核心结论 + Path-level CQR，或直接跑通方案 B 核心版**）；<br>② 会议录用后，把**全量 `5,069` 跨种子机制深挖、N28 `753 DEF-place` 完整对比、4 轨边界消融、`§8.2` 纯 2D 风险图负结果分析及新增消融矩阵**全部扩充进 TCAD 期刊版（轻松远超 30%–40% 实质增量），首页脚注与 Cover Letter 规范披露，**100% 合规**。 |
| **只想先拿一篇稳妥顶刊** | **直接将 A + 关键消融（或 B）合为一篇完整大长文一次投 IEEE TCAD** | 后续若还要再投新顶会论文，**不可复用“静态预测互连延时”这一相同命题与核心实验**，必须切换为**独立的新一代优化问题**（例如：将预测器作为可微目标函数嵌入 **OpenROAD 真实布局/布线物理优化闭环**，做 *Timing-Driven Generative Placement/Routing Optimizer*）。 |
