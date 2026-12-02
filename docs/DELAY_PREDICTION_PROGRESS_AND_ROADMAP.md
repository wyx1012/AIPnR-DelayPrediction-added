# CLDRoute Delay Prediction Extension · Progress, Datasets, and Future Roadmap

> Based on [`kiranthorat3/CLDRoute`](https://github.com/kiranthorat3/CLDRoute) (`383281f9f7eca0f037d511a24749dca6cdd74837`) and documented in [`docs/CLDRoute_延时预测扩展实施方案.md`](CLDRoute_延时预测扩展实施方案.md).

---

## 1. 项目进度汇总（Phase 0 – Phase 3B 已完成）

本项目在 CLDRoute 既有布线拥塞/DRC 潜空间扩散框架上，新增了一套独立的边级互连延时预测分支（[`src/timing/`](../src/timing/)），用于预测未见设计布局上每条 **`driver pin → sink pin`** 弧的 4 路 SDF 互连延时（`early-rise`, `late-rise`, `early-fall`, `late-fall`，单位 `ns` / `ps`），并系统检验：**在冻结（或原生）CLDRoute 空间上下文支持下，多尺度拥塞表示能否相对几何基线、纯时序图基线与原始物理栅格特征改善未见设计的互连延时预测。**

全程保持上游 CLDRoute 原始代码、权重与划分零篡改（基线代码相对 `383281f9` 的修改仅限新增扩展文档与 `src/timing/`、`reproduction/timing/` 实验产物）。

| 阶段 | 核心内容 | 核心结论与产物 | 详细报告 |
| :--- | :--- | :--- | :--- |
| **Phase 0** · 数据可行性审计 | 核查 N28 时序特征入口、命名划分覆盖、坐标到 256×256 栅格映射、零延时分布 | 确认物理坐标直接 `[X, Y]` 无翻转最优（N28 `RUDY_pin` Spearman `0.82–0.86`）；查明公开 N28 `pin_positions` 仅含 3 个 `-a` 训练族，缺少原 `val`（`RISCY-FPU-b`）与 `test`（`zero-riscy-b`） | [`phase0_feasibility_report.md`](timing_reports/phase0_feasibility_report.md) |
| **Phase 1 原型 + N14 审计** | 实现 Group A（几何 MLP）& Group B（PyTorch 原生双向 GNN），核查 CircuitNet 官方口径及 N14 全拆分覆盖 | 跑通 N28 单布局 GPU 冒烟测试与 `.csv.gz` 独立重算校验；证实 HuggingFace `CircuitNet-N14/timing_features` 覆盖 CLDRoute N14 原划分全部 **8 个设计族**（`train` / `val` / `test`） | [`phase1_proto_report.md`](timing_reports/phase1_proto_report.md) |
| **Phase 2 空间融合 + N14 实包核验** | 验证 `Vortex-small.tar.gz`（2.87 GiB）；实现 `src/timing/routing_context.py`（Group C/D + `c64/c32/c16` 缓存及沿弧/L 形路径双线性采样） | `Vortex-small` 96/96 含 `place/cts/route` 三阶段图与共享 `pin_positions`；提取器与官方 N28/N14 `ddim_sample` conditioner 在 fp32 下 **`max_abs_diff = 0`** | [`phase2_n14_verify_report.md`](timing_reports/phase2_n14_verify_report.md) |
| **Phase 3 预检** | 验证 held-out `nvdla-small.tar.gz`（6.165 GiB）、含宏区域对齐、跨阶段 `place → route` 对齐、`fi_ap/fi_ar` 变体配对与多布局干跑 | 含宏样本定量验证 `macro_region` 空洞（腐蚀核内 `0.12–0.18` pins/px vs 外部 `24.02–24.26`）；建立去 filler 后缀分组策略；`Vortex-small → nvdla-small` 多布局干跑通过 | [`phase3_preflight_report.md`](timing_reports/phase3_preflight_report.md) |
| **Phase 3A** | 渐进拉取 `zero-riscy`（31.59 GiB）、落地 `.npz` 快速导出（**142.3×** 加速）与预解码/conditioner 缓存，完成单族 seed 42 基准 | `zero-riscy` 3,456/3,456 全阶段完备；`96` 组训练 → `48` 组 `val` → `35` 组 `test` 全流程跑通并完成 `.npz` 重算校验 | [`phase3a_zeroriscy_report.md`](timing_reports/phase3a_zeroriscy_report.md) |
| **Phase 3B（核心定稿）** | 增量拉取 `RISCY`（41.02 GiB）+ `RISCY-FPU`（57.17 GiB），在 **256 组三族训练 / 48 组验证 / 35 组测试**（外加 58 布局敏感性）上完成 **3 随机种子（`17, 42, 2026`）** 完整对照 | 全部 **26 份**测试 `.npz` 导出经独立重算误差 `≤ 2.74e-8`；完成 Group A–D、`D_shuffled`、`place → route` 与 20,000 次配对 Bootstrap 检验 | [`phase3b_multifamily_report.md`](timing_reports/phase3b_multifamily_report.md) |

---

## 2. Phase 3B 核心实验结论（N14 · 3 训练族 × 3 种子 → 未见设计 `nvdla-small`）

- **数据规模**：训练集 **`256`** 组（`86 zero-riscy + 85 RISCY + 85 RISCY-FPU`，`route → route` 监督 `34,217,060` 条弧 / `131,569,694` 个正延时标量）；验证集 **`48`** 组 `Vortex-small`；主测试集 **`35`** 组未见设计 `nvdla-small`（`26,507,035` 条弧 / `106,028,140` 个有效标量）。
- **主口径 `route → route` 跨设计测试指标（3 种子 `17, 42, 2026` · Micro Mean ± SD）**：

| 组别 | 说明 | MAE (ps) ↓ | RMSE (ps) ↓ | R² ↑ | Top-1% 召回 ↑ | Long-wire MAE / Top-1% | High-fanout MAE / Top-1% |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **A · `geometry_mlp`** | 几何+端点标量 MLP（6.5K 参数） | `1722.18 ± 159.78` | `1.322e4` | `-1.536e5` | `0.00%` | `9937.47 / 0.00%` | `1.015e4 / 0.00%` |
| **B · `graph_only`** | 2 层双向 Pin GNN（99K 参数） | `6.3324 ± 0.0835` | `17.8512 ± 0.3911` | `0.7215 ± 0.0123` | `42.15% ± 0.57%` | `22.2209 / 19.88%` | `21.6104 / 29.03%` |
| **C · `raw_raster`** | B + 11 通道原始 N14 栅格（103K 参数） | **`6.1403 ± 0.2194`** | **`17.1717 ± 1.0117`** | **`0.7418 ± 0.0301`** | `45.95% ± 4.07%` | **`21.0927`** `/ 20.82%` | **`21.3522`** `/ 29.32%` |
| **D · `c64`** | B + 冻结 N14 conditioner 单尺度 `c64`（148K 参数） | `6.4563 ± 0.2044` | `18.3153 ± 0.8135` | `0.7065 ± 0.0262` | **`47.34% ± 2.19%`** | `22.9697 /` **`22.43%`** | `22.2831 /` **`31.74%`** |
| **D · `c64/c32/c16` (`D_all`)** | B + 冻结 N14 conditioner 全尺度（443K 参数） | `6.4344 ± 0.1046` | `18.2716 ± 0.1510` | `0.7083 ± 0.0048` | `42.19% ± 2.73%` | `22.5657 / 20.41%` | `22.1596 / 29.25%` |
| **D · `shuffled`** | 评估时对 `D_all` 空间图做随机循环错位 | `6.5412 ± 0.1422` | `18.6056 ± 0.3095` | `0.6975 ± 0.0101` | `39.85% ± 2.20%` | `23.0465 / 16.76%` | `22.4226 / 26.86%` |

- **补充口径 `place → route`（`97,137,364` 个跨阶段对齐标量）**：
  - **B (`graph_only`)**：MAE `6.3417 ± 0.0716 ps`，RMSE `18.0562 ps`，R² `0.7339`，Top-1% 召回 `40.08% ± 0.35%`。
  - **D (`c64/c32/c16`)**：MAE `6.3671 ± 0.1449 ps`，RMSE `18.1761 ps`，R² `0.7301`，Top-1% 召回 **`41.53% ± 0.14%`**（全部 3 种子 Top-1% 均高于 B）。
- **核心判断（对照方案 §6 收敛原则）**：
  1. **物理布线空间上下文对边级延时预测明确有益**（Group C 在 MAE、RMSE、R² 与长线/高扇出误差上全部显著优于纯图模型 Group B）；
  2. **空间位置对齐真实被模型利用**：`D_all` 在 **35/35** 个测试布局上 MAE 优于 `D_shuffled`（均值差 `-0.1067 ps`，95% Bootstrap CI `[-0.1257, -0.0885]`），Top-1% 召回在 **29/35** 布局占优（`+2.34%`）；
  3. **直接复用冻结拥塞 ControlNet 残差的局限与分化**：在 15 epoch 冻结设定下，高维全尺度拥塞残差 `D_all`（5,376 维上下文）在回归 MAE 上未超过直接池化原始 11 通道栅格的 `C`（`D_all - C = +0.2941 ps`）；但紧凑粗尺度 **`D_c64` 取得了全组最高的 Top-1% 极长延时弧召回率（`47.34%`）**，说明拥塞预测先验对关键长/慢弧排序仍有独到信号，只是全尺度直接拼接存在过拟合/维度冗余。

*(机器可读汇总指标详见 [`reproduction/timing/phase3_multifamily/`](../reproduction/timing/phase3_multifamily/) 下的 `metrics_3seed.csv`、`metrics_per_seed.csv`、`paired_comparisons.csv`、`filler_sensitivity.json` 等文件。)*

---

## 3. 使用的数据集、模型权重与参考来源

> 仓库内不上传大型 `.tar.gz`、`.pt` 权重、`.npy` 栅格或 `.npz` 预测二进制文件，全部原始输入可通过以下固定版本链接重新获取与校验（国内服务器下载使用 `HF_ENDPOINT=https://hf-mirror.com`）。

| 类别 | 资源名称 | 固定版本 / Commit / Revision | 链接 | 本项目用途 |
| :--- | :--- | :--- | :--- | :--- |
| **基线仓库** | `kiranthorat3/CLDRoute` | `383281f9f7eca0f037d511a24749dca6cdd74837` | [GitHub](https://github.com/kiranthorat3/CLDRoute/tree/383281f9f7eca0f037d511a24749dca6cdd74837) | 原始 VAE/ControlNet 架构、`data/splits/` 与特征通道协议 |
| **预训练权重** | `kiranthorat/CLDRoute` | 官方发布（见各报告 SHA-256 记录） | [HuggingFace Model](https://huggingface.co/kiranthorat/CLDRoute) · [HF-Mirror](https://hf-mirror.com/kiranthorat/CLDRoute) | 冻结 N14 / N28 Congestion ControlNet (`ldm_Cong_control_best_gen.pt`) 提取 `c64/c32/c16` |
| **物理栅格数据集** | `kiranthorat/CLDRoute-dataset` | `baf74afb63b8a0e82d378bf859be6ddab0bac596` | [HuggingFace Dataset](https://huggingface.co/datasets/kiranthorat/CLDRoute-dataset/tree/baf74afb63b8a0e82d378bf859be6ddab0bac596) · [HF-Mirror](https://hf-mirror.com/datasets/kiranthorat/CLDRoute-dataset/tree/baf74afb63b8a0e82d378bf859be6ddab0bac596) | N14（11 通道）/ N28（去第 6 通道留 10 通道）拥塞输入栅格 `input.npy` |
| **N14 时序数据集（主实验）** | `CircuitNet/CircuitNet` (`CircuitNet-N14/timing_features` & `graph_features`) | `df74f33e302f927bf0548dc0d7936ca43b634f2a` | [Timing Features](https://huggingface.co/datasets/CircuitNet/CircuitNet/tree/df74f33e302f927bf0548dc0d7936ca43b634f2a/CircuitNet-N14/timing_features) · [HF-Mirror Timing](https://hf-mirror.com/datasets/CircuitNet/CircuitNet/tree/df74f33e302f927bf0548dc0d7936ca43b634f2a/CircuitNet-N14/timing_features) · [HF-Mirror Graph](https://hf-mirror.com/datasets/CircuitNet/CircuitNet/tree/df74f33e302f927bf0548dc0d7936ca43b634f2a/CircuitNet-N14/graph_features) | Phase 1–3B 主数据集：`zero-riscy`、`RISCY`、`RISCY-FPU`、`Vortex-small`、`nvdla-small` 的 `place/cts/route` 图、pin 坐标及 4 路 SDF 延时标签 |
| **N28 时序镜像（试配/冒烟）** | `sylcjl/circuitnet` & 官方 Baidu 分享 | `181814720a0b91ccfb71b01f2df5780b1dd1cff4` | [HF-Mirror `sylcjl/circuitnet`](https://hf-mirror.com/datasets/sylcjl/circuitnet/tree/181814720a0b91ccfb71b01f2df5780b1dd1cff4) · [CircuitNet 官方下载页](https://circuitnet.github.io/intro/download.html) | Phase 0–2 N28 单布局试点（含 `7100-zero-riscy-a` 全三件套及 `-a` 族目录核查） |
| **CircuitNet 上游代码与文档** | `circuitnet/CircuitNet` & CircuitNet 2.0 论文 | `41ade1d7e913a418b4495b6b13630b26b0ff7279` | [GitHub](https://github.com/circuitnet/CircuitNet/tree/41ade1d7e913a418b4495b6b13630b26b0ff7279) · [Net Delay 教程](https://circuitnet.github.io/tutorial/experiment_tutorial.html#Net_Delay) · [Timing 格式说明](https://circuitnet.github.io/feature/timing%20features.html) · [ICLR 2024 论文](https://proceedings.iclr.cc/paper_files/paper/2024/file/464917b6103e074e1f9df7a2bf3bf6ba-Paper-Conference.pdf) | 上游 `net_edges` 字段/单位（`ns`）、`build_graph.py` 与零值语义核对 |
| **CLDRoute 原论文** | *CLDRoute: Conditional Latent Diffusion...* | arXiv `2607.16674v1` | [arXiv HTML](https://arxiv.org/html/2607.16674v1) | 多尺度 ControlNet 与通道物理意义（Table 2） |

---

## 4. 仍有待深入与尚未完成的环节记录

以下清单严格记录目前在首版范围内**留有边界限制 / 尚未补全的工作**，以及方案 §7 Phase 4 与 §8 规划的**二期扩展方向**，便于后续继续推进：

### 4.1 首版“边级延时预测”内仍未完成或有边界限制的环节（4 项）

1. **未拉取并测试其余更大规模的 N14 held-out 设计族与全量训练集**
   - 目前正式评估仅覆盖 `Vortex-small`（`48` 组验证）与 `nvdla-small`（`35` 组 / `58` 布局测试）；方案提及的 `Vortex-large`（`15.80 GiB`）、`nvdla-large`（`27.98 GiB`）与 `openc910-1`（`20.32 GiB`）尚未拉取评测。
   - 当前训练集从三族共计 `5,080` 个可用去重基础布局中分层抽取了 `256` 组用于快速受控消融，尚未扩训到全量数据规模。
2. **N28 跨布局正式训练未展开（受限于公开 `-b` 族 pin 资产缺失）**
   - 因公开 CircuitNet-N28 目录缺乏原划分中 `val`（`RISCY-FPU-b`）与 `test`（`zero-riscy-b`）的 `pin_positions` 文件，当前只在 N28 单布局 `7100` 上完成了原型与 conditioner 等价校验，正式跨设计消融切换到 N14。若后续取得完整 N28 `-b` 资产，或在 `-a` 三族内自建跨设计划分，可直接在 N28 复现同类实验。
3. **可选 Group E（扩散生成图条件）、严格 Placement-Only 基线与 STA 工程基线尚未实施**
   - **Group E（`src/timing/export_maps.py`）**：尚未用 CLDRoute LDM 实际 DDIM 采样生成的拥塞 `mean` 与 `var_map` 替代输入栅格条件去评估扩散采样本身对延时预测的额外增益。
   - **严格 placement-only 口径**：当前 `place → route` 对照仍复用了发布包内共享 `pin_positions`（来源阶段未独立证实）以及包含 `GR_util` / `eGR_overflow` 的 11 通道栅格，仅能视作结构代理；严格的 placement-only 需基于 placement DEF 坐标及去除 GR/eGR 后的纯物理通道重训编码器。
   - **STA / 早期 RC 基线与残差延时建模（`d_post - d_base`，§4.3 / §6）**：尚未引入由 placement/GR RC 估算得到的确定性延时基线来验证模型在工程基准上的净增量。
4. **融合结构与外推稳定性仍待进一步优化**
   - 基于 Phase 3B 的新发现（Group C 取得最优 MAE/R²，Group D-`c64` 取得最优 Top-1% 召回），目前尚未测试 **`C + D_c64` 联合输入**、对高维冻结 conditioner 特征加**可学习瓶颈投影 / 轻量化微调**；
   - 此外，Geometry MLP（Group A）在未见大设计极端高扇出全零网（如 `fanout = 13,652`）上发生 `log1p/expm1` 外推失控的问题仍待做特征/输出限幅消融对比。

### 4.2 方案明确属于“后续扩展阶段（Phase 4 & §8）”的环节（3 项，尚未开始）

1. **Endpoint Setup Slack、WNS/TNS 预测与实际 EDA Timing Closure 闭环（§7 阶段 4 & §8.1）**
   - 尚未补齐 cell timing arcs、slew/load 传播、时钟到达时间、Liberty 与 SDC 约束，因此目前只能输出逐边 net delay，尚不能直接计算受约束 endpoint slack、WNS/TNS，也未接入真实 EDA（如 OpenROAD / OpenSTA）验证时序驱动布局布线优化收益。
2. **将 Delay / 时序风险转化为 CLDRoute 第三类 256×256 生成地图（§8.2）**
   - 目前的扩展是在时序图边上做确定性回归预测；尚未将边延时 P95 或 endpoint `max(0, -setup_slack)` 投回 256×256 网格、定义有效 tile mask，并训练第三套 `task=timing` 专用 VAE 与 LDM。
3. **延时不确定性估计与路径级置信区间（§8.3）**
   - 目前延时回归头只预测 4 路期望标量，尚未扩展为 P10 / P50 / P90 分位数预测头（pinball loss + 验证集校准）或路径级相关性传播置信区间。
