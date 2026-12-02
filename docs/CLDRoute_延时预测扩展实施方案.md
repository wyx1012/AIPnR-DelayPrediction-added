# CLDRoute 延时预测扩展实施方案

**日期** 2026-12-02（北京时间）  
**基线仓库** CLDRoute `383281f9f7eca0f037d511a24749dca6cdd74837`  
**首轮对象** CircuitNet-N28，布线后 driver pin → sink pin 互连延时  
**实施节点** `gpu03`，沿用已验收的 `.venv-gpu03`

## 1. 推荐路线与研究问题

**在 CLDRoute 的多尺度布线条件编码器之后增加一条时序图分支。** 每个布局运行一次现有 congestion ControlNet 的 conditioner，将空间特征采样到 driver→sink 弧上，与 pin 位置、网络拓扑和几何特征一起送入小型延时回归头。首版冻结原模型，只训练时序分支。这样可以隔离延时实验的变化，也能直接比较是否值得引入 CLDRoute 表示。

```text
布局栅格特征 ──→ 冻结的 CLDRoute conditioner ──→ c64 / c32 / c16
                                                          │
                                                          ↓ 按弧采样和池化
预布线 pin 位置与连通 ──→ timing graph ──→ driver / sink 表示 ──→ 延时头
                                                                 │
                                                                 ↓
                                                    每条弧的布线后 net delay
```

主研究问题是 **CLDRoute 的多尺度布线上下文能否在未见过的布局上，改善相对于几何、时序图及原始栅格特征基线的互连延时预测**。重点检查长线、高扇出和高延时尾部。确认边级收益后，再扩展到 endpoint setup slack、WNS/TNS 和时序风险图。若最终目的是改善 timing closure，再把预测接入布局布线优化，并用实际 EDA 结果验收。

| 输出对象 | 所需数据 | 计划阶段 |
| --- | --- | --- |
| Driver→sink 的 net delay | 同一布局的 pin 坐标、网络、布线后互连延时 | 首版主任务 |
| Endpoint setup slack、WNS、TNS | 互连延时、cell timing arcs、时钟、Liberty、SDC、endpoint 真值 | 边级实验之后 |
| 布局 timing risk map | 可靠的 endpoint 或 arc 预测、坐标到 tile 的映射 | 空间诊断扩展 |
| 时序感知的布局布线优化 | 可运行的实际 EDA 流水线、固定优化预算、前后 STA／拥塞／DRC 结果 | 下游应用扩展 |

## 2. 当前基线和可复用资产

2026-12-01 的跟踪记录显示，现有预训练权重在四个节点与任务组合上完成了 8 个 ControlNet／Unified 分支的测试。样本范围是官方发布版中完整配对的 test 行。

| 组合 | 已评估样本 | 可作为本项目的用途 |
| --- | ---: | --- |
| N28 DRC | 1,078 / 1,122 | 原有 DRC 结果保留，可作为后续空间特征消融的来源 |
| N28 congestion | 1,067 / 1,122 | 首轮复用 ControlNet conditioner。Pearson 为 0.36880，Unified 为 0.33156 |
| N14 DRC | 221 / 260 | 后续节点扩展时的原有参考 |
| N14 congestion | 197 / 260 | 后续节点扩展时的原有参考 |

现有结果目录 `/home/yxwang1/AIPnR/CLDRoute/reproduction/test_eval/full_runs/results/` 保存逐布局指标 CSV 和 `summary.json`。这些结果可以用来追溯布局、配置和既有指标。边级 timing label 要从时序数据获取。Congestion 复现准备中对 `trivial`／`tv1_*` 使用了零常数参考，延时实验需要独立的几何、图模型和可用 STA 基线。[原有测试结果](reproduction/gpu03-2026-12-01/test_eval_results_summary.md) · [测试准备与指标口径](reproduction/gpu03-2026-12-01/test_prep_report.md)

当前可复用 N28 congestion 权重 `ckpts/checkpoints/n28/ldm_Cong_control_best_gen.pt`、对应 VAE 和特征预处理。N28 congestion 输入按原通道顺序处理，从原始 11 通道去掉索引 `[6]` 后保留 10 通道。第一轮只读取 conditioner 所需权重。原始 DRC/congestion 权重、原 split、现有推理和评估结果都作为冻结参考。[环境与权重记录](reproduction/gpu03-2026-12-01/environment_and_checkpoint_audit.md) · [N28 ControlNet 实现](https://github.com/kiranthorat3/CLDRoute/blob/master/src/ldm_control/models.py#L255-L294)

## 3. 数据准备与防止跨阶段信息泄漏

### 3.1 从公开 timing features 做小规模试配

CircuitNet 官方提供 N28/N14 的 net-delay 任务。其教程使用 `nodes`、`net_edges`、`pin_positions` 构建 pin graph，并以 `net_edges[:, 2:]` 作为标签。已知前三类文件的官方入口，尚需实测 N28 时序样本与 CLDRoute 布局的覆盖关系。先从 `gpu03` 通过可用的官方入口或镜像取得少量样本，记录下载来源、版本和校验值。数据、权重和依赖下载均在服务器端完成。[CircuitNet 官方仓库与下载入口](https://github.com/circuitnet/CircuitNet) · [官方 Net Delay 教程](https://circuitnet.github.io/tutorial/experiment_tutorial.html#Net_Delay) · [CircuitNet 2.0 论文 §4.1](https://proceedings.iclr.cc/paper_files/paper/2024/file/464917b6103e074e1f9df7a2bf3bf6ba-Paper-Conference.pdf#page=6)

第一批抽查约 10～20 个布局实例，覆盖多个设计及不同参数配置。检查以下内容。

1. **布局身份。** 优先用完整 `sample_id`、工艺节点、设计名及变体参数关联。名称被清洗过时，进一步核对网表连接指纹、布局边界、宏位置和若干 pin 坐标。重名、冲突和无法确认的匹配单独记录。
2. **弧方向和标签。** 核对 driver、sink 索引和名字，检查同一个 net 的各 sink 标签。保留原始延时列次序，先确认单位、rise/fall、min/max、分析 corner 及缺值约定，再决定单输出或向量输出。来源单位能追溯时统一到 ps。若只有发布向量及列顺序，先用原始单位和原始列运行基线。
3. **坐标与网格。** 验证 DEF DBU、微米、die/core box、原点、缩放、x/y 顺序及 y 轴方向。把若干 pin 和已知宏投到 CLDRoute grid 上核对。对越界、无法匹配和裁剪单独计数。
4. **输入阶段和拓扑。** 核对 pin 坐标和连接是否在预计推理阶段可获得。CircuitNet 的部分图来自 SDF，若布线前后经历缓冲、重命名或 ECO，需用输入阶段网表构图，再用可追溯的映射连接布线后标签。缺少可靠映射的弧保留为缺标签，按设计汇报比例。[CircuitNet 图数据来源](https://circuitnet.github.io/intro/overview.html#graph-features)
5. **split 和覆盖率。** 在原 train/val/test 三组内分别取匹配交集，保留设计族归属并检查近重复布局。记录每组的原始布局数、匹配布局数、设计族数、有效弧数、缺失路径和无法配对原因。所有延时对照共享同一交集，测试集留作最终评估。

推荐先产出 `layout_manifest.csv` 和按布局存储的时序图。下面是拟定的数据契约，具体格式可以沿用已有工具。

| 数据 | 最小字段 | 核验要点 |
| --- | --- | --- |
| 布局清单 | `sample_id`, `base_design`, `node`, `split`, `routing_feature_path`, `timing_graph_path`, `feature_stage`, `grid_bbox`, `source_revision` | 布局唯一，坐标变换及来源可追溯 |
| Pin 表 | `pin_id`, `instance`, `pin_name`, `x_um`, `y_um`, `direction` | 关联原布局，方向和 pin 索引有效 |
| 边表／图张量 | `src_pin_id`, `dst_pin_id`, `net_id`, `fanout`, `label`, `label_mask` | 每个 sink 单独保留，驱动方向明确，缺标签有 mask |
| 标签元数据 | `delay_unit`, `analysis_type`, `corner`, `transition_order`, `label_stage`, `label_source` | 每列都能追溯。未知字段显式记录 |
| 导出预测 | `sample_id`, `net_id`, `src_pin_id`, `dst_pin_id`, `label_channel`, `y_true`, `y_pred`, `label_mask` | 各方法可按同一弧键对齐并做差分统计 |

### 3.2 固定应用阶段，明确哪些通道可进入模型

| 实验口径 | 可用特征 | 怎么接 CLDRoute |
| --- | --- | --- |
| Placement-only | 布局阶段 pin／网表、HPWL、扇出、RUDY、cell/macro 密度、当时可得的 placement RC 估计 | 独立做严格的 placement-only 对照。若官方 conditioner 依赖后续通道，可用只消耗合规通道的编码器，并单独训练和记录 |
| Placement + early／global routing | 上述特征以及在该时点已取得的 GR／eGR utilization、overflow 等 | 适合首轮复用当前完整 N28 congestion conditioner，输入通道保持与原权重一致 |
| Detailed routing 后 | 最终走线、提取的 RC/SPEF、布线后延时／slack、真实拥塞或 DRC | 作为监督标签或仅用于离线上限分析 |

CLDRoute Table 2 明列 `GR_util`、`GR_overflow` 和 `eGR` 等控制特征。开始训练前先登记每个特征的提取时点。**同一条件下比较 A–D，并将 placement-only 和有早期布线信息的结果分开报告。** 这一点决定实验结论可以推广到哪个设计阶段。[CLDRoute 论文 Table 2](https://arxiv.org/html/2607.16674v1#S3.SS1) · [CircuitNet 公开特征提取接口](https://github.com/circuitnet/CircuitNet/blob/main/feature_extraction/README.md)

### 3.3 如何处理数据缺件

- 用 **routing feature + timing label** 构建融合样本。冻结 conditioner 时无需对应布局的 congestion 真值，已有 DRC/congestion label 缺件不会自动排除该布局。若连 feature 也缺，则记录无法匹配并按统一规则计算交集。
- 12-01 的资产整理以 test 为主，新训练要补齐 train、val 的 timing graph、标签和有用的 routing feature。先做清单，再按清单右侧的有效样本选择性下载。
- N28 时序标签能取得但共同布局很少时，先用 CircuitNet 原生 timing 数据跑通 graph-only baseline，报告融合样本的实际覆盖率。也可核查 N14 是否有更好的同布局覆盖，将其作为后续独立实验。N14 的公开 split 与论文计数差异、缺件及其证据保留在原有审计里。[发布缺件与 N14 划分审计](reproduction/gpu03-2026-12-01/data_manifest.md)
- 需要自行生成标签时，使用同一布局的网表、布局坐标、Liberty、SDC 和 post-route SPEF 或 SDF。供基线使用的 placement RC 与 post-route 监督按统一 corner、transition 和单位输出。若只能用另一套 PDK 或 EDA 流程重建，作为独立数据集保存并报告。[OpenROAD 早期寄生估计](https://openroad.readthedocs.io/en/latest/main/src/est/README.html) · [OpenSTA](https://openroad.readthedocs.io/en/latest/main/openroad/sta/README.html) · [OpenRCX](https://openroad.readthedocs.io/en/latest/main/src/rcx/README.html)

## 4. 模型实现

### 4.1 构图与几何基线

节点为 pin，训练预测方向为 driver→sink。一个 net 有多个 sink 时分开预测每条弧。图编码可使用双向消息传递，评价时只在正向的有监督弧上计数。首版可以用 2～3 层消息传递和一个小型 MLP，宽度及层数只在验证集调节。

| 对象 | 首版输入 | 有数据后的扩展 |
| --- | --- | --- |
| Pin | 坐标、输入/输出方向、能确认的 pin 或 cell 类型 | Pin capacitance、可用的 driver slew、cell 类型嵌入 |
| Net / arc | `Δx`, `Δy`、Manhattan 距离、net HPWL、fanout | Placement Steiner 长度、同阶段 wire RC 或子树负载 |
| 图 | 输入阶段的 driver/sink 连接、pin 聚合 | 可追溯的 cell arc 和拓扑顺序，供 path/slack 扩展 |

训练步骤从 `几何 MLP` 到 `graph-only`，用相同预处理与样本集比较。官方 CircuitNet GNN 可作为实现参考。若当前 Python/CUDA 环境无法直接加载其 DGL 依赖，可在独立环境复现参考模型，或以原生 PyTorch 实现同口径消息聚合并记录实现差异。[CircuitNet GNN 示例](https://circuitnet.github.io/tutorial/experiment_tutorial.html#Net_Delay) · [PreRoutGNN](https://arxiv.org/abs/2403.00012)

### 4.2 复用多尺度布线上下文

1. 加载 N28 congestion checkpoint 的 conditioner。沿用 `LatentDataset` 处理通道与数值格式的规则，给输入附带已核验的坐标到网格变换。固定 checkpoint 哈希、分支名称以及与官方 sampler 一致的权重选择，包括其适用的 EMA 路径。用一个共同输入比对新接口和官方 sampler 得到的条件张量。
2. conditioner 用 `eval()` 和 `torch.inference_mode()` 为每个布局计算一次 `c64`、`c32`、`c16`。第一轮可以只接 `c64`，随后加入双尺度或全尺度。冻结参数后可按 `sample_id + checkpoint + 预处理版本` 缓存特征，训练按布局读取。
3. 对每条 arc 在 driver、sink 及两个候选 L 形走向上双线性采样。映射显式固定 `grid_sample` 的坐标和 `align_corners` 约定。建议先用沿线均值与最大值池化，分别捕捉平均布线压力和局部拥堵。候选 L 形走向是输入阶段可计算的近似路径。
4. 将 `h_driver`、`h_sink`、`arc_geometry`、`pooled_context` 拼接送到预测头。缓存以布局为单位，沿弧采样和 MLP 可分块，以控制大设计峰值显存。报告缓存生成、读取、模型前向的独立成本。

```text
context = pool(sample_layout_features(c64, c32, c16, driver_xy, sink_xy))
edge_features = concat(h_driver, h_sink, arc_geometry, context)
prediction = delay_head(edge_features)
```

现有 N28 `MultiScaleConditioner` 及 sampler 的 DDIM 前调用点已定位。可以在新时序模块里复用这条接口，保留原 routability sampler 的计算和指标。[多尺度控制机制](https://arxiv.org/html/2607.16674v1#S3.SS3) · [模型定义](https://github.com/kiranthorat3/CLDRoute/blob/master/src/ldm_control/models.py#L255-L294) · [实际调用处](https://github.com/kiranthorat3/CLDRoute/blob/master/src/ldm_control/latent_sampler.py#L875-L905)

### 4.3 预测目标与损失

- **直接延时。** 若标签是非负、明显长尾的互连延时，可在训练集拟合正尺度 `s`，例如有效正延时中位数。用 `z = log1p(delay / s)` 和 masked Huber loss 训练。预报时用 `delay = s * expm1(z)` 反变换，以原始单位评估。没有足够证据支持 log 变换时，先用原单位 Huber 做对照。
- **残差延时。** 若同一条弧有可靠的早期延时 `d_base`，单列一个残差模型，以 `d_post - d_base` 为监督。残差可为负。训练集拟合标准化统计，测试时将预测残差加回 `d_base`，同时报告直接使用 `d_base` 的工程基线。残差实验只在该基线可得的共同弧集合上比较。
- **多列标签。** 按发布列和分析条件组织输出，用 `label_mask` 屏蔽缺失或未约束条件。避免把缺标签做成零延时样本。分母采用有效标签计数。标准化、损失参数及任务权重只从 train/val 获取。

## 5. 仓库中的改动边界与产物

下表是拟新增的代码结构。脚本名称描述预期职责，需实现后才能运行。

| 拟新增文件 | 职责 | 对现有代码的依赖 |
| --- | --- | --- |
| `src/timing/build_manifest.py` | 读取官方 split 和资产索引，构建已匹配／未匹配清单与 coverage 报表 | `data/splits/`、CircuitNet timing index、CLDRoute feature index |
| `src/timing/dataset.py` | 图、栅格和标签的同 ID 读取，单位转换、坐标归一化、有效标签 mask | 参考 `src/ldm_control/latent_data.py` 的特征通道处理 |
| `src/timing/routing_context.py` | 加载、冻结和缓存 conditioner，按 pin/arc 采样 | `src/ldm_control/models.py` 的 `MultiScaleConditioner` 和官方 checkpoint |
| `src/timing/model.py` | 图编码器、geometry-only baseline、空间融合延时头 | PyTorch，独立模型参数 |
| `src/timing/train.py`、`evaluate.py` | 训练和 checkpoint、相同交集上的逐弧预测、逐布局与跨布局指标 | 使用独立配置和运行目录 |
| `src/timing/export_maps.py` | 可选。将已生成的布局均值和方差输出成可复用数组 | 只有实验 E 采用，接入原 sampler 计算 `mean` 与 `var_map` 的位置 |

计划将时序实验数据清单、环境、配置、缓存索引和输出放在服务器 `reproduction/timing/` 下，保留数据来源、运行命令、随机种子、commit、checkpoint 及输入 SHA-256。模型评估输出至少包含 `coverage_by_split.csv`、`per_arc_predictions`、`per_layout_metrics.csv` 和 `timing_summary.json`。大型原始输入、权重和推理图留在服务器。

## 6. 对照、指标与结论口径

| 组别 | 输入与模型 | 主要用途 |
| --- | --- | --- |
| A · 几何 | 距离、HPWL、fanout 等 → MLP | 衡量最便宜的输入能做到什么水平 |
| B · 时序图 | 同一数据上的 graph-only GNN | 强基线，验证拓扑与 pin 特征 |
| C · 原栅格 | B + 沿弧池化原始 CLDRoute 输入通道 | 检验供需和空间信息本身的价值 |
| D · 多尺度表示 | B + 冻结 conditioner 特征。先 `c64`，再加入 `c32/c16` | 主方法，检验 CLDRoute 学到的表示及不同尺度的贡献 |
| E · 生成图 | D + 预测 congestion 均值与方差等统计 | 可选，检验扩散采样的额外收益与成本 |
| STA 工程基线 | 可获得的 placement RC 或 GR RC 所算出的早期延时 | 在共同弧集合上量化对传统估计的改进 |

对照 B→C 检验原空间信息是否有用，C→D 检验学到的表示是否比原始特征更好，D→E 衡量实际生成图的附加价值。B、C、D 尽量保持同一个图编码器、可比预测头、相同训练预算和优化器设置。实验 E 的训练、验证和测试均使用冻结模型生成的预测图，统一保存采样设置。可补一个空间对齐消融，例如打乱布局间的上下文配对，用来检查模型对正确位置的依赖。根据完整对照确定结论范围。

### 主指标

- **回归精度。** 用原单位的 MAE、RMSE 和 `R²`。同时给出全弧汇总和每布局等权的 macro 指标，避免少数大布局主导结果。多列标签分列报，再声明聚合方式。
- **高延时与困难样本。** 给出长线、高扇出、拥塞区域的分组误差，与每布局真实延时 Top 1% 居首弧的召回率。Top 1% 延时弧描述互连延时尾部。取得时序 slack 后，再单独报告关键路径或违例 endpoint 的召回。
- **工程成本。** 报告每布局预处理、缓存／conditioner、图前向和端到端耗时，附峰值显存、缓存空间和输入阶段。若使用 GR 或 DDIM，把这两部分时间单列。
- **统计比较。** 在同一 test 布局和弧集合上比较各方法，以布局或设计族为单位求配对差异及区间。正式比较用至少三次预先登记的训练种子，保留逐 seed 结果。模型、特征和阈值只用验证集选择。

若 D 稳定优于 B 和 C，可以主张多尺度学习表示有额外价值。若 C 优于 B、D 与 C 接近，结论收敛到布线空间信息有用。若 E 的增益很小或耗时过大，主方法可停留在冻结 conditioner 和时序图，已有 routability 生成继续独立使用。

## 7. 分阶段实施与验收

| 阶段 | 做什么 | 产物与验收 |
| --- | --- | --- |
| 0 · 数据可行性 | 在服务器试取少量 N28 timing features，与现有 CLDRoute 布局配对 | `layout_manifest.csv`、覆盖率和抽查。能追溯布局、pin、合法输入阶段及延时标签单位/列含义，再扩大下载 |
| 1 · 跑通基线 | 完成 geometry-only 和 graph-only。先用少量 train 布局验证反向和预测，跑通 val | 缺失用 mask，loss 有限，训练小集可学。逐弧输出能按 ID 与标签对齐，原始单位指标可重算 |
| 2 · 接入 conditioner | 固定原始权重，在同交集运行 B、C、D，完成 `c64` 与全尺度消融 | 同阶段、同划分、同弧集合。确定数据对齐与冻结特征一致，保留每个 seed 的指标和耗时 |
| 3 · 固化首次结论 | 做 held-out 测试，输出总体和困难分组结果，分析是否加入生成图 E | 报告覆盖率、基线增益、设计间方差、运行成本。新实验与原 Table 7–12 结果分别归档 |
| 4 · 推进到 timing closure | 有可信 endpoint 标签后做 STA 闭环、slack 与风险图，多 corner 或 N14 作为后续实验 | WNS/TNS、违例 endpoint 召回、运行成本和真实 EDA 复核可追溯 |

**第一批可直接启动的工作**是列出 N28 timing 资产索引，抽取少量样本，做布局身份、单位、拓扑和坐标核对。用实际匹配覆盖率决定训练数据范围。现有 `gpu03` 的 Blackwell 环境可供这些步骤使用，首轮重点是建立可用的数据配对与 graph-only 基线。

## 8. 进一步扩展

### 8.1 Endpoint slack 和实际 timing closure

逐弧互连延时稳定后，补齐 cell delay、时序传播关系、slew/load、时钟到达及 SDC。固定一个 setup 场景，并在一致的 STA 口径下计算每个受约束 endpoint 的 arrival time、required time 和 slack。用真实 post-route STA 对照。按所用工具定义记录 WNS，例如 `min(0, min(endpoint_slack))`。TNS 用各受约束 endpoint 的最差负 slack 求和，每个 endpoint 按所选场景计一次。报告 WNS／TNS 误差、违例 endpoint 查全率和关键集合重合度。Hold、多模式和多 corner 在固定场景通过后逐项增加。[OpenSTA 的时序检查与约束接口](https://openroad.readthedocs.io/en/latest/main/openroad/sta/README.html) · [时序引擎启发的 slack 预测](https://guozz.cn/publication/mltimerdac-22/mltimerdac-22.pdf)

进到优化阶段，选择一个可量化的干预，例如依据早期预测调整布线的关键网优先级。对同一批设计使用相同 flow、seed、预算和约束，比较基线策略与时序感知策略的 post-route WNS、TNS、拥塞、DRC、运行时间，并保留失败案例。预测误差与优化收益分别汇报。

### 8.2 将 delay 变成 CLDRoute 第三类地图

若目标是生成一张可视化的时序风险图，先把预测的受约束 endpoints 投回 256×256 网格。首选 label 可以是每个 tile 内 `max(0, -setup_slack)` 的最大值，另保留有效 endpoint mask 或计数。也可按业务目标明确使用每 tile 的互连延时 P95。地图空白区按 mask 处理，避免稀疏大背景支配损失。验收用有效 tile MAE、热点召回和对应 endpoint 排名一致性。

确认地图目标后，再考虑第三套 task-specific VAE 和 LDM。新增 `task=timing` 配置、标签读取和 mask、训练集归一化与 latent statistics，保留独立 checkpoint 与评估指标。分析 VAE 能否保留高风险 tile，然后训练扩散分支，和确定性风险图基线比较。原始 DRC/congestion 的配置及 checkpoint 继续独立存放。[CLDRoute 的任务专用潜空间设计](https://arxiv.org/html/2607.16674v1#S3.SS2)

### 8.3 延时不确定性

可以先在延时头上输出 P10、P50、P90，以 pinball loss 学习分位数并在验证集校准。用 held-out 布局检查区间覆盖率、宽度和高风险弧上的覆盖。以 CLDRoute 的生成拥塞方差作为可选条件时，仍按 timing 真值评估区间。若以后要给关键路径出置信区间，应在同一个设计场景里联合生成弧延时并做传播，保存路径内共享网和空间上下文的依赖。

## 9. 主要风险与对应检查

| 风险 | 实施中检查 |
| --- | --- |
| 两套数据名称相同但布局不同 | 按完整 variant 配对，抽查网表指纹、宏和 pin 坐标，记录无法匹配行 |
| Pin 和栅格坐标错位 | 显式保存 DBU、原点、范围和 y 轴变换。先在已有布局上叠图检查 |
| 标签列或单位解释错误 | 对照官方文档、原始 SDF/STA 或作者元数据。无法确认时保留发布数据的原始数值和列顺序 |
| GR/SDF 数据造成阶段混用 | 每个特征标注可用阶段，保证对照使用同样时间点。保留严格 placement-only 的独立设置 |
| 发布缺件或同一设计多变体造成结果偏斜 | 报告各 split 匹配数量、失败原因和设计族覆盖。按布局汇总和重采样 |
| 融合模型复杂度提高但收益来源不明 | 比较 B→C→D，分尺度消融，单独计时。先做冻结特征再判断是否需要微调 |
| Edge MAE 下降但关键路径表现无收益 | 在具备 endpoint 标签后单独比较违例召回与 WNS/TNS，最终以 EDA 运行验证优化收益 |

这份方案以 [前置工作汇总](CLDRoute_复现前置工作与问题汇总.md) 和 2026-12-01 的测试报告为现有基础。首版以数据配对成功、graph-only 基线可重算，以及冻结空间特征的公平消融三项产物为目标。
