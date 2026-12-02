# CLDRoute Phase 1 原型与 N14 时序覆盖审计

**2026-12-02 · gpu03 · CLDRoute `383281f9f7eca0f037d511a24749dca6cdd74837`**

几何 MLP 与原生 PyTorch GNN 已在 N28 单布局上跑通，共完成四组 GPU 1 训练和同配置复跑。N14 timing 归档的首批成员证实，原 train、val、test 的八个设计族均有可精确匹配的 pin 位置样本。**建议将 N14 作为沿用原 split 的正式实验首选，先核实每个 split 的完整时序三件套和输入阶段，再启动训练。** [实施方案](../../CLDRoute_延时预测扩展实施方案.md) · [Phase 0 报告](phase0_feasibility_report.md)

## 1. CircuitNet 官方实现

在 `gpu03` 通过 GitHub API 读取官方固定提交 `41ade1d7e913a418b4495b6b13630b26b0ff7279` 的完整 88 项递归树，读取并校验 `net_delay_prediction/` 下的四个 Git blob。训练与 checkpoint 测试共用 `train.py`。 [固定版本目录](https://github.com/circuitnet/CircuitNet/tree/41ade1d7e913a418b4495b6b13630b26b0ff7279/net_delay_prediction)

- **输入与标签。** `net_edges[:, :2]` 构造 driver→sink 和反向消息边，`net_edges[:, 2:]` 原样转为 float32，四列依次为 early-rise、late-rise、early-fall、late-fall，发布单位为 ns，来源为 SDF。pin 名去掉反斜线后查表，节点输入为四项原始边框坐标，单位 µm，无归一化。精确 PVT 与原始 SDF 的零值成因仍待核实。 [构图代码](https://github.com/circuitnet/CircuitNet/blob/41ade1d7e913a418b4495b6b13630b26b0ff7279/net_delay_prediction/build_graph.py#L27-L40) · [时序字段说明](https://circuitnet.github.io/feature/timing%20features.html)
- **零值与训练。** 官方保留全部零标签，未应用 mask。加载器把四列都变换为 `ln(delay_ns + 0.0001) + 9.211`，所以原始零进入损失时约为 `0.0006596`。DGL 模型输出四列，训练使用变换空间的逐图 MSE，累积所抽布局的梯度后做 Adam 更新。其自定义布局抽样以文件名排除含 `zero` 的 train 候选。 [加载器](https://github.com/circuitnet/CircuitNet/blob/41ade1d7e913a418b4495b6b13630b26b0ff7279/net_delay_prediction/data_graph.py#L7-L24) · [四路输出](https://github.com/circuitnet/CircuitNet/blob/41ade1d7e913a418b4495b6b13630b26b0ff7279/net_delay_prediction/model.py#L70-L82) · [训练损失](https://github.com/circuitnet/CircuitNet/blob/41ade1d7e913a418b4495b6b13630b26b0ff7279/net_delay_prediction/train.py#L63-L96)
- **官方指标。** 训练日志报告抽样测试集的平均布局 MSE。测试函数逐布局展平四列，在 log 空间调用 `r2_score(prediction, truth)`。参数顺序使分母取预测方差。Phase 1 在 ns 空间以真值方差计算标准 R²。 [官方测试函数](https://github.com/circuitnet/CircuitNet/blob/41ade1d7e913a418b4495b6b13630b26b0ff7279/net_delay_prediction/train.py#L45-L61)

## 2. N14 覆盖

从 `gpu03` 使用 `HF_ENDPOINT=https://hf-mirror.com` 读取 `CircuitNet/CircuitNet` 固定 revision `df74f33e302f927bf0548dc0d7936ca43b634f2a` 的树和 LFS 元数据。N14 timing 目录有 **8 组、14 个对象，共 217,880,667,890 B（202.92 GiB）**。README 要求将分片按 `aa → ab → ac` 顺序拼成一个 tar.gz。README 和 LFS 元数据均无逐布局成员索引。另有 `graph_features/` 下的八个同族图归档和一个 `graph_information.tar.gz`，内容及其与 timing 三件套的对应关系待验证。 [timing 目录与 README](https://hf-mirror.com/datasets/CircuitNet/CircuitNet/tree/df74f33e302f927bf0548dc0d7936ca43b634f2a/CircuitNet-N14/timing_features) · [graph_features 目录](https://hf-mirror.com/datasets/CircuitNet/CircuitNet/tree/df74f33e302f927bf0548dc0d7936ca43b634f2a/CircuitNet-N14/graph_features)

| split | 设计族及 CLDRoute CSV 行数 | timing 归档名与对象大小（GiB，按分片顺序） |
| --- | --- | --- |
| train | RISCY 3,456 | `RISCY-part-aa/ab/ac`，20.00 / 20.00 / 1.02 |
| train | RISCY-FPU 3,456 | `RISCY-FPU-part-aa/ab/ac`，20.00 / 20.00 / 17.17 |
| train | zero-riscy 3,456 | `zero-riscy-part-aa/ab`，20.00 / 11.59 |
| val | Vortex-small 96 | `Vortex-small.tar.gz`，2.87 |
| val | Vortex-large 74 | `Vortex-large.tar.gz`，15.80 |
| test | nvdla-small 96 | `nvdla-small.tar.gz`，6.17 |
| test | nvdla-large 68 | `nvdla-large-part-aa/ab`，20.00 / 7.98 |
| test | openc910-1 96 | `openc910-1.tar.gz`，20.32 |

对每族的独立归档或首片各做一次 HTTP 206 读取，每次 512 KiB，总共 **4 MiB**。每族开头都包含 `pin_positions/`，八个观测 NPZ 的完整 basename 均精确命中 CLDRoute split。已证实两个 val 族和三个 test 族有 pin 样本。由于这些样本排在大尺寸成员开头，归档前缀未到达 `nodes` 或 `net_edges`，完整三件套交集仍未知。官方 N14 说明覆盖 placement、CTS、route 三阶段，仍需逐样本核验可用阶段和同布局标签。 [N14 阶段说明](https://circuitnet.github.io/feature/timing%20features.html)

| 交集口径 | train | val | test |
| --- | ---: | ---: | ---: |
| 按归档族名推得的候选上限 | 10,368 / 10,368 | 170 / 170 | 260 / 260 |
| 按实际 pin 成员名确认的布局下界 | 3 | 2 | 3 |
| 候选 ∩ CLDRoute 已发布 congestion feature 上限 | 8,900 | 147 | 216 |
| 候选 ∩ CLDRoute 已发布 DRC feature 上限 | 9,598 | 163 | 239 |
| 已确认 pin ∩ 已发布 congestion feature 下界 | 3 | 1 | 2 |
| 已确认 pin ∩ gpu03 本地 congestion feature 下界 | 0 | 0 | 2 |
| 完整 timing 三件套的精确交集 | 未知 | 未知 | 未知 |

CLDRoute 发布索引来自 `reproduction/gpu03-2026-12-01/dataset-repo.json`，固定 revision `baf74afb63b8a0e82d378bf859be6ddab0bac596`。本地 `reproduction/test_eval/data/CircuitNet-N14/` 有 836 个栅格文件，均属 test，包括 congestion 197 对、DRC 221 对，时序三件套为 0。逐归档精确字节数、LFS SHA-256、观测成员名和 split 交集均保存在远程 `n14_coverage_audit.json`。 [CLDRoute 发布索引](https://hf-mirror.com/datasets/kiranthorat/CLDRoute-dataset/tree/baf74afb63b8a0e82d378bf859be6ddab0bac596)

## 3. 原型实现与数据契约

- `build_manifest.py` 用原 split 与完整 basename 绑定资产，保留缺失原因、发布和本地 routing 路径、三件套路径、stage、坐标证据与 revision。N28 pilot manifest 共 10,242 行。train 有 19 个布局取得至少一件时序资产，16 个具有 nodes 和 edges，1 个具有完整三件套及栅格。16 个布局有 2,467,271 条数值有效弧，完整布局有 124,047 条可监督弧。原 val、test 在 pilot 中均无时序资产。
- `dataset.py` 保留原 pin 和弧索引，将 float64 的前两列无损转为整数索引，将四列延时转为 float32 ns。节点特征包括归一化位置、框尺寸、入出度、方向和可由名字判定的 pin 提示。弧特征包括相对位置、线长、fanout 和按 driver 及其全部 sinks 算出的 HPWL。以 driver pin ID 作为 net ID 代理。缺坐标可显式报错，或以位置及标签 mask 记录。全零四列可保留或整弧屏蔽。log1p 的尺度只由训练集有效正标签的中位数拟合。7100 的观测 pin bbox 为 `[0, 0, 559.65, 557.70]` µm，GCell 观察范围为 249 × 249，布局的独立 DEF die/core 边界仍待核验。
- `model.py` 的 Group A 用 arc 几何和端点标量特征。Group B 加入两层 PyTorch 双向、按边特征调节的残差消息传递。两者均输出四列，可通过 `context_dim` 接入后续空间特征。此轮输入 stage 是 `post_route_timing_graph`。
- `train.py` 与 `evaluate.py` 支持确定性 seed、masked Huber/L1、按布局编码和按弧分块解码。评估在 ns 中计算 micro 与布局等权 macro、四列拆分、长线和高扇出子集、逐布局 Top 1% 召回。长线与高扇出阈值取训练弧第 90 百分位并包含边界。Top 1% 用有效四列均值排序，平局按原弧索引打破。每次运行保存 checkpoint、元数据、损失曲线、指标和带端点索引及 mask 的逐弧 CSV.GZ。

## 4. gpu03 烟雾测试

使用 `7100-zero-riscy-a-1-c2-u0.7-m1-p4-f0`，对完整布局的 124,047 条弧构造弱连通分量。seed 42 抽取 6,000 个 train 分量和 2,000 个 val 分量，得到 **17,349 / 5,406 条弧**，两组共享 driver 与 pin 均为 0，其余 101,292 条弧在本次抽样外。全图 27,801 条四列全零弧，四个缺失坐标 pin 均未被弧引用。主跑统一 `zero_policy=keep`，独立校验也验证了 `mask_all_zero` 和严格缺坐标报错。以下指标只反映该布线后布局的流水线验证。正式的跨布局泛化仍待测量。

80 次 Adam 更新，学习率 0.001，decoder chunk 为 4,096，宽度 32，Huber δ 为 1（各自目标空间）。log1p 的训练尺度为 0.001049999963 ns。表中 loss 为训练损失，raw 与 log1p 位于不同目标空间。

| 组别 | Huber 目标 | 第 1 步 | 第 20 步 | 第 40 步 | 第 60 步 | 第 80 步 | 降幅 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A 几何 MLP | raw | 1.833e-5 | 5.088e-6 | 4.261e-6 | 3.259e-6 | 2.795e-6 | 84.75% |
| A 几何 MLP | log1p | 0.47054 | 0.39626 | 0.17037 | 0.10963 | 0.07126 | 84.86% |
| B 图模型 | raw | 3.155e-5 | 5.753e-6 | 4.121e-6 | 3.013e-6 | 2.484e-6 | 92.13% |
| B 图模型 | log1p | 0.47185 | 0.34557 | 0.12237 | 0.04092 | 0.03400 | 92.79% |

| 组别 / 目标 | val MAE（ns） | val RMSE（ns） | val R² | Top 1% 召回 |
| --- | ---: | ---: | ---: | ---: |
| A / raw | 0.00143065 | 0.00290250 | 0.77692 | 32/55（58.18%） |
| A / log1p | 0.00144246 | 0.00347559 | 0.68013 | 32/55（58.18%） |
| B / raw | 0.00122480 | 0.00271244 | 0.80518 | 32/55（58.18%） |
| B / log1p | 0.00099906 | 0.00272405 | 0.80351 | 32/55（58.18%） |

单布局下 micro 和 macro 同值。`mae_ps` 为 `1000 × mae_ns`。`verify.py` 从导出的 5,406 条 val 弧独立重算四组各七个指标范围，包括 MAE、RMSE、R² 和 Top 1% recall。与 JSON 及逐布局 CSV 的最大绝对差为 **3.33e-16**，通过 `atol=1e-6`。四组重新训练、重新评估后，损失曲线和解压后的逐弧预测内容逐字节一致。

| 组别 / 目标 | 训练总墙钟（s） | 80 步训练与验证循环（s） | 评估总墙钟（s） | 训练峰值已分配 / 保留（MiB） | 评估峰值已分配 / 保留（MiB） |
| --- | ---: | ---: | ---: | ---: | ---: |
| A / raw | 19.221 | 5.559 | 4.909 | 71.35 / 72 | 35.97 / 38 |
| A / log1p | 8.697 | 2.962 | 4.908 | 71.35 / 72 | 35.97 / 38 |
| B / raw | 10.290 | 4.480 | 5.269 | 168.68 / 196 | 43.93 / 64 |
| B / log1p | 10.032 | 4.191 | 5.522 | 168.68 / 196 | 43.93 / 64 |

时间为本次 GPU 1 作业的同步墙钟，含对应 CPU 开销。显存为本进程的 PyTorch CUDA allocator 峰值，元数据保留精确秒数和字节数。所有 CUDA 进程使用 `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1`，逻辑 `cuda:0` 对应物理 GPU 1（PCI `A8:00.0`），PyTorch `2.7.1+cu128`。GPU 0 的 141 次采样均无 CUDA 计算进程。GPU 0 有独立图形进程和 0–12% 的短暂利用率，本任务未向其提交作业，整卡持续空闲的条件未满足。

运行结束时 `git diff --exit-code HEAD --` 返回 0。新增源码均为远程 `/home/yxwang1/AIPnR/CLDRoute/src/timing/` 下的 untracked 文件，远程产物均在 `/home/yxwang1/AIPnR/CLDRoute/reproduction/timing/phase1_proto/`，含四组运行目录、复跑、GPU 监控、`verification.json`、`verification_git.txt` 与 `n14_coverage_audit.json`。

## 5. 正式训练决策

优先让 **N14 沿用原 train/val/test**。两个 Vortex 验证族和三个 nvdla/openc910 测试族都已有精确 pin 名命中。启动前取得逐布局可用清单或少量定向三件套，核实各 split 的 `nodes + net_edges + pin_positions`、stage 配对及与 CLDRoute congestion 栅格的交集。要做 placement 或 early/global routing 推理，还需把该阶段的拓扑映射到 post-route 标签，并独立核对坐标框及栅格方向。

若 N14 仍无法定向取得三件套，可用 N28 的 `RISCY-a`、`RISCY-FPU-a`、`zero-riscy-a` 做按族留出的布线后几何/图实验。三族在 CLDRoute 原划分中均属 train。这项备选实验需建立独立设计族 split，且对 `RISCY-a` 与 `RISCY-FPU-a` 的共享设计谱系做分组核查。原 N28 val/test 的 pin 资产仍未找到。 [N28 Phase 0 覆盖证据](phase0_feasibility_report.md)
