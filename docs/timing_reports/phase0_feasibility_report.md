# CLDRoute N28 延时预测 Phase 0 数据可行性报告

**2026-12-02 · gpu03 · CLDRoute `383281f9f7eca0f037d511a24749dca6cdd74837`**

## 结论

**Phase 1 按原 train/val/test 启动正式基线和融合训练，暂缓。** 已取得 19 个 N28 布局的部分或全部时序资产，全部属于训练集的 3 个设计族。16 个布局有 `nodes + net_edges`，共 2,467,271 条数值有效的 driver→sink 弧。1 个布局同时有 `nodes`、`net_edges`、`pin_positions` 和 CLDRoute 栅格，该布局的 124,047 条弧均可关联两端坐标。另有 2 个布局可复核 pin 与栅格的空间关系。官方 N28 pin 归档目录只覆盖 3 个训练设计族，原 validation 和 test 设计族都没有对应归档。发布 N28 拓扑和 pin 位置均来自布线后，拟用于 placement 或 global-routing 推理的图仍需输入阶段的来源和弧映射。

可在现有完整训练布局上用 CPU 做 **数据契约、mask 和几何／图模型的单布局 smoke test**。这一检查可验证数据接口和损失有限，发布图只适用于布线后诊断。开始正式 Phase 1 前需要可逐布局取得的时序清单及两组 held-out 资产、输入阶段图到布线后标签的映射，以及零值语义和空间坐标元数据。按原 split 保留验证和测试角色。

对应 [实施方案 §2、§3、§7、§9](../../CLDRoute_延时预测扩展实施方案.md) 和 [2026-12-01 数据清单](../gpu03-2026-12-01/data_manifest.md)。

## 1. 服务器与数据入口

两段 SSH 均成功，Windows → `mu01` 的非交互连接使用端口 6801，`mu01` → `gpu03` 的远端主机名回读为 `gpu03`。服务器工作路径为 `/home/yxwang1/AIPnR/CLDRoute`，使用其 `.venv-gpu03/bin/python`（Python 3.10.12）。`df -h` 显示共享 `ibio01:/home` 232T 总量、71T 已用、151T 可用、32% 使用。两节点共享该挂载。

在两节点的 `/home/yxwang1` 和常见数据目录查找 CircuitNet、`net_edges`、`pin_positions`、SDF 和 timing/graph feature 路径，深度上限为 7。可读范围内只见现有 `reproduction/test_eval/data/CircuitNet-N14` 和 `CircuitNet-N28` routability 目录。原 split 路径前缀 `/data2` 在两节点都不存在。部分常见挂载点不存在，`/opt` 有权限拒绝，资产结论限于已查可读范围。

| 入口（从 gpu03 实测） | 可访问性和索引证据 |
| --- | --- |
| CircuitNet GitHub / GitHub Pages | GitHub API 和文档 HTTP 200。仓库提交 `41ade1d7e913a418b4495b6b13630b26b0ff7279` 的递归树 88 项且完整，releases 数组为空。包含 graph demo、两个 route DEF、构图/提取代码。GitHub 的六个实例位置 demo 中 train/val/test 精确命中 4/1/1，两个 route DEF 均命中 train。raw.githubusercontent.com 超时，GitHub Git blob API 可读取代码并核对 Git blob。 |
| 官方 Google Drive | `drive.google.com` 普通和 embedded listing、`www.googleapis.com`、`drive.usercontent.google.com` 均报 `[Errno 101] Network is unreachable`。未得到 HTTP 或登录状态。 |
| 官方 Baidu Netdisk | 文档页和 GitHub README 所列的两个分享均返回提取码页。提交各自发布的公开提取码成功，`errno=0`，未要求交互登录或 CAPTCHA。文档页分享的匿名目录递归列出 `CircuitNet/CircuitNet-N28/timing_features/{pin_positions,timing_features_post_route}`。下载正文使用下面的 HF 镜像。 |
| 官方 CircuitNet HF / HF-Mirror | 镜像根树 HTTP 200，只有 `CircuitNet-N14`，`CircuitNet-N28` 目录 HTTP 404。N14 递归树列出 multipart timing archives，与本次 N28 无关。官方 HF 源站的连接超时见 12-01 审计，本次 HF 请求使用 `HF_ENDPOINT=https://hf-mirror.com`。 |
| 社区镜像 `sylcjl/circuitnet` | 递归树 HTTP 200、174 项、无后续页。固定 revision `181814720a0b91ccfb71b01f2df5780b1dd1cff4` 的 N28 源可匿名 HTTP 206 范围读取。ZIP 中央目录可完整查阅，内层 TGZ 只有有界前缀。未把其他节点的同名归档计入 N28。 |
| 社区镜像 `introvoyz041/Circuitnet` 等 | `introvoyz041` 的目录开放，含 GitHub demo 和示例 DEF，供独立几何核验。其他已查仓库的公开树只见 N14、N45、N28 IR-drop 或代码示例，未发现逐布局 N28 timing triplet 入口。 |
| CLDRoute 数据集镜像 | 固定 revision `baf74afb63b8a0e82d378bf859be6ddab0bac596` 的树 HTTP 200。使用 12-01 在服务器留存的完整元数据索引 `reproduction/gpu03-2026-12-01/dataset-repo.json`，共 79,252 文件，无 timing 部件路径。索引 SHA-256 为 `5967eb9e32643c22c7ecca1a60d6a164d63e5ece9a97de524cfc5a4d735267c7`。三个抽查栅格均按该索引发布的 LFS SHA-256 校验。 |

[Baidu 官方下载入口与 Google Drive](https://circuitnet.github.io/intro/download.html) · [CircuitNet GitHub 固定版本](https://github.com/circuitnet/CircuitNet/tree/41ade1d7e913a418b4495b6b13630b26b0ff7279) · [官方 HF 树](https://hf-mirror.com/datasets/CircuitNet/CircuitNet/tree/main) · [社区 timing 镜像固定版本](https://hf-mirror.com/datasets/sylcjl/circuitnet/tree/181814720a0b91ccfb71b01f2df5780b1dd1cff4) · [CLDRoute 数据集固定版本](https://hf-mirror.com/datasets/kiranthorat/CLDRoute-dataset/tree/baf74afb63b8a0e82d378bf859be6ddab0bac596)

官方 Baidu 目录提供 `timing_features_post_route/{nodes,net_edges}.tar.gz`（合计 6,440,876,231 B）以及 17 个 `pin_positions-<design>-<part>.tar.gz`（合计 36,357,512,982 B）。设计族为 `RISCY-a`、`RISCY-FPU-a`、`zero-riscy-a`，分片数分别为 6、5、6。社区镜像的 N28 单独对象 `nodes-018.tar.gz` 和 `net_edges-001.tar.gz` 分别与 Baidu 文件大小一致，首批成员采用 N28 ID，镜像归档身份用其公布的 LFS SHA-256 标识。整包一致性未经全量散列验证。普通 gzip 压缩流缺少可独立读取的逐成员目录，官网目录、ZIP 中央目录和已读前缀只能给出候选族和保守下界。没有下载完整归档。 [CircuitNet timing 格式](https://circuitnet.github.io/feature/timing%20features.html)

## 2. 布局身份、split 与可用覆盖

原 split CSV 每行的 feature 与 label basename 一致。以完整 basename 去掉 `.npy`／`.npz` 进行精确 join，保留数值序号、大小写、`-a/-b`、宏变体、clock、utilization、macro placement（含原始 `mNone`）、power mesh、filler 参数。pilot 保留了三种设计、2/5/20 ns 的 clock 配置和多种宏布局、利用率及电源网变体。已保存的 19 个布局都是 `f0`，当前样本缺少 `f1` 对照。索引前缀共暴露 27 个 N28 ID，全部精确命中 train，其中 26 个在固定发布版有 congestion feature。未发现观测 ID 的重名或不匹配项。未取得完整 timing 资产的行保持待查，不由前缀推断缺件。

| split | 原始布局 / 设计族 | timing 部件精确命中 ID | 已取节点和弧 | 已取三件套 | 已取 pin | 已核数值有效弧 | 官方 pin 族条件下的候选上限 | 上限中有发布 congestion feature |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| train | 7,872 / 4 | 27 | 16 | 1 | 4 | 2,467,271 | 6,014 / 3 族 | 5,874 |
| val | 1,248 / 1 | 0 | 0 | 0 | 0 | 0（未抽样） | 0 | 0 |
| test | 1,122 / 1 | 0 | 0 | 0 | 0 | 0（未抽样） | 0 | 0 |

- train 由 `RISCY-a` 2,003、`RISCY-b` 1,858、`RISCY-FPU-a` 1,969、`zero-riscy-a` 2,042 行组成。val 全部为 `RISCY-FPU-b`，test 全部为 `zero-riscy-b`。val/test 的 0 候选上限适用于当前官方 pin 归档目录。nodes/edges 对这些 split 的全量成员交集未知，可能存在未收录资产。全集的 exact timing overlap 和有效弧总数留空。
- CLDRoute congestion 发布 feature 数为 train/val/test **7,692 / 1,220 / 1,088**，缺 feature **180 / 28 / 34**。对应完整 feature+congestion-label 对为 **7,504 / 1,193 / 1,067**。现有 `reproduction/test_eval/data/CircuitNet-N28/training_set_expanded/congestion/feature` 的 **1,067** 个文件全部属于 test，与准备好的 test CSV 一致。抽查传入的 3 个 train 栅格放在 Phase 0 目录下。现有 test 栅格与观测时序 ID 交集为 0。
- 原始 ID、数字序号、去序号的完整变体键均无重复或跨 split 冲突。连 filler 参数也去掉后，仍无跨 split 同键。固定发布索引显示 5 对 val/test congestion feature 有相同 LFS SHA-256，具体 ID 在 `index_summary.json`。相同字节表明需检查发布文件或数据别名，物理布局是否相同仍需网表/DEF 证据。三组栅格叠图和一个 route DEF 的实例名称核验提供个别布局的独立空间证据。

[CircuitNet N28 命名约定](https://circuitnet.github.io/feature/properties.html)

## 3. 小批样本和弧标签

**19 个 timing 布局中，1 个三件套、15 个节点＋弧、3 个仅 pin。** 保存 36 个时序 NPZ，共 65,460,690 B，另保存 3 个 CLDRoute feature NPY。选取 HF 镜像 N28 nodes/edges 两个 tar 的前 16 个同名成员，两个 tar 内部次序不同，按 basename 对齐。Pin 从 4 个有界范围读取，包括一个嵌套 ZIP 的前三个 TGZ 成员，保留所选 NPZ。尝试获取 ID 335 的 pin 时触及 40 MiB 范围上限。压缩流顺序解码期间经过的成员中，只有所选 pilot 写盘。三个具有 CLDRoute 输入的布局是 ID **1、3880、7100**。ID **7098** 只有 pin，固定 CLDRoute 索引缺 congestion feature。图包在 `pilot_timing/{nodes,net_edges,pin_positions}/<sample_id>.npz`，栅格在 `pilot_timing/cldroute_inputs/<sample_id>/input.npy`。

| 检查项 | 实测结果 |
| --- | --- |
| `nodes` | 一维 Unicode，16 个布局共 3,302,609 个位置，单布局 158,152–298,029，实测 `<U164`、`<U186`、`<U194`、`<U199`。2,078,866 个名字按官方 loader 去反斜线，处理前后均无重名。 |
| `net_edges` | `float64 [E,6]`，单布局 118,982–218,688 行。`[:,0:2]` 均为可无损转换的非负整数且在对应节点范围内。无无效索引、无自环、无重复 src/dst 对。 |
| `net_edges[:,2:]` | 四列用原始 **ns**。CircuitNet 文档依次定义为 **early-rise、late-rise、early-fall、late-fall**，来源为 SDF；官方构图在入图时转 float32。各列范围 0–1.557899952 ns，无负值、NaN、Inf，rise/fall 各自无 early > late。发布 SDF 原件、`TIMESCALE`、具体 library/PVT 分析场景和缺值约定本次未独立核实。 |
| 零与相同列 | 各列零值数为 551,238 / 551,238 / 551,239 / 551,239。551,227 条四列全零（22.34%），551,250 条至少一列零。2,325,590 条四列完全相等，141,681 条有差异。数值有效弧的分母包括全零。缺标签 mask 的语义须追溯原始 SDF 或发布方说明，报告保留原始零值。 |
| 键与扇出 | 源列是 driver，目的列是 sink；反向边只用于消息传递。357 千个布局内 driver 位置各有多个 sink（精确数 356,797），最大观测 fanout 930。384 个布局内目的 pin 有多个不同 source，80 个节点未被弧引用，无同时处在 source/destination 两列的 pin。表中缺少显式 `net_id`，driver 分组用作 fanout 诊断，网络级标识仍需原网表。 |
| Pin dictionary | 4 个 NPZ 的数组是标量 object `()`，内含 pin 名到 8 项值的字典。提取后分别为 `[328015,8]`、`[476623,8]`、`[255816,8]`、`[263169,8]`。前 4 项为微米 `left,bottom,right,top`，后 4 项为整数 GCell 同序。检查转为 float64，坐标均有限，无反向 bbox 或双轴零尺寸 bbox。 |

ID `256-RISCY-a-1-c5-u0.7-m2-p1-f0` 的 driver 索引 5，名称 `FE_OCPC1476_testmode_i/Z`，连接四个不同的 sink 索引 104374、128121、111501、190720。对应四列向量各自等于 0.0027、0.00314999985、0.00300000015、0.0027 ns，例示一个 driver 的多个 sink 分行保留标签。ID 7100 的 167,889 个图节点中有 4 个 PLL 未使用 pin 在位置表缺名，其余 167,885 个节点命中。124,047 条弧全部有坐标。该布局的全零弧和其他弧端点曼哈顿距离中位数分别为 2.61 和 13.40 µm，零值有空间结构，原因未由此确定。

[官方 timing 格式](https://circuitnet.github.io/feature/timing%20features.html) · [固定版本官方构图代码](https://github.com/circuitnet/CircuitNet/blob/41ade1d7e913a418b4495b6b13630b26b0ff7279/net_delay_prediction/build_graph.py) · [官方 net delay 教程](https://circuitnet.github.io/tutorial/experiment_tutorial.html#Net_Delay)

## 4. 坐标与 256×256 栅格核对

代表 pin `core_region_i/instr_mem/sp_ram_wrap_i/sp_ram_bank_i/AM[0]` 在 ID 1 中的值为 `[272.47,88.09,272.74,88.32,121,39,121,39]`。4 组 pin 的 GCell 与微米中心点线性拟合斜率为 2.24980–2.25007 µm/GCell。ID 1 的同名官方 `detailed_route.def.gz` 明示 2,000 DBU/µm 和 die `(0,0)‒(1167600,1165800)` DBU，即 `[0,0,583.8,582.9]` µm。Route DEF 分段 GCell 网格为 259×259，主步长 4,500 DBU，含边缘和局部非主步长。位置表的 58,360 个实例名全部命中该 DEF（58,361 个 component）。328,015 个 bbox 和中心均落在 die 内。按公开 reader 的分段思路重建边界后，x/y 各 656,030 个 bbox 端点的 cell 索引分别有 641,098 / 654,222 个精确相等，诊断性上边界裁剪后所有端点差值 ≤1 cell。像素叠图直接使用发布 GCell 整数，避免引入该重建差异。Core box 和其余三个布局的独立 DEF frame 仍待补。

对每个 pin 取 GCell bbox 中心，令 `i = floor((center + 0.5) * 256 / grid_size)`。比较 x/y 转置及各轴翻转共 8 种映射，对各个候选计算 `log1p(pin_count)` 与 `RUDY_pin`、`RUDY`、`cell_density` 及 `macro_region` 的相关性和热点交并比。三者的最佳映射均为 **数组索引 `[x,y]`，相对物理坐标无 x/y 翻转**。选择依据是训练布局的 cell-density Spearman。次优方向的 Spearman 分别为 0.464、0.487、0.492。以下的热点交并比使用稳定排序的固定前 10% 像素。

| ID / 设计 | GCell 宽×高及其依据 | pin 数 | 越界 / 裁剪 | RUDY_pin Pearson / Spearman | RUDY_pin 热点 IoU | cell-density Pearson / Spearman |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 / RISCY-a | 259×259，route DEF | 328,015 | 0 / 0 | 0.8192 / 0.8554 | 0.2971 | 0.7668 / 0.7608 |
| 3880 / RISCY-FPU-a | 276×275，观测的 GCell 最大索引 +1 | 476,623 | 0 / 0 | 0.7346 / 0.8344 | 0.1890 | 0.7326 / 0.7583 |
| 7100 / zero-riscy-a | 249×249，观测的 GCell 最大索引 +1 | 263,169 | 0 / 0 | 0.7825 / 0.8233 | 0.2502 | 0.7178 / 0.6939 |

- ID 1 使用已核验 die box 的微米中心投影，越界/裁剪同为 0，和 GCell pin 计数图的 log-count Pearson 为 0.9749。用官方实例位置 demo 中的 PLL 和两块 SRAM 的 bbox 生成宏掩码，与 CLDRoute raw channel 0 阈值 0.5 的掩码交集为 20,304 像素，IoU 为 0.8073。CLDRoute 宏掩码还覆盖 halo 等区域，精确裁剪和原始 resize 规则待核。独立 DEF 和 demo NPY 的字节通过官方 Git blob SHA-1 与镜像 SHA-256 的双重校验。
- ID 3880、7100 的 GCell 边界由发布 pin 的观测范围外推。0 个越界是按这两个候选框计算的结果，需同布局 DEF 验证物理边界。ID 7098 的 pin 范围与 7100 一致，无对应 CLDRoute feature 可做实测。
- 三份 `input.npy` 均为 `float32 [256,256,11]`，所有值有限且范围 [0,1]。按原 loader 删除 raw 索引 **6**（`macro_boundary_distance`）后为 `[10,256,256]`。本次三个布局 raw channel 6 的范围均为 [0,0.00276214]。用 raw 索引 0/1/2/5 做宏、RUDY、RUDY_pin、cell density 核对，图片保存在 `overlays/<sample_id>.png`，8 种映射的逐 channel 数值在 `coordinate_checks.json`。

[CircuitNet GCell 和数组约定](https://circuitnet.github.io/feature/properties.html) · [官方 DEF/特征提取代码](https://github.com/circuitnet/CircuitNet/blob/41ade1d7e913a418b4495b6b13630b26b0ff7279/feature_extraction/src/read.py) · [CLDRoute N28 通道顺序](https://github.com/kiranthorat3/CLDRoute/blob/383281f9f7eca0f037d511a24749dca6cdd74837/src/cong_vae/analyse_expanded.py) · [CLDRoute N28 loader 配置](https://github.com/kiranthorat3/CLDRoute/blob/383281f9f7eca0f037d511a24749dca6cdd74837/src/ldm_control/latent_config.py)

## 5. 输入阶段与信息泄漏

1. CircuitNet timing 文档明确 N28 pin 特征在 routing 后提取，pin 位置来自 DEF，pin-oriented timing graph 和延时标签来自 SDF。官方构图脚本默认 `./post_route`，正向边直接使用发布 `net_edges` 前两列。单布局的 DEF 实例、坐标和名字核验支持这一路径。教程描述的应用目标是在 placement 预测，发布 N28 文件的提取时点应以 timing 专页和实际归档为准。[Timing 专页](https://circuitnet.github.io/feature/timing%20features.html) · [Graph 来源](https://circuitnet.github.io/intro/overview.html#graph-features)
2. CircuitNet routability 代码用 `read_place_def` 产生 macro、cell 和 RUDY 相关原料。栅格坐标初始化依赖 `read_route_def`，公开实现允许 global-routing DEF 并建议 detailed-routing DEF。仅凭已归一化的 11 通道数组无法追溯每个发布布局的栅格生成时点。CLDRoute Table 2 中 retained channels 的 geometry/demand 为 macro、cell density、RUDY 系列，supply 为 `GR_util_H/V` 与 `eGR_overflow_H/V`。完整 conditioner 的候选推理阶段是 placement + 可用的 early/global routing，需补充 grid、GR/eGR 取数时点的证据。严格 placement-only 应使用在 placement 可生成的坐标格和许可通道。[CircuitNet 公开特征提取](https://github.com/circuitnet/CircuitNet/blob/41ade1d7e913a418b4495b6b13630b26b0ff7279/feature_extraction/README.md) · [CLDRoute Table 2](https://arxiv.org/html/2607.16674v1#S3.SS1)
3. 补齐 per-layout placement／early-GR DEF 和连通关系后，应从预期推理阶段构图，以实例、pin、net/arc 键连接 post-route SDF。单列 ECO、缓冲器增删、重命名、一对多和缺标签比例，按布局和族留可追溯记录。当前未取得可配对的 placement 与 post-route 原始网表、SDF 和提取清单，布线前后弧覆盖未知。给原 split 的 2 个 held-out 设计族补齐时序资产并独立验证身份，是正式对照的启动条件。

## 6. 产物与验证

服务器上的唯一新增目录为 `/home/yxwang1/AIPnR/CLDRoute/reproduction/timing/phase0/`。路径均相对此目录。

| 路径 | 内容与校验 |
| --- | --- |
| `coverage_by_split.csv` | 3 行拆分。报告局部 exact match、可用部件、完整图、数值有效弧和候选上限。SHA-256 `a58c5da2a1a324228d8ae28ae8805f74f97f809cc4d358937a5f4ec710edfbf5` |
| `layout_manifest.csv` | 10,242 行，原 split、变体、路由特征路径、timing 部件及本地 pilot 路径。SHA-256 `8ce64a8b28bc3114a8e8008be10c088aca1a2cfadb030501df0c57bd13725821` |
| `pilot_asset_hashes.csv` | 39 行，逐文件 URL、revision、归档成员、原始大小与 SHA-256。SHA-256 `695ccb47bc12172c569d6c2f58f3c42673bdab8b227a98ce63d92a755eee6d50` |
| `pilot_arc_stats.json`、`pilot_arc_summary.json` | 逐布局 shape、dtype、样值、分位数、方向、索引、fanout 和异常计数。逐布局文件 SHA-256 `95789251f99e6813612a24ce7306bd380f46596cf3ec445bab9a4dddd4c21f78` |
| `coordinate_checks.json`、`overlays/` | 4 组坐标和 3 张叠图。JSON SHA-256 `8695d027fc60f4810b1514d3741892bec89674d772d284825a965902a1ac29eb` |
| `source_indices/`、`index_summary.json` | HTTP 证据、Baidu 目录、ZIP 及 gzip 前缀索引、固定版本代码、原始归档成员证据、候选上限及跨 split 重复 hash 组。 |
| `verification.txt` | gpu03 于 2026-12-02 10:06:47 +08:00 回读基线提交，`git diff --exit-code HEAD --` 返回 0，split、`ckpts/`、`reproduction/test_eval/` 专项 diff 为空，Phase 0 下没有 Git 跟踪文件。 |

全程仅使用 CPU 和网络，数组与绘图进程隐藏 CUDA 设备。timing 文件下载量、归档范围的观察记录以及 N28 index 覆盖范围均可从产物回查。

### 附录 · 已保存 pilot 文件 SHA-256

固定 timing 镜像 revision `181814720a0b91ccfb71b01f2df5780b1dd1cff4`。Node 与 edge 归档的镜像 LFS SHA-256 分别为 `b9a6234d94862960acb83bb80dac08761b7165437c2d2042f408411c2481365a` 和 `c9653de8ca4e1b99255c836f424d5ac3a45b91cb1434984ddfa37feafa317708`。下面是实收成员的散列。CLDRoute 输入使用 revision `baf74afb63b8a0e82d378bf859be6ddab0bac596`。

| sample_id | nodes NPZ | net_edges NPZ | pin_positions NPZ | CLDRoute input.npy |
| --- | --- | --- | --- | --- |
| `1-RISCY-a-1-c2-u0.7-m1-p1-f0` | — | — | `55582a49a4142cddab101bc3d9e809f9d8ad0153689b45f46d9aa9c237309e4f` | `36d8aabbffafc7c2209a78bba079249a6660baac99e59e4d8051fd06adcacec5` |
| `256-RISCY-a-1-c5-u0.7-m2-p1-f0` | `3481268ee238c2c453a998cba78c1aee87aacec0e69747273cb6ef83561ad01e` | `3c649e135aa9b64847b9ffbf7f030a788dcb71751dfec18d91efade60c373de1` | — | — |
| `294-RISCY-a-1-c5-u0.75-m2-p7-f0` | `e23205338e1b4ee64eedfe1470bb9cac0aeb09144e200dfc39e9a2433603261b` | `819327ca2b967e4b41984ea1946a2864c1ea6fd3fb92cca95687ed9dbcc7099c` | — | — |
| `335-RISCY-a-1-c5-u0.8-m3-p8-f0` | `c1ed73362ddeb92a6c1a78c75269704546a9c8760f028183542e44258b425de9` | `12659418af1613eaabd33675d28d86a36abddd35581a68f57bb83f3268492b1a` | — | — |
| `372-RISCY-a-1-c5-u0.9-m1-p5-f0` | `166e5a764ef590fffcb49b4ceb24c80cd3f4b212a4694781abe5d217c0c655de` | `e97185e7bb40b7770d37f40fda78df32362a34692d027aaee203052f8e031e4f` | — | — |
| `506-RISCY-a-1-c20-u0.7-m2-p6-f0` | `225251ed2fc9ededb8b3b9e834024f2420dcd4122001052c88d864ac083ae3bf` | `184c8e979a7c535b4d11414ae1798bcc2dff96c374c1fac32c35e3e9fae191a8` | — | — |
| `537-RISCY-a-1-c20-u0.75-m2-p6-f0` | `273d4732b2936d5d3f3e5e77f7c1ec40e16e35b16b80f48c7b0fdd64391e3f55` | `fa824a9995b87f21f65976c8ab890fbf1359f4bc4efd765de4da900965c6d9d2` | — | — |
| `584-RISCY-a-1-c20-u0.8-m4-p8-f0` | `137dd295b2f8cddfc507b80cfc0f1800bd4ea7e73f16c26b723642ef340b7259` | `0b289c1d302a7575776f55c661ca7d1c81e4b7f99737e9e0529b60a2c5d4a81b` | — | — |
| `1029-RISCY-a-2-c5-u0.8-m1-p7-f0` | `159a4f0d5d12b702517a626c403bef01b2ff2ad250266b8f93315da42428f18e` | `d5eda1dd88bee93d54a0c1e7631d1b0c0276a5fbd15e31cb6f5fc92dd30026ac` | — | — |
| `3880-RISCY-FPU-a-1-c2-u0.7-m1-p1-f0` | — | — | `5e609955583d7373ff1c5a72fb91ef6c81c2671c94fc7368d2fa2c7732d80901` | `c808d51728211a40a3b78e941bf34f9e72bf509c4e1f81e7cc8f41ff39daba3a` |
| `3919-RISCY-FPU-a-1-c2-u0.75-m2-p6-f0` | `20305c325797fc3044d125dc97c43f5e0bd677df10d2fc759ad0b1e65cc00717` | `954200338b82726afef5509aa0b1e7a3c4093db475f4a4cc03926628014c23c4` | — | — |
| `4474-RISCY-FPU-a-1-c20-u0.85-m1-p4-f0` | `7b8095ffbb5092db34130842715aeeb3f28f5fa2afde6a9f7992bfd19c56b082` | `f6801e40a5fb7a2a16474b96c7c37b94ce534e9d7ac5d9f0864e824e223432f7` | — | — |
| `4891-RISCY-FPU-a-2-c5-u0.8-m4-p6-f0` | `1007c254fbdb4fd820ae27d269dd04562a19ce9214ecbebaa69cb86ec6a4ad55` | `37b16ba471f6057af54de377e922c8d0cae16be8012767c5e2ce5fbe976dfc56` | — | — |
| `7098-zero-riscy-a-1-c2-u0.7-m1-p2-f0` | — | — | `d5c9cd53183c543f39d746b4efa0e90dc0a1b33a477ab119d470fedae8561ed2` | — |
| `7100-zero-riscy-a-1-c2-u0.7-m1-p4-f0` | `cafcd6d31c2abf846c6ae7de3c38dfbb73e8d4c48811a4162139d85974f0f42d` | `e951ce9fa3d5194bf6aee819532411974cc7876670889317017b7161ce681737` | `23e35dfd61ecba85fe47483fe2d2614c06a645fec98b5bf72ee6c912d6534c1f` | `aa768ac4e7a22e8c856b85f474bb95273cf04c0ccba482bc9b1a9e0940d3845f` |
| `7239-zero-riscy-a-1-c2-u0.9-m4-p7-f0` | `acbb2e592e98ce78f4bd3b83182a188098d0141c9dfa2af328d16c0f4ed75ee4` | `a34e2c16c5c9c0cfcebe4b19629fe19afb023a017d16d0fb0b8d772eebf0b96e` | — | — |
| `7458-zero-riscy-a-1-c5-u0.85-m1-p2-f0` | `e2cce3fb1d6a384f3a7c2c9d63a2480f2675c048705983e26e368dcefbfafa6a` | `a4b23f45e2ab0e82d517f07e189e2bb61d59abecf332127b37fdb79b09430aaa` | — | — |
| `7917-zero-riscy-a-2-c2-u0.7-m4-p7-f0` | `189bc0669f5746cf0d7ef43c9ed606f51093ce4cc5674c044775f5f54747393c` | `f206282c386fda74c999a43d3f8f577b7a5d02ad52262def4ad99958fe6685f3` | — | — |
| `8117-zero-riscy-a-2-c5-u0.7-m4-p5-f0` | `aea15431de91bb1e5771fd9a02aba60877f8a6f54b5d8f4d099c8096aac56b98` | `d5fb2521a42305e1a380153a4dce1e1d4e4e7547a90131bdf15d657ce6181ab9` | — | — |

ID 1 的独立路线 DEF SHA-256 为 `0dd0188e5e91661bdd6d86aa4a3aa48bb8b6fdc41d5df4dd51ece16ccc84bcde`，SHA-1 Git blob 为 `1ac6b3564b868e9374a6ea10eb57102f17348453`。实例位置 NPY SHA-256 为 `9c1ebf3e0e59c199f408ecfaff5223ce34dd67daa6ad41a101b3f59aea4fc38e`，SHA-1 Git blob 为 `b79c7897f36f2672744da760c5eb80b392ffffcf`。通过固定 revision `65668925b3aa03f6a206294db0cc95524ece14bd` 的镜像下载并与 GitHub blob 核对。[DEF 示例](https://github.com/circuitnet/CircuitNet/tree/41ade1d7e913a418b4495b6b13630b26b0ff7279/feature_extraction/data) · [实例位置示例](https://github.com/circuitnet/CircuitNet/tree/41ade1d7e913a418b4495b6b13630b26b0ff7279/build_graph_demo/instance_placement_gcell)
