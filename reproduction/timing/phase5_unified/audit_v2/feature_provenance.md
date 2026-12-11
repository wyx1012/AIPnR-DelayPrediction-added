# Step 1 · 特征与输入阶段溯源审计（`feature_provenance.md`）

> **审计基准**：基于上游仓库 `383281f9f7eca0f037d511a24749dca6cdd74837`（`git diff --exit-code HEAD --` = `0`）与 `src/timing/*.py` 源码及 [`split_overlap_audit.json`](split_overlap_audit.json) 实测导出。

---

## 1. 上游权重与预处理校验

| 资产 | 相对路径 | SHA-256 / 关键元数据 |
| :--- | :--- | :--- |
| **N14 Congestion ControlNet** | `reproduction/test_eval/checkpoints/n14_cong_control/ldm_Cong_control_best_gen.pt` | `sha256: fd7e1d47d709a7f43fd1f66862e477b72b5aabd320e6109b5c243b7e404cbdad`, `C_feat=11`, `base_channels=128`, `drop_feat_ch=[]` |
| **N28 Congestion ControlNet** | `reproduction/test_eval/checkpoints/n28_cong_control/ldm_Cong_control_best_gen.pt` | `sha256: d10cf6772694f080a7fe58e7242e0936df756a2eb9907fbe12b4bb17f1a25261`, `C_feat=10`, `base_channels=128`, `drop_feat_ch=[6]` |

- **等价性**：[`ConditionerExtractor`](../../../src/timing/routing_context.py#L45-L83) 加载 `ema.cond` 权重（`fp32` 推理，`autocast` 关闭），保持上游权重冻结与零修改。

---

## 2. 空间物理栅格通道（`raw ∈ ℝ^{C×256×256}`）逐通道阶段溯源

原始 `input.npy` 为 `float32 [256, 256, 11]`（值域 `[0, 1]`）。依据 [`CONGESTION_DROP`](../../../src/timing/routing_context.py#L19) 与 [`zero_gr_egr` / `select_place_channels`](../../../src/timing/ablation_engine.py#L35-L49)：

| 原始通道组 | N14 索引 (11ch) | N28 索引 (10ch, 删 ch6) | 物理含义与特征内容 | 最早可获得阶段 | `cond_nogr_mask` / `place_only` 状态 |
| :--- | :---: | :---: | :--- | :--- | :--- |
| **物理布局 Demand / Geometry 通道** | `ch 0–6`（7ch） | `ch 0–5`（6ch；原 `ch 6` `macro_boundary_distance` 已由 `CONGESTION_DROP["n28"]=(6,)` 丢弃） | 含 `macro_region` (ch 0)、`RUDY` (ch 1)、`RUDY_pin` (ch 2)、`cell_density` (ch 5) 等纯布局宏/单元/线需求栅格 | **Placement**（布局阶段可读 `read_place_def` 构造） | **保留**（`raw[:, :7]` for N14，`raw[:, :6]` for N28） |
| **早期/全局布线 Supply / Overflow 通道** | `ch 7–10`（4ch） | 留存后的末 `4` ch（原始 `ch 7–10`） | `GR_util_H`, `GR_util_V`, `eGR_overflow_H`, `eGR_overflow_V`（全局布线利用率与溢出） | **Early / Global Routing**（需全局布线阶段） | **`zero_gr_egr` 置零后送入 CLDRoute 提取 `c64`，下游 `raw` 仅保留纯布局 7ch/6ch** |

- **重要确认**：`zero_gr_egr(raw_full)` 在进入 `ConditionerExtractor.extract(...)` **之前**将末 `4` 通道严格置零（[`ablation_engine.py#L202-L206`](../../../src/timing/ablation_engine.py#L202-L206)），确保 `c64` 特征提取过程也不接触真实 GR/eGR 通道。

---

## 3. 网表图特征、拓扑与物理残差阶段溯源

### 3.1 节点与边标量特征（[`dataset.py`](../../../src/timing/dataset.py#L16-L25)）

- **`NODE_FEATURES`（11 维）**：`(x, y, width, height, in_degree, out_degree, is_driver, is_sink, is_top_level, clock_name_hint, reset_name_hint)`
- **`ARC_FEATURES`（9 维）**：`(dx, dy, abs_dx, abs_dy, manhattan_um, euclidean_um, driver_fanout, log_fanout, net_hpwl_um)`
- **标签目标 `CHANNELS`（4 通道，单位 `ns`）**：`("early_rise", "late_rise", "early_fall", "late_fall")`，仅取 `label_mask == True` 的数值有效弧。

### 3.2 N14 vs N28 实测图阶段差异（[`split_overlap_audit.json`](split_overlap_audit.json) 实证）

| 协议 / 数据集 | 图特征与坐标来源（manifest & 代码实查） | 空间通道输入阶段 | 标签阶段 | 严禁越界声明的边界 |
| :--- | :--- | :--- | :--- | :--- |
| **N14 `256` / `5069` / `80/20` / 5 族 eval** | `unified_timing.py#L93` 调用 `load_cached_layout(..., "route", "route", ...)`；manifest 列示 `post_route_graph_shared_pin_positions` | `released_n14_placements_plus_GR_and_eGR`（全 11 通道，含 GR/eGR） | `post_route` SDF | **不可称为“纯布局（placement-only）”**；其严谨定位为**训练族严格隔离（Unseen-3 交集 = 0）的跨设计族泛化验证** |
| **N28 `753 DEF-Place` 3 折 LOFO (`cond_full`)** | 3 折 manifest 为 `placement_def_pin_positions`（来自纯布局 `DEF-place` 引脚坐标；18 张对比用 `post_route` 除外） | 10ch（含 GR/eGR） | `post_route` | 图坐标为纯布局，但空间包含 GR/eGR，应称为 **Placement Graph + GR-aware Spatial** |
| **N28 `753 DEF-Place` 3 折 LOFO (`cond_nogr_mask`)** | 同上，纯 `DEF-place` 引脚坐标（`0` post-route 引脚泄漏） | 仅前 6ch 纯布局，末 4ch GR/eGR 全置零 | `post_route` | 输入侧严格纯布局 + 屏蔽 GR/eGR；须披露 **CLDRoute N28 预训练曾见 `RISCY-a / RISCY-FPU-a / zero-riscy-a` 的拥塞图**（未见任何延时标签） |

### 3.3 衍生量拟合边界

- `max_fanout`、`geom_bounds`、`long_wire_um`（95% 分位）、`high_fanout`（95% 分位）、NNLS Elmore 权重 `elmore_W`（5 维基底 `[L, L², L·log1p(fo), L·ds_load, hpwl]`）及 `scale_res` 均严格只在 **`train` split 上由 [`fit_clamps_and_elmore`](../../../src/timing/unified_timing.py#L78-L214) 拟合**，验证与测试集零参与。
- `HeteroTopology` 仅由网表 `nodes.npz`（实例/端子命名与 `net_edges` 连通关系）重构，不引入任何标签或后阶段真值。
