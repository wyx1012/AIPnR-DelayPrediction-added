# Step 3 P1-4 全量 Topology-Based Endpoint Timing Estimation & Paired Bootstrap 报告

- **任务来源**：[`difftiming_evidence_audit_and_roadmap.md`](difftiming_evidence_audit_and_roadmap.md) — **P1-4**（解除 `rows[:10]` 截断，覆盖全部测试集版图 + `K in {1%, 2%, 5%, 10%}` 端点排序 Regret 曲线）与 **P1-3**（2000 次版图级 Paired Bootstrap 95% 置信区间）。
- **执行脚本**：`src/timing/run_step3_p1_4_full_closure.py` + 8 核增量收口脚本 `src/timing/run_p1_4_fast_incremental.py`（于 `gpu04` + `gpu03` 完成全量基线导出、`6,736` 行全量端点闭合 + `167` 行 Bootstrap）。
- **本地产物**：
  - [`p1_4_full_closure_summary.csv`](../../reproduction/timing/phase5_unified/step3_p1_4_full_closure/p1_4_full_closure_summary.csv)（`214` 条汇总记录，含 `Full-5069` 5 家族/`MACRO_ALL5`/`MACRO_UNSEEN3` 及 `N14 80/20` 全部 `9/9` 模型，均覆盖 `cell_proxy=1` 14nm FO4 与 `cell_proxy=0` 纯线延时）
  - [`p1_4_regret_curve_summary.csv`](../../reproduction/timing/phase5_unified/step3_p1_4_full_closure/p1_4_regret_curve_summary.csv)（`632` 条 Regret 曲线记录，`K ∈ {1%, 5%, 10%, 20%}`）
  - [`p1_3_paired_bootstrap_summary.csv`](../../reproduction/timing/phase5_unified/step3_p1_3_bootstrap/p1_3_paired_bootstrap_summary.csv)（`167` 条 2000 次配对 Bootstrap 95% CI 与 `wins/N` 统计）
  - 另见 [`step3_p1_3_8020_and_bootstrap_report.md`](step3_p1_3_8020_and_bootstrap_report.md)（`N14 80/20` 3 种子完整报表与全量 Bootstrap 解析）。

---

## 一、 全量测试集覆盖范围（无截断 `184` 张 Full-5069 + `88` 张 `80/20` 版图）

- **Full-5069 全量测试集（共 `184` 张版图，均跑齐 `14` 个模型：`8` 外部基线组 + `Unified-V2` 3 种子 × `{cond_full, cond_gen}`）**：
  - 同分布测试（`79` 张）：`Vortex-small`（48 张）、`Vortex-large`（31 张）
  - 严格未见大设计族 `Unseen-3`（`105` 张）：`nvdla-small`（35 张）、`nvdla-large`（24 张）、`openc910-1`（46 张）
- **`N14 80/20`（`test_8020`，`88` 张）**：✅ **全部 `9/9` 组（`Unified-V2` × `3` seeds `42/43/44` × `{none, cond_full, cond_gen}`，共计 `1,584` 条闭合明细）已全部闭合完成**（连同 `Full-5069` 的 `5,152` 条明细，合计 **`6,736` 条**）。

---

## 二、 核心发现 1：`Unified-V2` 与三大外部基线在全量 §8.1 端点时序闭合（`cell_proxy=1`, 14nm FO4）

### 2.1 `MACRO_ALL5`（5 族宏平均，`184` 张）与 `MACRO_UNSEEN3`（未见 3 族，`105` 张）

| 模型与配置 | 范围 | 端点 `arr_MAE` (ps ↓) | 端点 `R²` (↑) | Spearman `ρ` (↑) | `WNS` 误差 (ps ↓) | `TNS` 相对误差 (↓) | 违例 `F1` (↑) | 关键弧 `Jaccard` (↑) | Top-5% Regret (ps ↓) | Top-5% 召回 (↑) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `CircuitNet2GNN (none)` | ALL5 | 22.0 | 0.820 | 0.980 | 403.4 | 0.694 | 0.515 | 0.452 | 40.8 | 67.7% |
| `CircuitNet2GNN (+cond_full)` | ALL5 | 22.2 | 0.823 | 0.983 | 431.7 | 0.748 | 0.475 | 0.462 | 33.5 | 70.0% |
| `CircuitNet2GNN (+cond_gen)` | ALL5 | 21.5 | 0.838 | 0.984 | 427.5 | 0.737 | 0.482 | 0.479 | 29.5 | 71.6% |
| `PreRoutGNN (none)` | ALL5 | 22.8 | 0.812 | 0.981 | 427.8 | 0.744 | 0.489 | 0.451 | 40.8 | 67.7% |
| `PreRoutGNN (+cond_full)` | ALL5 | 20.0 | 0.849 | 0.985 | 390.3 | 0.696 | 0.563 | 0.488 | 31.1 | 71.7% |
| `TimingGCN (none)` | ALL5 | 22.1 | 0.815 | 0.981 | 412.8 | 0.725 | 0.522 | 0.451 | 39.9 | 67.8% |
| `TimingGCN (+cond_full)` | ALL5 | 19.7 | 0.859 | 0.986 | 388.7 | 0.677 | 0.575 | **0.505** | **26.7** | **73.8%** |
| `TimingGCN (+cond_gen)` | ALL5 | 19.0 | 0.865 | **0.987** | 390.1 | 0.669 | 0.585 | **0.505** | 27.5 | 73.7% |
| `Unified-V2 (+cond_full, 3-seed)` | ALL5 | 18.3±0.5 | 0.867±0.006 | 0.985±0.001 | 366.5±4.3 | 0.606±0.010 | 0.611±0.006 | 0.495±0.007 | 30.1±1.0 | 72.5±0.5% |
| **`Unified-V2 (+cond_gen, 3-seed)`** | ALL5 | **18.1±0.1** | **0.873±0.001** | 0.984±0.000 | **360.3±9.4** | **0.578±0.014** | **0.621±0.007** | 0.501±0.003 | 29.3±0.7 | 73.0±0.3% |
| `CircuitNet2GNN (none)` | UNSEEN3 | 31.3 | 0.791 | 0.978 | 481.7 | 0.842 | 0.377 | 0.429 | 53.9 | 64.4% |
| `CircuitNet2GNN (+cond_gen)` | UNSEEN3 | 30.7 | 0.814 | 0.983 | 492.5 | 0.886 | 0.330 | 0.478 | 36.8 | 70.6% |
| `PreRoutGNN (none)` | UNSEEN3 | 33.1 | 0.772 | 0.980 | 506.4 | 0.865 | 0.337 | 0.429 | 55.5 | 64.0% |
| `PreRoutGNN (+cond_full)` | UNSEEN3 | 28.5 | 0.833 | 0.984 | 449.0 | 0.781 | 0.456 | 0.484 | 39.7 | 70.1% |
| `TimingGCN (none)` | UNSEEN3 | 31.8 | 0.783 | 0.979 | 481.9 | 0.806 | 0.399 | 0.435 | 53.9 | 64.7% |
| `TimingGCN (+cond_full)` | UNSEEN3 | 28.2 | 0.839 | **0.986** | 438.3 | 0.755 | 0.467 | 0.495 | **35.9** | **71.5%** |
| `TimingGCN (+cond_gen)` | UNSEEN3 | 27.1 | 0.848 | **0.986** | 443.5 | 0.766 | 0.478 | **0.496** | 36.6 | **71.5%** |
| `Unified-V2 (+cond_full, 3-seed)` | UNSEEN3 | 25.9±0.7 | 0.855±0.006 | 0.984±0.001 | 419.3±4.9 | 0.703±0.009 | 0.518±0.006 | 0.485±0.006 | 39.3±1.4 | 70.3±0.5% |
| **`Unified-V2 (+cond_gen, 3-seed)`** | UNSEEN3 | **25.5±0.1** | **0.859±0.001** | 0.984±0.000 | **409.2±16.2** | **0.671±0.016** | **0.531±0.011** | 0.488±0.003 | 38.8±0.9 | 70.4±0.3% |

### 2.2 逐设计族亮点（硬跨域 `nvdla-large` 与 `openc910-1`，`cell_proxy=1`）
- **`nvdla-large`（24 张未见超大核）**：`Unified-V2 (+cond_gen)` 达到 `arr_MAE = 30.5±0.6 ps / R² = 0.819±0.006 / WNS_err = 736.1 ps / TNS_rel = 0.681 / viol_F1 = 0.489`（外部基线无上下文仅 `arr_MAE = 37.8–37.9 ps / R² = 0.732–0.736 / viol_F1 = 0.360–0.385`；即使最优外挂 `TimingGCN +cond_gen` 也为 `32.0 ps / R² 0.804 / viol_F1 0.427`）。
- **`openc910-1`（46 张未见乱序 RISC-V）**：`Unified-V2 (+cond_gen)` 达到 `arr_MAE = 30.4±0.8 ps / R² = 0.815±0.008 / WNS_err = 351.7 ps / viol_F1 = 0.342`（外部基线 `none` 仅 `arr_MAE = 38.2–41.0 ps / R² = 0.677–0.709 / viol_F1 = 0.092–0.156`！空间上下文使违例检出 `F1` 提升超过 `2×–3.7×`）。
- **`cell_proxy=0`（纯线延时，剥离 14nm FO4 单元代理）**：结论完全一致且空间增益幅值更大。`MACRO_UNSEEN3` 下三大基线 `none` 的 `viol_F1` 仅为 `0.180–0.259`、`Top-5% Regret = 66.2–68.3 ps`；接入扩散上下文后 `TimingGCN +cond_gen` 跃升至 `viol_F1 = 0.338 / Regret = 41.4 ps`，`Unified-V2 +cond_gen` 进一步达到 **`arr_MAE = 25.56±0.12 ps / R² = 0.790±0.001 / viol_F1 = 0.404±0.013`**。

### 2.3 诚实拆解结构互补性（`Top-K%` 端点排序 vs 绝对到达误差与违例边界）
- 在 `Unseen-3` Top-K 端点排序曲线（`K = 1%, 2%, 5%, 10%`）上：
  - `TimingGCN (none)`: `K=1% 49.2% (81.0ps) → K=5% 64.7% (53.9ps) → K=10% 71.7% (39.0ps)`
  - `TimingGCN (+cond_gen)`: **`K=1% 58.9% (53.0ps) → K=5% 71.5% (36.6ps) → K=10% 78.3% (23.7ps)`**
  - `Unified-V2 (+cond_gen, s44)`: `K=1% 55.7% (60.2ps) → K=5% 70.9% (37.6ps) → K=10% 78.3% (23.7ps)`
- **关键解释**：`TimingGCN +cond` 在极顶 `Top-1%/2%` 相对排序和 `crit_arc_jaccard`（`0.496 vs 0.488`）上略领先 1–3 个百分点；而 **`Unified-V2 +cond` 在绝对端点到达误差（`arr_MAE` 优 `1.6 ps`）、`WNS/TNS` 绝对定标和关键 `viol_F1`（`0.531 vs 0.478`, `+5.3 pp`）上大幅胜出**，体现“去耦合分位数校准 + 零延时抑制”对 Slack 绝对判别边界的决定性贡献。

---

## 三、 核心发现 2：2000 次配对 Bootstrap 95% 置信区间（`N=184` & `N=88`）

### 3.1 `Full-5069` 跨架构边级与 §8.1 端级联合显著性（全 184 张测试版图，seed 42）

| 对比组合 | 指标 | Baseline (`a`) | +Context (`b`) | 配对均值差 `Δ(b−a)` [95% CI] | 胜出版图数 | `p_boot` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `CircuitNet2GNN: +cond_full vs none` | 边 `MAE (ps)` | 7.639 | 6.896 | **-0.743 [-0.828, -0.658]** | **184 / 184** | `<0.0005` |
| `CircuitNet2GNN: +cond_full vs none` | 边 `Top-1% (%)` | 25.849 | 37.322 | **+11.473 [+9.997, +13.016]** | **172 / 184** | `<0.0005` |
| `CircuitNet2GNN: +cond_gen vs none` | 边 `MAE (ps)` | 7.639 | 7.028 | **-0.611 [-0.692, -0.525]** | **182 / 184** | `<0.0005` |
| `PreRoutGNN: +cond_full vs none` | 边 `MAE (ps)` | 6.483 | 5.656 | **-0.827 [-0.991, -0.659]** | **155 / 184** | `<0.0005` |
| `PreRoutGNN: +cond_full vs none` | 边 `Top-1% (%)` | 36.040 | 49.665 | **+13.624 [+11.765, +15.461]** | **163 / 184** | `<0.0005` |
| `TimingGCN: +cond_full vs none` | 边 `MAE (ps)` | 6.320 | 5.427 | **-0.893 [-1.022, -0.762]** | **170 / 184** | `<0.0005` |
| `TimingGCN: +cond_gen vs none` | 边 `MAE (ps)` | 6.320 | 5.249 | **-1.071 [-1.230, -0.904]** | **174 / 184** | `<0.0005` |
| `TimingGCN: +cond_gen vs none` | 边 `Top-1% (%)` | 39.165 | 50.307 | **+11.142 [+9.475, +12.820]** | **166 / 184** | `<0.0005` |
| `TimingGCN: +cond_gen vs none` | §8.1 `arr_MAE (ps)` | 21.626 | 18.381 | **-3.245 [-3.827, -2.657]** | **152 / 184** | `<0.0005` |
| `TimingGCN: +cond_gen vs none` | §8.1 `viol_F1` | 0.510 | 0.582 | **+0.073 [+0.059, +0.086]** | **150 / 184** | `<0.0005` |
| `TimingGCN: +cond_gen vs none` | §8.1 `T5_regret (ps)` | 38.102 | 25.232 | **-12.870 [-14.940, -10.797]** | **178 / 184** | `<0.0005` |
| `PreRoutGNN: +cond_full vs none` | §8.1 `arr_MAE (ps)` | 22.276 | 19.354 | **-2.922 [-3.334, -2.499]** | **156 / 184** | `<0.0005` |
| `PreRoutGNN: +cond_full vs none` | §8.1 `viol_F1` | 0.478 | 0.558 | **+0.080 [+0.067, +0.095]** | **149 / 184** | `<0.0005` |

> 注：`CircuitNet2GNN` 是唯一特例——尽管其边 `MAE` 以 `182–184 / 184` 全胜且 §8.1 `Top-5% Regret` 显著下降 `7.46–10.77 ps`（`p < 0.0005`），但在 `nvdla-small` 的全局偏置推高了部分 `viol_F1` 假阳性（导致全池 `viol_F1 Δ = -0.025 ~ -0.033`），而 `PreRoutGNN`、`TimingGCN` 与 `Unified-V2` 均在 `arr_MAE / arr_R² / viol_F1 / Jaccard / Regret` 全面同步大涨。

### 3.2 `N14 80/20` (`Unified-V2` 3-seed 全 `9/9`, `N=88` 张) 端点 §8.1 闭合与边级 Bootstrap
- **§8.1 端级 3 种子均值 ± 标准差（`cell_proxy=1` 14nm FO4，`88` 张 `test_8020` 全 8 族混合）**：
  - **`none` (3-seed)**：`arr_MAE = 9.93 ± 0.09 ps` / `arr_R² = 0.9466 ± 0.0010` / `WNS_err = 143.4 ± 3.2 ps` / `TNS_rel = 0.225 ± 0.009` / `Viol F1 = 0.830 ± 0.001` / `Crit-Arc Jaccard = 0.594 ± 0.005` / `Top-5% Recall = 77.82%`（Regret `13.9 ps`）
  - **`cond_full` (3-seed)**：**`arr_MAE = 9.07 ± 0.04 ps`** / **`arr_R² = 0.9545 ± 0.0003`** / `WNS_err = 143.3 ± 2.5 ps` / **`TNS_rel = 0.198 ± 0.010`** / **`Viol F1 = 0.848 ± 0.003`** / **`Crit-Arc Jaccard = 0.608 ± 0.003`** / **`Top-5% Recall = 79.26%`**（Regret `11.8 ps`）
  - **`cond_gen` (3-seed)**：`arr_MAE = 9.13 ± 0.24 ps` / `arr_R² = 0.9541 ± 0.0015` / `WNS_err = 144.2 ± 2.5 ps` / `TNS_rel = 0.207 ± 0.025` / **`Viol F1 = 0.848 ± 0.001`** / **`Crit-Arc Jaccard = 0.608 ± 0.003`** / `Top-5% Recall = 79.13%`（Regret `11.9 ps`）
  - *(在 `cell_proxy=0` 纯线延时口径下趋势完全一致：`Viol F1` 由 `0.766 ± 0.003` 提升至 `0.787 ± 0.004 / 0.787 ± 0.001`，`arr_MAE` 由 `9.93` 降至 `9.06 / 9.12 ps`，`Top-5% Recall` 由 `72.27%` 提至 `73.82% / 73.74%`。)*
- **边级 2000 次配对 Bootstrap（全 3 种子 `42/43/44` 均显著，明细见 [`step3_p1_3_8020_and_bootstrap_report.md`](step3_p1_3_8020_and_bootstrap_report.md)）**：
  - **`+cond_full vs none`**：3 个种子 MAE 分别降 `-0.132 / -0.244 / -0.226 ps`（胜出 **`70/88`、`86/88`、`86/88`**, 均 `p < 0.0005`），Top-1% 提升 `+1.38 / +1.83 / +1.67 pp`（均 `p < 0.0005`）。
  - **`+cond_gen vs none`**：3 个种子 MAE 分别降 `-0.136 / -0.183 / -0.247 ps`（胜出 **`74/88`、`77/88`、`86/88`**, 均 `p < 0.0005`），Top-1% 提升 `+1.58 / +1.21 / +1.91 pp`（均 `p < 0.0005`）。
  - **`+cond_gen vs +cond_full`**：两者几乎打平（`s42` 持平、`s43` `cond_full` 略优、`s44` `cond_gen` MAE 小优 `-0.021 ps`），再次印证论文核心定位：**默认同分布/点回归首选无 DDIM 的 `DiffTiming-Fast (+cond_full)`，强稳态与跨域泛化看 `+cond_gen`**。
