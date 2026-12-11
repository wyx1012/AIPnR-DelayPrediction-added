# Step 1 · 模型选择、样本交集与调参透明度记录（`model_selection_log.md`）

> **审计目的**：根据审核清单 P0-1 / P0-3，完整透明地记录从 `Unified-V1` 到 `Unified-V2 Full-5069` 的真实样本交集、开发暴露历史、以及尚未完成的独立消融边界，确保论文与答辩不存在“隐蔽用测试集调参却宣称零触碰”的风险。

---

## 1. 仓库实际数据与划分交集审计结果（来自 [`split_overlap_audit.json`](split_overlap_audit.json)）

| 检查项 | 实测数值 | 结论与审计意义 |
| :--- | :---: | :--- |
| **`cl_n14_train` vs `n14_eval_unseen3` (`nvdla-s/l, openc910-1`)** | **`0` 样本 / `0` 设计族重合** | CLDRoute 预训练（10,368 张，`RISCY/RISCY-FPU/zero-riscy`）完全未见过未见 3 族。 |
| **`n14_5069_train` vs `n14_eval_unseen3` & `Vortex_eval`** | **`0` 样本 / `0` 样本重合** | `5,069` 与 `256` 训练集全部严格局限在 `RISCY / RISCY-FPU / zero-riscy` 三家族，`n14_256_train ⊂ n14_5069_train` 为真；`Vortex-s (48) / Vortex-l (31)` 与 `cl_n14_val (170)` 重叠 `79` 张同源验证族（故文中已明确标 `Vortex` 为 Val、`nvdla/openc910` 为 Unseen Test）。 |
| **`n14_5069_train` 与 `5,080` 目录名差额** | **`5,080 - 11 = 5,069`** | `phase3_full5080_report.md` 与 SHA-256 核实：`CD_c64_proj` 与 `Unified-V2 Full-5069` 实则共享同一 `train_verified_manifest.csv`（`5,069` 张，因 `11` 个 `RISCY` 样本上游 NPZ 成员损坏已剔除）；`topo_cache_n14` 为 `5,256`（即 `5,069 train + 184 eval + 3` 复用冗余），`cond_cache_n14 = 5,276`（覆盖 train + eval + val_8020）。 |
| **`n14_8020` (`311 / 41 / 88`)** | **`train∩test = 0`, `val∩test = 0`** | 随机同分布划分无泄漏。 |
| **`cl_n28_train` (7,872) vs `n28_753_usable` (753)** | **ID 交集 = `753`；族交集 = `{RISCY-a, RISCY-FPU-a, zero-riscy-a}`** | 证实 S3 披露：N28 753 张图在 CLDRoute 拥塞预训练时全部作为拥塞无延时标签训练样本出现过，而 3 折 LOFO 下游严格隔绝了目标族的延时监督；未来需通过 **P0-4（N28 剔除目标折重训 CLDRoute）** 彻底消除预训练域暴露。 |

---

## 2. 开发过程与模型选择日志（如实披露）

1. **开发演化节点 1（`Unified-V1 → Unified-V2 256`）**：
   - 在 `n14_8020` 与 `n28` 上观察到 V1 点回归 `MAE` 落后 `TimingGCN`（`5.248 vs 4.396 ps`），结合代码分析定位到 `compound_quantile_loss` 耦合梯度与缺少 `log1p_sum` 聚合 + 全局上下文；据此在架构上设计了 `HybridHeteroDAGBackbone`、`Virtual Global Node` 与 `detach()` 双头隔离，并在 `gpu03` GPU 1 通过 autograd 单测（`0.0` 梯度回流）。
2. **开发演化节点 2（`V2 256 → --vnode-gate` 的发现与开发集暴露披露）**：
   - **重要如实记录**：在 `s42_v2_cond_gen (256)` 评估过程中，观测到未门控的 `Virtual Global Node` 导致未见测试集 `nvdla-small` 出现 **`all_zero MAE = 6.027 ps`** 漂移（`nvdla-large AZ = 2.404 ps`）。
   - 该错误信号直接引导开发团队在 V2 代码中加入 **`--vnode-gate` 按引脚门控机制**，并在随后的 `Full-5069` 与 `80/20` 运行中配套调整了 `--w-tail 2.0 --smooth-beta 0.25 --epochs 12`。
   - **审稿严谨性要求**：因为 `nvdla-small` 的观测参与了门控结构的设计决策，严格来说 `nvdla-small` 属于“训练未见但参与了架构迭代（dev-exposed）”；必须在论文中**透明说明此设计发现链路**，并通过补充 `V2-256 + --vnode-gate`（固定相同超参 `w_tail=1.0, smooth_beta=0.5`）的 3 种子独立消融与 N28 多折验证，将架构收益、门控作用与训练量彻底解耦。
3. **当前单种子项汇总**：
   - `80/20` V2 (`seed 42`)、`N14 256` V2 (`seed 42`)、`N14 Full-5069` V2 (`seed 42`) 目前为单随机种子结果（`N28` 具备 3 个独立 LOFO 折，`V1-256`、`CD_c64_proj` 具备 `42/43/44` 3 种子）。下一步 **P1-3** 将补齐 `43 / 44` 种子 `mean ± std`。
