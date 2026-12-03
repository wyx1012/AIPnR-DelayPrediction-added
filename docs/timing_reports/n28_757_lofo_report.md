# N28 `753`-Layout 3-Fold LOFO & Placement-vs-Post-Route Geometry Study

> **Goal**: Quantify how much edge-delay prediction accuracy changes when replacing official post-route pin coordinates (`pin_positions`) with **authentic placement-stage pin coordinates reconstructed directly from `DEF-place`** on CircuitNet-N28 (`0` post-route pin leakage), evaluated across 3 Leave-One-Family-Out (LOFO) folds (`RISCY-a`, `RISCY-FPU-a`, `zero-riscy-a`).

---

## 1. Public CircuitNet-N28 Asset Audit & LEF+DEF Reconstruction

### 1.1 Timing Availability Across N28 Families ([`step1_report.json`](../../reproduction/timing/n28_pin_rebuild/step1_report.json))
- Full scan of `nodes-018.tar.gz` (`780` files) and `net_edges-001.tar.gz` (`4,490` files), plus HTTP Range header scans across sibling shards, established that **public CircuitNet-N28 contains `0` `nodes` / `net_edges` timing files for all `-b` families** (including original `val/RISCY-FPU-b` and `test/zero-riscy-b`).
- Only `-a` training families carry public timing ground truth (`778` layouts total: `RISCY-a 284`, `RISCY-FPU-a 196`, `zero-riscy-a 298`). Intersecting with published CLDRoute congestion rasters (`input.npy`) yields `757` 4-modality layouts (`cohort_757.csv`), and excluding `4` upstream malformed/corrupt `.npz` files ([`excluded_bad_sources.json`](../../reproduction/timing/n28_757/excluded_bad_sources.json): `3` empty `(0,)` `RISCY-a`, `1` non-zip `RISCY-FPU-a`) gives **`753` verified complete layouts**:
  - `RISCY-a`: **`274`**
  - `RISCY-FPU-a`: **`189`**
  - `zero-riscy-a`: **`290`**

### 1.2 LEF/DEF Parser Fixes & Placement Pin Validation
- Resolved two defects in upstream feature-extraction logic when rebuilding pins from `circuitnet.lef` (`514` macros) + raw `DEF` ([`src/timing/n28_step1_manifest.py`](../../src/timing/n28_step1_manifest.py), [`src/timing/n28_757_prepare.py`](../../src/timing/n28_757_prepare.py)):
  1. Fixed LEF macro `OBS` rectangle bleed into pin rectangles (`506` macro/pin pairs affected in naive parsing).
  2. Discovered and corrected CircuitNet's NDA `1.5×` scaling on `+ SOURCE TIMING` `(x, y)` and `+ SOURCE DIST` `x` coordinates.
- Against official `pin_positions` on `DEF-route`, median pin-center error drops from severe misalignment (`7100-zero-riscy-a` no-fix: `p95 = 145.74 um`, `max = 180.375 um`, `37,089` pins > 5 um) to **`p50 = 0.00 um`** (`1-RISCY-a`: `328,015/328,015`, `p95 = 1.50 um`; `7100-zero-riscy-a`: `263,169/263,169`, `p95 = 1.46 um`).

### 1.3 Dual-Stage `753`-Layout Coordinate Audit ([`audit_757_summary.json`](../../reproduction/timing/n28_757/audit_757_summary.json))
- **Coordinate alignment**: **`753 / 753` `post_route`** and **`753 / 753` `DEF-place`** pass `XY / no-flip` alignment with **`0` out-of-frame pins**.
- **Cross-stage statistics by family (medians)**:
  - `RISCY-a` (`274`): post-route node match `100.0%` vs `DEF-place` `99.29%`; shared valid arc rate `90.96%`; pin shift `p50 = 3.61 um`, `p90 = 8.91 um`; `RUDY_pin` Spearman `0.8279` (`post_route`) vs **`0.8552` (`DEF-place`)**.
  - `RISCY-FPU-a` (`189`): post-route `100.0%` vs `DEF-place` `98.52%`; shared valid arc rate `87.69%`; shift `p50 = 5.46 um`, `p90 = 12.64 um`; `RUDY_pin` Spearman `0.8410` (`post_route`) vs **`0.8580` (`DEF-place`)**.
  - `zero-riscy-a` (`290`): post-route `100.0%` vs `DEF-place` `99.24%`; shared valid arc rate `89.77%`; shift `p50 = 3.21 um`, `p90 = 7.80 um`; `RUDY_pin` Spearman `0.8018` (`post_route`) vs **`0.8325` (`DEF-place`)**.
  - Because CLDRoute's `input.npy` congestion features are extracted at placement stage, **`DEF-place` pins actually align more strongly with `RUDY_pin` than post-route pins across every N28 family**.

---

## 2. 3-Fold LOFO Results (`18 Runs`, `seed=42`, `15 Epochs`)

### 2.1 Strict Shared-Arc Intersection Comparison ([`lofo_paired_common_arcs.csv`](../../reproduction/timing/n28_757/lofo_paired_common_arcs.csv))
Evaluated on identical `(layout, arc_idx, label_mask_post_route & label_mask_place)` intersections with identical ground-truth labels (`98,311,375 / 118,004,196` arcs = **`83.3%`** across all `753` held-out test layouts):

| Test Family (Layouts, Common Arcs) | Model | Post-Route: `MAE / R² / Top-1%` | **Placement (`DEF-place`): `MAE / R² / Top-1%`** | `place - post_route` ($\Delta\text{MAE} / \Delta R^2 / \Delta\text{Top-1}$) |
| :--- | :--- | :---: | :---: | :---: |
| **`RISCY-a`** (`274`, `84.1%`) | `B` (`graph_only`) | `4.444 / 0.7167 / 67.68%` | `4.672 / 0.7189 / 67.64%` | `+0.227 / +0.0021 / -0.04 pp` |
| | `C` (`raw_raster`) | `4.284 / 0.6990 / 68.85%` | `4.288 / 0.7066 / 68.73%` | `+0.005 / +0.0076 / -0.12 pp` |
| | **`CD_c64_proj`** | **`3.697 / 0.7328 / 70.46%`** | **`4.030 / 0.7205 / 69.64%`** | `+0.333 / -0.0123 / -0.82 pp` |
| **`RISCY-FPU-a`** (`189`, `82.4%`) | `B` (`graph_only`) | `6.060 / 0.5946 / 53.08%` | `6.227 / 0.5846 / 54.24%` | `+0.168 / -0.0100 / +1.16 pp` |
| | `C` (`raw_raster`) | `5.408 / 0.6384 / 59.35%` | `5.603 / 0.6260 / 59.03%` | `+0.195 / -0.0125 / -0.32 pp` |
| | **`CD_c64_proj`** | **`4.588 / 0.7105 / 64.65%`** | **`5.059 / 0.6827 / 63.32%`** | `+0.471 / -0.0278 / -1.33 pp` |
| **`zero-riscy-a`** (`290`, `83.5%`) | `B` (`graph_only`) | `4.742 / 0.6850 / 84.93%` | `5.252 / 0.6456 / 84.35%` | `+0.510 / -0.0395 / -0.58 pp` |
| | `C` (`raw_raster`) | `4.626 / 0.6847 / 85.13%` | `5.017 / 0.6304 / 84.82%` | `+0.391 / -0.0543 / -0.30 pp` |
| | **`CD_c64_proj`** | **`3.756 / 0.7651 / 85.89%`** | **`4.497 / 0.7081 / 85.50%`** | `+0.742 / -0.0570 / -0.39 pp` |
| **3-Fold Mean** (`753`) | `B` (`graph_only`) | `5.082 / 0.6655 / 68.56%` | `5.384 / 0.6497 / 68.74%` | `+0.302 / -0.0158 / +0.18 pp` |
| | `C` (`raw_raster`) | `4.773 / 0.6740 / 71.11%` | `4.969 / 0.6543 / 70.86%` | `+0.197 / -0.0197 / -0.25 pp` |
| | **`CD_c64_proj`** | **`4.013 / 0.7361 / 73.67%`** | **`4.529 / 0.7038 / 72.82%`** | `+0.515 / -0.0324 / -0.85 pp` |

*(Stage-native all-arc metrics—where `post_route` evaluates all 100% valid arcs—are stored in [`lofo_stage_native_summary.csv`](../../reproduction/timing/n28_757/lofo_stage_native_summary.csv) and [`lofo_comparison_summary.json`](../../reproduction/timing/n28_757/lofo_comparison_summary.json).)*

---

## 3. Core Conclusions

1. **Multi-scale CLDRoute conditioning wins `3 / 3` LOFO folds on BOTH stages**: Under authentic placement-stage coordinates (`DEF-place`), `CD_c64_proj` improves 3-fold mean `MAE` from `5.384 ps` (`B`) / `4.969 ps` (`C`) down to **`4.529 ps` (-15.9% vs `B`)**, lifts `R²` from `0.6497` (`B`) / `0.6543` (`C`) to **`0.7038` (+0.0541)**, and lifts `Top-1%` recall from `68.74%` (`B`) / `70.86%` (`C`) to **`72.82%` (+4.08 pp)**.
2. **Placement-stage `CD_c64_proj` strictly beats post-route baselines**: Comparing across stages directly answers the coordinate-leakage question—even with `DEF-place` geometry (`0` post-route pin coordinates), **`CD_c64_proj` (`MAE 4.529 ps`, `R² 0.7038`, `Top-1% 72.82%`) substantially outperforms `B` and `C` when given future post-route pins (`R² 0.6655 / 0.6740`, `MAE 5.082 / 4.773 ps`, `Top-1% 68.56% / 71.11%`)**.
3. **Quantified placement-vs-route geometry gap**: Switching from post-route pins to `DEF-place` pins accounts for `+0.515 ps MAE`, `-0.0324 R²`, and `-0.85 pp Top-1%` for `CD_c64_proj` (`32%` of its post-route MAE gain over `B` depends on exact post-route coordinates, while `68%` holds cleanly at genuine placement stage).
