# CLDRoute Phase 3 bounded preflight

**2026-12-02 · gpu03 · Scheme 1 · CLDRoute `383281f9f7eca0f037d511a24749dca6cdd74837`**

## 1. Held-out archive and local data

Both SSH hops succeeded. Windows reached `mu01` on port 6801, and `mu01` reached `gpu03`. The only full dataset transfer was CircuitNet N14 `timing_features/nvdla-small.tar.gz`. The HF mirror delivered **6,620,066,306 bytes (6.165 GiB)**. The assembled archive matched pinned LFS SHA-256 `e12367f2a4da87f1b561130e8e358343dab297f9762af646096d79a0dca6b0da` and decompressed to the end. [CircuitNet timing release](https://hf-mirror.com/datasets/CircuitNet/CircuitNet/tree/df74f33e302f927bf0548dc0d7936ca43b634f2a/CircuitNet-N14/timing_features) · [CLDRoute raster release](https://hf-mirror.com/datasets/kiranthorat/CLDRoute-dataset/tree/baf74afb63b8a0e82d378bf859be6ddab0bac596)

| Archive component | NPZ files | `fi_ap` | `fi_ar` | Complete with shared pins |
| --- | ---: | ---: | ---: | ---: |
| `pin_positions/` | 78 | 39 | 39 | — |
| `place/nodes` and `place/net_edges`, each | 96 | 48 | 48 | 78 |
| `cts/nodes` and `cts/net_edges`, each | 95 | 48 | 47 | 77 |
| `route/nodes` and `route/net_edges`, each | 94 | 46 | 48 | 77 |

The archive has **659 members**, including 11 directories and 648 files. Its 96 distinct IDs exactly match the 96 `nvdla-small` test split rows. **76 layouts** have all three stages and shared pins. The other 20 include 18 without shared pins and two with pins but missing a CTS or route graph. Both small-family archives group files in tar order by `pin_positions`, then `route`, `cts`, and `place`, with `nodes` before `net_edges` within each stage. Vortex-small has 96 all-stage complete layouts. [Phase 2 audit](phase2_n14_verify_report.md)

| Overlap among the 76 all-stage complete NVDLA layouts | Congestion input | Congestion label | DRC input | DRC label | Both inputs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Local `test_eval` | 58 | 58 | 65 | 65 | 51 |
| Pinned HF release index | 64 | 70 | 73 | 68 | 61 |

Restricting completeness to placement, route and shared pins gives 77 layouts, of which 59 have local congestion inputs and 65 have congestion inputs in the pinned HF index. The manifest joins exact IDs and records original split rows, every member path, local assets and release hashes. Timing evaluation uses the congestion input and the SDF delay vectors.

### Pin orientation and macro voids

All **75** local NVDLA-small congestion inputs are float32 `[256,256,11]` and match their release SHA-256. Raw ch 0 varies in **69** and ch 6 varies in **75**. The nonconstant ch 0 planes are positive at 65,434 or 65,535 pixels. Thresholding at **0.5** identifies 21,449–28,323 macro pixels. Across all 75 rasters, positive ch 6 support exactly equals the pixels where raw ch 0 is zero.

The three NVDLA test pilots are the 200 MHz, `mp_1_fpu_55_fpa_1.0_p_4` filler pair and the 500 MHz, `mp_1_fpu_55_fpa_1.0_p_1_fi_ar` layout. Selection favored release-matched local rasters with the largest raw zero regions among nonconstant masks and included a filler pair. I binned unique route-graph pin centers in the observed physical pin frame, tested all eight transpose/flip combinations and ranked by mean Spearman correlation with pin RUDY and cell density. The six pilots all selected **X on axis 0, Y on axis 1, no flips**, with zero route pin centers outside or clipped in their inferred frames. Vortex's best mean Spearman was .493–.604 versus .219–.388 for its runners-up.

| NVDLA pilot | Observed max X/Y (µm) | Best / runner-up mean ρ | Pin RUDY / cell density ρ | Macro mask / boundary distance ρ |
| --- | --- | --- | --- | --- |
| 200 MHz `p_4_fi_ap` | 1,205.66 / 1,205.14 | .636 / .234 | .785 / .486 | −.495 / .023 |
| 200 MHz `p_4_fi_ar` | 1,205.66 / 1,205.14 | .636 / .234 | .785 / .486 | −.495 / .023 |
| 500 MHz `p_1_fi_ar` | 1,207.30 / 1,206.86 | .645 / .228 | .785 / .504 | −.495 / −.005 |

Mean pins per pixel are **1.86–1.98 inside** the thresholded mask, **0.12–0.18** after two pixels of erosion, **15.82–16.02** in the three-pixel exterior ring, and **24.02–24.26 outside** overall. Only 0.35–0.51% of eroded interior pixels contain a route pin. Outside, pin count correlates with pin RUDY at .808–.825 and cell density at .758–.778. In the exterior ring those correlations are .770–.777 and .718–.739. Ch 6 has Spearman ≈−.074 against a Euclidean distance transform of the thresholded exterior. The evidence supports macro voids and the selected orientation. The crop/resize frame and ch 6 distance definition still need matched source geometry. Three five-panel PNGs show the macro contour over pins and the four raster channels.

## 2. Graph pairing, delay values and stage provenance

`nodes` is one-dimensional Unicode (`<U185` on Vortex, `<U141` on NVDLA). Edges are float64 `[E,6]`. The first two columns index driver and sink. The last four give early rise, late rise, early fall and late fall in ns. All 18 inspected graphs had zero duplicate normalized nodes, duplicate directed pairs, invalid indices, self-loops, negative delays, NaNs or infinities. NVDLA graphs span 1,028,176–1,056,066 nodes and 743,991–760,794 arcs. Across its route graphs the minima are 0 ns and the four maxima are .44247/.46983/.44610/.47370 ns. [CircuitNet timing format](https://circuitnet.github.io/feature/timing%20features.html)

| Layout | Place arcs | Route arcs | Shared | Place only | Route only | Place pins / arcs with missing coordinates |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Vortex 200 MHz `fi_ar` | 302,904 | 304,945 | 276,387 | 26,517 | 28,558 | 622 / 874 |
| Vortex 200 MHz `fi_ap` | 302,904 | 304,945 | 276,387 | 26,517 | 28,558 | 622 / 874 |
| Vortex 500 MHz `fi_ar` | 294,300 | 296,607 | 260,703 | 33,597 | 35,904 | 1,650 / 6,514 |
| NVDLA 200 MHz `fi_ap` | 747,472 | 760,794 | 702,111 | 45,361 | 58,683 | 404 / 611 |
| NVDLA 200 MHz `fi_ar` | 747,472 | 760,794 | 702,111 | 45,361 | 58,683 | 404 / 611 |
| NVDLA 500 MHz `fi_ar` | 743,991 | 755,415 | 691,604 | 52,387 | 63,811 | 1,271 / 5,742 |

CTS and route share their entire directed-pair sets on all six pilots. Place → CTS gives the same overlap counts as place → route. Every CTS and route node has a shared-table position. In these six layouts, all missing-position placement arcs are already place-only. A synthetic case exercised a matched arc with a missing coordinate and confirmed it receives a false label mask.

NVDLA all-zero arc rates are **2.052–2.064%** at place, **2.121–2.149%** at CTS, and **5.014–5.234%** at route. Its four route scalar-zero rates are **5.181–5.402%**, **5.089–5.310%**, **5.145–5.363%** and **5.053–5.272%**. Vortex route all-zero rates are **4.287–4.329%**. Source SDF timescales, PVT metadata and zero semantics remain unverified for these layouts. The primary run retains finite zeros.

### Shared pin positions and the inference boundary

The shared `pin_positions.npz` holds one scalar object array with a dictionary from pin name to eight coordinates. NVDLA dictionaries contain 2.176–4.319 million entries and 216 reversed physical boxes each. The loader sorts each box's physical corners and preserves its center. All last-four GCell values are zero on all six pilots. The pinned public extractor reads route DEF and LEF geometry and computes GCell indices from parsed `GCELLGRID` coordinates. Its demo points the two DEF arguments to a detailed-route example. The archive supplies a single pin table per layout. Complete CTS/route coverage and missing placement pins are consistent with later-stage geometry. The exact source stage and cause of the zero GCell values remain unverified. [Pinned extractor](https://github.com/circuitnet/CircuitNet/blob/41ade1d7e913a418b4495b6b13630b26b0ff7279/feature_extraction/src/read.py#L554-L712) · [Pinned demo arguments](https://github.com/circuitnet/CircuitNet/blob/41ade1d7e913a418b4495b6b13630b26b0ff7279/feature_extraction/process_data.py#L19-L24)

A **4 MiB** prefix of the N14 raw DEF archive exposed `nvdla-small_freq_200_mp_1_fpu_50_fpa_1.0_p_1_fi_ap_detailedroute.def`. The header reports DEF 5.8, 1,000 DBU/µm, die corners `(0,0)–(1263360,1262160)` in DBU and explicit X grid statements. This is a different ID from the pilots and establishes that the released raw DEF can carry real grid coordinates. [Pinned raw DEF tree](https://hf-mirror.com/datasets/CircuitNet/CircuitNet/tree/df74f33e302f927bf0548dc0d7936ca43b634f2a/CircuitNet-N14/raw_data/DEF)

For plan §3.2, `route → route` measures a post-route graph proxy. `place → route` here validates placement topology paired with route supervision using shared pin geometry. A placement-only claim requires verified placement coordinates and placement-available context. The full N14 raster includes GR utilization (ch 7–8) and eGR overflow (ch 9–10). A full-raster or frozen-conditioner experiment needs a prediction point after both reports exist and before detailed routing, with evidence that the inputs correspond to that revision of the layout. A placement-only conditioner needs an encoder trained on eligible channels. DRC targets, detailed-route measurements and route SDF values belong in supervision or offline comparison. [CircuitNet routability stages](https://circuitnet.github.io/feature/routability%20features.html) · [CLDRoute Table 2](https://arxiv.org/html/2607.16674v1#S3.SS1)

### Bounded training-archive checks

Each first multipart object returned HTTP 206 for its own **8 MiB** compressed prefix. RISCY-FPU exposed its root, `pin_positions/` and one pin NPZ name. RISCY and zero-riscy each exposed the same structure and two pin names. The headers confirm the gzip/tar framing and the parameterized ID syntax. Each prefix ended at incomplete compressed-stream EOF. The ranges establish neither later graph-stage membership and completeness nor extractability of subsequent parts in isolation. Full enumeration needs ordered part concatenation or an upstream member index. [Pinned timing object tree](https://hf-mirror.com/datasets/CircuitNet/CircuitNet/tree/df74f33e302f927bf0548dc0d7936ca43b634f2a/CircuitNet-N14/timing_features)


### Filler pairing

I joined `fi_ap` and `fi_ar` by the full ID prefix and compared directed route pairs, canonical physical pin boxes and float64 delays. Geometry equality in the table requires identical boxes for every route endpoint and identical named topology. Whole pin tables also contain pins outside the routed graph.

| Cohort | Pairs | Same directed route topology | Both pin tables | Same routed topology and geometry | Pairs with delay changes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Vortex-small, route assets | 48 | 48 | 48 | 48 | 48 |
| Vortex-small, both HF congestion inputs | 36 | 36 | 36 | 36 | 36 |
| NVDLA-small, route assets | 46 | 45 | 38 | 37 | 46 |
| NVDLA-small, both HF congestion inputs | 34 | 33 | 27 | 26 | 34 |
| NVDLA-small, both local congestion inputs | 29 | 29 | 23 | 23 | 29 |

No paired full pin dictionaries or paired released congestion files were identical. Among shared finite delay scalars, **24,657,513 / 57,821,536 (42.64%)** changed for Vortex and **39,676,798 / 138,597,836 (28.63%)** for NVDLA. The 200 MHz pilot pairs have mean absolute scalar changes of **1.794 ps** for Vortex and **0.300 ps** for NVDLA. The largest observed scalar changes across all pairs were 0.413 and 0.406 ns. One NVDLA 500 MHz pair (`mp_1_fpu_65_fpa_1.0_p_2`) differed by 206,239 AP-only and 206,874 AR-only named pairs. For the two 200 MHz pilot pairs, both variants share every placement and CTS arc and have identical float32 delay vectors at those stages. At route, 669,309 Vortex and 588,435 NVDLA scalar labels differ. Group by the suffix-stripped ID. The matched pairs can have distinct labels and context, and some also differ in topology.

## 3. GPU 1 multi-layout dry run

I extended the existing untracked timing modules under `src/timing/`. Training and evaluation accept repeated `--manifest` arguments and explicit `--graph_stage` and `--label_stage`. The manifest builder resolves graph and target paths independently. Same-stage supervision uses the original edge index. Cross-stage supervision rejects duplicate normalized directed pairs and assigns route targets by pin name. Every unmatched edge or edge with a missing endpoint gets a false mask. Graph topology and endpoint-valid geometry remain available to the encoder. HPWL is zero for a driver group with incomplete geometry. Coverage CSVs record stage counts, both directions of unmatched arcs, missing coordinates and supervised arcs.

The three original Vortex-small **val** layouts served as mock train inputs, and the three original NVDLA-small **test** layouts were held out. The epoch budgets were fixed before evaluation. I used seed 42, width 32, two graph layers, Adam at 0.001, 4,096-edge decoder chunks, and Huber loss on train-median-scaled `log1p` targets. The shared frozen N14 conditioner uses the localized EMA checkpoint `fd7e1d47d709a7f43fd1f66862e477b72b5aabd320e6109b5c243b7e404cbdad`. Each layout uses its own physical frame and 11-channel raster. Group C pools 11 raw channels, and Group D samples 128/256/512 channels at `c64/c32/c16`. The pipeline completed with finite gradients, losses and predictions and without shape or device errors on the six layouts.

| Graph → labels | Group | Epochs / updates | First → final train loss | Test MAE ps, micro / macro | Test RMSE ps, micro | Test R², micro | Test top 1% recall, micro |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Route → route | B · graph | 15 / 45 | .79094 → .16646 | 11.128 / 11.128 | 29.136 | .2224 | 0.00% |
| Route → route | C · raw | 15 / 45 | .79088 → .12034 | 11.283 / 11.284 | 32.524 | .0310 | 0.00% |
| Route → route | D · all scales | 15 / 45 | .79095 → .15533 | 10.823 / 10.824 | 29.518 | .2019 | 12.56% |
| Place → route | B · graph | 2 / 6 | .88059 → .87127 | 15.516 / 15.517 | 37.488 | −.2064 | 1.65% |
| Place → route | D · all scales | 2 / 6 | .88062 → .87203 | 15.516 / 15.517 | 37.489 | −.2065 | 4.34% |

The route mode exported **2,277,003** held-out arcs and **9,108,012** valid scalar targets per run. The cross-stage mode exported **2,238,935** placement arcs. **2,095,826** survived the route join and coordinate mask, yielding **8,383,304** valid scalar targets. Macro metrics give each of the three layout IDs equal weight. The dry run intentionally includes a filler pair on each side and measures pipeline behavior with one mock train family and one test family.

An independent verifier rebuilt each export's endpoints, targets and masks from the held-out source arrays. It recomputed micro and per-layout macro results across all seven metric scopes from the gzip prediction export and checked the per-layout CSV and summary JSON. The maximum absolute discrepancy was **2.14×10⁻¹⁴**, within `atol=1e-6`. The CPU probe also verified a reordered name mapping with DEF escapes, a matched target with missing coordinates, and duplicate rejection for cross-stage pairing. The CPU stage smoke loaded CTS → CTS and route → CTS for one Vortex layout.

All ten CUDA processes set `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1`. Across **1,545** compute-app snapshots every registered process was observed on physical GPU 1 at PCI `A8:00.0`, and GPU 0 had **zero** sampled compute processes. Peak sampled process memory was **3,212 MiB**. Route training took **61–68 s** per group, including **13.0 / 17.5 / 22.5 s** in the B/C/D 45-update loops. Cross-stage training took **64–69 s** per group. Full held-out evaluation plus gzip export took **235–302 s** per run. The final `git diff --exit-code HEAD --` returned **0**, as did the targeted diff for the protected paths.

## 4. Phase 3 protocol proposed for approval

**Approve a staged acquisition for the post-route graph proxy first. Keep the production-stage claim gated on data provenance.** Use the fixed CLDRoute design-family train/val/test assignments. Acquire zero-riscy first and score archive/split/feature intersections before fetching the other two training families. Require explicit stage records for pins and GR/eGR input time before a prospective `place → route` result.

| Incremental timing download | GiB | Proposed use |
| --- | ---: | --- |
| zero-riscy | 31.59 | First approved acquisition and coverage gate |
| RISCY | 41.02 | Add after measuring first-family coverage |
| RISCY-FPU | 57.17 | Add after measuring first-family coverage |
| All three train archives | **129.78** | Full timing archive budget |
| Vortex-large | 15.80 | Defer for additional validation |
| NVDLA-large / OpenC910-1 | 27.98 / 20.32 | Defer for broader held-out coverage |

The train split has **10,368** rows and **8,900** published congestion rasters totaling **23.90 GiB**. Timing plus all train rasters would be **153.68 GiB**. For the initial formal proxy, propose 256 eligible filler groups (86 from zero-riscy and 85 each from RISCY and RISCY-FPU, contingent on measured coverage). Sample them deterministically from the pinned manifest before fitting, stratified within family by frequency and available physical variants. Pair after exact ID joins and prefer the eligible `fi_ar` variant, with `fi_ap` as fallback. With up to 48 eligible Vortex-small validation groups, selective train and val raster transfers add at most **0.82 GiB**, for an incremental timing-plus-selected-raster envelope of **130.60 GiB**. Use the existing NVDLA-small test overlap of 59 local layouts, or **36** filler groups after selection. Keep both variants together for a secondary grouped-sensitivity evaluation. Verify the pretrained conditioner's split provenance before interpreting held-out results.

| Group | Frozen comparison |
| --- | --- |
| A | Geometry MLP on endpoint geometry, HPWL and fanout |
| B | Bidirectional pin GNN |
| C | B plus arc pooling of the 11 released N14 congestion channels |
| D | B plus frozen N14 conditioner, comparing `c64` and `c64,c32,c16` |
| E | Optional D plus predicted congestion mean and variance from one pinned sampler configuration |

Use seeds **17, 42 and 2026**, identical train/validation/test IDs and supervised arcs across methods, and a fixed 15-epoch budget for the first pass. Fit target scaling and difficulty thresholds on training arcs. Retain finite zeros and report all-zero and positive-delay strata. Run a sensitivity analysis masking all-zero vectors while retaining partially zero vectors. Report micro and equal-layout macro MAE, RMSE, R² and top-1% recall, with family and filler-group coverage alongside the metrics. Group E requires a separate sampler budget and stage eligibility check. Its context must use generated congestion maps for every split.

At the observed **0.29–0.50 s per layout update** with decoded layouts available, 256 layouts × 15 epochs × five A–D configurations × three seeds gives **57,600 updates**, or about **4.6–8.0 GPU-loop hours**. Keeping the current full gzip export for 36 test layouts across 15 runs projects another **11.8–15.1 hours** at the pilot evaluation rate. These are scenario estimates. Advance an end-to-end estimate after benchmarking compact staged-input caching or sharding and validation separately. Archive transfer, stage preparation and optional Group E are additional costs. The large timing objects remain pending approval.

## Evidence on gpu03

Paths below are relative to `/home/yxwang1/AIPnR/CLDRoute/reproduction/timing/`.

| Path | Evidence |
| --- | --- |
| `n14_verify/nvdla_small_manifest.csv`, `nvdla-small.tar.gz_members.csv`, `nvdla_small_inventory.json` | Exact member order, completeness and local/HF asset join |
| `n14_verify/nvdla_small_local_macro_scan.csv`, `phase3_coordinate_audit.json`, `overlays/` | Feature ranges, all eight orientation scores, pin and graph stats, PNGs |
| `n14_verify/vortex_small_filler_pair_audit.csv`, `nvdla_small_filler_pair_audit.csv`, `phase3_filler_summary.json` | Route topology, box geometry and label deltas by variant pair |
| `phase3_preflight/train_prefix_audit.json`, `provenance/bounded_nvdla_def.json`, `footprint.json` | Capped reads, DEF evidence, and pinned byte budgets |
| `phase3_preflight/{vortex,nvdla}_pilots.csv`, `staged_manifest_all_features/` | Runnable multi-layout manifests and manifest-builder check |
| `phase3_preflight/gpu1/{same,cross}/` | Checkpoints, loss/coverage CSVs, per-arc exports and per-layout metrics |
| `phase3_preflight/gpu1/{gpu_compute.csv,gpu_snapshot_times.txt,jobs.tsv}`, `verification.json` | GPU attribution, independent metrics and tracked-diff check |

