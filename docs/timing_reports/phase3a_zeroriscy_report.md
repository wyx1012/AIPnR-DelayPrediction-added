# CLDRoute Phase 3A · zero-riscy cross-design benchmark

**gpu03 · Seed 42 · Complete**

The benchmark uses zero-riscy for training, Vortex-small for checkpoint selection, and nvdla-small for a final held-out evaluation. The underlying timing release is `df74f33e302f927bf0548dc0d7936ca43b634f2a` and the CLDRoute raster release is `baf74afb63b8a0e82d378bf859be6ddab0bac596`.

## Acquisition and cohorts

| Object | Bytes | Verified LFS SHA-256 |
| --- | ---: | --- |
| zero-riscy-part-aa | 21,474,836,480 | `2f7d7324d455f301fae816c97ee325c00c2eda24383216a2f82d41a1706f52aa` |
| zero-riscy-part-ab | 12,445,607,917 | `8afe51f743f134bf1f52439bdf9080d1ab6ef550cffd013c6c2ae9b2cd3c30ef` |

The transfers and LFS verification took 10.85 min for 31.59 GiB (49.7 MiB/s aggregate).

The ordered gzip stream passed CRC and tar EOF checks. It contained 24,203 tar members and 24,192 NPZ members. The exact-ID join matched 3,456 of 3,456 archive IDs against 3,456 zero-riscy training split rows. There were 0 archive-only IDs and 0 split-only IDs. 2,970 joined IDs had all seven timing components and a published congestion input.

| Count | All archive IDs | fi_ap | fi_ar |
| --- | ---: | ---: | ---: |
| archive present | 3456 | 1728 | 1728 |
| pin positions | 3456 | 1728 | 1728 |
| place nodes | 3456 | 1728 | 1728 |
| place net edges | 3456 | 1728 | 1728 |
| place complete | 3456 | 1728 | 1728 |
| cts nodes | 3456 | 1728 | 1728 |
| cts net edges | 3456 | 1728 | 1728 |
| cts complete | 3456 | 1728 | 1728 |
| route nodes | 3456 | 1728 | 1728 |
| route net edges | 3456 | 1728 | 1728 |
| route complete | 3456 | 1728 | 1728 |
| all stages complete | 3456 | 1728 | 1728 |
| congestion input | 2970 | 1473 | 1497 |
| congestion label | 3187 | 1583 | 1604 |
| drc input | 3221 | 1599 | 1622 |
| drc label | 3219 | 1615 | 1604 |
| congestion and drc inputs | 2789 | 1375 | 1414 |
| complete with congestion input | 2970 | 1473 | 1497 |
| eligible | 2970 | 1473 | 1497 |

Cohort selection used seed 42 and proportional marginals across frequency, mp, fpu, fpa and p. It selected 96 out of 1,693 eligible filler groups. The selected parameter counts were {"fpa": {"1.0": 32, "1.5": 32, "2.0": 32}, "fpu": {"50": 16, "55": 16, "60": 16, "65": 16, "70": 16, "75": 16}, "freq": {"200": 32, "50": 32, "500": 32}, "mp": {"1": 24, "2": 24, "3": 24, "4": 24}, "p": {"0": 12, "1": 12, "2": 12, "3": 12, "4": 12, "5": 12, "6": 12, "7": 12}}.

| Split | Family | Eligible layouts / groups | Selected | fi_ar / fi_ap | Timing extracted GiB | Raster MiB selected / transferred | Verified rasters |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| train | zero-riscy | 2970 / 1693 | 96 | 86 / 10 | 0.946 | 264.012 / 264.012 | 96 |
| val | Vortex-small | 84 / 48 | 48 | 43 / 5 | 1.589 | 132.006 / 126.506 | 48 |
| test | nvdla-small | 58 / 35 | 35 | 28 / 7 | 2.846 | 96.254 / 0.000 | 35 |

NVDLA-small had 58 layouts with all three timing stages, shared pins and a local raster. Deduplication yielded 35 groups. Using placement and route completeness alone gives 59 layouts before filler deduplication. Test raster files were read in place. Timing NPZ hashes in each manifest verify the extracted bytes.

## Export and caching

The preflight layout `nvdla-small_freq_500_mp_1_fpu_55_fpa_1.0_p_1_fi_ar` exported 755,415 arcs. NPZ took 0.305 s and gzip CSV took 43.317 s (142.3× speedup). Exact IDs and masks matched, with a maximum absolute floating-point discrepancy of 0. Files were 40.35 MiB and 46.08 MiB, respectively.

| Decoded aligned caches | Layouts × stage pairs | Bytes | Cache open p50 / p90 ms | Full read + hash MiB/s | Build wall min |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 96 × 2 | 3,133,762,496 | 4.86 / 6.24 | 740.5 | 1.05 |
| Validation + test | 83 × 2 | 13,954,449,470 | 6.31 / 30.41 | 274.5 | 6.39 |

The frozen N14 EMA conditioner cached c64, c32 and c16 for all 179 layouts. The cache occupies 657,362,643 bytes (0.612 GiB). The GPU extraction stage took 4.24 s for 179 calls. End-to-end extraction plus readback took 19.31 s. Readback ran at 449.8 MiB/s including deserialization and device transfer. The optimizer uses in-memory reuse of loaded context maps.


A Vortex-small layout produced identical CPU batch tensors through the original loader and the decoded cache for both stage pairs. Original decode took 15.34 / 17.49 s. Cache open took 32.64 / 14.45 ms in that check.

## Protocol and inference boundary

The protocol fixes width 64, seed 42, 15 epochs, Adam at 0.001, Huber delta 1 on train-median-scaled log1p delays and 32,768-edge decoder chunks. B–D used two bidirectional message-passing layers. Decoder parameter counts differ with context width. Each epoch evaluates the fixed Vortex-small split for validation Huber loss. Minimum validation loss selects the checkpoint, with equal losses retaining the earlier checkpoint. All methods use the same layout order and supervision for their graph/label pair. Finite all-zero vectors are included in training and primary reporting. The four SDF delay columns are early rise, late rise, early fall and late fall.

Route → route is a post-route graph proxy. Place → route matches placement and route arcs by normalized driver/sink name, using shared pin positions with unverified stage provenance. Full N14 context includes GR utilization and eGR overflow, so the supplementary comparison measures placement topology with that context and shared geometry. The alignment ablation periodically rolls the maps by the same deterministic normalized shift at every scale. A prospective placement-only interpretation requires placement-stage pin coordinates and placement-available inputs. The observed pin bounding box approximates the raster frame. The provenance of the frozen conditioner's training split remains unverified.

- train orientation audit favored XY with no flips on 88/96 layouts.
- val orientation audit favored XY with no flips on 48/48 layouts.
- test orientation audit favored XY with no flips on 35/35 layouts.

Each table cell with a pair is micro / equal-layout macro. MAE and RMSE are in ps below. Linked timing summaries retain ns and per-column metrics. R² is dimensionless. Top-1% recall ranks per-layout true and predicted means across valid columns. Micro recall pools hits and k across layouts.

## Route → route

| Group | Val-selected epoch | Val Huber | MAE ps | RMSE ps | R² | Top-1% recall | Train min | Test min | Parameters |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A · geometry MLP | 15 | 0.099319 | 2200.3461 / 2200.6829 | 16873.8345 / 16797.3486 | -248774.0542 / -251037.8118 | 0.0000 / 0.0000 | 0.79 | 0.79 | 6,468 |
| B · graph only | 15 | 0.069078 | 7.1146 / 7.1144 | 20.3264 / 20.3005 | 0.6390 / 0.6398 | 0.3052 / 0.3052 | 1.16 | 0.80 | 99,268 |
| C · raw raster | 9 | 0.073967 | 7.1066 / 7.1064 | 20.3872 / 20.3615 | 0.6368 / 0.6375 | 0.2594 / 0.2594 | 1.34 | 0.75 | 103,492 |
| D · c64 | 14 | 0.070220 | 7.2366 / 7.2364 | 21.0049 / 20.9808 | 0.6145 / 0.6152 | 0.3280 / 0.3280 | 1.78 | 0.75 | 148,420 |
| D · c64/c32/c16 | 15 | 0.066218 | 7.0418 / 7.0415 | 20.3716 / 20.3459 | 0.6374 / 0.6382 | 0.3613 / 0.3614 | 4.64 | 0.95 | 443,332 |
| D · shuffled c64/c32/c16 | 15 | 0.066218 | 7.0722 / 7.0719 | 20.4451 / 20.4200 | 0.6348 / 0.6355 | 0.3452 / 0.3453 | shared | 0.98 | 443,332 |

The geometry MLP reached 404.749 ns on a held-out arc with driver fanout 13,652. The largest held-out target was 1.087 ns. These values are in the verified export.

| Group | Scope | Valid scalar labels | MAE ps | RMSE ps | R² | Top-1% recall |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| A · geometry MLP | positive_delay | 100,556,336 | 7.1058 / 7.1055 | 19.0037 / 18.9755 | 0.6972 / 0.6979 | 0.3948 / 0.3949 |
| A · geometry MLP | all_zero | 5,471,804 | 42505.9209 / 42509.4287 | 74277.7651 / 73933.8428 | — / — | 0.2677 / 0.2675 |
| A · geometry MLP | mask_all_zero | 100,556,336 | 7.1058 / 7.1055 | 19.0037 / 18.9755 | 0.6972 / 0.6979 | 0.3948 / 0.3949 |
| A · geometry MLP | long_wire | 21,891,924 | 10644.2513 / 10648.7482 | 37134.5115 / 36969.8727 | -442105.8981 / -447586.7515 | 0.0000 / 0.0000 |
| A · geometry MLP | high_fanout | 17,574,080 | 13257.1589 / 13262.4537 | 41446.5071 / 41262.4269 | -641908.1546 / -648161.3418 | 0.0000 / 0.0000 |
| B · graph only | positive_delay | 100,556,336 | 7.4829 / 7.4825 | 20.8719 / 20.8450 | 0.6348 / 0.6356 | 0.2976 / 0.2977 |
| B · graph only | all_zero | 5,471,804 | 0.3475 / 0.3474 | 0.4561 / 0.4545 | — / — | 0.0270 / 0.0271 |
| B · graph only | mask_all_zero | 100,556,336 | 7.4829 / 7.4825 | 20.8719 / 20.8450 | 0.6348 / 0.6356 | 0.2976 / 0.2977 |
| B · graph only | long_wire | 21,891,924 | 23.2140 / 23.2133 | 41.5095 / 41.4449 | 0.4476 / 0.4487 | 0.1387 / 0.1389 |
| B · graph only | high_fanout | 17,574,080 | 24.7925 / 24.7945 | 38.2187 / 38.1948 | 0.4542 / 0.4545 | 0.1847 / 0.1847 |
| C · raw raster | positive_delay | 100,556,336 | 7.4819 / 7.4815 | 20.9344 / 20.9078 | 0.6326 / 0.6333 | 0.2488 / 0.2489 |
| C · raw raster | all_zero | 5,471,804 | 0.2100 / 0.2101 | 0.3205 / 0.3202 | — / — | 0.0000 / 0.0000 |
| C · raw raster | mask_all_zero | 100,556,336 | 7.4819 / 7.4815 | 20.9344 / 20.9078 | 0.6326 / 0.6333 | 0.2488 / 0.2489 |
| C · raw raster | long_wire | 21,891,924 | 23.2175 / 23.2177 | 41.7042 / 41.6420 | 0.4424 / 0.4434 | 0.0655 / 0.0656 |
| C · raw raster | high_fanout | 17,574,080 | 24.9665 / 24.9691 | 39.0962 / 39.0662 | 0.4288 / 0.4293 | 0.0881 / 0.0881 |
| D · c64 | positive_delay | 100,556,336 | 7.6051 / 7.6048 | 21.5683 / 21.5434 | 0.6100 / 0.6107 | 0.3225 / 0.3225 |
| D · c64 | all_zero | 5,471,804 | 0.4643 / 0.4646 | 0.6129 / 0.6112 | — / — | 0.0680 / 0.0682 |
| D · c64 | mask_all_zero | 100,556,336 | 7.6051 / 7.6048 | 21.5683 / 21.5434 | 0.6100 / 0.6107 | 0.3225 / 0.3225 |
| D · c64 | long_wire | 21,891,924 | 24.1397 / 24.1391 | 43.1744 / 43.1166 | 0.4024 / 0.4032 | 0.1699 / 0.1701 |
| D · c64 | high_fanout | 17,574,080 | 24.9908 / 24.9929 | 39.2784 / 39.2601 | 0.4235 / 0.4234 | 0.2425 / 0.2422 |
| D · c64/c32/c16 | positive_delay | 100,556,336 | 7.4151 / 7.4146 | 20.9184 / 20.8918 | 0.6331 / 0.6339 | 0.3542 / 0.3542 |
| D · c64/c32/c16 | all_zero | 5,471,804 | 0.1823 / 0.1822 | 0.2958 / 0.2957 | — / — | 0.0000 / 0.0000 |
| D · c64/c32/c16 | mask_all_zero | 100,556,336 | 7.4151 / 7.4146 | 20.9184 / 20.8918 | 0.6331 / 0.6339 | 0.3542 / 0.3542 |
| D · c64/c32/c16 | long_wire | 21,891,924 | 23.3449 / 23.3429 | 41.8050 / 41.7423 | 0.4397 / 0.4407 | 0.1548 / 0.1549 |
| D · c64/c32/c16 | high_fanout | 17,574,080 | 24.6011 / 24.6031 | 38.7923 / 38.7699 | 0.4377 / 0.4378 | 0.2159 / 0.2155 |
| D · shuffled c64/c32/c16 | positive_delay | 100,556,336 | 7.4472 / 7.4467 | 20.9939 / 20.9678 | 0.6305 / 0.6312 | 0.3364 / 0.3364 |
| D · shuffled c64/c32/c16 | all_zero | 5,471,804 | 0.1814 / 0.1814 | 0.3026 / 0.3024 | — / — | 0.0000 / 0.0000 |
| D · shuffled c64/c32/c16 | mask_all_zero | 100,556,336 | 7.4472 / 7.4467 | 20.9939 / 20.9678 | 0.6305 / 0.6312 | 0.3364 / 0.3364 |
| D · shuffled c64/c32/c16 | long_wire | 21,891,924 | 23.4380 / 23.4366 | 41.9558 / 41.8958 | 0.4356 / 0.4366 | 0.1375 / 0.1378 |
| D · shuffled c64/c32/c16 | high_fanout | 17,574,080 | 24.7668 / 24.7687 | 39.0946 / 39.0726 | 0.4289 / 0.4290 | 0.1943 / 0.1944 |

## Place → route

| Group | Val-selected epoch | Val Huber | MAE ps | RMSE ps | R² | Top-1% recall | Train min | Test min | Parameters |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B · graph only | 15 | 0.065982 | 7.2188 / 7.2186 | 21.0941 / 21.0676 | 0.6369 / 0.6377 | 0.2639 / 0.2639 | 1.15 | 0.78 | 99,268 |
| D · c64/c32/c16 | 14 | 0.065381 | 7.3094 / 7.3092 | 21.5575 / 21.5330 | 0.6208 / 0.6215 | 0.3045 / 0.3044 | 4.62 | 0.93 | 443,332 |

| Group | Scope | Valid scalar labels | MAE ps | RMSE ps | R² | Top-1% recall |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| B · graph only | positive_delay | 92,024,272 | 7.5872 / 7.5868 | 21.6713 / 21.6440 | 0.6327 / 0.6335 | 0.2569 / 0.2569 |
| B · graph only | all_zero | 5,113,092 | 0.5893 / 0.5893 | 0.7957 / 0.7928 | — / — | 0.1267 / 0.1267 |
| B · graph only | mask_all_zero | 92,024,272 | 7.5872 / 7.5868 | 21.6713 / 21.6440 | 0.6327 / 0.6335 | 0.2569 / 0.2569 |
| B · graph only | long_wire | 20,123,300 | 24.4977 / 24.4983 | 43.3621 / 43.2986 | 0.4280 / 0.4292 | 0.0959 / 0.0961 |
| B · graph only | high_fanout | 16,052,040 | 26.0182 / 26.0204 | 40.0892 / 40.0674 | 0.4288 / 0.4290 | 0.1228 / 0.1228 |
| D · c64/c32/c16 | positive_delay | 92,024,272 | 7.6946 / 7.6942 | 22.1480 / 22.1227 | 0.6164 / 0.6171 | 0.2981 / 0.2981 |
| D · c64/c32/c16 | all_zero | 5,113,092 | 0.3767 / 0.3767 | 0.4782 / 0.4757 | — / — | 0.0000 / 0.0000 |
| D · c64/c32/c16 | mask_all_zero | 92,024,272 | 7.6946 / 7.6942 | 22.1480 / 22.1227 | 0.6164 / 0.6171 | 0.2981 / 0.2981 |
| D · c64/c32/c16 | long_wire | 20,123,300 | 25.2648 / 25.2646 | 44.6056 / 44.5483 | 0.3948 / 0.3957 | 0.1285 / 0.1285 |
| D · c64/c32/c16 | high_fanout | 16,052,040 | 26.1142 / 26.1170 | 40.9723 / 40.9519 | 0.4033 / 0.4034 | 0.1725 / 0.1724 |

| Split | Place arcs | Route arcs | Matched | Place only | Route only | Missing coordinates | Matched missing coordinates | Supervised |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| train | 9,256,843 | 9,281,416 | 9,008,566 | 248,277 | 272,850 | 24,906 | 0 | 9,008,566 |
| val | 14,338,587 | 14,455,384 | 12,845,370 | 1,493,217 | 1,610,014 | 207,411 | 0 | 12,845,370 |
| test | 26,089,325 | 26,507,035 | 24,284,341 | 1,804,984 | 2,222,694 | 184,829 | 0 | 24,284,341 |

## Verification

| Run | Exported arcs | Valid scalar labels | Maximum metric discrepancy |
| --- | ---: | ---: | ---: |
| route/A | 26,507,035 | 106,028,140 | 3.56e-08 |
| route/B | 26,507,035 | 106,028,140 | 3.16e-13 |
| route/C | 26,507,035 | 106,028,140 | 3.06e-13 |
| route/D_c64 | 26,507,035 | 106,028,140 | 3.41e-13 |
| route/D_all | 26,507,035 | 106,028,140 | 3.2e-13 |
| route/D_shuffled | 26,507,035 | 106,028,140 | 3.13e-13 |
| place/B | 26,089,325 | 97,137,364 | 2.98e-13 |
| place/D_all | 26,089,325 | 97,137,364 | 3.41e-13 |

Independent recomputation compared per-layout, pooled and equal-layout metrics and checked exact arc, geometry, target and mask identity across runs of each stage pair. The verifier checked all 15-epoch budgets, common hyperparameters, and selection by minimum validation loss.

An independent manifest pass read and SHA-256 verified all 1,253 extracted timing NPZs and 179 rasters (6,293,922,190 bytes).

All 16 CUDA PIDs were observed only on physical GPU 1 across 1,295 compute-app snapshots. GPU 0 recorded 0 Phase 3A process observations. Peak sampled job memory was 8,210 MiB.

`git diff --exit-code HEAD --` returned **0**.

| Phase 3A area | Allocated bytes | Apparent bytes |
| --- | ---: | ---: |
| `n14_data` | 40,113,872,896 | 40,110,630,651 |
| `phase3_zero_riscy` | 29,822,898,176 | 29,820,581,091 |

## Next acquisition decision

D · c64/c32/c16 minus C · raw raster yielded -0.065 ps equal-layout MAE across 35 NVDLA-small groups (28 layout wins, paired layout bootstrap 95% interval -0.088 to -0.044 ps). Aligned D-all minus shuffled D-all was -0.030 ps (-0.041 to -0.019 ps). The intervals describe sensitivity to these held-out layouts.

Compared with graph-only B, D-all changed the positive-delay MAE from 7.483 to 7.415 ps, long-wire MAE from 23.214 to 23.345 ps, and high-fanout MAE from 24.792 to 24.601 ps.

Proceed to the incremental RISCY and RISCY-FPU coverage audit and the registered three-seed proxy benchmark. The one-seed, one-test-family result supports testing generalization across families.

At the measured Phase 3A rates, 98.19 GiB of additional archive transfer and LFS verification would take about 0.56 h, additional stream audits/extraction 0.48 h, incremental decoded and conditioner caches 0.03 h, five model configurations × three seeds of training/validation on 256 train groups 0.87 h, and 15 test evaluations plus verification 0.54 h. The serial estimate is **2.5 h**, subject to mirror throughput, added-family graph sizes and eligible group counts.

## Evidence

Remote paths are relative to `reproduction/timing/phase3_zero_riscy/` on gpu03.

- `zero_riscy_coverage.csv`, `zero_riscy_archive_members.csv` and `zero_riscy_archive_summary.json` hold the split, archive and release audit.
- `train_manifest.csv`, `val_manifest.csv`, `test_manifest.csv` and `cohort_coverage.csv` fix the cohorts and data hashes. `input_sha256_audit.json` records their verification.
- `export_pilot/verification.json`, `cache/` and `coordinate_audit.json` hold export, cache and orientation evidence.
- `runs/<stage>/<group>/{train,test}/` holds selection metadata, coverage, per-layout metrics and prediction files.
- `verification.json`, `gpu_audit.json`, `runs/jobs.tsv`, `runs/gpu_compute.csv` and `git_diff_exit.txt` hold independent checks.
