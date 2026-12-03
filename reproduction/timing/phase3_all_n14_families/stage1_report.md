# CLDRoute N14 held-out timing benchmark Stage 1

The working tree passed the tracked-file diff check. Across 567 GPU process snapshots there were zero compute observations on GPU 0.

The smoke evaluated the largest route graph by arc count from each new family using the six frozen seed-42 checkpoints. Validation layouts include the original checkpoint-selection cohort from Phase 3B.

## Verified timing archives

| Object | Exact bytes | SHA-256 |
| --- | --- | --- |
| Vortex-large.tar.gz | 16,967,993,761 | `706e46cac7ca42f65c9ae1cc41f5b6ece66e4ecb09748d6bc1227422e4be113a` |
| nvdla-large-part-aa | 21,474,836,480 | `3f2cebd4d1a58316bf67c22eaf5b6c932f568425f1a9cc1941267a35f91b4950` |
| nvdla-large-part-ab | 8,568,146,682 | `f951364c68cee992b676b563ea0a9a1e86ba43f58ee03bdb17298259408ef4b2` |
| openc910-1.tar.gz | 21,815,524,473 | `8051c1892d908c236d40df8db4f527de2b3f7ce8c3102d249731392eca9c76e4` |

All three streams passed gzip CRC and tar end-of-archive validation. The two nvdla-large parts were read in aa/ab order.

## Cohort coverage

| Family | Split | Split rows | Timing archive IDs | Eligible variants | Selected layouts | fi_ar | fi_ap |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Vortex-large | val | 74 | 74 | 54 | 31 | 27 | 4 |
| Vortex-small | val | 96 | 96 | 84 | 48 | 43 | 5 |
| nvdla-large | test | 68 | 68 | 37 | 24 | 15 | 9 |
| nvdla-small | test | 96 | 96 | 58 | 35 | 28 | 7 |
| openc910-1 | test | 96 | 96 | 82 | 46 | 41 | 5 |

- **Vortex-large** verified 54 eligible raster hashes. Raster sources were pinned_mirror (54). Exclusion reasons were absent_from_pinned_congestion_release (11), missing_timing_components:place_nodes+place_net_edges (11), missing_timing_components:route_nodes+route_net_edges (1).
- **Vortex-small** verified 84 eligible raster hashes. Raster sources were pinned_mirror (35), verified_local (49). Exclusion reasons were absent_from_pinned_congestion_release (12).
- **nvdla-large** verified 37 eligible raster hashes. Raster sources were pinned_mirror (3), verified_local (34). Exclusion reasons were absent_from_pinned_congestion_release (16), missing_timing_components:place_nodes+place_net_edges+cts_nodes+cts_net_edges+route_nodes+route_net_edges (10), missing_timing_components:route_nodes+route_net_edges (7).
- **nvdla-small** verified 58 eligible raster hashes. Raster sources were verified_local (58). Exclusion reasons were absent_from_pinned_congestion_release (14), missing_local_raster_required_by_frozen_phase3b_test (6), missing_timing_components:cts_nodes+cts_net_edges (1), missing_timing_components:pin_positions (17), missing_timing_components:pin_positions+route_nodes+route_net_edges (1), missing_timing_components:route_nodes+route_net_edges (1).
- **openc910-1** verified 82 eligible raster hashes. Raster sources were pinned_mirror (7), verified_local (75). Exclusion reasons were absent_from_pinned_congestion_release (14).

## Graph size and coordinate orientation

| Family | Peak arcs | Peak compact nodes | Peak published nodes | Peak decoded file GiB |
| --- | --- | --- | --- | --- |
| Vortex-large | 2,139,660 | 3,033,281 | 3,055,813 | 0.345 |
| Vortex-small | 306,675 | 428,061 | 428,277 | 0.049 |
| nvdla-large | 4,584,769 | 6,527,512 | 6,527,578 | 0.741 |
| nvdla-small | 767,093 | 1,068,580 | 1,068,661 | 0.123 |
| openc910-1 | 2,241,813 | 3,008,124 | 3,008,131 | 0.352 |

| Family | XY/no-flip wins | Median pin RUDY ρ | Median cell density ρ | Outside pins | Clipped pins | Minimum score margin |
| --- | --- | --- | --- | --- | --- | --- |
| Vortex-large | 31/31 | 0.6079 | 0.3740 | 0 | 0 | 0.176574 |
| nvdla-large | 24/24 | 0.7920 | 0.5157 | 0 | 0 | 0.319484 |
| openc910-1 | 46/46 | 0.7523 | 0.6447 | 0 | 0 | 0.293113 |


## Frozen conditioner and Group E maps

The c64, c32 and c16 cache has 184 layouts, including 101 new and 83 read-only links, totaling 0.629 GiB.

Group E used 100 DDIM steps, eta 0.0, CFG 0.0, z-clip 3.0, eight draws, and seed 1234.

Official sampler equivalence on the new nvdla-large and openc910-1 batch was 0 maximum absolute error.

The map cache contains 184 entries (97,046,520 bytes). Export took 53.44 s for the consolidated manifest pass and peaked at 1.585 GiB allocated.

| Family | New maps | Reused maps | Bytes | Map mean range | Map variance range |
| --- | --- | --- | --- | --- | --- |
| Vortex-small | 0 | 48 | 25,318,320 | 0.11482 to 0.1459 | 2.7112e-08 to 0.0042303 |
| nvdla-small | 0 | 35 | 18,461,275 | 0.11398 to 0.14323 | 5.5777e-08 to 0.0040267 |
| Vortex-large | 31 | 0 | 16,351,415 | 0.11501 to 0.1433 | 1.5858e-07 to 0.0036184 |
| nvdla-large | 24 | 0 | 12,657,944 | 0.11533 to 0.1437 | 2.4606e-07 to 0.0039681 |
| openc910-1 | 46 | 0 | 24,257,566 | 0.11561 to 0.14366 | 6.6631e-08 to 0.0036228 |

## Seed-42 smoke timing and GPU memory

Evaluation wall time includes checkpoint and cache loading, forward inference, NPZ export, and metric computation. NVIDIA SMI peaks come from process snapshots.

| Family | Model | Arcs | Wall s | Allocated GiB | Reserved GiB | NVIDIA SMI MiB | NPZ metric max Δ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Vortex-large | B | 2,139,660 | 6.332 | 8.231 | 9.400 | 10,334 | 2.06e-13 |
| Vortex-large | C | 2,139,660 | 4.528 | 8.258 | 9.426 | 10,360 | 2.27e-13 |
| Vortex-large | D_c64 | 2,139,660 | 4.936 | 8.257 | 9.426 | 10,360 | 2.27e-13 |
| Vortex-large | D_all | 2,139,660 | 5.749 | 8.260 | 9.426 | 10,360 | 2.34e-13 |
| Vortex-large | CD_c64_proj | 2,139,660 | 4.922 | 8.259 | 9.426 | 10,360 | 2.06e-13 |
| Vortex-large | E_cd_gen | 2,139,660 | 4.826 | 8.259 | 9.426 | 10,360 | 1.95e-13 |
| nvdla-large | B | 4,584,769 | 10.554 | 17.655 | 20.066 | 21,256 | 1.12e-12 |
| nvdla-large | C | 4,584,769 | 10.015 | 17.707 | 20.135 | 21,326 | 1.21e-12 |
| nvdla-large | D_c64 | 4,584,769 | 11.131 | 17.706 | 20.117 | 21,308 | 1.12e-12 |
| nvdla-large | D_all | 4,584,769 | 13.016 | 17.709 | 20.137 | 21,328 | 1.18e-12 |
| nvdla-large | CD_c64_proj | 4,584,769 | 10.849 | 17.709 | 20.135 | 21,326 | 1.17e-12 |
| nvdla-large | E_cd_gen | 4,584,769 | 11.058 | 17.709 | 20.135 | 21,326 | 1.21e-12 |
| openc910-1 | B | 2,241,813 | 5.025 | 8.291 | 9.506 | 10,442 | 1.21e-12 |
| openc910-1 | C | 2,241,813 | 5.184 | 8.316 | 9.529 | 10,466 | 1.28e-12 |
| openc910-1 | D_c64 | 2,241,813 | 5.622 | 8.316 | 9.529 | 10,466 | 1.08e-12 |
| openc910-1 | D_all | 2,241,813 | 6.650 | 8.318 | 9.531 | 10,468 | 1.18e-12 |
| openc910-1 | CD_c64_proj | 2,241,813 | 5.805 | 8.318 | 9.531 | 10,468 | 1.11e-12 |
| openc910-1 | E_cd_gen | 2,241,813 | 5.642 | 8.319 | 9.531 | 10,468 | 1.02e-12 |

### Smoke layouts

- **Vortex-large** `Vortex-large_freq_200_mp_1_fpu_55_fpa_1.0_p_4_fi_ar`
- **nvdla-large** `nvdla-large_freq_200_mp_1_fpu_60_fpa_1.0_p_4_fi_ar`
- **openc910-1** `openc910-1_freq_500_mp_1_fpu_50_fpa_1.0_p_2_fi_ar`
