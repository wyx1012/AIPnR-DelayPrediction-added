# CLDRoute Route 1 · N14 archive verification and Phase 2

**2026-12-02 · gpu03 · CLDRoute `383281f9f7eca0f037d511a24749dca6cdd74837`**

## 1. N14 archive and release intersection

The two SSH hops reached `gpu03` through `mu01`. The remote repository was `/home/yxwang1/AIPnR/CLDRoute`, with its existing `.venv-gpu03`. Downloads used `HF_ENDPOINT=https://hf-mirror.com` and the CircuitNet revision `df74f33e302f927bf0548dc0d7936ca43b634f2a`. Release sizes and LFS SHA-256 values were read from the directory metadata before transfer and verified against the downloaded bytes. The graph information archive met the 1 GiB limit. [Timing release](https://hf-mirror.com/datasets/CircuitNet/CircuitNet/tree/df74f33e302f927bf0548dc0d7936ca43b634f2a/CircuitNet-N14/timing_features) · [Graph release](https://hf-mirror.com/datasets/CircuitNet/CircuitNet/tree/df74f33e302f927bf0548dc0d7936ca43b634f2a/CircuitNet-N14/graph_features)

| Verified file | Exact bytes | LFS SHA-256 |
| --- | ---: | --- |
| `timing_features/Vortex-small.tar.gz` | 3,084,153,830 | `265e400442d99d180e195eb72f784b1597de0b6d1bb306a248ec716cf0aedd13` |
| `graph_features/graph_information.tar.gz` | 364,749,722 | `a9dad48874ca9fabb55eb47fa61bf5d2123987848bad53de895c92b27e81c73f` |

`Vortex-small.tar.gz` has **683 members**, comprising 11 directories and 672 regular NPZ files. The member names separate the graph stages explicitly.

| Path within `Vortex-small/` | `nodes` | `net_edges` | `pin_positions` |
| --- | ---: | ---: | ---: |
| `place/` | 96 | 96 | — |
| `cts/` | 96 | 96 | — |
| `route/` | 96 | 96 | — |
| Shared at design root | — | — | 96 |
| Total | 288 | 288 | 96 |

The seven folders each contain 48 `fi_ap` and 48 `fi_ar` names. CircuitNet defines `fi` as the filler-insertion variant. Both suffixes occur in all three timing graph stages. The archive contains no standalone SDF or DEF. Its top-level `pin_positions/` has one member per sample ID, so the provenance of the coordinates must be established separately from the graph stage. [CircuitNet sample naming](https://circuitnet.github.io/feature/properties.html) · [CircuitNet timing stages and formats](https://circuitnet.github.io/feature/timing%20features.html)

The timing archive’s exact basename set equals the 96 Vortex-small rows in `data/splits/n14_val.csv`. Each stage has the same 96-ID node/edge intersection with the shared pin files. Joining those IDs to the fixed CLDRoute release index gave the following counts. The comparison uses published feature paths and their LFS hashes. Congestion and DRC target arrays are unnecessary for this join. [CLDRoute dataset revision](https://hf-mirror.com/datasets/kiranthorat/CLDRoute-dataset/tree/baf74afb63b8a0e82d378bf859be6ddab0bac596)

| Filler variant | Complete across all three stages | With congestion feature | With DRC feature | With both features |
| --- | ---: | ---: | ---: | ---: |
| `fi_ap` | 48 | 41 | 48 | 41 |
| `fi_ar` | 48 | 43 | 46 | 41 |
| Total | 96 | 84 | 94 | 82 |

The 96-row `n14_verify/vortex_small_manifest.csv` records the original split row, the shared pin member, all six staged graph members, stage-level completeness flags and published raster paths and SHA-256 values. The audit also saved a member-level inventory for both archives.

`graph_information.tar.gz` has **61 members**, comprising four directories and 57 NPY files. `net_attr/`, `pin_attr/` and `node_attr/` each have 19 flattened-netlist attribute files. The six Vortex-small headers use object dtype and the design-level keys `san_Vortex-small_2` and `san_Vortex-small_5`. Their respective shapes are `[1,124184]` and `[1,122617]` for nets, `[3,424710]` and `[3,432411]` for pins, and `[2,113961]` and `[2,113218]` for nodes. These are design/period keys. The filenames provide no per-layout variant, timing-stage or SDF association.

### Three extracted layouts

The audit extracted the three stage graphs and shared pin table for exactly three split-matched IDs. Each matching congestion `input.npy` is float32 `[256,256,11]`, 2,883,712 bytes, and agrees with the CLDRoute LFS SHA-256. The first two IDs differ only in filler insertion. The third changes the frequency and power mesh setting.

| ID after `Vortex-small_` | Congestion raster SHA-256 |
| --- | --- |
| A · `freq_200_mp_1_fpu_50_fpa_1.0_p_4_fi_ar` | `b211bcd2cd2ae6fe95bd0ce4dbd39bba2b8377a9a62febfb333de16806d17a42` |
| B · `freq_200_mp_1_fpu_50_fpa_1.0_p_4_fi_ap` | `9181bf5e7d805b4659c4a37afcb2576bac72749aed8ef2d0c8defaeeda9c4b31` |
| C · `freq_500_mp_1_fpu_50_fpa_1.0_p_1_fi_ar` | `cdde0aeb0da036f966d2f790545c6279b84610b5207e62d1a82f52ab71cb50b5` |

`nodes` is a one-dimensional Unicode array (`<U185` in all inspected stages). Each `net_edges` array is float64 `[E,6]`, with two integer-valued node indices followed by the four published SDF-derived columns in **ns**. The documented order is **early rise, late rise, early fall, late fall**. Across the three route samples there were zero invalid indices, self-loops, negative labels, NaNs or infinities. All label-column minima were zero. The release does not supply the underlying SDF `TIMESCALE`, PVT or the meaning of a zero as per-layout metadata. The smoke keeps zeros. [CircuitNet timing field definitions](https://circuitnet.github.io/feature/timing%20features.html)

| Layout | Route nodes / arcs | Pin dictionary entries | Zero labels by column (%) | Four-zero arcs | Max by column (ns) |
| --- | ---: | ---: | --- | ---: | --- |
| A | 424,817 / 304,945 | 867,865 | 5.7824 / 4.4047 / 5.7535 / 4.3755 | 13,200 (4.3286%) | 0.291291 / 0.309309 / 0.292310 / 0.310391 |
| B | 424,817 / 304,945 | 1,723,101 | 5.7155 / 4.3595 / 5.6935 / 4.3329 | 13,073 (4.2870%) | 0.308024 / 0.327077 / 0.310497 / 0.329703 |
| C | 418,858 / 296,607 | 868,322 | 5.6593 / 4.3977 / 5.6138 / 4.3492 | 12,750 (4.2986%) | 0.309333 / 0.328467 / 0.299294 / 0.317806 |

For each layout the CTS and route stages have identical pin-name sets and driver–sink pair sets. Their delay distributions differ. The two 200 MHz variants each share **276,387** placement-to-route named arc pairs, with **26,517** placement-only and **28,558** route-only pairs. The 500 MHz variant shares **260,703**, with **33,597** placement-only and **35,904** route-only pairs. The shared pin table covers every CTS and route node in all three samples. It misses **622 / 622 / 1,650** placement nodes and touches **874 / 874 / 6,514** placement arcs with missing endpoint coordinates. This supports using the file with the later graphs for a diagnostic. CTS versus route pin-coordinate provenance remains unresolved. The matched 200 MHz `fi_ar` and `fi_ap` route graphs also share all 304,945 named pairs despite different route delay values and pin dictionary sizes.

### Coordinate and raster alignment

`pin_positions.npz` contains a single scalar object array holding a pin-name dictionary. Each value has eight entries. The first four are the physical bbox corners in microns. The last four were **all zero for every pin in all three samples**, so GCell-to-micron fitting and GCell alignment are uninformative. The audit found 86 physical boxes with reversed corners in each layout and zero nonfinite pins. The N14 loader sorts the two corners per axis for box size while preserving the original midpoint.

The pilot used `u=(pin_center-bbox_min)/(bbox_max-bbox_min)` with the observed physical pin bounds below. For each of the eight transpose/flip combinations, it binned the centers into the 256×256 raster and compared `log1p(pin_count)` with raw `RUDY_pin` (index 2), `cell_density` (5), and `macro_region` (0). Hotspots use the top 10% of pixels with stable index tie-breaking. The selected direction maximizes the mean Spearman correlation for RUDY-pin and cell density.

| Layout | Observed bbox (µm) | Best axes | Out of bounds / clipped | RUDY-pin Pearson / Spearman / IoU | Cell-density Pearson / Spearman / IoU | Best / next mean Spearman |
| --- | --- | --- | ---: | --- | --- | --- |
| A | `[0,0,695.61,716.98]` | `[X,Y]`, no flips | 0 / 0 | 0.4400 / 0.5936 / 0.2103 | 0.4185 / 0.4010 / 0.1898 | 0.4973 / 0.2331 |
| B | `[0,0,707.49,716.98]` | `[X,Y]`, no flips | 0 / 0 | 0.4683 / 0.6479 / 0.2869 | 0.3824 / 0.3849 / 0.2500 | 0.5164 / 0.2365 |
| C | `[0,0,724.13,705.53]` | `[X,Y]`, no flips | 0 / 0 | 0.5466 / 0.7083 / 0.2357 | 0.5236 / 0.5105 / 0.2150 | 0.6094 / 0.3936 |

The macro plane was identically zero across all three rasters, so macro correlation and hotspot IoU are undefined for all orientations. The full scores are in `n14_verify/layout_coordinate_audit.json`. The zero overflow/clipping counts apply to the inferred pin frame. Independent DEF `DIEAREA`, core extents and any crop or resize offset were unavailable for these IDs.

## 2. Checkpoints and official preprocessing

Both congestion ControlNet checkpoints use base width 128, an 8×64×64 latent, a 1,000-step cosine schedule, velocity prediction, and `cfg_drop_prob=0.0`. N14 ControlNet is epoch 20 and includes `tech=N14` and `z_clip=3.0`. N28 ControlNet is epoch 30. The localized `LatentConfig` records the corresponding input-channel drop list, split paths, VAE path and EMA settings. `feat_proj_ch=64` is a compatibility field in the ControlNet config. The sampler gets `C_feat`, `base_channels` and `drop_feat_ch` from the checkpoint.

The raw congestion channel order is `macro_region`, `RUDY`, `RUDY_pin`, `RUDY_long`, `RUDY_short`, `cell_density`, `macro_boundary_distance`, `GR_util_H`, `GR_util_V`, `eGR_overflow_H`, `eGR_overflow_V`. N14 retains indices 0–10, including `macro_boundary_distance` at index 6. N28 retains `[0,1,2,3,4,5,7,8,9,10]`. `LatentDataset` casts features to float32, applies `transpose(2,0,1)` to a channels-last input, selects the ordered keep list and returns contiguous CHW. Feature values pass through as stored. The label loader has a separate clipping operation. The timing extractor consumes the congestion feature alone. [N14 channel names](https://github.com/kiranthorat3/CLDRoute/blob/383281f9f7eca0f037d511a24749dca6cdd74837/src/n14/cong_vae/analyse_expanded.py) · [N14 config](https://github.com/kiranthorat3/CLDRoute/blob/383281f9f7eca0f037d511a24749dca6cdd74837/src/n14/ldm_control/latent_config.py) · [N28 config](https://github.com/kiranthorat3/CLDRoute/blob/383281f9f7eca0f037d511a24749dca6cdd74837/src/ldm_control/latent_config.py)

| Checkpoint | Original SHA-256 | Localized SHA-256 |
| --- | --- | --- |
| N14 Congestion ControlNet | `55b50892133a58d3f748e9a9acf719e99657fdcb221a5b4b1c3ac30cdc45086a` | `fd7e1d47d709a7f43fd1f66862e477b72b5aabd320e6109b5c243b7e404cbdad` |
| N14 Congestion Unified | `5d255211b330616ab6332da530324736df5a1fdfe4893137ef75b9805d976bd4` | `fbe401f589aaa46d6af7778cbc48290c0a85ba29aa706d4594ff73d5c6b7df1e` |
| N28 Congestion ControlNet | `19abe538c9c68116093522274dc3deb469dcbd3b18e1e5cf6533d3f74ba0085e` | `d10cf6772694f080a7fe58e7242e0936df756a2eb9907fbe12b4bb17f1a25261` |

The original and localized files have identical spatial weights for each audited branch, including EMA. The localized files point to the GPU server’s VAE checkpoints. The ControlNet input-convolution weights are `[64,11,3,3]` on N14 and `[64,10,3,3]` on N28. The two samplers strictly load `ck["conditioner"]`, then strictly load `cond.*` from `ck["ema"]["shadow"]` (or the EMA mapping itself) when available. The audited ControlNet EMA mappings contain 38 `cond.*` and 132 `net.*` tensors. The conditioner tensor values already agree exactly with their unaveraged counterparts in these specific releases. The diffusion backbone is loaded from `ck["net"]` and then `net.*` EMA. The Unified comparison uses N14’s same 11 input channels, `proj_type=single`, a 64-channel `feat_proj`, and six `proj.*` EMA tensors. It provides the Unified feature projection. [N28 sampler](https://github.com/kiranthorat3/CLDRoute/blob/383281f9f7eca0f037d511a24749dca6cdd74837/src/ldm_control/latent_sampler.py#L807-L905) · [N14 sampler](https://github.com/kiranthorat3/CLDRoute/blob/383281f9f7eca0f037d511a24749dca6cdd74837/src/n14/ldm_control/latent_sampler.py#L116-L210)

The conditioner call in `ddim_sample` precedes the denoising loop. Its encoder applies a 3×3 convolution, GroupNorm and SiLU, channel attention, then stride-4, stride-2 and stride-2 stages yielding `f64/f32/f16` at widths 64/128/256. Three 1×1 ZeroConvs produce `c64/c32/c16` at widths 128/256/512 for the U-Net skip and bottleneck residuals. `run_branch.py` selects the appropriate sampler tree and localized checkpoint and passes the preprocessed dataset batch through the official entry point. Phase 2 uses the same conditioner module independently of the U-Net and VAE. [Model definition](https://github.com/kiranthorat3/CLDRoute/blob/383281f9f7eca0f037d511a24749dca6cdd74837/src/ldm_control/models.py#L184-L294)

## 3. Phase 2 implementation and coordinate proof

- `src/timing/routing_context.py` loads and freezes the official conditioner and extracts `raw, c64, c32, c16` in fp32 under `eval()` and `torch.inference_mode()`. The cache stores all three unpooled conditioner maps on CPU. The filename hashes `(sample_id, first 16 hex digits of checkpoint SHA-256, preprocess_tag)`. The entry checks the complete checkpoint and input SHA-256 and tensor shapes/dtypes. A temporary file and atomic rename publish each entry. The single-layout smoke keeps the selected maps in memory across steps. A separate evaluator reads the disk cache.
- `dataset.py` accepts a manifest `context_grid` with coordinate source, raster axis order, flips and evidence. For observed GCell indices, it maps bbox centers using `u=(center+0.5)/shape_xy`. It can also map physical centers through a supplied `bbox_um`. When a raster has `[X,Y,C]` order, CLDRoute's channel move yields `[C,X,Y]`, so PyTorch's `H` is X and `W` is Y. The `grid_sample` vector is `(2*u_y-1, 2*u_x-1)` for this orientation. Bilinear sampling uses `align_corners=False` and border padding. Each conditioner scale uses the same normalized map extent and its own uniform pixel-center lattice.
- The sampler keeps driver and sink values separately and mean- and max-pools each of the two Manhattan L paths. The default is seven samples per segment, with the corner included once within each path. Six values per channel enter the existing `GraphTimingNet` arc decoder. N28 Group C adds 60 features, Group D `c64` adds 768, and Group D `c64,c32,c16` adds 5,376. The decoder and sampler work in edge chunks. `--shuffle_context` applies a deterministic nonzero, per-layout toroidal shift shared in normalized extent across scales. It supports a one-layout alignment ablation while preserving the spatial texture within each map.
- A CPU check confirmed the same per-channel value distribution before and after shuffling, exactly repeatable shifted tensors, and bitwise-equal sampling for the same 17 arcs evaluated together or in five-arc chunks.
- Training and evaluation use the same manifest and checkpoint context configuration. They record raster hashing and preprocessing, conditioner load/extraction, cache reads/writes, spatial sampling, graph encoding/decoding, end-to-end timing and CUDA allocator peaks. The graph-forward timer excludes the frozen map extraction, spatial sampling and backward pass.

The GPU 1 synthetic test placed a raw spike at physical-grid cell `(0,255)`, then projected it by max pooling to 64, 32 and 16. The same pin center gave exactly **1.0** in all four maps under bilinear border sampling. Transposing or flipping either physical axis gave **0.0**. Interior single-pixel tests used exact centers at raw `(64,160)`, `c64` `(16,40)`, `c32` `(8,20)`, and `c16` `(4,10)`. Every intended sample gave **1.0** and the swapped and flipped probes gave **0.0**. The interior probes represent projected scale-cell centers. A single interior raw center can lie between downsampled centers, where the code interpolates. These checks establish tensor-axis sampling. Independent DEF boundaries and learned per-scale receptive fields are separate geometric evidence.

The equivalence test instantiated each localized checkpoint with its official `load_checkpoint`, loaded the raster using that branch's `LatentDataset`, and captured the output of the real conditioner call inside `ddim_sample`. A placeholder label satisfied the official dataset pairing requirement and the hook stopped execution at the conditioner output. The Phase 2 extractor ran independently with the same sample and checkpoint. Both branches ran on physical GPU 1. Every compared tensor was `torch.float32`.

| Tensor | N28 `7100-zero-riscy-a-1-c2-u0.7-m1-p4-f0` | N14 Vortex-small layout A | N28 / N14 `max_abs_diff` |
| --- | --- | --- | ---: |
| raw | `[1,10,256,256]` | `[1,11,256,256]` | 0 / 0 |
| c64 | `[1,128,64,64]` | `[1,128,64,64]` | 0 / 0 |
| c32 | `[1,256,32,32]` | `[1,256,32,32]` | 0 / 0 |
| c16 | `[1,512,16,16]` | `[1,512,16,16]` | 0 / 0 |

The tolerance was `max_abs_diff < 1e-5`. Both tests confirmed evaluation mode and frozen conditioner parameters.

## 4. GPU 1 smoke tests

### N28 · 80 updates per configuration

All four runs used `7100-zero-riscy-a-1-c2-u0.7-m1-p4-f0`, the exact Phase 1 weak connected-component split, seed 42, width 32, two graph layers, Adam at 0.001, 4,096-edge chunks and masked Huber with `log1p(delay_ns/0.0010499999625608325)`. The **17,349 train / 5,406 validation arcs** share zero pins and drivers. Each run used `zero_policy=keep`. Group B matched the Phase 1 log1p loss history and decompressed prediction export byte for byte.

| Configuration | Train loss step 1 | Step 20 | Step 40 | Step 60 | Step 80 | Val MAE (ns) | Val RMSE (ns) | Val R² | Top 1% recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B · `graph_only` | 0.471852 | 0.345568 | 0.122369 | 0.040915 | 0.034004 | 0.000999064 | 0.002724054 | 0.803506 | 32/55 |
| C · `raw_raster` | 0.470456 | 0.298173 | 0.097348 | 0.037207 | 0.032356 | 0.000963644 | 0.002594097 | 0.821807 | 32/55 |
| D · `c64` | 0.470400 | 0.303037 | 0.095616 | 0.044486 | 0.034900 | 0.000983712 | 0.002591923 | 0.822105 | 30/55 |
| D · `c64,c32,c16` | 0.470925 | 0.274605 | 0.068830 | 0.039010 | 0.030754 | 0.001002723 | 0.002698537 | 0.807170 | 35/55 |

Every trajectory was finite, and all four achieved their lowest validation loss at step 80. The final training loss was 92.58–93.47% below step 1. The independent verifier read each `per_arc_predictions.csv.gz` and recomputed seven scopes, including each delay column, long wires and high fanout. The largest absolute difference against both JSON and CSV metrics was **2.22e-16**, within `atol=1e-6`. These four outcomes measure pipeline behavior on one post-route graph. Held-out layout generalization remains unmeasured.

| Configuration | Graph forward train / eval (s) | Arc sampling train / eval (s) | End-to-end train / eval (s) | Allocated peak train / eval (MiB) | Reserved peak train / eval (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| B | 1.257 / 0.392 | — | 10.237 / 5.105 | 168.68 / 43.93 | 196 / 64 |
| C | 1.175 / 0.380 | 0.267 / 0.023 | 10.339 / 5.072 | 171.73 / 46.49 | 196 / 64 |
| D · `c64` | 1.129 / 0.455 | 0.278 / 0.024 | 11.061 / 5.556 | 246.64 / 113.63 | 294 / 132 |
| D · all scales | 1.176 / 0.697 | 1.004 / 0.026 | 12.139 / 5.875 | 698.13 / 571.69 | 770 / 602 |

Train-phase graph and sampling times are sums across 80 train and validation passes. Evaluation covers the saved checkpoint’s 5,406 validation arcs in a separate process. Group C preprocessed the raster in 11.60 ms for training and 8.85 ms for evaluation. The cold `c64` run loaded the conditioner model in 298.42 ms, extracted all residuals in **184.31 ms** and wrote a **3,672,417-byte** cache entry in 26.35 ms. Its evaluation loaded the same entry in **8.21 ms**. The all-scale run reused that file in **11.46 ms** for training and **4.26 ms** for evaluation with zero further extractions. Checkpoint metadata and fingerprinting took 0.43–0.45 s per D process and are included in end-to-end times. The cold extraction stage peaked at 74.81 MiB allocated. Peak memory in the table uses the PyTorch CUDA allocator.

### N14 · one forward/backward update per configuration

Layout A remained in the original validation split. This diagnostic partitioned its 304,945 route arcs by weak connected component using seed 42. The sampled groups yielded **4,887 update arcs and 1,410 evaluation arcs**, with zero shared pins or drivers. Both configurations used the verified physical pin frame, four delay columns, the same split, `zero_policy=keep` and the fitted log1p scale `0.001891499967314303 ns`. Each backward pass produced finite gradients and a maximum parameter change of approximately 0.001.

| Configuration | Update loss | Held-out MAE (ns) | RMSE (ns) | R² | Top 1% recall | Absolute export recompute error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| C · 11 raw channels | 0.871342 | 0.01014913 | 0.01778906 | −0.482476 | 0/15 | 1.78e-15 |
| D · `c64,c32,c16` | 0.870327 | 0.01014703 | 0.01778785 | −0.482275 | 0/15 | 4.44e-16 |

The D run took 110.86 ms for frozen extraction and 23.12 ms to write its 3,672,417-byte cache entry. The graph-forward totals were 0.377 s for C and 0.0085 s for D, with corresponding arc sampling totals of 0.0254 s and 0.0043 s. C ran first in the same process and its timings include first-use GPU overhead. End-to-end per-model wall time after the shared layout load was 3.433 s for C and 1.024 s for D. Respective allocator peaks were **100.03 / 108 MiB** and **633.84 / 660 MiB** allocated / reserved. The single update and negative R² are recorded as checks of data flow, gradients and metrics.

### GPU and repository verification

All CUDA commands exported `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1`. Logical `cuda:0` mapped to the NVIDIA RTX PRO 6000 on physical GPU 1 at PCI `A8:00.0` in PyTorch `2.7.1+cu128`. Across 170 N28 and 42 successful N14 `nvidia-smi` snapshots, all registered compute jobs were observed on GPU 1 and no compute process was observed on GPU 0. The N14 equivalence invocation was retried after correcting the verifier to pass the N14 sampler's extra `z_clip` argument. Its nine first-attempt snapshots also showed zero GPU 0 compute. The largest sampled per-process GPU 1 memory in the successful runs was **1,512 MiB**, during the N28 multiscale training run. That figure includes process-level CUDA overhead measured by `nvidia-smi`.

The final `git diff --exit-code HEAD --` returned **0**. A targeted diff covering `data/splits/`, `ckpts/`, `reproduction/test_eval/` and the prior Phase 0 and Phase 1 directories also returned 0. Phase 2 code is under `src/timing/` and audit and run artifacts are under `reproduction/timing/`. The only downloaded dataset payloads were the two verified archives and the three selected CLDRoute N14 feature files.

## 5. Phase 3 decision and artifacts

**Go for bounded Phase 3 data verification. No-go for the full N14 timing download and formal multi-seed training at this point.** The validation pilot establishes staged graph coverage for one family, a consistent raster axis direction on three layouts, and compatibility with the frozen N14 conditioner. N14 remains the candidate for experiments using the original design-family splits.

Before authorizing the full transfer, obtain staged member indexes or targeted complete examples from N14 train, the other validation family and held-out test families. Join their exact IDs to the congestion feature index and confirm usable family coverage on the common intersection. Establish the `pin_positions` extraction stage and the DEF/grid resize frame on matched layouts, including a nonconstant macro-mask check where available. Confirm which GR/eGR control channels are available at the proposed inference stage. Map placement or early-routing graph arcs to route labels with named driver/sink and net identity, accounting for dropped and added arcs. The observed placement-to-route topology differences make a basename join alone insufficient for that experiment. Resolve the treatment of zero-delay labels and filler-variant duplicates before freezing protocol and seeds. With those checks satisfied, the next formal experiment can compare B, C and both D settings on the same layout/arc intersection with at least three preregistered seeds. [Implementation plan](../../CLDRoute_延时预测扩展实施方案.md) · [Phase 0](phase0_feasibility_report.md) · [Phase 1](phase1_proto_report.md)

The following paths are relative to `/home/yxwang1/AIPnR/CLDRoute` on `gpu03`.

| Artifact | Evidence |
| --- | --- |
| `reproduction/timing/n14_verify/vortex_small_manifest.csv` | Exact 96-layout archive, original split and released raster join |
| `reproduction/timing/n14_verify/archive_summary.json` and `*_members.csv` | LFS sizes and hashes, member counts, coverage by stage/filler variant, graph information headers |
| `reproduction/timing/n14_verify/layout_coordinate_audit.json` | Three pilots, per-stage arc and pin statistics, complete orientation scores and asset hashes |
| `reproduction/timing/n14_verify/vortex_small_pilot_manifest.csv` | Extracted route triplets and raster/coordinate provenance for the three layouts |
| `reproduction/timing/phase2/checkpoint_audit.json` | Original/localized checkpoint metadata, config and weight equality |
| `reproduction/timing/phase2/n28/` and `n14/` | Equivalence and spike proofs, loss and metric exports, jobs, stage timings and GPU monitoring |
| `reproduction/timing/phase2/cache/` | One verified 3,672,417-byte frozen conditioner cache per technology pilot |
| `reproduction/timing/phase2/verification.json` | Independent metric errors, Phase 1 split/hash comparison, GPU attribution, Git exit status and source hashes |
