# N14 Stage 1 data and cache verification

The coverage CSVs selected **5,080** unique training groups. Source validation found
**5,069** usable groups after 13
coherent filler substitutions. There was zero train overlap with either validation
manifest, the supplied test manifests, or the official validation and test split lists.
All eight local archive parts matched the pinned SHA-256 values.

The following groups have unusable published timing inputs in the pinned archives.
3 lack a usable route variant and 8 fail the all-stage requirement in place or CTS.
`train_manifest.csv` records these groups as `archive_invalid`.
`train_verified_manifest.csv` contains the usable inputs.

- `RISCY_freq_50_mp_1_fpu_65_fpa_2.0_p_0`
- `RISCY_freq_50_mp_1_fpu_65_fpa_2.0_p_1`
- `RISCY_freq_50_mp_1_fpu_70_fpa_1.0_p_0`
- `RISCY_freq_50_mp_1_fpu_70_fpa_1.0_p_5`
- `RISCY_freq_50_mp_2_fpu_65_fpa_1.0_p_1`
- `RISCY_freq_50_mp_2_fpu_65_fpa_1.5_p_4`
- `RISCY_freq_50_mp_3_fpu_75_fpa_1.5_p_5`
- `RISCY_freq_50_mp_3_fpu_75_fpa_1.5_p_7`
- `RISCY_freq_50_mp_3_fpu_75_fpa_2.0_p_0`
- `RISCY_freq_50_mp_4_fpu_50_fpa_1.0_p_7`
- `RISCY_freq_50_mp_4_fpu_50_fpa_1.5_p_1`

XY/no-flip won on 4,735/4,813 usable newly unpacked layouts
(98.3794%). Outside pins were 0 and clipped pins were
0 among 872,019,382 positioned endpoints. Median Spearman
was 0.74085399 for RUDY_pin and
0.60617885 for cell_density.

The layout and conditioner caches each hold 5,276 entries including
207 held-out layouts. Logical sizes are 160.119 GiB and
18.045 GiB respectively. The layout build used 12 workers
and peaked at 9.140 GiB summed RSS.
The 256-layout preprocessing maximum absolute difference was 0
across route and place. GPU 0 compute observations were 0.
The tracked-file diff against HEAD returned 0 before and after the work.

The requested 5,080-layout training smoke is pending.


## Preprocessing and context memory probes

The 5,069-layout preprocessing pass took 691.57 s,
with 9.962 GiB peak RSS and 7 open descriptors.
The streamed pass covered 5,117 layouts in 422.81 s and
peaked at 0.005 GiB CUDA allocated.
The resident pass retained 5,117 contexts in 211.31 s.
The CUDA tensors used 23.736 GiB, with
24.985 GiB tracked by the CUDA allocator.
GPU 1 peaked at 26,284 MiB during the resident probe.
The completed pass logged those values before the original allocator assertion exited.
The verification checks retained CUDA tensor bytes and records allocator overhead separately.

Historical 256-layout timings scaled by verified route arc count project
0.86 h for B,
0.98 h for C, and
1.39 h for CD_c64_proj per 15-epoch seed,
or 9.68 h for nine serial runs.
The projection includes the measured setup probes. Full-cohort epoch mmap I/O
and final evaluation are outside this historical extrapolation.
