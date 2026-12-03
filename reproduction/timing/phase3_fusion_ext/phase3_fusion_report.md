# CLDRoute Phase 3 fusion extension

Training used 256 layouts, checkpoint selection used 48 layouts, and the test used 35 layouts. All primary comparisons pair the route-to-route results for seeds 17, 42 and 2026.

For each metric, the three paired seed differences are averaged within each layout. The 95% percentile intervals use 20,000 paired layout draws with seed 42026. A win favors the left arm when MAE or RMSE decreases or R² or recall increases.

## Primary paired comparisons

| Paired comparison | Metric | Mean delta | 95% interval | Wins / layouts | Ties |
| --- | --- | --- | --- | --- | --- |
| D_c64_proj - B | MAE ps | -0.1171 | [-0.1303, -0.1042] | 35/35 | 0 |
| D_c64_proj - B | RMSE ps | -0.3828 | [-0.4536, -0.3135] | 35/35 | 0 |
| D_c64_proj - B | R² | 0.0117 | [0.0096, 0.0139] | 35/35 | 0 |
| D_c64_proj - B | Top-1% recall | 0.0197 | [0.0140, 0.0255] | 30/35 | 0 |
| D_c64_proj - C | MAE ps | 0.0750 | [0.0621, 0.0879] | 1/35 | 0 |
| D_c64_proj - C | RMSE ps | 0.2942 | [0.2323, 0.3543] | 3/35 | 0 |
| D_c64_proj - C | R² | -0.0084 | [-0.0103, -0.0065] | 4/35 | 0 |
| D_c64_proj - C | Top-1% recall | -0.0182 | [-0.0234, -0.0131] | 4/35 | 0 |
| D_c64_proj - D_c64 | MAE ps | -0.2410 | [-0.2624, -0.2201] | 35/35 | 0 |
| D_c64_proj - D_c64 | RMSE ps | -0.8514 | [-0.9109, -0.7886] | 35/35 | 0 |
| D_c64_proj - D_c64 | R² | 0.0269 | [0.0250, 0.0288] | 35/35 | 0 |
| D_c64_proj - D_c64 | Top-1% recall | -0.0321 | [-0.0375, -0.0269] | 1/35 | 0 |
| D_c64_proj - D_all | MAE ps | -0.2191 | [-0.2380, -0.2002] | 35/35 | 0 |
| D_c64_proj - D_all | RMSE ps | -0.8046 | [-0.8869, -0.7250] | 35/35 | 0 |
| D_c64_proj - D_all | R² | 0.0250 | [0.0226, 0.0275] | 35/35 | 0 |
| D_c64_proj - D_all | Top-1% recall | 0.0193 | [0.0136, 0.0246] | 31/35 | 0 |
| CD_c64 - B | MAE ps | -0.1172 | [-0.1366, -0.0979] | 35/35 | 0 |
| CD_c64 - B | RMSE ps | -0.4097 | [-0.4927, -0.3302] | 34/35 | 0 |
| CD_c64 - B | R² | 0.0123 | [0.0099, 0.0148] | 34/35 | 0 |
| CD_c64 - B | Top-1% recall | 0.0338 | [0.0296, 0.0380] | 35/35 | 0 |
| CD_c64 - C | MAE ps | 0.0749 | [0.0607, 0.0898] | 1/35 | 0 |
| CD_c64 - C | RMSE ps | 0.2673 | [0.2137, 0.3204] | 2/35 | 0 |
| CD_c64 - C | R² | -0.0078 | [-0.0095, -0.0062] | 2/35 | 0 |
| CD_c64 - C | Top-1% recall | -0.0041 | [-0.0086, 0.0005] | 12/35 | 1 |
| CD_c64 - D_c64 | MAE ps | -0.2411 | [-0.2579, -0.2245] | 35/35 | 0 |
| CD_c64 - D_c64 | RMSE ps | -0.8783 | [-0.9400, -0.8160] | 35/35 | 0 |
| CD_c64 - D_c64 | R² | 0.0275 | [0.0256, 0.0295] | 35/35 | 0 |
| CD_c64 - D_c64 | Top-1% recall | -0.0181 | [-0.0234, -0.0130] | 5/35 | 0 |
| CD_c64 - D_all | MAE ps | -0.2192 | [-0.2393, -0.1991] | 35/35 | 0 |
| CD_c64 - D_all | RMSE ps | -0.8315 | [-0.9168, -0.7477] | 35/35 | 0 |
| CD_c64 - D_all | R² | 0.0256 | [0.0230, 0.0281] | 35/35 | 0 |
| CD_c64 - D_all | Top-1% recall | 0.0334 | [0.0279, 0.0388] | 34/35 | 0 |
| CD_c64_proj - B | MAE ps | -0.3095 | [-0.3296, -0.2899] | 35/35 | 0 |
| CD_c64_proj - B | RMSE ps | -1.3064 | [-1.3922, -1.2263] | 35/35 | 0 |
| CD_c64_proj - B | R² | 0.0392 | [0.0369, 0.0417] | 35/35 | 0 |
| CD_c64_proj - B | Top-1% recall | 0.0330 | [0.0268, 0.0394] | 34/35 | 0 |
| CD_c64_proj - C | MAE ps | -0.1173 | [-0.1325, -0.1020] | 34/35 | 0 |
| CD_c64_proj - C | RMSE ps | -0.6294 | [-0.6915, -0.5677] | 35/35 | 0 |
| CD_c64_proj - C | R² | 0.0190 | [0.0173, 0.0208] | 35/35 | 0 |
| CD_c64_proj - C | Top-1% recall | -0.0049 | [-0.0087, -0.0010] | 11/35 | 0 |
| CD_c64_proj - D_c64 | MAE ps | -0.4333 | [-0.4638, -0.4029] | 35/35 | 0 |
| CD_c64_proj - D_c64 | RMSE ps | -1.7751 | [-1.8685, -1.6825] | 35/35 | 0 |
| CD_c64_proj - D_c64 | R² | 0.0544 | [0.0515, 0.0573] | 35/35 | 0 |
| CD_c64_proj - D_c64 | Top-1% recall | -0.0189 | [-0.0252, -0.0122] | 5/35 | 0 |
| CD_c64_proj - D_all | MAE ps | -0.4115 | [-0.4338, -0.3886] | 35/35 | 0 |
| CD_c64_proj - D_all | RMSE ps | -1.7282 | [-1.8179, -1.6388] | 35/35 | 0 |
| CD_c64_proj - D_all | R² | 0.0525 | [0.0499, 0.0550] | 35/35 | 0 |
| CD_c64_proj - D_all | Top-1% recall | 0.0326 | [0.0259, 0.0392] | 33/35 | 0 |
| CD_c64_ft - B | MAE ps | -0.2782 | [-0.2999, -0.2577] | 35/35 | 0 |
| CD_c64_ft - B | RMSE ps | -0.9977 | [-1.1058, -0.8930] | 35/35 | 0 |
| CD_c64_ft - B | R² | 0.0301 | [0.0270, 0.0333] | 35/35 | 0 |
| CD_c64_ft - B | Top-1% recall | 0.0402 | [0.0311, 0.0492] | 31/35 | 0 |
| CD_c64_ft - C | MAE ps | -0.0860 | [-0.1016, -0.0710] | 34/35 | 0 |
| CD_c64_ft - C | RMSE ps | -0.3207 | [-0.3910, -0.2534] | 33/35 | 0 |
| CD_c64_ft - C | R² | 0.0099 | [0.0079, 0.0120] | 33/35 | 0 |
| CD_c64_ft - C | Top-1% recall | 0.0023 | [-0.0034, 0.0078] | 22/35 | 0 |
| CD_c64_ft - D_c64 | MAE ps | -0.4020 | [-0.4251, -0.3799] | 35/35 | 0 |
| CD_c64_ft - D_c64 | RMSE ps | -1.4664 | [-1.5296, -1.4064] | 35/35 | 0 |
| CD_c64_ft - D_c64 | R² | 0.0453 | [0.0435, 0.0472] | 35/35 | 0 |
| CD_c64_ft - D_c64 | Top-1% recall | -0.0117 | [-0.0181, -0.0052] | 9/35 | 0 |
| CD_c64_ft - D_all | MAE ps | -0.3802 | [-0.3983, -0.3620] | 35/35 | 0 |
| CD_c64_ft - D_all | RMSE ps | -1.4195 | [-1.4955, -1.3372] | 35/35 | 0 |
| CD_c64_ft - D_all | R² | 0.0433 | [0.0410, 0.0455] | 35/35 | 0 |
| CD_c64_ft - D_all | Top-1% recall | 0.0398 | [0.0305, 0.0484] | 31/35 | 0 |
| E_cd_gen - B | MAE ps | -0.2385 | [-0.2572, -0.2189] | 35/35 | 0 |
| E_cd_gen - B | RMSE ps | -0.9344 | [-1.0148, -0.8560] | 35/35 | 0 |
| E_cd_gen - B | R² | 0.0275 | [0.0253, 0.0298] | 35/35 | 0 |
| E_cd_gen - B | Top-1% recall | 0.0571 | [0.0498, 0.0644] | 35/35 | 0 |
| E_cd_gen - C | MAE ps | -0.0463 | [-0.0622, -0.0298] | 31/35 | 0 |
| E_cd_gen - C | RMSE ps | -0.2574 | [-0.3228, -0.1967] | 32/35 | 0 |
| E_cd_gen - C | R² | 0.0074 | [0.0056, 0.0093] | 32/35 | 0 |
| E_cd_gen - C | Top-1% recall | 0.0192 | [0.0137, 0.0243] | 32/35 | 0 |
| E_cd_gen - D_c64 | MAE ps | -0.3623 | [-0.3803, -0.3450] | 35/35 | 0 |
| E_cd_gen - D_c64 | RMSE ps | -1.4030 | [-1.4696, -1.3350] | 35/35 | 0 |
| E_cd_gen - D_c64 | R² | 0.0427 | [0.0406, 0.0448] | 35/35 | 0 |
| E_cd_gen - D_c64 | Top-1% recall | 0.0052 | [0.0007, 0.0096] | 22/35 | 0 |
| E_cd_gen - D_all | MAE ps | -0.3405 | [-0.3608, -0.3202] | 35/35 | 0 |
| E_cd_gen - D_all | RMSE ps | -1.3562 | [-1.4499, -1.2666] | 35/35 | 0 |
| E_cd_gen - D_all | R² | 0.0408 | [0.0382, 0.0435] | 35/35 | 0 |
| E_cd_gen - D_all | Top-1% recall | 0.0567 | [0.0503, 0.0627] | 35/35 | 0 |
| CD_c64_proj - CD_c64 | MAE ps | -0.1923 | [-0.2121, -0.1718] | 35/35 | 0 |
| CD_c64_proj - CD_c64 | RMSE ps | -0.8968 | [-0.9648, -0.8247] | 35/35 | 0 |
| CD_c64_proj - CD_c64 | R² | 0.0269 | [0.0247, 0.0290] | 35/35 | 0 |
| CD_c64_proj - CD_c64 | Top-1% recall | -0.0008 | [-0.0056, 0.0040] | 15/35 | 0 |
| CD_c64_ft - CD_c64_proj | MAE ps | 0.0313 | [0.0109, 0.0514] | 10/35 | 0 |
| CD_c64_ft - CD_c64_proj | RMSE ps | 0.3087 | [0.2124, 0.4020] | 5/35 | 0 |
| CD_c64_ft - CD_c64_proj | R² | -0.0091 | [-0.0119, -0.0063] | 5/35 | 0 |
| CD_c64_ft - CD_c64_proj | Top-1% recall | 0.0072 | [0.0012, 0.0130] | 23/35 | 0 |
| E_cd_gen - CD_c64_proj | MAE ps | 0.0710 | [0.0507, 0.0910] | 3/35 | 0 |
| E_cd_gen - CD_c64_proj | RMSE ps | 0.3721 | [0.3062, 0.4344] | 2/35 | 0 |
| E_cd_gen - CD_c64_proj | R² | -0.0117 | [-0.0135, -0.0097] | 2/35 | 0 |
| E_cd_gen - CD_c64_proj | Top-1% recall | 0.0241 | [0.0190, 0.0290] | 32/35 | 0 |

## Seed 42 spatial alignment

Each shuffled evaluation uses the aligned checkpoint and rolls all selected spatial maps by the same normalized offset within a layout.

| Paired comparison | Metric | Mean delta | 95% interval | Wins / layouts | Ties |
| --- | --- | --- | --- | --- | --- |
| CD_c64_proj - CD_c64_proj_shuffled | MAE ps | -0.2629 | [-0.2859, -0.2405] | 35/35 | 0 |
| CD_c64_proj - CD_c64_proj_shuffled | RMSE ps | -0.8761 | [-0.9726, -0.7838] | 35/35 | 0 |
| CD_c64_proj - CD_c64_proj_shuffled | R² | 0.0266 | [0.0238, 0.0294] | 35/35 | 0 |
| CD_c64_proj - CD_c64_proj_shuffled | Top-1% recall | 0.0536 | [0.0447, 0.0625] | 34/35 | 0 |
| E_cd_gen - E_cd_gen_shuffled | MAE ps | -0.3512 | [-0.3824, -0.3202] | 35/35 | 0 |
| E_cd_gen - E_cd_gen_shuffled | RMSE ps | -1.1800 | [-1.2955, -1.0651] | 35/35 | 0 |
| E_cd_gen - E_cd_gen_shuffled | R² | 0.0335 | [0.0303, 0.0367] | 35/35 | 0 |
| E_cd_gen - E_cd_gen_shuffled | Top-1% recall | 0.0567 | [0.0480, 0.0656] | 35/35 | 0 |

Per-seed metrics, three-seed aggregates and individual layout deltas are available in the accompanying CSV files.
