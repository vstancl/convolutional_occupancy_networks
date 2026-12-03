# H5-K1-128: ray decoders at 64^2 and 128^2 planes

Evaluation: val (first 200 shapes, all rays). Rows: the setting of training, except occfrac_128, which is the grid selection (binarize, K1-1b). Ceilings are gate B (no network), not the evaluation shapes.

## Verdict

**HOLDS** at 120000: R128 >= R64/2 and M(hits_8, 128^2) > M(hits_8, 64^2)

- R64 = M(hits_8, 64^2) / M(occfrac_128, 64^2) = 0.03058 / 0.00338 = **9.04**
- R128 = M(hits_8, 128^2) / M(occfrac_128, 128^2) = 0.04124 / 0.00708 = **5.83**
- hit ratio in band (both 128^2 runs): {'hits_8_128': True, 'occfrac_128_128': True}

| condition | value | threshold | holds |
|---|---|---|---|
| R128_ge_R64_over_2 | 5.82627 | 4.52094 | True |
| M_hits_128_gt_M_hits_64 | 0.04124 | 0.03058 | True |
| R128_lt_2_VANISHES | 5.82627 | 2.00000 | False |

Rule (fixed): M = walls+gaps with L/h < 1, both ends matched at delta 0.002. R = M(hits_8)/M(occfrac_128) at the same resolution. INVALID if a 128^2 run is out of band. HOLDS: R128 >= R64/2 AND M(hits_8, 128^2) > M(hits_8, 64^2). VANISHES: R128 < 2. Otherwise UNDECIDED. Checkpoint 120000 decides; 40000 and 80000 are descriptive.

## R per checkpoint (descriptive)

| ckpt | R64 | R128 | M hits_8 64^2 | M hits_8 128^2 |
|---|---|---|---|---|
| 40000 | 9.31 | 5.38 | 0.0192 | 0.0263 |
| 80000 | 11.04 | 5.21 | 0.0313 | 0.0356 |
| 120000 | 9.04 | 5.83 | 0.0306 | 0.0412 |

## Results per decoder and resolution

| decoder | planes | run | ckpt | ordinary recall 0.002 (up) | ordinary median (down) | M L/h<1 (up) | weighted thin recall L/h<1 (up) | precision (up) | hit ratio (in band) | F1 0.002 (up) | setting |
|---|---|---|---|---|---|---|---|---|---|---|---|
| hits_8 | 64^2 | hits_8 | 40000 | 0.1341 | 0.00931 | 0.0192 | 0.1019 | 0.1293 | 0.925 (yes) | 0.1243 | thr=0.6 |
| hits_8 | 64^2 | hits_8 | 80000 | 0.1721 | 0.00718 | 0.0313 | 0.1296 | 0.1587 | 0.961 (yes) | 0.1555 | thr=0.6 |
| hits_8 | 64^2 | hits_8 | 120000 | 0.1976 | 0.00622 | 0.0306 | 0.1294 | 0.1815 | 0.942 (yes) | 0.1761 | thr=0.6 |
| hits_8 | 128^2 | K1_128_hits_8_p128 | 40000 | 0.1267 | 0.01044 | 0.0263 | 0.1172 | 0.1247 | 0.935 (yes) | 0.1205 | thr=0.6 |
| hits_8 | 128^2 | K1_128_hits_8_p128 | 80000 | 0.1623 | 0.00774 | 0.0356 | 0.1380 | 0.1561 | 0.944 (yes) | 0.1516 | thr=0.6 |
| hits_8 | 128^2 | K1_128_hits_8_p128 | 120000 | 0.1890 | 0.00663 | 0.0412 | 0.1493 | 0.1766 | 0.956 (yes) | 0.1727 | thr=0.6 |
| occfrac_128 | 64^2 | occfrac_128 | 40000 | 0.1917 | 0.00702 | 0.0021 | 0.0464 | 0.1644 | 0.884 (yes) | 0.1543 | binarize |
| occfrac_128 | 64^2 | occfrac_128 | 80000 | 0.2442 | 0.00535 | 0.0028 | 0.0567 | 0.2057 | 0.900 (yes) | 0.1948 | binarize |
| occfrac_128 | 64^2 | occfrac_128 | 120000 | 0.2642 | 0.00494 | 0.0034 | 0.0605 | 0.2203 | 0.908 (yes) | 0.2096 | binarize |
| occfrac_128 | 128^2 | K1_128_occfrac_128_p128 | 40000 | 0.2555 | 0.00514 | 0.0049 | 0.0628 | 0.1937 | 1.008 (yes) | 0.1945 | binarize |
| occfrac_128 | 128^2 | K1_128_occfrac_128_p128 | 80000 | 0.3311 | 0.00368 | 0.0068 | 0.0733 | 0.2509 | 1.002 (yes) | 0.2512 | binarize |
| occfrac_128 | 128^2 | K1_128_occfrac_128_p128 | 120000 | 0.3677 | 0.00321 | 0.0071 | 0.0722 | 0.2812 | 0.985 (yes) | 0.2791 | binarize |
| points_strong | 64^2 | points_strong | 40000 | 0.2231 | 0.00615 | 0.0019 | 0.0476 | 0.1915 | 0.873 (yes) | 0.1785 | iso=0.5 |
| points_strong | 64^2 | points_strong | 80000 | 0.2719 | 0.00480 | 0.0021 | 0.0530 | 0.2395 | 0.846 (yes) | 0.2195 | iso=0.5 |
| points_strong | 64^2 | points_strong | 120000 | 0.2911 | 0.00443 | 0.0029 | 0.0606 | 0.2485 | 0.877 (yes) | 0.2322 | iso=0.5 |
| points_strong | 128^2 | K2_5_points_strong_p128 | 40000 | 0.3077 | 0.00423 | 0.0064 | 0.0757 | 0.2195 | 1.067 (yes) | 0.2266 | iso=0.5 |
| points_strong | 128^2 | K2_5_points_strong_p128 | 80000 | 0.3807 | 0.00312 | 0.0085 | 0.0809 | 0.2764 | 1.042 (yes) | 0.2820 | iso=0.5 |
| points_strong | 128^2 | K2_5_points_strong_p128 | 120000 | 0.4165 | 0.00271 | 0.0104 | 0.0882 | 0.3004 | 1.049 (yes) | 0.3076 | iso=0.5 |
| points_mix_a (descriptive) | 128^2 | K2_4_points_mix_a_p128 | 40000 | 0.2930 | 0.00448 | 0.0065 | 0.0881 | 0.2096 | 1.089 (yes) | 0.2185 | iso=0.5 |
| points_mix_a (descriptive) | 128^2 | K2_4_points_mix_a_p128 | 80000 | 0.3683 | 0.00325 | 0.0098 | 0.1042 | 0.2643 | 1.081 (yes) | 0.2746 | iso=0.5 |
| points_mix_a (descriptive) | 128^2 | K2_4_points_mix_a_p128 | 120000 | 0.4058 | 0.00281 | 0.0108 | 0.1100 | 0.2930 | 1.069 (yes) | 0.3027 | iso=0.5 |

## Representation ceilings (gate B, no network)

| representation | M (up) | F1 0.002 (up) | source |
|---|---|---|---|
| hits_8 | 0.8640 | 0.9870 | h5/results/figures/k1/g4_table.md, row 'ceiling hits_8 (= hits_8_plane)' (gate B; M and F1 as printed) |
| occfrac_128 | 0.1130 | 0.9284 | h5/results/k1_1/occfrac_ceiling.json, reps.occfrac_128_bin['0.002'] (binarize; walls_gaps_pooled_L_lt_1 and f1) |
| points_strong | 0.9900 | 0.9990 | h5/results/figures/k1/g4_table.md, row 'ceiling points_512' (gate B; M and F1 as printed) |

No ordinary-recall ceiling is on file for any representation, so the ordinary-recall panel has none.
