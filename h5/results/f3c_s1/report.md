# F3c-3 evaluation: CRF heads on val 0-199, and the rule of F3c

Shapes 200 (val positions 0-199); all 3 x 128^2 rays per shape; frozen head A s1 at iteration 120000. Device cuda. Code HEAD 10e634322ca0aac7afba8cebd834a8aa809598ad. Run time 430 s. Bootstrap: 10000 paired resamples, seed 0.

## Heads

- base: head A s1, {"kappa": 0.25, "thr_pair": 0.25}, `/home/wish/PhD/data/csgbox/h5_runs/head_a_p128_wpair003_s1/model_it120000.pt`
- context: iteration 18000 (tune NLL 3.2809), beta_pair 2, beta_switch 0.5, `/home/wish/PhD/data/csgbox/h5_runs/f3c_head_a_s1/model_it18000.pt`
- grammar: iteration 6000 (tune NLL 3.7842), beta_pair 0, beta_switch 0 (default, nothing qualified), `/home/wish/PhD/data/csgbox/h5_runs/f3c_head_a_s1/model_it6000.pt`

## C0: the base, occfrac s0 and hits_8 rows against results/p2l/per_shape.npz

Status: PASS. Shapes compared: 200, shape ids equal: True. Mismatching shapes per field (empty = exact):

| row | reference row | gt_hits | dec_hits | n_ord | ord_rec | m_small | m_rec | thin | cross |
|---|---|---|---|---|---|---|---|---|---|
| base | ha1_sel | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| oc0 | oc1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| h8 | h8_sel | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

## Rule E1 (context head, F at h/2, summed counts)

| condition | value | threshold | verdict |
|---|---|---|---|
| F[0,2) context - base >= 0.02 | 0.0462 | 0.0200 | ok |
| 95 % paired bootstrap interval of F[0,2) context - base entirely above 0 | 0.0383 | 0.0000 | ok |
| F[0,1) context - base >= -0.01 | 0.0355 | -0.0100 | ok |
| ordinary recall context - occfrac s0 >= -0.02 | 0.0017 | -0.0200 | ok |
| decoded/GT context in [0.8, 1.25] | 0.8357 | [0.8, 1.25] | ok |

**E1 HOLDS**.

## Rule E2

F[1,2) context = 0.1046 (>= 0.1): ok. **E2 HOLDS**.

## Grammar head (no verdict)

- F[0,2) grammar = 0.1251; context = 0.2311; within 0.01 of the context head: no
- decoded/GT grammar 0.600, ordinary recall at 0.002 0.3170

## Main table, all rays

## Thin features at h/2

| row | decoded/GT | in band | ord recall 0.002 | R [0,1) | P [0,1) | F [0,1) | R [1,2) | P [1,2) | F [1,2) | R [0,2) | P [0,2) | F [0,2) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| head_a s1 selected (kappa 0.25, pair 0.25) | 0.898 | yes | 0.3641 | 0.2578 | 0.2247 | 0.2401 | 0.0367 | 0.0621 | 0.0462 | 0.1694 | 0.2035 | 0.1849 |
| context head (beta_pair 2, beta_switch 0.5) | 0.836 | yes | 0.3636 | 0.3515 | 0.2267 | 0.2756 | 0.0834 | 0.1402 | 0.1046 | 0.2443 | 0.2193 | 0.2311 |
| grammar head (beta_pair 0, beta_switch 0) | 0.600 | no | 0.3170 | 0.1094 | 0.3486 | 0.1666 | 0.0296 | 0.1926 | 0.0512 | 0.0775 | 0.3242 | 0.1251 |
| occfrac s1 binarize | 1.006 | yes | 0.3619 | 0.0270 | 0.0230 | 0.0248 | 0.0417 | 0.0255 | 0.0316 | 0.0328 | 0.0239 | 0.0277 |
| hits_8 s0 selected thr 0.8 | 0.945 | yes | 0.1883 | 0.1411 | 0.2565 | 0.1820 | 0.1275 | 0.1410 | 0.1339 | 0.1356 | 0.1920 | 0.1590 |

## Thin features at 0.002

| row | decoded/GT | in band | ord recall 0.002 | R [0,1) | P [0,1) | F [0,1) | R [1,2) | P [1,2) | F [1,2) | R [0,2) | P [0,2) | F [0,2) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| head_a s1 selected (kappa 0.25, pair 0.25) | 0.898 | yes | 0.3641 | 0.0970 | 0.0804 | 0.0879 | 0.0060 | 0.0168 | 0.0088 | 0.0606 | 0.0721 | 0.0658 |
| context head (beta_pair 2, beta_switch 0.5) | 0.836 | yes | 0.3636 | 0.1369 | 0.0820 | 0.1026 | 0.0145 | 0.0342 | 0.0203 | 0.0879 | 0.0778 | 0.0826 |
| grammar head (beta_pair 0, beta_switch 0) | 0.600 | no | 0.3170 | 0.0336 | 0.1046 | 0.0509 | 0.0077 | 0.0504 | 0.0133 | 0.0233 | 0.0961 | 0.0375 |
| occfrac s1 binarize | 1.006 | yes | 0.3619 | 0.0073 | 0.0056 | 0.0063 | 0.0087 | 0.0060 | 0.0071 | 0.0079 | 0.0057 | 0.0066 |
| hits_8 s0 selected thr 0.8 | 0.945 | yes | 0.1883 | 0.0416 | 0.0789 | 0.0545 | 0.0317 | 0.0330 | 0.0323 | 0.0376 | 0.0532 | 0.0441 |

## Thin features at h

| row | decoded/GT | in band | ord recall 0.002 | R [0,1) | P [0,1) | F [0,1) | R [1,2) | P [1,2) | F [1,2) | R [0,2) | P [0,2) | F [0,2) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| head_a s1 selected (kappa 0.25, pair 0.25) | 0.898 | yes | 0.3641 | 0.3685 | 0.3389 | 0.3531 | 0.0988 | 0.1581 | 0.1216 | 0.2606 | 0.3157 | 0.2855 |
| context head (beta_pair 2, beta_switch 0.5) | 0.836 | yes | 0.3636 | 0.4883 | 0.3497 | 0.4076 | 0.2203 | 0.3634 | 0.2743 | 0.3811 | 0.3509 | 0.3654 |
| grammar head (beta_pair 0, beta_switch 0) | 0.600 | no | 0.3170 | 0.1890 | 0.6135 | 0.2889 | 0.0628 | 0.4711 | 0.1108 | 0.1385 | 0.5917 | 0.2245 |
| occfrac s1 binarize | 1.006 | yes | 0.3619 | 0.0650 | 0.0595 | 0.0621 | 0.1179 | 0.0749 | 0.0916 | 0.0862 | 0.0652 | 0.0742 |
| hits_8 s0 selected thr 0.8 | 0.945 | yes | 0.1883 | 0.2912 | 0.4862 | 0.3643 | 0.3298 | 0.3930 | 0.3586 | 0.3067 | 0.4346 | 0.3596 |

## 5a. Paired bootstrap (F, difference), 95 % percentile interval

| comparison | point | 2.5 % | 97.5 % | NaN resamples |
|---|---|---|---|---|
| F[0,2) context - base | 0.0462 | 0.0383 | 0.0549 | 0 |
| F[0,1) context - base | 0.0355 | 0.0263 | 0.0454 | 0 |
| F[1,2) context - base | 0.0584 | 0.0422 | 0.0755 | 0 |
| F[0,1) context - hits_8 | 0.0936 | 0.0677 | 0.1182 | 0 |
| F[1,2) context - hits_8 | -0.0293 | -0.0501 | -0.0084 | 0 |
| F[0,2) context - hits_8 | 0.0722 | 0.0399 | 0.1021 | 0 |
| F[0,1) grammar - base | -0.0736 | -0.1076 | -0.0344 | 0 |
| F[1,2) grammar - base | 0.0051 | -0.0050 | 0.0188 | 0 |
| F[0,2) grammar - base | -0.0598 | -0.0880 | -0.0296 | 0 |
| F[0,1) grammar - hits_8 | -0.0154 | -0.0352 | 0.0064 | 0 |
| F[1,2) grammar - hits_8 | -0.0826 | -0.1020 | -0.0598 | 0 |
| F[0,2) grammar - hits_8 | -0.0339 | -0.0505 | -0.0166 | 0 |

## 5b. Concentration (h/2, bin [0,1))

| row | share top 1 | top 2 | top 5 | top 10 | F all | F without top 5 by GT | F without top 10 by GT | per-shape F median | per-shape F mean | shapes >= 100 GT |
|---|---|---|---|---|---|---|---|---|---|---|
| head_a s1 selected (kappa 0.25, pair 0.25) | 11.6 % | 20.1 % | 42.6 % | 62.2 % | 0.2401 | 0.1939 | 0.1618 | 0.0794 | 0.1096 | 158 |
| context head (beta_pair 2, beta_switch 0.5) | 9.3 % | 17.1 % | 37.5 % | 58.1 % | 0.2756 | 0.2308 | 0.1989 | 0.1266 | 0.1560 | 158 |
| grammar head (beta_pair 0, beta_switch 0) | 9.3 % | 15.6 % | 30.5 % | 53.3 % | 0.1666 | 0.1591 | 0.1476 | 0.0671 | 0.1087 | 158 |
| occfrac s1 binarize | 7.2 % | 12.8 % | 24.4 % | 37.0 % | 0.0248 | 0.0251 | 0.0242 | 0.0188 | 0.0269 | 158 |
| hits_8 s0 selected thr 0.8 | 7.6 % | 14.9 % | 34.2 % | 55.9 % | 0.1820 | 0.1596 | 0.1386 | 0.0253 | 0.0811 | 158 |

## 5c. Recall at h/2 of thin walls and gaps, in one cell against across a cell boundary

| row | L/h bin | GT in one cell | recall in one cell | GT across | recall across |
|---|---|---|---|---|---|
| head_a s1 selected (kappa 0.25, pair 0.25) | [0,0.5) | 203192 | 0.3408 | 110958 | 0.3430 |
| head_a s1 selected (kappa 0.25, pair 0.25) | [0.5,1) | 108528 | 0.2294 | 304292 | 0.1815 |
| head_a s1 selected (kappa 0.25, pair 0.25) | [1,2) | 0 | n/a | 484388 | 0.0367 |
| context head (beta_pair 2, beta_switch 0.5) | [0,0.5) | 203192 | 0.4391 | 110958 | 0.4465 |
| context head (beta_pair 2, beta_switch 0.5) | [0.5,1) | 108528 | 0.2904 | 304292 | 0.2803 |
| context head (beta_pair 2, beta_switch 0.5) | [1,2) | 0 | n/a | 484388 | 0.0834 |
| grammar head (beta_pair 0, beta_switch 0) | [0,0.5) | 203192 | 0.0927 | 110958 | 0.1489 |
| grammar head (beta_pair 0, beta_switch 0) | [0.5,1) | 108528 | 0.0751 | 304292 | 0.1185 |
| grammar head (beta_pair 0, beta_switch 0) | [1,2) | 0 | n/a | 484388 | 0.0296 |
| occfrac s1 binarize | [0,0.5) | 203192 | 0.0209 | 110958 | 0.0037 |
| occfrac s1 binarize | [0.5,1) | 108528 | 0.0452 | 304292 | 0.0330 |
| occfrac s1 binarize | [1,2) | 0 | n/a | 484388 | 0.0417 |
| hits_8 s0 selected thr 0.8 | [0,0.5) | 203192 | 0.1451 | 110958 | 0.1383 |
| hits_8 s0 selected thr 0.8 | [0.5,1) | 108528 | 0.1260 | 304292 | 0.1447 |
| hits_8 s0 selected thr 0.8 | [1,2) | 0 | n/a | 484388 | 0.1275 |

## Shape 10056 (val position 56): thin counts at h/2 and at 0.002 and h

| row | tolerance | bin | n_gt | n_gt_recalled | n_dec | n_dec_correct | n_dec_ignored |
|---|---|---|---|---|---|---|---|
| head_a s1 selected (kappa 0.25, pair 0.25) | 0.002 | [0,1) | 26668 | 6150 | 38673 | 6150 | 30 |
| head_a s1 selected (kappa 0.25, pair 0.25) | 0.002 | [1,2) | 383 | 4 | 996 | 8 | 1 |
| head_a s1 selected (kappa 0.25, pair 0.25) | h/2 | [0,1) | 26668 | 13134 | 38613 | 13110 | 90 |
| head_a s1 selected (kappa 0.25, pair 0.25) | h/2 | [1,2) | 383 | 26 | 987 | 59 | 10 |
| head_a s1 selected (kappa 0.25, pair 0.25) | h | [0,1) | 26668 | 17681 | 38526 | 17617 | 177 |
| head_a s1 selected (kappa 0.25, pair 0.25) | h | [1,2) | 383 | 98 | 971 | 170 | 26 |
| context head (beta_pair 2, beta_switch 0.5) | 0.002 | [0,1) | 26668 | 7059 | 43528 | 7057 | 31 |
| context head (beta_pair 2, beta_switch 0.5) | 0.002 | [1,2) | 383 | 8 | 832 | 12 | 5 |
| context head (beta_pair 2, beta_switch 0.5) | h/2 | [0,1) | 26668 | 14801 | 43447 | 14788 | 112 |
| context head (beta_pair 2, beta_switch 0.5) | h/2 | [1,2) | 383 | 29 | 823 | 46 | 14 |
| context head (beta_pair 2, beta_switch 0.5) | h | [0,1) | 26668 | 18222 | 43304 | 18241 | 255 |
| context head (beta_pair 2, beta_switch 0.5) | h | [1,2) | 383 | 131 | 800 | 121 | 37 |
| grammar head (beta_pair 0, beta_switch 0) | 0.002 | [0,1) | 26668 | 834 | 13460 | 832 | 5 |
| grammar head (beta_pair 0, beta_switch 0) | 0.002 | [1,2) | 383 | 2 | 1568 | 6 | 4 |
| grammar head (beta_pair 0, beta_switch 0) | h/2 | [0,1) | 26668 | 4054 | 13429 | 3937 | 36 |
| grammar head (beta_pair 0, beta_switch 0) | h/2 | [1,2) | 383 | 22 | 1554 | 143 | 18 |
| grammar head (beta_pair 0, beta_switch 0) | h | [0,1) | 26668 | 7347 | 13364 | 7008 | 101 |
| grammar head (beta_pair 0, beta_switch 0) | h | [1,2) | 383 | 64 | 1536 | 416 | 36 |
| occfrac s1 binarize | 0.002 | [0,1) | 26668 | 107 | 6575 | 95 | 7 |
| occfrac s1 binarize | 0.002 | [1,2) | 383 | 4 | 3661 | 16 | 2 |
| occfrac s1 binarize | h/2 | [0,1) | 26668 | 500 | 6562 | 416 | 20 |
| occfrac s1 binarize | h/2 | [1,2) | 383 | 19 | 3647 | 104 | 16 |
| occfrac s1 binarize | h | [0,1) | 26668 | 1024 | 6516 | 760 | 66 |
| occfrac s1 binarize | h | [1,2) | 383 | 51 | 3590 | 306 | 73 |
| hits_8 s0 selected thr 0.8 | 0.002 | [0,1) | 26668 | 1747 | 8507 | 1670 | 4 |
| hits_8 s0 selected thr 0.8 | 0.002 | [1,2) | 383 | 6 | 5373 | 83 | 10 |
| hits_8 s0 selected thr 0.8 | h/2 | [0,1) | 26668 | 4390 | 8494 | 3890 | 17 |
| hits_8 s0 selected thr 0.8 | h/2 | [1,2) | 383 | 26 | 5357 | 531 | 26 |
| hits_8 s0 selected thr 0.8 | h | [0,1) | 26668 | 6316 | 8456 | 4141 | 55 |
| hits_8 s0 selected thr 0.8 | h | [1,2) | 383 | 62 | 5312 | 2057 | 71 |
