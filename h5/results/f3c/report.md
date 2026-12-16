# F3c-3 evaluation: CRF heads on val 0-199, and the rule of F3c

Shapes 200 (val positions 0-199); all 3 x 128^2 rays per shape; frozen head A s0 at iteration 120000. Device cuda. Code HEAD 0ead2dee2e75d0b9c9a1a1eff08ff6cb67359012. Run time 552 s. Bootstrap: 10000 paired resamples, seed 0.

## Heads

- base: head A s0, {"kappa": 0.25, "thr_pair": 0.25}, `/home/wish/PhD/data/csgbox/h5_runs/head_a_p128_wpair003/model_it120000.pt`
- context: iteration 20000 (tune NLL 3.2608), beta_pair 2, beta_switch 0.5, `/home/wish/PhD/data/csgbox/h5_runs/f3c_head_a_s0/model_it20000.pt`
- grammar: iteration 12000 (tune NLL 3.7752), beta_pair 0, beta_switch 0 (default, nothing qualified), `/home/wish/PhD/data/csgbox/h5_runs/f3c_head_a_s0/model_it12000.pt`

## C0: the base, occfrac s0 and hits_8 rows against results/p2l/per_shape.npz

Status: PASS. Shapes compared: 200, shape ids equal: True. Mismatching shapes per field (empty = exact):

| row | reference row | gt_hits | dec_hits | n_ord | ord_rec | m_small | m_rec | thin | cross |
|---|---|---|---|---|---|---|---|---|---|
| base | ha0_sel | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| oc0 | oc0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| h8 | h8_sel | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

## Rule E1 (context head, F at h/2, summed counts)

| condition | value | threshold | verdict |
|---|---|---|---|
| F[0,2) context - base >= 0.02 | 0.0376 | 0.0200 | ok |
| 95 % paired bootstrap interval of F[0,2) context - base entirely above 0 | 0.0262 | 0.0000 | ok |
| F[0,1) context - base >= -0.01 | 0.0223 | -0.0100 | ok |
| ordinary recall context - occfrac s0 >= -0.02 | -0.0041 | -0.0200 | ok |
| decoded/GT context in [0.8, 1.25] | 0.8732 | [0.8, 1.25] | ok |

**E1 HOLDS**.

## Rule E2

F[1,2) context = 0.1080 (>= 0.1): ok. **E2 HOLDS**.

## Grammar head (no verdict)

- F[0,2) grammar = 0.1648; context = 0.2309; within 0.01 of the context head: no
- decoded/GT grammar 0.619, ordinary recall at 0.002 0.3202

## Main table, all rays

## Thin features at h/2

| row | decoded/GT | in band | ord recall 0.002 | R [0,1) | P [0,1) | F [0,1) | R [1,2) | P [1,2) | F [1,2) | R [0,2) | P [0,2) | F [0,2) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| head_a s0 selected (kappa 0.25, pair 0.25) | 0.899 | yes | 0.3618 | 0.2780 | 0.2282 | 0.2507 | 0.0364 | 0.0595 | 0.0452 | 0.1814 | 0.2068 | 0.1933 |
| context head (beta_pair 2, beta_switch 0.5) | 0.873 | yes | 0.3636 | 0.3813 | 0.2126 | 0.2730 | 0.0964 | 0.1228 | 0.1080 | 0.2674 | 0.2031 | 0.2309 |
| grammar head (beta_pair 0, beta_switch 0) | 0.619 | no | 0.3202 | 0.1586 | 0.3512 | 0.2185 | 0.0386 | 0.1667 | 0.0627 | 0.1106 | 0.3232 | 0.1648 |
| occfrac s0 binarize | 0.985 | yes | 0.3677 | 0.0260 | 0.0255 | 0.0257 | 0.0431 | 0.0299 | 0.0354 | 0.0328 | 0.0272 | 0.0297 |
| hits_8 s0 selected thr 0.8 | 0.945 | yes | 0.1883 | 0.1411 | 0.2565 | 0.1820 | 0.1275 | 0.1410 | 0.1339 | 0.1356 | 0.1920 | 0.1590 |

## Thin features at 0.002

| row | decoded/GT | in band | ord recall 0.002 | R [0,1) | P [0,1) | F [0,1) | R [1,2) | P [1,2) | F [1,2) | R [0,2) | P [0,2) | F [0,2) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| head_a s0 selected (kappa 0.25, pair 0.25) | 0.899 | yes | 0.3618 | 0.1053 | 0.0824 | 0.0925 | 0.0057 | 0.0161 | 0.0084 | 0.0655 | 0.0740 | 0.0695 |
| context head (beta_pair 2, beta_switch 0.5) | 0.873 | yes | 0.3636 | 0.1480 | 0.0764 | 0.1008 | 0.0167 | 0.0298 | 0.0214 | 0.0955 | 0.0715 | 0.0817 |
| grammar head (beta_pair 0, beta_switch 0) | 0.619 | no | 0.3202 | 0.0552 | 0.1180 | 0.0752 | 0.0092 | 0.0410 | 0.0151 | 0.0368 | 0.1062 | 0.0547 |
| occfrac s0 binarize | 0.985 | yes | 0.3677 | 0.0071 | 0.0062 | 0.0066 | 0.0092 | 0.0071 | 0.0081 | 0.0079 | 0.0065 | 0.0072 |
| hits_8 s0 selected thr 0.8 | 0.945 | yes | 0.1883 | 0.0416 | 0.0789 | 0.0545 | 0.0317 | 0.0330 | 0.0323 | 0.0376 | 0.0532 | 0.0441 |

## Thin features at h

| row | decoded/GT | in band | ord recall 0.002 | R [0,1) | P [0,1) | F [0,1) | R [1,2) | P [1,2) | F [1,2) | R [0,2) | P [0,2) | F [0,2) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| head_a s0 selected (kappa 0.25, pair 0.25) | 0.899 | yes | 0.3618 | 0.3944 | 0.3445 | 0.3678 | 0.1057 | 0.1521 | 0.1247 | 0.2790 | 0.3204 | 0.2983 |
| context head (beta_pair 2, beta_switch 0.5) | 0.873 | yes | 0.3636 | 0.5300 | 0.3317 | 0.4080 | 0.2619 | 0.3288 | 0.2916 | 0.4228 | 0.3314 | 0.3716 |
| grammar head (beta_pair 0, beta_switch 0) | 0.619 | no | 0.3202 | 0.2607 | 0.5955 | 0.3626 | 0.0871 | 0.4281 | 0.1448 | 0.1913 | 0.5706 | 0.2865 |
| occfrac s0 binarize | 0.985 | yes | 0.3677 | 0.0628 | 0.0658 | 0.0643 | 0.1188 | 0.0853 | 0.0993 | 0.0852 | 0.0731 | 0.0787 |
| hits_8 s0 selected thr 0.8 | 0.945 | yes | 0.1883 | 0.2912 | 0.4862 | 0.3643 | 0.3298 | 0.3930 | 0.3586 | 0.3067 | 0.4346 | 0.3596 |

## 5a. Paired bootstrap (F, difference), 95 % percentile interval

| comparison | point | 2.5 % | 97.5 % | NaN resamples |
|---|---|---|---|---|
| F[0,2) context - base | 0.0376 | 0.0262 | 0.0500 | 0 |
| F[0,1) context - base | 0.0223 | 0.0090 | 0.0369 | 0 |
| F[1,2) context - base | 0.0628 | 0.0493 | 0.0763 | 0 |
| F[0,1) context - hits_8 | 0.0910 | 0.0669 | 0.1141 | 0 |
| F[1,2) context - hits_8 | -0.0259 | -0.0436 | -0.0075 | 0 |
| F[0,2) context - hits_8 | 0.0719 | 0.0425 | 0.0993 | 0 |
| F[0,1) grammar - base | -0.0321 | -0.0627 | 0.0017 | 0 |
| F[1,2) grammar - base | 0.0175 | 0.0061 | 0.0317 | 0 |
| F[0,2) grammar - base | -0.0284 | -0.0525 | -0.0032 | 0 |
| F[0,1) grammar - hits_8 | 0.0365 | 0.0121 | 0.0603 | 0 |
| F[1,2) grammar - hits_8 | -0.0712 | -0.0892 | -0.0503 | 0 |
| F[0,2) grammar - hits_8 | 0.0059 | -0.0165 | 0.0284 | 0 |

## 5b. Concentration (h/2, bin [0,1))

| row | share top 1 | top 2 | top 5 | top 10 | F all | F without top 5 by GT | F without top 10 by GT | per-shape F median | per-shape F mean | shapes >= 100 GT |
|---|---|---|---|---|---|---|---|---|---|---|
| head_a s0 selected (kappa 0.25, pair 0.25) | 10.9 % | 19.8 % | 40.2 % | 59.7 % | 0.2507 | 0.2063 | 0.1757 | 0.0735 | 0.1147 | 158 |
| context head (beta_pair 2, beta_switch 0.5) | 8.4 % | 15.5 % | 34.1 % | 54.7 % | 0.2730 | 0.2325 | 0.2043 | 0.1275 | 0.1577 | 158 |
| grammar head (beta_pair 0, beta_switch 0) | 9.5 % | 16.6 % | 33.8 % | 52.9 % | 0.2185 | 0.2093 | 0.1929 | 0.0765 | 0.1267 | 158 |
| occfrac s0 binarize | 7.2 % | 12.4 % | 23.9 % | 37.2 % | 0.0257 | 0.0263 | 0.0259 | 0.0226 | 0.0287 | 158 |
| hits_8 s0 selected thr 0.8 | 7.6 % | 14.9 % | 34.2 % | 55.9 % | 0.1820 | 0.1596 | 0.1386 | 0.0253 | 0.0811 | 158 |

## 5c. Recall at h/2 of thin walls and gaps, in one cell against across a cell boundary

| row | L/h bin | GT in one cell | recall in one cell | GT across | recall across |
|---|---|---|---|---|---|
| head_a s0 selected (kappa 0.25, pair 0.25) | [0,0.5) | 203192 | 0.3616 | 110958 | 0.3636 |
| head_a s0 selected (kappa 0.25, pair 0.25) | [0.5,1) | 108528 | 0.2505 | 304292 | 0.2008 |
| head_a s0 selected (kappa 0.25, pair 0.25) | [1,2) | 0 | n/a | 484388 | 0.0364 |
| context head (beta_pair 2, beta_switch 0.5) | [0,0.5) | 203192 | 0.4521 | 110958 | 0.4670 |
| context head (beta_pair 2, beta_switch 0.5) | [0.5,1) | 108528 | 0.3315 | 304292 | 0.3204 |
| context head (beta_pair 2, beta_switch 0.5) | [1,2) | 0 | n/a | 484388 | 0.0964 |
| grammar head (beta_pair 0, beta_switch 0) | [0,0.5) | 203192 | 0.1505 | 110958 | 0.2205 |
| grammar head (beta_pair 0, beta_switch 0) | [0.5,1) | 108528 | 0.1093 | 304292 | 0.1591 |
| grammar head (beta_pair 0, beta_switch 0) | [1,2) | 0 | n/a | 484388 | 0.0386 |
| occfrac s0 binarize | [0,0.5) | 203192 | 0.0186 | 110958 | 0.0027 |
| occfrac s0 binarize | [0.5,1) | 108528 | 0.0429 | 304292 | 0.0333 |
| occfrac s0 binarize | [1,2) | 0 | n/a | 484388 | 0.0431 |
| hits_8 s0 selected thr 0.8 | [0,0.5) | 203192 | 0.1451 | 110958 | 0.1383 |
| hits_8 s0 selected thr 0.8 | [0.5,1) | 108528 | 0.1260 | 304292 | 0.1447 |
| hits_8 s0 selected thr 0.8 | [1,2) | 0 | n/a | 484388 | 0.1275 |

## Shape 10056 (val position 56): thin counts at h/2 and at 0.002 and h

| row | tolerance | bin | n_gt | n_gt_recalled | n_dec | n_dec_correct | n_dec_ignored |
|---|---|---|---|---|---|---|---|
| head_a s0 selected (kappa 0.25, pair 0.25) | 0.002 | [0,1) | 26668 | 5644 | 31842 | 5644 | 17 |
| head_a s0 selected (kappa 0.25, pair 0.25) | 0.002 | [1,2) | 383 | 3 | 748 | 2 | 1 |
| head_a s0 selected (kappa 0.25, pair 0.25) | h/2 | [0,1) | 26668 | 11726 | 31785 | 11688 | 74 |
| head_a s0 selected (kappa 0.25, pair 0.25) | h/2 | [1,2) | 383 | 24 | 742 | 61 | 7 |
| head_a s0 selected (kappa 0.25, pair 0.25) | h | [0,1) | 26668 | 16353 | 31675 | 16203 | 184 |
| head_a s0 selected (kappa 0.25, pair 0.25) | h | [1,2) | 383 | 66 | 718 | 210 | 31 |
| context head (beta_pair 2, beta_switch 0.5) | 0.002 | [0,1) | 26668 | 6554 | 38497 | 6542 | 30 |
| context head (beta_pair 2, beta_switch 0.5) | 0.002 | [1,2) | 383 | 4 | 1775 | 16 | 5 |
| context head (beta_pair 2, beta_switch 0.5) | h/2 | [0,1) | 26668 | 13527 | 38426 | 13482 | 101 |
| context head (beta_pair 2, beta_switch 0.5) | h/2 | [1,2) | 383 | 36 | 1752 | 80 | 28 |
| context head (beta_pair 2, beta_switch 0.5) | h | [0,1) | 26668 | 17668 | 38297 | 17543 | 230 |
| context head (beta_pair 2, beta_switch 0.5) | h | [1,2) | 383 | 108 | 1717 | 229 | 63 |
| grammar head (beta_pair 0, beta_switch 0) | 0.002 | [0,1) | 26668 | 3208 | 17277 | 3210 | 11 |
| grammar head (beta_pair 0, beta_switch 0) | 0.002 | [1,2) | 383 | 3 | 1393 | 1 | 3 |
| grammar head (beta_pair 0, beta_switch 0) | h/2 | [0,1) | 26668 | 7373 | 17249 | 7303 | 39 |
| grammar head (beta_pair 0, beta_switch 0) | h/2 | [1,2) | 383 | 20 | 1379 | 90 | 17 |
| grammar head (beta_pair 0, beta_switch 0) | h | [0,1) | 26668 | 10535 | 17188 | 10304 | 100 |
| grammar head (beta_pair 0, beta_switch 0) | h | [1,2) | 383 | 71 | 1340 | 323 | 56 |
| occfrac s0 binarize | 0.002 | [0,1) | 26668 | 58 | 4818 | 52 | 3 |
| occfrac s0 binarize | 0.002 | [1,2) | 383 | 6 | 2764 | 12 | 2 |
| occfrac s0 binarize | h/2 | [0,1) | 26668 | 244 | 4805 | 219 | 16 |
| occfrac s0 binarize | h/2 | [1,2) | 383 | 28 | 2753 | 52 | 13 |
| occfrac s0 binarize | h | [0,1) | 26668 | 701 | 4780 | 526 | 41 |
| occfrac s0 binarize | h | [1,2) | 383 | 64 | 2717 | 213 | 49 |
| hits_8 s0 selected thr 0.8 | 0.002 | [0,1) | 26668 | 1747 | 8507 | 1670 | 4 |
| hits_8 s0 selected thr 0.8 | 0.002 | [1,2) | 383 | 6 | 5373 | 83 | 10 |
| hits_8 s0 selected thr 0.8 | h/2 | [0,1) | 26668 | 4390 | 8494 | 3890 | 17 |
| hits_8 s0 selected thr 0.8 | h/2 | [1,2) | 383 | 26 | 5357 | 531 | 26 |
| hits_8 s0 selected thr 0.8 | h | [0,1) | 26668 | 6316 | 8456 | 4141 | 55 |
| hits_8 s0 selected thr 0.8 | h | [1,2) | 383 | 62 | 5312 | 2057 | 71 |
