# F3c-6 evaluation: the context head on the hits_8 trunk, and the rule of F3c-6

Shapes 200 (val positions 0-199); all 3 x 128^2 rays per shape. Frozen hits_8 s0 and head A s0, both at iteration 120000. Device cuda. Code HEAD c9c7df1805e18577f0bcb25652e557803288efcd. Run time 603 s. Bootstrap: 10000 paired resamples, seed 0.

## Rows

- hits_8: hits_8 s0 selected thr 0.8; the base of tune and the reference of the ordinary recall
- base: head A s0, {"kappa": 0.25, "thr_pair": 0.25} (selected.json of F3c)
- context on head A: iteration 20000, beta_pair 2, beta_switch 0.5, `/home/wish/PhD/data/csgbox/h5_runs/f3c_head_a_s0/model_it20000.pt` (selected.json of F3c)
- context on occfrac: iteration 20000, offset source fraction, beta_pair 2, beta_switch 0.5, `/home/wish/PhD/data/csgbox/h5_runs/f3c_occfrac_s0/model_it20000.pt` (selected.json of F3c-5)
- context on hits_8: iteration 20000 (tune NLL 3.7711), offset source learned, beta_pair 1.5, beta_switch 0.5, case criterion, `/home/wish/PhD/data/csgbox/h5_runs/f3c_hits8_s0/model_it20000.pt`
- occfrac s0 binarize: the reference of the ordinary recall

## C0: all rows except context on hits_8, against results/f3c_occfrac/per_shape.npz

Status: PASS. Shapes compared: 200, shape ids equal: True. Mismatching shapes per field (empty = exact):

| row | reference row | gt_hits | dec_hits | n_ord | ord_rec | m_small | m_rec | thin | cross |
|---|---|---|---|---|---|---|---|---|---|
| base | base | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| ctx | ctx | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| ctxo | ctxo | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| oc0 | oc0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| h8 | h8 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

## Rule F3c-6

D = context head A - context hits_8 at h/2 = -0.0064. "lead holds": D >= 0.02 and the interval entirely above 0. "slots suffice": D < 0.02, the interval not entirely above 0, and R. "ordinary surfaces only": D < 0.02, the interval not entirely above 0, and not R. Otherwise "undecided".

95 % paired bootstrap interval of D: [-0.0202, 0.0081]; entirely above 0: no.

R: ordinary recall at 0.002 of context on hits_8 0.1976 against occfrac binarize 0.3677 (difference -0.1700); R (difference >= -0.02): no.

Context on hits_8: decoded/GT 0.855, in the band [0.8, 1.25]: yes.

**Verdict: ordinary surfaces only**

## Paired bootstrap of context head A minus context hits_8 (F, difference), 95 % interval

| comparison | point | 2.5 % | 97.5 % | NaN resamples |
|---|---|---|---|---|
| F[0,1) at 0.002: context head A - context hits_8 | 0.0055 | -0.0048 | 0.0166 | 0 |
| F[1,2) at 0.002: context head A - context hits_8 | -0.0046 | -0.0090 | -0.0007 | 0 |
| F[0,2) at 0.002: context head A - context hits_8 | 0.0059 | -0.0028 | 0.0148 | 0 |
| F[0,1) at h/2: context head A - context hits_8 | -0.0063 | -0.0238 | 0.0130 | 0 |
| F[1,2) at h/2: context head A - context hits_8 | -0.0217 | -0.0323 | -0.0099 | 0 |
| F[0,2) at h/2: context head A - context hits_8 | -0.0064 | -0.0202 | 0.0081 | 0 |
| F[0,1) at h: context head A - context hits_8 | -0.0645 | -0.0865 | -0.0408 | 0 |
| F[1,2) at h: context head A - context hits_8 | -0.0734 | -0.1018 | -0.0466 | 0 |
| F[0,2) at h: context head A - context hits_8 | -0.0716 | -0.0891 | -0.0536 | 0 |

## Descriptive tables

## Main table, all rays

## Thin features at h/2

| row | decoded/GT | in band | ord recall 0.002 | R [0,1) | P [0,1) | F [0,1) | R [1,2) | P [1,2) | F [1,2) | R [0,2) | P [0,2) | F [0,2) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| head_a s0 selected (kappa 0.25, pair 0.25) | 0.899 | yes | 0.3618 | 0.2780 | 0.2282 | 0.2507 | 0.0364 | 0.0595 | 0.0452 | 0.1814 | 0.2068 | 0.1933 |
| context head A (beta_pair 2, beta_switch 0.5) | 0.873 | yes | 0.3636 | 0.3813 | 0.2126 | 0.2730 | 0.0964 | 0.1228 | 0.1080 | 0.2674 | 0.2031 | 0.2309 |
| context on occfrac (offsets fraction, beta_pair 2, beta_switch 0.5) | 0.830 | yes | 0.3594 | 0.2356 | 0.1801 | 0.2042 | 0.0677 | 0.1262 | 0.0881 | 0.1685 | 0.1749 | 0.1716 |
| context on hits_8 (offsets learned, beta_pair 1.5, beta_switch 0.5) | 0.855 | yes | 0.1976 | 0.3406 | 0.2367 | 0.2793 | 0.1454 | 0.1171 | 0.1297 | 0.2626 | 0.2164 | 0.2373 |
| occfrac s0 binarize | 0.985 | yes | 0.3677 | 0.0260 | 0.0255 | 0.0257 | 0.0431 | 0.0299 | 0.0354 | 0.0328 | 0.0272 | 0.0297 |
| hits_8 s0 selected thr 0.8 | 0.945 | yes | 0.1883 | 0.1411 | 0.2565 | 0.1820 | 0.1275 | 0.1410 | 0.1339 | 0.1356 | 0.1920 | 0.1590 |

## Thin features at 0.002

| row | decoded/GT | in band | ord recall 0.002 | R [0,1) | P [0,1) | F [0,1) | R [1,2) | P [1,2) | F [1,2) | R [0,2) | P [0,2) | F [0,2) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| head_a s0 selected (kappa 0.25, pair 0.25) | 0.899 | yes | 0.3618 | 0.1053 | 0.0824 | 0.0925 | 0.0057 | 0.0161 | 0.0084 | 0.0655 | 0.0740 | 0.0695 |
| context head A (beta_pair 2, beta_switch 0.5) | 0.873 | yes | 0.3636 | 0.1480 | 0.0764 | 0.1008 | 0.0167 | 0.0298 | 0.0214 | 0.0955 | 0.0715 | 0.0817 |
| context on occfrac (offsets fraction, beta_pair 2, beta_switch 0.5) | 0.830 | yes | 0.3594 | 0.0847 | 0.0590 | 0.0695 | 0.0089 | 0.0287 | 0.0136 | 0.0544 | 0.0560 | 0.0552 |
| context on hits_8 (offsets learned, beta_pair 1.5, beta_switch 0.5) | 0.855 | yes | 0.1976 | 0.1242 | 0.0774 | 0.0953 | 0.0254 | 0.0267 | 0.0260 | 0.0847 | 0.0687 | 0.0759 |
| occfrac s0 binarize | 0.985 | yes | 0.3677 | 0.0071 | 0.0062 | 0.0066 | 0.0092 | 0.0071 | 0.0081 | 0.0079 | 0.0065 | 0.0072 |
| hits_8 s0 selected thr 0.8 | 0.945 | yes | 0.1883 | 0.0416 | 0.0789 | 0.0545 | 0.0317 | 0.0330 | 0.0323 | 0.0376 | 0.0532 | 0.0441 |

## Thin features at h

| row | decoded/GT | in band | ord recall 0.002 | R [0,1) | P [0,1) | F [0,1) | R [1,2) | P [1,2) | F [1,2) | R [0,2) | P [0,2) | F [0,2) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| head_a s0 selected (kappa 0.25, pair 0.25) | 0.899 | yes | 0.3618 | 0.3944 | 0.3445 | 0.3678 | 0.1057 | 0.1521 | 0.1247 | 0.2790 | 0.3204 | 0.2983 |
| context head A (beta_pair 2, beta_switch 0.5) | 0.873 | yes | 0.3636 | 0.5300 | 0.3317 | 0.4080 | 0.2619 | 0.3288 | 0.2916 | 0.4228 | 0.3314 | 0.3716 |
| context on occfrac (offsets fraction, beta_pair 2, beta_switch 0.5) | 0.830 | yes | 0.3594 | 0.3362 | 0.2842 | 0.3080 | 0.1807 | 0.3438 | 0.2369 | 0.2740 | 0.2897 | 0.2817 |
| context on hits_8 (offsets learned, beta_pair 1.5, beta_switch 0.5) | 0.855 | yes | 0.1976 | 0.5224 | 0.4313 | 0.4725 | 0.4059 | 0.3315 | 0.3649 | 0.4758 | 0.4146 | 0.4431 |
| occfrac s0 binarize | 0.985 | yes | 0.3677 | 0.0628 | 0.0658 | 0.0643 | 0.1188 | 0.0853 | 0.0993 | 0.0852 | 0.0731 | 0.0787 |
| hits_8 s0 selected thr 0.8 | 0.945 | yes | 0.1883 | 0.2912 | 0.4862 | 0.3643 | 0.3298 | 0.3930 | 0.3586 | 0.3067 | 0.4346 | 0.3596 |

## 5a. Paired bootstrap (F, difference), 95 % percentile interval

| comparison | point | 2.5 % | 97.5 % | NaN resamples |
|---|---|---|---|---|
| F[0,1) at 0.002: context head A - context hits_8 | 0.0055 | -0.0048 | 0.0166 | 0 |
| F[1,2) at 0.002: context head A - context hits_8 | -0.0046 | -0.0090 | -0.0007 | 0 |
| F[0,2) at 0.002: context head A - context hits_8 | 0.0059 | -0.0028 | 0.0148 | 0 |
| F[0,1) at h/2: context head A - context hits_8 | -0.0063 | -0.0238 | 0.0130 | 0 |
| F[1,2) at h/2: context head A - context hits_8 | -0.0217 | -0.0323 | -0.0099 | 0 |
| F[0,2) at h/2: context head A - context hits_8 | -0.0064 | -0.0202 | 0.0081 | 0 |
| F[0,1) at h: context head A - context hits_8 | -0.0645 | -0.0865 | -0.0408 | 0 |
| F[1,2) at h: context head A - context hits_8 | -0.0734 | -0.1018 | -0.0466 | 0 |
| F[0,2) at h: context head A - context hits_8 | -0.0716 | -0.0891 | -0.0536 | 0 |

## 5b. Concentration (h/2, bin [0,1))

| row | share top 1 | top 2 | top 5 | top 10 | F all | F without top 5 by GT | F without top 10 by GT | per-shape F median | per-shape F mean | shapes >= 100 GT |
|---|---|---|---|---|---|---|---|---|---|---|
| head_a s0 selected (kappa 0.25, pair 0.25) | 10.9 % | 19.8 % | 40.2 % | 59.7 % | 0.2507 | 0.2063 | 0.1757 | 0.0735 | 0.1147 | 158 |
| context head A (beta_pair 2, beta_switch 0.5) | 8.4 % | 15.5 % | 34.1 % | 54.7 % | 0.2730 | 0.2325 | 0.2043 | 0.1275 | 0.1577 | 158 |
| context on occfrac (offsets fraction, beta_pair 2, beta_switch 0.5) | 10.5 % | 17.0 % | 35.1 % | 54.9 % | 0.2042 | 0.1754 | 0.1494 | 0.1066 | 0.1342 | 158 |
| context on hits_8 (offsets learned, beta_pair 1.5, beta_switch 0.5) | 9.1 % | 17.9 % | 37.3 % | 59.5 % | 0.2793 | 0.2375 | 0.2017 | 0.1084 | 0.1560 | 158 |
| occfrac s0 binarize | 7.2 % | 12.4 % | 23.9 % | 37.2 % | 0.0257 | 0.0263 | 0.0259 | 0.0226 | 0.0287 | 158 |
| hits_8 s0 selected thr 0.8 | 7.6 % | 14.9 % | 34.2 % | 55.9 % | 0.1820 | 0.1596 | 0.1386 | 0.0253 | 0.0811 | 158 |

## 5c. Recall at h/2 of thin walls and gaps, in one cell against across a cell boundary

| row | L/h bin | GT in one cell | recall in one cell | GT across | recall across |
|---|---|---|---|---|---|
| head_a s0 selected (kappa 0.25, pair 0.25) | [0,0.5) | 203192 | 0.3616 | 110958 | 0.3636 |
| head_a s0 selected (kappa 0.25, pair 0.25) | [0.5,1) | 108528 | 0.2505 | 304292 | 0.2008 |
| head_a s0 selected (kappa 0.25, pair 0.25) | [1,2) | 0 | n/a | 484388 | 0.0364 |
| context head A (beta_pair 2, beta_switch 0.5) | [0,0.5) | 203192 | 0.4521 | 110958 | 0.4670 |
| context head A (beta_pair 2, beta_switch 0.5) | [0.5,1) | 108528 | 0.3315 | 304292 | 0.3204 |
| context head A (beta_pair 2, beta_switch 0.5) | [1,2) | 0 | n/a | 484388 | 0.0964 |
| context on occfrac (offsets fraction, beta_pair 2, beta_switch 0.5) | [0,0.5) | 203192 | 0.2697 | 110958 | 0.2523 |
| context on occfrac (offsets fraction, beta_pair 2, beta_switch 0.5) | [0.5,1) | 108528 | 0.2132 | 304292 | 0.2148 |
| context on occfrac (offsets fraction, beta_pair 2, beta_switch 0.5) | [1,2) | 0 | n/a | 484388 | 0.0677 |
| context on hits_8 (offsets learned, beta_pair 1.5, beta_switch 0.5) | [0,0.5) | 203192 | 0.3610 | 110958 | 0.4293 |
| context on hits_8 (offsets learned, beta_pair 1.5, beta_switch 0.5) | [0.5,1) | 108528 | 0.2490 | 304292 | 0.3274 |
| context on hits_8 (offsets learned, beta_pair 1.5, beta_switch 0.5) | [1,2) | 0 | n/a | 484388 | 0.1454 |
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
| context head A (beta_pair 2, beta_switch 0.5) | 0.002 | [0,1) | 26668 | 6554 | 38497 | 6542 | 30 |
| context head A (beta_pair 2, beta_switch 0.5) | 0.002 | [1,2) | 383 | 4 | 1775 | 16 | 5 |
| context head A (beta_pair 2, beta_switch 0.5) | h/2 | [0,1) | 26668 | 13527 | 38426 | 13482 | 101 |
| context head A (beta_pair 2, beta_switch 0.5) | h/2 | [1,2) | 383 | 36 | 1752 | 80 | 28 |
| context head A (beta_pair 2, beta_switch 0.5) | h | [0,1) | 26668 | 17668 | 38297 | 17543 | 230 |
| context head A (beta_pair 2, beta_switch 0.5) | h | [1,2) | 383 | 108 | 1717 | 229 | 63 |
| context on occfrac (offsets fraction, beta_pair 2, beta_switch 0.5) | 0.002 | [0,1) | 26668 | 3901 | 30857 | 3900 | 20 |
| context on occfrac (offsets fraction, beta_pair 2, beta_switch 0.5) | 0.002 | [1,2) | 383 | 6 | 1014 | 6 | 4 |
| context on occfrac (offsets fraction, beta_pair 2, beta_switch 0.5) | h/2 | [0,1) | 26668 | 9801 | 30800 | 9757 | 77 |
| context on occfrac (offsets fraction, beta_pair 2, beta_switch 0.5) | h/2 | [1,2) | 383 | 38 | 1003 | 76 | 15 |
| context on occfrac (offsets fraction, beta_pair 2, beta_switch 0.5) | h | [0,1) | 26668 | 14587 | 30728 | 14415 | 149 |
| context on occfrac (offsets fraction, beta_pair 2, beta_switch 0.5) | h | [1,2) | 383 | 122 | 980 | 274 | 38 |
| context on hits_8 (offsets learned, beta_pair 1.5, beta_switch 0.5) | 0.002 | [0,1) | 26668 | 6853 | 26318 | 6828 | 22 |
| context on hits_8 (offsets learned, beta_pair 1.5, beta_switch 0.5) | 0.002 | [1,2) | 383 | 2 | 1380 | 26 | 3 |
| context on hits_8 (offsets learned, beta_pair 1.5, beta_switch 0.5) | h/2 | [0,1) | 26668 | 13611 | 26265 | 13480 | 75 |
| context on hits_8 (offsets learned, beta_pair 1.5, beta_switch 0.5) | h/2 | [1,2) | 383 | 13 | 1368 | 143 | 15 |
| context on hits_8 (offsets learned, beta_pair 1.5, beta_switch 0.5) | h | [0,1) | 26668 | 18420 | 26142 | 18005 | 198 |
| context on hits_8 (offsets learned, beta_pair 1.5, beta_switch 0.5) | h | [1,2) | 383 | 53 | 1351 | 466 | 32 |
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
