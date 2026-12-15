# F2-2l report: selected decoding settings on val 0-199

Shapes 200 (val positions 0-199); all 3 x 128^2 rays per shape; iteration 120000; seed-matched rows. Device cuda. Code HEAD 92d52f6a0bdb323c781851cb6976d9066d617b0c. Run time 1104 s. Bootstrap: 10000 paired resamples, seed 0.

Settings (from `h5/results/p2l/selected.json`, head A shared by both seeds): {"head_a": {"kappa": 0.25, "thr_pair": 0.25}, "occfrac_128": {"occ_mode": "binarize"}, "hits_8": {"thr": 0.8}}. Ratio band [0.8, 1.25].

## Checkpoints

- head_a_s0 (head_a): `/home/wish/PhD/data/csgbox/h5_runs/head_a_p128_wpair003/model_it120000.pt`
- head_a_s1 (head_a): `/home/wish/PhD/data/csgbox/h5_runs/head_a_p128_wpair003_s1/model_it120000.pt`
- occfrac_s0 (occfrac_128): `/home/wish/PhD/runs/k1_128/K1_128_occfrac_128_p128/model_it120000.pt`
- occfrac_s1 (occfrac_128): `/home/wish/PhD/data/csgbox/h5_runs/occfrac_128_p128_s1/model_it120000.pt`
- hits_8_s0 (hits_8): `/home/wish/PhD/runs/k1_128/K1_128_hits_8_p128/model_it120000.pt`

## Built-in check C0 (first 200 val shapes, 4096 fixed rays)

Status: PASS. Compared with `h5/results/f5/report.json`.

| row | gt_hits | dec_hits | n_ordinary | M mir 0.002 | ord recall 0.002 | reproduces F5 |
|---|---|---|---|---|---|---|
| head_a s0 current (sign 0.5, pair 0.3) | 1647510 | 1844006 | 1117418 | 0.0307 | 0.3663 | exact |
| head_a s0 selected (kappa 0.25, pair 0.25) | 1647510 | 1475004 | 1117418 | 0.0377 | 0.3619 | - |
| head_a s0 selected kappa, pair off | 1647510 | 1319774 | 1117418 | 0.0020 | 0.3617 | - |
| head_a s1 current (sign 0.5, pair 0.3) | 1647510 | 1843614 | 1117418 | 0.0283 | 0.3697 | - |
| head_a s1 selected (kappa 0.25, pair 0.25) | 1647510 | 1471116 | 1117418 | 0.0339 | 0.3648 | - |
| head_a s1 selected kappa, pair off | 1647510 | 1325290 | 1117418 | 0.0012 | 0.3647 | - |
| occfrac s0 binarize | 1647510 | 1612656 | 1117418 | 0.0052 | 0.3682 | exact |
| occfrac s1 binarize | 1647510 | 1645082 | 1117418 | 0.0051 | 0.3626 | - |
| hits_8 s0 thr 0.5 | 1647510 | 1576090 | 1117418 | 0.0172 | 0.1904 | exact |
| hits_8 s0 selected thr 0.8 | 1647510 | 1554688 | 1117418 | 0.0171 | 0.1895 | - |

C0 comparison, F5 value (gt_hits, dec_hits, n_ordinary exact; M mir and ord recall to 4 decimals):

- head_a s0 current (sign 0.5, pair 0.3): F5 dec_hits 1844006, M mir 0.0307, ord recall 0.3663; differences: none
- occfrac s0 binarize: F5 dec_hits 1612656, M mir 0.0052, ord recall 0.3682; differences: none
- hits_8 s0 thr 0.5: F5 dec_hits 1576090, M mir 0.0172, ord recall 0.1904; differences: none

## Main table, all rays, tolerance h/2 (summed over shapes and axes)

## Thin features at h/2

| row | decoded/GT | in band | ord recall 0.002 | R [0,1) | P [0,1) | F [0,1) | R [1,2) | P [1,2) | F [1,2) | R [0,2) | P [0,2) | F [0,2) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| head_a s0 current (sign 0.5, pair 0.3) | 1.126 | yes | 0.3664 | 0.2125 | 0.1132 | 0.1477 | 0.0604 | 0.0173 | 0.0269 | 0.1517 | 0.0703 | 0.0961 |
| head_a s0 selected (kappa 0.25, pair 0.25) | 0.899 | yes | 0.3618 | 0.2780 | 0.2282 | 0.2507 | 0.0364 | 0.0595 | 0.0452 | 0.1814 | 0.2068 | 0.1933 |
| head_a s0 selected kappa, pair off | 0.804 | yes | 0.3616 | 0.0082 | 0.1270 | 0.0153 | 0.0165 | 0.0644 | 0.0262 | 0.0115 | 0.0837 | 0.0202 |
| head_a s1 current (sign 0.5, pair 0.3) | 1.129 | yes | 0.3690 | 0.1941 | 0.1059 | 0.1371 | 0.0616 | 0.0182 | 0.0280 | 0.1411 | 0.0662 | 0.0902 |
| head_a s1 selected (kappa 0.25, pair 0.25) | 0.898 | yes | 0.3641 | 0.2578 | 0.2247 | 0.2401 | 0.0367 | 0.0621 | 0.0462 | 0.1694 | 0.2035 | 0.1849 |
| head_a s1 selected kappa, pair off | 0.809 | yes | 0.3639 | 0.0061 | 0.0915 | 0.0115 | 0.0158 | 0.0645 | 0.0253 | 0.0100 | 0.0733 | 0.0176 |
| occfrac s0 binarize | 0.985 | yes | 0.3677 | 0.0260 | 0.0255 | 0.0257 | 0.0431 | 0.0299 | 0.0354 | 0.0328 | 0.0272 | 0.0297 |
| occfrac s1 binarize | 1.006 | yes | 0.3619 | 0.0270 | 0.0230 | 0.0248 | 0.0417 | 0.0255 | 0.0316 | 0.0328 | 0.0239 | 0.0277 |
| hits_8 s0 thr 0.5 | 0.961 | yes | 0.1891 | 0.1413 | 0.2475 | 0.1799 | 0.1279 | 0.1354 | 0.1315 | 0.1360 | 0.1847 | 0.1566 |
| hits_8 s0 selected thr 0.8 | 0.945 | yes | 0.1883 | 0.1411 | 0.2565 | 0.1820 | 0.1275 | 0.1410 | 0.1339 | 0.1356 | 0.1920 | 0.1590 |

## Thin features at 0.002

| row | decoded/GT | in band | ord recall 0.002 | R [0,1) | P [0,1) | F [0,1) | R [1,2) | P [1,2) | F [1,2) | R [0,2) | P [0,2) | F [0,2) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| head_a s0 current (sign 0.5, pair 0.3) | 1.126 | yes | 0.3664 | 0.0805 | 0.0408 | 0.0542 | 0.0120 | 0.0042 | 0.0063 | 0.0531 | 0.0245 | 0.0335 |
| head_a s0 selected (kappa 0.25, pair 0.25) | 0.899 | yes | 0.3618 | 0.1053 | 0.0824 | 0.0925 | 0.0057 | 0.0161 | 0.0084 | 0.0655 | 0.0740 | 0.0695 |
| head_a s0 selected kappa, pair off | 0.804 | yes | 0.3616 | 0.0030 | 0.0438 | 0.0057 | 0.0049 | 0.0192 | 0.0078 | 0.0038 | 0.0268 | 0.0066 |
| head_a s1 current (sign 0.5, pair 0.3) | 1.129 | yes | 0.3690 | 0.0722 | 0.0374 | 0.0493 | 0.0125 | 0.0045 | 0.0066 | 0.0483 | 0.0225 | 0.0307 |
| head_a s1 selected (kappa 0.25, pair 0.25) | 0.898 | yes | 0.3641 | 0.0970 | 0.0804 | 0.0879 | 0.0060 | 0.0168 | 0.0088 | 0.0606 | 0.0721 | 0.0658 |
| head_a s1 selected kappa, pair off | 0.809 | yes | 0.3639 | 0.0020 | 0.0279 | 0.0037 | 0.0045 | 0.0185 | 0.0073 | 0.0030 | 0.0216 | 0.0053 |
| occfrac s0 binarize | 0.985 | yes | 0.3677 | 0.0071 | 0.0062 | 0.0066 | 0.0092 | 0.0071 | 0.0081 | 0.0079 | 0.0065 | 0.0072 |
| occfrac s1 binarize | 1.006 | yes | 0.3619 | 0.0073 | 0.0056 | 0.0063 | 0.0087 | 0.0060 | 0.0071 | 0.0079 | 0.0057 | 0.0066 |
| hits_8 s0 thr 0.5 | 0.961 | yes | 0.1891 | 0.0417 | 0.0762 | 0.0539 | 0.0318 | 0.0316 | 0.0317 | 0.0377 | 0.0511 | 0.0434 |
| hits_8 s0 selected thr 0.8 | 0.945 | yes | 0.1883 | 0.0416 | 0.0789 | 0.0545 | 0.0317 | 0.0330 | 0.0323 | 0.0376 | 0.0532 | 0.0441 |

## Thin features at h

| row | decoded/GT | in band | ord recall 0.002 | R [0,1) | P [0,1) | F [0,1) | R [1,2) | P [1,2) | F [1,2) | R [0,2) | P [0,2) | F [0,2) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| head_a s0 current (sign 0.5, pair 0.3) | 1.126 | yes | 0.3664 | 0.3343 | 0.1888 | 0.2413 | 0.1693 | 0.0514 | 0.0788 | 0.2683 | 0.1274 | 0.1728 |
| head_a s0 selected (kappa 0.25, pair 0.25) | 0.899 | yes | 0.3618 | 0.3944 | 0.3445 | 0.3678 | 0.1057 | 0.1521 | 0.1247 | 0.2790 | 0.3204 | 0.2983 |
| head_a s0 selected kappa, pair off | 0.804 | yes | 0.3616 | 0.0183 | 0.2224 | 0.0338 | 0.0371 | 0.1612 | 0.0604 | 0.0258 | 0.1803 | 0.0452 |
| head_a s1 current (sign 0.5, pair 0.3) | 1.129 | yes | 0.3690 | 0.3115 | 0.1812 | 0.2291 | 0.1726 | 0.0529 | 0.0810 | 0.2559 | 0.1232 | 0.1663 |
| head_a s1 selected (kappa 0.25, pair 0.25) | 0.898 | yes | 0.3641 | 0.3685 | 0.3389 | 0.3531 | 0.0988 | 0.1581 | 0.1216 | 0.2606 | 0.3157 | 0.2855 |
| head_a s1 selected kappa, pair off | 0.809 | yes | 0.3639 | 0.0151 | 0.1845 | 0.0280 | 0.0365 | 0.1601 | 0.0594 | 0.0237 | 0.1681 | 0.0415 |
| occfrac s0 binarize | 0.985 | yes | 0.3677 | 0.0628 | 0.0658 | 0.0643 | 0.1188 | 0.0853 | 0.0993 | 0.0852 | 0.0731 | 0.0787 |
| occfrac s1 binarize | 1.006 | yes | 0.3619 | 0.0650 | 0.0595 | 0.0621 | 0.1179 | 0.0749 | 0.0916 | 0.0862 | 0.0652 | 0.0742 |
| hits_8 s0 thr 0.5 | 0.961 | yes | 0.1891 | 0.2927 | 0.4694 | 0.3606 | 0.3313 | 0.3782 | 0.3532 | 0.3081 | 0.4187 | 0.3550 |
| hits_8 s0 selected thr 0.8 | 0.945 | yes | 0.1883 | 0.2912 | 0.4862 | 0.3643 | 0.3298 | 0.3930 | 0.3586 | 0.3067 | 0.4346 | 0.3596 |

## Rule (F at h/2 in [0,1), summed counts)

### Seed s0

- F head A current 0.1477; F head A selected 0.2507; ratio 1.6971 (need >= 1.3): ok
- ordinary recall 0.002: head A selected 0.3618, occfrac 0.3677, difference -0.0059 (need >= -0.02): ok
- decoded/GT head A selected 0.899 (band [0.8, 1.25]): ok
- T3: F occfrac 0.0257; head A with the selected decoding (D1 holds) F 0.2507; need >= 2.0 x occfrac: ok; ratio selected 9.7526, current 5.7467

### Seed s1

- F head A current 0.1371; F head A selected 0.2401; ratio 1.7521 (need >= 1.3): ok
- ordinary recall 0.002: head A selected 0.3641, occfrac 0.3619, difference 0.0022 (need >= -0.02): ok
- decoded/GT head A selected 0.898 (band [0.8, 1.25]): ok
- T3: F occfrac 0.0248; head A with the selected decoding (D1 holds) F 0.2401; need >= 2.0 x occfrac: ok; ratio selected 9.6676, current 5.5177

**D1 HOLDS**; **T3 HOLDS** (T3 uses the selected head A decoding).

## 5a. Paired bootstrap (h/2 unless stated), 95 % percentile interval

| comparison | point | 2.5 % | 97.5 % | NaN resamples |
|---|---|---|---|---|
| F[0,1) head A s0 selected - hits_8 selected | 0.0687 | 0.0390 | 0.0962 | 0 |
| F[1,2) head A s0 selected - hits_8 selected | -0.0887 | -0.1019 | -0.0745 | 0 |
| F[0,2) head A s0 selected - hits_8 selected | 0.0343 | 0.0006 | 0.0661 | 0 |
| F[0,1) head A s0 selected / current | 1.6971 | 1.5391 | 1.9065 | 0 |
| F[0,1) head A s0 selected / occfrac s0 | 9.7526 | 7.4903 | 12.3472 | 0 |
| F[0,1) head A s0 selected - pair off | 0.2353 | 0.1858 | 0.2789 | 0 |
| F[0,1) head A s1 selected - hits_8 selected | 0.0581 | 0.0294 | 0.0851 | 0 |
| F[1,2) head A s1 selected - hits_8 selected | -0.0877 | -0.1023 | -0.0725 | 0 |
| F[0,2) head A s1 selected - hits_8 selected | 0.0259 | -0.0073 | 0.0575 | 0 |
| F[0,1) head A s1 selected / current | 1.7521 | 1.5937 | 1.9684 | 0 |
| F[0,1) head A s1 selected / occfrac s1 | 9.6676 | 7.4641 | 12.1052 | 0 |
| F[0,1) head A s1 selected - pair off | 0.2287 | 0.1789 | 0.2707 | 0 |

## 5b. Concentration (h/2, bin [0,1))

| row | share top 1 | top 2 | top 5 | top 10 | F all | F without top 5 by GT | F without top 10 by GT | per-shape F median | per-shape F mean | shapes >= 100 GT |
|---|---|---|---|---|---|---|---|---|---|---|
| head_a s0 current (sign 0.5, pair 0.3) | 11.9 % | 21.1 % | 40.3 % | 58.3 % | 0.1477 | 0.1145 | 0.0945 | 0.0386 | 0.0808 | 158 |
| head_a s0 selected (kappa 0.25, pair 0.25) | 10.9 % | 19.8 % | 40.2 % | 59.7 % | 0.2507 | 0.2063 | 0.1757 | 0.0735 | 0.1147 | 158 |
| head_a s0 selected kappa, pair off | 8.5 % | 14.2 % | 29.1 % | 50.2 % | 0.0153 | 0.0200 | 0.0241 | 0.0078 | 0.0257 | 158 |
| head_a s1 current (sign 0.5, pair 0.3) | 12.1 % | 19.9 % | 42.1 % | 60.7 % | 0.1371 | 0.1042 | 0.0832 | 0.0414 | 0.0747 | 158 |
| head_a s1 selected (kappa 0.25, pair 0.25) | 11.6 % | 20.1 % | 42.6 % | 62.2 % | 0.2401 | 0.1939 | 0.1618 | 0.0794 | 0.1096 | 158 |
| head_a s1 selected kappa, pair off | 7.9 % | 14.7 % | 29.5 % | 44.2 % | 0.0115 | 0.0145 | 0.0175 | 0.0113 | 0.0259 | 158 |
| occfrac s0 binarize | 7.2 % | 12.4 % | 23.9 % | 37.2 % | 0.0257 | 0.0263 | 0.0259 | 0.0226 | 0.0287 | 158 |
| occfrac s1 binarize | 7.2 % | 12.8 % | 24.4 % | 37.0 % | 0.0248 | 0.0251 | 0.0242 | 0.0188 | 0.0269 | 158 |
| hits_8 s0 thr 0.5 | 7.6 % | 14.8 % | 34.1 % | 55.8 % | 0.1799 | 0.1573 | 0.1364 | 0.0274 | 0.0811 | 158 |
| hits_8 s0 selected thr 0.8 | 7.6 % | 14.9 % | 34.2 % | 55.9 % | 0.1820 | 0.1596 | 0.1386 | 0.0253 | 0.0811 | 158 |

## 5c. Recall at h/2 of thin walls and gaps, in one cell against across a cell boundary

| row | L/h bin | GT in one cell | recall in one cell | GT across | recall across |
|---|---|---|---|---|---|
| head_a s0 current (sign 0.5, pair 0.3) | [0,0.5) | 203192 | 0.2634 | 110958 | 0.2858 |
| head_a s0 current (sign 0.5, pair 0.3) | [0.5,1) | 108528 | 0.1693 | 304292 | 0.1672 |
| head_a s0 current (sign 0.5, pair 0.3) | [1,2) | 0 | n/a | 484388 | 0.0604 |
| head_a s0 selected (kappa 0.25, pair 0.25) | [0,0.5) | 203192 | 0.3616 | 110958 | 0.3636 |
| head_a s0 selected (kappa 0.25, pair 0.25) | [0.5,1) | 108528 | 0.2505 | 304292 | 0.2008 |
| head_a s0 selected (kappa 0.25, pair 0.25) | [1,2) | 0 | n/a | 484388 | 0.0364 |
| head_a s0 selected kappa, pair off | [0,0.5) | 203192 | 0.0032 | 110958 | 0.0074 |
| head_a s0 selected kappa, pair off | [0.5,1) | 108528 | 0.0101 | 304292 | 0.0111 |
| head_a s0 selected kappa, pair off | [1,2) | 0 | n/a | 484388 | 0.0165 |
| head_a s1 current (sign 0.5, pair 0.3) | [0,0.5) | 203192 | 0.2417 | 110958 | 0.2635 |
| head_a s1 current (sign 0.5, pair 0.3) | [0.5,1) | 108528 | 0.1519 | 304292 | 0.1520 |
| head_a s1 current (sign 0.5, pair 0.3) | [1,2) | 0 | n/a | 484388 | 0.0616 |
| head_a s1 selected (kappa 0.25, pair 0.25) | [0,0.5) | 203192 | 0.3408 | 110958 | 0.3430 |
| head_a s1 selected (kappa 0.25, pair 0.25) | [0.5,1) | 108528 | 0.2294 | 304292 | 0.1815 |
| head_a s1 selected (kappa 0.25, pair 0.25) | [1,2) | 0 | n/a | 484388 | 0.0367 |
| head_a s1 selected kappa, pair off | [0,0.5) | 203192 | 0.0030 | 110958 | 0.0078 |
| head_a s1 selected kappa, pair off | [0.5,1) | 108528 | 0.0060 | 304292 | 0.0077 |
| head_a s1 selected kappa, pair off | [1,2) | 0 | n/a | 484388 | 0.0158 |
| occfrac s0 binarize | [0,0.5) | 203192 | 0.0186 | 110958 | 0.0027 |
| occfrac s0 binarize | [0.5,1) | 108528 | 0.0429 | 304292 | 0.0333 |
| occfrac s0 binarize | [1,2) | 0 | n/a | 484388 | 0.0431 |
| occfrac s1 binarize | [0,0.5) | 203192 | 0.0209 | 110958 | 0.0037 |
| occfrac s1 binarize | [0.5,1) | 108528 | 0.0452 | 304292 | 0.0330 |
| occfrac s1 binarize | [1,2) | 0 | n/a | 484388 | 0.0417 |
| hits_8 s0 thr 0.5 | [0,0.5) | 203192 | 0.1453 | 110958 | 0.1385 |
| hits_8 s0 thr 0.5 | [0.5,1) | 108528 | 0.1262 | 304292 | 0.1451 |
| hits_8 s0 thr 0.5 | [1,2) | 0 | n/a | 484388 | 0.1279 |
| hits_8 s0 selected thr 0.8 | [0,0.5) | 203192 | 0.1451 | 110958 | 0.1383 |
| hits_8 s0 selected thr 0.8 | [0.5,1) | 108528 | 0.1260 | 304292 | 0.1447 |
| hits_8 s0 selected thr 0.8 | [1,2) | 0 | n/a | 484388 | 0.1275 |
