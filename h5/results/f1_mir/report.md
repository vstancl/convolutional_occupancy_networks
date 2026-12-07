# F1-MIR report: old matching and the mir_eval-style matching on the K1 dumps

Shapes: first 200 of val, all rays (128^2 per axis, GT at N = 128). Runtime 262 s. Delta 0.002; mir: capped tolerance min(delta, 0.25 x local thickness), sweep c h with c in 0.0625, 0.125, 0.25, 0.5, 1.

M = recall of walls and gaps with L/h < 1, both ends matched, pooled. The old M is the K1 quantity; `match` column: the old M equals the K1 report value.

## 64^2 planes

| run | setting | M old | M in K1 report | match | M mir (capped) | ord recall old | ord recall mir | precision old | precision mir | recall old | recall mir | decoded/GT |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hits_8 | thr=0.6 | 0.03058 | 0.03058 | yes | 0.01360 | 0.1976 | 0.1976 | 0.1815 | 0.1748 | 0.1710 | 0.1647 | 0.9418 |
| occfrac_128 | binarize | 0.00338 | 0.00338 | yes | 0.00243 | 0.2642 | 0.2642 | 0.2203 | 0.2169 | 0.1999 | 0.1969 | 0.9076 |
| points_strong | iso=0.5 | 0.00291 | 0.00291 | yes | 0.00137 | 0.2911 | 0.2911 | 0.2485 | 0.2451 | 0.2179 | 0.2149 | 0.8768 |

## 128^2 planes

| run | setting | M old | M in K1 report | match | M mir (capped) | ord recall old | ord recall mir | precision old | precision mir | recall old | recall mir | decoded/GT |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K1_128_hits_8_p128 | thr=0.6 | 0.04124 | 0.04124 | yes | 0.01641 | 0.1890 | 0.1890 | 0.1766 | 0.1690 | 0.1689 | 0.1616 | 0.9563 |
| K1_128_occfrac_128_p128 | binarize | 0.00708 | 0.00708 | yes | 0.00463 | 0.3677 | 0.3677 | 0.2812 | 0.2776 | 0.2770 | 0.2735 | 0.9852 |

## Sweep curves

### Sweep, 64^2 planes: M (walls+gaps L/h<1) and ordinary recall against the tolerance c h

| run | setting | quantity | c=0.0625 | c=0.125 | c=0.25 | c=0.5 | c=1 |
|---|---|---|---|---|---|---|---|
| hits_8 | thr=0.6 | M | 0.0023 | 0.0094 | 0.0355 | 0.1102 | 0.2591 |
| hits_8 | thr=0.6 | ord recall | 0.0547 | 0.1086 | 0.2112 | 0.3841 | 0.6034 |
| occfrac_128 | binarize | M | 0.0002 | 0.0010 | 0.0038 | 0.0140 | 0.0382 |
| occfrac_128 | binarize | ord recall | 0.0775 | 0.1515 | 0.2803 | 0.4607 | 0.6542 |
| points_strong | iso=0.5 | M | 0.0002 | 0.0009 | 0.0033 | 0.0111 | 0.0309 |
| points_strong | iso=0.5 | ord recall | 0.0868 | 0.1691 | 0.3082 | 0.4922 | 0.6752 |

### Sweep, 128^2 planes: M (walls+gaps L/h<1) and ordinary recall against the tolerance c h

| run | setting | quantity | c=0.0625 | c=0.125 | c=0.25 | c=0.5 | c=1 |
|---|---|---|---|---|---|---|---|
| K1_128_hits_8_p128 | thr=0.6 | M | 0.0032 | 0.0127 | 0.0488 | 0.1506 | 0.3264 |
| K1_128_hits_8_p128 | thr=0.6 | ord recall | 0.0524 | 0.1040 | 0.2020 | 0.3673 | 0.5817 |
| K1_128_occfrac_128_p128 | binarize | M | 0.0005 | 0.0022 | 0.0081 | 0.0260 | 0.0657 |
| K1_128_occfrac_128_p128 | binarize | ord recall | 0.1152 | 0.2206 | 0.3872 | 0.5827 | 0.7521 |

## Isolated / crowded thin features (walls+gaps, L/h < 1)

`crowded` is every feature that is not isolated; `crowded_ge3` is the subset with a crowded own cell (decision 65). M old: greedy matching at 0.002; M mir: capped tolerance. Counts summed over the shapes and axes.

| run | res | group | features | M old | M mir (capped) |
|---|---|---|---|---|---|
| K1_128_hits_8_p128 | 128^2 | all | 726970 | 0.0412 | 0.0164 |
| K1_128_hits_8_p128 | 128^2 | isolated | 282060 | 0.0184 | 0.0096 |
| K1_128_hits_8_p128 | 128^2 | crowded | 444910 | 0.0557 | 0.0207 |
| K1_128_hits_8_p128 | 128^2 | crowded_ge3 | 107267 | 0.0751 | 0.0104 |
| K1_128_occfrac_128_p128 | 128^2 | all | 726970 | 0.0071 | 0.0046 |
| K1_128_occfrac_128_p128 | 128^2 | isolated | 282060 | 0.0108 | 0.0066 |
| K1_128_occfrac_128_p128 | 128^2 | crowded | 444910 | 0.0047 | 0.0034 |
| K1_128_occfrac_128_p128 | 128^2 | crowded_ge3 | 107267 | 0.0005 | 0.0000 |
| hits_8 | 64^2 | all | 726970 | 0.0306 | 0.0136 |
| hits_8 | 64^2 | isolated | 282060 | 0.0094 | 0.0051 |
| hits_8 | 64^2 | crowded | 444910 | 0.0440 | 0.0190 |
| hits_8 | 64^2 | crowded_ge3 | 107267 | 0.0523 | 0.0077 |
| occfrac_128 | 64^2 | all | 726970 | 0.0034 | 0.0024 |
| occfrac_128 | 64^2 | isolated | 282060 | 0.0044 | 0.0029 |
| occfrac_128 | 64^2 | crowded | 444910 | 0.0028 | 0.0022 |
| occfrac_128 | 64^2 | crowded_ge3 | 107267 | 0.0001 | 0.0000 |
| points_strong | 64^2 | all | 726970 | 0.0029 | 0.0014 |
| points_strong | 64^2 | isolated | 282060 | 0.0046 | 0.0024 |
| points_strong | 64^2 | crowded | 444910 | 0.0018 | 0.0007 |
| points_strong | 64^2 | crowded_ge3 | 107267 | 0.0023 | 0.0004 |

