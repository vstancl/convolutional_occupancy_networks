# F2-2h: ordinary-surface recall of head A and occfrac_128 at 10k, 20k, 30k (mir matching)

Shapes: first 200 of val, 4096 fixed rays each; device cpu; network time 664 s; wall time 726 s. Tolerance per hit: min(d, 0.25 x local thickness), d = 0.002, h/2, h (h = 0.00859383). ord |dt|/h: ordinary GT hits matched at h, distance to their matched decoded hit in units of h.

| model | iteration | setting | decoded/GT | ord recall 0.002 | ord recall h/2 | ord recall h | all recall 0.002 | all recall h/2 | all recall h | M mir 0.002 | ord |dt|/h median (matched at h) | ord |dt|/h p90 (matched at h) | ordinary GT hits |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| head_a_p128 | 10000 | sign=0.6, pair=0.3 | 1.220 | 0.0494 | 0.1046 | 0.1905 | 0.0407 | 0.0805 | 0.1400 | 0.0101 | 0.453 | 0.875 | 1117418 |
| head_a_p128 | 10000 | sign=0.6, pair=0.5 | 1.197 | 0.0494 | 0.1046 | 0.1905 | 0.0371 | 0.0766 | 0.1360 | 0.0014 | 0.453 | 0.875 | 1117418 |
| occfrac_128_p128 | 10000 | binarize | 1.062 | 0.1277 | 0.2521 | 0.4086 | 0.0986 | 0.1897 | 0.2991 | 0.0027 | 0.389 | 0.843 | 1117418 |
| head_a_p128 | 20000 | sign=0.6, pair=0.3 | 1.033 | 0.0746 | 0.1486 | 0.2470 | 0.0641 | 0.1179 | 0.1863 | 0.0236 | 0.402 | 0.852 | 1117418 |
| head_a_p128 | 20000 | sign=0.6, pair=0.5 | 0.998 | 0.0746 | 0.1485 | 0.2469 | 0.0581 | 0.1115 | 0.1798 | 0.0057 | 0.402 | 0.852 | 1117418 |
| occfrac_128_p128 | 20000 | binarize | 0.957 | 0.1748 | 0.3347 | 0.5168 | 0.1316 | 0.2479 | 0.3753 | 0.0026 | 0.361 | 0.824 | 1117418 |
| head_a_p128 | 30000 | sign=0.6, pair=0.3 | 1.016 | 0.0702 | 0.1390 | 0.2272 | 0.0652 | 0.1158 | 0.1773 | 0.0324 | 0.394 | 0.844 | 1117418 |
| head_a_p128 | 30000 | sign=0.6, pair=0.5 | 0.971 | 0.0701 | 0.1387 | 0.2269 | 0.0580 | 0.1080 | 0.1694 | 0.0142 | 0.394 | 0.844 | 1117418 |
| occfrac_128_p128 | 30000 | binarize | 0.960 | 0.2262 | 0.4050 | 0.5922 | 0.1694 | 0.3001 | 0.4316 | 0.0026 | 0.323 | 0.802 | 1117418 |
