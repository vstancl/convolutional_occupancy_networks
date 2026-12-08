# F2b evaluation report: F1 dumps (val 0-199), checks C1 and C0, model row descriptive

Descriptive report. No parameter is changed; the model-decoder rows are out of band in the tuning and are not used for any verdict beyond the fixed lines below.

- h5 commit: `b1a0b7eb18af58f6955a1976cd52743dc70c357d` (working tree NOT clean at run time)
- csgbox commit: `529a946bc049ffc0cb8fa0a9b57be82bcb049593`
- Tuning used: `/home/wish/PhD/convonet/h5/results/f2b/tune.json`; S_F1 settings: k1_1_occfrac_128_binarize sigma_e 0.2, kappa 4, in band False, k1_128_occfrac_128_p128 sigma_e 0.2, kappa 4, in band False.
- Runtime: 311.8 s on 24 workers.
- Check C1: PASS (`c1.md`).
- Check C0: PASS (hits_8 and binarize rows against `h5/results/f1_mir/report.json`).

## Verdict

- V1: model-decoder row invalid (no tuning point in the ratio band); the K1-128 verdict of 3 Dec 2026 stands (binarize).
- V2 (R3n): not evaluated (model-decoder row invalid).

## 64^2 planes

| row | status | M old | M mir (capped) | ord recall old | ord recall mir | F1 | precision | decoded/GT | in band |
|---|---|---|---|---|---|---|---|---|---|
| 64^2 hits_8 | valid (stored hits) | 0.03058 | 0.01360 | 0.1976 | 0.1976 | 0.1761 | 0.1815 | 0.9418 | True |
| 64^2 occfrac_128 binarize | valid (stored hits) | 0.00338 | 0.00243 | 0.2642 | 0.2642 | 0.2096 | 0.2203 | 0.9076 | True |
| 64^2 occfrac_128 S_F1 model | out of band in tuning: invalid (F2b rule), descriptive only | 0.00000 | 0.00000 | 0.2530 | 0.2530 | 0.2143 | 0.2568 | 0.7161 | False |

Isolated / crowded thin features (walls and gaps, L/h < 1): features n, M old, M mir.

| row | group | features | M old | M mir |
|---|---|---|---|---|
| 64^2 hits_8 | all | 726970 | 0.03058 | 0.01360 |
| 64^2 hits_8 | isolated | 282060 | 0.00943 | 0.00508 |
| 64^2 hits_8 | crowded | 444910 | 0.04400 | 0.01901 |
| 64^2 hits_8 | crowded_ge3 | 107267 | 0.05231 | 0.00774 |
| 64^2 occfrac_128 binarize | all | 726970 | 0.00338 | 0.00243 |
| 64^2 occfrac_128 binarize | isolated | 282060 | 0.00437 | 0.00287 |
| 64^2 occfrac_128 binarize | crowded | 444910 | 0.00276 | 0.00216 |
| 64^2 occfrac_128 binarize | crowded_ge3 | 107267 | 0.00006 | 0.00002 |
| 64^2 occfrac_128 S_F1 model | all | 726970 | 0.00000 | 0.00000 |
| 64^2 occfrac_128 S_F1 model | isolated | 282060 | 0.00000 | 0.00000 |
| 64^2 occfrac_128 S_F1 model | crowded | 444910 | 0.00000 | 0.00000 |
| 64^2 occfrac_128 S_F1 model | crowded_ge3 | 107267 | 0.00000 | 0.00000 |

Sweep: M and ordinary recall against the tolerance c h (mir).

| row | quantity | c=0.0625 | c=0.125 | c=0.25 | c=0.5 | c=1 |
|---|---|---|---|---|---|---|
| 64^2 hits_8 | M | 0.00234 | 0.00937 | 0.03554 | 0.11025 | 0.25909 |
| 64^2 hits_8 | ord recall | 0.0547 | 0.1086 | 0.2112 | 0.3841 | 0.6034 |
| 64^2 occfrac_128 binarize | M | 0.00024 | 0.00104 | 0.00384 | 0.01399 | 0.03822 |
| 64^2 occfrac_128 binarize | ord recall | 0.0775 | 0.1515 | 0.2803 | 0.4607 | 0.6542 |
| 64^2 occfrac_128 S_F1 model | M | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00019 |
| 64^2 occfrac_128 S_F1 model | ord recall | 0.0738 | 0.1447 | 0.2686 | 0.4449 | 0.6344 |

## 128^2 planes

| row | status | M old | M mir (capped) | ord recall old | ord recall mir | F1 | precision | decoded/GT | in band |
|---|---|---|---|---|---|---|---|---|---|
| 128^2 hits_8 | valid (stored hits) | 0.04124 | 0.01641 | 0.1890 | 0.1890 | 0.1727 | 0.1766 | 0.9563 | True |
| 128^2 occfrac_128 binarize | valid (stored hits) | 0.00708 | 0.00463 | 0.3677 | 0.3677 | 0.2791 | 0.2812 | 0.9852 | True |
| 128^2 occfrac_128 S_F1 model | out of band in tuning: invalid (F2b rule), descriptive only | 0.00000 | 0.00000 | 0.3493 | 0.3493 | 0.2897 | 0.3405 | 0.7404 | False |

Isolated / crowded thin features (walls and gaps, L/h < 1): features n, M old, M mir.

| row | group | features | M old | M mir |
|---|---|---|---|---|
| 128^2 hits_8 | all | 726970 | 0.04124 | 0.01641 |
| 128^2 hits_8 | isolated | 282060 | 0.01844 | 0.00957 |
| 128^2 hits_8 | crowded | 444910 | 0.05570 | 0.02074 |
| 128^2 hits_8 | crowded_ge3 | 107267 | 0.07509 | 0.01037 |
| 128^2 occfrac_128 binarize | all | 726970 | 0.00708 | 0.00463 |
| 128^2 occfrac_128 binarize | isolated | 282060 | 0.01079 | 0.00657 |
| 128^2 occfrac_128 binarize | crowded | 444910 | 0.00472 | 0.00340 |
| 128^2 occfrac_128 binarize | crowded_ge3 | 107267 | 0.00050 | 0.00001 |
| 128^2 occfrac_128 S_F1 model | all | 726970 | 0.00000 | 0.00000 |
| 128^2 occfrac_128 S_F1 model | isolated | 282060 | 0.00000 | 0.00000 |
| 128^2 occfrac_128 S_F1 model | crowded | 444910 | 0.00000 | 0.00000 |
| 128^2 occfrac_128 S_F1 model | crowded_ge3 | 107267 | 0.00000 | 0.00000 |

Sweep: M and ordinary recall against the tolerance c h (mir).

| row | quantity | c=0.0625 | c=0.125 | c=0.25 | c=0.5 | c=1 |
|---|---|---|---|---|---|---|
| 128^2 hits_8 | M | 0.00319 | 0.01273 | 0.04876 | 0.15061 | 0.32639 |
| 128^2 hits_8 | ord recall | 0.0524 | 0.1040 | 0.2020 | 0.3673 | 0.5817 |
| 128^2 occfrac_128 binarize | M | 0.00053 | 0.00221 | 0.00807 | 0.02596 | 0.06571 |
| 128^2 occfrac_128 binarize | ord recall | 0.1152 | 0.2206 | 0.3872 | 0.5827 | 0.7521 |
| 128^2 occfrac_128 S_F1 model | M | 0.00000 | 0.00000 | 0.00000 | 0.00004 | 0.00050 |
| 128^2 occfrac_128 S_F1 model | ord recall | 0.1095 | 0.2098 | 0.3680 | 0.5592 | 0.7283 |

## C0 detail

| row | quantity | ours | f1_mir report | pass |
|---|---|---|---|---|
| 64^2 hits_8 | M old | 0.03058448079012889 | 0.03058448079012889 | PASS |
| 64^2 hits_8 | M mir | 0.013603037264261248 | 0.013603037264261248 | PASS |
| 64^2 hits_8 | F1 | 0.17607815063625806 | 0.17607815063625806 | PASS |
| 64^2 hits_8 | precision | 0.18151417038761888 | 0.18151417038761888 | PASS |
| 64^2 hits_8 | ord recall old | 0.19759265854636673 | 0.19759265854636673 | PASS |
| 64^2 hits_8 | ratio | 0.9418452610578288 | 0.9418452610578288 | PASS |
| 64^2 occfrac_128 binarize | M old | 0.0033825329793526556 | 0.0033825329793526556 | PASS |
| 64^2 occfrac_128 binarize | M mir | 0.0024333878977124226 | 0.0024333878977124226 | PASS |
| 64^2 occfrac_128 binarize | F1 | 0.2096269746130005 | 0.2096269746130005 | PASS |
| 64^2 occfrac_128 binarize | precision | 0.22029315977883263 | 0.22029315977883263 | PASS |
| 64^2 occfrac_128 binarize | ord recall old | 0.264217360206968 | 0.264217360206968 | PASS |
| 64^2 occfrac_128 binarize | ratio | 0.9076358207684765 | 0.9076358207684765 | PASS |
| 128^2 hits_8 | M old | 0.04124241715614124 | 0.04124241715614124 | PASS |
| 128^2 hits_8 | M mir | 0.016406454186555154 | 0.016406454186555154 | PASS |
| 128^2 hits_8 | F1 | 0.17267747796395352 | 0.17267747796395352 | PASS |
| 128^2 hits_8 | precision | 0.17662451335780405 | 0.17662451335780405 | PASS |
| 128^2 hits_8 | ord recall old | 0.18898012477820755 | 0.18898012477820755 | PASS |
| 128^2 hits_8 | ratio | 0.9562828649237651 | 0.9562828649237651 | PASS |
| 128^2 occfrac_128 binarize | M old | 0.007078696507421214 | 0.007078696507421214 | PASS |
| 128^2 occfrac_128 binarize | M mir | 0.004632928456470006 | 0.004632928456470006 | PASS |
| 128^2 occfrac_128 binarize | F1 | 0.2790780066795097 | 0.2790780066795097 | PASS |
| 128^2 occfrac_128 binarize | precision | 0.28117163269827206 | 0.28117163269827206 | PASS |
| 128^2 occfrac_128 binarize | ord recall old | 0.36765606827613867 | 0.36765606827613867 | PASS |
| 128^2 occfrac_128 binarize | ratio | 0.9852179118029172 | 0.9852179118029172 | PASS |
