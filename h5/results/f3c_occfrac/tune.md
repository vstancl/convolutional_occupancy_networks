# F3c-3 tuning: decoding betas of the CRF heads on the tuning shapes (val 200-249) (F3c-5: context on occfrac)

Shapes 50 (val positions 200-249), all 3 x 128^2 rays each. Device cuda. Code HEAD 508a85b312a1950d0d3893bce916383b001edc18. Run time 1646 s. Run dir `/home/wish/PhD/data/csgbox/h5_runs/f3c_occfrac_s0`.

Ratio band [0.8, 1.25]; ordinary recall at 0.002 >= base - 0.01 (base 0.3501, limit 0.3401); selection by F at h/2 pooled over [0,2). Base: occfrac s0 binarize {"occ_mode": "binarize"} {"occ_mode": "binarize"}.

## Checkpoints (lowest tuning NLL)

| head | iteration | tuning NLL | file |
|---|---|---|---|
| ctx_occ | 20000 | 3.2661 | `/home/wish/PhD/data/csgbox/h5_runs/f3c_occfrac_s0/model_it20000.pt` |

## NLL curve on the tuning shapes (mean per ray; offset L1 mean over the masked slots)

| iteration | context NLL | offset L1 |
|---|---|---|
| 2000 | 3.4444 | 0.2141 |
| 4000 | 3.3857 | 0.2128 |
| 6000 | 3.3602 | 0.2121 |
| 8000 | 3.3239 | 0.2118 |
| 10000 | 3.3184 | 0.2116 |
| 12000 | 3.2999 | 0.2110 |
| 14000 | 3.2919 | 0.2110 |
| 16000 | 3.2716 | 0.2104 |
| 18000 | 3.2766 | 0.2104 |
| 20000 | 3.2661 | 0.2104 |

## Selection: ctx_occ

Case criterion: a setting meets the full criterion.
Selected ctx_occ fraction beta_pair=2, beta_switch=0.5: decoded/GT 0.813, ordinary recall 0.3430, pooled F at h/2 0.1138. Extended grid: yes, ctx_occ learned beta_pair=3, beta_switch=-0.5, ctx_occ learned beta_pair=3, beta_switch=-0.25, ctx_occ learned beta_pair=3, beta_switch=0, ctx_occ learned beta_pair=3, beta_switch=0.25, ctx_occ learned beta_pair=3, beta_switch=0.5, ctx_occ learned beta_pair=3, beta_switch=1, ctx_occ fraction beta_pair=3, beta_switch=-0.5, ctx_occ fraction beta_pair=3, beta_switch=-0.25, ctx_occ fraction beta_pair=3, beta_switch=0, ctx_occ fraction beta_pair=3, beta_switch=0.25, ctx_occ fraction beta_pair=3, beta_switch=0.5, ctx_occ fraction beta_pair=3, beta_switch=1.

| candidate | decoded/GT | in band | ord recall 0.002 | F [0,2) h/2 | F [0,1) h/2 | F [1,2) h/2 | status |
|---|---|---|---|---|---|---|---|
| ctx_occ learned beta_pair=-1, beta_switch=-0.5 | 0.633 | no | 0.3337 | 0.0426 | 0.0460 | 0.0380 |  |
| ctx_occ learned beta_pair=-1, beta_switch=-0.25 | 0.662 | no | 0.3375 | 0.0597 | 0.0647 | 0.0526 |  |
| ctx_occ learned beta_pair=-1, beta_switch=0 | 0.692 | no | 0.3406 | 0.0762 | 0.0834 | 0.0653 |  |
| ctx_occ learned beta_pair=-1, beta_switch=0.25 | 0.726 | no | 0.3434 | 0.0923 | 0.1008 | 0.0783 |  |
| ctx_occ learned beta_pair=-1, beta_switch=0.5 | 0.768 | no | 0.3460 | 0.1039 | 0.1134 | 0.0857 |  |
| ctx_occ learned beta_pair=-1, beta_switch=1 | 0.899 | yes | 0.3508 | 0.0991 | 0.1105 | 0.0705 |  |
| ctx_occ learned beta_pair=-0.5, beta_switch=-0.5 | 0.633 | no | 0.3337 | 0.0444 | 0.0500 | 0.0372 |  |
| ctx_occ learned beta_pair=-0.5, beta_switch=-0.25 | 0.662 | no | 0.3375 | 0.0602 | 0.0658 | 0.0524 |  |
| ctx_occ learned beta_pair=-0.5, beta_switch=0 | 0.692 | no | 0.3406 | 0.0763 | 0.0837 | 0.0652 |  |
| ctx_occ learned beta_pair=-0.5, beta_switch=0.25 | 0.726 | no | 0.3434 | 0.0924 | 0.1010 | 0.0783 |  |
| ctx_occ learned beta_pair=-0.5, beta_switch=0.5 | 0.768 | no | 0.3460 | 0.1039 | 0.1134 | 0.0857 |  |
| ctx_occ learned beta_pair=-0.5, beta_switch=1 | 0.899 | yes | 0.3508 | 0.0991 | 0.1105 | 0.0705 |  |
| ctx_occ learned beta_pair=0, beta_switch=-0.5 | 0.635 | no | 0.3337 | 0.0510 | 0.0656 | 0.0329 |  |
| ctx_occ learned beta_pair=0, beta_switch=-0.25 | 0.662 | no | 0.3375 | 0.0627 | 0.0714 | 0.0511 |  |
| ctx_occ learned beta_pair=0, beta_switch=0 | 0.692 | no | 0.3406 | 0.0771 | 0.0853 | 0.0650 |  |
| ctx_occ learned beta_pair=0, beta_switch=0.25 | 0.726 | no | 0.3434 | 0.0926 | 0.1014 | 0.0782 |  |
| ctx_occ learned beta_pair=0, beta_switch=0.5 | 0.768 | no | 0.3460 | 0.1041 | 0.1137 | 0.0857 |  |
| ctx_occ learned beta_pair=0, beta_switch=1 | 0.899 | yes | 0.3508 | 0.0991 | 0.1105 | 0.0705 |  |
| ctx_occ learned beta_pair=0.5, beta_switch=-0.5 | 0.642 | no | 0.3338 | 0.0651 | 0.0947 | 0.0246 |  |
| ctx_occ learned beta_pair=0.5, beta_switch=-0.25 | 0.666 | no | 0.3375 | 0.0735 | 0.0968 | 0.0430 |  |
| ctx_occ learned beta_pair=0.5, beta_switch=0 | 0.694 | no | 0.3406 | 0.0822 | 0.0967 | 0.0625 |  |
| ctx_occ learned beta_pair=0.5, beta_switch=0.25 | 0.727 | no | 0.3434 | 0.0946 | 0.1055 | 0.0778 |  |
| ctx_occ learned beta_pair=0.5, beta_switch=0.5 | 0.768 | no | 0.3460 | 0.1049 | 0.1153 | 0.0856 |  |
| ctx_occ learned beta_pair=0.5, beta_switch=1 | 0.900 | yes | 0.3508 | 0.0992 | 0.1106 | 0.0705 |  |
| ctx_occ learned beta_pair=1, beta_switch=-0.5 | 0.657 | no | 0.3340 | 0.0812 | 0.1176 | 0.0203 |  |
| ctx_occ learned beta_pair=1, beta_switch=-0.25 | 0.679 | no | 0.3377 | 0.0856 | 0.1203 | 0.0307 |  |
| ctx_occ learned beta_pair=1, beta_switch=0 | 0.703 | no | 0.3407 | 0.0952 | 0.1257 | 0.0511 |  |
| ctx_occ learned beta_pair=1, beta_switch=0.25 | 0.731 | no | 0.3435 | 0.1037 | 0.1253 | 0.0727 |  |
| ctx_occ learned beta_pair=1, beta_switch=0.5 | 0.770 | no | 0.3460 | 0.1086 | 0.1228 | 0.0845 |  |
| ctx_occ learned beta_pair=1, beta_switch=1 | 0.900 | yes | 0.3508 | 0.0997 | 0.1115 | 0.0705 |  |
| ctx_occ learned beta_pair=1.5, beta_switch=-0.5 | 0.686 | no | 0.3344 | 0.0918 | 0.1240 | 0.0207 |  |
| ctx_occ learned beta_pair=1.5, beta_switch=-0.25 | 0.706 | no | 0.3380 | 0.0933 | 0.1252 | 0.0252 |  |
| ctx_occ learned beta_pair=1.5, beta_switch=0 | 0.726 | no | 0.3410 | 0.0967 | 0.1280 | 0.0346 |  |
| ctx_occ learned beta_pair=1.5, beta_switch=0.25 | 0.749 | no | 0.3437 | 0.1056 | 0.1342 | 0.0565 |  |
| ctx_occ learned beta_pair=1.5, beta_switch=0.5 | 0.780 | no | 0.3462 | 0.1149 | 0.1383 | 0.0770 |  |
| ctx_occ learned beta_pair=1.5, beta_switch=1 | 0.902 | yes | 0.3508 | 0.1017 | 0.1147 | 0.0702 |  |
| ctx_occ learned beta_pair=2, beta_switch=-0.5 | 0.736 | no | 0.3353 | 0.0928 | 0.1156 | 0.0241 |  |
| ctx_occ learned beta_pair=2, beta_switch=-0.25 | 0.754 | no | 0.3388 | 0.0939 | 0.1168 | 0.0265 |  |
| ctx_occ learned beta_pair=2, beta_switch=0 | 0.772 | no | 0.3417 | 0.0956 | 0.1186 | 0.0303 |  |
| ctx_occ learned beta_pair=2, beta_switch=0.25 | 0.790 | no | 0.3443 | 0.0991 | 0.1219 | 0.0401 |  |
| ctx_occ learned beta_pair=2, beta_switch=0.5 | 0.813 | yes | 0.3466 | 0.1056 | 0.1275 | 0.0586 |  |
| ctx_occ learned beta_pair=2, beta_switch=1 | 0.913 | yes | 0.3510 | 0.1045 | 0.1207 | 0.0676 |  |
| ctx_occ fraction beta_pair=-1, beta_switch=-0.5 | 0.633 | no | 0.3303 | 0.0427 | 0.0385 | 0.0473 |  |
| ctx_occ fraction beta_pair=-1, beta_switch=-0.25 | 0.662 | no | 0.3341 | 0.0592 | 0.0556 | 0.0630 |  |
| ctx_occ fraction beta_pair=-1, beta_switch=0 | 0.692 | no | 0.3372 | 0.0758 | 0.0743 | 0.0767 |  |
| ctx_occ fraction beta_pair=-1, beta_switch=0.25 | 0.726 | no | 0.3400 | 0.0921 | 0.0930 | 0.0899 |  |
| ctx_occ fraction beta_pair=-1, beta_switch=0.5 | 0.768 | no | 0.3425 | 0.1040 | 0.1063 | 0.0997 |  |
| ctx_occ fraction beta_pair=-1, beta_switch=1 | 0.899 | yes | 0.3472 | 0.0995 | 0.1052 | 0.0892 |  |
| ctx_occ fraction beta_pair=-0.5, beta_switch=-0.5 | 0.633 | no | 0.3303 | 0.0447 | 0.0429 | 0.0466 |  |
| ctx_occ fraction beta_pair=-0.5, beta_switch=-0.25 | 0.662 | no | 0.3341 | 0.0599 | 0.0568 | 0.0629 |  |
| ctx_occ fraction beta_pair=-0.5, beta_switch=0 | 0.692 | no | 0.3372 | 0.0760 | 0.0747 | 0.0767 |  |
| ctx_occ fraction beta_pair=-0.5, beta_switch=0.25 | 0.726 | no | 0.3400 | 0.0923 | 0.0932 | 0.0899 |  |
| ctx_occ fraction beta_pair=-0.5, beta_switch=0.5 | 0.768 | no | 0.3425 | 0.1041 | 0.1063 | 0.0997 |  |
| ctx_occ fraction beta_pair=-0.5, beta_switch=1 | 0.899 | yes | 0.3472 | 0.0995 | 0.1052 | 0.0892 |  |
| ctx_occ fraction beta_pair=0, beta_switch=-0.5 | 0.635 | no | 0.3303 | 0.0524 | 0.0603 | 0.0429 |  |
| ctx_occ fraction beta_pair=0, beta_switch=-0.25 | 0.662 | no | 0.3341 | 0.0629 | 0.0634 | 0.0618 |  |
| ctx_occ fraction beta_pair=0, beta_switch=0 | 0.692 | no | 0.3372 | 0.0769 | 0.0765 | 0.0766 |  |
| ctx_occ fraction beta_pair=0, beta_switch=0.25 | 0.726 | no | 0.3400 | 0.0925 | 0.0937 | 0.0898 |  |
| ctx_occ fraction beta_pair=0, beta_switch=0.5 | 0.768 | no | 0.3425 | 0.1043 | 0.1067 | 0.0997 |  |
| ctx_occ fraction beta_pair=0, beta_switch=1 | 0.899 | yes | 0.3472 | 0.0995 | 0.1053 | 0.0892 |  |
| ctx_occ fraction beta_pair=0.5, beta_switch=-0.5 | 0.642 | no | 0.3304 | 0.0677 | 0.0917 | 0.0359 |  |
| ctx_occ fraction beta_pair=0.5, beta_switch=-0.25 | 0.666 | no | 0.3341 | 0.0753 | 0.0915 | 0.0549 |  |
| ctx_occ fraction beta_pair=0.5, beta_switch=0 | 0.694 | no | 0.3372 | 0.0830 | 0.0897 | 0.0744 |  |
| ctx_occ fraction beta_pair=0.5, beta_switch=0.25 | 0.727 | no | 0.3400 | 0.0949 | 0.0983 | 0.0896 |  |
| ctx_occ fraction beta_pair=0.5, beta_switch=0.5 | 0.768 | no | 0.3425 | 0.1052 | 0.1084 | 0.0997 |  |
| ctx_occ fraction beta_pair=0.5, beta_switch=1 | 0.900 | yes | 0.3472 | 0.0996 | 0.1054 | 0.0892 |  |
| ctx_occ fraction beta_pair=1, beta_switch=-0.5 | 0.657 | no | 0.3306 | 0.0884 | 0.1219 | 0.0358 |  |
| ctx_occ fraction beta_pair=1, beta_switch=-0.25 | 0.679 | no | 0.3343 | 0.0904 | 0.1207 | 0.0449 |  |
| ctx_occ fraction beta_pair=1, beta_switch=0 | 0.703 | no | 0.3373 | 0.0971 | 0.1212 | 0.0639 |  |
| ctx_occ fraction beta_pair=1, beta_switch=0.25 | 0.731 | no | 0.3400 | 0.1040 | 0.1187 | 0.0848 |  |
| ctx_occ fraction beta_pair=1, beta_switch=0.5 | 0.770 | no | 0.3425 | 0.1090 | 0.1163 | 0.0984 |  |
| ctx_occ fraction beta_pair=1, beta_switch=1 | 0.900 | yes | 0.3473 | 0.1002 | 0.1065 | 0.0891 |  |
| ctx_occ fraction beta_pair=1.5, beta_switch=-0.5 | 0.686 | no | 0.3310 | 0.1024 | 0.1340 | 0.0413 |  |
| ctx_occ fraction beta_pair=1.5, beta_switch=-0.25 | 0.706 | no | 0.3346 | 0.1031 | 0.1339 | 0.0447 |  |
| ctx_occ fraction beta_pair=1.5, beta_switch=0 | 0.726 | no | 0.3376 | 0.1046 | 0.1338 | 0.0516 |  |
| ctx_occ fraction beta_pair=1.5, beta_switch=0.25 | 0.749 | no | 0.3402 | 0.1101 | 0.1345 | 0.0707 |  |
| ctx_occ fraction beta_pair=1.5, beta_switch=0.5 | 0.780 | no | 0.3426 | 0.1159 | 0.1330 | 0.0911 |  |
| ctx_occ fraction beta_pair=1.5, beta_switch=1 | 0.902 | yes | 0.3473 | 0.1020 | 0.1102 | 0.0879 |  |
| ctx_occ fraction beta_pair=2, beta_switch=-0.5 | 0.736 | no | 0.3318 | 0.1066 | 0.1300 | 0.0485 |  |
| ctx_occ fraction beta_pair=2, beta_switch=-0.25 | 0.754 | no | 0.3353 | 0.1072 | 0.1308 | 0.0511 |  |
| ctx_occ fraction beta_pair=2, beta_switch=0 | 0.772 | no | 0.3382 | 0.1081 | 0.1316 | 0.0531 |  |
| ctx_occ fraction beta_pair=2, beta_switch=0.25 | 0.790 | no | 0.3407 | 0.1098 | 0.1324 | 0.0592 |  |
| ctx_occ fraction beta_pair=2, beta_switch=0.5 | 0.813 | yes | 0.3430 | 0.1138 | 0.1335 | 0.0752 | selected |
| ctx_occ fraction beta_pair=2, beta_switch=1 | 0.913 | yes | 0.3474 | 0.1048 | 0.1169 | 0.0834 |  |
| ctx_occ learned beta_pair=3, beta_switch=-0.5 | 0.956 | yes | 0.3405 | 0.0694 | 0.0765 | 0.0269 | extension |
| ctx_occ learned beta_pair=3, beta_switch=-0.25 | 0.970 | yes | 0.3437 | 0.0700 | 0.0772 | 0.0283 | extension |
| ctx_occ learned beta_pair=3, beta_switch=0 | 0.982 | yes | 0.3464 | 0.0707 | 0.0780 | 0.0302 | extension |
| ctx_occ learned beta_pair=3, beta_switch=0.25 | 0.994 | yes | 0.3486 | 0.0716 | 0.0790 | 0.0326 | extension |
| ctx_occ learned beta_pair=3, beta_switch=0.5 | 1.006 | yes | 0.3506 | 0.0728 | 0.0801 | 0.0364 | extension |
| ctx_occ learned beta_pair=3, beta_switch=1 | 1.049 | yes | 0.3540 | 0.0781 | 0.0857 | 0.0506 | extension |
| ctx_occ fraction beta_pair=3, beta_switch=-0.5 | 0.956 | yes | 0.3366 | 0.0814 | 0.0889 | 0.0425 | extension |
| ctx_occ fraction beta_pair=3, beta_switch=-0.25 | 0.970 | yes | 0.3397 | 0.0820 | 0.0896 | 0.0461 | extension |
| ctx_occ fraction beta_pair=3, beta_switch=0 | 0.982 | yes | 0.3423 | 0.0826 | 0.0904 | 0.0502 | extension |
| ctx_occ fraction beta_pair=3, beta_switch=0.25 | 0.994 | yes | 0.3445 | 0.0833 | 0.0912 | 0.0549 | extension |
| ctx_occ fraction beta_pair=3, beta_switch=0.5 | 1.006 | yes | 0.3465 | 0.0842 | 0.0921 | 0.0604 | extension |
| ctx_occ fraction beta_pair=3, beta_switch=1 | 1.049 | yes | 0.3498 | 0.0866 | 0.0943 | 0.0616 | extension |
