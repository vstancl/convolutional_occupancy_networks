# F3c-3 tuning: decoding betas of the CRF heads on the tuning shapes (val 200-249)

Shapes 50 (val positions 200-249), all 3 x 128^2 rays each. Device cuda. Code HEAD 0ead2dee2e75d0b9c9a1a1eff08ff6cb67359012. Run time 1184 s. Run dir `/home/wish/PhD/data/csgbox/h5_runs/f3c_head_a_s0`.

Ratio band [0.8, 1.25]; ordinary recall at 0.002 >= base - 0.01 (base 0.3439, limit 0.3339); selection by F at h/2 pooled over [0,2). Base: head A s0 {"kappa": 0.25, "thr_pair": 0.25}.

## Checkpoints (lowest tuning NLL)

| head | iteration | tuning NLL | file |
|---|---|---|---|
| grammar | 12000 | 3.7752 | `/home/wish/PhD/data/csgbox/h5_runs/f3c_head_a_s0/model_it12000.pt` |
| context | 20000 | 3.2608 | `/home/wish/PhD/data/csgbox/h5_runs/f3c_head_a_s0/model_it20000.pt` |

## NLL curve on the tuning shapes (mean per ray)

| iteration | grammar | context |
|---|---|---|
| 2000 | 3.8977 | 3.4042 |
| 4000 | 3.8081 | 3.3380 |
| 6000 | 3.7810 | 3.3313 |
| 8000 | 3.7817 | 3.2974 |
| 10000 | 3.7936 | 3.2991 |
| 12000 | 3.7752 | 3.2864 |
| 14000 | 3.7795 | 3.2768 |
| 16000 | 3.7763 | 3.2615 |
| 18000 | 3.7758 | 3.2733 |
| 20000 | 3.7765 | 3.2608 |

## Selection: grammar

Nothing qualifies: the betas are (0, 0) (default).

| candidate | decoded/GT | in band | ord recall 0.002 | F [0,2) h/2 | F [0,1) h/2 | F [1,2) h/2 | status |
|---|---|---|---|---|---|---|---|
| grammar beta_pair=-1, beta_switch=-0.5 | 0.550 | no | 0.2923 | 0.0912 | 0.1278 | 0.0427 |  |
| grammar beta_pair=-1, beta_switch=-0.25 | 0.573 | no | 0.2965 | 0.1064 | 0.1441 | 0.0548 |  |
| grammar beta_pair=-1, beta_switch=0 | 0.602 | no | 0.3009 | 0.1196 | 0.1570 | 0.0662 |  |
| grammar beta_pair=-1, beta_switch=0.25 | 0.637 | no | 0.3058 | 0.1283 | 0.1646 | 0.0731 |  |
| grammar beta_pair=-1, beta_switch=0.5 | 0.683 | no | 0.3109 | 0.1319 | 0.1663 | 0.0752 |  |
| grammar beta_pair=-1, beta_switch=1 | 0.821 | yes | 0.3205 | 0.1142 | 0.1383 | 0.0642 |  |
| grammar beta_pair=-0.5, beta_switch=-0.5 | 0.551 | no | 0.2923 | 0.0961 | 0.1365 | 0.0420 |  |
| grammar beta_pair=-0.5, beta_switch=-0.25 | 0.573 | no | 0.2965 | 0.1106 | 0.1515 | 0.0545 |  |
| grammar beta_pair=-0.5, beta_switch=0 | 0.602 | no | 0.3009 | 0.1230 | 0.1628 | 0.0659 |  |
| grammar beta_pair=-0.5, beta_switch=0.25 | 0.638 | no | 0.3058 | 0.1310 | 0.1692 | 0.0729 |  |
| grammar beta_pair=-0.5, beta_switch=0.5 | 0.683 | no | 0.3109 | 0.1339 | 0.1694 | 0.0751 |  |
| grammar beta_pair=-0.5, beta_switch=1 | 0.822 | yes | 0.3205 | 0.1150 | 0.1395 | 0.0641 |  |
| grammar beta_pair=0, beta_switch=-0.5 | 0.552 | no | 0.2923 | 0.1047 | 0.1515 | 0.0405 |  |
| grammar beta_pair=0, beta_switch=-0.25 | 0.575 | no | 0.2965 | 0.1171 | 0.1622 | 0.0538 |  |
| grammar beta_pair=0, beta_switch=0 | 0.603 | no | 0.3009 | 0.1284 | 0.1717 | 0.0654 |  |
| grammar beta_pair=0, beta_switch=0.25 | 0.639 | no | 0.3058 | 0.1354 | 0.1763 | 0.0724 |  |
| grammar beta_pair=0, beta_switch=0.5 | 0.684 | no | 0.3109 | 0.1373 | 0.1747 | 0.0747 |  |
| grammar beta_pair=0, beta_switch=1 | 0.822 | yes | 0.3205 | 0.1163 | 0.1415 | 0.0639 |  |
| grammar beta_pair=0.5, beta_switch=-0.5 | 0.556 | no | 0.2923 | 0.1157 | 0.1708 | 0.0354 |  |
| grammar beta_pair=0.5, beta_switch=-0.25 | 0.577 | no | 0.2965 | 0.1258 | 0.1767 | 0.0515 |  |
| grammar beta_pair=0.5, beta_switch=0 | 0.605 | no | 0.3010 | 0.1350 | 0.1822 | 0.0644 |  |
| grammar beta_pair=0.5, beta_switch=0.25 | 0.640 | no | 0.3058 | 0.1405 | 0.1844 | 0.0715 |  |
| grammar beta_pair=0.5, beta_switch=0.5 | 0.685 | no | 0.3110 | 0.1408 | 0.1803 | 0.0738 |  |
| grammar beta_pair=0.5, beta_switch=1 | 0.823 | yes | 0.3205 | 0.1180 | 0.1440 | 0.0635 |  |
| grammar beta_pair=1, beta_switch=-0.5 | 0.565 | no | 0.2924 | 0.1227 | 0.1808 | 0.0246 |  |
| grammar beta_pair=1, beta_switch=-0.25 | 0.584 | no | 0.2966 | 0.1333 | 0.1887 | 0.0440 |  |
| grammar beta_pair=1, beta_switch=0 | 0.610 | no | 0.3010 | 0.1418 | 0.1923 | 0.0619 |  |
| grammar beta_pair=1, beta_switch=0.25 | 0.644 | no | 0.3059 | 0.1465 | 0.1930 | 0.0706 |  |
| grammar beta_pair=1, beta_switch=0.5 | 0.688 | no | 0.3110 | 0.1460 | 0.1877 | 0.0734 |  |
| grammar beta_pair=1, beta_switch=1 | 0.825 | yes | 0.3206 | 0.1205 | 0.1474 | 0.0634 |  |
| grammar beta_pair=1.5, beta_switch=-0.5 | 0.584 | no | 0.2925 | 0.1269 | 0.1784 | 0.0191 |  |
| grammar beta_pair=1.5, beta_switch=-0.25 | 0.600 | no | 0.2967 | 0.1344 | 0.1861 | 0.0311 |  |
| grammar beta_pair=1.5, beta_switch=0 | 0.621 | no | 0.3011 | 0.1442 | 0.1943 | 0.0519 |  |
| grammar beta_pair=1.5, beta_switch=0.25 | 0.652 | no | 0.3059 | 0.1501 | 0.1967 | 0.0672 |  |
| grammar beta_pair=1.5, beta_switch=0.5 | 0.694 | no | 0.3110 | 0.1501 | 0.1924 | 0.0723 |  |
| grammar beta_pair=1.5, beta_switch=1 | 0.828 | yes | 0.3206 | 0.1238 | 0.1517 | 0.0635 |  |
| grammar beta_pair=2, beta_switch=-0.5 | 0.616 | no | 0.2928 | 0.1283 | 0.1691 | 0.0166 |  |
| grammar beta_pair=2, beta_switch=-0.25 | 0.630 | no | 0.2969 | 0.1319 | 0.1727 | 0.0243 |  |
| grammar beta_pair=2, beta_switch=0 | 0.648 | no | 0.3013 | 0.1383 | 0.1790 | 0.0379 |  |
| grammar beta_pair=2, beta_switch=0.25 | 0.672 | no | 0.3061 | 0.1465 | 0.1872 | 0.0561 |  |
| grammar beta_pair=2, beta_switch=0.5 | 0.707 | no | 0.3112 | 0.1507 | 0.1900 | 0.0689 |  |
| grammar beta_pair=2, beta_switch=1 | 0.834 | yes | 0.3207 | 0.1276 | 0.1562 | 0.0631 |  |

## Selection: context

Selected context beta_pair=2, beta_switch=0.5: decoded/GT 0.822, ordinary recall 0.3454, pooled F at h/2 0.1753. Extended grid: yes, context beta_pair=3, beta_switch=-0.5, context beta_pair=3, beta_switch=-0.25, context beta_pair=3, beta_switch=0, context beta_pair=3, beta_switch=0.25, context beta_pair=3, beta_switch=0.5, context beta_pair=3, beta_switch=1.

| candidate | decoded/GT | in band | ord recall 0.002 | F [0,2) h/2 | F [0,1) h/2 | F [1,2) h/2 | status |
|---|---|---|---|---|---|---|---|
| context beta_pair=-1, beta_switch=-0.5 | 0.652 | no | 0.3345 | 0.1195 | 0.1444 | 0.0867 |  |
| context beta_pair=-1, beta_switch=-0.25 | 0.680 | no | 0.3378 | 0.1359 | 0.1597 | 0.1030 |  |
| context beta_pair=-1, beta_switch=0 | 0.712 | no | 0.3407 | 0.1488 | 0.1729 | 0.1136 |  |
| context beta_pair=-1, beta_switch=0.25 | 0.747 | no | 0.3431 | 0.1565 | 0.1805 | 0.1184 |  |
| context beta_pair=-1, beta_switch=0.5 | 0.788 | no | 0.3452 | 0.1575 | 0.1803 | 0.1184 |  |
| context beta_pair=-1, beta_switch=1 | 0.913 | yes | 0.3491 | 0.1299 | 0.1499 | 0.0884 |  |
| context beta_pair=-0.5, beta_switch=-0.5 | 0.652 | no | 0.3345 | 0.1249 | 0.1548 | 0.0851 |  |
| context beta_pair=-0.5, beta_switch=-0.25 | 0.681 | no | 0.3378 | 0.1393 | 0.1660 | 0.1024 |  |
| context beta_pair=-0.5, beta_switch=0 | 0.712 | no | 0.3407 | 0.1514 | 0.1774 | 0.1134 |  |
| context beta_pair=-0.5, beta_switch=0.25 | 0.747 | no | 0.3431 | 0.1584 | 0.1837 | 0.1183 |  |
| context beta_pair=-0.5, beta_switch=0.5 | 0.788 | no | 0.3452 | 0.1589 | 0.1825 | 0.1184 |  |
| context beta_pair=-0.5, beta_switch=1 | 0.914 | yes | 0.3491 | 0.1304 | 0.1508 | 0.0884 |  |
| context beta_pair=0, beta_switch=-0.5 | 0.654 | no | 0.3345 | 0.1424 | 0.1879 | 0.0803 |  |
| context beta_pair=0, beta_switch=-0.25 | 0.681 | no | 0.3378 | 0.1477 | 0.1819 | 0.1002 |  |
| context beta_pair=0, beta_switch=0 | 0.712 | no | 0.3407 | 0.1564 | 0.1864 | 0.1127 |  |
| context beta_pair=0, beta_switch=0.25 | 0.747 | no | 0.3431 | 0.1623 | 0.1904 | 0.1181 |  |
| context beta_pair=0, beta_switch=0.5 | 0.788 | no | 0.3452 | 0.1615 | 0.1868 | 0.1183 |  |
| context beta_pair=0, beta_switch=1 | 0.914 | yes | 0.3491 | 0.1314 | 0.1523 | 0.0884 |  |
| context beta_pair=0.5, beta_switch=-0.5 | 0.660 | no | 0.3346 | 0.1569 | 0.2159 | 0.0701 |  |
| context beta_pair=0.5, beta_switch=-0.25 | 0.685 | no | 0.3378 | 0.1679 | 0.2193 | 0.0936 |  |
| context beta_pair=0.5, beta_switch=0 | 0.714 | no | 0.3407 | 0.1727 | 0.2152 | 0.1100 |  |
| context beta_pair=0.5, beta_switch=0.25 | 0.748 | no | 0.3431 | 0.1695 | 0.2029 | 0.1172 |  |
| context beta_pair=0.5, beta_switch=0.5 | 0.789 | no | 0.3452 | 0.1661 | 0.1945 | 0.1181 |  |
| context beta_pair=0.5, beta_switch=1 | 0.914 | yes | 0.3491 | 0.1330 | 0.1547 | 0.0884 |  |
| context beta_pair=1, beta_switch=-0.5 | 0.674 | no | 0.3346 | 0.1602 | 0.2209 | 0.0536 |  |
| context beta_pair=1, beta_switch=-0.25 | 0.695 | no | 0.3379 | 0.1746 | 0.2333 | 0.0788 |  |
| context beta_pair=1, beta_switch=0 | 0.720 | no | 0.3407 | 0.1857 | 0.2397 | 0.1010 |  |
| context beta_pair=1, beta_switch=0.25 | 0.752 | no | 0.3431 | 0.1866 | 0.2323 | 0.1136 |  |
| context beta_pair=1, beta_switch=0.5 | 0.791 | no | 0.3452 | 0.1782 | 0.2145 | 0.1170 |  |
| context beta_pair=1, beta_switch=1 | 0.914 | yes | 0.3491 | 0.1358 | 0.1591 | 0.0883 |  |
| context beta_pair=1.5, beta_switch=-0.5 | 0.699 | no | 0.3348 | 0.1550 | 0.2056 | 0.0392 |  |
| context beta_pair=1.5, beta_switch=-0.25 | 0.718 | no | 0.3380 | 0.1645 | 0.2151 | 0.0578 |  |
| context beta_pair=1.5, beta_switch=0 | 0.739 | no | 0.3408 | 0.1778 | 0.2283 | 0.0822 |  |
| context beta_pair=1.5, beta_switch=0.25 | 0.764 | no | 0.3432 | 0.1872 | 0.2355 | 0.1024 |  |
| context beta_pair=1.5, beta_switch=0.5 | 0.798 | no | 0.3453 | 0.1857 | 0.2276 | 0.1122 |  |
| context beta_pair=1.5, beta_switch=1 | 0.917 | yes | 0.3491 | 0.1414 | 0.1679 | 0.0877 |  |
| context beta_pair=2, beta_switch=-0.5 | 0.740 | no | 0.3352 | 0.1437 | 0.1795 | 0.0340 |  |
| context beta_pair=2, beta_switch=-0.25 | 0.757 | no | 0.3383 | 0.1477 | 0.1838 | 0.0420 |  |
| context beta_pair=2, beta_switch=0 | 0.775 | no | 0.3411 | 0.1550 | 0.1916 | 0.0569 |  |
| context beta_pair=2, beta_switch=0.25 | 0.795 | no | 0.3434 | 0.1660 | 0.2034 | 0.0795 |  |
| context beta_pair=2, beta_switch=0.5 | 0.822 | yes | 0.3454 | 0.1753 | 0.2125 | 0.0985 | selected |
| context beta_pair=2, beta_switch=1 | 0.926 | yes | 0.3492 | 0.1465 | 0.1759 | 0.0852 |  |
| context beta_pair=3, beta_switch=-0.5 | 0.904 | yes | 0.3373 | 0.1032 | 0.1158 | 0.0344 | extension |
| context beta_pair=3, beta_switch=-0.25 | 0.917 | yes | 0.3402 | 0.1042 | 0.1169 | 0.0375 | extension |
| context beta_pair=3, beta_switch=0 | 0.930 | yes | 0.3427 | 0.1055 | 0.1182 | 0.0411 | extension |
| context beta_pair=3, beta_switch=0.25 | 0.942 | yes | 0.3449 | 0.1075 | 0.1204 | 0.0454 | extension |
| context beta_pair=3, beta_switch=0.5 | 0.956 | yes | 0.3468 | 0.1113 | 0.1242 | 0.0544 | extension |
| context beta_pair=3, beta_switch=1 | 1.013 | yes | 0.3500 | 0.1185 | 0.1350 | 0.0667 | extension |
