# F3c-3 tuning: decoding betas of the CRF heads on the tuning shapes (val 200-249) (F3c-6: context on hits_8)

Shapes 50 (val positions 200-249), all 3 x 128^2 rays each. Device cuda. Code HEAD c9c7df1805e18577f0bcb25652e557803288efcd. Run time 631 s. Run dir `/home/wish/PhD/data/csgbox/h5_runs/f3c_hits8_s0`.

Ratio band [0.8, 1.25]; ordinary recall at 0.002 >= base - 0.01 (base 0.1813, limit 0.1713); selection by F at h/2 pooled over [0,2). Base: hits_8 s0 thr {"thr": 0.8} {"thr": 0.8}.

## Checkpoints (lowest tuning NLL)

| head | iteration | tuning NLL | file |
|---|---|---|---|
| ctx_h8 | 20000 | 3.7711 | `/home/wish/PhD/data/csgbox/h5_runs/f3c_hits8_s0/model_it20000.pt` |

## NLL curve on the tuning shapes (mean per ray; offset L1 mean over the masked slots)

| iteration | context NLL | offset L1 |
|---|---|---|
| 2000 | 3.9319 | 0.2348 |
| 4000 | 3.8891 | 0.2338 |
| 6000 | 3.8424 | 0.2334 |
| 8000 | 3.8259 | 0.2329 |
| 10000 | 3.8631 | 0.2330 |
| 12000 | 3.8028 | 0.2328 |
| 14000 | 3.7985 | 0.2324 |
| 16000 | 3.7735 | 0.2321 |
| 18000 | 3.7785 | 0.2321 |
| 20000 | 3.7711 | 0.2321 |

## Selection: ctx_h8

Case criterion: a setting meets the full criterion.
Selected ctx_h8 learned beta_pair=1.5, beta_switch=0.5: decoded/GT 0.810, ordinary recall 0.1908, pooled F at h/2 0.1825. Extended grid: no.

| candidate | decoded/GT | in band | ord recall 0.002 | F [0,2) h/2 | F [0,1) h/2 | F [1,2) h/2 | status |
|---|---|---|---|---|---|---|---|
| ctx_h8 learned beta_pair=-1, beta_switch=-0.5 | 0.632 | no | 0.1812 | 0.1090 | 0.1311 | 0.0773 |  |
| ctx_h8 learned beta_pair=-1, beta_switch=-0.25 | 0.666 | no | 0.1840 | 0.1324 | 0.1538 | 0.0973 |  |
| ctx_h8 learned beta_pair=-1, beta_switch=0 | 0.706 | no | 0.1865 | 0.1510 | 0.1743 | 0.1077 |  |
| ctx_h8 learned beta_pair=-1, beta_switch=0.25 | 0.751 | no | 0.1888 | 0.1591 | 0.1836 | 0.1083 |  |
| ctx_h8 learned beta_pair=-1, beta_switch=0.5 | 0.801 | yes | 0.1908 | 0.1576 | 0.1822 | 0.1025 |  |
| ctx_h8 learned beta_pair=-1, beta_switch=1 | 0.941 | yes | 0.1944 | 0.1239 | 0.1433 | 0.0735 |  |
| ctx_h8 learned beta_pair=-0.5, beta_switch=-0.5 | 0.633 | no | 0.1812 | 0.1176 | 0.1474 | 0.0755 |  |
| ctx_h8 learned beta_pair=-0.5, beta_switch=-0.25 | 0.667 | no | 0.1840 | 0.1378 | 0.1634 | 0.0971 |  |
| ctx_h8 learned beta_pair=-0.5, beta_switch=0 | 0.706 | no | 0.1865 | 0.1543 | 0.1798 | 0.1077 |  |
| ctx_h8 learned beta_pair=-0.5, beta_switch=0.25 | 0.751 | no | 0.1888 | 0.1608 | 0.1864 | 0.1083 |  |
| ctx_h8 learned beta_pair=-0.5, beta_switch=0.5 | 0.801 | yes | 0.1908 | 0.1581 | 0.1831 | 0.1025 |  |
| ctx_h8 learned beta_pair=-0.5, beta_switch=1 | 0.941 | yes | 0.1944 | 0.1240 | 0.1434 | 0.0735 |  |
| ctx_h8 learned beta_pair=0, beta_switch=-0.5 | 0.636 | no | 0.1812 | 0.1416 | 0.1910 | 0.0719 |  |
| ctx_h8 learned beta_pair=0, beta_switch=-0.25 | 0.668 | no | 0.1840 | 0.1551 | 0.1941 | 0.0954 |  |
| ctx_h8 learned beta_pair=0, beta_switch=0 | 0.707 | no | 0.1865 | 0.1628 | 0.1943 | 0.1076 |  |
| ctx_h8 learned beta_pair=0, beta_switch=0.25 | 0.751 | no | 0.1888 | 0.1652 | 0.1935 | 0.1084 |  |
| ctx_h8 learned beta_pair=0, beta_switch=0.5 | 0.801 | yes | 0.1908 | 0.1601 | 0.1863 | 0.1025 |  |
| ctx_h8 learned beta_pair=0, beta_switch=1 | 0.941 | yes | 0.1944 | 0.1241 | 0.1436 | 0.0735 |  |
| ctx_h8 learned beta_pair=0.5, beta_switch=-0.5 | 0.642 | no | 0.1812 | 0.1575 | 0.2208 | 0.0624 |  |
| ctx_h8 learned beta_pair=0.5, beta_switch=-0.25 | 0.672 | no | 0.1840 | 0.1730 | 0.2267 | 0.0910 |  |
| ctx_h8 learned beta_pair=0.5, beta_switch=0 | 0.708 | no | 0.1865 | 0.1783 | 0.2213 | 0.1060 |  |
| ctx_h8 learned beta_pair=0.5, beta_switch=0.25 | 0.752 | no | 0.1888 | 0.1749 | 0.2095 | 0.1084 |  |
| ctx_h8 learned beta_pair=0.5, beta_switch=0.5 | 0.802 | yes | 0.1908 | 0.1645 | 0.1933 | 0.1026 |  |
| ctx_h8 learned beta_pair=0.5, beta_switch=1 | 0.941 | yes | 0.1944 | 0.1249 | 0.1448 | 0.0735 |  |
| ctx_h8 learned beta_pair=1, beta_switch=-0.5 | 0.658 | no | 0.1812 | 0.1615 | 0.2249 | 0.0464 |  |
| ctx_h8 learned beta_pair=1, beta_switch=-0.25 | 0.683 | no | 0.1840 | 0.1763 | 0.2361 | 0.0756 |  |
| ctx_h8 learned beta_pair=1, beta_switch=0 | 0.715 | no | 0.1865 | 0.1889 | 0.2414 | 0.1003 |  |
| ctx_h8 learned beta_pair=1, beta_switch=0.25 | 0.755 | no | 0.1888 | 0.1869 | 0.2302 | 0.1068 |  |
| ctx_h8 learned beta_pair=1, beta_switch=0.5 | 0.803 | yes | 0.1908 | 0.1732 | 0.2072 | 0.1026 |  |
| ctx_h8 learned beta_pair=1, beta_switch=1 | 0.941 | yes | 0.1944 | 0.1269 | 0.1478 | 0.0735 |  |
| ctx_h8 learned beta_pair=1.5, beta_switch=-0.5 | 0.689 | no | 0.1813 | 0.1593 | 0.2089 | 0.0416 |  |
| ctx_h8 learned beta_pair=1.5, beta_switch=-0.25 | 0.712 | no | 0.1841 | 0.1639 | 0.2124 | 0.0561 |  |
| ctx_h8 learned beta_pair=1.5, beta_switch=0 | 0.737 | no | 0.1866 | 0.1752 | 0.2228 | 0.0800 |  |
| ctx_h8 learned beta_pair=1.5, beta_switch=0.25 | 0.769 | no | 0.1888 | 0.1859 | 0.2317 | 0.0982 |  |
| ctx_h8 learned beta_pair=1.5, beta_switch=0.5 | 0.810 | yes | 0.1908 | 0.1825 | 0.2232 | 0.1003 | selected |
| ctx_h8 learned beta_pair=1.5, beta_switch=1 | 0.943 | yes | 0.1944 | 0.1311 | 0.1541 | 0.0733 |  |
| ctx_h8 learned beta_pair=2, beta_switch=-0.5 | 0.741 | no | 0.1816 | 0.1461 | 0.1780 | 0.0449 |  |
| ctx_h8 learned beta_pair=2, beta_switch=-0.25 | 0.763 | no | 0.1844 | 0.1476 | 0.1790 | 0.0520 |  |
| ctx_h8 learned beta_pair=2, beta_switch=0 | 0.786 | no | 0.1868 | 0.1498 | 0.1808 | 0.0616 |  |
| ctx_h8 learned beta_pair=2, beta_switch=0.25 | 0.811 | yes | 0.1890 | 0.1555 | 0.1870 | 0.0759 |  |
| ctx_h8 learned beta_pair=2, beta_switch=0.5 | 0.841 | yes | 0.1909 | 0.1648 | 0.1982 | 0.0885 |  |
| ctx_h8 learned beta_pair=2, beta_switch=1 | 0.953 | yes | 0.1944 | 0.1381 | 0.1646 | 0.0724 |  |
