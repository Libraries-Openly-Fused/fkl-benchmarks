# The E19 crop sweep re-time after the pin move to FKL 9139ee0: old (e19-crop-sweep/) / 304492a (e19-crop-sweep-retime-304492a/, B) / new

The median of the three quiet runs' means (ms) and its spread. new against 304492a and new against old: the change; *exceeds* = larger
than the larger of the two spreads; FLAG = above 3 %. Bound: kernel_only within 3 % of whole_call (the record's criterion).

## fkl_batch whole_call

| N | old | 304492a | new | new vs 304492a | exceeds? | flag | new vs old | exceeds? | flag | bound |
|--:|--:|--:|--:|--:|---|---|--:|---|---|---|
| 1 | 0.0137 (0.69 %) | 0.0138 (0.75 %) | 0.0140 (3.98 %) | +1.79 % | no | no | +2.61 % | no | no | host |
| 10 | 0.0521 (3.47 %) | 0.0526 (11.27 %) | 0.0527 (16.64 %) | +0.21 % | no | no | +1.01 % | no | no | host |
| 20 | 0.0808 (2.16 %) | 0.0786 (4.11 %) | 0.0888 (3.78 %) | +12.94 % | yes | FLAG | +9.84 % | yes | FLAG | host |
| 30 | 0.1116 (1.68 %) | 0.1095 (2.72 %) | 0.1235 (0.51 %) | +12.80 % | yes | FLAG | +10.71 % | yes | FLAG | host |
| 40 | 0.1448 (2.77 %) | 0.1439 (2.01 %) | 0.1603 (3.39 %) | +11.44 % | yes | FLAG | +10.73 % | yes | FLAG | host |
| 50 | 0.1786 (0.35 %) | 0.1785 (0.65 %) | 0.1956 (0.55 %) | +9.60 % | yes | FLAG | +9.50 % | yes | FLAG | host |
| 60 | 0.2123 (1.51 %) | 0.2118 (1.73 %) | 0.2341 (0.60 %) | +10.54 % | yes | FLAG | +10.27 % | yes | FLAG | host |
| 70 | 0.2541 (0.79 %) | 0.2535 (0.98 %) | 0.2763 (2.02 %) | +9.01 % | yes | FLAG | +8.75 % | yes | FLAG | host |
| 80 | 0.2924 (0.69 %) | 0.2906 (1.60 %) | 0.3211 (1.20 %) | +10.48 % | yes | FLAG | +9.82 % | yes | FLAG | host |
| 90 | 0.3256 (0.59 %) | 0.3233 (0.90 %) | 0.3607 (0.81 %) | +11.59 % | yes | FLAG | +10.80 % | yes | FLAG | host |
| 100 | 0.3615 (0.61 %) | 0.3595 (0.23 %) | 0.3940 (0.71 %) | +9.58 % | yes | FLAG | +8.98 % | yes | FLAG | host |
| 110 | 0.3916 (0.65 %) | 0.3932 (1.17 %) | 0.4298 (0.84 %) | +9.31 % | yes | FLAG | +9.76 % | yes | FLAG | host |
| 120 | 0.4288 (0.36 %) | 0.4277 (0.78 %) | 0.4692 (0.99 %) | +9.70 % | yes | FLAG | +9.42 % | yes | FLAG | host |
| 130 | 0.4597 (0.44 %) | 0.4606 (0.36 %) | 0.5054 (0.86 %) | +9.72 % | yes | FLAG | +9.93 % | yes | FLAG | host |
| 140 | 0.4909 (0.89 %) | 0.4903 (1.86 %) | 0.5378 (0.74 %) | +9.69 % | yes | FLAG | +9.56 % | yes | FLAG | host |
| 150 | 0.5211 (0.62 %) | 0.5241 (0.69 %) | 0.5749 (0.69 %) | +9.70 % | yes | FLAG | +10.31 % | yes | FLAG | host |

## fkl_batch kernel_only

| N | old | 304492a | new | new vs 304492a | exceeds? | flag | new vs old | exceeds? | flag | bound |
|--:|--:|--:|--:|--:|---|---|--:|---|---|---|
| 1 | 0.0163 (0.49 %) | 0.0163 (0.51 %) | 0.0167 (0.27 %) | +2.60 % | yes | no | +2.85 % | yes | no | host |
| 10 | 0.0533 (4.43 %) | 0.0521 (8.66 %) | 0.0552 (24.01 %) | +5.82 % | no | FLAG | +3.47 % | no | FLAG | host |
| 20 | 0.0715 (0.11 %) | 0.0715 (1.04 %) | 0.0783 (0.52 %) | +9.50 % | yes | FLAG | +9.42 % | yes | FLAG | host |
| 30 | 0.1018 (0.17 %) | 0.1019 (0.52 %) | 0.1124 (0.13 %) | +10.22 % | yes | FLAG | +10.34 % | yes | FLAG | host |
| 40 | 0.1314 (0.79 %) | 0.1317 (0.12 %) | 0.1456 (0.06 %) | +10.54 % | yes | FLAG | +10.81 % | yes | FLAG | host |
| 50 | 0.1615 (0.15 %) | 0.1615 (0.68 %) | 0.1788 (0.03 %) | +10.72 % | yes | FLAG | +10.69 % | yes | FLAG | host |
| 60 | 0.1952 (0.22 %) | 0.1937 (0.23 %) | 0.2155 (0.38 %) | +11.26 % | yes | FLAG | +10.40 % | yes | FLAG | host |
| 70 | 0.2330 (0.43 %) | 0.2333 (0.76 %) | 0.2564 (2.52 %) | +9.92 % | yes | FLAG | +10.06 % | yes | FLAG | host |
| 80 | 0.2697 (0.68 %) | 0.2699 (0.97 %) | 0.2951 (0.30 %) | +9.36 % | yes | FLAG | +9.41 % | yes | FLAG | host |
| 90 | 0.3019 (0.30 %) | 0.3015 (0.38 %) | 0.3296 (0.58 %) | +9.33 % | yes | FLAG | +9.19 % | yes | FLAG | host |
| 100 | 0.3319 (0.57 %) | 0.3322 (0.28 %) | 0.3637 (0.06 %) | +9.48 % | yes | FLAG | +9.59 % | yes | FLAG | host |
| 110 | 0.3628 (0.09 %) | 0.3626 (0.21 %) | 0.3966 (0.06 %) | +9.38 % | yes | FLAG | +9.31 % | yes | FLAG | host |
| 120 | 0.3936 (0.13 %) | 0.3936 (0.14 %) | 0.4315 (0.23 %) | +9.63 % | yes | FLAG | +9.61 % | yes | FLAG | host |
| 130 | 0.4221 (0.23 %) | 0.4222 (0.15 %) | 0.4633 (0.10 %) | +9.73 % | yes | FLAG | +9.74 % | yes | FLAG | host |
| 140 | 0.4506 (0.09 %) | 0.4501 (1.31 %) | 0.4954 (0.31 %) | +10.05 % | yes | FLAG | +9.95 % | yes | FLAG | host |
| 150 | 0.4798 (0.29 %) | 0.4810 (3.07 %) | 0.5284 (0.57 %) | +9.85 % | yes | FLAG | +10.14 % | yes | FLAG | host |

## rpp whole_call

| N | old | 304492a | new | new vs 304492a | exceeds? | flag | new vs old | exceeds? | flag | bound |
|--:|--:|--:|--:|--:|---|---|--:|---|---|---|
| 1 | 0.0231 (23.52 %) | 0.0251 (8.95 %) | 0.0262 (10.58 %) | +4.42 % | no | FLAG | +13.05 % | no | FLAG | host |
| 10 | 0.0838 (4.91 %) | 0.0816 (4.74 %) | 0.0817 (1.24 %) | +0.17 % | no | no | -2.46 % | no | no | host |
| 20 | 0.1323 (0.61 %) | 0.1324 (3.08 %) | 0.1325 (2.82 %) | +0.10 % | no | no | +0.17 % | no | no | GPU |
| 30 | 0.1850 (2.73 %) | 0.1864 (2.71 %) | 0.1851 (2.06 %) | -0.67 % | no | no | +0.09 % | no | no | GPU |
| 40 | 0.2639 (2.33 %) | 0.2631 (0.44 %) | 0.2629 (0.24 %) | -0.08 % | no | no | -0.40 % | no | no | GPU |
| 50 | 0.3565 (0.74 %) | 0.3558 (2.96 %) | 0.3582 (0.94 %) | +0.68 % | no | no | +0.46 % | no | no | GPU |
| 60 | 0.4264 (0.63 %) | 0.4269 (0.22 %) | 0.4266 (0.23 %) | -0.07 % | no | no | +0.05 % | no | no | GPU |
| 70 | 0.4994 (0.46 %) | 0.4982 (0.48 %) | 0.4984 (0.96 %) | +0.05 % | no | no | -0.19 % | no | no | GPU |
| 80 | 0.5770 (1.86 %) | 0.5774 (0.14 %) | 0.5766 (0.13 %) | -0.15 % | yes | no | -0.07 % | no | no | GPU |
| 90 | 0.6731 (0.16 %) | 0.6739 (0.35 %) | 0.6721 (1.96 %) | -0.27 % | no | no | -0.16 % | no | no | GPU |
| 100 | 0.7587 (1.67 %) | 0.7596 (0.21 %) | 0.7584 (0.17 %) | -0.15 % | no | no | -0.03 % | no | no | GPU |
| 110 | 0.8462 (0.06 %) | 0.8466 (0.22 %) | 0.8469 (0.13 %) | +0.03 % | no | no | +0.07 % | no | no | GPU |
| 120 | 0.9357 (0.16 %) | 0.9359 (0.05 %) | 0.9357 (0.02 %) | -0.03 % | no | no | +0.00 % | no | no | GPU |
| 130 | 1.0123 (0.11 %) | 1.0119 (0.08 %) | 1.0114 (0.17 %) | -0.05 % | no | no | -0.09 % | no | no | GPU |
| 140 | 1.0879 (0.14 %) | 1.0873 (0.78 %) | 1.0870 (0.13 %) | -0.03 % | no | no | -0.08 % | no | no | GPU |
| 150 | 1.1583 (0.06 %) | 1.1593 (2.98 %) | 1.1583 (1.86 %) | -0.08 % | no | no | +0.00 % | no | no | GPU |

## rpp kernel_only

| N | old | 304492a | new | new vs 304492a | exceeds? | flag | new vs old | exceeds? | flag | bound |
|--:|--:|--:|--:|--:|---|---|--:|---|---|---|
| 1 | 0.0278 (0.08 %) | 0.0279 (0.67 %) | 0.0279 (0.16 %) | -0.03 % | no | no | +0.25 % | yes | no | host |
| 10 | 0.0783 (8.57 %) | 0.0774 (4.70 %) | 0.0772 (5.33 %) | -0.21 % | no | no | -1.37 % | no | no | host |
| 20 | 0.1351 (0.09 %) | 0.1349 (6.31 %) | 0.1348 (0.12 %) | -0.07 % | no | no | -0.23 % | yes | no | GPU |
| 30 | 0.1858 (2.87 %) | 0.1858 (5.37 %) | 0.1859 (3.03 %) | +0.05 % | no | no | +0.09 % | no | no | GPU |
| 40 | 0.2580 (2.47 %) | 0.2577 (0.06 %) | 0.2579 (0.08 %) | +0.08 % | no | no | -0.03 % | no | no | GPU |
| 50 | 0.3531 (0.95 %) | 0.3502 (3.16 %) | 0.3532 (1.07 %) | +0.84 % | no | no | +0.03 % | no | no | GPU |
| 60 | 0.4209 (0.03 %) | 0.4211 (0.10 %) | 0.4210 (0.09 %) | -0.02 % | no | no | +0.03 % | no | no | GPU |
| 70 | 0.4952 (0.39 %) | 0.4946 (0.56 %) | 0.4960 (0.27 %) | +0.28 % | no | no | +0.17 % | no | no | GPU |
| 80 | 0.5731 (0.91 %) | 0.5732 (0.09 %) | 0.5727 (0.07 %) | -0.09 % | yes | no | -0.07 % | no | no | GPU |
| 90 | 0.6674 (0.14 %) | 0.6672 (0.24 %) | 0.6666 (1.97 %) | -0.09 % | no | no | -0.12 % | no | no | GPU |
| 100 | 0.7502 (0.60 %) | 0.7510 (0.10 %) | 0.7503 (0.09 %) | -0.09 % | no | no | +0.01 % | no | no | GPU |
| 110 | 0.8384 (0.15 %) | 0.8390 (0.11 %) | 0.8388 (0.06 %) | -0.03 % | no | no | +0.04 % | no | no | GPU |
| 120 | 0.9283 (0.01 %) | 0.9287 (0.12 %) | 0.9280 (0.06 %) | -0.07 % | no | no | -0.02 % | no | no | GPU |
| 130 | 1.0055 (0.04 %) | 1.0058 (0.04 %) | 1.0056 (0.14 %) | -0.01 % | no | no | +0.01 % | no | no | GPU |
| 140 | 1.0816 (0.11 %) | 1.0812 (3.54 %) | 1.0809 (0.06 %) | -0.02 % | no | no | -0.06 % | no | no | GPU |
| 150 | 1.1530 (0.06 %) | 1.1539 (2.58 %) | 1.1524 (1.84 %) | -0.13 % | no | no | -0.05 % | no | no | GPU |

## rpp / fkl_batch: the median (min-max) of the three per-run ratios

| N | interval | old | 304492a | new |
|--:|---|--:|--:|--:|
| 1 | whole_call | 1.70 (1.68-2.09) | 1.81 (1.69-1.85) | 1.87 (1.73-2.00) |
| 1 | kernel_only | 1.71 (1.71-1.72) | 1.71 (1.71-1.72) | 1.67 (1.67-1.67) |
| 10 | whole_call | 1.61 (1.50-1.64) | 1.55 (1.49-1.75) | 1.56 (1.48-1.74) |
| 10 | kernel_only | 1.49 (1.43-1.58) | 1.52 (1.44-1.62) | 1.44 (1.29-1.71) |
| 20 | whole_call | 1.64 (1.64-1.66) | 1.65 (1.63-1.69) | 1.50 (1.46-1.55) |
| 20 | kernel_only | 1.89 (1.89-1.89) | 1.89 (1.81-1.91) | 1.72 (1.72-1.73) |
| 30 | whole_call | 1.65 (1.63-1.66) | 1.70 (1.69-1.71) | 1.50 (1.47-1.50) |
| 30 | kernel_only | 1.82 (1.78-1.83) | 1.82 (1.82-1.91) | 1.65 (1.61-1.65) |
| 40 | whole_call | 1.80 (1.78-1.85) | 1.83 (1.80-1.84) | 1.64 (1.62-1.68) |
| 40 | kernel_only | 1.96 (1.93-1.96) | 1.96 (1.96-1.96) | 1.77 (1.77-1.77) |
| 50 | whole_call | 2.00 (1.99-2.01) | 2.00 (1.95-2.01) | 1.83 (1.81-1.84) |
| 50 | kernel_only | 2.18 (2.17-2.19) | 2.17 (2.14-2.19) | 1.97 (1.96-1.98) |
| 60 | whole_call | 2.00 (1.99-2.01) | 2.02 (2.00-2.03) | 1.82 (1.82-1.83) |
| 60 | kernel_only | 2.16 (2.15-2.16) | 2.17 (2.17-2.18) | 1.95 (1.95-1.95) |
| 70 | whole_call | 1.97 (1.96-1.98) | 1.96 (1.95-1.98) | 1.80 (1.78-1.80) |
| 70 | kernel_only | 2.13 (2.12-2.13) | 2.12 (2.12-2.14) | 1.93 (1.90-1.94) |
| 80 | whole_call | 1.96 (1.94-1.98) | 1.99 (1.96-1.99) | 1.80 (1.78-1.81) |
| 80 | kernel_only | 2.12 (2.12-2.13) | 2.12 (2.11-2.12) | 1.94 (1.94-1.95) |
| 90 | whole_call | 2.07 (2.06-2.07) | 2.08 (2.07-2.08) | 1.87 (1.83-1.88) |
| 90 | kernel_only | 2.21 (2.21-2.22) | 2.21 (2.21-2.22) | 2.02 (1.99-2.02) |
| 100 | whole_call | 2.10 (2.08-2.10) | 2.11 (2.11-2.11) | 1.93 (1.92-1.93) |
| 100 | kernel_only | 2.26 (2.26-2.26) | 2.26 (2.26-2.26) | 2.06 (2.06-2.06) |
| 110 | whole_call | 2.16 (2.15-2.17) | 2.15 (2.15-2.17) | 1.97 (1.96-1.98) |
| 110 | kernel_only | 2.31 (2.31-2.32) | 2.31 (2.31-2.32) | 2.11 (2.11-2.12) |
| 120 | whole_call | 2.18 (2.18-2.19) | 2.19 (2.19-2.21) | 1.99 (1.99-2.01) |
| 120 | kernel_only | 2.36 (2.36-2.36) | 2.36 (2.36-2.36) | 2.15 (2.15-2.15) |
| 130 | whole_call | 2.20 (2.20-2.21) | 2.20 (2.20-2.20) | 2.00 (2.00-2.01) |
| 130 | kernel_only | 2.38 (2.38-2.38) | 2.38 (2.38-2.39) | 2.17 (2.17-2.17) |
| 140 | whole_call | 2.21 (2.21-2.23) | 2.22 (2.21-2.23) | 2.02 (2.02-2.03) |
| 140 | kernel_only | 2.40 (2.40-2.40) | 2.40 (2.40-2.45) | 2.18 (2.18-2.18) |
| 150 | whole_call | 2.22 (2.21-2.22) | 2.21 (2.19-2.24) | 2.01 (1.99-2.02) |
| 150 | kernel_only | 2.40 (2.40-2.41) | 2.36 (2.35-2.40) | 2.18 (2.15-2.18) |

## checks-identity.txt

```
Every run's checks CSV (the data rows: the header and the column names included, the # build lines left out) against the record's
quiet-run1 checks CSV at the same N (e19-crop-sweep/quiet-run1/nNNN/e19_batched_box_checks_GPU_AMD.csv).
80 of 80 runs identical to the record's
```

## kernels-retime.txt

```
The kernels per timed range and the spin coverage (kernels-and-spin.tsv), new against the 304492a re-time's B and the record:
new: 32 of 32 (N, row) with the expected kernels; spin covers 100 of 100 in 32 of 32; kernels and coverage as the 304492a re-time's in 32 and as the record's in 32 of 32; smallest margin 2280.0 us (rpp, N = 130)
```

## Flags: 30 new vs 304492a, 30 new vs old, of 64 (N, row, interval)

- N = 1 rpp whole_call: new vs 304492a +4.42 % (FLAG), new vs old +13.05 % (FLAG)
- N = 10 fkl_batch kernel_only: new vs 304492a +5.82 % (FLAG), new vs old +3.47 % (FLAG)
- N = 20 fkl_batch whole_call: new vs 304492a +12.94 % (FLAG), new vs old +9.84 % (FLAG)
- N = 20 fkl_batch kernel_only: new vs 304492a +9.50 % (FLAG), new vs old +9.42 % (FLAG)
- N = 30 fkl_batch whole_call: new vs 304492a +12.80 % (FLAG), new vs old +10.71 % (FLAG)
- N = 30 fkl_batch kernel_only: new vs 304492a +10.22 % (FLAG), new vs old +10.34 % (FLAG)
- N = 40 fkl_batch whole_call: new vs 304492a +11.44 % (FLAG), new vs old +10.73 % (FLAG)
- N = 40 fkl_batch kernel_only: new vs 304492a +10.54 % (FLAG), new vs old +10.81 % (FLAG)
- N = 50 fkl_batch whole_call: new vs 304492a +9.60 % (FLAG), new vs old +9.50 % (FLAG)
- N = 50 fkl_batch kernel_only: new vs 304492a +10.72 % (FLAG), new vs old +10.69 % (FLAG)
- N = 60 fkl_batch whole_call: new vs 304492a +10.54 % (FLAG), new vs old +10.27 % (FLAG)
- N = 60 fkl_batch kernel_only: new vs 304492a +11.26 % (FLAG), new vs old +10.40 % (FLAG)
- N = 70 fkl_batch whole_call: new vs 304492a +9.01 % (FLAG), new vs old +8.75 % (FLAG)
- N = 70 fkl_batch kernel_only: new vs 304492a +9.92 % (FLAG), new vs old +10.06 % (FLAG)
- N = 80 fkl_batch whole_call: new vs 304492a +10.48 % (FLAG), new vs old +9.82 % (FLAG)
- N = 80 fkl_batch kernel_only: new vs 304492a +9.36 % (FLAG), new vs old +9.41 % (FLAG)
- N = 90 fkl_batch whole_call: new vs 304492a +11.59 % (FLAG), new vs old +10.80 % (FLAG)
- N = 90 fkl_batch kernel_only: new vs 304492a +9.33 % (FLAG), new vs old +9.19 % (FLAG)
- N = 100 fkl_batch whole_call: new vs 304492a +9.58 % (FLAG), new vs old +8.98 % (FLAG)
- N = 100 fkl_batch kernel_only: new vs 304492a +9.48 % (FLAG), new vs old +9.59 % (FLAG)
- N = 110 fkl_batch whole_call: new vs 304492a +9.31 % (FLAG), new vs old +9.76 % (FLAG)
- N = 110 fkl_batch kernel_only: new vs 304492a +9.38 % (FLAG), new vs old +9.31 % (FLAG)
- N = 120 fkl_batch whole_call: new vs 304492a +9.70 % (FLAG), new vs old +9.42 % (FLAG)
- N = 120 fkl_batch kernel_only: new vs 304492a +9.63 % (FLAG), new vs old +9.61 % (FLAG)
- N = 130 fkl_batch whole_call: new vs 304492a +9.72 % (FLAG), new vs old +9.93 % (FLAG)
- N = 130 fkl_batch kernel_only: new vs 304492a +9.73 % (FLAG), new vs old +9.74 % (FLAG)
- N = 140 fkl_batch whole_call: new vs 304492a +9.69 % (FLAG), new vs old +9.56 % (FLAG)
- N = 140 fkl_batch kernel_only: new vs 304492a +10.05 % (FLAG), new vs old +9.95 % (FLAG)
- N = 150 fkl_batch whole_call: new vs 304492a +9.70 % (FLAG), new vs old +10.31 % (FLAG)
- N = 150 fkl_batch kernel_only: new vs 304492a +9.85 % (FLAG), new vs old +10.14 % (FLAG)
