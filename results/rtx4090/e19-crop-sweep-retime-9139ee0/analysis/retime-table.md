| N | row, interval | old, us (spread) | B 304492a, us (spread) | new 9139ee0, us (spread) | new vs B | exceeds? | new vs old | exceeds? | bound (new) | flag |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | fkl_batch whole_call | 4.71 (1.61 %) | 3.93 (0.67 %) | 4.41 (0.99 %) | +12.00 % | yes (no overlap) | -6.50 % | yes (no overlap) | host-bound | new vs B, new vs old |
| 1 | fkl_batch kernel_only | 4.13 (0.94 %) | 3.46 (1.57 %) | 4.10 (0.00 %) | +18.28 % | yes (no overlap) | -0.72 % | no (no overlap) | host-bound | new vs B |
| 1 | opencv_cuda whole_call | 9.74 (8.23 %) | 9.83 (1.35 %) | 9.81 (1.33 %) | -0.16 % | no | +0.73 % | no | host-bound | - |
| 1 | opencv_cuda kernel_only | 8.65 (3.47 %) | 9.14 (0.78 %) | 9.07 (0.22 %) | -0.85 % | yes (no overlap) | +4.82 % | yes (no overlap) | host-bound | - |
| 1 | npp whole_call | 8.48 (1.09 %) | 8.43 (0.74 %) | 8.48 (2.68 %) | +0.51 % | no (no overlap) | -0.01 % | no | host-bound | - |
| 1 | npp kernel_only | 8.21 (0.27 %) | 8.19 (0.00 %) | 8.19 (0.00 %) | +0.00 % | no | -0.26 % | no | host-bound | - |
| 10 | fkl_batch whole_call | 9.59 (1.00 %) | 9.75 (0.50 %) | 11.38 (0.35 %) | +16.66 % | yes (no overlap) | +18.66 % | yes (no overlap) | GPU-bound | new vs B, new vs old |
| 10 | fkl_batch kernel_only | 9.22 (0.09 %) | 9.22 (0.09 %) | 11.14 (0.12 %) | +20.80 % | yes (no overlap) | +20.83 % | yes (no overlap) | GPU-bound | new vs B, new vs old |
| 10 | opencv_cuda whole_call | 80.75 (0.09 %) | 81.40 (0.23 %) | 80.96 (0.46 %) | -0.54 % | yes (no overlap) | +0.26 % | no | GPU-bound | - |
| 10 | opencv_cuda kernel_only | 78.90 (0.01 %) | 80.41 (0.01 %) | 79.51 (0.04 %) | -1.12 % | yes (no overlap) | +0.77 % | yes (no overlap) | GPU-bound | - |
| 10 | npp whole_call | 72.49 (0.06 %) | 72.82 (0.23 %) | 72.47 (0.22 %) | -0.48 % | yes (no overlap) | -0.03 % | no | GPU-bound | - |
| 10 | npp kernel_only | 72.60 (0.19 %) | 72.70 (0.00 %) | 71.98 (0.14 %) | -1.00 % | yes (no overlap) | -0.86 % | yes (no overlap) | GPU-bound | - |
| 20 | fkl_batch whole_call | 15.81 (0.68 %) | 16.07 (0.23 %) | 19.22 (0.55 %) | +19.61 % | yes (no overlap) | +21.58 % | yes (no overlap) | host-bound | new vs B, new vs old |
| 20 | fkl_batch kernel_only | 15.38 (0.15 %) | 15.56 (0.38 %) | 18.44 (0.04 %) | +18.57 % | yes (no overlap) | +19.92 % | yes (no overlap) | host-bound | new vs B, new vs old |
| 20 | opencv_cuda whole_call | 159.35 (0.54 %) | 160.94 (0.43 %) | 159.58 (0.24 %) | -0.85 % | yes (no overlap) | +0.14 % | no | GPU-bound | - |
| 20 | opencv_cuda kernel_only | 156.91 (0.05 %) | 160.29 (0.01 %) | 158.00 (0.04 %) | -1.43 % | yes (no overlap) | +0.70 % | yes (no overlap) | GPU-bound | - |
| 20 | npp whole_call | 143.46 (0.16 %) | 144.44 (0.10 %) | 143.25 (0.06 %) | -0.83 % | yes (no overlap) | -0.15 % | no (no overlap) | GPU-bound | - |
| 20 | npp kernel_only | 143.54 (0.02 %) | 144.38 (0.01 %) | 143.26 (0.13 %) | -0.78 % | yes (no overlap) | -0.19 % | yes (no overlap) | GPU-bound | - |
| 30 | fkl_batch whole_call | 22.04 (0.55 %) | 22.33 (0.45 %) | 26.80 (0.72 %) | +20.03 % | yes (no overlap) | +21.59 % | yes (no overlap) | GPU-bound | new vs B, new vs old |
| 30 | fkl_batch kernel_only | 21.70 (0.13 %) | 22.28 (0.32 %) | 26.42 (0.12 %) | +18.57 % | yes (no overlap) | +21.72 % | yes (no overlap) | GPU-bound | new vs B, new vs old |
| 30 | opencv_cuda whole_call | 238.84 (0.18 %) | 240.93 (0.08 %) | 238.42 (0.25 %) | -1.05 % | yes (no overlap) | -0.18 % | no (no overlap) | GPU-bound | - |
| 30 | opencv_cuda kernel_only | 236.35 (0.06 %) | 241.67 (0.00 %) | 236.40 (0.08 %) | -2.18 % | yes (no overlap) | +0.02 % | no | GPU-bound | - |
| 30 | npp whole_call | 214.64 (0.08 %) | 216.08 (0.05 %) | 214.67 (0.19 %) | -0.65 % | yes (no overlap) | +0.02 % | no | GPU-bound | - |
| 30 | npp kernel_only | 215.05 (0.02 %) | 215.42 (0.07 %) | 214.13 (0.03 %) | -0.60 % | yes (no overlap) | -0.43 % | yes (no overlap) | GPU-bound | - |
| 40 | fkl_batch whole_call | 28.22 (0.99 %) | 28.66 (0.19 %) | 34.27 (0.08 %) | +19.58 % | yes (no overlap) | +21.47 % | yes (no overlap) | GPU-bound | new vs B, new vs old |
| 40 | fkl_batch kernel_only | 28.01 (0.26 %) | 28.67 (0.00 %) | 33.80 (0.02 %) | +17.90 % | yes (no overlap) | +20.69 % | yes (no overlap) | GPU-bound | new vs B, new vs old |
| 40 | opencv_cuda whole_call | 317.22 (0.14 %) | 321.05 (0.13 %) | 316.90 (0.30 %) | -1.29 % | yes (no overlap) | -0.10 % | no | GPU-bound | - |
| 40 | opencv_cuda kernel_only | 315.07 (0.04 %) | 321.66 (0.03 %) | 314.61 (0.02 %) | -2.19 % | yes (no overlap) | -0.14 % | yes (no overlap) | GPU-bound | - |
| 40 | npp whole_call | 285.63 (0.07 %) | 287.69 (0.01 %) | 285.09 (0.16 %) | -0.90 % | yes (no overlap) | -0.19 % | yes (no overlap) | GPU-bound | - |
| 40 | npp kernel_only | 286.38 (0.05 %) | 286.84 (0.01 %) | 285.04 (0.11 %) | -0.63 % | yes (no overlap) | -0.47 % | yes (no overlap) | GPU-bound | - |
| 50 | fkl_batch whole_call | 34.33 (0.21 %) | 34.75 (0.17 %) | 41.75 (0.05 %) | +20.16 % | yes (no overlap) | +21.61 % | yes (no overlap) | GPU-bound | new vs B, new vs old |
| 50 | fkl_batch kernel_only | 34.22 (0.50 %) | 34.82 (0.00 %) | 41.14 (0.13 %) | +18.17 % | yes (no overlap) | +20.24 % | yes (no overlap) | GPU-bound | new vs B, new vs old |
| 50 | opencv_cuda whole_call | 396.26 (0.15 %) | 400.24 (0.09 %) | 395.98 (0.15 %) | -1.07 % | yes (no overlap) | -0.07 % | no (no overlap) | GPU-bound | - |
| 50 | opencv_cuda kernel_only | 392.85 (0.02 %) | 401.82 (0.02 %) | 392.98 (0.01 %) | -2.20 % | yes (no overlap) | +0.03 % | yes (no overlap) | GPU-bound | - |
| 50 | npp whole_call | 356.90 (0.13 %) | 359.28 (0.04 %) | 356.48 (0.11 %) | -0.78 % | yes (no overlap) | -0.12 % | no | GPU-bound | - |
| 50 | npp kernel_only | 357.64 (0.03 %) | 358.45 (0.01 %) | 356.28 (0.06 %) | -0.61 % | yes (no overlap) | -0.38 % | yes (no overlap) | GPU-bound | - |
| 60 | fkl_batch whole_call | 40.61 (0.15 %) | 41.04 (0.19 %) | 49.62 (1.29 %) | +20.92 % | yes (no overlap) | +22.20 % | yes (no overlap) | GPU-bound | new vs B, new vs old |
| 60 | fkl_batch kernel_only | 40.46 (0.27 %) | 40.96 (0.02 %) | 49.12 (0.06 %) | +19.91 % | yes (no overlap) | +21.40 % | yes (no overlap) | GPU-bound | new vs B, new vs old |
| 60 | opencv_cuda whole_call | 473.28 (0.23 %) | 478.60 (0.23 %) | 475.59 (0.19 %) | -0.63 % | yes (no overlap) | +0.49 % | yes (no overlap) | GPU-bound | - |
| 60 | opencv_cuda kernel_only | 466.99 (0.01 %) | 476.52 (0.02 %) | 471.40 (0.01 %) | -1.07 % | yes (no overlap) | +0.94 % | yes (no overlap) | GPU-bound | - |
| 60 | npp whole_call | 427.89 (0.11 %) | 430.94 (0.03 %) | 427.44 (0.06 %) | -0.81 % | yes (no overlap) | -0.11 % | no (no overlap) | GPU-bound | - |
| 60 | npp kernel_only | 428.97 (0.02 %) | 430.09 (0.00 %) | 427.00 (0.07 %) | -0.72 % | yes (no overlap) | -0.46 % | yes (no overlap) | GPU-bound | - |
| 70 | fkl_batch whole_call | 46.77 (0.17 %) | 47.28 (0.03 %) | 57.16 (0.17 %) | +20.89 % | yes (no overlap) | +22.21 % | yes (no overlap) | GPU-bound | new vs B, new vs old |
| 70 | fkl_batch kernel_only | 46.79 (0.28 %) | 47.11 (0.01 %) | 56.32 (0.01 %) | +19.55 % | yes (no overlap) | +20.38 % | yes (no overlap) | GPU-bound | new vs B, new vs old |
| 70 | opencv_cuda whole_call | 553.34 (0.21 %) | 559.33 (0.13 %) | 552.88 (0.14 %) | -1.15 % | yes (no overlap) | -0.08 % | no | GPU-bound | - |
| 70 | opencv_cuda kernel_only | 548.40 (0.02 %) | 560.00 (0.02 %) | 549.85 (0.01 %) | -1.81 % | yes (no overlap) | +0.27 % | yes (no overlap) | GPU-bound | - |
| 70 | npp whole_call | 499.02 (0.03 %) | 502.53 (0.05 %) | 498.07 (0.05 %) | -0.89 % | yes (no overlap) | -0.19 % | yes (no overlap) | GPU-bound | - |
| 70 | npp kernel_only | 500.46 (0.01 %) | 501.76 (0.00 %) | 498.34 (0.04 %) | -0.68 % | yes (no overlap) | -0.43 % | yes (no overlap) | GPU-bound | - |
| 80 | fkl_batch whole_call | 52.58 (0.26 %) | 53.65 (1.12 %) | 64.71 (0.15 %) | +20.61 % | yes (no overlap) | +23.06 % | yes (no overlap) | GPU-bound | new vs B, new vs old |
| 80 | fkl_batch kernel_only | 52.71 (0.28 %) | 53.26 (0.01 %) | 63.56 (0.05 %) | +19.34 % | yes (no overlap) | +20.59 % | yes (no overlap) | GPU-bound | new vs B, new vs old |
| 80 | opencv_cuda whole_call | 632.73 (0.17 %) | 639.96 (0.17 %) | 631.86 (0.14 %) | -1.27 % | yes (no overlap) | -0.14 % | no | GPU-bound | - |
| 80 | opencv_cuda kernel_only | 628.17 (0.03 %) | 643.05 (0.03 %) | 628.33 (0.00 %) | -2.29 % | yes (no overlap) | +0.03 % | no | GPU-bound | - |
| 80 | npp whole_call | 569.89 (0.11 %) | 574.17 (0.04 %) | 569.41 (0.09 %) | -0.83 % | yes (no overlap) | -0.08 % | no (no overlap) | GPU-bound | - |
| 80 | npp kernel_only | 571.56 (0.05 %) | 573.44 (0.00 %) | 569.32 (0.13 %) | -0.72 % | yes (no overlap) | -0.39 % | yes (no overlap) | GPU-bound | - |
| 90 | fkl_batch whole_call | 59.02 (0.68 %) | 60.22 (0.09 %) | 72.32 (0.18 %) | +20.09 % | yes (no overlap) | +22.52 % | yes (no overlap) | GPU-bound | new vs B, new vs old |
| 90 | fkl_batch kernel_only | 58.75 (0.06 %) | 59.43 (0.03 %) | 71.16 (0.36 %) | +19.74 % | yes (no overlap) | +21.12 % | yes (no overlap) | GPU-bound | new vs B, new vs old |
| 90 | opencv_cuda whole_call | 711.16 (0.12 %) | 718.91 (0.14 %) | 712.97 (0.05 %) | -0.83 % | yes (no overlap) | +0.25 % | yes (no overlap) | GPU-bound | - |
| 90 | opencv_cuda kernel_only | 704.94 (0.04 %) | 720.03 (0.07 %) | 709.26 (0.02 %) | -1.50 % | yes (no overlap) | +0.61 % | yes (no overlap) | GPU-bound | - |
| 90 | npp whole_call | 641.02 (0.05 %) | 646.07 (0.09 %) | 642.04 (0.50 %) | -0.62 % | yes (no overlap) | +0.16 % | no | GPU-bound | - |
| 90 | npp kernel_only | 643.00 (0.05 %) | 645.12 (0.00 %) | 641.69 (0.06 %) | -0.53 % | yes (no overlap) | -0.20 % | yes (no overlap) | GPU-bound | - |
| 100 | fkl_batch whole_call | 65.35 (0.20 %) | 66.27 (0.06 %) | 79.56 (0.06 %) | +20.05 % | yes (no overlap) | +21.75 % | yes (no overlap) | GPU-bound | new vs B, new vs old |
| 100 | fkl_batch kernel_only | 64.98 (0.34 %) | 65.62 (0.03 %) | 78.82 (0.07 %) | +20.11 % | yes (no overlap) | +21.29 % | yes (no overlap) | GPU-bound | new vs B, new vs old |
| 100 | opencv_cuda whole_call | 803.48 (0.45 %) | 811.14 (0.10 %) | 802.15 (0.17 %) | -1.11 % | yes (no overlap) | -0.17 % | no (no overlap) | GPU-bound | - |
| 100 | opencv_cuda kernel_only | 797.20 (0.39 %) | 807.80 (0.02 %) | 797.31 (0.02 %) | -1.30 % | yes (no overlap) | +0.01 % | no | GPU-bound | - |
| 100 | npp whole_call | 713.00 (0.43 %) | 718.93 (0.22 %) | 714.41 (0.03 %) | -0.63 % | yes (no overlap) | +0.20 % | no | GPU-bound | - |
| 100 | npp kernel_only | 714.76 (0.55 %) | 718.05 (0.04 %) | 714.73 (0.03 %) | -0.46 % | yes (no overlap) | -0.00 % | no | GPU-bound | - |
| 110 | fkl_batch whole_call | 71.52 (0.20 %) | 72.47 (0.04 %) | 87.16 (0.05 %) | +20.27 % | yes (no overlap) | +21.87 % | yes (no overlap) | GPU-bound | new vs B, new vs old |
| 110 | fkl_batch kernel_only | 71.00 (0.10 %) | 71.80 (0.12 %) | 86.03 (0.02 %) | +19.81 % | yes (no overlap) | +21.16 % | yes (no overlap) | GPU-bound | new vs B, new vs old |
| 110 | opencv_cuda whole_call | 890.58 (0.22 %) | 899.85 (0.17 %) | 894.24 (0.26 %) | -0.62 % | yes (no overlap) | +0.41 % | yes (no overlap) | GPU-bound | - |
| 110 | opencv_cuda kernel_only | 882.89 (0.33 %) | 893.84 (0.01 %) | 890.91 (0.02 %) | -0.33 % | yes (no overlap) | +0.91 % | yes (no overlap) | GPU-bound | - |
| 110 | npp whole_call | 792.16 (0.16 %) | 800.81 (0.03 %) | 793.22 (0.04 %) | -0.95 % | yes (no overlap) | +0.13 % | no | GPU-bound | - |
| 110 | npp kernel_only | 791.87 (0.28 %) | 801.77 (0.01 %) | 793.39 (0.03 %) | -1.05 % | yes (no overlap) | +0.19 % | no | GPU-bound | - |
| 120 | fkl_batch whole_call | 77.67 (0.05 %) | 78.67 (0.09 %) | 94.78 (0.17 %) | +20.49 % | yes (no overlap) | +22.03 % | yes (no overlap) | GPU-bound | new vs B, new vs old |
| 120 | fkl_batch kernel_only | 77.06 (0.14 %) | 77.95 (0.07 %) | 93.23 (0.04 %) | +19.61 % | yes (no overlap) | +20.98 % | yes (no overlap) | GPU-bound | new vs B, new vs old |
| 120 | opencv_cuda whole_call | 985.64 (0.32 %) | 995.24 (0.05 %) | 992.14 (0.07 %) | -0.31 % | yes (no overlap) | +0.66 % | yes (no overlap) | GPU-bound | - |
| 120 | opencv_cuda kernel_only | 978.02 (0.11 %) | 991.00 (0.01 %) | 986.62 (0.01 %) | -0.44 % | yes (no overlap) | +0.88 % | yes (no overlap) | GPU-bound | - |
| 120 | npp whole_call | 874.80 (0.23 %) | 880.67 (0.12 %) | 876.50 (0.05 %) | -0.47 % | yes (no overlap) | +0.19 % | no (no overlap) | GPU-bound | - |
| 120 | npp kernel_only | 875.81 (0.28 %) | 880.99 (0.05 %) | 876.61 (0.03 %) | -0.50 % | yes (no overlap) | +0.09 % | no | GPU-bound | - |
| 130 | fkl_batch whole_call | 83.84 (0.08 %) | 85.04 (0.18 %) | 102.30 (0.12 %) | +20.30 % | yes (no overlap) | +22.02 % | yes (no overlap) | GPU-bound | new vs B, new vs old |
| 130 | fkl_batch kernel_only | 83.27 (0.20 %) | 84.14 (0.01 %) | 100.73 (0.15 %) | +19.71 % | yes (no overlap) | +20.96 % | yes (no overlap) | GPU-bound | new vs B, new vs old |
| 130 | opencv_cuda whole_call | 1080.27 (0.12 %) | 1090.96 (0.17 %) | 1080.07 (0.03 %) | -1.00 % | yes (no overlap) | -0.02 % | no | GPU-bound | - |
| 130 | opencv_cuda kernel_only | 1075.15 (0.14 %) | 1091.85 (0.01 %) | 1075.07 (0.01 %) | -1.54 % | yes (no overlap) | -0.01 % | no | GPU-bound | - |
| 130 | npp whole_call | 948.94 (0.26 %) | 956.90 (0.02 %) | 950.10 (0.03 %) | -0.71 % | yes (no overlap) | +0.12 % | no | GPU-bound | - |
| 130 | npp kernel_only | 949.32 (0.28 %) | 957.21 (0.01 %) | 950.48 (0.04 %) | -0.70 % | yes (no overlap) | +0.12 % | no | GPU-bound | - |
| 140 | fkl_batch whole_call | 89.92 (0.13 %) | 91.16 (0.03 %) | 109.85 (0.13 %) | +20.50 % | yes (no overlap) | +22.15 % | yes (no overlap) | GPU-bound | new vs B, new vs old |
| 140 | fkl_batch kernel_only | 89.33 (0.20 %) | 90.43 (0.14 %) | 108.43 (0.14 %) | +19.91 % | yes (no overlap) | +21.39 % | yes (no overlap) | GPU-bound | new vs B, new vs old |
| 140 | opencv_cuda whole_call | 1168.11 (0.28 %) | 1183.26 (0.05 %) | 1170.19 (0.18 %) | -1.10 % | yes (no overlap) | +0.18 % | no | GPU-bound | - |
| 140 | opencv_cuda kernel_only | 1166.46 (0.06 %) | 1182.89 (0.01 %) | 1164.77 (0.13 %) | -1.53 % | yes (no overlap) | -0.14 % | yes | GPU-bound | - |
| 140 | npp whole_call | 1025.35 (0.19 %) | 1037.64 (0.06 %) | 1027.61 (0.13 %) | -0.97 % | yes (no overlap) | +0.22 % | yes (no overlap) | GPU-bound | - |
| 140 | npp kernel_only | 1025.32 (0.27 %) | 1038.38 (0.01 %) | 1026.26 (0.11 %) | -1.17 % | yes (no overlap) | +0.09 % | no | GPU-bound | - |
| 150 | fkl_batch whole_call | 96.08 (0.54 %) | 97.34 (0.03 %) | 117.28 (0.04 %) | +20.49 % | yes (no overlap) | +22.07 % | yes (no overlap) | GPU-bound | new vs B, new vs old |
| 150 | fkl_batch kernel_only | 95.51 (0.22 %) | 96.81 (0.13 %) | 115.72 (0.05 %) | +19.53 % | yes (no overlap) | +21.15 % | yes (no overlap) | GPU-bound | new vs B, new vs old |
| 150 | opencv_cuda whole_call | 1254.84 (0.11 %) | 1270.19 (0.05 %) | 1253.77 (0.19 %) | -1.29 % | yes (no overlap) | -0.09 % | no | GPU-bound | - |
| 150 | opencv_cuda kernel_only | 1249.23 (0.05 %) | 1271.05 (0.02 %) | 1249.39 (0.27 %) | -1.70 % | yes (no overlap) | +0.01 % | no (no overlap) | GPU-bound | - |
| 150 | npp whole_call | 1101.08 (0.33 %) | 1112.84 (0.06 %) | 1102.51 (0.04 %) | -0.93 % | yes (no overlap) | +0.13 % | no | GPU-bound | - |
| 150 | npp kernel_only | 1100.73 (0.26 %) | 1113.64 (0.01 %) | 1100.92 (0.12 %) | -1.14 % | yes (no overlap) | +0.02 % | no | GPU-bound | - |
