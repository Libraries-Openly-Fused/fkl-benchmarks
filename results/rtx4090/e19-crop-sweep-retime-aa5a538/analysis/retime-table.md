| N | row, interval | old, us (spread) | 304492a, us (spread) | 9139ee0, us (spread) | new aa5a538, us (spread) | new vs 9139ee0 | exceeds? | new vs 304492a | exceeds? | new vs old | bound (new) | flag |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | fkl_batch whole_call | 4.71 (1.61 %) | 3.93 (0.67 %) | 4.41 (0.99 %) | 4.00 (2.77 %) | -9.19 % | yes (no overlap) | +1.71 % | no (no overlap) | -15.09 % | host-bound | new vs 9139ee0, new vs old |
| 1 | fkl_batch kernel_only | 4.13 (0.94 %) | 3.46 (1.57 %) | 4.10 (0.00 %) | 3.37 (0.50 %) | -17.83 % | yes (no overlap) | -2.81 % | yes (no overlap) | -18.42 % | host-bound | new vs 9139ee0, new vs old |
| 1 | opencv_cuda whole_call | 9.74 (8.23 %) | 9.83 (1.35 %) | 9.81 (1.33 %) | 9.84 (12.05 %) | +0.30 % | no | +0.13 % | no | +1.02 % | host-bound | - |
| 1 | opencv_cuda kernel_only | 8.65 (3.47 %) | 9.14 (0.78 %) | 9.07 (0.22 %) | 9.11 (1.43 %) | +0.50 % | no | -0.36 % | no | +5.34 % | host-bound | new vs old |
| 1 | npp whole_call | 8.48 (1.09 %) | 8.43 (0.74 %) | 8.48 (2.68 %) | 8.48 (1.23 %) | +0.01 % | no | +0.52 % | no (no overlap) | -0.00 % | host-bound | - |
| 1 | npp kernel_only | 8.21 (0.27 %) | 8.19 (0.00 %) | 8.19 (0.00 %) | 8.19 (0.00 %) | +0.00 % | no | +0.00 % | no | -0.26 % | host-bound | - |
| 10 | fkl_batch whole_call | 9.59 (1.00 %) | 9.75 (0.50 %) | 11.38 (0.35 %) | 9.82 (0.36 %) | -13.67 % | yes (no overlap) | +0.72 % | yes (no overlap) | +2.45 % | host-bound | new vs 9139ee0 |
| 10 | fkl_batch kernel_only | 9.22 (0.09 %) | 9.22 (0.09 %) | 11.14 (0.12 %) | 9.22 (0.06 %) | -17.25 % | yes (no overlap) | -0.04 % | no | -0.01 % | host-bound | new vs 9139ee0 |
| 10 | opencv_cuda whole_call | 80.75 (0.09 %) | 81.40 (0.23 %) | 80.96 (0.46 %) | 80.87 (0.30 %) | -0.11 % | no | -0.64 % | yes (no overlap) | +0.15 % | GPU-bound | - |
| 10 | opencv_cuda kernel_only | 78.90 (0.01 %) | 80.41 (0.01 %) | 79.51 (0.04 %) | 79.54 (0.21 %) | +0.04 % | no | -1.08 % | yes (no overlap) | +0.81 % | GPU-bound | - |
| 10 | npp whole_call | 72.49 (0.06 %) | 72.82 (0.23 %) | 72.47 (0.22 %) | 72.48 (0.26 %) | +0.02 % | no | -0.46 % | yes (no overlap) | -0.01 % | GPU-bound | - |
| 10 | npp kernel_only | 72.60 (0.19 %) | 72.70 (0.00 %) | 71.98 (0.14 %) | 72.01 (0.06 %) | +0.04 % | no | -0.96 % | yes (no overlap) | -0.82 % | GPU-bound | - |
| 20 | fkl_batch whole_call | 15.81 (0.68 %) | 16.07 (0.23 %) | 19.22 (0.55 %) | 16.50 (1.16 %) | -14.15 % | yes (no overlap) | +2.68 % | yes (no overlap) | +4.37 % | host-bound | new vs 9139ee0 |
| 20 | fkl_batch kernel_only | 15.38 (0.15 %) | 15.56 (0.38 %) | 18.44 (0.04 %) | 15.52 (0.33 %) | -15.84 % | yes (no overlap) | -0.21 % | no | +0.92 % | host-bound | new vs 9139ee0 |
| 20 | opencv_cuda whole_call | 159.35 (0.54 %) | 160.94 (0.43 %) | 159.58 (0.24 %) | 159.89 (0.34 %) | +0.20 % | no | -0.65 % | yes (no overlap) | +0.34 % | GPU-bound | - |
| 20 | opencv_cuda kernel_only | 156.91 (0.05 %) | 160.29 (0.01 %) | 158.00 (0.04 %) | 157.91 (0.31 %) | -0.06 % | no | -1.48 % | yes (no overlap) | +0.64 % | GPU-bound | - |
| 20 | npp whole_call | 143.46 (0.16 %) | 144.44 (0.10 %) | 143.25 (0.06 %) | 143.41 (0.05 %) | +0.11 % | yes (no overlap) | -0.72 % | yes (no overlap) | -0.04 % | GPU-bound | - |
| 20 | npp kernel_only | 143.54 (0.02 %) | 144.38 (0.01 %) | 143.26 (0.13 %) | 142.81 (0.28 %) | -0.32 % | yes (no overlap) | -1.09 % | yes (no overlap) | -0.51 % | GPU-bound | - |
| 30 | fkl_batch whole_call | 22.04 (0.55 %) | 22.33 (0.45 %) | 26.80 (0.72 %) | 22.82 (0.45 %) | -14.85 % | yes (no overlap) | +2.20 % | yes (no overlap) | +3.53 % | GPU-bound | new vs 9139ee0, new vs old |
| 30 | fkl_batch kernel_only | 21.70 (0.13 %) | 22.28 (0.32 %) | 26.42 (0.12 %) | 22.53 (0.00 %) | -14.73 % | yes (no overlap) | +1.10 % | yes (no overlap) | +3.79 % | GPU-bound | new vs 9139ee0, new vs old |
| 30 | opencv_cuda whole_call | 238.84 (0.18 %) | 240.93 (0.08 %) | 238.42 (0.25 %) | 238.49 (0.37 %) | +0.03 % | no | -1.01 % | yes (no overlap) | -0.15 % | GPU-bound | - |
| 30 | opencv_cuda kernel_only | 236.35 (0.06 %) | 241.67 (0.00 %) | 236.40 (0.08 %) | 236.30 (0.29 %) | -0.04 % | no | -2.22 % | yes (no overlap) | -0.02 % | GPU-bound | - |
| 30 | npp whole_call | 214.64 (0.08 %) | 216.08 (0.05 %) | 214.67 (0.19 %) | 214.16 (0.12 %) | -0.24 % | yes (no overlap) | -0.89 % | yes (no overlap) | -0.22 % | GPU-bound | - |
| 30 | npp kernel_only | 215.05 (0.02 %) | 215.42 (0.07 %) | 214.13 (0.03 %) | 213.93 (0.25 %) | -0.09 % | no (no overlap) | -0.69 % | yes (no overlap) | -0.52 % | GPU-bound | - |
| 40 | fkl_batch whole_call | 28.22 (0.99 %) | 28.66 (0.19 %) | 34.27 (0.08 %) | 29.23 (0.30 %) | -14.71 % | yes (no overlap) | +1.99 % | yes (no overlap) | +3.59 % | GPU-bound | new vs 9139ee0, new vs old |
| 40 | fkl_batch kernel_only | 28.01 (0.26 %) | 28.67 (0.00 %) | 33.80 (0.02 %) | 28.67 (0.00 %) | -15.18 % | yes (no overlap) | +0.00 % | no | +2.37 % | GPU-bound | new vs 9139ee0 |
| 40 | opencv_cuda whole_call | 317.22 (0.14 %) | 321.05 (0.13 %) | 316.90 (0.30 %) | 317.50 (0.52 %) | +0.19 % | no | -1.11 % | yes (no overlap) | +0.09 % | GPU-bound | - |
| 40 | opencv_cuda kernel_only | 315.07 (0.04 %) | 321.66 (0.03 %) | 314.61 (0.02 %) | 314.62 (0.34 %) | +0.00 % | no | -2.19 % | yes (no overlap) | -0.14 % | GPU-bound | - |
| 40 | npp whole_call | 285.63 (0.07 %) | 287.69 (0.01 %) | 285.09 (0.16 %) | 284.99 (0.15 %) | -0.04 % | no | -0.94 % | yes (no overlap) | -0.23 % | GPU-bound | - |
| 40 | npp kernel_only | 286.38 (0.05 %) | 286.84 (0.01 %) | 285.04 (0.11 %) | 284.59 (0.07 %) | -0.16 % | yes (no overlap) | -0.78 % | yes (no overlap) | -0.63 % | GPU-bound | - |
| 50 | fkl_batch whole_call | 34.33 (0.21 %) | 34.75 (0.17 %) | 41.75 (0.05 %) | 35.56 (0.28 %) | -14.84 % | yes (no overlap) | +2.34 % | yes (no overlap) | +3.57 % | GPU-bound | new vs 9139ee0, new vs old |
| 50 | fkl_batch kernel_only | 34.22 (0.50 %) | 34.82 (0.00 %) | 41.14 (0.13 %) | 34.83 (0.05 %) | -15.35 % | yes (no overlap) | +0.03 % | no (no overlap) | +1.79 % | GPU-bound | new vs 9139ee0 |
| 50 | opencv_cuda whole_call | 396.26 (0.15 %) | 400.24 (0.09 %) | 395.98 (0.15 %) | 395.68 (0.67 %) | -0.07 % | no | -1.14 % | yes (no overlap) | -0.14 % | GPU-bound | - |
| 50 | opencv_cuda kernel_only | 392.85 (0.02 %) | 401.82 (0.02 %) | 392.98 (0.01 %) | 392.99 (0.37 %) | +0.00 % | no | -2.20 % | yes (no overlap) | +0.04 % | GPU-bound | - |
| 50 | npp whole_call | 356.90 (0.13 %) | 359.28 (0.04 %) | 356.48 (0.11 %) | 356.31 (0.13 %) | -0.05 % | no | -0.83 % | yes (no overlap) | -0.16 % | GPU-bound | - |
| 50 | npp kernel_only | 357.64 (0.03 %) | 358.45 (0.01 %) | 356.28 (0.06 %) | 355.82 (0.21 %) | -0.13 % | no (no overlap) | -0.73 % | yes (no overlap) | -0.51 % | GPU-bound | - |
| 60 | fkl_batch whole_call | 40.61 (0.15 %) | 41.04 (0.19 %) | 49.62 (1.29 %) | 42.05 (0.30 %) | -15.26 % | yes (no overlap) | +2.47 % | yes (no overlap) | +3.56 % | GPU-bound | new vs 9139ee0, new vs old |
| 60 | fkl_batch kernel_only | 40.46 (0.27 %) | 40.96 (0.02 %) | 49.12 (0.06 %) | 41.08 (0.24 %) | -16.38 % | yes (no overlap) | +0.27 % | yes (no overlap) | +1.52 % | GPU-bound | new vs 9139ee0 |
| 60 | opencv_cuda whole_call | 473.28 (0.23 %) | 478.60 (0.23 %) | 475.59 (0.19 %) | 475.49 (0.12 %) | -0.02 % | no | -0.65 % | yes (no overlap) | +0.47 % | GPU-bound | - |
| 60 | opencv_cuda kernel_only | 466.99 (0.01 %) | 476.52 (0.02 %) | 471.40 (0.01 %) | 471.38 (0.32 %) | -0.00 % | no | -1.08 % | yes (no overlap) | +0.94 % | GPU-bound | - |
| 60 | npp whole_call | 427.89 (0.11 %) | 430.94 (0.03 %) | 427.44 (0.06 %) | 426.93 (0.03 %) | -0.12 % | yes (no overlap) | -0.93 % | yes (no overlap) | -0.22 % | GPU-bound | - |
| 60 | npp kernel_only | 428.97 (0.02 %) | 430.09 (0.00 %) | 427.00 (0.07 %) | 426.49 (0.30 %) | -0.12 % | no | -0.84 % | yes (no overlap) | -0.58 % | GPU-bound | - |
| 70 | fkl_batch whole_call | 46.77 (0.17 %) | 47.28 (0.03 %) | 57.16 (0.17 %) | 48.43 (0.21 %) | -15.27 % | yes (no overlap) | +2.42 % | yes (no overlap) | +3.54 % | GPU-bound | new vs 9139ee0, new vs old |
| 70 | fkl_batch kernel_only | 46.79 (0.28 %) | 47.11 (0.01 %) | 56.32 (0.01 %) | 47.28 (0.08 %) | -16.06 % | yes (no overlap) | +0.35 % | yes (no overlap) | +1.05 % | GPU-bound | new vs 9139ee0 |
| 70 | opencv_cuda whole_call | 553.34 (0.21 %) | 559.33 (0.13 %) | 552.88 (0.14 %) | 552.60 (0.22 %) | -0.05 % | no | -1.20 % | yes (no overlap) | -0.13 % | GPU-bound | - |
| 70 | opencv_cuda kernel_only | 548.40 (0.02 %) | 560.00 (0.02 %) | 549.85 (0.01 %) | 549.79 (0.29 %) | -0.01 % | no | -1.82 % | yes (no overlap) | +0.25 % | GPU-bound | - |
| 70 | npp whole_call | 499.02 (0.03 %) | 502.53 (0.05 %) | 498.07 (0.05 %) | 497.93 (0.15 %) | -0.03 % | no | -0.92 % | yes (no overlap) | -0.22 % | GPU-bound | - |
| 70 | npp kernel_only | 500.46 (0.01 %) | 501.76 (0.00 %) | 498.34 (0.04 %) | 497.39 (0.05 %) | -0.19 % | yes (no overlap) | -0.87 % | yes (no overlap) | -0.61 % | GPU-bound | - |
| 80 | fkl_batch whole_call | 52.58 (0.26 %) | 53.65 (1.12 %) | 64.71 (0.15 %) | 54.76 (0.22 %) | -15.38 % | yes (no overlap) | +2.06 % | yes (no overlap) | +4.14 % | GPU-bound | new vs 9139ee0, new vs old |
| 80 | fkl_batch kernel_only | 52.71 (0.28 %) | 53.26 (0.01 %) | 63.56 (0.05 %) | 53.54 (0.43 %) | -15.76 % | yes (no overlap) | +0.53 % | yes (no overlap) | +1.58 % | GPU-bound | new vs 9139ee0 |
| 80 | opencv_cuda whole_call | 632.73 (0.17 %) | 639.96 (0.17 %) | 631.86 (0.14 %) | 632.49 (0.07 %) | +0.10 % | no | -1.17 % | yes (no overlap) | -0.04 % | GPU-bound | - |
| 80 | opencv_cuda kernel_only | 628.17 (0.03 %) | 643.05 (0.03 %) | 628.33 (0.00 %) | 628.26 (0.32 %) | -0.01 % | no | -2.30 % | yes (no overlap) | +0.01 % | GPU-bound | - |
| 80 | npp whole_call | 569.89 (0.11 %) | 574.17 (0.04 %) | 569.41 (0.09 %) | 569.01 (0.19 %) | -0.07 % | no | -0.90 % | yes (no overlap) | -0.15 % | GPU-bound | - |
| 80 | npp kernel_only | 571.56 (0.05 %) | 573.44 (0.00 %) | 569.32 (0.13 %) | 569.00 (0.31 %) | -0.06 % | no | -0.77 % | yes (no overlap) | -0.45 % | GPU-bound | - |
| 90 | fkl_batch whole_call | 59.02 (0.68 %) | 60.22 (0.09 %) | 72.32 (0.18 %) | 61.15 (0.21 %) | -15.44 % | yes (no overlap) | +1.55 % | yes (no overlap) | +3.61 % | GPU-bound | new vs 9139ee0, new vs old |
| 90 | fkl_batch kernel_only | 58.75 (0.06 %) | 59.43 (0.03 %) | 71.16 (0.36 %) | 60.19 (0.60 %) | -15.41 % | yes (no overlap) | +1.29 % | yes (no overlap) | +2.46 % | GPU-bound | new vs 9139ee0 |
| 90 | opencv_cuda whole_call | 711.16 (0.12 %) | 718.91 (0.14 %) | 712.97 (0.05 %) | 712.59 (0.14 %) | -0.05 % | no | -0.88 % | yes (no overlap) | +0.20 % | GPU-bound | - |
| 90 | opencv_cuda kernel_only | 704.94 (0.04 %) | 720.03 (0.07 %) | 709.26 (0.02 %) | 709.19 (0.29 %) | -0.01 % | no | -1.50 % | yes (no overlap) | +0.60 % | GPU-bound | - |
| 90 | npp whole_call | 641.02 (0.05 %) | 646.07 (0.09 %) | 642.04 (0.50 %) | 640.66 (0.21 %) | -0.21 % | no | -0.84 % | yes (no overlap) | -0.06 % | GPU-bound | - |
| 90 | npp kernel_only | 643.00 (0.05 %) | 645.12 (0.00 %) | 641.69 (0.06 %) | 641.01 (0.13 %) | -0.11 % | no (no overlap) | -0.64 % | yes (no overlap) | -0.31 % | GPU-bound | - |
| 100 | fkl_batch whole_call | 65.35 (0.20 %) | 66.27 (0.06 %) | 79.56 (0.06 %) | 67.34 (0.20 %) | -15.36 % | yes (no overlap) | +1.60 % | yes (no overlap) | +3.05 % | GPU-bound | new vs 9139ee0, new vs old |
| 100 | fkl_batch kernel_only | 64.98 (0.34 %) | 65.62 (0.03 %) | 78.82 (0.07 %) | 66.52 (0.06 %) | -15.61 % | yes (no overlap) | +1.36 % | yes (no overlap) | +2.36 % | GPU-bound | new vs 9139ee0 |
| 100 | opencv_cuda whole_call | 803.48 (0.45 %) | 811.14 (0.10 %) | 802.15 (0.17 %) | 802.25 (0.21 %) | +0.01 % | no | -1.10 % | yes (no overlap) | -0.15 % | GPU-bound | - |
| 100 | opencv_cuda kernel_only | 797.20 (0.39 %) | 807.80 (0.02 %) | 797.31 (0.02 %) | 799.00 (0.25 %) | +0.21 % | no (no overlap) | -1.09 % | yes (no overlap) | +0.23 % | GPU-bound | - |
| 100 | npp whole_call | 713.00 (0.43 %) | 718.93 (0.22 %) | 714.41 (0.03 %) | 715.05 (0.28 %) | +0.09 % | no (no overlap) | -0.54 % | yes (no overlap) | +0.29 % | GPU-bound | - |
| 100 | npp kernel_only | 714.76 (0.55 %) | 718.05 (0.04 %) | 714.73 (0.03 %) | 713.53 (0.27 %) | -0.17 % | no | -0.63 % | yes (no overlap) | -0.17 % | GPU-bound | - |
| 110 | fkl_batch whole_call | 71.52 (0.20 %) | 72.47 (0.04 %) | 87.16 (0.05 %) | 73.66 (0.29 %) | -15.49 % | yes (no overlap) | +1.64 % | yes (no overlap) | +2.99 % | GPU-bound | new vs 9139ee0 |
| 110 | fkl_batch kernel_only | 71.00 (0.10 %) | 71.80 (0.12 %) | 86.03 (0.02 %) | 72.67 (0.06 %) | -15.53 % | yes (no overlap) | +1.21 % | yes (no overlap) | +2.35 % | GPU-bound | new vs 9139ee0 |
| 110 | opencv_cuda whole_call | 890.58 (0.22 %) | 899.85 (0.17 %) | 894.24 (0.26 %) | 894.75 (0.08 %) | +0.06 % | no | -0.57 % | yes (no overlap) | +0.47 % | GPU-bound | - |
| 110 | opencv_cuda kernel_only | 882.89 (0.33 %) | 893.84 (0.01 %) | 890.91 (0.02 %) | 892.69 (0.20 %) | +0.20 % | yes (no overlap) | -0.13 % | no (no overlap) | +1.11 % | GPU-bound | - |
| 110 | npp whole_call | 792.16 (0.16 %) | 800.81 (0.03 %) | 793.22 (0.04 %) | 793.18 (0.35 %) | -0.01 % | no | -0.95 % | yes (no overlap) | +0.13 % | GPU-bound | - |
| 110 | npp kernel_only | 791.87 (0.28 %) | 801.77 (0.01 %) | 793.39 (0.03 %) | 792.33 (0.05 %) | -0.13 % | yes (no overlap) | -1.18 % | yes (no overlap) | +0.06 % | GPU-bound | - |
| 120 | fkl_batch whole_call | 77.67 (0.05 %) | 78.67 (0.09 %) | 94.78 (0.17 %) | 80.13 (0.63 %) | -15.46 % | yes (no overlap) | +1.86 % | yes (no overlap) | +3.16 % | GPU-bound | new vs 9139ee0, new vs old |
| 120 | fkl_batch kernel_only | 77.06 (0.14 %) | 77.95 (0.07 %) | 93.23 (0.04 %) | 78.80 (0.04 %) | -15.48 % | yes (no overlap) | +1.10 % | yes (no overlap) | +2.26 % | GPU-bound | new vs 9139ee0 |
| 120 | opencv_cuda whole_call | 985.64 (0.32 %) | 995.24 (0.05 %) | 992.14 (0.07 %) | 992.45 (0.10 %) | +0.03 % | no | -0.28 % | yes (no overlap) | +0.69 % | GPU-bound | - |
| 120 | opencv_cuda kernel_only | 978.02 (0.11 %) | 991.00 (0.01 %) | 986.62 (0.01 %) | 988.24 (0.19 %) | +0.16 % | no | -0.28 % | yes (no overlap) | +1.04 % | GPU-bound | - |
| 120 | npp whole_call | 874.80 (0.23 %) | 880.67 (0.12 %) | 876.50 (0.05 %) | 877.37 (0.21 %) | +0.10 % | no | -0.37 % | yes (no overlap) | +0.29 % | GPU-bound | - |
| 120 | npp kernel_only | 875.81 (0.28 %) | 880.99 (0.05 %) | 876.61 (0.03 %) | 875.35 (0.01 %) | -0.14 % | yes (no overlap) | -0.64 % | yes (no overlap) | -0.05 % | GPU-bound | - |
| 130 | fkl_batch whole_call | 83.84 (0.08 %) | 85.04 (0.18 %) | 102.30 (0.12 %) | 86.33 (0.16 %) | -15.61 % | yes (no overlap) | +1.52 % | yes (no overlap) | +2.97 % | GPU-bound | new vs 9139ee0 |
| 130 | fkl_batch kernel_only | 83.27 (0.20 %) | 84.14 (0.01 %) | 100.73 (0.15 %) | 85.00 (0.02 %) | -15.62 % | yes (no overlap) | +1.01 % | yes (no overlap) | +2.07 % | GPU-bound | new vs 9139ee0 |
| 130 | opencv_cuda whole_call | 1080.27 (0.12 %) | 1090.96 (0.17 %) | 1080.07 (0.03 %) | 1081.86 (0.20 %) | +0.17 % | no (no overlap) | -0.83 % | yes (no overlap) | +0.15 % | GPU-bound | - |
| 130 | opencv_cuda kernel_only | 1075.15 (0.14 %) | 1091.85 (0.01 %) | 1075.07 (0.01 %) | 1076.89 (0.21 %) | +0.17 % | no | -1.37 % | yes (no overlap) | +0.16 % | GPU-bound | - |
| 130 | npp whole_call | 948.94 (0.26 %) | 956.90 (0.02 %) | 950.10 (0.03 %) | 950.45 (0.09 %) | +0.04 % | no | -0.67 % | yes (no overlap) | +0.16 % | GPU-bound | - |
| 130 | npp kernel_only | 949.32 (0.28 %) | 957.21 (0.01 %) | 950.48 (0.04 %) | 949.70 (0.05 %) | -0.08 % | yes (no overlap) | -0.79 % | yes (no overlap) | +0.04 % | GPU-bound | - |
| 140 | fkl_batch whole_call | 89.92 (0.13 %) | 91.16 (0.03 %) | 109.85 (0.13 %) | 92.62 (0.08 %) | -15.68 % | yes (no overlap) | +1.60 % | yes (no overlap) | +3.00 % | GPU-bound | new vs 9139ee0 |
| 140 | fkl_batch kernel_only | 89.33 (0.20 %) | 90.43 (0.14 %) | 108.43 (0.14 %) | 91.20 (0.06 %) | -15.89 % | yes (no overlap) | +0.85 % | yes (no overlap) | +2.10 % | GPU-bound | new vs 9139ee0 |
| 140 | opencv_cuda whole_call | 1168.11 (0.28 %) | 1183.26 (0.05 %) | 1170.19 (0.18 %) | 1171.46 (0.12 %) | +0.11 % | no | -1.00 % | yes (no overlap) | +0.29 % | GPU-bound | - |
| 140 | opencv_cuda kernel_only | 1166.46 (0.06 %) | 1182.89 (0.01 %) | 1164.77 (0.13 %) | 1166.14 (0.01 %) | +0.12 % | no | -1.42 % | yes (no overlap) | -0.03 % | GPU-bound | - |
| 140 | npp whole_call | 1025.35 (0.19 %) | 1037.64 (0.06 %) | 1027.61 (0.13 %) | 1028.30 (0.08 %) | +0.07 % | no | -0.90 % | yes (no overlap) | +0.29 % | GPU-bound | - |
| 140 | npp kernel_only | 1025.32 (0.27 %) | 1038.38 (0.01 %) | 1026.26 (0.11 %) | 1025.60 (0.04 %) | -0.06 % | no | -1.23 % | yes (no overlap) | +0.03 % | GPU-bound | - |
| 150 | fkl_batch whole_call | 96.08 (0.54 %) | 97.34 (0.03 %) | 117.28 (0.04 %) | 98.91 (0.10 %) | -15.67 % | yes (no overlap) | +1.61 % | yes (no overlap) | +2.95 % | GPU-bound | new vs 9139ee0 |
| 150 | fkl_batch kernel_only | 95.51 (0.22 %) | 96.81 (0.13 %) | 115.72 (0.05 %) | 97.43 (0.15 %) | -15.80 % | yes (no overlap) | +0.64 % | yes (no overlap) | +2.01 % | GPU-bound | new vs 9139ee0 |
| 150 | opencv_cuda whole_call | 1254.84 (0.11 %) | 1270.19 (0.05 %) | 1253.77 (0.19 %) | 1256.04 (0.14 %) | +0.18 % | no | -1.11 % | yes (no overlap) | +0.10 % | GPU-bound | - |
| 150 | opencv_cuda kernel_only | 1249.23 (0.05 %) | 1271.05 (0.02 %) | 1249.39 (0.27 %) | 1252.15 (0.22 %) | +0.22 % | no | -1.49 % | yes (no overlap) | +0.23 % | GPU-bound | - |
| 150 | npp whole_call | 1101.08 (0.33 %) | 1112.84 (0.06 %) | 1102.51 (0.04 %) | 1103.06 (0.19 %) | +0.05 % | no | -0.88 % | yes (no overlap) | +0.18 % | GPU-bound | - |
| 150 | npp kernel_only | 1100.73 (0.26 %) | 1113.64 (0.01 %) | 1100.92 (0.12 %) | 1099.58 (0.03 %) | -0.12 % | yes | -1.26 % | yes (no overlap) | -0.10 % | GPU-bound | - |
