| N | row, interval | old, us (spread) | 304492a, us (spread) | aa5a538, us (spread) | new 94fd215, us (spread) | new vs aa5a538 | exceeds? | new vs 304492a | exceeds? | new vs old | bound (new) | flag |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | fkl_batch whole_call | 4.71 (1.61 %) | 3.93 (0.67 %) | 4.00 (2.77 %) | 3.76 (1.61 %) | -6.05 % | yes (no overlap) | -4.44 % | yes (no overlap) | -20.23 % | host-bound | new vs aa5a538, new vs old |
| 1 | fkl_batch kernel_only | 4.13 (0.94 %) | 3.46 (1.57 %) | 3.37 (0.50 %) | 3.15 (5.41 %) | -6.35 % | yes (no overlap) | -8.98 % | yes (no overlap) | -23.60 % | host-bound | new vs aa5a538, new vs 304492a, new vs old |
| 1 | opencv_cuda whole_call | 9.74 (8.23 %) | 9.83 (1.35 %) | 9.84 (12.05 %) | 9.86 (1.48 %) | +0.14 % | no | +0.28 % | no | +1.17 % | host-bound | - |
| 1 | opencv_cuda kernel_only | 8.65 (3.47 %) | 9.14 (0.78 %) | 9.11 (1.43 %) | 9.18 (1.00 %) | +0.70 % | no | +0.34 % | no | +6.07 % | host-bound | new vs old |
| 1 | npp whole_call | 8.48 (1.09 %) | 8.43 (0.74 %) | 8.48 (1.23 %) | 8.46 (1.18 %) | -0.23 % | no | +0.29 % | no | -0.23 % | host-bound | - |
| 1 | npp kernel_only | 8.21 (0.27 %) | 8.19 (0.00 %) | 8.19 (0.00 %) | 8.19 (0.00 %) | +0.00 % | no | +0.00 % | no | -0.26 % | host-bound | - |
| 10 | fkl_batch whole_call | 9.59 (1.00 %) | 9.75 (0.50 %) | 9.82 (0.36 %) | 8.69 (0.49 %) | -11.56 % | yes (no overlap) | -10.92 % | yes (no overlap) | -9.40 % | host-bound | new vs aa5a538, new vs 304492a, new vs old |
| 10 | fkl_batch kernel_only | 9.22 (0.09 %) | 9.22 (0.09 %) | 9.22 (0.06 %) | 8.19 (0.02 %) | -11.13 % | yes (no overlap) | -11.16 % | yes (no overlap) | -11.14 % | host-bound | new vs aa5a538, new vs 304492a, new vs old |
| 10 | opencv_cuda whole_call | 80.75 (0.09 %) | 81.40 (0.23 %) | 80.87 (0.30 %) | 80.77 (0.09 %) | -0.12 % | no | -0.76 % | yes (no overlap) | +0.03 % | GPU-bound | - |
| 10 | opencv_cuda kernel_only | 78.90 (0.01 %) | 80.41 (0.01 %) | 79.54 (0.21 %) | 79.53 (0.15 %) | -0.01 % | no | -1.09 % | yes (no overlap) | +0.80 % | GPU-bound | - |
| 10 | npp whole_call | 72.49 (0.06 %) | 72.82 (0.23 %) | 72.48 (0.26 %) | 72.55 (0.38 %) | +0.09 % | no (no overlap) | -0.37 % | no | +0.08 % | GPU-bound | - |
| 10 | npp kernel_only | 72.60 (0.19 %) | 72.70 (0.00 %) | 72.01 (0.06 %) | 71.99 (0.09 %) | -0.02 % | no | -0.98 % | yes (no overlap) | -0.84 % | GPU-bound | - |
| 20 | fkl_batch whole_call | 15.81 (0.68 %) | 16.07 (0.23 %) | 16.50 (1.16 %) | 14.23 (0.58 %) | -13.76 % | yes (no overlap) | -11.45 % | yes (no overlap) | -9.99 % | host-bound | new vs aa5a538, new vs 304492a, new vs old |
| 20 | fkl_batch kernel_only | 15.38 (0.15 %) | 15.56 (0.38 %) | 15.52 (0.33 %) | 13.32 (0.11 %) | -14.22 % | yes (no overlap) | -14.41 % | yes (no overlap) | -13.43 % | host-bound | new vs aa5a538, new vs 304492a, new vs old |
| 20 | opencv_cuda whole_call | 159.35 (0.54 %) | 160.94 (0.43 %) | 159.89 (0.34 %) | 159.64 (0.24 %) | -0.16 % | no | -0.81 % | yes (no overlap) | +0.18 % | GPU-bound | - |
| 20 | opencv_cuda kernel_only | 156.91 (0.05 %) | 160.29 (0.01 %) | 157.91 (0.31 %) | 157.98 (0.16 %) | +0.04 % | no | -1.44 % | yes (no overlap) | +0.68 % | GPU-bound | - |
| 20 | npp whole_call | 143.46 (0.16 %) | 144.44 (0.10 %) | 143.41 (0.05 %) | 143.28 (0.03 %) | -0.09 % | yes (no overlap) | -0.81 % | yes (no overlap) | -0.13 % | GPU-bound | - |
| 20 | npp kernel_only | 143.54 (0.02 %) | 144.38 (0.01 %) | 142.81 (0.28 %) | 142.84 (0.15 %) | +0.02 % | no | -1.07 % | yes (no overlap) | -0.49 % | GPU-bound | - |
| 30 | fkl_batch whole_call | 22.04 (0.55 %) | 22.33 (0.45 %) | 22.82 (0.45 %) | 19.53 (1.16 %) | -14.42 % | yes (no overlap) | -12.54 % | yes (no overlap) | -11.40 % | host-bound | new vs aa5a538, new vs 304492a, new vs old |
| 30 | fkl_batch kernel_only | 21.70 (0.13 %) | 22.28 (0.32 %) | 22.53 (0.00 %) | 18.65 (0.65 %) | -17.21 % | yes (no overlap) | -16.29 % | yes (no overlap) | -14.07 % | host-bound | new vs aa5a538, new vs 304492a, new vs old |
| 30 | opencv_cuda whole_call | 238.84 (0.18 %) | 240.93 (0.08 %) | 238.49 (0.37 %) | 238.30 (0.08 %) | -0.08 % | no | -1.09 % | yes (no overlap) | -0.23 % | GPU-bound | - |
| 30 | opencv_cuda kernel_only | 236.35 (0.06 %) | 241.67 (0.00 %) | 236.30 (0.29 %) | 236.47 (0.21 %) | +0.07 % | no | -2.15 % | yes (no overlap) | +0.05 % | GPU-bound | - |
| 30 | npp whole_call | 214.64 (0.08 %) | 216.08 (0.05 %) | 214.16 (0.12 %) | 214.19 (0.16 %) | +0.01 % | no | -0.87 % | yes (no overlap) | -0.21 % | GPU-bound | - |
| 30 | npp kernel_only | 215.05 (0.02 %) | 215.42 (0.07 %) | 213.93 (0.25 %) | 213.65 (0.18 %) | -0.13 % | no | -0.82 % | yes (no overlap) | -0.65 % | GPU-bound | - |
| 40 | fkl_batch whole_call | 28.22 (0.99 %) | 28.66 (0.19 %) | 29.23 (0.30 %) | 24.81 (0.52 %) | -15.13 % | yes (no overlap) | -13.44 % | yes (no overlap) | -12.08 % | GPU-bound | new vs aa5a538, new vs 304492a, new vs old |
| 40 | fkl_batch kernel_only | 28.01 (0.26 %) | 28.67 (0.00 %) | 28.67 (0.00 %) | 24.30 (1.84 %) | -15.25 % | yes (no overlap) | -15.24 % | yes (no overlap) | -13.24 % | GPU-bound | new vs aa5a538, new vs 304492a, new vs old |
| 40 | opencv_cuda whole_call | 317.22 (0.14 %) | 321.05 (0.13 %) | 317.50 (0.52 %) | 317.57 (0.54 %) | +0.02 % | no | -1.08 % | yes (no overlap) | +0.11 % | GPU-bound | - |
| 40 | opencv_cuda kernel_only | 315.07 (0.04 %) | 321.66 (0.03 %) | 314.62 (0.34 %) | 314.61 (0.30 %) | -0.00 % | no | -2.19 % | yes (no overlap) | -0.15 % | GPU-bound | - |
| 40 | npp whole_call | 285.63 (0.07 %) | 287.69 (0.01 %) | 284.99 (0.15 %) | 285.04 (0.19 %) | +0.02 % | no | -0.92 % | yes (no overlap) | -0.21 % | GPU-bound | - |
| 40 | npp kernel_only | 286.38 (0.05 %) | 286.84 (0.01 %) | 284.59 (0.07 %) | 284.57 (0.08 %) | -0.01 % | no (no overlap) | -0.79 % | yes (no overlap) | -0.63 % | GPU-bound | - |
| 50 | fkl_batch whole_call | 34.33 (0.21 %) | 34.75 (0.17 %) | 35.56 (0.28 %) | 30.15 (0.57 %) | -15.20 % | yes (no overlap) | -13.22 % | yes (no overlap) | -12.18 % | GPU-bound | new vs aa5a538, new vs 304492a, new vs old |
| 50 | fkl_batch kernel_only | 34.22 (0.50 %) | 34.82 (0.00 %) | 34.83 (0.05 %) | 29.69 (0.24 %) | -14.77 % | yes (no overlap) | -14.74 % | yes (no overlap) | -13.24 % | GPU-bound | new vs aa5a538, new vs 304492a, new vs old |
| 50 | opencv_cuda whole_call | 396.26 (0.15 %) | 400.24 (0.09 %) | 395.68 (0.67 %) | 396.56 (0.29 %) | +0.22 % | no | -0.92 % | yes (no overlap) | +0.08 % | GPU-bound | - |
| 50 | opencv_cuda kernel_only | 392.85 (0.02 %) | 401.82 (0.02 %) | 392.99 (0.37 %) | 393.04 (0.30 %) | +0.01 % | no | -2.19 % | yes (no overlap) | +0.05 % | GPU-bound | - |
| 50 | npp whole_call | 356.90 (0.13 %) | 359.28 (0.04 %) | 356.31 (0.13 %) | 356.58 (0.16 %) | +0.07 % | no | -0.75 % | yes (no overlap) | -0.09 % | GPU-bound | - |
| 50 | npp kernel_only | 357.64 (0.03 %) | 358.45 (0.01 %) | 355.82 (0.21 %) | 355.61 (0.13 %) | -0.06 % | no | -0.79 % | yes (no overlap) | -0.57 % | GPU-bound | - |
| 60 | fkl_batch whole_call | 40.61 (0.15 %) | 41.04 (0.19 %) | 42.05 (0.30 %) | 35.56 (0.12 %) | -15.43 % | yes (no overlap) | -13.35 % | yes (no overlap) | -12.43 % | GPU-bound | new vs aa5a538, new vs 304492a, new vs old |
| 60 | fkl_batch kernel_only | 40.46 (0.27 %) | 40.96 (0.02 %) | 41.08 (0.24 %) | 34.82 (0.03 %) | -15.24 % | yes (no overlap) | -15.01 % | yes (no overlap) | -13.95 % | GPU-bound | new vs aa5a538, new vs 304492a, new vs old |
| 60 | opencv_cuda whole_call | 473.28 (0.23 %) | 478.60 (0.23 %) | 475.49 (0.12 %) | 474.84 (0.35 %) | -0.14 % | no | -0.79 % | yes (no overlap) | +0.33 % | GPU-bound | - |
| 60 | opencv_cuda kernel_only | 466.99 (0.01 %) | 476.52 (0.02 %) | 471.38 (0.32 %) | 471.37 (0.30 %) | -0.00 % | no | -1.08 % | yes (no overlap) | +0.94 % | GPU-bound | - |
| 60 | npp whole_call | 427.89 (0.11 %) | 430.94 (0.03 %) | 426.93 (0.03 %) | 426.88 (0.13 %) | -0.01 % | no | -0.94 % | yes (no overlap) | -0.23 % | GPU-bound | - |
| 60 | npp kernel_only | 428.97 (0.02 %) | 430.09 (0.00 %) | 426.49 (0.30 %) | 426.31 (0.05 %) | -0.04 % | no | -0.88 % | yes (no overlap) | -0.62 % | GPU-bound | - |
| 70 | fkl_batch whole_call | 46.77 (0.17 %) | 47.28 (0.03 %) | 48.43 (0.21 %) | 40.89 (0.25 %) | -15.57 % | yes (no overlap) | -13.52 % | yes (no overlap) | -12.58 % | GPU-bound | new vs aa5a538, new vs 304492a, new vs old |
| 70 | fkl_batch kernel_only | 46.79 (0.28 %) | 47.11 (0.01 %) | 47.28 (0.08 %) | 39.94 (0.03 %) | -15.53 % | yes (no overlap) | -15.23 % | yes (no overlap) | -14.64 % | GPU-bound | new vs aa5a538, new vs 304492a, new vs old |
| 70 | opencv_cuda whole_call | 553.34 (0.21 %) | 559.33 (0.13 %) | 552.60 (0.22 %) | 553.97 (0.18 %) | +0.25 % | yes (no overlap) | -0.96 % | yes (no overlap) | +0.11 % | GPU-bound | - |
| 70 | opencv_cuda kernel_only | 548.40 (0.02 %) | 560.00 (0.02 %) | 549.79 (0.29 %) | 551.25 (0.27 %) | +0.27 % | no | -1.56 % | yes (no overlap) | +0.52 % | GPU-bound | - |
| 70 | npp whole_call | 499.02 (0.03 %) | 502.53 (0.05 %) | 497.93 (0.15 %) | 498.72 (0.10 %) | +0.16 % | yes | -0.76 % | yes (no overlap) | -0.06 % | GPU-bound | - |
| 70 | npp kernel_only | 500.46 (0.01 %) | 501.76 (0.00 %) | 497.39 (0.05 %) | 497.22 (0.09 %) | -0.03 % | no | -0.90 % | yes (no overlap) | -0.65 % | GPU-bound | - |
| 80 | fkl_batch whole_call | 52.58 (0.26 %) | 53.65 (1.12 %) | 54.76 (0.22 %) | 46.08 (0.22 %) | -15.85 % | yes (no overlap) | -14.11 % | yes (no overlap) | -12.36 % | GPU-bound | new vs aa5a538, new vs 304492a, new vs old |
| 80 | fkl_batch kernel_only | 52.71 (0.28 %) | 53.26 (0.01 %) | 53.54 (0.43 %) | 45.06 (0.02 %) | -15.85 % | yes (no overlap) | -15.40 % | yes (no overlap) | -14.52 % | GPU-bound | new vs aa5a538, new vs 304492a, new vs old |
| 80 | opencv_cuda whole_call | 632.73 (0.17 %) | 639.96 (0.17 %) | 632.49 (0.07 %) | 633.53 (0.18 %) | +0.16 % | no (no overlap) | -1.01 % | yes (no overlap) | +0.13 % | GPU-bound | - |
| 80 | opencv_cuda kernel_only | 628.17 (0.03 %) | 643.05 (0.03 %) | 628.26 (0.32 %) | 629.91 (0.27 %) | +0.26 % | no | -2.04 % | yes (no overlap) | +0.28 % | GPU-bound | - |
| 80 | npp whole_call | 569.89 (0.11 %) | 574.17 (0.04 %) | 569.01 (0.19 %) | 569.83 (0.35 %) | +0.14 % | no | -0.75 % | yes (no overlap) | -0.01 % | GPU-bound | - |
| 80 | npp kernel_only | 571.56 (0.05 %) | 573.44 (0.00 %) | 569.00 (0.31 %) | 568.23 (0.12 %) | -0.14 % | no | -0.91 % | yes (no overlap) | -0.58 % | GPU-bound | - |
| 90 | fkl_batch whole_call | 59.02 (0.68 %) | 60.22 (0.09 %) | 61.15 (0.21 %) | 51.35 (0.16 %) | -16.03 % | yes (no overlap) | -14.72 % | yes (no overlap) | -13.00 % | GPU-bound | new vs aa5a538, new vs 304492a, new vs old |
| 90 | fkl_batch kernel_only | 58.75 (0.06 %) | 59.43 (0.03 %) | 60.19 (0.60 %) | 50.18 (0.01 %) | -16.64 % | yes (no overlap) | -15.56 % | yes (no overlap) | -14.60 % | GPU-bound | new vs aa5a538, new vs 304492a, new vs old |
| 90 | opencv_cuda whole_call | 711.16 (0.12 %) | 718.91 (0.14 %) | 712.59 (0.14 %) | 713.39 (0.32 %) | +0.11 % | no | -0.77 % | yes (no overlap) | +0.31 % | GPU-bound | - |
| 90 | opencv_cuda kernel_only | 704.94 (0.04 %) | 720.03 (0.07 %) | 709.19 (0.29 %) | 711.09 (0.26 %) | +0.27 % | no | -1.24 % | yes (no overlap) | +0.87 % | GPU-bound | - |
| 90 | npp whole_call | 641.02 (0.05 %) | 646.07 (0.09 %) | 640.66 (0.21 %) | 641.34 (0.06 %) | +0.11 % | no | -0.73 % | yes (no overlap) | +0.05 % | GPU-bound | - |
| 90 | npp kernel_only | 643.00 (0.05 %) | 645.12 (0.00 %) | 641.01 (0.13 %) | 640.54 (0.10 %) | -0.07 % | no | -0.71 % | yes (no overlap) | -0.38 % | GPU-bound | - |
| 100 | fkl_batch whole_call | 65.35 (0.20 %) | 66.27 (0.06 %) | 67.34 (0.20 %) | 56.44 (0.10 %) | -16.19 % | yes (no overlap) | -14.85 % | yes (no overlap) | -13.64 % | GPU-bound | new vs aa5a538, new vs 304492a, new vs old |
| 100 | fkl_batch kernel_only | 64.98 (0.34 %) | 65.62 (0.03 %) | 66.52 (0.06 %) | 55.30 (0.01 %) | -16.86 % | yes (no overlap) | -15.73 % | yes (no overlap) | -14.90 % | GPU-bound | new vs aa5a538, new vs 304492a, new vs old |
| 100 | opencv_cuda whole_call | 803.48 (0.45 %) | 811.14 (0.10 %) | 802.25 (0.21 %) | 800.83 (0.49 %) | -0.18 % | no | -1.27 % | yes (no overlap) | -0.33 % | GPU-bound | - |
| 100 | opencv_cuda kernel_only | 797.20 (0.39 %) | 807.80 (0.02 %) | 799.00 (0.25 %) | 798.97 (0.22 %) | -0.00 % | no | -1.09 % | yes (no overlap) | +0.22 % | GPU-bound | - |
| 100 | npp whole_call | 713.00 (0.43 %) | 718.93 (0.22 %) | 715.05 (0.28 %) | 715.25 (0.22 %) | +0.03 % | no | -0.51 % | yes (no overlap) | +0.31 % | GPU-bound | - |
| 100 | npp kernel_only | 714.76 (0.55 %) | 718.05 (0.04 %) | 713.53 (0.27 %) | 713.70 (0.05 %) | +0.02 % | no | -0.61 % | yes (no overlap) | -0.15 % | GPU-bound | - |
| 110 | fkl_batch whole_call | 71.52 (0.20 %) | 72.47 (0.04 %) | 73.66 (0.29 %) | 61.64 (0.11 %) | -16.32 % | yes (no overlap) | -14.95 % | yes (no overlap) | -13.81 % | GPU-bound | new vs aa5a538, new vs 304492a, new vs old |
| 110 | fkl_batch kernel_only | 71.00 (0.10 %) | 71.80 (0.12 %) | 72.67 (0.06 %) | 60.43 (0.03 %) | -16.84 % | yes (no overlap) | -15.84 % | yes (no overlap) | -14.89 % | GPU-bound | new vs aa5a538, new vs 304492a, new vs old |
| 110 | opencv_cuda whole_call | 890.58 (0.22 %) | 899.85 (0.17 %) | 894.75 (0.08 %) | 895.25 (0.15 %) | +0.06 % | no | -0.51 % | yes (no overlap) | +0.52 % | GPU-bound | - |
| 110 | opencv_cuda kernel_only | 882.89 (0.33 %) | 893.84 (0.01 %) | 892.69 (0.20 %) | 892.94 (0.20 %) | +0.03 % | no | -0.10 % | no (no overlap) | +1.14 % | GPU-bound | - |
| 110 | npp whole_call | 792.16 (0.16 %) | 800.81 (0.03 %) | 793.18 (0.35 %) | 794.46 (0.06 %) | +0.16 % | no | -0.79 % | yes (no overlap) | +0.29 % | GPU-bound | - |
| 110 | npp kernel_only | 791.87 (0.28 %) | 801.77 (0.01 %) | 792.33 (0.05 %) | 792.49 (0.05 %) | +0.02 % | no | -1.16 % | yes (no overlap) | +0.08 % | GPU-bound | - |
| 120 | fkl_batch whole_call | 77.67 (0.05 %) | 78.67 (0.09 %) | 80.13 (0.63 %) | 67.14 (0.04 %) | -16.21 % | yes (no overlap) | -14.65 % | yes (no overlap) | -13.56 % | GPU-bound | new vs aa5a538, new vs 304492a, new vs old |
| 120 | fkl_batch kernel_only | 77.06 (0.14 %) | 77.95 (0.07 %) | 78.80 (0.04 %) | 65.54 (0.02 %) | -16.83 % | yes (no overlap) | -15.92 % | yes (no overlap) | -14.95 % | GPU-bound | new vs aa5a538, new vs 304492a, new vs old |
| 120 | opencv_cuda whole_call | 985.64 (0.32 %) | 995.24 (0.05 %) | 992.45 (0.10 %) | 993.03 (0.05 %) | +0.06 % | no | -0.22 % | yes (no overlap) | +0.75 % | GPU-bound | - |
| 120 | opencv_cuda kernel_only | 978.02 (0.11 %) | 991.00 (0.01 %) | 988.24 (0.19 %) | 988.39 (0.22 %) | +0.02 % | no | -0.26 % | yes (no overlap) | +1.06 % | GPU-bound | - |
| 120 | npp whole_call | 874.80 (0.23 %) | 880.67 (0.12 %) | 877.37 (0.21 %) | 878.04 (0.17 %) | +0.08 % | no | -0.30 % | yes (no overlap) | +0.37 % | GPU-bound | - |
| 120 | npp kernel_only | 875.81 (0.28 %) | 880.99 (0.05 %) | 875.35 (0.01 %) | 875.54 (0.01 %) | +0.02 % | yes (no overlap) | -0.62 % | yes (no overlap) | -0.03 % | GPU-bound | - |
| 130 | fkl_batch whole_call | 83.84 (0.08 %) | 85.04 (0.18 %) | 86.33 (0.16 %) | 72.34 (0.15 %) | -16.21 % | yes (no overlap) | -14.94 % | yes (no overlap) | -13.72 % | GPU-bound | new vs aa5a538, new vs 304492a, new vs old |
| 130 | fkl_batch kernel_only | 83.27 (0.20 %) | 84.14 (0.01 %) | 85.00 (0.02 %) | 70.69 (0.02 %) | -16.84 % | yes (no overlap) | -15.99 % | yes (no overlap) | -15.11 % | GPU-bound | new vs aa5a538, new vs 304492a, new vs old |
| 130 | opencv_cuda whole_call | 1080.27 (0.12 %) | 1090.96 (0.17 %) | 1081.86 (0.20 %) | 1080.78 (0.23 %) | -0.10 % | no | -0.93 % | yes (no overlap) | +0.05 % | GPU-bound | - |
| 130 | opencv_cuda kernel_only | 1075.15 (0.14 %) | 1091.85 (0.01 %) | 1076.89 (0.21 %) | 1077.28 (0.24 %) | +0.04 % | no | -1.33 % | yes (no overlap) | +0.20 % | GPU-bound | - |
| 130 | npp whole_call | 948.94 (0.26 %) | 956.90 (0.02 %) | 950.45 (0.09 %) | 951.63 (0.22 %) | +0.12 % | no | -0.55 % | yes (no overlap) | +0.28 % | GPU-bound | - |
| 130 | npp kernel_only | 949.32 (0.28 %) | 957.21 (0.01 %) | 949.70 (0.05 %) | 949.65 (0.07 %) | -0.01 % | no | -0.79 % | yes (no overlap) | +0.04 % | GPU-bound | - |
| 140 | fkl_batch whole_call | 89.92 (0.13 %) | 91.16 (0.03 %) | 92.62 (0.08 %) | 77.74 (0.19 %) | -16.06 % | yes (no overlap) | -14.72 % | yes (no overlap) | -13.55 % | GPU-bound | new vs aa5a538, new vs 304492a, new vs old |
| 140 | fkl_batch kernel_only | 89.33 (0.20 %) | 90.43 (0.14 %) | 91.20 (0.06 %) | 75.87 (0.07 %) | -16.81 % | yes (no overlap) | -16.10 % | yes (no overlap) | -15.07 % | GPU-bound | new vs aa5a538, new vs 304492a, new vs old |
| 140 | opencv_cuda whole_call | 1168.11 (0.28 %) | 1183.26 (0.05 %) | 1171.46 (0.12 %) | 1171.72 (0.32 %) | +0.02 % | no | -0.98 % | yes (no overlap) | +0.31 % | GPU-bound | - |
| 140 | opencv_cuda kernel_only | 1166.46 (0.06 %) | 1182.89 (0.01 %) | 1166.14 (0.01 %) | 1166.22 (0.23 %) | +0.01 % | no | -1.41 % | yes (no overlap) | -0.02 % | GPU-bound | - |
| 140 | npp whole_call | 1025.35 (0.19 %) | 1037.64 (0.06 %) | 1028.30 (0.08 %) | 1028.42 (0.15 %) | +0.01 % | no | -0.89 % | yes (no overlap) | +0.30 % | GPU-bound | - |
| 140 | npp kernel_only | 1025.32 (0.27 %) | 1038.38 (0.01 %) | 1025.60 (0.04 %) | 1025.68 (0.03 %) | +0.01 % | no (no overlap) | -1.22 % | yes (no overlap) | +0.03 % | GPU-bound | - |
| 150 | fkl_batch whole_call | 96.08 (0.54 %) | 97.34 (0.03 %) | 98.91 (0.10 %) | 82.93 (0.22 %) | -16.16 % | yes (no overlap) | -14.81 % | yes (no overlap) | -13.69 % | GPU-bound | new vs aa5a538, new vs 304492a, new vs old |
| 150 | fkl_batch kernel_only | 95.51 (0.22 %) | 96.81 (0.13 %) | 97.43 (0.15 %) | 81.08 (0.14 %) | -16.78 % | yes (no overlap) | -16.25 % | yes (no overlap) | -15.11 % | GPU-bound | new vs aa5a538, new vs 304492a, new vs old |
| 150 | opencv_cuda whole_call | 1254.84 (0.11 %) | 1270.19 (0.05 %) | 1256.04 (0.14 %) | 1255.85 (0.19 %) | -0.02 % | no | -1.13 % | yes (no overlap) | +0.08 % | GPU-bound | - |
| 150 | opencv_cuda kernel_only | 1249.23 (0.05 %) | 1271.05 (0.02 %) | 1252.15 (0.22 %) | 1252.41 (0.24 %) | +0.02 % | no | -1.47 % | yes (no overlap) | +0.25 % | GPU-bound | - |
| 150 | npp whole_call | 1101.08 (0.33 %) | 1112.84 (0.06 %) | 1103.06 (0.19 %) | 1102.24 (0.09 %) | -0.07 % | no | -0.95 % | yes (no overlap) | +0.11 % | GPU-bound | - |
| 150 | npp kernel_only | 1100.73 (0.26 %) | 1113.64 (0.01 %) | 1099.58 (0.03 %) | 1099.70 (0.07 %) | +0.01 % | no | -1.25 % | yes (no overlap) | -0.09 % | GPU-bound | - |
