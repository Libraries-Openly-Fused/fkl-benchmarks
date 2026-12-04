E21-DIAG host split, window /home/oscar/tfkl-bench/worktrees/fkl-benchmarks-e21diag-main/results/rtx4090/e21-host-split/window: quiet runs ['quiet-run1', 'quiet-run2', 'quiet-run3'], nsys runs ['nsys-run1', 'nsys-run2', 'nsys-run3']

### N = 10

**A. The host split** (us; median of the quiet runs' means, min-max)

| row | step | median | min | max |
|---|---|---:|---:|---:|
| fkl_split | views | 0.175 | 0.171 | 0.175 |
| fkl_split | ops | 0.217 | 0.205 | 0.217 |
| fkl_split | execute | 1.718 | 1.703 | 1.739 |
| fkl_split | destroy | 0.041 | 0.039 | 0.042 |
| fkl_split | sync | 6.211 | 6.206 | 6.239 |
| fkl_split | total | 8.361 | 8.327 | 8.409 |
| fkl_split | sum of the step medians | 8.361 | | |
| hand_split | rects | 0.021 | 0.021 | 0.022 |
| hand_split | params | 0.034 | 0.033 | 0.035 |
| hand_split | launch | 1.651 | 1.637 | 1.657 |
| hand_split | sync | 6.214 | 6.196 | 6.230 |
| hand_split | total | 7.908 | 7.902 | 7.941 |
| hand_split | sum of the step medians | 7.920 | | |
| clock | empty pair of stamps | 0.0176 | 0.0173 | 0.0190 |

fkl_split minus hand_split, from the medians (us):

| fkl_split step | hand_split step | difference |
|---|---|---:|
| views | rects | +0.154 |
| ops | params | +0.182 |
| execute | launch | +0.067 |
| destroy | - | +0.041 |
| sync | sync | -0.003 |
| total | total | +0.453 |

**B. The launch control** (us, the host time of the launch alone; median of the quiet runs' means, min-max)

| empty kernel | median | min | max |
|---|---:|---:|---:|
| launch_fkl_size | 1.594 | 1.585 | 1.629 |
| launch_hand_size | 1.596 | 1.593 | 1.598 |
| difference | -0.002 | | |

**C. The GPU side** (us; whole_call from the quiet runs, kernel_only and span from the nsys runs; median, min-max; the counts per call)

| row | whole_call | kernel_only | span | kernels | API launches | API waits |
|---|---:|---:|---:|---:|---:|---:|
| fkl | 8.322 (8.313-8.326) | 4.256 (4.251-4.263) | 4.256 | 1 | 1 | 1 |
| hand_cuda | 7.880 (7.863-7.896) | 4.179 (4.179-4.185) | 4.179 | 1 | 1 | 1 |
| hand_padded | 7.894 (7.879-7.908) | 4.173 (4.168-4.174) | 4.173 | 1 | 1 | 1 |

A's stamped total minus C's unstamped whole_call of the same call (quiet runs, medians, us):

- fkl_split total 8.361 - fkl whole_call 8.322 = +0.039
- hand_split total 7.908 - hand_cuda whole_call 7.880 = +0.028

### N = 150

**A. The host split** (us; median of the quiet runs' means, min-max)

| row | step | median | min | max |
|---|---|---:|---:|---:|
| fkl_split | views | 1.398 | 1.352 | 1.410 |
| fkl_split | ops | 2.290 | 2.252 | 2.345 |
| fkl_split | execute | 2.199 | 2.185 | 2.264 |
| fkl_split | destroy | 0.408 | 0.403 | 0.409 |
| fkl_split | sync | 124.498 | 124.168 | 124.708 |
| fkl_split | total | 130.833 | 130.503 | 130.952 |
| fkl_split | sum of the step medians | 130.792 | | |
| hand_split | rects | 0.050 | 0.049 | 0.050 |
| hand_split | params | 0.289 | 0.288 | 0.289 |
| hand_split | launch | 1.877 | 1.868 | 1.902 |
| hand_split | sync | 125.726 | 125.125 | 125.823 |
| hand_split | total | 127.942 | 127.366 | 128.029 |
| hand_split | sum of the step medians | 127.941 | | |
| clock | empty pair of stamps | 0.0189 | 0.0179 | 0.0189 |

fkl_split minus hand_split, from the medians (us):

| fkl_split step | hand_split step | difference |
|---|---|---:|
| views | rects | +1.348 |
| ops | params | +2.001 |
| execute | launch | +0.322 |
| destroy | - | +0.408 |
| sync | sync | -1.228 |
| total | total | +2.892 |

**B. The launch control** (us, the host time of the launch alone; median of the quiet runs' means, min-max)

| empty kernel | median | min | max |
|---|---:|---:|---:|
| launch_fkl_size | 2.008 | 1.976 | 2.087 |
| launch_hand_size | 1.941 | 1.923 | 1.982 |
| difference | +0.067 | | |

**C. The GPU side** (us; whole_call from the quiet runs, kernel_only and span from the nsys runs; median, min-max; the counts per call)

| row | whole_call | kernel_only | span | kernels | API launches | API waits |
|---|---:|---:|---:|---:|---:|---:|
| fkl | 130.905 (130.309-131.235) | 124.173 (124.094-124.179) | 124.173 | 1 | 1 | 1 |
| hand_cuda | 127.931 (127.782-128.272) | 122.621 (122.389-122.809) | 122.621 | 1 | 1 | 1 |
| hand_padded | 128.732 (128.402-128.939) | 122.818 (122.546-122.969) | 122.818 | 1 | 1 | 1 |

A's stamped total minus C's unstamped whole_call of the same call (quiet runs, medians, us):

- fkl_split total 130.833 - fkl whole_call 130.905 = -0.072
- hand_split total 127.942 - hand_cuda whole_call 127.931 = +0.010

problems: none
