# E19 crop sweep, RX 9060: the timing summary (fkl_loop is in the raw CSVs only)

## The times: the median of the three quiet runs' means (min-max), ms

| N | fkl_batch whole_call | fkl_batch kernel_only | rpp whole_call | rpp kernel_only |
|--:|--:|--:|--:|--:|
| 1 | 0.0133 (0.0133-0.0134) | 0.0163 (0.0163-0.0163) | 0.0265 (0.0231-0.0278) | 0.0279 (0.0279-0.0286) |
| 10 | 0.0503 (0.0409-0.0523) | 0.0526 (0.0400-0.0562) | 0.0836 (0.0715-0.0839) | 0.0755 (0.0709-0.0782) |
| 20 | 0.0761 (0.0761-0.0781) | 0.0687 (0.0685-0.0694) | 0.1292 (0.1291-0.1325) | 0.1308 (0.1298-0.1352) |
| 30 | 0.1075 (0.1062-0.1078) | 0.0985 (0.0984-0.0985) | 0.1853 (0.1851-0.1856) | 0.1859 (0.1855-0.1860) |
| 40 | 0.1383 (0.1372-0.1388) | 0.1268 (0.1267-0.1269) | 0.2620 (0.2620-0.2630) | 0.2576 (0.2575-0.2578) |
| 50 | 0.1685 (0.1675-0.1698) | 0.1553 (0.1551-0.1559) | 0.3581 (0.3580-0.3597) | 0.3533 (0.3532-0.3635) |
| 60 | 0.2043 (0.2036-0.2062) | 0.1894 (0.1890-0.1902) | 0.4267 (0.4266-0.4270) | 0.4210 (0.4210-0.4213) |
| 70 | 0.2413 (0.2411-0.2432) | 0.2248 (0.2244-0.2261) | 0.4966 (0.4964-0.4980) | 0.4938 (0.4938-0.4942) |
| 80 | 0.2811 (0.2802-0.2820) | 0.2617 (0.2616-0.2631) | 0.5796 (0.5792-0.5797) | 0.5756 (0.5733-0.5760) |
| 90 | 0.3137 (0.3102-0.3142) | 0.2923 (0.2916-0.2924) | 0.6729 (0.6724-0.6755) | 0.6667 (0.6663-0.6681) |
| 100 | 0.3456 (0.3437-0.3496) | 0.3216 (0.3216-0.3218) | 0.7581 (0.7579-0.7583) | 0.7500 (0.7498-0.7501) |
| 110 | 0.3760 (0.3740-0.3793) | 0.3506 (0.3504-0.3506) | 0.8459 (0.8458-0.8467) | 0.8378 (0.8372-0.8380) |
| 120 | 0.4072 (0.4048-0.4080) | 0.3803 (0.3798-0.3808) | 0.9348 (0.9347-0.9352) | 0.9275 (0.9271-0.9279) |
| 130 | 0.4350 (0.4339-0.4399) | 0.4074 (0.4069-0.4077) | 1.0106 (1.0106-1.0118) | 1.0048 (1.0043-1.0055) |
| 140 | 0.4701 (0.4697-0.4726) | 0.4342 (0.4341-0.4344) | 1.0863 (1.0854-1.0877) | 1.0807 (1.0798-1.0812) |
| 150 | 0.5007 (0.4992-0.5062) | 0.4633 (0.4629-0.4645) | 1.1582 (1.1571-1.1583) | 1.1521 (1.1349-1.1527) |

The largest spread of the three runs' means: 30.8 % (fkl_batch, kernel_only, N = 10).

## rpp / fkl_batch: the median of the three per-run ratios (min-max)

| N | whole_call | kernel_only |
|--:|--:|--:|
| 1 | 1.97 (1.74-2.10) | 1.71 (1.71-1.76) |
| 10 | 1.66 (1.60-1.75) | 1.44 (1.39-1.77) |
| 20 | 1.70 (1.65-1.74) | 1.91 (1.89-1.95) |
| 30 | 1.72 (1.72-1.75) | 1.89 (1.88-1.89) |
| 40 | 1.89 (1.89-1.92) | 2.03 (2.03-2.03) |
| 50 | 2.13 (2.11-2.15) | 2.28 (2.27-2.33) |
| 60 | 2.09 (2.07-2.10) | 2.22 (2.21-2.23) |
| 70 | 2.06 (2.05-2.06) | 2.20 (2.18-2.20) |
| 80 | 2.06 (2.06-2.07) | 2.20 (2.18-2.20) |
| 90 | 2.14 (2.14-2.18) | 2.28 (2.28-2.29) |
| 100 | 2.19 (2.17-2.20) | 2.33 (2.33-2.33) |
| 110 | 2.25 (2.23-2.26) | 2.39 (2.39-2.39) |
| 120 | 2.30 (2.29-2.31) | 2.44 (2.44-2.44) |
| 130 | 2.33 (2.30-2.33) | 2.47 (2.47-2.47) |
| 140 | 2.31 (2.30-2.31) | 2.49 (2.49-2.49) |
| 150 | 2.31 (2.29-2.32) | 2.48 (2.45-2.49) |

## GPU- or host-bound: kernel_only against whole_call of the medians (GPU-bound below 3 %)

| N | fkl_batch | rpp |
|--:|--:|--:|
| 1 | +22.43 % (host) | +5.52 % (host) |
| 10 | +4.68 % (host) | -9.61 % (host) |
| 20 | -9.79 % (host) | +1.29 % (GPU) |
| 30 | -8.39 % (host) | +0.34 % (GPU) |
| 40 | -8.33 % (host) | -1.69 % (GPU) |
| 50 | -7.78 % (host) | -1.34 % (GPU) |
| 60 | -7.29 % (host) | -1.33 % (GPU) |
| 70 | -6.83 % (host) | -0.56 % (GPU) |
| 80 | -6.92 % (host) | -0.69 % (GPU) |
| 90 | -6.82 % (host) | -0.92 % (GPU) |
| 100 | -6.97 % (host) | -1.08 % (GPU) |
| 110 | -6.77 % (host) | -0.96 % (GPU) |
| 120 | -6.61 % (host) | -0.78 % (GPU) |
| 130 | -6.35 % (host) | -0.58 % (GPU) |
| 140 | -7.65 % (host) | -0.51 % (GPU) |
| 150 | -7.47 % (host) | -0.52 % (GPU) |

## The clock, power and temperature in the quiet runs' timing (hwmon every 100 ms)

| N | samples | sclk min / median / max (MHz) | below 3.1 GHz | median power (W) | max edge / junction / memory (°C) | sclk after the 2 s warm-up (MHz) |
|--:|--:|---|--:|--:|---|---|
| 1 | 32 | 3458 / 3485/3485/3484 / 3486 | 0 | 38/39/39 | 52 / 55 / 50 | 3486/3485/3484 |
| 10 | 33 | 3387 / 3482/3482/3482 / 3486 | 0 | 45/40/54 | 53 / 56 / 52 | 3488/3486/3462 |
| 20 | 33 | 3387 / 3477/3483/3463 / 3485 | 0 | 47/49/49 | 54 / 58 / 52 | 3487/3484/3425 |
| 30 | 33 | 3405 / 3472/3469/3475 / 3484 | 0 | 52/51/51 | 53 / 57 / 52 | 3485/3491/3485 |
| 40 | 36 | 3140 / 3479/3477/3478 / 3485 | 0 | 52/54/55 | 54 / 58 / 54 | 3487/3485/3485 |
| 50 | 34 | 3428 / 3474/3453/3453 / 3483 | 0 | 54/53/54 | 53 / 59 / 52 | 3487/3486/3484 |
| 60 | 36 | 3399 / 3475/3474/3475 / 3482 | 0 | 54/54/55 | 53 / 58 / 52 | 3486/3483/3485 |
| 70 | 38 | 3185 / 3448/3452/3470 / 3481 | 0 | 58/55/55 | 53 / 64 / 52 | 3486/3485/3485 |
| 80 | 38 | 3169 / 3466/3465/3440 / 3482 | 0 | 56/61/61 | 53 / 63 / 54 | 3486/3487/3486 |
| 90 | 38 | 3238 / 3462/3462/3439 / 3479 | 0 | 62/54/62 | 53 / 62 / 54 | 3486/3486/3485 |
| 100 | 39 | 3248 / 3458/3459/3459 / 3480 | 0 | 67/66/66 | 54 / 61 / 54 | 3487/3485/3486 |
| 110 | 39 | 3074 / 3455/3439/3457 / 3478 | 1 | 64/66/63 | 53 / 65 / 54 | 3486/3486/3486 |
| 120 | 40 | 3129 / 3445/3451/3440 / 3478 | 0 | 66/68/67 | 53 / 64 / 54 | 3485/3486/3486 |
| 130 | 42 | 3218 / 3449/3442/3436 / 3476 | 0 | 56/66/68 | 53 / 62 / 54 | 3486/3485/3486 |
| 140 | 42 | 3215 / 3446/3436/3428 / 3474 | 0 | 62/70/69 | 54 / 63 / 54 | 3486/3485/3486 |
| 150 | 42 | 3010 / 3430/3440/3437 / 3474 | 1 | 70/69/70 | 54 / 64 / 54 | 3486/3485/3491 |

## sclk at the interval boundaries (before-after, min-max over the three quiet runs, MHz)

| N | fkl_batch whole_call | fkl_batch kernel_only | rpp whole_call | rpp kernel_only |
|--:|---|---|---|---|
| 1 | 3482-3486 / 3443-3487 | 3443-3487 / 3484-3485 | 3484-3485 / 3481-3486 | 3481-3486 / 3483-3486 |
| 10 | 3478-3484 / 3283-3376 | 3283-3376 / 3484-3485 | 3484-3485 / 3391-3440 | 3391-3440 / 3484-3486 |
| 20 | 3450-3475 / 3126-3289 | 3126-3289 / 3482-3484 | 3482-3484 / 3402-3412 | 3402-3412 / 3483-3485 |
| 30 | 3467-3483 / 3078-3218 | 3078-3218 / 3480-3483 | 3480-3483 / 3384-3405 | 3384-3405 / 3483-3485 |
| 40 | 3456-3464 / 3139-3179 | 3139-3179 / 3479-3483 | 3479-3483 / 3400-3415 | 3400-3415 / 3482-3490 |
| 50 | 3429-3471 / 3034-3169 | 3034-3169 / 3479-3481 | 3479-3481 / 3403-3443 | 3403-3443 / 3481-3483 |
| 60 | 3446-3449 / 3089-3100 | 3089-3100 / 3477-3488 | 3477-3488 / 3403-3428 | 3403-3428 / 3482-3484 |
| 70 | 3440-3443 / 2908-3082 | 2908-3082 / 3474-3477 | 3474-3477 / 3401-3439 | 3401-3439 / 3478-3480 |
| 80 | 3435-3473 / 3041-3068 | 3041-3068 / 3474-3477 | 3474-3477 / 3430-3438 | 3430-3438 / 3473-3482 |
| 90 | 3423-3480 / 3003-3061 | 3003-3061 / 3469-3474 | 3469-3474 / 3433-3439 | 3433-3439 / 3477-3479 |
| 100 | 3420-3430 / 3017-3071 | 3017-3071 / 3461-3469 | 3461-3469 / 3432-3434 | 3432-3434 / 3475-3479 |
| 110 | 3419-3470 / 2949-3080 | 2949-3080 / 3461-3467 | 3461-3467 / 3414-3427 | 3414-3427 / 3476-3477 |
| 120 | 3413-3415 / 3020-3083 | 3020-3083 / 3455-3464 | 3455-3464 / 3423-3425 | 3423-3425 / 3477-3479 |
| 130 | 3397-3487 / 3042-3080 | 3042-3080 / 3448-3459 | 3448-3459 / 3429-3441 | 3429-3441 / 3474-3476 |
| 140 | 3402-3411 / 3011-3035 | 3011-3035 / 3453-3463 | 3453-3463 / 3433-3444 | 3433-3444 / 3464-3475 |
| 150 | 3393-3413 / 2932-3054 | 2932-3054 / 3447-3452 | 3447-3452 / 3437-3444 | 3437-3444 / 3470-3471 |

## The N = 30 repeat against results/rx9060/e19-batched-box/

| row, interval | old (ms) | new (ms) | change | spread old / new | exceeds the larger spread? | > 3 %? |
|---|--:|--:|--:|--:|---|---|
| fkl_batch whole_call | 0.1136 | 0.1075 | -5.4 % | 0.8 / 1.5 % | yes | FLAG |
| fkl_batch kernel_only | 0.1029 | 0.0985 | -4.3 % | 0.7 / 0.1 % | yes | FLAG |
| rpp whole_call | 0.1887 | 0.1853 | -1.8 % | 0.4 / 0.3 % | yes | no |
| rpp kernel_only | 0.2010 | 0.1859 | -7.5 % | 0.2 / 0.3 % | yes | FLAG |

## The unused runs (warm-up, rocprofv3) against the quiet medians: 48 of 128 values above 3 %

- warmup: change -2.0 to +9.6 %; above 3 %: 3 of 64
- rocprofv3: change -0.3 to +69.8 %; above 3 %: 45 of 64
  - FLAG warmup N = 1 rpp whole_call: 0.028989 ms against 0.026455 (+9.58 %)
  - FLAG warmup N = 10 fkl_batch whole_call: 0.051883 ms against 0.050277 (+3.19 %)
  - FLAG warmup N = 20 rpp kernel_only: 0.134980 ms against 0.130849 (+3.16 %)
  - FLAG rocprofv3 N = 1 fkl_batch whole_call: 0.019968 ms against 0.013304 (+50.09 %)
  - FLAG rocprofv3 N = 1 fkl_batch kernel_only: 0.024263 ms against 0.016288 (+48.96 %)
  - FLAG rocprofv3 N = 1 rpp whole_call: 0.040997 ms against 0.026455 (+54.97 %)
  - FLAG rocprofv3 N = 1 rpp kernel_only: 0.047397 ms against 0.027914 (+69.80 %)
  - FLAG rocprofv3 N = 10 fkl_batch whole_call: 0.057125 ms against 0.050277 (+13.62 %)
  - FLAG rocprofv3 N = 10 fkl_batch kernel_only: 0.058441 ms against 0.052630 (+11.04 %)
  - FLAG rocprofv3 N = 10 rpp whole_call: 0.117484 ms against 0.083555 (+40.61 %)
  - FLAG rocprofv3 N = 10 rpp kernel_only: 0.115176 ms against 0.075527 (+52.50 %)
  - FLAG rocprofv3 N = 20 fkl_batch whole_call: 0.081092 ms against 0.076114 (+6.54 %)
  - FLAG rocprofv3 N = 20 fkl_batch kernel_only: 0.076140 ms against 0.068666 (+10.88 %)
  - FLAG rocprofv3 N = 20 rpp whole_call: 0.184603 ms against 0.129177 (+42.91 %)
  - FLAG rocprofv3 N = 20 rpp kernel_only: 0.193112 ms against 0.130849 (+47.58 %)
  - FLAG rocprofv3 N = 30 fkl_batch whole_call: 0.113351 ms against 0.107527 (+5.42 %)
  - FLAG rocprofv3 N = 30 fkl_batch kernel_only: 0.107496 ms against 0.098509 (+9.12 %)
  - FLAG rocprofv3 N = 30 rpp whole_call: 0.274361 ms against 0.185309 (+48.06 %)
  - FLAG rocprofv3 N = 30 rpp kernel_only: 0.279363 ms against 0.185946 (+50.24 %)
  - FLAG rocprofv3 N = 40 fkl_batch kernel_only: 0.135082 ms against 0.126814 (+6.52 %)
  - FLAG rocprofv3 N = 40 rpp whole_call: 0.377666 ms against 0.262046 (+44.12 %)
  - FLAG rocprofv3 N = 40 rpp kernel_only: 0.368713 ms against 0.257624 (+43.12 %)
  - FLAG rocprofv3 N = 50 fkl_batch whole_call: 0.174451 ms against 0.168451 (+3.56 %)
  - FLAG rocprofv3 N = 50 fkl_batch kernel_only: 0.160434 ms against 0.155348 (+3.27 %)
  - FLAG rocprofv3 N = 50 rpp whole_call: 0.468778 ms against 0.358119 (+30.90 %)
  - FLAG rocprofv3 N = 50 rpp kernel_only: 0.463628 ms against 0.353308 (+31.22 %)
  - FLAG rocprofv3 N = 60 fkl_batch kernel_only: 0.196086 ms against 0.189409 (+3.53 %)
  - FLAG rocprofv3 N = 60 rpp whole_call: 0.592029 ms against 0.426687 (+38.75 %)
  - FLAG rocprofv3 N = 60 rpp kernel_only: 0.589491 ms against 0.421002 (+40.02 %)
  - FLAG rocprofv3 N = 70 fkl_batch kernel_only: 0.233484 ms against 0.224817 (+3.85 %)
  - FLAG rocprofv3 N = 70 rpp whole_call: 0.691518 ms against 0.496627 (+39.24 %)
  - FLAG rocprofv3 N = 70 rpp kernel_only: 0.684801 ms against 0.493837 (+38.67 %)
  - FLAG rocprofv3 N = 80 rpp whole_call: 0.804012 ms against 0.579570 (+38.73 %)
  - FLAG rocprofv3 N = 80 rpp kernel_only: 0.793234 ms against 0.575553 (+37.82 %)
  - FLAG rocprofv3 N = 90 rpp whole_call: 0.927201 ms against 0.672885 (+37.79 %)
  - FLAG rocprofv3 N = 90 rpp kernel_only: 0.912847 ms against 0.666690 (+36.92 %)
  - FLAG rocprofv3 N = 100 rpp whole_call: 1.031059 ms against 0.758137 (+36.00 %)
  - FLAG rocprofv3 N = 100 rpp kernel_only: 1.018845 ms against 0.749957 (+35.85 %)
  - FLAG rocprofv3 N = 110 rpp whole_call: 1.142957 ms against 0.845926 (+35.11 %)
  - FLAG rocprofv3 N = 110 rpp kernel_only: 1.131875 ms against 0.837826 (+35.10 %)
  - FLAG rocprofv3 N = 120 rpp whole_call: 1.257977 ms against 0.934768 (+34.58 %)
  - FLAG rocprofv3 N = 120 rpp kernel_only: 1.247256 ms against 0.927471 (+34.48 %)
  - FLAG rocprofv3 N = 130 rpp whole_call: 1.316225 ms against 1.010571 (+30.25 %)
  - FLAG rocprofv3 N = 130 rpp kernel_only: 1.282197 ms against 1.004757 (+27.61 %)
  - FLAG rocprofv3 N = 140 rpp whole_call: 1.500509 ms against 1.086271 (+38.13 %)
  - FLAG rocprofv3 N = 140 rpp kernel_only: 1.448902 ms against 1.080748 (+34.06 %)
  - FLAG rocprofv3 N = 150 rpp whole_call: 1.608729 ms against 1.158170 (+38.90 %)
  - FLAG rocprofv3 N = 150 rpp kernel_only: 1.548935 ms against 1.152127 (+34.44 %)
- warmup: samples below 3.1 GHz in the timing: 2 (N = 130: 1, N = 150: 1)
- rocprofv3: samples below 3.1 GHz in the timing: 2 (N = 130: 1, N = 140: 1)

## The idle waits: 33 of 80 runs started after a wait

- warmup/n060: 15 s
- warmup/n120: 15 s
- warmup/n150: 60 s
- quiet-run1/n020: 15 s
- quiet-run1/n040: 30 s
- quiet-run1/n050: 15 s
- quiet-run1/n070: 15 s
- quiet-run1/n110: 15 s
- quiet-run1/n120: 15 s
- quiet-run1/n150: 15 s
- quiet-run2/n010: 15 s
- quiet-run2/n050: 15 s
- quiet-run2/n060: 45 s
- quiet-run2/n070: 30 s
- quiet-run2/n080: 45 s
- quiet-run2/n110: 15 s
- quiet-run2/n130: 15 s
- quiet-run3/n010: 15 s
- quiet-run3/n030: 15 s
- quiet-run3/n040: 30 s
- quiet-run3/n060: 30 s
- quiet-run3/n080: 15 s
- quiet-run3/n100: 60 s
- quiet-run3/n120: 30 s
- rocprofv3/n001: 15 s
- rocprofv3/n010: 15 s
- rocprofv3/n030: 45 s
- rocprofv3/n050: 15 s
- rocprofv3/n080: 45 s
- rocprofv3/n090: 30 s
- rocprofv3/n100: 15 s
- rocprofv3/n110: 15 s
- rocprofv3/n130: 15 s
