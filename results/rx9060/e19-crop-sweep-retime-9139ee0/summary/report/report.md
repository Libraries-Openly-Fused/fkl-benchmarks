# E19 crop sweep, RX 9060: the timing summary (fkl_loop is in the raw CSVs only)

## The times: the median of the three quiet runs' means (min-max), ms

| N | fkl_batch whole_call | fkl_batch kernel_only | rpp whole_call | rpp kernel_only |
|--:|--:|--:|--:|--:|
| 1 | 0.0140 (0.0140-0.0146) | 0.0167 (0.0167-0.0167) | 0.0262 (0.0252-0.0280) | 0.0279 (0.0279-0.0279) |
| 10 | 0.0527 (0.0467-0.0554) | 0.0552 (0.0453-0.0585) | 0.0817 (0.0812-0.0822) | 0.0772 (0.0754-0.0795) |
| 20 | 0.0888 (0.0854-0.0888) | 0.0783 (0.0779-0.0783) | 0.1325 (0.1292-0.1329) | 0.1348 (0.1347-0.1348) |
| 30 | 0.1235 (0.1232-0.1238) | 0.1124 (0.1123-0.1124) | 0.1851 (0.1815-0.1853) | 0.1859 (0.1804-0.1860) |
| 40 | 0.1603 (0.1568-0.1623) | 0.1456 (0.1456-0.1456) | 0.2629 (0.2627-0.2634) | 0.2579 (0.2578-0.2580) |
| 50 | 0.1956 (0.1949-0.1960) | 0.1788 (0.1788-0.1788) | 0.3582 (0.3555-0.3589) | 0.3532 (0.3497-0.3535) |
| 60 | 0.2341 (0.2337-0.2351) | 0.2155 (0.2154-0.2163) | 0.4266 (0.4260-0.4269) | 0.4210 (0.4208-0.4212) |
| 70 | 0.2763 (0.2763-0.2819) | 0.2564 (0.2552-0.2616) | 0.4984 (0.4980-0.5028) | 0.4960 (0.4948-0.4962) |
| 80 | 0.3211 (0.3194-0.3232) | 0.2951 (0.2945-0.2954) | 0.5766 (0.5760-0.5767) | 0.5727 (0.5726-0.5730) |
| 90 | 0.3607 (0.3580-0.3609) | 0.3296 (0.3283-0.3303) | 0.6721 (0.6613-0.6745) | 0.6666 (0.6546-0.6677) |
| 100 | 0.3940 (0.3928-0.3956) | 0.3637 (0.3637-0.3639) | 0.7584 (0.7579-0.7592) | 0.7503 (0.7499-0.7506) |
| 110 | 0.4298 (0.4277-0.4313) | 0.3966 (0.3964-0.3966) | 0.8469 (0.8466-0.8478) | 0.8388 (0.8385-0.8390) |
| 120 | 0.4692 (0.4656-0.4702) | 0.4315 (0.4306-0.4316) | 0.9357 (0.9356-0.9358) | 0.9280 (0.9279-0.9285) |
| 130 | 0.5054 (0.5028-0.5071) | 0.4633 (0.4629-0.4634) | 1.0114 (1.0114-1.0132) | 1.0056 (1.0050-1.0064) |
| 140 | 0.5378 (0.5343-0.5383) | 0.4954 (0.4952-0.4967) | 1.0870 (1.0863-1.0877) | 1.0809 (1.0803-1.0810) |
| 150 | 0.5749 (0.5712-0.5752) | 0.5284 (0.5266-0.5297) | 1.1583 (1.1384-1.1599) | 1.1524 (1.1328-1.1540) |

The largest spread of the three runs' means: 24.0 % (fkl_batch, kernel_only, N = 10).

## rpp / fkl_batch: the median of the three per-run ratios (min-max)

| N | whole_call | kernel_only |
|--:|--:|--:|
| 1 | 1.87 (1.73-2.00) | 1.67 (1.67-1.67) |
| 10 | 1.56 (1.47-1.74) | 1.44 (1.29-1.71) |
| 20 | 1.50 (1.46-1.55) | 1.72 (1.72-1.73) |
| 30 | 1.50 (1.47-1.50) | 1.65 (1.61-1.65) |
| 40 | 1.64 (1.62-1.68) | 1.77 (1.77-1.77) |
| 50 | 1.83 (1.81-1.84) | 1.97 (1.96-1.98) |
| 60 | 1.82 (1.82-1.83) | 1.95 (1.95-1.95) |
| 70 | 1.80 (1.78-1.80) | 1.93 (1.90-1.94) |
| 80 | 1.80 (1.78-1.81) | 1.94 (1.94-1.95) |
| 90 | 1.87 (1.83-1.88) | 2.02 (1.99-2.02) |
| 100 | 1.93 (1.92-1.93) | 2.06 (2.06-2.06) |
| 110 | 1.97 (1.96-1.98) | 2.11 (2.11-2.12) |
| 120 | 1.99 (1.99-2.01) | 2.15 (2.15-2.15) |
| 130 | 2.00 (2.00-2.01) | 2.17 (2.17-2.17) |
| 140 | 2.02 (2.02-2.03) | 2.18 (2.18-2.18) |
| 150 | 2.01 (1.99-2.02) | 2.18 (2.15-2.18) |

## GPU- or host-bound: kernel_only against whole_call of the medians (GPU-bound below 3 %)

| N | fkl_batch | rpp |
|--:|--:|--:|
| 1 | +19.33 % (host) | +6.59 % (host) |
| 10 | +4.75 % (host) | -5.50 % (host) |
| 20 | -11.84 % (host) | +1.68 % (GPU) |
| 30 | -9.02 % (host) | +0.44 % (GPU) |
| 40 | -9.17 % (host) | -1.89 % (GPU) |
| 50 | -8.59 % (host) | -1.40 % (GPU) |
| 60 | -7.92 % (host) | -1.31 % (GPU) |
| 70 | -7.20 % (host) | -0.48 % (GPU) |
| 80 | -8.07 % (host) | -0.67 % (GPU) |
| 90 | -8.62 % (host) | -0.82 % (GPU) |
| 100 | -7.68 % (host) | -1.06 % (GPU) |
| 110 | -7.73 % (host) | -0.96 % (GPU) |
| 120 | -8.04 % (host) | -0.81 % (GPU) |
| 130 | -8.34 % (host) | -0.57 % (GPU) |
| 140 | -7.89 % (host) | -0.55 % (GPU) |
| 150 | -8.09 % (host) | -0.51 % (GPU) |

## The clock, power and temperature in the quiet runs' timing (hwmon every 100 ms)

| N | samples | sclk min / median / max (MHz) | below 3.1 GHz | median power (W) | max edge / junction / memory (°C) | sclk after the 2 s warm-up (MHz) |
|--:|--:|---|--:|--:|---|---|
| 1 | 30 | 3469 / 3477/3482/3478 / 3482 | 0 | 38/38/38 | 50 / 52 / 46 | 3476/3477/3477 |
| 10 | 33 | 3387 / 3469/3477/3476 / 3482 | 0 | 47/40/45 | 51 / 54 / 48 | 3474/3481/3482 |
| 20 | 33 | 3283 / 3449/3476/3476 / 3485 | 0 | 47/48/47 | 51 / 54 / 48 | 3385/3478/3478 |
| 30 | 33 | 2903 / 3470/3469/3467 / 3476 | 1 | 50/50/50 | 51 / 54 / 48 | 3478/3477/3477 |
| 40 | 34 | 3187 / 3463/3463/3465 / 3472 | 0 | 52/52/53 | 51 / 57 / 50 | 3482/3477/3472 |
| 50 | 34 | 3361 / 3466/3463/3447 / 3477 | 0 | 54/52/55 | 51 / 60 / 50 | 3477/3483/3478 |
| 60 | 35 | 3329 / 3443/3452/3438 / 3476 | 0 | 55/54/59 | 52 / 60 / 50 | 3478/3477/3476 |
| 70 | 36 | 3054 / 3446/3448/3452 / 3475 | 2 | 54/56/60 | 52 / 58 / 52 | 3475/3481/3472 |
| 80 | 37 | 3009 / 3442/3457/3457 / 3475 | 1 | 62/62/55 | 51 / 58 / 50 | 3476/3477/3477 |
| 90 | 38 | 3209 / 3440/3451/3442 / 3475 | 0 | 58/62/62 | 52 / 60 / 52 | 3476/3477/3476 |
| 100 | 39 | 3055 / 3446/3424/3442 / 3472 | 1 | 60/66/64 | 52 / 63 / 50 | 3478/3477/3477 |
| 110 | 40 | 3082 / 3444/3442/3431 / 3472 | 1 | 59/58/64 | 52 / 63 / 52 | 3477/3477/3477 |
| 120 | 40 | 3153 / 3436/3437/3438 / 3472 | 0 | 60/56/64 | 51 / 61 / 52 | 3476/3477/3477 |
| 130 | 42 | 3144 / 3438/3424/3430 / 3471 | 0 | 53/68/66 | 52 / 62 / 52 | 3482/3477/3477 |
| 140 | 42 | 3027 / 3424/3416/3434 / 3470 | 1 | 71/68/68 | 51 / 63 / 52 | 3481/3482/3476 |
| 150 | 42 | 3130 / 3428/3428/3430 / 3470 | 0 | 62/70/69 | 51 / 62 / 52 | 3477/3472/3477 |

## sclk at the interval boundaries (before-after, min-max over the three quiet runs, MHz)

| N | fkl_batch whole_call | fkl_batch kernel_only | rpp whole_call | rpp kernel_only |
|--:|---|---|---|---|
| 1 | 3476-3481 / 3433-3438 | 3433-3438 / 3475-3481 | 3475-3481 / 3478-3479 | 3478-3479 / 3477-3482 |
| 10 | 3466-3477 / 3318-3363 | 3318-3363 / 3474-3482 | 3474-3482 / 3380-3431 | 3380-3431 / 3471-3477 |
| 20 | 3425-3466 / 3229-3259 | 3229-3259 / 3470-3478 | 3470-3478 / 3385-3425 | 3385-3425 / 3476-3477 |
| 30 | 3458-3459 / 3180-3188 | 3180-3188 / 3469-3471 | 3469-3471 / 3379-3397 | 3379-3397 / 3471-3476 |
| 40 | 3446-3448 / 3099-3140 | 3099-3140 / 3469-3472 | 3469-3472 / 3407-3420 | 3407-3420 / 3471-3472 |
| 50 | 3432-3450 / 2966-3102 | 2966-3102 / 3470-3473 | 3470-3473 / 3414-3425 | 3414-3425 / 3475-3477 |
| 60 | 3466-3470 / 2984-3083 | 2984-3083 / 3464-3470 | 3464-3470 / 3411-3423 | 3411-3423 / 3470-3476 |
| 70 | 3431-3437 / 2992-3073 | 2992-3073 / 3463-3467 | 3463-3467 / 3411-3434 | 3411-3434 / 3470-3475 |
| 80 | 3430-3436 / 3009-3049 | 3009-3049 / 3457-3466 | 3457-3466 / 3419-3426 | 3419-3426 / 3469-3475 |
| 90 | 3420-3442 / 3003-3035 | 3003-3035 / 3455-3466 | 3455-3466 / 3420-3429 | 3420-3429 / 3468-3475 |
| 100 | 3413-3424 / 3020-3077 | 3020-3077 / 3452-3463 | 3452-3463 / 3423-3428 | 3423-3428 / 3469-3473 |
| 110 | 3406-3418 / 3031-3063 | 3031-3063 / 3445-3454 | 3445-3454 / 3414-3420 | 3414-3420 / 3464-3472 |
| 120 | 3408-3472 / 2980-3023 | 2980-3023 / 3413-3452 | 3413-3452 / 3418-3425 | 3418-3425 / 3463-3471 |
| 130 | 3388-3394 / 3000-3016 | 3000-3016 / 3438-3453 | 3438-3453 / 3416-3436 | 3416-3436 / 3462-3471 |
| 140 | 3399-3473 / 3026-3043 | 3026-3043 / 3430-3441 | 3430-3441 / 3423-3435 | 3423-3435 / 3463-3465 |
| 150 | 3392-3430 / 3008-3034 | 3008-3034 / 3430-3441 | 3430-3441 / 3430-3437 | 3430-3437 / 3462-3468 |

## The N = 30 repeat against results/rx9060/e19-batched-box/

| row, interval | old (ms) | new (ms) | change | spread old / new | exceeds the larger spread? | > 3 %? |
|---|--:|--:|--:|--:|---|---|
| fkl_batch whole_call | 0.1136 | 0.1235 | +8.7 % | 0.8 / 0.5 % | yes | FLAG |
| fkl_batch kernel_only | 0.1029 | 0.1124 | +9.2 % | 0.7 / 0.1 % | yes | FLAG |
| rpp whole_call | 0.1887 | 0.1851 | -1.9 % | 0.4 / 2.1 % | no | no |
| rpp kernel_only | 0.2010 | 0.1859 | -7.5 % | 0.2 / 3.0 % | yes | FLAG |

## The unused runs (warm-up, rocprofv3) against the quiet medians: 46 of 128 values above 3 %

- warmup: change -2.1 to +2.1 %; above 3 %: 0 of 64
- rocprofv3: change -0.3 to +62.8 %; above 3 %: 46 of 64
  - FLAG rocprofv3 N = 1 fkl_batch whole_call: 0.020733 ms against 0.014013 (+47.95 %)
  - FLAG rocprofv3 N = 1 fkl_batch kernel_only: 0.024585 ms against 0.016721 (+47.03 %)
  - FLAG rocprofv3 N = 1 rpp whole_call: 0.041316 ms against 0.026160 (+57.94 %)
  - FLAG rocprofv3 N = 1 rpp kernel_only: 0.045404 ms against 0.027883 (+62.84 %)
  - FLAG rocprofv3 N = 10 fkl_batch whole_call: 0.062215 ms against 0.052662 (+18.14 %)
  - FLAG rocprofv3 N = 10 fkl_batch kernel_only: 0.061906 ms against 0.055163 (+12.22 %)
  - FLAG rocprofv3 N = 10 rpp whole_call: 0.121824 ms against 0.081740 (+49.04 %)
  - FLAG rocprofv3 N = 10 rpp kernel_only: 0.123517 ms against 0.077242 (+59.91 %)
  - FLAG rocprofv3 N = 20 fkl_batch whole_call: 0.093110 ms against 0.088763 (+4.90 %)
  - FLAG rocprofv3 N = 20 fkl_batch kernel_only: 0.083632 ms against 0.078252 (+6.88 %)
  - FLAG rocprofv3 N = 20 rpp whole_call: 0.183385 ms against 0.132539 (+38.36 %)
  - FLAG rocprofv3 N = 20 rpp kernel_only: 0.198080 ms against 0.134764 (+46.98 %)
  - FLAG rocprofv3 N = 30 fkl_batch whole_call: 0.130299 ms against 0.123508 (+5.50 %)
  - FLAG rocprofv3 N = 30 fkl_batch kernel_only: 0.119181 ms against 0.112362 (+6.07 %)
  - FLAG rocprofv3 N = 30 rpp whole_call: 0.271481 ms against 0.185125 (+46.65 %)
  - FLAG rocprofv3 N = 30 rpp kernel_only: 0.275671 ms against 0.185931 (+48.27 %)
  - FLAG rocprofv3 N = 40 fkl_batch whole_call: 0.166126 ms against 0.160324 (+3.62 %)
  - FLAG rocprofv3 N = 40 fkl_batch kernel_only: 0.152520 ms against 0.145624 (+4.74 %)
  - FLAG rocprofv3 N = 40 rpp whole_call: 0.379078 ms against 0.262866 (+44.21 %)
  - FLAG rocprofv3 N = 40 rpp kernel_only: 0.353758 ms against 0.257891 (+37.17 %)
  - FLAG rocprofv3 N = 50 fkl_batch kernel_only: 0.186862 ms against 0.178801 (+4.51 %)
  - FLAG rocprofv3 N = 50 rpp whole_call: 0.502524 ms against 0.358182 (+40.30 %)
  - FLAG rocprofv3 N = 50 rpp kernel_only: 0.493334 ms against 0.353151 (+39.69 %)
  - FLAG rocprofv3 N = 60 fkl_batch kernel_only: 0.224638 ms against 0.215550 (+4.22 %)
  - FLAG rocprofv3 N = 60 rpp whole_call: 0.596189 ms against 0.426645 (+39.74 %)
  - FLAG rocprofv3 N = 60 rpp kernel_only: 0.590142 ms against 0.421044 (+40.16 %)
  - FLAG rocprofv3 N = 70 rpp whole_call: 0.694237 ms against 0.498437 (+39.28 %)
  - FLAG rocprofv3 N = 70 rpp kernel_only: 0.685640 ms against 0.496031 (+38.23 %)
  - FLAG rocprofv3 N = 80 rpp whole_call: 0.756489 ms against 0.576556 (+31.21 %)
  - FLAG rocprofv3 N = 80 rpp kernel_only: 0.744823 ms against 0.572679 (+30.06 %)
  - FLAG rocprofv3 N = 90 rpp whole_call: 0.928660 ms against 0.672091 (+38.17 %)
  - FLAG rocprofv3 N = 90 rpp kernel_only: 0.914526 ms against 0.666581 (+37.20 %)
  - FLAG rocprofv3 N = 100 rpp whole_call: 1.034665 ms against 0.758415 (+36.42 %)
  - FLAG rocprofv3 N = 100 rpp kernel_only: 1.021970 ms against 0.750346 (+36.20 %)
  - FLAG rocprofv3 N = 110 rpp whole_call: 1.144975 ms against 0.846866 (+35.20 %)
  - FLAG rocprofv3 N = 110 rpp kernel_only: 1.134840 ms against 0.838757 (+35.30 %)
  - FLAG rocprofv3 N = 120 rpp whole_call: 1.260729 ms against 0.935662 (+34.74 %)
  - FLAG rocprofv3 N = 120 rpp kernel_only: 1.248835 ms against 0.928042 (+34.57 %)
  - FLAG rocprofv3 N = 130 fkl_batch kernel_only: 0.477715 ms against 0.463257 (+3.12 %)
  - FLAG rocprofv3 N = 130 rpp whole_call: 1.385206 ms against 1.011410 (+36.96 %)
  - FLAG rocprofv3 N = 130 rpp kernel_only: 1.353320 ms against 1.005602 (+34.58 %)
  - FLAG rocprofv3 N = 140 rpp whole_call: 1.434974 ms against 1.086968 (+32.02 %)
  - FLAG rocprofv3 N = 140 rpp kernel_only: 1.426214 ms against 1.080945 (+31.94 %)
  - FLAG rocprofv3 N = 150 fkl_batch kernel_only: 0.544826 ms against 0.528410 (+3.11 %)
  - FLAG rocprofv3 N = 150 rpp whole_call: 1.617158 ms against 1.158306 (+39.61 %)
  - FLAG rocprofv3 N = 150 rpp kernel_only: 1.552188 ms against 1.152382 (+34.69 %)
- warmup: samples below 3.1 GHz in the timing: 4 (N = 70: 1, N = 80: 1, N = 90: 1, N = 120: 1)
- rocprofv3: samples below 3.1 GHz in the timing: 7 (N = 120: 2, N = 130: 2, N = 140: 2, N = 150: 1)

## The idle waits: 51 of 80 runs started after a wait

- warmup/n001: 30 s
- warmup/n010: 15 s
- warmup/n040: 45 s
- warmup/n060: 30 s
- warmup/n070: 30 s
- warmup/n080: 15 s
- warmup/n100: 30 s
- warmup/n110: 15 s
- warmup/n120: 30 s
- warmup/n130: 30 s
- warmup/n150: 30 s
- quiet-run1/n020: 15 s
- quiet-run1/n030: 45 s
- quiet-run1/n050: 15 s
- quiet-run1/n060: 30 s
- quiet-run1/n080: 30 s
- quiet-run1/n090: 15 s
- quiet-run1/n100: 30 s
- quiet-run1/n110: 15 s
- quiet-run1/n120: 15 s
- quiet-run1/n130: 15 s
- quiet-run1/n140: 30 s
- quiet-run1/n150: 15 s
- quiet-run2/n001: 30 s
- quiet-run2/n010: 15 s
- quiet-run2/n040: 15 s
- quiet-run2/n050: 30 s
- quiet-run2/n070: 45 s
- quiet-run2/n090: 15 s
- quiet-run2/n120: 15 s
- quiet-run2/n140: 60 s
- quiet-run2/n150: 15 s
- quiet-run3/n030: 15 s
- quiet-run3/n040: 15 s
- quiet-run3/n080: 15 s
- quiet-run3/n100: 15 s
- quiet-run3/n110: 30 s
- quiet-run3/n120: 45 s
- quiet-run3/n140: 15 s
- quiet-run3/n150: 30 s
- rocprofv3/n001: 15 s
- rocprofv3/n020: 30 s
- rocprofv3/n040: 15 s
- rocprofv3/n050: 30 s
- rocprofv3/n060: 15 s
- rocprofv3/n070: 15 s
- rocprofv3/n080: 30 s
- rocprofv3/n090: 15 s
- rocprofv3/n110: 30 s
- rocprofv3/n120: 15 s
- rocprofv3/n140: 30 s
