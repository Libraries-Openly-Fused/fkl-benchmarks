# E19 crop sweep, RX 9060: the timing summary (fkl_loop is in the raw CSVs only)

## The times: the median of the three quiet runs' means (min-max), ms

| N | fkl_batch whole_call | fkl_batch kernel_only | rpp whole_call | rpp kernel_only |
|--:|--:|--:|--:|--:|
| 1 | 0.0137 (0.0136-0.0137) | 0.0163 (0.0163-0.0163) | 0.0260 (0.0251-0.0264) | 0.0278 (0.0277-0.0279) |
| 10 | 0.0524 (0.0522-0.0549) | 0.0524 (0.0477-0.0525) | 0.0836 (0.0821-0.0839) | 0.0792 (0.0754-0.0810) |
| 20 | 0.0806 (0.0785-0.0809) | 0.0715 (0.0713-0.0715) | 0.1322 (0.1308-0.1328) | 0.1349 (0.1347-0.1349) |
| 30 | 0.1107 (0.1095-0.1119) | 0.1007 (0.1007-0.1016) | 0.1798 (0.1788-0.1843) | 0.1811 (0.1800-0.1852) |
| 40 | 0.1435 (0.1432-0.1462) | 0.1314 (0.1314-0.1314) | 0.2587 (0.2586-0.2591) | 0.2536 (0.2536-0.2541) |
| 50 | 0.1761 (0.1731-0.1819) | 0.1612 (0.1611-0.1612) | 0.3560 (0.3552-0.3583) | 0.3510 (0.3499-0.3524) |
| 60 | 0.2132 (0.2120-0.2134) | 0.1949 (0.1938-0.1958) | 0.4263 (0.4257-0.4273) | 0.4207 (0.4199-0.4213) |
| 70 | 0.2523 (0.2519-0.2533) | 0.2330 (0.2321-0.2387) | 0.4976 (0.4968-0.5028) | 0.4941 (0.4936-0.4947) |
| 80 | 0.2916 (0.2911-0.2931) | 0.2698 (0.2696-0.2698) | 0.5806 (0.5801-0.5813) | 0.5771 (0.5765-0.5775) |
| 90 | 0.3249 (0.3229-0.3299) | 0.3015 (0.3005-0.3015) | 0.6744 (0.6732-0.6753) | 0.6679 (0.6667-0.6686) |
| 100 | 0.3592 (0.3587-0.3601) | 0.3309 (0.3308-0.3315) | 0.7575 (0.7566-0.7579) | 0.7493 (0.7490-0.7500) |
| 110 | 0.3904 (0.3899-0.3926) | 0.3616 (0.3614-0.3623) | 0.8455 (0.8447-0.8457) | 0.8379 (0.8373-0.8385) |
| 120 | 0.4269 (0.4247-0.4269) | 0.3927 (0.3924-0.3929) | 0.9345 (0.9337-0.9348) | 0.9271 (0.9263-0.9282) |
| 130 | 0.4631 (0.4603-0.4648) | 0.4205 (0.4191-0.4214) | 1.0102 (0.9934-1.0104) | 1.0040 (1.0003-1.0049) |
| 140 | 0.4879 (0.4874-0.4879) | 0.4494 (0.4484-0.4506) | 1.0850 (1.0661-1.0867) | 1.0800 (1.0613-1.0803) |
| 150 | 0.5216 (0.5200-0.5249) | 0.4799 (0.4797-0.4805) | 1.1576 (1.1574-1.1585) | 1.1521 (1.1518-1.1523) |

The largest spread of the three runs' means: 9.1 % (fkl_batch, kernel_only, N = 10).

## rpp / fkl_batch: the median of the three per-run ratios (min-max)

| N | whole_call | kernel_only |
|--:|--:|--:|
| 1 | 1.90 (1.83-1.95) | 1.71 (1.70-1.71) |
| 10 | 1.57 (1.53-1.60) | 1.55 (1.44-1.66) |
| 20 | 1.63 (1.62-1.69) | 1.89 (1.88-1.89) |
| 30 | 1.63 (1.62-1.65) | 1.80 (1.79-1.82) |
| 40 | 1.80 (1.77-1.81) | 1.93 (1.93-1.93) |
| 50 | 2.02 (1.97-2.06) | 2.18 (2.17-2.19) |
| 60 | 2.00 (2.00-2.01) | 2.15 (2.15-2.17) |
| 70 | 1.97 (1.96-2.00) | 2.12 (2.07-2.13) |
| 80 | 1.99 (1.98-1.99) | 2.14 (2.14-2.14) |
| 90 | 2.07 (2.04-2.09) | 2.22 (2.22-2.22) |
| 100 | 2.11 (2.10-2.11) | 2.26 (2.26-2.27) |
| 110 | 2.16 (2.15-2.17) | 2.32 (2.31-2.32) |
| 120 | 2.19 (2.19-2.20) | 2.36 (2.36-2.36) |
| 130 | 2.17 (2.16-2.18) | 2.39 (2.38-2.39) |
| 140 | 2.22 (2.19-2.23) | 2.40 (2.37-2.40) |
| 150 | 2.22 (2.21-2.23) | 2.40 (2.40-2.40) |

## GPU- or host-bound: kernel_only against whole_call of the medians (GPU-bound below 3 %)

| N | fkl_batch | rpp |
|--:|--:|--:|
| 1 | +19.35 % (host) | +6.91 % (host) |
| 10 | -0.01 % (GPU) | -5.36 % (host) |
| 20 | -11.37 % (host) | +2.04 % (GPU) |
| 30 | -8.96 % (host) | +0.75 % (GPU) |
| 40 | -8.43 % (host) | -1.95 % (GPU) |
| 50 | -8.48 % (host) | -1.39 % (GPU) |
| 60 | -8.61 % (host) | -1.31 % (GPU) |
| 70 | -7.67 % (host) | -0.71 % (GPU) |
| 80 | -7.50 % (host) | -0.60 % (GPU) |
| 90 | -7.20 % (host) | -0.97 % (GPU) |
| 100 | -7.89 % (host) | -1.07 % (GPU) |
| 110 | -7.38 % (host) | -0.89 % (GPU) |
| 120 | -8.02 % (host) | -0.79 % (GPU) |
| 130 | -9.19 % (host) | -0.62 % (GPU) |
| 140 | -7.89 % (host) | -0.46 % (GPU) |
| 150 | -7.99 % (host) | -0.47 % (GPU) |

## The clock, power and temperature in the quiet runs' timing (hwmon every 100 ms)

| N | samples | sclk min / median / max (MHz) | below 3.1 GHz | median power (W) | max edge / junction / memory (°C) | sclk after the 2 s warm-up (MHz) |
|--:|--:|---|--:|--:|---|---|
| 1 | 31 | 3471 / 3480/3478/3481 / 3481 | 0 | 38/38/38 | 50 / 53 / 46 | 3480/3481/3481 |
| 10 | 33 | 3299 / 3480/3476/3480 / 3482 | 0 | 44/45/45 | 50 / 53 / 48 | 3481/3482/3481 |
| 20 | 33 | 3259 / 3474/3476/3473 / 3481 | 0 | 48/48/47 | 51 / 54 / 48 | 3481/3481/3476 |
| 30 | 34 | 3097 / 3478/3456/3461 / 3480 | 1 | 49/50/49 | 51 / 60 / 50 | 3477/3477/3480 |
| 40 | 36 | 3114 / 3470/3470/3474 / 3479 | 0 | 52/53/53 | 52 / 57 / 50 | 3475/3476/3480 |
| 50 | 35 | 3403 / 3443/3459/3468 / 3474 | 0 | 53/54/52 | 53 / 58 / 52 | 3476/3482/3476 |
| 60 | 36 | 3355 / 3464/3468/3464 / 3474 | 0 | 55/54/56 | 52 / 56 / 52 | 3476/3481/3478 |
| 70 | 37 | 3227 / 3464/3464/3439 / 3474 | 0 | 58/54/59 | 52 / 61 / 50 | 3481/3476/3480 |
| 80 | 38 | 3187 / 3442/3455/3453 / 3474 | 0 | 60/57/57 | 52 / 63 / 52 | 3480/3480/3480 |
| 90 | 39 | 3044 / 3458/3449/3427 / 3478 | 1 | 61/52/56 | 52 / 62 / 52 | 3481/3480/3480 |
| 100 | 39 | 3047 / 3459/3456/3432 / 3477 | 1 | 62/62/65 | 52 / 65 / 52 | 3481/3477/3469 |
| 110 | 40 | 3073 / 3445/3427/3434 / 3472 | 1 | 64/68/64 | 52 / 64 / 52 | 3486/3481/3480 |
| 120 | 39 | 3098 / 3439/3445/3447 / 3476 | 1 | 52/65/66 | 52 / 61 / 52 | 3485/3475/3480 |
| 130 | 41 | 3012 / 3439/3433/3433 / 3474 | 1 | 64/61/65 | 51 / 62 / 50 | 3486/3481/3481 |
| 140 | 42 | 3001 / 3438/3424/3434 / 3470 | 1 | 66/68/57 | 52 / 63 / 52 | 3480/3478/3481 |
| 150 | 43 | 3040 / 3423/3427/3430 / 3469 | 2 | 67/55/70 | 51 / 64 / 52 | 3481/3476/3480 |

## sclk at the interval boundaries (before-after, min-max over the three quiet runs, MHz)

| N | fkl_batch whole_call | fkl_batch kernel_only | rpp whole_call | rpp kernel_only |
|--:|---|---|---|---|
| 1 | 3476-3481 / 3431-3453 | 3431-3453 / 3477-3481 | 3477-3481 / 3476-3480 | 3476-3480 / 3481-3481 |
| 10 | 3476-3477 / 3344-3362 | 3344-3362 / 3481-3482 | 3481-3482 / 3410-3431 | 3410-3431 / 3477-3481 |
| 20 | 3463-3470 / 3236-3259 | 3236-3259 / 3474-3480 | 3474-3480 / 3383-3428 | 3383-3428 / 3474-3476 |
| 30 | 3461-3481 / 2969-3231 | 2969-3231 / 3471-3480 | 3471-3480 / 3395-3413 | 3395-3413 / 3475-3479 |
| 40 | 3446-3453 / 3099-3114 | 3099-3114 / 3471-3477 | 3471-3477 / 3410-3412 | 3410-3412 / 3474-3478 |
| 50 | 3444-3448 / 3075-3112 | 3075-3112 / 3468-3472 | 3468-3472 / 3420-3428 | 3420-3428 / 3469-3474 |
| 60 | 3441-3448 / 3039-3083 | 3039-3083 / 3469-3473 | 3469-3473 / 3413-3424 | 3413-3424 / 3473-3477 |
| 70 | 3437-3440 / 2938-3049 | 2938-3049 / 3463-3469 | 3463-3478 / 3416-3429 | 3416-3429 / 3471-3475 |
| 80 | 3424-3449 / 2956-3051 | 2956-3051 / 3464-3468 | 3464-3468 / 3423-3432 | 3423-3432 / 3469-3473 |
| 90 | 3421-3439 / 3008-3075 | 3008-3075 / 3460-3480 | 3460-3480 / 3431-3439 | 3431-3439 / 3469-3477 |
| 100 | 3415-3424 / 3019-3035 | 3019-3035 / 3457-3464 | 3457-3464 / 3430-3433 | 3430-3433 / 3467-3477 |
| 110 | 3413-3471 / 3022-3035 | 3022-3035 / 3455-3456 | 3455-3456 / 3419-3426 | 3419-3426 / 3470-3472 |
| 120 | 3361-3477 / 3001-3036 | 3001-3036 / 3441-3450 | 3441-3450 / 3422-3432 | 3422-3432 / 3470-3474 |
| 130 | 3399-3405 / 2957-3020 | 2957-3020 / 3440-3453 | 3440-3453 / 3438-3442 | 3438-3442 / 3470-3473 |
| 140 | 3397-3401 / 3012-3037 | 3012-3037 / 3426-3451 | 3426-3451 / 3428-3445 | 3428-3445 / 3469-3471 |
| 150 | 3388-3393 / 2997-3044 | 2997-3044 / 3436-3440 | 3436-3440 / 3433-3435 | 3433-3435 / 3468-3481 |

## The N = 30 repeat against results/rx9060/e19-batched-box/

| row, interval | old (ms) | new (ms) | change | spread old / new | exceeds the larger spread? | > 3 %? |
|---|--:|--:|--:|--:|---|---|
| fkl_batch whole_call | 0.1136 | 0.1107 | -2.6 % | 0.8 / 2.2 % | yes | no |
| fkl_batch kernel_only | 0.1029 | 0.1007 | -2.1 % | 0.7 / 0.9 % | yes | no |
| rpp whole_call | 0.1887 | 0.1798 | -4.8 % | 0.4 / 3.0 % | yes | FLAG |
| rpp kernel_only | 0.2010 | 0.1811 | -9.9 % | 0.2 / 2.9 % | yes | FLAG |

## The unused runs (warm-up, rocprofv3) against the quiet medians: 55 of 128 values above 3 %

- warmup: change -6.4 to +3.7 %; above 3 %: 6 of 64
- rocprofv3: change -0.1 to +66.1 %; above 3 %: 49 of 64
  - FLAG warmup N = 1 fkl_batch whole_call: 0.014146 ms against 0.013661 (+3.55 %)
  - FLAG warmup N = 1 rpp whole_call: 0.024339 ms against 0.025995 (-6.37 %)
  - FLAG warmup N = 1 rpp kernel_only: 0.028820 ms against 0.027791 (+3.70 %)
  - FLAG warmup N = 10 fkl_batch whole_call: 0.050074 ms against 0.052407 (-4.45 %)
  - FLAG warmup N = 10 fkl_batch kernel_only: 0.050816 ms against 0.052403 (-3.03 %)
  - FLAG warmup N = 20 fkl_batch whole_call: 0.077330 ms against 0.080622 (-4.08 %)
  - FLAG rocprofv3 N = 1 fkl_batch whole_call: 0.021073 ms against 0.013661 (+54.27 %)
  - FLAG rocprofv3 N = 1 fkl_batch kernel_only: 0.024196 ms against 0.016304 (+48.41 %)
  - FLAG rocprofv3 N = 1 rpp whole_call: 0.041442 ms against 0.025995 (+59.43 %)
  - FLAG rocprofv3 N = 1 rpp kernel_only: 0.045400 ms against 0.027791 (+63.36 %)
  - FLAG rocprofv3 N = 10 fkl_batch whole_call: 0.057676 ms against 0.052407 (+10.05 %)
  - FLAG rocprofv3 N = 10 fkl_batch kernel_only: 0.059690 ms against 0.052403 (+13.91 %)
  - FLAG rocprofv3 N = 10 rpp whole_call: 0.121975 ms against 0.083639 (+45.84 %)
  - FLAG rocprofv3 N = 10 rpp kernel_only: 0.115892 ms against 0.079155 (+46.41 %)
  - FLAG rocprofv3 N = 20 fkl_batch whole_call: 0.088052 ms against 0.080622 (+9.22 %)
  - FLAG rocprofv3 N = 20 fkl_batch kernel_only: 0.078513 ms against 0.071453 (+9.88 %)
  - FLAG rocprofv3 N = 20 rpp whole_call: 0.207693 ms against 0.132183 (+57.13 %)
  - FLAG rocprofv3 N = 20 rpp kernel_only: 0.224064 ms against 0.134880 (+66.12 %)
  - FLAG rocprofv3 N = 30 fkl_batch whole_call: 0.118416 ms against 0.110651 (+7.02 %)
  - FLAG rocprofv3 N = 30 fkl_batch kernel_only: 0.108356 ms against 0.100739 (+7.56 %)
  - FLAG rocprofv3 N = 30 rpp whole_call: 0.275251 ms against 0.179778 (+53.11 %)
  - FLAG rocprofv3 N = 30 rpp kernel_only: 0.274791 ms against 0.181124 (+51.71 %)
  - FLAG rocprofv3 N = 40 fkl_batch whole_call: 0.150450 ms against 0.143519 (+4.83 %)
  - FLAG rocprofv3 N = 40 fkl_batch kernel_only: 0.138244 ms against 0.131425 (+5.19 %)
  - FLAG rocprofv3 N = 40 rpp whole_call: 0.374991 ms against 0.258657 (+44.98 %)
  - FLAG rocprofv3 N = 40 rpp kernel_only: 0.364973 ms against 0.253611 (+43.91 %)
  - FLAG rocprofv3 N = 50 fkl_batch whole_call: 0.182529 ms against 0.176131 (+3.63 %)
  - FLAG rocprofv3 N = 50 fkl_batch kernel_only: 0.171650 ms against 0.161189 (+6.49 %)
  - FLAG rocprofv3 N = 50 rpp whole_call: 0.499004 ms against 0.355998 (+40.17 %)
  - FLAG rocprofv3 N = 50 rpp kernel_only: 0.491969 ms against 0.351033 (+40.15 %)
  - FLAG rocprofv3 N = 60 fkl_batch kernel_only: 0.201180 ms against 0.194851 (+3.25 %)
  - FLAG rocprofv3 N = 60 rpp whole_call: 0.595769 ms against 0.426280 (+39.76 %)
  - FLAG rocprofv3 N = 60 rpp kernel_only: 0.589242 ms against 0.420714 (+40.06 %)
  - FLAG rocprofv3 N = 70 fkl_batch kernel_only: 0.241456 ms against 0.232987 (+3.63 %)
  - FLAG rocprofv3 N = 70 rpp whole_call: 0.689582 ms against 0.497650 (+38.57 %)
  - FLAG rocprofv3 N = 70 rpp kernel_only: 0.684123 ms against 0.494102 (+38.46 %)
  - FLAG rocprofv3 N = 80 rpp whole_call: 0.804032 ms against 0.580572 (+38.49 %)
  - FLAG rocprofv3 N = 80 rpp kernel_only: 0.792237 ms against 0.577115 (+37.28 %)
  - FLAG rocprofv3 N = 90 rpp whole_call: 0.927680 ms against 0.674419 (+37.55 %)
  - FLAG rocprofv3 N = 90 rpp kernel_only: 0.912595 ms against 0.667866 (+36.64 %)
  - FLAG rocprofv3 N = 100 fkl_batch kernel_only: 0.341936 ms against 0.330850 (+3.35 %)
  - FLAG rocprofv3 N = 100 rpp whole_call: 1.032000 ms against 0.757452 (+36.25 %)
  - FLAG rocprofv3 N = 100 rpp kernel_only: 1.019462 ms against 0.749338 (+36.05 %)
  - FLAG rocprofv3 N = 110 fkl_batch kernel_only: 0.373003 ms against 0.361580 (+3.16 %)
  - FLAG rocprofv3 N = 110 rpp whole_call: 1.144380 ms against 0.845460 (+35.36 %)
  - FLAG rocprofv3 N = 110 rpp kernel_only: 1.088766 ms against 0.837894 (+29.94 %)
  - FLAG rocprofv3 N = 120 rpp whole_call: 1.192218 ms against 0.934470 (+27.58 %)
  - FLAG rocprofv3 N = 120 rpp kernel_only: 1.213740 ms against 0.927122 (+30.91 %)
  - FLAG rocprofv3 N = 130 fkl_batch kernel_only: 0.433404 ms against 0.420500 (+3.07 %)
  - FLAG rocprofv3 N = 130 rpp whole_call: 1.387962 ms against 1.010214 (+37.39 %)
  - FLAG rocprofv3 N = 130 rpp kernel_only: 1.348083 ms against 1.003964 (+34.28 %)
  - FLAG rocprofv3 N = 140 rpp whole_call: 1.497727 ms against 1.085047 (+38.03 %)
  - FLAG rocprofv3 N = 140 rpp kernel_only: 1.449870 ms against 1.080036 (+34.24 %)
  - FLAG rocprofv3 N = 150 rpp whole_call: 1.603319 ms against 1.157623 (+38.50 %)
  - FLAG rocprofv3 N = 150 rpp kernel_only: 1.549396 ms against 1.152147 (+34.48 %)
- warmup: samples below 3.1 GHz in the timing: 2 (N = 1: 1, N = 120: 1)
- rocprofv3: samples below 3.1 GHz in the timing: 8 (N = 80: 1, N = 90: 1, N = 100: 1, N = 110: 1, N = 130: 1, N = 140: 2, N = 150: 1)

## The idle waits: 37 of 80 runs started after a wait

- warmup/n010: 60 s
- warmup/n040: 15 s
- warmup/n090: 60 s
- warmup/n100: 15 s
- warmup/n130: 15 s
- quiet-run1/n001: 30 s
- quiet-run1/n020: 15 s
- quiet-run1/n070: 30 s
- quiet-run1/n090: 105 s
- quiet-run1/n100: 60 s
- quiet-run1/n120: 45 s
- quiet-run1/n130: 15 s
- quiet-run2/n010: 15 s
- quiet-run2/n060: 45 s
- quiet-run2/n080: 30 s
- quiet-run2/n090: 45 s
- quiet-run2/n100: 15 s
- quiet-run2/n110: 15 s
- quiet-run2/n130: 30 s
- quiet-run3/n001: 45 s
- quiet-run3/n030: 30 s
- quiet-run3/n070: 15 s
- quiet-run3/n120: 15 s
- quiet-run3/n130: 30 s
- quiet-run3/n140: 60 s
- rocprofv3/n001: 15 s
- rocprofv3/n030: 30 s
- rocprofv3/n040: 30 s
- rocprofv3/n050: 45 s
- rocprofv3/n070: 30 s
- rocprofv3/n090: 15 s
- rocprofv3/n100: 30 s
- rocprofv3/n110: 15 s
- rocprofv3/n120: 30 s
- rocprofv3/n130: 15 s
- rocprofv3/n140: 15 s
- rocprofv3/n150: 15 s
