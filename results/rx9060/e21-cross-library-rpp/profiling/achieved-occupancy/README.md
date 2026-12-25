# E21-OCC: achieved occupancy of the E21 kernels on the RX 9060

- **Asked for by:** Oscar. The task came through the coordinator (2026-12-22) and was measured on 2026-12-25.
- **Binary:** the official window's, fkl-benchmarks main `a1a8174`, sha256 `89e4ac6382bc6b02bb53a74f4983daaf4f72b59dea9daa1c0fe869035964d94d`.
- **Tools:** ROCm 10.1.0, rocprofv3 1.4.1.
- **No timing here is a result.** The printed times are unchanged.

## Finding

At the performance level `auto`, SQ_WAVE_CYCLES reads 0 on gfx1200. At STABLE_STD (sysfs `profile_standard`) it counts. AMD's rocprofv3 page (ROCm 10.1.0, "Setting GPU performance level for PMC profiling") says that on RDNA3 and RDNA4 `AUTO` gates the perfmon clock off in some hardware blocks and STABLE_STD turns it back on. It does not name the blocks.

achieved % = 100 x sum(SQ_WAVE_CYCLES) / sum(GRBM_GUI_ACTIVE) / 896, with 896 = 56 SIMDs x 16 waves.

**The factor is 1** (calibration 3). The factor 4 of the earlier waves-per-SIMD formula ("quad-cycles") is wrong here.

## Result (`occupancy.csv`, made by `occupancy_table.py`)

% of 16 waves per SIMD, one P0 call, three processes. GUI is the median GRBM_GUI_ACTIVE, summed over the dispatches.

| N | row | kernel | dispatches | run 1 | run 2 | run 3 | median | spread (points) | grid limit | GUI cycles |
|--:|---|---|--:|--:|--:|--:|--:|--:|--:|--:|
| 10 | fkl | `fk::launchDPP_Kernel<TransformDPP<…>>` | 1 | 67.499 | 65.980 | 65.858 | 65.980 | 1.642 | 100.000 | 98,748 |
| 10 | fkl_half_pixel | `fk::launchDPP_Kernel<TransformDPP<…>>` | 1 | 66.532 | 65.197 | 66.144 | 66.144 | 1.335 | 100.000 | 101,087 |
| 10 | rpp | `__amd_rocclr_copyBufferRectAligned` | 10 | 22.443 | 22.584 | 22.634 | 22.584 | 0.191 | 100.000 | 316,771 |
| 10 | rpp | `roi_conversion_xywh_to_ltrb` | 1 | 0.174 | 0.162 | 0.170 | 0.170 | 0.013 | 0.893 | 28,815 |
| 10 | rpp | `__amd_rocclr_fillBufferUnAligned` | 1 | 6.962 | 6.958 | 7.074 | 6.962 | 0.116 | 12.500 | 55,285 |
| 10 | rpp | `resize_mirror_normalize_bilinear_pkd3_pln3_hip_tensor` | 1 | 54.692 | 53.890 | 55.040 | 54.692 | 1.150 | 100.000 | 97,594 |
| 10 | rpp | `channel_permute_pln_hip_tensor` | 1 | 78.012 | 77.735 | 77.494 | 77.735 | 0.517 | 100.000 | 311,074 |
| 150 | fkl | `fk::launchDPP_Kernel<TransformDPP<…>>` | 1 | 90.986 | 90.380 | 90.600 | 90.600 | 0.605 | 100.000 | 1,541,006 |
| 150 | fkl_half_pixel | `fk::launchDPP_Kernel<TransformDPP<…>>` | 1 | 90.415 | 90.138 | 90.414 | 90.414 | 0.278 | 100.000 | 1,599,715 |
| 150 | rpp | `__amd_rocclr_copyBufferRectAligned` | 150 | 24.863 | 24.786 | 24.842 | 24.842 | 0.077 | 100.000 | 4,750,777 |
| 150 | rpp | `roi_conversion_xywh_to_ltrb` | 1 | 0.169 | 0.195 | 0.168 | 0.169 | 0.027 | 0.893 | 27,612 |
| 150 | rpp | `__amd_rocclr_fillBufferUnAligned` | 1 | 11.269 | 11.307 | 11.250 | 11.269 | 0.058 | 12.500 | 1,230,923 |
| 150 | rpp | `resize_mirror_normalize_bilinear_pkd3_pln3_hip_tensor` | 1 | 70.065 | 69.219 | 69.314 | 69.314 | 0.846 | 100.000 | 1,710,065 |
| 150 | rpp | `channel_permute_pln_hip_tensor` | 1 | 85.351 | 82.489 | 79.747 | 82.489 | 5.603 | 100.000 | 4,694,968 |

Checks:
- SQ_WAVES equals the waves of the grid in every dispatch of every P0 call, in all three processes. No process was repeated.
- No value is above the theoretical one (100 %) or the grid's limit (waves / 896).
- The program's own output checks passed in all three processes (`program*/stdout.txt`).

## Limits

- **Clocks.** The core ran at about half its clock in the printed runs. Whether the occupancy is the same at the printed clocks was not measured.

  | | here (median; min-max) | printed runs (median per row and N, `../../analysis/clocks.csv`) |
  |---|---|---|
  | core | 1,495 MHz (1,482-1,498) | 2,930.5-3,227 MHz |
  | memory | 1,124 MHz | 1,124 MHz |
- **Denominator.** It is the time the GPU was active, launch overhead included, not the time with a wave present. The overhead lowers the value, most for the ROI conversion and at N = 10. This is not the definition of Nsight Compute's sm__warps_active.avg.pct_of_peak_sustained_active, which averages over the cycles in which the SM has at least one warp.
- **SQ_BUSY_CYCLES cannot replace it.** It reads about 14 x GRBM_GUI_ACTIVE (14 = the number of WGPs) at both levels, also with only 8 waves on the GPU.
- **channel_permute at N = 150** varies by 5.6 points between the processes. The cause is unknown.

## The calibrations

Kernels with a known number of waves (workgroups of 256 threads, 8 waves each), launched with 896, 448, 224 and 8 waves: nominally 100, 50, 25 and 0.893 %. The rules are given as they were fixed before each run.

| | kernel | rule fixed before the run | outcome |
|---|---|---|---|
| 1 | every wave spins 5 ms on the wall clock (a fixed ALU loop as second variant) | one factor (1 or 4) gives the four nominal values within 3 % (relative), with at least one denominator (GUI-active or busy) | **failed** |
| 2 | the same spin; every wave stores its own start and end | probe of 20 launches with 8 waves: at least 18 clean. Then, over the clean launches, factor 1 and the GUI-active denominator agree within 3 % with the occupancy from the waves' own times, at all four counts. A launch is discarded if SQ_WAVES is not its own number of waves | **failed** at 896 and 448 |
| 3 | as 2, but sleeping about 0.35 ms between the clock reads | the rule of 2, and the waves' own times show all starts of a launch in one round (coded as a spread under 1 ms) and at least 95 % of the nominal values. Announced as the last attempt | **passed** |

Medians, factor 1, GUI-active denominator:

| waves | nominal % | cal. 1 counter | cal. 2 own times / counter / ratio | cal. 3 own times / counter / ratio | cal. 3 largest start spread |
|--:|--:|--:|---|---|--:|
| 896 | 100 | 57.164 | 24.960 / 56.354 / 2.258 | 98.878 / 98.359 / 0.995 | 0.0056 ms |
| 448 | 50 | 30.219 | 16.608 / 25.393 / 1.581 | 49.464 / 49.202 / 0.995 | 0.0028 ms |
| 224 | 25 | 19.440 | 12.438 / 12.718 / 1.019 | 24.738 / 24.601 / 0.994 | 0.0014 ms |
| 8 | 0.893 | 0.885 | 0.884 / 0.879 / 0.994 | 0.884 / 0.879 / 0.995 | 0.0002 ms |

**Why calibration 1 failed.**
- The counters included waves of other work: SQ_WAVES was up to 570,447 for launches of at most 896 waves, and only 4 of 48 launches were clean. The probable source is the desktop, which uses this GPU. In calibrations 2 and 3 the screen was locked, and all 200 launches (probes included) were clean.
- The 5 ms spin also took 15 to 20 ms with 224 waves or more, for the reason below.

**Why calibration 2 failed.** The fault was in the test kernel.
- The recorded starts came in rounds 5 ms apart. Every wave read the clock (s_sendmsg_rtn GET_REALTIME) in a tight loop. The explanation: the spinning waves saturated that path, so waves already on their SIMD waited for their first clock value and recorded a late start.
- Counting each wave as resident from its launch's first start gave 56.442, 25.383, 12.773 and 0.884 %, within 1.1 % of the counter in all 80 launches. That reading was chosen after seeing the data, so it was not counted as a pass.
- Calibration 3 tested it: with few clock reads, all starts fall together.

## Performance level

| when | level |
|---|---|
| 2026-12-22, before the task | `auto` |
| 2026-12-25 14:53:33 +01:00 | `profile_standard`, set by Oscar |
| before, during (100 ms sampler) and after every run | `profile_standard` (`*/state.txt`, `*/sampler.csv`) |
| 2026-12-25 15:25:55 +01:00 (read back) | `auto`, restored by Oscar |

Commands, typed by Oscar: `sudo /opt/rocm/bin/amd-smi set --gpu 0 --perf-level STABLE_STD`, and `--perf-level AUTO` to restore.

## The compute-process list

The sampler counted up to 5 entries in `/sys/class/kfd/kfd/proc` while the program ran, 1 in most samples. The program starts short shell commands (`common/system_info.h`: clocks through amd-smi, CPU model, OS). A command started under rocprofv3 inherits the profiler and appears in that list. This was shown separately with a shell script that launches no kernel (`process-list/`): the shell and the script it started were both listed. The entries of the measured runs themselves were counted, not named. SQ_WAVES was exact in every dispatch, so they do not affect the values.

## Files

- `program1..3/`: `counters.csv` (five counters, every dispatch of the P0 calls), `state.txt`, `sampler.csv`, `stdout.txt`.
- `calibration1..3/`: the kernel's source, the counters per launch, the waves' own times (`waves.csv.gz`, 2 and 3), the analysis script, `calibration.csv` and the console log. For 2 and 3 also the 8-wave probe.
- `scripts/`: the run scripts. They read the level, never set it, and refuse to run at another one. Program runs: `occ_run3.sh <dir> profile_standard program`.
- `traces.sha256`: the complete rocprofv3 files, which stay in the scratch folder `tmp/e21occ`.
