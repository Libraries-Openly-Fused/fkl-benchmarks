# The RX 9060 times of the paper: the mean of 100 repetitions (2026-12-27)

Every time and every speedup that the paper prints for the RX 9060 comes from this record. It implements Oscar's decision of 2026-12-27, relayed in the coordinator session: every timed result of the paper is the mean of 100 repetitions, the same in all experiments.

## The rule

- Five starts of every program (`window/run1` to `run5`), 20 repetitions in each.
- One repetition of a pair is one call of A and then one call of B, each in its own timed interval. A speedup is the mean of the 100 ratios.
- Table III: every row makes its own series. Its calls take turns between two sets of crop positions.
- Every value is in `<program>_repetitions.csv`. No value was removed, and nothing was run again.
- Before the first repetition, the same calls run untimed for at least 2 s, and until two windows of 0.25 s agree within 2 %. Nothing stands between the last untimed call and repetition 0.
- The intervals and the calls are the ones of the earlier records.

## What was run

| folder in `run<i>` | program | rows | points |
|---|---|---|---|
| `pipeline` | `benchmark_rpp_preprocessing_hip` | `rpp_crop_batch_unsplit\|fastrpp_shared_once`, `hand_roi_halfpixel_once\|fkl_fused_halfpixel_once` | 10 to 150 crops |
| `n001` to `n150` | `e19_crop_sweep_hip` (stencil) | `rpp\|fkl_batch`, whole call | 1, 10, 20 to 150 crops, one process each |
| `reduction` | `e20_reductions_hip` | `rpp\|fkl`, whole call | 1, 10, 20 to 150 crops |
| `table3` | `e21_rpp_hip` | `fkl`, `fkl_half_pixel`, `rpp` | 150 crops |

- **Build:** fkl-benchmarks 7939258e (main), FKL 413df91a, FastRPP efbf009, from a clean checkout, ROCm 10.1.0, gfx1200, no warnings (`build/`). The sha256 of the four binaries are in `window/manifest.sha256`.
- **Window:** `window.sh`, `MODE=official`, 20:20:13 to 20:54:31 (UTC+1). 13.4 min of running and 20.7 min of waiting for an idle machine.
- **Rehearsal:** `rehearsal/`, one start before the official run. `rehearsal/pairs` is the same as one start; `rehearsal/alone` times the rows alone with the method of the earlier records. No printed number comes from it.
- E21's frame file (24 MB) is not in the record. Its sha256 is in `window.sh`. The list of running processes was removed from the four `environment-*.txt`.

## Checks

- 95 processes, all with exit 0. The checks of the outputs ran in every start and passed.
- 12,700 values: 2,540 in every start, as expected. All 325 warm-ups ended steady.
- The sampler saw no CI job and no other process on the GPU.
- The machine code of the printed kernels is that of the records printed before (`build/devcode-vs-records.txt`). The stencil and Table III programs are identical by name. In the pipeline and the reduction the library's kernels have new names; all of them have the same instructions at the same number of crops.

## Results

`tables/` is the output of `scripts/repetitions_tables.py`; `tables/old-and-new.csv` has every point.

| what | printed before | now | change |
|---|---|---|---|
| FastRPP against RPP, smallest and largest | 3.02 and 7.95 | 3.48 and 8.14 | +15.3 % and +2.3 % |
| FKL time over hand-written time, smallest and largest | 1.002 and 1.036 | 0.995 and 1.036 | -0.7 % and 0.0 % |
| stencil, RPP over FKL, smallest | 1.66 (N = 10) | 1.61 (N = 1) | -3.0 % |
| stencil, RPP over FKL, largest | 2.33 (N = 130) | 2.20 (N = 150) | -5.5 % |
| reduction, RPP over FKL, smallest | 7.42 (N = 20) | 7.69 (N = 10) | +3.7 % |
| reduction, RPP over FKL, largest | 12.84 (N = 1) | 13.89 (N = 1) | +8.2 % |
| Table III, FKL* | 469.2 us | 474.5 us | +1.1 % |
| Table III, RPP* | 2,776.7 us | 2,760.6 us | -0.6 % |
| Table III, RPP* over FKL* (half pixel) | 5.91 | 5.81 | -1.8 % |

**Spread.** The relative standard deviation of the 100 values is at most 3.8 % in the stencil and the reduction, 3.0 % for RPP and FastRPP in the pipeline, and 1.6 % for the two FKL rows of Table III. Three cases are larger:

- **Hand-written kernel and FKL, 10 to 150 crops:** 1.0 to 4.5 %, because whole starts differ by up to 11 % (at N = 80: 56 or 61 us). Both rows of a pair move together, so their ratio stays.
- **Three single values of this pair** are 2.0 to 2.7 times the median of their start: FKL at N = 30 (116.7 us), hand-written at N = 60 (106.4 us) and N = 120 (142.5 us). Their series have 17.6, 9.6 and 9.6 %. They stay in the means. Neither the smallest nor the largest ratio comes from one of these points. At N = 30 the ratio of FKL to hand-written is 1.031; the other 99 values give 1.013.
- **RPP in Table III:** 6.7 %. The two sets of crop positions take 2,577 and 2,944 us; inside each set it is below 0.5 %.

## Why the numbers differ from the earlier records

`analysis/in_turn_alone_record.txt` compares three things: in turn (this record), the same rows alone (rehearsal, one process) and the earlier records. From N = 30 on, the stencil and the reduction alone repeat the earlier records within about 2 %. There the change comes from the method and not from the day or the build.

**What was measured**

- **Stencil.** In turn, FKL is 8 to 9 % slower than alone at N = 40 to 60 and 1 to 4 % slower from N = 70. RPP is 2 to 6 % faster from N = 50. So the speedup is lower from N = 40.
- **Reduction.** In turn, FKL is 4 to 5 % faster from N = 30, and RPP is 1 to 3 % slower. In the rehearsal, the core clock read after the FKL calls was about 3,430 MHz in turn and 3,155 to 3,308 MHz alone.
- **FastRPP.** In turn, it is 2 to 16 % faster up to N = 100 and up to 12 % slower above. RPP stays within 3 %.
- **Memory clock.** The earlier stencil record ran with the memory below its top value of 1,124 MHz up to N = 60: 96 MHz in most samples at N = 1, about 760 to 890 MHz on average at N = 20 and 30. Its warm-up kept the GPU busy without using the memory.

**What is likely, but not proved**

- The last-level cache (32 MiB) explains the slower FKL stencil in turn. The frame (23.7 MiB) and the tensor (0.25 MiB per crop) reach that size together at about N = 33, and in turn the other library's data comes in between.
- The higher core clock explains the faster FKL reduction. The two differences have about the same size.
- The low memory clock made the earlier stencil times at N = 10 and 20 longer.

**What is not explained**

- The stencil at N = 1. RPP took 26.4 us in the earlier record, 23.3 us alone in the rehearsal and 21.7 us here. The memory clock is not the reason: start 1 ran at 456 MHz and was the fastest of the five.
- The faster RPP stencil from N = 50, and the states of the hand-written pair that differ between starts.

## The memory clock in this record

`tables/clocks.csv` and `analysis/clocks.txt` have the clocks of every point.

- 1,124 MHz, the top value, everywhere except in the points below.
- Stencil, N = 1: 772 MHz in starts 3 to 5, 456 MHz in start 1, and both in start 2.
- Hand-written kernel and FKL: 772 MHz at N = 10 and 875 MHz at N = 20.
- Reduction: the program does not read the memory clock. The samples show 875 MHz for about 1.6 s, then 1,124 MHz for the rest of the process. By the order of the program this first part is N = 1.

The card chooses these clocks itself under a light load, at its default setting. A and B have the same clock. No fixed performance level was set.

## Files

- `window/`: `run1` to `run5`, the console, the sampler (`gpu_clocks.csv`, every 100 ms) and the state of the machine before and after.
- `rehearsal/`: the rehearsal, with its own `window/`.
- `tables/`: `times.csv`, `speedups.csv`, `old-and-new.csv`, and `clocks.csv`.
- `analysis/`: `clocks.py`, `in_turn_alone_record.py`, `pair_by_instructions.py` and their outputs.
- `build/`: the state of the sources, the build log and the comparisons of the device code.

To make the tables again:

```
python3 -I scripts/repetitions_tables.py --records results --out <folder> results/rx9060/repetitions-100/window
python3 -I results/rx9060/repetitions-100/analysis/clocks.py results/rx9060/repetitions-100/window
python3 -I results/rx9060/repetitions-100/analysis/in_turn_alone_record.py results/rx9060/repetitions-100
```
