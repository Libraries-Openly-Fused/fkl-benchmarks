import sys
N = '/home/oscar/tfkl-bench/scratch/blackwell/bw1a/rec4090/'; R = sys.argv[1]
part = lambda f: open(N + f).read().strip()
cases = part('cases.md'); i = cases.index('\n### Attention alone'); summary, tables = cases[:i].strip(), cases[i:].strip()
summary = summary.replace('### Summary: time of cuDNN / time of FKL (above 1: FKL is faster)', '## Summary: time of cuDNN / time of FKL (above 1: FKL is faster)')
open(R + '/README.md', 'w').write(f'''# cuDNN with its own choice of plan and after autotune(), against FKL (RTX 4090)

- **Work:** E16's 20 configurations with 262,144 tokens (BH x S) each, on the input files of the printed record (`inputs-262144-sha256.txt`; the programs also write size and SHA-256 of every file into their CSV files).
- **Programs:** fkl-benchmarks main `b358fa00635614f08ed8a83ca32a870b723c28a5`, FKL `37a47fd4a22beef3ef4fff6b51a71ede05655c0e`, for sm_89 (`manifest.sha256`). cuDNN 9.29.0 with cudnn-frontend 1.35.1.
- **Window:** 2026-12-26, 11:55:42 to 12:13:02 (+01:00). It ran alone, BEFORE any official run on the RTX 5050. The comment at the top of `window/window-script.sh` says "after the window on the RTX 5050": that was the plan when the script was written, and the script was not changed.
- **Decision:** Oscar agreed to this measurement on 2026-12-26 (relayed by the coordinator).

**What is new.** cuDNN offers a list of plans for a graph. The printed record E16-COMPOSE (`../e16-compose`) uses cuDNN's own choice, the first plan of the list. `autotune()` is cuDNN's own way to find the fastest plan of the list on the user's buffers. The rows `*_autotune` run after it; the rows with cuDNN's own choice are measured in the same rounds.

{summary}

- **The attention itself:** with D = 64 the list has 3 plans. autotune() kept cuDNN's own choice in all not causal configurations and another plan in all causal ones, the same plan in every run. That plan saves 11.9, 8.9, 7.5, 6.5 and 6.3 % of the whole call for S = 512 to 8,192. With D = 128 the list has one plan.
- **The affine step** is a graph with 14 plans. autotune() kept another plan than cuDNN's own choice in 76 of 80 cases (20 configurations, 3 timed rounds and the nsys run). With D = 128 the plan it keeps changes from run to run.
- **The dequantisation** has one plan, so it is not tuned.
- `plans-kept.csv` has the length of every list, cuDNN's own choice and the plan that autotune() kept, for every configuration and run.

## Per configuration

{tables}

## Against the printed record

Whole calls, the three timed rounds of `../e16-compose/window` against the three rounds of this window. `analysis/old-new.csv` has old, new, both spreads and the change for each of the 120 lines.

{part('old-new.md')}

No line changes by more than 3 %, so none is flagged. The 25 kernels of `e16_attention_cu` are in the printed record's binary with the same instructions (that binary has 18 more kernels, which this build does not have), and the 3 kernels of `e16_cudnn_cu` are identical (`device-code.txt`, last two lines).

## Errors against the reference

The programs compare the output with an fp32 attention of the same (dequantised) inputs, for two heads (the first and the last). The errors of a row are equal in all runs.

{part('errors.md')}

## Statements that a user writes with cuDNN

| | attention alone | with the affine step | with K and V in FP8 |
|---|---|---|---|
| cuDNN's own choice | 20 | 32 | 36 |
| with autotune() | 21 | 34 | 37 |

Another way to count, which takes the line with the buffers that are handed to autotune() as a statement of its own, gives 22, 35 and 38 with autotune().

## How it was measured

- **Order:** three timed rounds of both programs, the second in the opposite order, and the order of the rows changes with the round. Then one run of each program under nsys for the kernel-only times.
- **All 8 runs** ended with exit code 0 and all rows: 152 for FKL, 120 for cuDNN. No row is incomplete, there is no NaN, and the monitor saw no foreign program.
- **Tuning is not timed:** the graphs are built and tuned once per configuration, before the measurements.
- **Kernel-only times of the rows `*_autotune`** come from the nsys run, where autotune() ran again. For the attention it kept the same plan as in the timed runs. For the affine step it can be another one of the 14; `analysis/notes.txt` lists these cases.
- **Spread and clock:** the largest spread over the rounds is 3.5 %, in an FKL row. In 32 of the 272 rows the clock was more than 5 % below the median of the window (2,655 MHz) in at least one run. All 32 are FKL rows; the power limit of the card is 450 W, and FKL's rows drew 434 to 440 W in the median of a run and up to 465 W. `analysis/row-clock.csv` has clock, power and temperature of every row.

## Files

| | |
|---|---|
| `window/` | the script, its console, and per run the CSV file, the output, the load and the processes; `gpu_clocks.csv` every 100 ms |
| `analysis/` | `rows.csv` (one line per row and configuration), `old-new.csv`, `notes.txt`, `row-clock.*` |
| `plans-kept.csv` | cuDNN's plans |
| `scripts-used/` | the scripts of the analysis; they also use `e16_compose_clock.py` and `e16_compose_tables.py` of `../e16-compose/scripts-used` |
| `mock/` | the tests of the window script with stubs (27 of 27 passed) |
| `guard-only.txt` | the check before the start |
| `left-out.txt` | the files that are not here (the nsys reports and the caches), with size and SHA-256 |
''')
