# One day on a rented H200 (compute capability 9.0)

Everything runs in one work folder, without root, without a password and without a credential. The programs get a home folder of their own in it. All repositories are public.

## The calls of the day

In this order. Every line is one complete call from our computer: it needs no terminal on the machine and starts from nothing. "Over SSH" below says what `h200` and `day` stand for: choose the folder `day` before the first call. The minutes are calculated ("The day in one table").
**At home, `messages.md` has every message to the coordinator and every answer,** word for word and with the time, also the commits that it named. The machine does not know them, and whoever takes over needs them.

**1. Look** (1 minute). This leaves nothing on the machine but the empty folder. "The first half hour" below says what to do with the result:

    ssh h200 'mkdir -p day && cd day && sh -s' < remote-package/machine-check.sh

**2. Does a program go on without the connection?** (2 minutes) Some machines end everything of a user after the last logout. Start a small one, close all connections, wait a minute, look again. It has to say 1:

    ssh h200 'nohup setsid sleep 600 > /dev/null 2>&1 < /dev/null &'
    ssh h200 'pgrep -fxc "sleep 600"'

**3. Get the package** (1 minute). The second line shows its commit. It has to be the one that the coordinator named before the day:

    ssh h200 'cd day && git clone --depth 1 -b h200-package https://github.com/Libraries-Openly-Fused/fkl-benchmarks.git'
    ssh h200 'git -C day/fkl-benchmarks rev-parse HEAD'

**4. The downloads** (15 minutes at 8 MB/s). The second line says how far they are. They are ready when it shows ALL READY and ENDED. If it says ENDED without ALL READY, make the first call again: finished items are kept.

    ssh h200 'cd day && { nohup setsid bash fkl-benchmarks/remote-package/fetch.sh w >> fetch.out 2>&1 < /dev/null & }'
    ssh h200 'tail -n 5 day/fetch.out; flock -n day/w/state/fetch.lock true && echo ENDED || echo RUNS'

**5. The first call** (10 minutes). It comes back at once, and the steps go on without the connection, as in every call below that starts steps:

    ssh h200 'cd day && { nohup setsid bash fkl-benchmarks/remote-package/run.sh w machine build inputs smoke >> run.out 2>&1 < /dev/null & }'

**6. `pipebuild` beside it** (8 minutes):

    ssh h200 'cd day && { nohup setsid bash fkl-benchmarks/remote-package/run.sh w pipebuild >> build.out 2>&1 < /dev/null & }'

**7. The status.** After a start wait ten seconds before you ask for it. If the new call does not appear in `day.log` then, `ssh h200 'tail day/run.out'` says why.
The first line shows the end of the log and says whether the steps still run, the second one the same for `pipebuild`. The third one shows every call of the day with its variables, every step with its result, and the reasons if something failed or is missing: for the last call read from the newest `== call` on. The last one
only comes back when the steps have ended (if the connection is lost, make the call again), and shows one line for each step:

    ssh h200 'tail -n 5 day/w/records/day.log; kill -0 $(cat day/w/run.pid) 2> /dev/null && echo RUNS || echo ENDED'
    ssh h200 'tail -n 5 day/build.out; kill -0 $(cat day/w/pipebuild.pid) 2> /dev/null && echo RUNS || echo ENDED'
    ssh h200 'grep -E "== |NOT |STOP|WRONG|OUT|FAIL|exit [1-9]" day/w/records/day.log'
    ssh h200 'tail --pid=$(cat day/w/run.pid) -f /dev/null; tail -n 15 day/run.out'

**8. The second call** (28 minutes): the application pipelines, the reduction with clusters, and the first archive. After it the first two answers are at home:

    ssh h200 'cd day && { CLUSTERS=reduce nohup setsid bash fkl-benchmarks/remote-package/run.sh w pipelines clusters pack >> run.out 2>&1 < /dev/null & }'

**9. Copy the newest archives** after every `pack`, while no step runs or while a step that is not timed runs. **Never during `pipelines`, `attention` or `clusters`** (one exception: 10a): the first line of 10a says COPY NOTHING then. If the status (7) says ENDED, copying is always allowed.
The first line brings the small archives, which have everything except the files above 100 MB. The second one brings those, `large-<time>.tar.gz`: `pack` writes a new one only if one of these files changed. What is at home already is not copied again.
The last line has to say OK for every archive. If the connection is lost, the same `rsync` goes on where it was; `scp` in place of `rsync -a --partial` does it too, but starts again:

    rsync -a --partial h200:day/w/records-* .
    rsync -a --partial h200:day/w/large-* .
    sha256sum -c records-*.sha256 large-*.sha256

**10. The third call** (205 minutes): `hopper` tests the new rows of this GPU, and the attention takes those that passed. If some fail, or all, or if there is nothing to fetch, the attention starts all the same with the rows that it has: nobody has to do anything for it.
If a row did not pass, the call ends with exit code 1, also when the attention is ok: only the lines `== <step>:` say how each step ended.
Before the call, and before every later one, look whether a program was stopped by its time limit. The first line shows its name and where it was, or `none`. The second one, with the name in place of `PROGRAM`, gives it one more chance: only after its first stop, never after a second one:

    ssh h200 'grep -rs . day/w/stopped || echo none'
    ssh h200 'rm day/w/stopped/PROGRAM'

Then the call:

    ssh h200 'cd day && { nohup setsid bash fkl-benchmarks/remote-package/run.sh w hopper pack attention pack >> run.out 2>&1 < /dev/null & }'

**10a. Copy the text file of `hopper`** as soon as the first line shows COPY THE TEXT FILE NOW, with the name of the file: about 23 minutes after the call. The file is small and has everything that the authors of the programs need, with the errors of every row in every configuration.
The second line copies it, in a few seconds, with the GPU core dumps if there are any (what crashed on the GPU ran once more, and CUDA wrote down the failing instruction). The third one shows how many rows passed, and which did not. `NAME` is the part of the name between `hopper-` and `.txt`:

    ssh h200 'grep COPY day/w/records/day.log | tail -n 1'
    scp h200:day/w/hopper-NAME* .
    grep -E "DID NOT PASS|new rows passed" hopper-NAME.txt

**Only the newest line with COPY counts,** and that is the one that the first line shows. COPY NOTHING means that a timed step runs: the file waits until the step has ended. Then it is COPY what you want, and `ssh h200 'ls -t day/w/hopper-*.txt'` shows the names, the newest one first. In call 10 there are about 9 minutes between the two lines, the passes over the plans (measured in a practice on an RTX 5050). The file goes to the coordinator, also if everything passed.
If rows are missing, go on with "A failed `hopper`" below. When the call has ended, copy the archives (9).

**11. The last call** (42 minutes): the rest of the clusters. Its kernels wait for each other, and if one hangs the GPU or the machine, everything else is at home already. After it once more 9:

    ssh h200 'cd day && { CLUSTERS="probes compare" nohup setsid bash fkl-benchmarks/remote-package/run.sh w clusters pack >> run.out 2>&1 < /dev/null & }'

One more line brings home what is complete in no archive, the outputs of the calls and `day.log` with its end:

    rsync -a --partial h200:day/*.out h200:day/w/records/day.log .

**12. The end of the day.** The machine is given back only when all of this is true:

- the last `pack` is ok, its archive and the newest `large-` archive are at home, and `sha256sum -c` says OK for both;
- both are unpacked at home, and `SHA256SUMS` is right in every step folder (a step that was stopped has none). This says it for every folder, then for the large files, and then shows the calls and steps. `TIME` is the time in the name of the last `records-` archive:

      mkdir day-TIME && for a in records-TIME.tar.gz large-*.tar.gz; do tar -xzf $a -C day-TIME; done
      cd day-TIME && for d in records/*/; do ( cd $d && sha256sum -c --quiet SHA256SUMS && echo "$d OK" ); done; sha256sum -c large-files.txt; grep "== " records/day.log

- `day.log` names every step, except those that the coordinator's word left out;
- the coordinator has written **"The record is complete."** It needs one message with these three points for that: both archives are at home and unpacked, every checksum is right, and the lines `== ` of `day.log` with every step.

Another answer, for example "Received.", is not that word. If it does not come within 15 minutes, the machine is kept, and the question goes to the owner too. **Nobody gives the machine back without the word of the coordinator,** and nothing is deleted on it before. Then ask the owner whether our folder has to go. Without an answer it stays. Questions to the owner go through the coordinator.

## A failed `hopper`

The programs with the tensor cores of this GPU (`wgmma`), CUTLASS's example 88, FlashAttention-3 and FlashInfer in FP8 run for the first time on this machine, so this is a case of the plan and no accident. **The machine does not wait for people, and nothing is edited on it.**

1. The attention of call 10 runs already, with the rows that passed. What 10a copied goes to the coordinator, who gives it to the authors of the programs. They repair them meanwhile, and the repaired version comes as a new commit of fkl-benchmarks: **the coordinator names it, 40 digits.**
2. If the commit is there when call 10 has ended, test it, with the 40 digits in place of `DIGITS`. If not, call 11 comes first. The call fetches the commit into a folder of its own, builds it in another one, and tests all new rows again. The builds before it stay as they are:

       ssh h200 'cd day && { HOPPER_COMMIT=DIGITS nohup setsid bash fkl-benchmarks/remote-package/run.sh w hopper pack >> run.out 2>&1 < /dev/null & }'

   Then 10a again, with the name of the new file, and 9. **Both before point 3:** the attention of point 3 is timed almost from its beginning, and then nothing may be copied for up to 74 minutes.
3. **Rows that failed before and pass now** get their times in a second run of the attention, with the same digits. `CASES` names only the cases of these rows, here two of them. A case always runs with all its rows and libraries, because two rows can be compared only if they ran in turn:

       ssh h200 'cd day && { HOPPER_COMMIT=DIGITS CASES="plain fp8" nohup setsid bash fkl-benchmarks/remote-package/run.sh w attention pack >> run.out 2>&1 < /dev/null & }'

   | case | what it is | the new rows in it | minutes |
   |---|---|---|---|
   | `plain` | attention alone | `fkl_wgmma_bf16`, `fkl_wgmma_cluster_bf16`, `flash_attn3`, and the three `cutlass88_*_bf16` | 64 |
   | `epilogue` | then o * a + b | `fkl_wgmma_epilogue_fused`, `fkl_wgmma_epilogue_separate` | 44 |
   | `fp8kv` | K and V stored in FP8, products in bf16 | `fkl_wgmma_kv_fused_fp8kv`, `fkl_wgmma_kv_cluster_fp8kv`, `fkl_wgmma_kv_separate_fp8kv` | 74 |
   | `fp8` | Q, K and V in FP8, products in FP8 | `fkl_wgmma_fp8`, `fkl_wgmma_cluster_fp8`, `flash_attn3_fp8`, `flashinfer_fp8` | 24 |

4. If rows still fail, the same once more from 1, with the next commit: as often as the coordinator says. If no time is left, the rows stay out, and everything else is complete.

**One case, one run.** A case that was measured twice counts from the later run, with all its rows and libraries. The earlier run stays in the record and is not used. This holds whatever the numbers are, and the first line of every table says it, with the cases of its run.

**If the log says THE GPU IS NOT USABLE:** after a program that was stopped by its time limit a small known case runs, and it failed too. The step starts nothing more on the GPU, and `attention` tries the same small case before it begins. A person has to look then (`nvidia-smi`), and a restart of the machine is a question to the owner.

## If you take over from somebody

`messages.md` at home says what the coordinator was told and what it answered: read it first, and send nothing twice. Go on writing in it.
The status (7) says whether steps still run, and **nothing is started while it says RUNS.** The newest line `== call` in `day.log` has the steps and the variables of the last call, and the line `== end of the call` its exit code (1 if a step was NOT COMPLETE: in call 10 that is so whenever a row did not pass `hopper`); if that line is missing and nothing runs, the machine was perhaps started again.
A step can have run more than once, so only its newest line `== <step>: ` counts: with `ok` it is finished, and with NOT COMPLETE the lines before it say what is missing. An `attention` with `CASES` in its call has only these cases. Then go on with the first step that has no result. Variables belong to the call in whose line they stand. `HOSTCXX` and `GPU` stay the same in all calls of the day.

## What the package has

The package is the folder `remote-package` on the branch `h200-package` of fkl-benchmarks (call 3); the whole clone takes 550 MB on the disk. The machine needs git, curl, tar, xz, make and a g++ of version 11 to 16 with its gcc. If the default g++ is another one, `HOSTCXX=g++-14` names one,
at every start of `run.sh`: each compiler has build folders of its own, and a step runs only the programs of the named one and says so in its log. **The path of the work folder must not contain a space**: both scripts stop then.

1. **Machine:** `sh machine-check.sh` says whether the machine fits (GPU, driver, free disk, cores, other users of the GPU). It changes nothing and tries nothing.
2. **Downloads, in parallel:** `bash fetch.sh <work folder> [MB/s]` prints the size and the expected time of every item, then fetches all of them side by side. Every item has a fixed version, and every file a SHA-256. A file with a wrong hash is deleted and reported.
   Run it again after a failure: finished items are kept. 35 GB of free disk are needed: about 26 GB at the end of the day (calculated from a work folder with 65,536 tokens), 1 GB more for every repaired commit of `hopper`, and a reserve. The CUDA toolkit comes as NVIDIA's archives, which are only unpacked: no installer runs.
   FlashInfer 0.7.8 gets an environment of its own (`venv-flashinfer`). Nothing else needs it: if it fails, the other items are ready all the same, and `FLASHINFER=0` leaves it out. The same holds for the sources of FlashAttention-3 (`FA3=0`) and for the programs of `hopper`, which that step fetches itself if they are missing.
   A toolkit that is already on the machine can be used with `CUDA_READY=<folder>`, at every start; it is only read. Both scripts stop at a link in the work folder and at a folder that they did not make, so nothing outside is ever changed (`test-links.sh` tests this).
3. **The day:** `bash run.sh <work folder> <steps>` runs these steps. Each one has its own folder with a log, the state of the GPU and checksums, so the day can be cut after any of them. A repeated step gets a new folder, nothing is overwritten. A failed step does not stop the others, but `run.sh` ends with exit code 1.
   `records/day.log` has every line of the day, and what every call was given.

| step | what it gives |
|---|---|
| machine | what the machine has, without host names, addresses or serial numbers |
| build | the programs of the attention and the library for the GPU times, with every log. `precision.py` reads from the machine code in which precision each kernel of FKL and CUTLASS computes: a program that does not fit the names of its rows goes out. Both programs are kept with their machine code and their compiler (`code-*`). Then FlashInfer compiles its kernels itself |
| inputs | the input files, in bf16 and in FP8. They must have the checksums of the RTX 4090 record |
| smoke | one small case of every program, with a check of its output. Then once more, with the GPU time |
| pipebuild, pipelines | the paper's preprocessing and reduction programs ("The application pipelines of the paper" below) |
| hopper | fetches the programs of the new rows at their own commit, builds them, checks the instructions in their machine code, and runs two tests of the library: first whether every instruction does what NVIDIA's manual says, then the kernels, step by step. Then comes one complete pass of every new row, without and with the GPU time. **No time of this step is a result.** Rows whose outputs were right in both passes go into `attention`. A line with SERIALIZED is no failure: the compiler runs matrix products of that program one after the other, so its times can be longer, and the coordinator has to know it. If a program crashes or does not end, each of its rows runs once alone, so that a bad row does not take the others out |
| attention | the four cases of the paper's E16 (next section) |
| clusters | thread block clusters in FKL's attention and in `ReduceDPP` ("Thread block clusters" below) |
| pack | all records so far, except the files above 100 MB, in `records-<time>.tar.gz`, and those files in `large-<time>.tar.gz`, each with its `.sha256`. If none of the large files changed since the last `pack`, there is no new archive of them. **The first one goes home first**; `large-files.txt` in it names what is in the second one, with checksums. Both have to come home, and both unpack into the same folder. Every `pack` holds everything so far: at the end only the newest one of each kind is needed |

**A program that fails costs only its own rows.** If a program is not there, crashes, reaches its time limit or computes wrong, the log names it, the step ends NOT COMPLETE, and the rows of all other programs are in the tables.
- **Wrong outputs:** a row and point that was wrong in one of the five starts of the whole calls is in no table, not in those of the GPU times either, and the log names it: NOT IN THE TABLES, NOT IN THE GPU TIMES. If it was wrong only with the GPU time, it is not in the tables of `attention/gputime`, and those of the whole calls stay as they are.
  Then the log says WRONG ONLY WITH THE GPU TIME: send this line to the coordinator. The whole calls of these rows are not used before the coordinator has decided. A program without five complete starts is left out as a whole.
- **Time limits:** every program has one of about four times what it needs, 20 minutes at most (`LIMITS` in `run.sh`). After a stop by its limit it does not start again in this step. After a stop in `smoke` or in the five starts for the whole call it does not start in a later step either:
  `<work folder>/stopped/<program>` says where it was, and `rm` of this file lets it start again (call 10). A repaired version of a new program has another name there, with its commit, and needs no `rm`. In the passes over all plans, with the GPU time and under Nsight Compute a stop counts only for the step itself. A program that the system kills (exit 137 before its limit) is not a stop but a crash.
- **One exception:** FKL's program writes the input files. Without it the attention does not start.

## The attention

Four cases. Three have their matrix products in bf16: attention alone, then with o * a + b on the output, and with K and V stored in FP8. In the fourth one Q, K and V are in FP8, and so are the products. D is 64 and 128, S 512 to 8,192, dense and causal, 262,144 tokens in every configuration.

| program | rows |
|---|---|
| `e16_attention_cu` | FKL: `mma_raw`; `mma_epilogue_*`; `mma_fp8kv_*`, and `mma_int8kv_*` with K and V in int8. The rows `*_separate` run the second step as a kernel of its own. These are the kernels of today, with the instruction `mma.sync`, as on the other GPUs of the paper |
| `e16_cudnn_cu` | cuDNN 9.29 from C++, with a second row after cuDNN's own `autotune()` (`*_autotune`) |
| `e16_cutlass_cu` | CUTLASS 4.9.0, its example 41 |
| `e16_baselines.py` | flash-attention 4, and cuDNN 9.24 from Python. Rows `*_alt` have another plan of the library, where it was faster than its own choice. `cudnn_fp8kv_python` and `cudnn_fp8kv_bi_python` convert K and V inside cuDNN's kernel |
| `e16_flashinfer.py` | FlashInfer 0.7.8. For attention alone the library chooses: on this GPU its kernel for Hopper, `fa3`. The other two cases exist only in `fa2` |
| `e16_wgmma_cu` (new) | FKL with the tensor cores of this GPU, the instruction `wgmma`: `fkl_wgmma_bf16`, `fkl_wgmma_epilogue_fused` and `_separate`, `fkl_wgmma_kv_fused_fp8kv` and `fkl_wgmma_kv_separate_fp8kv`, `fkl_wgmma_fp8`, and `fkl_wgmma_cluster_bf16`, `fkl_wgmma_kv_cluster_fp8kv` and `fkl_wgmma_cluster_fp8` in clusters of two blocks, which load K and V once for both |
| `e16_cutlass88_cu` (new) | CUTLASS 4.9.0, its example 88, the attention for this GPU: `cutlass88_tma_bf16` (only D = 64), `cutlass88_cooperative_bf16` and `cutlass88_pingpong_bf16`, the three kernels that the example's own driver runs. OTHER INSTRUCTIONS in the log of `hopper` is no failure: the compiler made other code than before the day |
| `e16_flash_attn3.py` (new) | FlashAttention-3, built here from the official sources with its own `setup.py`: `flash_attn3`, and `flash_attn3_fp8` with one scale for each of Q, K and V. The library chooses its tile and its cluster |
| `e16_flashinfer_b300.py` (new) | FlashInfer 0.7.8 with Q, K and V in FP8, `flashinfer_fp8`: its own choice, which is its kernel for this GPU. `hopper` compiles its two modules (about 4 minutes) and compares their instructions with those from before the day: OTHER INSTRUCTIONS in the log is no failure |

The four new programs come from another commit than the rest of the package, the one of `hopper.env` or of `HOPPER_COMMIT`, and only rows that passed `hopper` are timed.
**The limits of an output:** its mean error against the fp32 reference has to be below 0.005. For FKL's new rows with products in bf16 it is 0.001, and 0.0015 with o * a + b, because an output without one tile of 64 keys has an error of only 0.0017 there. The rows with products in FP8 have a check input too, which shows whether small values survive:
exact is 0.5787, and from 0.4956 to 0.5987 is right. A row outside of this range is timed, but it is in no table before the coordinator has decided. `summary.txt` of every start has the values of all rows.

What we know from the compilers without this GPU: cuDNN refuses `cudnn_fp8kv_python` here, for all configurations. A row that a library refuses has its message in the CSV and no time, and that is no failure. cuDNN with Q, K and V in FP8 is refused too, if the output is bf16: it has no row. FKL's program of today with products in FP8 has none either:
for this GPU the compiler makes these products in fp16 (seen in the machine code), so its rows would not be what their names say.

The step has four parts, and none of them has to be called alone:
1. **the plans:** is another plan of cuDNN or flash-attention 4 faster than the library's own choice? Three passes. A plan with a wrong output in any pass is not chosen: the log names it;
2. **the whole call:** five starts of all programs, in turn, and their tables (`tables/`);
3. **the GPU time:** the same five starts once more (`gputime/`, with its own `tables/`);
4. **Nsight Compute:** registers, occupancy and instruction types of every row (`ncu/`).

**Two times for every row.** On a fast GPU a short call can end before the CPU has started the next one, and then the time of the call is the one of the CPU. So every row gets two times, each one the mean of 100 repetitions:
- **the whole call**. No profiler is in these programs. They also say how long the CPU needs to start a call (`tables/start-times.csv`);
- **the GPU time**: the same programs with the same rows and the same checks. It is the time in which at least one GPU operation of the call runs. If no two of them overlap, that is the sum of their durations.
  The library `e16_gpu_time` gets the start and the end of every operation from CUPTI, which is part of the CUDA toolkit. If operations of a row overlap, its note in the CSV says how much.
  **A few rows that were measured again are normal, and nobody stops the day for them.** Now and then CUPTI loses a record without saying so (seen on an RTX 5050, the cause is not known, and it cannot be switched off). Then the program measures the row again at once, up to three attempts in all.
  The note of the row has the reason, the row counts like any other, and the log says how many there were (`GPU TIMES: 2 rows measured again`). A row that still has no GPU time after that in one of the five starts is not in the tables of the GPU times, and the log names it.

In a start for the whole call the Python programs leave the columns `kernels`, `kernel_facts`, `block_q`, `block_kv` and `num_warps` of their CSV files empty, because no profiler runs there. The starts for the GPU time fill them, and `gpu_operations_per_call` in the table below comes from there.

`attention/gputime/tables/every-row.csv` has one line for every row and point: the whole call, the GPU time, the start of a call, and the GPU operations per call. **The paper takes its times from this table, and its speedups from `attention/tables/speedups.csv` (whole call) and `attention/gputime/tables/gpu-speedups.csv` (GPU time).** There each speedup is the mean of 100 ratios.
Nobody may divide two times of `every-row.csv`: that gives another number. Its last column says in how many starts the library ran another plan than
in the start of the whole calls with the same number: some libraries choose again at every start. The log names such rows, and it is no error. The plans are compared by the GPU time too.

If the GPU time of a row is longer than its whole call, it is no error. Nobody repeats anything for it, and nobody has to look for a reason on the day.
CUPTI adds code to every kernel that it records, so a recorded kernel runs a little longer. How much cannot be calculated in advance: on an RTX 5050 it was up to about 4 us per call in attention rows with one kernel, and more in rows with
several kernels or with a simple memory kernel. NVIDIA's documentation expects it above all in short kernels with many thread blocks, but in our test it did not simply grow with the number of blocks.
The two times also come from different starts, so a small difference is chance.
**Every row keeps its measured time**, on every GPU. A speedup of GPU times always has GPU times on both sides. For a call of a few microseconds look at both times.

**If CUPTI gives no GPU time** for a program, only its GPU times are lost, and the others go on. `smoke` tries it with every program. The step ends NOT COMPLETE, the log names the program: **ask the coordinator.** A program that fails with CUPTI in `smoke` does not start with it in `attention`, until `smoke` has run
again. If it is `e16_baselines.py`, the plans are compared by the whole call, and the log says so.

**100 repetitions.** Every time that the paper could print is the mean of 100 repetitions: five starts of the program (`run1` to `run5`) with 20 repetitions of every row. The order of the programs changes from start
to start, and one run before the first start warms the GPU (`heat-up`, not used). This holds for `attention` and `pipelines`.
The parts `compare` and `reduce` of `clusters` have the same 100 repetitions, but no such run before the first start: each start warms the GPU itself, with 500 ms of calls before the first times of every configuration (`compare`) or of every pair
of rows (`reduce`). Every single repetition is in a file `*_repetitions.csv`.
A speedup is the mean of 100 ratios, each one of two values with the same start and the same number of the repetition. `tables.py` makes the tables at the end of a step, with the script that makes the
printed ones (`scripts/repetitions_tables.py` of fkl-benchmarks): `tables/times.csv` and `tables/speedups.csv` in the record, where `tables/compared.csv` lists the comparisons. In the attention every row is compared
with each row of FKL that does the same work; of two rows of FKL the variant is on top. `python3 tables.py <record> 5 "<name of the GPU>" <work folder>/fkl-benchmarks` makes them again, with the record of the whole calls as a fifth argument for one with GPU times. **Do this only in a copy of the record:** it writes over the tables, and then the checksums of the step no longer fit.

## The day in one table

The minutes are **calculated**: nothing has run on this GPU yet. They come from the official runs on the RTX 4090 and from tests on an RTX 5050. The time of the attention hardly depends on the GPU, because every repetition lasts at least 20 ms. A step that fails can cost more.

| call | steps | minutes | what is lost without it |
|---|---|---|---|
| 4 | `fetch.sh` | 15 at 8 MB/s | everything: 7 GB of downloads |
| 5, with 6 beside it | `machine` 1, `build` 6, `inputs` 1, `smoke` 2. `pipebuild` 8 | 10 | the programs and the input data |
| 8 | `pipelines` 17, `clusters` with `reduce` 10, `pack` 1 | 28 | this GPU in the paper's section on preprocessing and reductions, and the answer whether clusters help `ReduceDPP` |
| 10 | `hopper` 23, `pack` 1, `attention` 180, `pack` 1 | 205 | this GPU in the paper's section on the attention. The new rows, FKL with its tensor cores, CUTLASS's example 88, FlashAttention-3 and FlashInfer in FP8, are 56 of the 180 minutes |
| 11 | `clusters` with `probes` and `compare` 41, `pack` 1 | 42 | the answer whether clusters can help FKL's attention |
| | **all of it** | **300** | |

With the look at the start and the copies between the calls this is about **5 hours and 20 minutes**. If time gets short, call 11 goes out first. The attention has the largest share and is the reason for the day, so nothing of it goes out. A repaired commit ("A failed `hopper`") costs about 20 minutes for the test and the minutes of its cases.

## Over SSH

`h200` is the name of the machine in `~/.ssh/config` on our computer. On the machine everything is in one folder of the home folder, here `day`: the package in `day/fkl-benchmarks/remote-package`, the work
folder `day/w`. Pipes and `&&` belong inside the quotation marks, and the name comes directly after `ssh`. If the home folder is small, put the full path of another folder in place of `day`. Do the same if the login name is the name of a person: every record holds the path of the work folder.

**Start steps.** Variables stand before `nohup`, lists in double quotes, as in call 11. Never start `run.sh` plainly over SSH: it ends with the connection. Where this README or a log says `bash run.sh <work folder> ...`,
write it in this form. While steps run, a second start changes nothing: `run.out` then says that `run.sh` already runs. If it says so although the status says ENDED, a program was left over: the second line below ends it.

**Stop them on purpose.** The first line ends the script and the program on the GPU, and `day.log` says `stopped`. In `build`, `hopper`, `clusters` and `pipebuild` it can wait for a compiler: if the steps still run after ten seconds, the
second line (with the minus before the number) ends the compiler too. The step that was running has to be repeated, and gets a new folder. Look whether the GPU is free after it. For `pipebuild` the file is `pipebuild.pid`:

    ssh h200 'kill -TERM $(cat day/w/run.pid)'
    ssh h200 'kill -TERM -$(cat day/w/run.pid)'
    ssh h200 'nvidia-smi --query-compute-apps=pid,name --format=csv'

## The first half hour

**What we know about the machine** (2026-12-31). It is an H200. It has internet. It is only for us. The type of its processor is not known. We may use administrator rights, but only after a question to **the owner**, the person who rented
the machine: nothing is installed or changed outside our folder before the owner's answer, and we try nothing. The question names the exact command and what it changes.

The table has what `machine-check.sh` can say, and what we do then. The downloads and the builds can go on while a question is open, except where the table says stop: then nothing is started before the answer.

| what we see | what we do |
|---|---|
| no GPU of compute capability 9.0 | **stop, ask the owner**: it is another machine than agreed |
| the driver is older than 580, or there is none, or `nvidia-smi` hangs, or `libcuda.so.1` is missing | **stop, ask the owner**: no program can run. An administrator has to install the driver |
| the GPU interconnect is not ready | ask the owner: an administrator has to start the Fabric Manager. If `smoke` works all the same, go on |
| MIG is on, or the compute mode is Prohibited | ask the owner: an administrator has to change it. Downloads and builds go on, nothing is timed before that |
| more than one GPU | go on. Without `GPU=` every call takes number 0. `GPU=<number>` before every `run.sh` names a free one, by its number in `nvidia-smi`, and always the same one. If `CUDA_VISIBLE_DEVICES` is set, somebody has chosen: take that number. |
| another program uses the GPU | a surprise, because the machine is only for us: ask the owner whose program it is, and take another free GPU until then. We never stop it. Nothing is timed beside it |
| GPU counters only for administrators, or not known | go on, and ask the owner whether we may open them (the option `NVreg_RestrictProfilingToAdminUsers=0` of the NVIDIA kernel module, and the driver has to be loaded again: so before the first run, or after the last one). In `attention` only its last part, `ncu`, is then missing, and the step says NOT COMPLETE. No time depends on them |
| less than 35 GB free | (after the downloads the step `machine` can say this again: then 14 GB are enough) first another folder: the check shows the space of three others. With 27 to 35 GB go on **without `pipelines` and `clusters`**: `ONLY="toolkit uv env flashinfer fa3 hopper cudnn929 rows cutlass frontend"` before `fetch.sh` (about 24 GB, calculated). With less: ask the owner |
| the folder cannot be written, or programs may not run in it (noexec) | another folder. If there is none: ask the owner |
| no g++ 11 to 16 | if the check names another one, go on with `HOSTCXX=g++-14` (its name) before every `run.sh`. If there is none: ask the owner whether we may install one, with its gcc (for example the package `g++-14`). The downloads go on, `build` does not |
| `make`, `git`, `curl`, `tar`, `xz` or `flock` is missing (`fetch.sh` says it for the last one) | ask the owner whether we may install it |
| glibc older than 2.28, or musl | **stop, ask the owner**: PyTorch, cuDNN and flash-attention 4 do not run there. Perhaps the machine offers another system image |
| the CPU is an Arm | go on with everything, in the order below the table |
| less than 32 GB of memory | go on. If the system ends a build, repeat the step |
| few usable cores | go on. The builds take longer |
| no answer from a server | if the check says that a proxy is set, only try `fetch.sh`. If not, ask the owner whether the machine has a proxy. Without internet nothing of the package can start: **stop** |
| a slow connection (`download speed`) | below 3 MB/s the downloads take more than 40 minutes. Go on, but fetch the attention part first (the list above), then the rest with a second plain call |
| inside a job, or a job scheduler exists | go on if the check runs where the GPU is and says "inside a job: no". Else ask the owner how long the job may be: it needs the hours of the table above. With a shorter one, only the steps that fit, in the proposed order, and `pack` as the last one |
| the CPU time of a program is limited | ask the owner: long steps would be ended in the middle |
| none of tmux, screen, nohup | no problem: one of `nohup` and `setsid` is enough. Without both: `(trap "" HUP; exec bash ...)` in place of `nohup setsid bash ...` |
| the small program of call 2 is gone after a logout | keep one connection open for the whole day (`ssh -N h200` in a terminal), and ask the owner whether the machine can let programs go on |
| inside a container | go on. Ask the owner whether the folder is still there after a restart of the container, and bring every archive home as soon as it may be copied (call 9) |

If the check says "MISSING: nothing", start `fetch.sh` at once, then call 5.

**If the CPU is an Arm.** Nothing of this package ever ran on an Arm. What we know without one: every archive and every Python package for it downloads with its checksum, the folders and files that the scripts use are in them, and the sources of the attention programs have no code that is only for x86.
`fetch.sh` takes these downloads by itself. What can fail shows early: if `toolkit`, `uv` or `env` fails, nothing works, because CMake and Python come with them. If `cudnn929`, `rows`, `cutlass` or `frontend` fails, `build` fails. If `npp`, `opencv` or `pipelines` fails, only the application pipelines are lost.
Then call 5 shows at once whether nvcc works with the C++ compiler, and whether all programs run and compute right. In `pipebuild` OpenCV is the most likely one to fail: it is much code for the CPU, built from its sources, on an Arm without the libraries IPP and KleidiCV.
They only make functions on the CPU faster, and the programs time functions on the GPU.

## A practice day

The same calls on another GPU, for example an RTX 5050: `run.sh` compiles for the measured GPU by itself (`ARCH` names another one). With 8 GB of memory `TOKENS=65536` stands before `nohup` in every call. The input files for this size have no known checksums, and the log says so. "Stop, ask the owner" does not count there for the other kind
of GPU, nor for a program of the desktop that does nothing. **No number of a practice day is a result.** Every table has the name of its GPU. Three things are different on a GPU of compute capability 12.0: FlashInfer chooses its kernel `fa2` for attention alone, cuDNN refuses both rows with K and V in FP8 inside its kernel, and a multicast
has no instruction. The new rows cannot run there as on the H200: FlashAttention-3 and FlashInfer's kernel in FP8 have code for 9.0 only, so their three rows fail in `hopper`, and the step ends NOT COMPLETE. CUTLASS's example 88 does not exist there. FKL's rows with `wgmma` have other code in place of the instruction, slow and with right outputs, in files named `e16_wgmma_stand_in*`.
Those in clusters are left out, because they would take hours. So `6 of 9 new rows passed` is right on an RTX 5050.

## The application pipelines of the paper

The steps `pipebuild` and `pipelines` time the paper's preprocessing and reduction programs on this GPU, unchanged (fkl-benchmarks d118b42 with FKL 413df91), with
the protocol of the official RTX 4090 record, `results/rtx4090/repetitions-100`: only the pairs that the paper compares, and the two programs of a pair are timed in turn.

| program | crops | pairs in `tables/speedups.csv` |
|---|---|---|
| `e4_preprocessing_cu` | 10 to 150 | `opencv_percrop` over `cvgs_fused_once`, `hand_roi_once` over `fkl_fused_once` |
| `benchmark_npp_batchresize_x_split3D_cu` | 10 to 150 | `npp` over `fastnpp`, whose CPU part runs once before the calls, and over `fastnpp_every_call`, which computes it in every call, as NPP does |
| `e19_crop_sweep_cu` | 1, 10 to 150, one process each | `opencv_cuda` and `npp` over `fkl_batch` |
| `e20_reductions_cu` | 1, 10 to 150 | `opencv_cuda` and `thrust` over `fkl`, `npp` over `fkl_half_pixel` |

All four run in each of the five starts, in another order each time. After the last start each one runs once under Nsight Systems (`nsys/`, `e19` with 30 and with 150 crops). These runs give no times: they separate
the GPU's part of a call from the CPU's, if a number is a surprise.

1. **Downloads:** the full call of `fetch.sh` brings everything. Three of its items are only for these steps, about 600 MB: `npp`, `opencv` and `pipelines`. NPP goes into the toolkit, by the hash in NVIDIA's list
   for 13.4.3. For these steps alone: `ONLY="toolkit uv env npp opencv pipelines" bash fetch.sh <work folder>`.
2. **Build, early:** `bash run.sh <work folder> pipebuild` compiles OpenCV 4.14.0 and then the four programs for the compute capability of the measured GPU. It uses no GPU and times nothing, so it may run in a
   second terminal while people read or test. It never runs beside a timed step: the later one waits. `CAP=9.0` names the compute capability on a machine without a GPU.
   It took 8 minutes with 8 jobs here, and 7.5 minutes and 6.4 GB of memory with 16 jobs on another machine.
3. **Runs:** `bash run.sh <work folder> pipelines`, with the same `HOSTCXX` as `pipebuild`; the log names the build that runs. It took 21 minutes on an RTX 5050, of which 5 were the wait for a quiet machine. `PIPELINES="e19 e20"` runs only these (`e4 npp e19 e20`).

**When it stops.** `pipebuild` accepts a program only if it carries the two commits without local changes and loads CUDA, NPP and OpenCV from the work folder. `pipelines` starts only with exactly these files, and
not beside `fetch.sh`. Before every run it waits until less than half a core of the machine is at work during 3 s, as the official run did, but not longer than 5 minutes. On a
machine that stays busier it says so and goes on. It does not start a run while another program uses the GPU, and a run does not count if
another program on the GPU or a compiler shows up during it (looked at every 2 s, `monitor.txt`). After each run `pipelines_check.py` reads the program's own checks of its outputs and its repetitions. If a check failed, or a
repetition is missing, that program does not start again and the others go on (`check.txt` says why).

**Tables.** `tables/against-rtx4090.csv` has the ratios of this GPU beside the official ones of the RTX 4090. `python3 pipelines_check_test.py <work folder>/fkl-benchmarks-pipelines` tests `pipelines_check.py` and
`tables.py` with the official record and damaged copies of it: 140 ratios of the pipelines and 82 of the attention must come out as they are in the official table. It is a test of the package and not a part of the day.

**OpenCV** is built with the options of the printed records, except: only the eight modules that the programs need, no cuBLAS and cuFFT (only for `gemm` and `dft`), no image formats, and nothing that would be taken
from the machine if it is there (zlib, LAPACK, Eigen, video).

**What nobody could test before:** anything on an Arm CPU (see "The first half hour"). No program of this list has run on
compute capability 9.0 either: they compile for it without a change, and that is all we know.

## Thread block clusters

The step `clusters` asks whether thread block clusters make FKL's attention with K and V stored in FP8 faster on this GPU. Two blocks of a cluster
can share the conversion of K and V. A data-center GPU can also load a tile once for all blocks of a cluster (multicast). FKL's new rows with `cluster` in the name do that ("The attention" above). This step
measures the multicast alone, and what clusters give to the kernels of today.

Its last part asks the same about `ReduceDPP`, the reduction of the paper (E20 of the application pipelines): there a block of a cluster can read the result of another one from its shared memory, without device memory. It is independent of the
attention.

The step needs no other step, and four items of `fetch.sh`: `ONLY="toolkit uv rows clusters" bash fetch.sh <work folder>`. `rows` is for the parts `compare` and `reduce`: without it they are not built, the log says so, and the probes run. The library comes at the two commits of `clusters-library.env`, which is the only place for them.

| part | what it does |
|---|---|
| build | makes the kernels from the sources of the library (`clusters_bodies.py`) and compiles four programs for the attention and one for `ReduceDPP`, every time, into the record folder. It checks that the library has exactly the named commits, that the machine code has the multicast instruction, and in which precision the kernels compute. Every program is kept with its machine code and its compiler (`code-*`) |
| probes | first `clusters_multicast.cu`: one load of a K and a V tile for 2, 4 and 8 blocks, against the same load by every block alone. Then `clusters_probe.cu`: which clusters form, how many blocks work at a time, the cost of a cluster barrier, the rate from block to block |
| compare | `clusters_compare.cu`: 17 rows with D 64 and 128, dense and causal, S 512 to 8192: the library, the version before it, seven cluster kernels, five limits, and K and V in bf16. Five starts with the whole call and five with the GPU time, 20 repetitions of every row each |
| reduce | `clusters_reduce.cu`: seven rows of `ReduceDPP` with N = 1 to 150 crops, five starts with the whole call and five with the GPU time, 20 repetitions each. Before them one start without times, in which the record of the driver shows the clusters that really ran |

**Checks before times.** The multicast probe compares every byte in every block before it times a row. In `compare` every real row must give the bits of the library, and the library must agree with bf16 K and V; a
row with a wrong output is not timed. In a start for the GPU time the output of the last traced call is compared too. The rows named `limit` leave out a part of the work, so their output is wrong on purpose: they show how much clusters could gain at most. The input files must have the
checksums of the RTX 4090 record; the step writes them if they are not there. In `reduce` every row gives five statistics for every channel of every crop, for all N and on two frames, and all of them must be equal to those of
the CPU before anything is timed. After the times of every pair the outputs of its last calls are compared once more. A row with one wrong value at any N is in no table.

**How to read it.** `clusters.md` in the record has the tables, first those of the whole call and then those of the GPU time. `clusters.csv` has the same numbers with the smallest and largest mean of one start. A ratio is time / time of the same repetition in the same process, and the tables show the mean of all 100:
below 1 is faster. Compare the cluster kernels with "library without the mask question", because they do not ask either whether a block-sparse mask skips a tile. Look first at the row "library without the mask question launched as
clusters" and at its column "blocks at a time": a GPU can run fewer blocks at a time when they are launched as clusters, and this alone costs time. An RTX 5050 runs 40 instead of 60 with D 64, and the same kernel
takes 1.05 to 1.28 times as long. The last line of the step says
COMPLETE or NOT COMPLETE, and the lines before it why.

**A run that does not end.** The kernels wait for each other, so a fault can make one wait for ever. A probe is stopped after 120 s, a compare run after 600 s and a run of `clusters_reduce` after 240 s, and after a stopped run the same program does not
start again. The step goes on with the other programs, ends NOT COMPLETE and names the run.
Slow or hanging? `stdout.txt` gets a line for every finished measurement: if the last one came shortly before the stop (compare the times of `stdout.txt` and `stopped.txt`), the run was only slow.
Then start the step again with more time, in seconds: `PROBE_LIMIT=600 COMPARE_LIMIT=1500 REDUCE_LIMIT=900 bash run.sh <work folder> clusters`.
This was only tested with programs that sleep. If the driver does not free the GPU from a kernel that never ends, the stopped program stays there: then somebody must look (`nvidia-smi`).

**What was tested.** The whole step ran on an RTX 5050 with `TOKENS=65536`, one start of everything (`ROUNDS=1`), and ended COMPLETE in 10 minutes, with all outputs right: 98 to 116 s for one compare run, with the GPU time as long as without it, and 51 s for one timed run of `clusters_reduce`. Other programs used the GPU at the same time, so these are no
times of a day. Every byte of the multicast arrived there too, but at 1/320 to 1/1250 of the rate of the best load by every block alone: that GPU has no such instruction and the compiler calls a routine of the driver. So these rates say nothing about a data-center GPU.
An older version ran there one more time with the full 262,144 tokens, in a work folder without input files. The files that the step wrote have the checksums of the RTX 4090 record, all outputs were right, and the two compare runs
took 53 s (D 64) and 87 s (D 128), with a quarter of today's timed calls. That run ended NOT COMPLETE, because a compiler from other work ran beside both compare runs, so its times do not count. In `reduce` all rows were right for every N, and NVIDIA's `ncu` named the same clusters as `clusters_launches.csv` for all 224 kernels. On that GPU the clusters make `ReduceDPP` slower: 1.21, 1.36, 1.52 and 1.39 times
the time of `reduce` (clusters of 2, 4, 8, and one for each crop), while their controls take 1.01 and 1.02 times. By the driver's count it can run 140 of these blocks at a time, but only 40 in clusters of 2 or 4 and 32 in clusters of 8. For sm_90 the programs are only compiled.

`CLUSTERS="probes"`, `CLUSTERS="compare"` or `CLUSTERS="reduce"` runs one part, `CLUSTERS=build` only compiles.

**The part `reduce`.** It is the row `fkl` of E20: N crops of 280 x 280 of one frame, each resized to 224 x 224 and reduced to five statistics, in one kernel. The library is not changed. A row is another policy, which is a template parameter of `ReduceDPP`:

| row | blocks of a crop | how they meet |
|---|---|---|
| `reduce` | by the library's rule, 13 or more, with at most 4,096 elements each | in device memory. This is the printed row, without clusters |
| `clusters_2`, `clusters_4`, `clusters_8` | by the same rule with at most 3,136 elements, so 16 or more | clusters of 2, 4 or 8 blocks: first in shared memory, then the clusters in device memory |
| `blocks_3136` | the same as these three | in device memory: their control, without clusters |
| `cluster_per_crop` | 8, with 6,272 elements each | one cluster for each crop, only in shared memory |
| `blocks_8` | the same 8 | in device memory: its control, without clusters |

With 4,096 elements 13 blocks would be rounded up to 14 or 16, and the added blocks would only hold their places. With 3,136 there are 16 full blocks from N = 50 on, on every GPU that we calculated (20, 144, 148 and 160 multiprocessors).
At small N some clusters still have empty blocks, and the last table of `clusters.md` names them.

Every row ran in turn with `reduce`, and the first tables have these ratios: **below 1 the row is faster.** The answer follows a rule that was fixed before there was any number of a data-center GPU: clusters help `ReduceDPP` on this GPU if one of the four cluster rows has a geometric
mean over the 16 N of the whole call below 1, by more than its five starts differ (the largest minus the smallest of the five), **and** if the same holds against its control. For this second condition every start gives one value: the geometric
mean of row / `reduce`, divided by the one of control / `reduce`. The gain of a row that is faster than `reduce` but not than its control can come from the number of its blocks, so it does not count, and the log says so.
The log gives the numbers of both conditions and the answer, which has three forms:

- **CLUSTERS HELP on this GPU**, with the rows. If other rows could not be judged, the same line names them.
- **no**, only if all four cluster rows were judged.
- **OPEN**, in every other case, with the reason for each row. Then the record does not answer the question.

A row is judged if the driver's record proves its clusters, and if the row, its control and `reduce` have no wrong value in any start and all times of the whole call in all five starts at all 16 N.
The log also names the N where a judged row is faster only there. The second tables compare each cluster row with its control at every N: this is what the clusters alone do.
If a control is faster than `reduce` too, a part of the gain comes from the number of the blocks. The rest can still come from the clusters, and the second tables show it.
At N = 1 `cluster_per_crop` and `blocks_8` have 8 blocks where `reduce` has 98 (80 on an RTX 5050): they lose there because of the number of the blocks.
The library asks the driver in every call with clusters how large a cluster can be. That is time of the CPU: it is in the whole call and not in the GPU time. So a row can win in the GPU time and lose in the whole call.

**The proof of the clusters** does not come from the program: CUDA loads `clusters_launches.cpp` into the start `reduce/check`, which times nothing, and it writes the driver's record of every kernel into `clusters_launches.csv`.
`clusters_table.py` compares this record with what each row must have. A row that ran in other clusters than its name says is in no table. Without this record the four cluster rows are in no table and nobody can judge them; the three rows without clusters stay.
Another program beside `reduce/check` does no harm, because this start times nothing.
The GPU time is the one of all other steps: the same library, compiled from the folder of `rows`.

## Before anything is published

The profiler reports hold the machine's name. The CSV files and the logs of `run.sh` do not, but they hold the path of the work folder. So give that folder a neutral path ("Over SSH" above).
