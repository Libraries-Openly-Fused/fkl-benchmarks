# One day on a rented GPU with tensor memory (B300, sm_103a)

Everything runs in one work folder, without root, without a password and without a credential. The programs get a home folder of their own in it. All repositories are public.

## The calls of the day

In this order. Every line is one complete call from our computer: it needs no terminal on the machine and starts from nothing. "Over SSH" below says what `b300` and `day` stand for: choose the folder `day` before the first call. The minutes are for the B300 and calculated ("The day in one table").

**1. Look** (1 minute). This leaves nothing on the machine but the empty folder. "The first half hour" below says what to do with the result:

    ssh b300 'mkdir -p day && cd day && sh -s' < remote-package/machine-check.sh

**2. Does a program go on without the connection?** (2 minutes) Some machines end everything of a user after the last logout. Start a small one, close all connections, wait a minute, look again. It has to say 1:

    ssh b300 'nohup setsid sleep 600 > /dev/null 2>&1 < /dev/null &'
    ssh b300 'pgrep -fxc "sleep 600"'

**3. Get the package** (1 minute). The second line shows its commit. It has to be the one that the coordinator named before the day:

    ssh b300 'cd day && git clone --depth 1 -b remote-package https://github.com/Libraries-Openly-Fused/fkl-benchmarks.git'
    ssh b300 'git -C day/fkl-benchmarks rev-parse HEAD'

**4. The downloads** (15 minutes at 8 MB/s). The second line says how far they are. They are ready when it shows ALL READY. If it says ENDED without that, make the first call again: finished items are kept.

    ssh b300 'cd day && { nohup setsid bash fkl-benchmarks/remote-package/fetch.sh w >> fetch.out 2>&1 < /dev/null & }'
    ssh b300 'tail -n 5 day/fetch.out; flock -n day/w/state/fetch.lock true && echo ENDED || echo RUNS'

**5. The first call** (15 minutes). It comes back at once, and the steps go on without the connection, as in every call below that starts steps:

    ssh b300 'cd day && { nohup setsid bash fkl-benchmarks/remote-package/run.sh w machine build inputs smoke b4test >> run.out 2>&1 < /dev/null & }'

**6. `pipebuild` beside it** (8 minutes):

    ssh b300 'cd day && { nohup setsid bash fkl-benchmarks/remote-package/run.sh w pipebuild >> build.out 2>&1 < /dev/null & }'

**7. The status.** After a start wait ten seconds before you ask for it. If the new call does not appear in `day.log` then, `ssh b300 'tail day/run.out'` says why.
The first line shows the end of the log and says whether the steps still run, the second one the same for `pipebuild`. The third one shows every call with its variables, every step with its result, and the reasons if something failed or is missing. The last one
only comes back when the steps have ended (if the connection is lost, make the call again), and shows one line for each step:

    ssh b300 'tail -n 5 day/w/records/day.log; kill -0 $(cat day/w/run.pid) 2> /dev/null && echo RUNS || echo ENDED'
    ssh b300 'tail -n 5 day/build.out; kill -0 $(cat day/w/pipebuild.pid) 2> /dev/null && echo RUNS || echo ENDED'
    ssh b300 'grep -E "== |NOT |STOP|WRONG|FAIL|exit [1-9]" day/w/records/day.log'
    ssh b300 'tail --pid=$(cat day/w/run.pid) -f /dev/null; tail -n 15 day/run.out'

**8. The output of the two tests for AMD,** as soon as `b4test` has ended. One file with everything (after a repeated step the folder is `b4test-1`):

    ssh b300 'cd day/w/records/b4test && tail -n +1 console.txt test-*/stdout.txt test-*/stderr.txt' > b4test.txt

Lines such as `Success!! (... 17408 of 18432 values are wrong ...)` are right: these tests imitate a wrong machine and must find its wrong values.

**9. The second call** (186 minutes: 90 up to the first `pack`, 160 up to the end of `gputime`), when the first one has ended. If a test of `b4test` failed, the calls after this one come in its place ("After a failed test").
Before the next call, whichever it is, look whether a program was stopped by its time limit. The first line shows its name and where it was, or `none`. The second one, with the name in place of `PROGRAM`, gives it one more chance: only after its first stop, never after a second one. Then it starts again in every later step, and `smoke` is not repeated for it:

    ssh b300 'grep -rs . day/w/stopped || echo none'
    ssh b300 'rm day/w/stopped/PROGRAM'

Then the call:

    ssh b300 'cd day && { nohup setsid bash fkl-benchmarks/remote-package/run.sh w b4 check timed pack gputime ncu pipelines pack >> run.out 2>&1 < /dev/null & }'

**After a failed test** of `b4test` these calls come in place of call 9. The first one starts at once, while AMD reads (26 minutes). `check` has to run before the others:

    ssh b300 'cd day && { nohup setsid bash fkl-benchmarks/remote-package/run.sh w check pipelines >> run.out 2>&1 < /dev/null & }'

When it has ended and AMD's word is there, comes one of the others (each about 160 minutes, calculated). `b4-day-tuning.md`, section 1, says what each failure means. **AMD's word is enough, and it comes through the coordinator.** It names one of these calls. Then go on with call 10.

Only lines 46 to 53 of the first test failed:

    ssh b300 'cd day && { B4_GO=1 nohup setsid bash fkl-benchmarks/remote-package/run.sh w b4 timed pack gputime ncu pack >> run.out 2>&1 < /dev/null & }'

List A:

    ssh b300 'cd day && { B4_GO=1 B4_ROWS="fkl_tmem_fp8,fkl_tmem_bf16,fkl_tmem_fp8_scalar,fkl_tmem_bf16_scalar|fkl_tmem_fp8_kv64,fkl_tmem_bf16_kv64,fkl_tmem_bf16_kv128,fkl_tmem_fp8_scalar_kv64,fkl_tmem_bf16_scalar_kv64,fkl_tmem_bf16_scalar_kv128" nohup setsid bash fkl-benchmarks/remote-package/run.sh w b4 timed pack gputime ncu pack >> run.out 2>&1 < /dev/null & }'

List B:

    ssh b300 'cd day && { B4_GO=1 B4_ROWS="fkl_tmem_fp8_scalar,fkl_tmem_bf16_scalar|fkl_tmem_fp8_scalar_kv64,fkl_tmem_bf16_scalar_kv64,fkl_tmem_bf16_scalar_kv128,fkl_tmem_fp8_scalar_pack4,fkl_tmem_fp8_scalar_kv64_pack4" nohup setsid bash fkl-benchmarks/remote-package/run.sh w b4 timed pack gputime ncu pack >> run.out 2>&1 < /dev/null & }'

List B without the two `_pack4` rows:

    ssh b300 'cd day && { B4_GO=1 B4_ROWS="fkl_tmem_fp8_scalar,fkl_tmem_bf16_scalar|fkl_tmem_fp8_scalar_kv64,fkl_tmem_bf16_scalar_kv64,fkl_tmem_bf16_scalar_kv128" nohup setsid bash fkl-benchmarks/remote-package/run.sh w b4 timed pack gputime ncu pack >> run.out 2>&1 < /dev/null & }'

List C:

    ssh b300 'cd day && { B4_GO=1 B4_ROWS="fkl_tmem_fp8_sum,fkl_tmem_bf16,fkl_tmem_fp8_scalar_sum,fkl_tmem_bf16_scalar|fkl_tmem_bf16_kv64,fkl_tmem_bf16_kv128,fkl_tmem_fp8_sum_pack4,fkl_tmem_fp8_scalar_sum_pack4,fkl_tmem_bf16_scalar_kv64,fkl_tmem_bf16_scalar_kv128" nohup setsid bash fkl-benchmarks/remote-package/run.sh w b4 timed pack gputime ncu pack >> run.out 2>&1 < /dev/null & }'

The fallback, whose own two tests run first. If one of them fails, `b4` waits again, and AMD gets the output (call 8):

    ssh b300 'cd day && { B4_VERSION=fallback nohup setsid bash fkl-benchmarks/remote-package/run.sh w b4test b4 timed pack gputime ncu pack >> run.out 2>&1 < /dev/null & }'

**10. Copy the archive of the first `pack`** while `gputime` runs, without the large one, which comes home in 12 and 15. The last line has to say OK for every archive:

    rsync -a --partial b300:day/w/records-* . --exclude='*-large*'
    sha256sum -c records-*.sha256

**An archive may be copied while `gputime` or `ncu` runs,** because the GPU time does not depend on the CPU, **or when no call runs. Never during `timed`, `pipelines`, `printed` or `clusters`.** If a copy is not ready before `pipelines` begins, stop it: the same line goes on later where it was,
also after a lost connection. `scp` in place of `rsync -a --partial` does it too, but starts again.

Tell the coordinator that this archive is at home. **Call 12 waits for the answer whether there is a second round.** If there is no answer ten minutes after the end of the second call, start call 12.
**This does not hold after a STOP:** then "If the script stops" below says what comes next.

**11. The second round** (186 minutes), only on the word of the coordinator, which is yes or no. Nobody chooses rows: these are the nine of call 9 and the five that `b4` can add. If only lines 46 to 53 of the first test failed, `B4_GO=1` stands before this list.
After a call with list A, B or C, or with the fallback, its variables stand here instead, because these have all their variants already:

    ssh b300 'cd day && { B4_ROWS="fkl_tmem_fp8,fkl_tmem_bf16,fkl_tmem_fp8_scalar,fkl_tmem_bf16_scalar|fkl_tmem_fp8_kv64,fkl_tmem_fp8_pack4,fkl_tmem_fp8_kv64_pack4,fkl_tmem_fp8_scalar_kv64,fkl_tmem_fp8_scalar_pack4,fkl_tmem_fp8_scalar_kv64_pack4,fkl_tmem_bf16_kv64,fkl_tmem_bf16_kv128,fkl_tmem_bf16_scalar_kv64,fkl_tmem_bf16_scalar_kv128" nohup setsid bash fkl-benchmarks/remote-package/run.sh w b4 timed pack gputime ncu pack >> run.out 2>&1 < /dev/null & }'

Its archives come home as in 10. The word can also be to repeat steps that something disturbed. Then the variables are those of the call that is repeated.

**12. `printed`** (157 minutes, perhaps up to 175, and 30 more after a second round), with a `pack`. For every row of FKL the newest `b4` that had this row counts, so it comes after the second round. Copy its archive (as in 15) before `clusters` starts: the kernels of `clusters` wait for each other, and if one hangs the GPU or the machine, `printed` is at home already:

    ssh b300 'cd day && { nohup setsid bash fkl-benchmarks/remote-package/run.sh w printed pack >> run.out 2>&1 < /dev/null & }'

**13. `clusters`** (34 minutes):

    ssh b300 'cd day && { nohup setsid bash fkl-benchmarks/remote-package/run.sh w clusters >> run.out 2>&1 < /dev/null & }'

**14. The last `pack`** (1 minute):

    ssh b300 'cd day && { nohup setsid bash fkl-benchmarks/remote-package/run.sh w pack >> run.out 2>&1 < /dev/null & }'

**15. Copy the newest pair of archives.** Every `pack` holds everything so far, so at the end only the newest pair is needed. In place of `TIME` put the time in the first name that the first line shows (without a large archive the two names can have different times):

    ssh b300 'cd day/w && ls -t records-*.tar.gz | head -n 2'
    rsync -a --partial b300:day/w/records-TIME* .
    sha256sum -c records-TIME*.sha256

After the last `pack` one more line. It brings home what is complete in no archive: the outputs of the calls, and `day.log` with its end:

    rsync -a --partial b300:day/*.out b300:day/w/records/day.log .

**16. The end of the day.** The machine is given back only when all of this is true:

- the last `pack` is ok, its pair of archives is at home, and `sha256sum -c` says OK for both;
- both are unpacked at home, and `SHA256SUMS` is right in every step folder (a step that was stopped has none). This says it for every folder, then for the large files, and then shows the calls and steps:

      mkdir day-TIME && for a in records-TIME*.tar.gz; do tar -xzf $a -C day-TIME; done
      cd day-TIME && for d in records/*/; do ( cd $d && sha256sum -c --quiet SHA256SUMS && echo "$d OK" ); done; sha256sum -c large-files.txt; grep "== " records/day.log

- `day.log` names every step, except those that the coordinator's word left out;
- the coordinator has written that the record is complete.

Nothing is deleted on the machine before that word. Then ask the owner whether our folder has to go. Without an answer it stays. Questions to the owner go through the coordinator.

## If you take over from somebody

The status (7) says whether steps still run, and **nothing is started while it says RUNS.** The newest line `== call` in `day.log` has the steps and the variables of the last call, and the line `== end of the call` its exit code; if that line is missing and nothing runs, the machine was perhaps started again.
A step is finished if it has a line `== <step>: ok`. After NOT COMPLETE the lines before it say what is missing. Then go on with the first step that has no result.
Variables belong to the call in whose line they stand, so the next call does not take them from the last one: it stands in the list above, or in the words of the coordinator. If neither says it, ask the coordinator. `HOSTCXX` and `GPU` stay the same in all calls of the day, and so does `B4_VERSION=fallback` from the call on that names it first.

## What the package has

The package is the folder `remote-package` on the branch of the same name of fkl-benchmarks (call 3); the whole clone takes 554 MB on the disk, 90 MB of them in `.git`. The machine needs git, curl, tar, xz, make
and a g++ of version 11 to 16 with its gcc. If the default g++ is another one, `HOSTCXX=g++-14` names one, at every start of `run.sh`: each compiler has build folders
of its own, and a step runs only the programs of the named one and says so in its log. **The path of the work folder must not contain a space**: both scripts stop then.

"The first half hour" below says what to do if the check of the machine finds something.

1. **Machine:** `sh machine-check.sh` says whether the machine fits (GPU, driver, free disk, cores, other users of the GPU, whether we could reset a GPU ourselves). It changes nothing and tries nothing.
2. **Downloads, first and in parallel:** `bash fetch.sh <work folder> [MB/s]` prints the size and the expected time of every item, then fetches all of them side by side. Every item has a fixed version, and
   every file a SHA-256. A file with a wrong hash is deleted and reported. Run it again after a failure: finished items are kept. 30 GB of free disk are needed: 20 GB after the
   downloads and `pipebuild` (measured), about 5 GB for the inputs, the other builds, the records and their archive, and 5 GB of reserve. The CUDA toolkit comes as
   NVIDIA's archives, which are only unpacked: no installer runs.
   FlashInfer 0.7.8 gets an environment of its own (`venv-flashinfer`, 56 packages in `flashinfer-<CPU>.lock`). Of these only 17 are new, 147 MB; the others are the files of `venv`. Nothing else needs it: if it fails,
   the other items are ready all the same, and `FLASHINFER=0` leaves it out.
   A toolkit that is already on the machine can be used with `CUDA_READY=<folder>`, at every start; it is only read. Both scripts stop at a link in the work folder and at a folder that they did not make, so nothing outside is ever changed (`test-links.sh` tests this).
3. **The day:** `bash run.sh <work folder> <steps>` runs these steps. Each one has its own folder with a log, the state of the GPU and checksums, so the day can be cut after any of them. Without names all of them run in this order. On the day we
   make **two calls**, first `machine build inputs smoke b4test`, then `b4 check timed pack gputime ncu pipelines pack`, because AMD reads the output of `b4test` between them ("The order after the first steps" below).

| step | what it gives |
|---|---|
| machine | what the machine has, without host names, addresses or serial numbers |
| build | the programs and the library for the GPU times, with every log (about 3 minutes with 16 jobs; the build in `b4test` about 2). `precision.py` proves from the machine code in which precision each FKL and CUTLASS row computes. If a kernel does not fit the name of its row, the script stops |
| inputs | the input files; the bf16 ones must have the checksums of the RTX 4090 record |
| smoke | one small case of every program, with a check of its output. Before FlashInfer's, its modules are compiled, every row is called once, and its 16 kernels on tensor memory are compared with those that AMD compiled for this GPU before the day. Another kernel stops nothing: send what the log names to AMD. A program that fails here costs only its own rows. Then every program runs once more, with the GPU time |
| b4test | FKL's attention on tensor memory: the build must have the examined machine code, then its two tests, on the measured GPU or on the one that `B4_GPU` names (only a GPU that is ours). Last comes the build of FKL's second program, the one with the affine step for `printed`: if it fails or has another machine code, only its rows go out. **Send the output of both tests to AMD at once.** Then the smoke programs run again: if one that was right in `smoke` is not right now, the script stops before any timed run and names it ("If the script stops" below) |
| b4 | FKL's attention on tensor memory: which of its rows are right? The four main rows in three rounds, then each variant alone, so that a bad row takes only itself away. None of its times is printed. `b4-day-tuning.md` has the rules. `B4_ROWS="row,row\|row,row"` names other rows (main rows, then the others; in the shell without the backslash). After a failed test the step waits for `B4_GO=1`. `B4_VERSION=fallback` runs `b4test`, `b4`, `timed`, `gputime`, `ncu` and `printed` with the fallback version (`printed` has no affine rows on tensor memory then), and each of these calls has to name it; we choose that, never the script. Then the smoke programs run again |
| check | is another plan of a library faster than its own choice? Three passes, no result by itself: its file of choices adds the rows `*_alt` to the later steps. A plan with a wrong output in any pass is not chosen: the log names it, and the step ends NOT COMPLETE |
| timed | the comparison, more than an hour (calculated): the rows of FKL that passed `b4` and all rows of the libraries, in turn, FlashInfer's own choice and its kernels on tensor memory too, five starts of every program, each one checked for wrong outputs. A missing row of FKL is named, and the step ends NOT COMPLETE. If FP8 or bf16 has no row, `timed`, `gputime` and `ncu` do not start; `B4_ROWS=none` runs the libraries alone. |
| gputime | the same starts once more, with the time that the GPU alone needs for a call ("Two times for every row" below). Its table `every-row.csv` has both times of every row |
| ncu | registers, occupancy and instruction types of every row, FKL's on tensor memory too |
| pack | all records so far, except the files above 100 MB, in `records-<time>.tar.gz`, and those files in `records-<time>-large.tar.gz`, each with its `.sha256`. **The first one goes home first**; `large-files.txt` in it names what is in the second one, with checksums. Both have to come home, and both unpack into the same folder. Every `pack` holds everything so far: at the end only the newest pair is needed. The large archive comes home before `clusters` and after the last `pack` |

**A program that fails costs only its own rows.** If a program is not there, crashes, reaches its time limit or computes wrong, the log names it, the step ends NOT COMPLETE, and the rows of all other programs are in the tables.
- **Wrong outputs:** a row and point that was wrong in one of the five starts of the whole calls is in no table, not in those of the GPU times either, and the log names it: NOT IN THE TABLES, NOT IN THE GPU TIMES. If it was wrong only with the GPU time, it is not in the tables of `gputime`, and those of `timed` stay as they are.
  Then the log says WRONG ONLY WITH THE GPU TIME: send this line to the coordinator. The whole calls of these rows are not used before the coordinator has decided. The same holds for the two halves of `printed`. A program without five complete starts is left out as a whole, but one that only crashed in `timed` keeps its GPU times.
- **Time limits:** every program has one of about four times what it needs, 20 minutes at most (`LIMITS` in `run.sh`). After a stop by its limit it does not start again in this step. After a stop
  in `smoke`, `timed` or the first five starts of `printed` it does not start in a later step either: `<work folder>/stopped/<program>` says where it was, and `rm` of this file lets it start again. **After the first stop of a program remove its file before the
  next call, so that it gets one more chance. After a second stop leave it.** In the other steps, and for FKL's programs on tensor memory, a stop counts only for the step itself. A program that the system kills (exit 137 before its limit) is not a stop but a crash.
  A library that hangs only with the full configurations can cost more, because a stop in `check` does not count for `timed`: cuDNN's and flash-attention's Python program 40 minutes. Nor does a stop with the GPU time count for a later step.
  FKL's program on tensor memory has 21 minutes with nine rows, and 31 with the 14 of the second round.
- **Two exceptions end more than a program:** without `e16_attention_cu` there are no input files, so the day ends at `inputs`. And if the machine code of a kernel does not fit the name of its row, the script stops.

**If the script stops** after FKL's kernels (`STOP: after FKL's kernels on tensor memory ...`, in `b4test`, `b4`, `gputime` or `printed`), a program that was right in the newest step `smoke` is not right any more: perhaps FKL's kernels left the GPU in a bad state.
1. Send the line to the coordinator.
2. Start `pack` (call 14). It starts nothing on the GPU. Bring that archive home (call 10). After a STOP in `gputime` AMD needs `gputime/first-tmem` from it.
3. Nothing else starts, and above all not `smoke`: the check compares with the newest `smoke`, so a repeated one makes the new failure a known one.

After a STOP in `b4test`, `b4` or `printed` nothing more starts without the word of the coordinator, which has the next calls in full.

**After a STOP in `gputime`** come these five calls, each one when the one before it has ended. The word of the coordinator is normally yes. If there is no answer ten minutes after the archive is at home, start with the first one.

The first (5 minutes). Go on after it only if every program is right that was right in the first `smoke` of the day: the third line of call 7 shows what failed in each of the two. If not, nothing more starts without the word:

    ssh b300 'cd day && { nohup setsid bash fkl-benchmarks/remote-package/run.sh w smoke >> run.out 2>&1 < /dev/null & }'

The second (88 minutes), without `pipelines` if it has run already. If the stopped call had `B4_GO` and `B4_ROWS`, they stand before `nohup` here and in the fifth call too:

    ssh b300 'cd day && { TMEM_GPU_TIME=0 nohup setsid bash fkl-benchmarks/remote-package/run.sh w gputime pipelines pack >> run.out 2>&1 < /dev/null & }'

The third. Copy its archive before the fourth, as in call 12:

    ssh b300 'cd day && { TMEM_GPU_TIME=0 nohup setsid bash fkl-benchmarks/remote-package/run.sh w printed pack >> run.out 2>&1 < /dev/null & }'

The fourth:

    ssh b300 'cd day && { nohup setsid bash fkl-benchmarks/remote-package/run.sh w clusters >> run.out 2>&1 < /dev/null & }'

The fifth, with the last `pack`. Then go on with call 15:

    ssh b300 'cd day && { nohup setsid bash fkl-benchmarks/remote-package/run.sh w ncu pack >> run.out 2>&1 < /dev/null & }'

**If all FP8 rows of the libraries miss the check input by the same amount** (for example 0.515625, should be 0.57872), no library is at fault: the GPU loses small products, as the RTX 4090 does. The day goes on. For FKL's rows
there is list C (after call 9). The tables of the day are without these rows of the libraries, but all times are in the record, and the tables are made again at home, in a copy of the record.

**Two times for every row.** On a fast GPU a short call can end before the CPU has started the next one, and then the time of the call is the one of the CPU. So every row gets two times, each one the mean of 100 repetitions:
- **the whole call**, in `timed` and in the first five starts of `printed`. No profiler is in these programs. They also say how long the CPU needs to start a call (`tables/start-times.csv`);
- **the GPU time**, in `gputime` and in five more starts of `printed`: the same programs with the same rows and the same checks. It is the time in which at least one GPU operation of the call runs. If no two of them overlap, that is the sum of their durations.
  The library `e16_gpu_time` gets the start and the end of every operation from CUPTI, which is part of the CUDA toolkit. If operations of a row overlap, its note in the CSV says how much.
  **A few rows that were measured again are normal, and nobody stops the day for them.** Now and then CUPTI loses a record without saying so (seen on an RTX 5050, the cause is not known, and it cannot be switched off). Then the program measures the row again at once, up to three attempts in all.
  The note of the row has the reason, the row counts like any other, and the log says how many there were (`GPU TIMES: 2 rows measured again`). A row that still has no GPU time after that in one of the five starts is not in the tables of the GPU times, and the log names it.

In a start for the whole call the Python programs leave the columns `kernels`, `kernel_facts`, `block_q`, `block_kv` and `num_warps` of their CSV files empty, because no profiler runs there. The starts for the GPU time fill them, and `gpu_operations_per_call` in the table below comes from there.

`gputime/tables/every-row.csv` has one line for every row and point: the whole call, the GPU time, the start of a call, and the GPU operations per call. **The paper takes its times from this table, and its speedups from `timed/tables/speedups.csv` (whole call) and `gputime/tables/gpu-speedups.csv` (GPU time).** There each speedup is the mean of 100 ratios.
Nobody may divide two times of `every-row.csv`: that gives another number. Its last column says in how many starts the library ran another plan than
in the start of the whole calls with the same number: some libraries choose again at every start. The log names such rows, and it is no error. `check` compares the plans by the GPU time too.

If the GPU time of a row is longer than its whole call, it is no error. Nobody repeats anything for it, and nobody has to look for a reason on the day.
CUPTI adds code to every kernel that it records, so a recorded kernel runs a little longer. How much cannot be calculated in advance: on an RTX 5050 it was up to about 4 us per call in attention rows with one kernel, and more in rows with
several kernels or with a simple memory kernel. NVIDIA's documentation expects it above all in short kernels with many thread blocks, but in our test it did not simply grow with the number of blocks.
The two times also come from different starts, so a small difference is chance.
**Every row keeps its measured time**, on every GPU. A speedup of GPU times always has GPU times on both sides. For a call of a few microseconds look at both times.

**If CUPTI gives no GPU time** for a program, only its GPU times are lost, and the others go on. `smoke` tries it with every program. The step ends NOT COMPLETE, the log names the program: **ask the coordinator.** A program that fails with CUPTI in `smoke` does not start with it in a later step, until `smoke` has run
again. If cuDNN's Python program is one of them, `check` compares the plans by the whole call, and the log says so.
Nobody could run FKL's kernels on tensor memory with CUPTI before the day. So they get no GPU time before `timed` is complete, and then one small case runs first. If it fails, their GPU times go out of the step, and the smoke programs run again before the others go on, as after `b4`.
`TMEM_GPU_TIME=0`, only in the calls after a STOP or on the word of the coordinator, leaves them out from the start: `gputime` and `printed` then end NOT COMPLETE, as wanted, and NO GPU TIME names these rows.

**FlashInfer** 0.7.8 has seven rows (`pytorch-attention/e16_flashinfer_b300.md` in fkl-benchmarks): its own choice, and its two kernels on tensor memory. Six run in `timed`, `gputime` and `ncu`, the one with the affine step in
`printed`; its counterpart is `flashinfer_tmem_bf16` for D 64 and `flashinfer_tmem_bf16@modular` for D 128, both in `timed`. `flashinfer_fp8`, the library's own choice for FP8, is always refused by the library: it has a message and no time.
Nothing else needs FlashInfer. `FLASHINFER=0` before `run.sh` leaves it out.

**100 repetitions.** Every time that the paper could print is the mean of 100 repetitions: five starts of the program (`run1` to `run5`) with 20 repetitions of every row. The order of the programs changes from start
to start, and one run before the first start warms the GPU (`heat-up`, not used). This holds for `timed`, `gputime`, `printed` and `pipelines`.
The parts `compare` and `reduce` of `clusters` have the same 100 repetitions, but no such run before the first start: each start warms the GPU itself, with 500 ms of calls before the first times of every configuration (`compare`) or of every pair
of rows (`reduce`). Every single repetition is in a file `*_repetitions.csv`.
A speedup is the mean of 100 ratios, each one of two values with the same start and the same number of the repetition. `tables.py` makes the tables at the end of a step, with the script that makes the
printed ones (`scripts/repetitions_tables.py` of fkl-benchmarks): `tables/times.csv` and `tables/speedups.csv` in the record, where `tables/compared.csv` lists the comparisons. In the attention every row is compared
with each row of FKL that does the same work; of two rows of FKL the variant is on top. `python3 tables.py <record> 5 "<name of the GPU>" <work folder>/fkl-benchmarks` makes them again, with the record of the whole calls as a fifth argument for one with GPU times. **Do this only in a copy of the record:** it writes over the tables, and then the checksums of the step no longer fit.

One more step only runs when it is named, `printed` (about 157 minutes): the three cases of the paper's E16 (attention alone, then o * a + b, K and V stored in FP8) with FKL, cuDNN, CUTLASS's
example 77 and flash-attention 4, all products in bf16. For K and V stored in FP8 it also has cuDNN's own kernels, which convert them inside: `cudnn_fp8kv_python` is what cuDNN chooses by itself (only D = 128),
`cudnn_fp8kv_bi_python` its kernel for both D, which a graph has to ask for with the note BATCH_INVARIANT. FKL's rows `mma_int8kv_separate` and `mma_fp8kv_separate`
are the separate step made with the library itself: it converts K, then V, to bf16 and then runs the attention, three kernels per call.
On tensor memory FKL has the case o * a + b in bf16 (`e16_tmem_affine_cu`, folder `tmem_affine`): once with the step inside the last operation of the attention, and once as a second kernel. These rows follow
the bf16 rows that passed `b4`, so nobody has to choose them on the day; `B4_ROWS=none` leaves them out. Their heat-up is their check: a wrong row takes only itself away, and a program that hangs or crashes only its own rows.
The last section of `b4-day-tuning.md` has the rules. After the step the smoke programs run again. `printed` and `clusters` run, unless the coordinator has said before the day that one of them stays out.

`bash run.sh <work folder> check timed` runs only these two steps. A repeated step gets a new folder, nothing is overwritten. A failed step does not stop the others, except where the table says so, but `run.sh` ends with exit code 1, and a row that a
library refuses says so in its CSV. `records/day.log` has every line of the day, and what every call was given.

## The day in one table

What each step gives, how long it takes, and what is lost without it. The minutes are for the B300 and **calculated**: nothing has run there yet. They come from the official runs on the RTX 4090, from tests
on an RTX 5050, and for `check` from kernels that were compiled for the B300 without having one. A start with the GPU time is calculated as long as one without it (measured: 0.97 of it, on an RTX 4090 and on an RTX 5050). A step that fails can cost more.

| step | minutes | what it gives | what it needs before it | what is lost without it | left out if time gets short |
|---|---|---|---|---|---|
| `fetch.sh` | 15 at 8 MB/s | all programs and libraries, 7 GB of downloads. No GPU needed | nothing | everything | never |
| `machine` | 1 | which GPU, driver and CPU it was | nothing | the description of the machine in the paper | never |
| `build` | 3 | the programs of the attention comparison | `fetch.sh` | all attention steps | never |
| `inputs` | 1 | the input data, the same as on the RTX 4090 | `build` | all attention steps | never |
| `smoke` | 5 | one small case of every program: does everything run and compute right, and does it get a GPU time? | `inputs` | no result, but an error then shows up an hour later | never |
| `b4test` | 5 | the tests of FKL's new attention for this GPU. AMD reads the output at once | `build` | FKL's rows in the comparison: `b4` and `timed` do not start without them | never |
| `b4` | 11 (16 if FKL needs its second variants) | which rows of FKL are right. No time of it is printed | `b4test`, `inputs` | the same: FKL's rows | never |
| `check` | 9 | the fastest setting of each library | `inputs` | the libraries run only with their own choice, so we could not say that we compared with their best | never |
| **`timed`** | **69** | **the comparison of the day: FKL against cuDNN, CUTLASS, flash-attention 4 and FlashInfer, with FP8 and with bf16. The time of the whole call** | `b4`, and `check` for the fastest settings | **the reason for the day** | never |
| **`gputime`** | **70** | **the same comparison with the time of the GPU alone, and the table with every row** | `timed` | **the numbers of the paper: for a short call the time of the whole call can be the one of the CPU** | never |
| `ncu` | 8 | registers, occupancy and instructions of each kernel | `b4` | the explanation, if a time is a surprise, and the proof of the precision while it runs | 4th |
| `pack` | 1 | everything so far in an archive that goes home | any step | nothing is lost, but the files have to be collected by hand | never |
| **the normal day** | **183** | | | | |
| `pipebuild` | 8 | the programs of the application pipelines. No GPU needed: it can run beside the steps from `machine` to `b4test` | `fetch.sh` | `pipelines` | 3rd, with `pipelines` |
| `pipelines` | 17 | the paper's preprocessing and reduction programs on this GPU: FKL against OpenCV, NPP and Thrust | `pipebuild` | the B300 in that section of the paper | 3rd |
| `printed` | 157, perhaps up to 175 (30 more if FKL's `_scalar` rows run too) | the three cases of the paper's attention section on this GPU: attention alone, with a step after it (FKL also on tensor memory), and with K and V stored in FP8. Both times | `build`, `inputs`, and `b4` and `timed` for FKL's rows on tensor memory | the B300 in that section of the paper | 2nd |
| `clusters` | 34 | do thread block clusters make FKL's attention faster on this GPU, and its ReduceDPP? | `fetch.sh` | the answer to these two questions. No other step needs it | **1st** |
| **the named steps** | **216** | | | | |
| **all of it** | **399, and 15 for the downloads** | | | | |

**How many hours we need.** The complete list with the downloads is 6 hours and 55 minutes. The machine waits for people only in the first half hour and after `b4test`, together about 30 minutes: **7 hours and 25 minutes**.
With a second round it is **11 hours**. If there are only 8, `clusters` goes out first, `printed` second, and then it is 7 hours and 20 minutes. The shortest useful day ends after `gputime` and a `pack`, with the waiting: **3 hours and 45 minutes**.

**The second round.** If other rows of FKL have to count (`b4-day-tuning.md`, section 5), `b4`, `timed`, `gputime` and `ncu` run again with all 14 rows that can count, and `pack` twice (call 11): 186 minutes. `printed` then takes 30 more.

**The order after the first steps, and what runs while people read**

1. `machine build inputs smoke b4test`, 15 minutes, with `pipebuild` beside them. AMD reads the output of `b4test`, and `b4` waits for the answer only if a test failed.
   If a test failed, do not let the machine wait: `check pipelines` need none of FKL's tests (26 minutes). Then comes one of the calls after call 9. AMD's word is enough, and it comes through the coordinator.
2. `b4 check timed pack gputime ncu pipelines pack` in **one call**, 186 minutes: 90 up to the first `pack`, 160 up to the end of `gputime`. Copy the archive of the first `pack` while `gputime` runs (call 10). Nothing else runs beside a timed step. At home people decide with the scripts which rows of FKL count, and whether a second round is needed.
3. **While people read the archive,** the same call goes on with `gputime`, `ncu` and `pipelines`, 96 minutes with the second `pack`. They do not depend on the decision, so the machine does not wait. `ncu` is cheap, and nobody can repeat it later without the machine.
4. The second round, only if it is needed: `b4 timed pack gputime ncu pack`, 186 minutes (call 11).
5. `printed`, 157 minutes, and 30 more after a second round. It comes after the second round, because for every row of FKL the newest `b4` that had this row counts.
6. `clusters`, 34 minutes. It answers two questions for later work.
7. `pack` once more, 1 minute, after each of these steps if possible.

**If time gets short,** `clusters` goes out first, then `printed`, then `pipelines`, then `ncu`, as in the last column of the table. `gputime` stays: it belongs to the result. The second round comes before all of them.

If FKL's tests fail and AMD has no quick answer, the machine does not have to wait: `check`, `pipelines` and `clusters` do not need them. `printed` runs too, but before `b4` it has no rows of FKL on tensor memory and ends NOT COMPLETE.
Start it before `b4` only if the day goes on without FKL's kernels (`B4_ROWS=none`) or with the fallback, which has no such rows (`B4_VERSION=fallback`).

## Over SSH

`b300` is the name of the machine in `~/.ssh/config` on our computer. On the machine everything is in one folder of the home folder, here `day`: the package in `day/fkl-benchmarks/remote-package`, the work
folder `day/w`. Pipes and `&&` belong inside the quotation marks, and the name comes directly after `ssh`. If the home folder is small, put the full path of another folder in place of `day`. Do the same if the login name is the name of a person: every record holds the path of the work folder.

**Start steps.** Variables stand before `nohup`, lists in double quotes, as in call 11. Never start `run.sh` plainly over SSH: it ends with the connection. Where this README, `b4-day-tuning.md` or a log says `bash run.sh <work folder> ...`,
write it in this form. After a failed test the complete calls stand after call 9. While steps run, a second start changes nothing: `run.out` then says that `run.sh` already runs. If it says so although the status says ENDED, a program was left over: the second line below ends it.

**Stop them on purpose.** The first line ends the script and the program on the GPU, and `day.log` says `stopped`. In `build`, `b4test` and `pipebuild` it can wait for a compiler: if the steps still run after ten seconds, the
second line (with the minus before the number) ends the compiler too. The step that was running has to be repeated, and gets a new folder. Look whether the GPU is free after it. For `pipebuild` the file is `pipebuild.pid`:

    ssh b300 'kill -TERM $(cat day/w/run.pid)'
    ssh b300 'kill -TERM -$(cat day/w/run.pid)'
    ssh b300 'nvidia-smi --query-compute-apps=pid,name --format=csv'

## The first half hour

**What we know about the machine** (2026-12-28). It has internet. It is only for us. The type of its processor is not known. We may use administrator rights, but only after a question to **the owner**, the person who rented
the machine: nothing is installed or changed outside our folder before the owner's answer, and we try nothing. The question names the exact command and what it changes.

The table has what `machine-check.sh` can say, and what we do then. The downloads and the builds can go on while a question is open, except where the table says stop: then nothing is started before the answer.

| what we see | what we do |
|---|---|
| no GPU of compute capability 10.3 | **stop, ask the owner**: it is another machine than agreed. `b4test` and everything of FKL on tensor memory is made for sm_103a |
| the driver is older than 580, or there is none, or `nvidia-smi` hangs, or `libcuda.so.1` is missing | **stop, ask the owner**: no program can run. An administrator has to install the driver |
| the GPU interconnect is not ready | ask the owner: an administrator has to start the Fabric Manager. If `smoke` works all the same, go on |
| MIG is on, or the compute mode is Prohibited | ask the owner: an administrator has to change it. Downloads and builds go on, nothing is timed before that |
| more than one GPU | go on. `GPU=<number>` before every `run.sh` names a free one, by its number in `nvidia-smi`, and always the same one. If `CUDA_VISIBLE_DEVICES` is set, somebody has chosen: take that number. The machine is only for us, so a second free GPU can take the tests of FKL: `B4_GPU=<number>` for `b4test` |
| another program uses the GPU | a surprise, because the machine is only for us: ask the owner whose program it is, and take another free GPU until then. We never stop it. Nothing is timed beside it |
| GPU counters only for administrators, or not known | go on **without `ncu`**, and ask the owner whether we may open them (the option `NVreg_RestrictProfilingToAdminUsers=0` of the NVIDIA kernel module, and the driver has to be loaded again: so before the first run, or after the last one). In `printed` only the part `ncu` at the end is then missing, and the step says NOT COMPLETE. No time depends on them |
| less than 30 GB free | (after the downloads the step `machine` can say this again: then 11 GB are enough) first another folder: the check shows the space of three others. With 25 to 30 GB go on **without `pipelines` and `clusters`**: `ONLY="toolkit uv env flashinfer cudnn929 rows b4 b4old cutlass frontend"` before `fetch.sh` (about 24 GB, calculated). With less: ask the owner |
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
| the small program of call 2 is gone after a logout | keep one connection open for the whole day (`ssh -N b300` in a terminal), and ask the owner whether the machine can let programs go on |
| inside a container | go on. Ask the owner whether the folder is still there after a restart of the container, and bring every archive home as soon as it may be copied (call 10) |

If the check says "MISSING: nothing", start `fetch.sh` at once, then the first call, `machine build inputs smoke b4test`.

**If the CPU is an Arm.** Nothing of this package ever ran on an Arm. What we know without one: every archive and every Python package for it downloads with its checksum, the folders and files that the scripts use are in them,
and the sources of the attention programs have no code that is only for x86. `fetch.sh` takes these downloads by itself. What can fail shows early in this order:

1. `fetch.sh`. If `toolkit`, `uv` or `env` fails, nothing works, because CMake and Python come with them. If `cudnn929`, `rows`, `cutlass` or `frontend` fails, `build` fails. If `npp`, `opencv` or `pipelines` fails, only the application pipelines are lost.
2. `machine build inputs smoke`, 10 minutes. It shows at once whether nvcc works with the C++ compiler, and whether FKL, cuDNN, CUTLASS, PyTorch and flash-attention 4 run and compute right. A program that fails here is left out of the
   comparison, and the others go on.
3. `pipebuild` beside `b4test`. OpenCV is the most likely one to fail: it is much code for the CPU, built from its sources, on an Arm without the libraries IPP and KleidiCV. They only make functions on the CPU faster, and the programs time functions on the GPU.
   If it fails, only `pipelines` is lost.
4. `b4test`. The GPU code should not depend on the CPU, but nobody has compared it. If a checksum is another one, AMD gets `kernels.tsv`, as always, and the tests say whether the kernels are right.

## A practice day

`REHEARSAL=1` before every `run.sh` makes a practice day on a GPU without tensor memory (compute capability 8.9 or 12.x, for example an RTX 5050), with the same steps and calls. The first one: `REHEARSAL=1 bash run.sh <work folder> machine build inputs smoke b4test`.
It sets `ARCH` for this GPU and `TOKENS=65536` by itself. The programs of the day are built and checked as on the day, then their stand-ins run: FKL's attention without tensor memory, with the rows `fkl_tmem_fp8` and `fkl_tmem_bf16` only.
The lists A, B and C need other rows, so a practice day does not have them. Of FlashInfer only the library's own choice runs, its rows say TEST, and `printed` is without it.
In `b4test` the tests cannot run completely there, so the step ends NOT COMPLETE and `b4` waits, as after a failed test on the day. On the day both outputs then go to AMD, the author of these kernels, and somebody waits for the answer. A practice day has nobody to ask, and
the answer is always the same: go on, with `B4_GO=1` and without `B4_ROWS`: `REHEARSAL=1 B4_GO=1 bash run.sh <work folder> b4 check timed pack gputime ncu pipelines pack`. CUTLASS's example 77 does not exist for such a GPU: `build` and what follows say so. Every line of the
logs, every step's folder, every table and the archives say REHEARSAL: **no number of it is a result**. On a GPU with tensor memory `run.sh` stops with this setting.

All steps belong to a practice day, in the order of "The calls of the day", with `REHEARSAL=1` before every `nohup`. "Stop, ask the owner" does not count there for the other kind of GPU, nor for a program of the desktop that does nothing.
Measured on an RTX 5050 (2026-12-30): 3 hours and 59 minutes in all: first call 9 minutes, second one 63 without `pipelines`, `pipelines` 19, `printed` 111, `clusters` 31.

## The application pipelines of the paper

Two more steps, `pipebuild` and `pipelines`, only run when they are named. They time the paper's preprocessing and reduction programs on this GPU, unchanged (fkl-benchmarks d118b42 with FKL 413df91), with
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
   second terminal while people read or test. It never runs beside a timed step: the later one waits. `CAP=10.3` names the compute capability on a machine without a GPU.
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
compute capability 10.3 either: they compile for it without a change, and that is all we know.

## Thread block clusters

One more step only runs when it is named: `bash run.sh <work folder> clusters`. It asks whether thread block clusters make FKL's attention with K and V stored in FP8 faster on this GPU. Two blocks of a cluster
can share the conversion of K and V. A data-center GPU can also load a tile once for all blocks of a cluster (multicast); no attention kernel of this package does that yet, and the step measures whether it
would be worth writing one.

Its last part asks the same about `ReduceDPP`, the reduction of the paper (E20 of the application pipelines): there a block of a cluster can read the result of another one from its shared memory, without device memory. It is independent of the
attention.

The step needs no other step, and four items of `fetch.sh`: `ONLY="toolkit uv rows clusters" bash fetch.sh <work folder>`. `rows` is only for the part `reduce`: without it that part is not built, the log says so, and the others run. The library comes at the two commits of `clusters-library.env`, which is the only place for them.

| part | what it does |
|---|---|
| build | makes the kernels from the sources of the library (`clusters_bodies.py`) and compiles four programs for the attention and one for `ReduceDPP`, every time, into the record folder. It checks that the library has exactly the named commits, that the machine code has the multicast instruction, and in which precision the kernels compute |
| probes | first `clusters_multicast.cu`: one load of a K and a V tile for 2, 4 and 8 blocks, against the same load by every block alone. Then `clusters_probe.cu`: which clusters form, how many blocks work at a time, the cost of a cluster barrier, the rate from block to block |
| compare | `clusters_compare.cu`: 17 rows with D 64 and 128, dense and causal, S 512 to 8192, five starts with 20 repetitions of every row: the library, the version before it, seven cluster kernels, five limits, and K and V in bf16 |
| reduce | `clusters_reduce.cu`: seven rows of `ReduceDPP` with N = 1 to 150 crops, five starts with the whole call and five with the GPU time, 20 repetitions each. Before them one start without times, in which the record of the driver shows the clusters that really ran |

**Checks before times.** The multicast probe compares every byte in every block before it times a row. In `compare` every real row must give the bits of the library, and the library must agree with bf16 K and V; a
row with a wrong output is not timed. The rows named `limit` leave out a part of the work, so their output is wrong on purpose: they show how much clusters could gain at most. The input files must have the
checksums of the RTX 4090 record; the step writes them if they are not there. In `reduce` every row gives five statistics for every channel of every crop, for all N and on two frames, and all of them must be equal to those of
the CPU before anything is timed. After the times of every pair the outputs of its last calls are compared once more. A row with one wrong value at any N is in no table.

**How to read it.** `clusters.md` in the record has the tables, `clusters.csv` the same numbers with the smallest and largest mean of one start. A ratio is time / time of the same repetition in the same process, and the tables show the mean of all 100:
below 1 is faster. Compare the cluster kernels with "library without the mask question", because they do not ask either whether a block-sparse mask skips a tile. Look first at the row "library without the mask question launched as
clusters" and at its column "blocks at a time": a GPU can run fewer blocks at a time when they are launched as clusters, and this alone costs time. An RTX 5050 runs 40 instead of 60 with D 64, and the same kernel
takes 1.05 to 1.28 times as long. The last line of the step says
COMPLETE or NOT COMPLETE, and the lines before it why.

**A run that does not end.** The kernels wait for each other, so a fault can make one wait for ever. A probe is stopped after 120 s, a compare run after 600 s and a run of `clusters_reduce` after 240 s, and after a stopped run the same program does not
start again. The step goes on with the other programs, ends NOT COMPLETE and names the run.
Slow or hanging? `stdout.txt` gets a line for every finished measurement: if the last one came shortly before the stop (compare the times of `stdout.txt` and `stopped.txt`), the run was only slow.
Then start the step again with more time, in seconds: `PROBE_LIMIT=600 COMPARE_LIMIT=1500 REDUCE_LIMIT=900 bash run.sh <work folder> clusters`.
This was only tested with programs that sleep. If the driver does not free the GPU from a kernel that never ends, the stopped program stays there: then somebody must look (`nvidia-smi`).

**What was tested.** The whole step ran on an RTX 5050 with `TOKENS=65536 ARCH=120` and ended COMPLETE in 31 minutes: 94 s and 101 s for one compare run, 51 s for one timed run of `clusters_reduce`, and 10 minutes for the whole part `reduce`. Every byte of the multicast arrived there too,
but at 1/320 to 1/1250 of the rate of the best load by every block alone: that GPU has no such instruction and the compiler calls a routine of the driver. So these rates say nothing about a data-center GPU.
An older version ran there one more time with the full 262,144 tokens, in a work folder without input files. The files that the step wrote have the checksums of the RTX 4090 record, all outputs were right, and the two compare runs
took 53 s (D 64) and 87 s (D 128), with a quarter of today's timed calls. That run ended NOT COMPLETE, because a compiler from other work ran beside both compare runs, so its times do not count. In `reduce` all rows were right for every N, and NVIDIA's `ncu` named the same clusters as `clusters_launches.csv` for all 224 kernels. On that GPU the clusters make `ReduceDPP` slower: 1.21, 1.36, 1.52 and 1.39 times
the time of `reduce` (clusters of 2, 4, 8, and one for each crop), while their controls take 1.01 and 1.02 times. By the driver's count it can run 140 of these blocks at a time, but only 40 in clusters of 2 or 4 and 32 in clusters of 8. For sm_103 the programs are only compiled.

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

Every row ran in turn with `reduce`, and the first tables have these ratios: **below 1 the row is faster.** The answer follows a rule that was fixed before there was any number of a B300: clusters help `ReduceDPP` on this GPU if one of the four cluster rows has a geometric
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
Nothing of this part is for the paper.

**The proof of the clusters** does not come from the program: CUDA loads `clusters_launches.cpp` into the start `reduce/check`, which times nothing, and it writes the driver's record of every kernel into `clusters_launches.csv`.
`clusters_table.py` compares this record with what each row must have. A row that ran in other clusters than its name says is in no table. Without this record the four cluster rows are in no table and nobody can judge them; the three rows without clusters stay.
Another program beside `reduce/check` does no harm, because this start times nothing.
The GPU time is the one of all other steps: the same library, compiled from the folder of `rows`.

## Notes on the rows and on publishing

**Rows of the libraries.** The library's own choice always keeps its row. cuDNN from C++ has a second row after cuDNN's own `autotune()` (`*_autotune`). cuDNN from Python and flash-attention 4 have one with the
choice of the check (`*_alt`), where another plan was faster. CUTLASS's example 77 has a row for each of its two schedulers.

**FKL's rows.** FP8 is `fkl_tmem_fp8`, from the program of the step b4. Without tensor memory these GPUs have no FP8 product: the compiler replaces it by two fp16 products. So `e16_fp8_cu` runs with its bf16 row only. `FKL_ROWS=fkl_bf16,fkl_fp16`
adds the same attention with products in fp16. `fkl_fp8` is refused on these GPUs, because it would compute in fp16 under an FP8 name.

**Before anything is published:** the profiler reports hold the machine's name. The CSV files and the logs of `run.sh` do not, but they hold
the path of the work folder. So give that folder a neutral path ("Over SSH" above).
