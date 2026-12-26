# One day on a rented GPU with tensor memory (B300, sm_103a)

Everything runs in one work folder, without root, without a password and without a credential. The programs get a home folder of their own in it. All repositories are public.

The package comes with `git clone --depth 1 -b remote-package https://github.com/Libraries-Openly-Fused/fkl-benchmarks.git`, in the folder `remote-package`; the whole clone takes 554 MB on the disk, 90 MB of them in `.git`. The machine needs git, curl, tar, xz, make
and a g++ of version 11 to 16 with its gcc. If the default g++ is another one, `HOSTCXX=g++-14` names one, at every start of `run.sh`: each compiler has build folders
of its own, and a step runs only the programs of the named one and says so in its log. **The path of the work folder must not contain a space**: both scripts stop then.

1. **Machine:** `sh machine-check.sh` says whether the machine fits (GPU, driver, free disk, cores, other users of the GPU, whether we could reset a GPU ourselves). It changes nothing and tries nothing.
2. **Downloads, first and in parallel:** `bash fetch.sh <work folder> [MB/s]` prints the size and the expected time of every item, then fetches all of them side by side. Every item has a fixed version, and
   every file a SHA-256. A file with a wrong hash is deleted and reported. Run it again after a failure: finished items are kept. 30 GB of free disk are needed: 20 GB after the
   downloads and `pipebuild` (measured), about 5 GB for the inputs, the other builds, the records and their archive, and 5 GB of reserve. The CUDA toolkit comes as
   NVIDIA's archives, which are only unpacked: no installer runs.
   A toolkit that is already on the machine can be used with `CUDA_READY=<folder>`, at every start; it is only read. Both scripts stop at a link in the work folder and at a folder that they did not make, so nothing outside is ever changed (`test-links.sh` tests this).
3. **The day:** `bash run.sh <work folder>` runs these steps in this order. Each one has its own folder with a log, the state of the GPU and checksums, so the day can be cut after any of them.

| step | what it gives |
|---|---|
| machine | what the machine has, without host names, addresses or serial numbers |
| build | the programs, with every log (about 3 minutes with 16 jobs; the build in `b4test` about 2). `precision.py` proves from the machine code in which precision each FKL and CUTLASS row computes. If a kernel does not fit the name of its row, the script stops |
| inputs | the input files; the bf16 ones must have the checksums of the RTX 4090 record |
| smoke | one small case of every program, with a check of its output |
| b4test | FKL's attention on tensor memory: the build must have the examined machine code, then its two tests, on the measured GPU or on the one that `B4_GPU` names (only a GPU that is ours). **Send the output of both tests to AMD at once.** Then the smoke programs run again; if one fails, the script stops before any timed run |
| check | is another plan of a library faster than its own choice? Three passes, no result by itself: its file of choices adds the rows `*_alt` to the later steps |
| timed | three rounds of all rows |
| nsys | kernel times |
| ncu | registers, occupancy and instruction types of every row |
| b4 | FKL's attention on tensor memory: the first complete run. `b4-day-tuning.md` says how to go on. After a failed test it waits for `B4_GO=1`. `B4_VERSION=fallback` runs `b4test` and `b4` with the fallback version; we choose that, never the script |
| pack | all records so far, except the files above 100 MB, in `records-<time>.tar.gz`, and those files in `records-<time>-large.tar.gz`, each with its `.sha256`. **The first one goes home first**; `large-files.txt` in it names what is in the second one, with checksums. Both have to come home, and both unpack into the same folder |

One more step only runs when it is named, `printed`: the three cases of the paper's E16 (attention alone, then o * a + b, K and V stored in FP8) with FKL, cuDNN, CUTLASS's
example 77 and flash-attention 4, all products in bf16. For K and V stored in FP8 it also has cuDNN's own kernels, which convert them inside: `cudnn_fp8kv_python` is what cuDNN chooses by itself (only D = 128),
`cudnn_fp8kv_bi_python` its kernel for both D, which a graph has to ask for with the note BATCH_INVARIANT. FKL's rows `mma_int8kv_separate` and `mma_fp8kv_separate`
are the separate step made with the library itself: it converts K, then V, to bf16 and then runs the attention, three kernels per call. The step waits until the list of experiments is agreed.

`bash run.sh <work folder> check timed` runs only these two. A repeated step gets a new folder, nothing is overwritten. A failed step does not stop the others, except where the table says so, but `run.sh` ends with exit code 1, and a row that a
library refuses says so in its CSV. `records/day.log` has every line of the day.

## The application pipelines of the paper

Two more steps, `pipebuild` and `pipelines`, only run when they are named. They time the paper's preprocessing and reduction programs on this GPU, unchanged (fkl-benchmarks b358fa0 with FKL 37a47fd), each with
the protocol of its printed RTX 4090 record.

| program | printed record | runs | what counts |
|---|---|---|---|
| `e4_preprocessing_cu` | `e4-build-once` | a warm-up (E4a, batch 300), then 3 | all of it |
| `benchmark_npp_batchresize_x_split3D_cu` | `cleanup-window-a` | 3, not pinned to cores | both of its tests, which one process runs: FastNPP computes its CPU part in every call, as NPP does (`cpu_part_every_call` in `ratios.csv`), or once before the calls (`No_CPU_Overhead`) |
| `e19_crop_sweep_cu` | `e19-crop-sweep-retime-94fd215` | a warm-up sweep, then 3; one process for each of the 16 numbers of crops | all of it |
| `e20_reductions_cu` | `e20-reductions` | one unused, then 3, then one under Nsight Systems | the 3; the last one shows what every call enqueues |

1. **Downloads:** the full call of `fetch.sh` brings everything. Three of its items are only for these steps, about 600 MB: `npp`, `opencv` and `pipelines`. NPP goes into the toolkit, by the hash in NVIDIA's list
   for 13.4.3. For these steps alone: `ONLY="toolkit uv env npp opencv pipelines" bash fetch.sh <work folder>`.
2. **Build, early:** `bash run.sh <work folder> pipebuild` compiles OpenCV 4.14.0 and then the four programs for the compute capability of the measured GPU. It uses no GPU and times nothing, so it may run in a
   second terminal while people read or test. It never runs beside a timed step: the later one waits. `CAP=10.3` names the compute capability on a machine without a GPU.
   It took 8 minutes with 8 jobs here, and 7.5 minutes and 6.4 GB of memory with 16 jobs on another machine.
3. **Runs:** `bash run.sh <work folder> pipelines`, with the same `HOSTCXX` as `pipebuild`; the log names the build that runs. It took 38 minutes on the RTX 4090, 16 of them only waiting for a load below 0.5 in `e19`. `PIPELINES="e19 e20"` runs only these (`e4 npp e19 e20`).

**When it stops.** `pipebuild` accepts a program only if it carries the two commits without local changes and loads CUDA, NPP and OpenCV from the work folder. `pipelines` starts only with exactly these files, and
not beside `fetch.sh`. It waits up to 5 minutes for a load below 0.5: before every run of `e19` and `e20`, and only before the first one of `e4` and `npp`, whose printed runs followed each other at once. On a
machine that stays busier it says so and goes on. It does not start a run while another program uses the GPU, and a run does not count if
another program on the GPU or a compiler shows up during it (looked at every 2 s, `monitor.txt`). After each run `pipelines_check.py` reads the program's own checks of its outputs. If one failed, or a
time is missing, that program is not timed any further and the others go on.

**Ratios.** At its end the step writes `ratios.csv`: the ratio of each run, their median, smallest and largest, and the printed one of the RTX 4090. `pipelines_ratios.py` computes each ratio as its printed
figure or table does: inside each run, then the median of the three runs; for `npp` from the program's own column "Mean Speedup", and
for the hand-written version of `e4` against the mean of the two FKL versions that run before and after it. The quotient of two medians or of two mean times gives other numbers (35.18
and not the printed 36.16 for NPP with 10 crops, `No_CPU_Overhead`). `python3 pipelines_ratios.py <record> [<printed records>]` makes the file again. A program without three complete runs gets no ratios.

`python3 pipelines_check_test.py <work folder>/fkl-benchmarks-pipelines/results/rtx4090` tests both scripts with the printed records and damaged copies of them: all 376 printed ratios must come out again.

**OpenCV** is built with the options of the printed records, except: only the eight modules that the programs need, no cuBLAS and cuFFT (only for `gemm` and `dft`), no image formats, and nothing that would be taken
from the machine if it is there (zlib, LAPACK, Eigen, video).

**What nobody could test before:** anything on an Arm CPU. There NPP is another archive, and OpenCV is built without IPP and KleidiCV, which only concern functions on the CPU. No program of this list has run on
compute capability 10.3 either: they compile for it without a change, and that is all we know.

## Thread block clusters

One more step only runs when it is named: `bash run.sh <work folder> clusters`. It asks whether thread block clusters make FKL's attention with K and V stored in FP8 faster on this GPU. Two blocks of a cluster
can share the conversion of K and V. A data-center GPU can also load a tile once for all blocks of a cluster (multicast); no attention kernel of this package does that yet, and the step measures whether it
would be worth writing one.

It needs no other step, and three items of `fetch.sh`: `ONLY="toolkit uv clusters" bash fetch.sh <work folder>`. The library comes at the two commits of `clusters-library.env`, which is the only place for them.

| part | what it does |
|---|---|
| build | makes the kernels from the sources of the library (`clusters_bodies.py`) and compiles four programs, every time, into the record folder. It checks that the library has exactly the named commits, that the machine code has the multicast instruction, and in which precision the kernels compute |
| probes | first `clusters_multicast.cu`: one load of a K and a V tile for 2, 4 and 8 blocks, against the same load by every block alone. Then `clusters_probe.cu`: which clusters form, how many blocks work at a time, the cost of a cluster barrier, the rate from block to block |
| compare | `clusters_compare.cu`: 17 rows with D 64 and 128, dense and causal, S 512 to 8192, three rounds: the library, the version before it, seven cluster kernels, five limits, and K and V in bf16 |

**Checks before times.** The multicast probe compares every byte in every block before it times a row. In `compare` every real row must give the bits of the library, and the library must agree with bf16 K and V; a
row with a wrong output is not timed. The rows named `limit` leave out a part of the work, so their output is wrong on purpose: they show how much clusters could gain at most. The input files must have the
checksums of the RTX 4090 record; the step writes them if they are not there.

**How to read it.** `clusters.md` in the record has the tables, `clusters.csv` the same numbers with the smallest and largest ratio of the rounds. A ratio is time / time inside one process, then the median of the
rounds: below 1 is faster. Compare the cluster kernels with "library without the mask question", because they do not ask either whether a block-sparse mask skips a tile. Look first at the row "library without the mask question launched as
clusters" and at its column "blocks at a time": a GPU can run fewer blocks at a time when they are launched as clusters, and this alone costs time. An RTX 5050 runs 40 instead of 60 with D 64, and the same kernel
takes 1.05 to 1.28 times as long. The last line of the step says
COMPLETE or NOT COMPLETE, and the lines before it why.

**A run that does not end.** The kernels wait for each other, so a fault can make one wait for ever. A probe is stopped after 120 s and a compare run after 300 s, and after a stopped run the same program does not
start again. The step goes on with the other programs, ends NOT COMPLETE and names the run.
Slow or hanging? `stdout.txt` gets a line for every finished measurement: if the last one came shortly before the stop (compare the times of `stdout.txt` and `stopped.txt`), the run was only slow.
Then start the step again with more time, in seconds: `PROBE_LIMIT=600 COMPARE_LIMIT=1500 bash run.sh <work folder> clusters`.
This was only tested with programs that sleep. If the driver does not free the GPU from a kernel that never ends, the stopped program stays there: then somebody must look (`nvidia-smi`).

**What was tested.** The whole step ran on an RTX 5050 with `TOKENS=65536 ARCH=120` and ended COMPLETE in 10 minutes, of which 5 were the wait for a quiet machine. Every byte of the multicast arrived there too,
but at 1/320 to 1/1250 of the rate of the best load by every block alone: that GPU has no such instruction and the compiler calls a routine of the driver. So these rates say nothing about a data-center GPU.
One more round ran there with the full 262,144 tokens, in a work folder without input files. The files that the step wrote have the checksums of the RTX 4090 record, all outputs were right, and the two compare runs
took 53 s (D 64) and 87 s (D 128). That run ended NOT COMPLETE, because a compiler from other work ran beside both compare runs, so its times do not count. For sm_103 the programs are only compiled.

`CLUSTERS="probes"` or `CLUSTERS="compare"` runs one part, `CLUSTERS=build` only compiles.

## Notes on the rows and on publishing

**Rows of the libraries.** The library's own choice always keeps its row. cuDNN from C++ has a second row after cuDNN's own `autotune()` (`*_autotune`). cuDNN from Python and flash-attention 4 have one with the
choice of the check (`*_alt`), where another plan was faster. CUTLASS's example 77 has a row for each of its two schedulers.

**FKL's rows.** FP8 is `fkl_tmem_fp8` of the step b4. Without tensor memory these GPUs have no FP8 product: the compiler replaces it by two fp16 products. So `e16_fp8_cu` runs with its bf16 row only. `FKL_ROWS=fkl_bf16,fkl_fp16`
adds the same attention with products in fp16. `fkl_fp8` is refused on these GPUs, because it would compute in fp16 under an FP8 name.

**Before anything is published:** the profiler reports hold the machine's name. The CSV files and the logs of `run.sh` do not, but they hold
the path of the work folder. So give that folder a neutral path.
