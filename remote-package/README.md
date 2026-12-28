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
   FlashInfer 0.7.8 gets an environment of its own (`venv-flashinfer`, 56 packages in `flashinfer-<CPU>.lock`). Of these only 17 are new, 147 MB; the others are the files of `venv`. Nothing else needs it: if it fails,
   the other items are ready all the same, and `FLASHINFER=0` leaves it out.
   A toolkit that is already on the machine can be used with `CUDA_READY=<folder>`, at every start; it is only read. Both scripts stop at a link in the work folder and at a folder that they did not make, so nothing outside is ever changed (`test-links.sh` tests this).
3. **The day:** `bash run.sh <work folder>` runs these steps in this order. Each one has its own folder with a log, the state of the GPU and checksums, so the day can be cut after any of them.

| step | what it gives |
|---|---|
| machine | what the machine has, without host names, addresses or serial numbers |
| build | the programs, with every log (about 3 minutes with 16 jobs; the build in `b4test` about 2). `precision.py` proves from the machine code in which precision each FKL and CUTLASS row computes. If a kernel does not fit the name of its row, the script stops |
| inputs | the input files; the bf16 ones must have the checksums of the RTX 4090 record |
| smoke | one small case of every program, with a check of its output |
| b4test | FKL's attention on tensor memory: the build must have the examined machine code, then its two tests, on the measured GPU or on the one that `B4_GPU` names (only a GPU that is ours). **Send the output of both tests to AMD at once.** Then the smoke programs run again; if one fails, the script stops before any timed run |
| b4 | FKL's attention on tensor memory: which of its rows are right? The four main rows in three rounds, then each variant alone, so that a bad row takes only itself away. None of its times is printed. `b4-day-tuning.md` has the rules. `B4_ROWS='row,row\|row,row'` names other rows (main rows, then the others; in the shell without the backslash). After a failed test the step waits for `B4_GO=1`. `B4_VERSION=fallback` runs `b4test`, `b4`, `timed`, `nsys` and `ncu` with the fallback version; we choose that, never the script. Then the smoke programs run again |
| check | is another plan of a library faster than its own choice? Three passes, no result by itself: its file of choices adds the rows `*_alt` to the later steps |
| timed | the comparison, about an hour (calculated): the rows of FKL that passed `b4` and all rows of the libraries, in turn, five starts of every program, each one checked for wrong outputs. A missing row of FKL is named, and the step ends NOT COMPLETE. If FP8 or bf16 has no row, `timed`, `nsys` and `ncu` do not start; `B4_ROWS=none` runs the libraries alone. FKL's program has a time limit of about four times what it needs, and does not start again after it |
| nsys | the same programs once: kernel times |
| ncu | registers, occupancy and instruction types of every row, FKL's on tensor memory too |
| pack | all records so far, except the files above 100 MB, in `records-<time>.tar.gz`, and those files in `records-<time>-large.tar.gz`, each with its `.sha256`. **The first one goes home first**; `large-files.txt` in it names what is in the second one, with checksums. Both have to come home, and both unpack into the same folder |

**100 repetitions.** Every time that the paper could print is the mean of 100 repetitions: five starts of the program (`run1` to `run5`) with 20 repetitions of every row. The order of the programs changes from start
to start, and one run before the first start warms the GPU (`heat-up`, not used). This holds for `timed`, `printed`, `pipelines` and the part `compare` of `clusters`. Every single repetition is in a file `*_repetitions.csv`.
A speedup is the mean of 100 ratios, each one of two values with the same start and the same number of the repetition. `tables.py` makes the tables at the end of a step, with the script that makes the
printed ones (`scripts/repetitions_tables.py` of fkl-benchmarks): `tables/times.csv` and `tables/speedups.csv` in the record, where `tables/compared.csv` lists the comparisons. In the attention every row is compared
with each row of FKL that does the same work; of two rows of FKL the variant is on top. A program without five complete starts is left out, and a line says why. `python3 tables.py <record> 5 "<name of the GPU>" <work folder>/fkl-benchmarks` makes them again.

One more step only runs when it is named, `printed`: the three cases of the paper's E16 (attention alone, then o * a + b, K and V stored in FP8) with FKL, cuDNN, CUTLASS's
example 77 and flash-attention 4, all products in bf16. For K and V stored in FP8 it also has cuDNN's own kernels, which convert them inside: `cudnn_fp8kv_python` is what cuDNN chooses by itself (only D = 128),
`cudnn_fp8kv_bi_python` its kernel for both D, which a graph has to ask for with the note BATCH_INVARIANT. FKL's rows `mma_int8kv_separate` and `mma_fp8kv_separate`
are the separate step made with the library itself: it converts K, then V, to bf16 and then runs the attention, three kernels per call. The step waits until the list of experiments is agreed.

`bash run.sh <work folder> check timed` runs only these two. A repeated step gets a new folder, nothing is overwritten. A failed step does not stop the others, except where the table says so, but `run.sh` ends with exit code 1, and a row that a
library refuses says so in its CSV. `records/day.log` has every line of the day.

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
`tables.py` with the official record and damaged copies of it: 140 ratios of the pipelines and 82 of the attention must come out as they are in the official table.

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
| compare | `clusters_compare.cu`: 17 rows with D 64 and 128, dense and causal, S 512 to 8192, five starts with 20 repetitions of every row: the library, the version before it, seven cluster kernels, five limits, and K and V in bf16 |

**Checks before times.** The multicast probe compares every byte in every block before it times a row. In `compare` every real row must give the bits of the library, and the library must agree with bf16 K and V; a
row with a wrong output is not timed. The rows named `limit` leave out a part of the work, so their output is wrong on purpose: they show how much clusters could gain at most. The input files must have the
checksums of the RTX 4090 record; the step writes them if they are not there.

**How to read it.** `clusters.md` in the record has the tables, `clusters.csv` the same numbers with the smallest and largest mean of one start. A ratio is time / time of the same repetition in the same process, and the tables show the mean of all 100:
below 1 is faster. Compare the cluster kernels with "library without the mask question", because they do not ask either whether a block-sparse mask skips a tile. Look first at the row "library without the mask question launched as
clusters" and at its column "blocks at a time": a GPU can run fewer blocks at a time when they are launched as clusters, and this alone costs time. An RTX 5050 runs 40 instead of 60 with D 64, and the same kernel
takes 1.05 to 1.28 times as long. The last line of the step says
COMPLETE or NOT COMPLETE, and the lines before it why.

**A run that does not end.** The kernels wait for each other, so a fault can make one wait for ever. A probe is stopped after 120 s and a compare run after 600 s, and after a stopped run the same program does not
start again. The step goes on with the other programs, ends NOT COMPLETE and names the run.
Slow or hanging? `stdout.txt` gets a line for every finished measurement: if the last one came shortly before the stop (compare the times of `stdout.txt` and `stopped.txt`), the run was only slow.
Then start the step again with more time, in seconds: `PROBE_LIMIT=600 COMPARE_LIMIT=1500 bash run.sh <work folder> clusters`.
This was only tested with programs that sleep. If the driver does not free the GPU from a kernel that never ends, the stopped program stays there: then somebody must look (`nvidia-smi`).

**What was tested.** The whole step ran on an RTX 5050 with `TOKENS=65536 ARCH=120` and ended COMPLETE in 12 minutes, still with blocks of 10 ms in `compare`; today's 20 ms make it about 18 minutes (94 s and 101 s for one compare run). Every byte of the multicast arrived there too,
but at 1/320 to 1/1250 of the rate of the best load by every block alone: that GPU has no such instruction and the compiler calls a routine of the driver. So these rates say nothing about a data-center GPU.
An older version ran there one more time with the full 262,144 tokens, in a work folder without input files. The files that the step wrote have the checksums of the RTX 4090 record, all outputs were right, and the two compare runs
took 53 s (D 64) and 87 s (D 128), with a quarter of today's timed calls. That run ended NOT COMPLETE, because a compiler from other work ran beside both compare runs, so its times do not count. For sm_103 the programs are only compiled.

`CLUSTERS="probes"` or `CLUSTERS="compare"` runs one part, `CLUSTERS=build` only compiles.

## Notes on the rows and on publishing

**Rows of the libraries.** The library's own choice always keeps its row. cuDNN from C++ has a second row after cuDNN's own `autotune()` (`*_autotune`). cuDNN from Python and flash-attention 4 have one with the
choice of the check (`*_alt`), where another plan was faster. CUTLASS's example 77 has a row for each of its two schedulers.

**FKL's rows.** FP8 is `fkl_tmem_fp8`, from the program of the step b4. Without tensor memory these GPUs have no FP8 product: the compiler replaces it by two fp16 products. So `e16_fp8_cu` runs with its bf16 row only. `FKL_ROWS=fkl_bf16,fkl_fp16`
adds the same attention with products in fp16. `fkl_fp8` is refused on these GPUs, because it would compute in fp16 under an FP8 name.

**Before anything is published:** the profiler reports hold the machine's name. The CSV files and the logs of `run.sh` do not, but they hold
the path of the work folder. So give that folder a neutral path.
