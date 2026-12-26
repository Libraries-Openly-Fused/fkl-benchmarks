# One day on a rented GPU with tensor memory (B300, sm_103a)

Everything runs in one work folder, without root, without a password and without a credential. The programs get a home folder of their own in it. All five repositories are public.

1. **Machine:** `sh machine-check.sh` says whether the machine fits (GPU, driver, free disk, cores, other users of the GPU, whether we could reset a GPU ourselves). It changes nothing and tries nothing.
2. **Downloads, first and in parallel:** `bash fetch.sh <work folder> [MB/s]` prints the size and the expected time of every item, then fetches all of them side by side. Every item has a fixed version, and
   every file a SHA-256. A file with a wrong hash is deleted and reported. Run it again after a failure: finished items are kept. About 25 GB of free disk are needed. The CUDA toolkit comes as
   NVIDIA's archives, which are only unpacked: no installer runs.
   A toolkit that is already on the machine can be used with `CUDA_READY=<folder>`, at every start; it is only read. Both scripts stop at a link in the work folder and at a folder that they did not make, so nothing outside is ever changed (`test-links.sh` tests this).
3. **The day:** `bash run.sh <work folder>` runs these steps in this order. Each one has its own folder with a log, the state of the GPU and checksums, so the day can be cut after any of them.

| step | what it gives |
|---|---|
| machine | what the machine has, without host names, addresses or serial numbers |
| build | the programs, with every log. `precision.py` proves from the machine code in which precision each FKL and CUTLASS row computes. If a kernel does not fit the name of its row, the script stops |
| inputs | the input files; the bf16 ones must have the checksums of the RTX 4090 record |
| smoke | one small case of every program, with a check of its output |
| b4test | FKL's attention on tensor memory: the build must have the examined machine code, then its two tests, on the measured GPU or on the one that `B4_GPU` names (only a GPU that is ours). **Send the output of both tests to AMD at once.** Then the smoke programs run again; if one fails, the script stops before any timed run |
| check | is another plan of a library faster than its own choice? Three passes, no result by itself: its file of choices adds the rows `*_alt` to the later steps |
| timed | three rounds of all rows |
| nsys | kernel times |
| ncu | registers, occupancy and instruction types of every row |
| b4 | FKL's attention on tensor memory: the first complete run. `b4-day-tuning.md` says how to go on. After a failed test it waits for `B4_GO=1`. `B4_VERSION=fallback` runs `b4test` and `b4` with the fallback version; we choose that, never the script |
| pack | one archive of all records so far, with its checksum |

One more step only runs when it is named, `printed`: the three cases of the paper's E16 (attention alone, then o * a + b, K and V stored in FP8) with FKL, cuDNN, CUTLASS's
example 77 and flash-attention 4, all products in bf16. For K and V stored in FP8 it also has cuDNN's own kernels, which convert them inside: `cudnn_fp8kv_python` is what cuDNN chooses by itself (only D = 128),
`cudnn_fp8kv_bi_python` its kernel for both D, which a graph has to ask for with the note BATCH_INVARIANT. The step waits until the list of experiments is agreed.

`bash run.sh <work folder> check timed` runs only these two. A repeated step gets a new folder, nothing is overwritten. A failed step does not stop the others, except where the table says so, and a row that a
library refuses says so in its CSV. `records/day.log` has every line of the day.

**Rows of the libraries.** The library's own choice always keeps its row. cuDNN from C++ has a second row after cuDNN's own `autotune()` (`*_autotune`). cuDNN from Python and flash-attention 4 have one with the
choice of the check (`*_alt`), where another plan was faster. CUTLASS's example 77 has a row for each of its two schedulers.

**FKL's rows.** FP8 is `fkl_tmem_fp8` of the step b4. Without tensor memory these GPUs have no FP8 product: the compiler replaces it by two fp16 products. So `e16_fp8_cu` runs with its bf16 row only. As a reserve,
`FKL_ROWS=fkl_fp8in_fp16,fkl_bf16` adds the row with FP8 inputs that computes in fp16, under that name.

**Before anything is published:** the profiler reports hold the machine's name. The CSV files and the logs of `run.sh` do not, but they hold
the path of the work folder. So give that folder a neutral path.
