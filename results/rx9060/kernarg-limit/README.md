# The kernel-argument limit on the RX 9060 (HIP, ROCm 10.1.0): 256 KiB per launch

The test behind the paper's sentence on the kernel-argument limit of AMD GPUs. It ran on 2026-11-09, 10:57 to 11:30 UTC. Four runs were
repeated on 2026-12-25. It is not a timing.

## Result

With the default settings of the HIP runtime, launches in a row work up to a kernarg segment of 256 KiB (262,144 B) per launch. Above it
the process ends with SIGSEGV. The compiler gives no diagnostic (the largest argument compiled is 16 MiB), and HIP reports no error.

| 64 launches in a row, no synchronisation between them | kernarg segment | result |
|---|---:|---|
| `multi_262128_x64` | 262,140 B | every launch right, 2 of 2 runs |
| `multi_262132_x64` | 262,148 B | SIGSEGV (exit status 139), 2 of 2 runs |

These are the two sizes that `src/kernarg_multi.hip` can make next to 262,144 B. That exact size was not launched.

**Hidden arguments count.** The limit is on the whole kernarg segment: the explicit arguments, the padding, and the hidden arguments that the
compiler adds when a kernel needs them. The test kernels have no hidden arguments (`co/notes_*.txt`). That the hidden ones count is read from
the source below, not measured.

## The source it agrees with

The HIP runtime (CLR, ROCm/rocm-systems 7da43026, `projects/clr/rocclr/`) copies the kernarg segment of every launch outside a HIP graph into a pool:

- `utils/flags.hpp:99-100`: the pool is `HSA_KERNARG_POOL_SIZE`, 4 MiB by default.
- `device/rocm/rocvirtual.hpp:951`: it has 16 chunks, so 262,144 B each.
- `device/rocm/rocvirtual.cpp:2642-2673` (`ManagedBuffer::Acquire`): a segment that does not fit in the rest of a chunk goes to the start of the
  next one. Its size is not compared with the size of a chunk.
- `device/rocm/rocvirtual.cpp:4948-4949`: the size requested is that of the whole kernarg segment.

## The other sizes

| launches in a row | size of the struct | result |
|---|---|---|
| 1 | 32 KiB, 64 KiB, 256 KiB, 1 MiB | right |
| 1 | 3,932,152 B (segment 3,932,160 B, 15 chunks) | right, 4 of 4 runs |
| 1 | 3,932,160 B (segment 3,932,168 B) | SIGSEGV, 4 of 4 runs |
| 1 | 4 MiB | SIGSEGV; gdb places it inside `hipLaunchKernel` (`run/gdb_4194304.txt`) |
| 64 | 64 KiB | right |
| 4 | 1 MiB, 1.5 MiB, 2 MiB | right |
| 2 | 1.5 MiB, 1,966,080 B, 2 MiB | right |
| 16 | 1 MiB | SIGSEGV |
| 2, 4, 16 | 3,932,152 B | SIGSEGV |

So a few launches above 256 KiB can succeed. By the source, such a launch writes over the chunks after its own and fails only when it runs past
the end of the pool. "Right" means that the first and the last element of every argument arrived; the kernels do not read the rest.

**With a pool of 64 MiB** (`HSA_KERNARG_POOL_SIZE=67108864`), three of the cases that crash above are right, with exit status 0 in 3 of 3 runs
on 2026-12-25: one launch of 4 MiB, two of 3,932,152 B, and sixteen of 1 MiB.

## Two remarks on the files

- **Why four runs were repeated.** On 2026-11-09 the exit status of the first four runs with the larger pool was not recorded: step 11 of
  `console.txt` prints the status of `basename` instead. `rerun/` has the repeats, with the executables of 2026-11-09.
- **The 16 MiB program says nothing about the pool.** To pass the struct, `main` copies it to the host stack (16,777,336 B), and the stack limit
  was 8 MiB in every run with the larger pool. So the comment "the host stack is not involved" in `src/kernarg.hip` is wrong. The 4 MiB program
  needs 4,194,424 B of stack, and it crashes with a stack limit of 256 MiB too.

## Building the programs

```
amdclang++ -x hip --offload-arch=gfx1200 -O3 -std=c++17 -Werror=c++20-extensions -pedantic-errors -DN_BYTES=262128 -DLAUNCHES=64 \
    src/kernarg_multi.hip -o multi_262128_x64 -L/opt/rocm/core-10.1/lib -lamdhip64 -Wl,-rpath,/opt/rocm/core-10.1/lib
```

`src/kernarg.hip` is built the same way, without `-DLAUNCHES`. All 38 programs were built again from these sources on 2026-12-25: host code,
kernels and metadata are identical to those of the executables that ran. The files differ only in a symbol name that clang derives from the
output path.

## Files

| file | content |
|---|---|
| `src/` | `kernarg.hip` (one launch) and `kernarg_multi.hip` (several launches in a row) |
| `build.sh`, `bisect.sh`, `bisect.log` | the build of the single-launch programs; the search for the largest single launch and its log |
| `console.txt` | every command of 2026-11-09 and what it printed, copied from the session log; the exit statuses are here |
| `run/` | the output of every run; the file of a run that crashed is empty |
| `log/` | the compiler's output for every build |
| `co/` | the code-object metadata of every kernel; the `notes_multi_*` files were extracted from the same executables on 2026-12-25 |
| `rerun/` | the four repeated runs of 2026-12-25: script, console and outputs |
| `binaries.sha256`, `environment.txt` | the executables that ran (not committed), and the machine on both days |
