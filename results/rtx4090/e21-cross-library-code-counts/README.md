# E21 code counts (Table III)

The code counts that the paper's cross-library table prints for E21: per row, the statements the user writes for the pipeline (GPU code
included), whether the user writes GPU code, and whether the row needs its own compiler. They are counted from the sources of
`cross-library/`; nothing is built, run or timed, and no GPU is involved (the folder sits under `results/rtx4090/` next to the E21 record,
`results/rtx4090/e21-cross-library/`).

| row | statements | physical lines (not printed) | GPU code | own compiler |
|---|--:|--:|---|---|
| fkl | 4 | 7 | no | no |
| hand_cuda | 54 | 65 | yes | no |
| thrust_batch_table | 32 | 36 | yes | no |
| tvm | 18 | 19 | no | yes |
| compile_slices | 7 | 7 | no | yes |
| jax | 7 | 7 | no | yes |
| torch_slices | 6 | 6 | no | no |
| triton | 32 | 35 | yes | yes |
| halide | 25 | 27 | yes | yes |

Files:
- `count_statements.py <commit>`: reads the six sources with `git show <commit>:cross-library/<file>`, counts every region of
  `counts.csv` by the rule below, prints the count of every region and row, and exits non-zero if any count or check differs from
  `counts.csv` or `alternatives.csv`.
- `counts.csv`: per row the file, the regions (`label=first-last` lines), the C++ function-definition lines, the statements, the physical
  lines, the GPU-code and own-compiler columns, and the lines each yes rests on.
- `alternatives.csv`: the region choices (a)-(d) below, each with its alternative count; the script counts them too.
- `output-4e04658.txt`: the script's output at main 4e04658 (all nine rows; made again by this PR, where only halide's GPU-code line changes).
- `output-1fff3de.txt`, `output-1b04233.txt`: the script's output at the source commit of the first seven rows and at #98's base, made
  with #98's seven-row CSVs (the nine-row CSVs need a commit that holds e21_triton.py and e21_halide.cpp: 7988975 or later).

## Source commit

The sources are those of the E21 record: fkl-benchmarks `1fff3de39d98ab4d5b0f8c0f48eedbf3df328cc2` (the merge of #94). The four files the
counts read, `cross-library/e21_cross_library.cu`, `e21_tvm.py`, `e21_torch.py` and `e21_jax.py`, are unchanged at main
`1b042339944c6baf0a8ddead4e18f4978e1dc5fd` (#98's base): `git diff --quiet 1fff3de 1b04233 -- <the four files>` exits 0, and the script
prints the same counts at both commits. (At 1b04233 `cross-library/` also holds `e21_host_split.cu` and four more lines of `CMakeLists.txt`,
E21-DIAG's program, #95; no row of the table reads them.) Line numbers below are those of 1fff3de.

The triton and halide rows (E21-TRITON-HALIDE, Oscar 2026-12-06) read `cross-library/e21_triton.py` and `e21_halide.cpp` of main
`4e04658dd9f805172f51d689d3c7ea42fd0561e2` (#105's merge, the record of their window); both files are unchanged since #103's merge,
`798897546f457eec6dc0ee9b969a70bf5fc9fbd0`, and the four older files are unchanged 1fff3de..4e04658 (`git diff --quiet` exits 0 for each).
The script run at 4e04658 gives all nine rows (`output-4e04658.txt`). Their line numbers are those of 4e04658. The counts of the two
rows are the ones the paper prints: the paper agent chose triton 32 and halide 25 among the counts below (relayed by the coordinator,
2026-12-06); the other counts are the alternatives (a) and (d).

## The rule

Unit: statements.

- C++: in the text of a region with comments and string contents removed, every `;` at parenthesis depth 0, plus every `for` and every
  `if`, plus every function definition. The function definitions are listed in `counts.csv` (the line of the function's name); the script
  also finds them (a name, its parameter list, optional `const`, then `{`) and stops if the two lists differ. The same for
  `e21_halide.cpp`; a region marked `!noif` does not count its `if` (the halide row's `if (gpu)`, choice (d)).
- Python: every statement of the function's body (`ast`, nested statements included), without the `def` line and the docstring. A
  decorator (`@jax.jit`, `@triton.jit`) and the `torch.compile` line count 1 statement each.
- Physical lines: the lines of the same regions that are neither blank nor comment-only.

Not counted, for any row: the buffer allocation of the frame and of the output, the frame's upload, constants, error checks, lambda headers,
`def` lines, and the call of a Python function.

The principle of the region choices: where a line is doubtful, it is left out of the baseline's count, so no choice favours FKL. FKL's own 4
statements include its call, because for FKL the call is the pipeline.

## The regions (`cross-library/` at 1fff3de)

| row | file | region | lines | statements | physical lines |
|---|---|---|---|--:|--:|
| fkl | e21_cross_library.cu | the call (the crop views and `fk::executeOperations`) | 412-418 | 4 | 7 |
| hand_cuda | e21_cross_library.cu | the call: block, grid; the crop rectangles, the parameter block, `handRoiParameters`, the launch (not the error check at 449) | 441-442, 444-448 | 8 | 7 |
| | | host code: `CropRect` | 261-263 | 2 | 3 |
| | | host code: `handRoiParameters` | 275-284 | 6 | 10 |
| | | GPU code: `loadPixel` | 225-228 | 3 | 4 |
| | | GPU code: `preprocess` | 231-258 | 21 | 27 |
| | | GPU code: `CropRois` | 266-270 | 6 | 5 |
| | | GPU code: `handPreprocRoi` | 286-294 | 8 | 9 |
| thrust_batch_table | e21_cross_library.cu | the call: the host table, its upload, the functor, `thrust::for_each_n` | 480-487 | 7 | 8 |
| | | GPU code: `FACTOR` | 301 | 1 | 1 |
| | | GPU code: `pixelToPlanes` | 303-321 | 17 | 17 |
| | | GPU code: `TableToTensor` | 343-352 | 7 | 10 |
| tvm | e21_tvm.py | `build()` (the Relax module and `relax.build`) | 120-135 | 15 | 16 |
| | | `boxes_of()` | 65-67 | 3 | 3 |
| compile_slices | e21_torch.py | `torch_slices` | 82-87 | 6 | 6 |
| | | the `torch.compile` line | 101 | 1 | 1 |
| jax | e21_jax.py | `jax_row` | 83-88 | 6 | 6 |
| | | `@jax.jit` | 81 | 1 | 1 |
| torch_slices | e21_torch.py | `torch_slices` | 82-87 | 6 | 6 |
| triton (at 4e04658) | e21_triton.py | `@triton.jit` | 70 | 1 | 1 |
| | | `preprocess_kernel` (the kernel) | 72-106 | 31 | 34 |
| halide (at 4e04658) | e21_halide.cpp | the pipeline's members: the two ImageParams, the Func `out`, the Vars | 212-215 | 4 | 4 |
| | | the algorithm: the Func `in`, its Vars, `in(...)`, the bilinear Exprs, the Func `resized`, `out(...)` | 219-220, 222, 224-229, 231-232, 234-235 | 12 | 13 |
| | | the schedule: `reorder(c, x, y, n).bound(c, 0, 3).unroll(c)`; `gpu_tile(x, y, xo, yo, xi, yi, 8, 8).gpu_blocks(n)` (its `if (gpu)` not counted) | 238, 239 | 2 | 2 |
| | | the target: `Halide::Target(TARGET)` (the line also holds the CPU test's choice) | 267 | 1 | 1 |
| | | the compilation: `compile_jit(target)` | 271 | 1 | 1 |
| | | the positions' ImageParam bound to its buffer: `row.pos.set(posBuf)` | 315 | 1 | 1 |
| | | the call: the positions written from the host integers (the loop), `realize` | 318-322 | 4 | 5 |

The function definitions counted: hand_cuda 225 (`loadPixel`), 231 (`preprocess`), 276 (`handRoiParameters`), 287 (`handPreprocRoi`);
thrust_batch_table 303 (`pixelToPlanes`), 347 (`TableToTensor::operator()`). halide has none: the definition of the constructor
`HalideRow` (217), the benchmark's wrapper of the pipeline, is not counted (choice (d)).

GPU code: yes where the user's regions hold device code, `e21_cross_library.cu` 225 (`__device__ loadPixel`), 231 (`__device__
preprocess`) and 287 (`__global__ handPreprocRoi`) for hand_cuda, 303 (`__host__ __device__ pixelToPlanes`) and 347 (`__device__
TableToTensor::operator()`) for thrust_batch_table; the script checks these lines and that no other C++ row's regions hold `__device__` or
`__global__`. triton: yes, `e21_triton.py:70`, the `@triton.jit` kernel (Oscar: "Triton device code is still device code"). halide: yes.
The user writes the algorithm in Halide's language (the Funcs `in`, `resized` and `out`, `e21_halide.cpp` 222, 232 and 234) and a GPU
schedule (238-239: `reorder`, `bound`, `unroll`, `gpu_tile`, `gpu_blocks`); Halide generates the CUDA kernel from them. The paper agent
proposed yes for that reason: the user writes the pixel arithmetic and a GPU schedule. Oscar's decision (2026-12-06, relayed by the
coordinator): "yes to all". The script checks that these lines hold those words. It does not ask them for `__device__` or `__global__`:
that check applies to the CUDA C++ rows (`.cu`). #106 left this cell open; this PR sets it to yes.

Own compiler: the paper's header is "Own compiler", and "no" means no compiler beyond the vendor's C++ toolchain that FKL, C++ CUDA and
Thrust share. yes rests on `e21_tvm.py:134` (`relax.build`), `e21_torch.py:101` (`torch.compile`) and `e21_jax.py:81` (`@jax.jit`); triton
`e21_triton.py:70` (`@triton.jit`: Triton's JIT compiles the kernel at its first launch, at run time); halide `e21_halide.cpp:271`
(`compile_jit`: Halide's compiler, LLVM and its NVPTX back end inside libHalide.so, at run time before the first call).

## Region choices and their alternatives (`alternatives.csv`; the script counts each)

- (a) The Python rows' call lines are not counted, but the C++ rows' launch and call statements are. Counting one call line per Python row
  (`e21_tvm.py:172`, which also makes and uploads the boxes; `e21_torch.py:180`, the timed call of torch_slices and compile_slices;
  `e21_jax.py:91`) gives tvm 19, compile_slices 8, jax 8, torch_slices 7.
- (b) `e21_cross_library.cu:456`, the allocation of thrust_batch_table's device position table, is not counted: it is a buffer allocation,
  which the rule excludes for every row. Counting it gives 33.
- (c) hand_cuda leaves out 440 (the output's pitch and image stride) and 222-223 (scalar copies of the constants for device code). Counting
  440 gives 55; counting 440 and 222-223 gives 57.
- (a) for triton, as for the other Python rows: the call is not counted. Counting the launch grid (`e21_triton.py:160`) and the positions'
  upload (163, `torch.tensor(..., device=dev)`) gives 34; counting the whole call (160; 163; 164, the launch `preprocess_kernel[grid](...)`;
  165, `return out`) gives 36.
- (d) halide counts the target (267) and the binding of the positions' ImageParam to its buffer (315, `row.pos.set(posBuf)`): both are
  Halide code the row requires. It leaves out these doubtful lines (the principle above); counting each gives:
  - 217, the definition of the constructor `HalideRow`, the benchmark's wrapper that holds the pipeline (like the struct): 26;
  - 218, `using namespace Halide;` inside that constructor: 26;
  - the `if (gpu)` of 239, the switch of the program's CPU test, which a user does not write: 26;
  - 241, the closing `};` of the struct that holds the pipeline: 26;
  - 279, `row.frame.set(frameBuf)`, the frame's ImageParam bound to its buffer (with the frame's upload, which no row counts): 26;
  - 314, `Halide::Buffer<int32_t> posBuf(2, N)`, the positions buffer, allocated once outside the call (a buffer allocation, as (b)): 26;
  - all six: 31.
  - #106's first count, 24, counted 217 and neither 267 nor 315.
  Not counted under the rule, for any choice: the output and frame buffers (`outBuf`, `frameBuf`), their device allocation and upload, and
  the call lambda's header and closing line (317, 323).

## Tests

Halide's GPU-code cell (this PR):
- `count_statements.py` changes in two places:
  - gpu_code must be yes or no, with no open;
  - the `__device__`/`__global__` check of a yes line applies to `.cu` files only.
- `python3 count_statements.py 4e04658`: exit 0, all nine rows and the alternatives (`output-4e04658.txt`). Against #106's output, the only
  changed line is halide's `GPU code: yes (...)`.
- Mutations (copies of `counts.csv`; exit 1 each, with the difference named):
  - halide's GPU code no in place of yes;
  - halide's GPU code open in place of yes;
  - hand_cuda's `e21_cross_library.cu:287 __global__ handPreprocRoi` replaced by line 448 `handPreprocRoi` (the launch, without
    `__global__`): the `.cu` check still applies to the CUDA rows.

The triton and halide rows (#106):
- `python3 count_statements.py 4e04658`: exit 0, all nine rows and the alternatives (`output-4e04658.txt`).
- At 1fff3de the nine-row CSVs stop with a message (e21_triton.py does not exist there); #98's seven-row CSVs at 1fff3de give
  `output-1fff3de.txt` again, line for line apart from the CSV names in its first line.
- Mutations (copies of the CSVs; exit 1 each, with the difference named): triton 33 in place of 32; halide 24 in place of 25; halide's GPU
  code no in place of open; halide's `!noif` removed (26 counted); triton's decorator line 69 in place of 70; halide's own-compiler line
  272 in place of 271; triton's alternative 35 in place of 36; halide's first-count alternative 25 in place of 24.

The first seven rows (#98):
- `python3 count_statements.py 1fff3de` and `python3 count_statements.py 1b04233` (#98's base): exit 0, the counts above
  (`output-*.txt`).
- Mutations (copies of the CSVs; exit 1 each, with the difference named): thrust_batch_table 33 in place of 32; fkl's physical lines 8 in
  place of 7; thrust_batch_table's definition line 347 left out; hand_cuda's GPU code set to no; jax_row's region 83-89 in place of 83-88;
  alternative (b) 34 in place of 33.
