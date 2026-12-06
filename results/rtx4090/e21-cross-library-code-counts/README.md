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

Files:
- `count_statements.py <commit>`: reads the four sources with `git show <commit>:cross-library/<file>`, counts every region of
  `counts.csv` by the rule below, prints the count of every region and row, and exits non-zero if any count or check differs from
  `counts.csv` or `alternatives.csv`.
- `counts.csv`: per row the file, the regions (`label=first-last` lines), the C++ function-definition lines, the statements, the physical
  lines, the GPU-code and own-compiler columns, and the lines each yes rests on.
- `alternatives.csv`: the region choices (a)-(c) below, each with its alternative count; the script counts them too.
- `output-1fff3de.txt`, `output-1b04233.txt`: the script's output at the source commit and at main (this PR's base).

## Source commit

The sources are those of the E21 record: fkl-benchmarks `1fff3de39d98ab4d5b0f8c0f48eedbf3df328cc2` (the merge of #94). The four files the
counts read, `cross-library/e21_cross_library.cu`, `e21_tvm.py`, `e21_torch.py` and `e21_jax.py`, are unchanged at main
`1b042339944c6baf0a8ddead4e18f4978e1dc5fd` (this PR's base): `git diff --quiet 1fff3de 1b04233 -- <the four files>` exits 0, and the script
prints the same counts at both commits. (At 1b04233 `cross-library/` also holds `e21_host_split.cu` and four more lines of `CMakeLists.txt`,
E21-DIAG's program, #95; no row of the table reads them.) Line numbers below are those of 1fff3de.

## The rule

Unit: statements.

- C++: in the text of a region with comments and string contents removed, every `;` at parenthesis depth 0, plus every `for` and every
  `if`, plus every function definition. The function definitions are listed in `counts.csv` (the line of the function's name); the script
  also finds them (a name, its parameter list, optional `const`, then `{`) and stops if the two lists differ.
- Python: every statement of the function's body (`ast`, nested statements included), without the `def` line and the docstring. The
  `jax.jit` decorator and the `torch.compile` line count 1 statement each.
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

The function definitions counted: hand_cuda 225 (`loadPixel`), 231 (`preprocess`), 276 (`handRoiParameters`), 287 (`handPreprocRoi`);
thrust_batch_table 303 (`pixelToPlanes`), 347 (`TableToTensor::operator()`).

GPU code: yes where the user's regions hold device code, `e21_cross_library.cu` 225 (`__device__ loadPixel`), 231 (`__device__
preprocess`) and 287 (`__global__ handPreprocRoi`) for hand_cuda, 303 (`__host__ __device__ pixelToPlanes`) and 347 (`__device__
TableToTensor::operator()`) for thrust_batch_table; the script checks these lines and that no other row's regions hold `__device__` or
`__global__`.

Own compiler: the paper's header is "Own compiler", and "no" means no compiler beyond the vendor's C++ toolchain that FKL, C++ CUDA and
Thrust share. yes rests on `e21_tvm.py:134` (`relax.build`), `e21_torch.py:101` (`torch.compile`) and `e21_jax.py:81` (`@jax.jit`).

## Region choices and their alternatives (`alternatives.csv`; the script counts each)

- (a) The Python rows' call lines are not counted, but the C++ rows' launch and call statements are. Counting one call line per Python row
  (`e21_tvm.py:172`, which also makes and uploads the boxes; `e21_torch.py:180`, the timed call of torch_slices and compile_slices;
  `e21_jax.py:91`) gives tvm 19, compile_slices 8, jax 8, torch_slices 7.
- (b) `e21_cross_library.cu:456`, the allocation of thrust_batch_table's device position table, is not counted: it is a buffer allocation,
  which the rule excludes for every row. Counting it gives 33.
- (c) hand_cuda leaves out 440 (the output's pitch and image stride) and 222-223 (scalar copies of the constants for device code). Counting
  440 gives 55; counting 440 and 222-223 gives 57.

## Tests

- `python3 count_statements.py 1fff3de` and `python3 count_statements.py 1b04233` (this PR's base): exit 0, the counts above
  (`output-*.txt`).
- Mutations (copies of the CSVs; exit 1 each, with the difference named): thrust_batch_table 33 in place of 32; fkl's physical lines 8 in
  place of 7; thrust_batch_table's definition line 347 left out; hand_cuda's GPU code set to no; jax_row's region 83-89 in place of 83-88;
  alternative (b) 34 in place of 33.
