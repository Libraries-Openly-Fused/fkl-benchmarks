# E19 and E20 code counts: the RPP rows (RX 9060 programs)

This folder gives the code counts of the RPP rows of the stencil E19 and the reduction E20, under the printed Table III rule. It counts
the statements a user writes for the pipeline, GPU code included. Everything is counted from the sources with `git show`: nothing is
built, run or timed, and no GPU is involved.

Decision: Oscar's extension of Part E ("Yes", 2026-12-21, relayed in the coordinator session fkl-bench-coordinator). The coordinator
confirmed the sources and rows on 2026-12-21. NVIDIA counts the FKL, OpenCV-CUDA and NPP rows of the same programs; this record counts
RPP only.

| row | program (row) | statements | physical lines (not printed) | GPU code | own compiler |
|---|---|--:|--:|---|---|
| **E19 rpp** | `rpp/e19_crop_sweep.h` (row `rpp`) | **22** | 25 | no | no |
| **E20 rpp** | `rpp/e20_reductions.h` (row `rpp`) | **45** | 58 | no | no |

## The sources and the commits

The counts are made at fkl-benchmarks main `b29361cb31ee5a0b300226854648b1664c65aa7f` (`output-b29361c.txt`). Line numbers below are those
of b29361c.

| row | source | what it is | the same counts at the record commits |
|---|---|---|---|
| E19 rpp | `rpp/e19_crop_sweep.h`, row `rpp` | The E19 crop sweep, the source of the paper's stencil figure and Table III's N = 150. The batch building (N copies), then `rppt_color_to_greyscale`, `rppt_box_filter` (3 x 3, REPLICATE) and `rppt_crop_mirror_normalize`. | At 8baf54a (#101's window, the 94fd215 re-time) the file is identical (`git diff --quiet` exits 0), and so is the output (`record-commits/output-e19-8baf54a.txt`). At 481a133 (#92's window, the aa5a538 re-time) only the FKL rows differ, and the rpp row is one line lower. The same regions shifted by +1 give the same counts (`record-commits/output-e19-481a133.txt`). |
| E20 rpp | `rpp/e20_reductions.h`, row `rpp` | The E20 reductions on the RX 9060 (`results/rx9060/e20-reductions`). The batch building (N copies), then the eight RPP calls: `rppt_resize_mirror_normalize`, `rppt_tensor_min`, `rppt_tensor_max`, `rppt_tensor_sum`, `rppt_threshold` and `rppt_tensor_sum` for the non-zero count, then `rppt_tensor_multiply_tensor` and `rppt_tensor_sum` for the sum of squares. | At 61f8978 (the record's window) the file is identical, and so is the output (`record-commits/output-e20-61f8978.txt`). |

Not counted: `rpp/e19_batched_box.h`, the earlier 30-crop E19 program. Its rpp row differs from the crop sweep's only in two comments.

## The rule

The rule is that of `results/rtx4090/e21-cross-library-code-counts/` and the E21-RPP record (`results/rx9060/e21-cross-library-rpp/`).
- **Unit:** statements. In the text of a region, with comments and string contents removed, count every `;` at parenthesis depth 0,
  every `for` and every `if`, and every function definition.
- **Physical lines:** the region's lines that are neither blank nor comment-only.
- **Not counted, for any row:**
  - buffer allocations and frees;
  - the frame's copy and upload;
  - constants;
  - error checks;
  - lambda headers;
  - the benchmark's own checks.
- **Doubtful lines:** left out of the baseline's count, and listed as alternatives below.

`count_statements.py` is a byte-identical copy of `results/rx9060/e21-cross-library-rpp/code-count/count_statements.py`. That file is
E21's script with two changes marked `E21-RPP`: a file name with a directory is read from the repository root, and `.h` files are C++.
Its first output line still says "E21 code counts".

Both rows hold no device code, and neither needs a compiler beyond the vendor's C++ toolchain.

## The regions

### E19 rpp (`rpp/e19_crop_sweep.h`)

| region | lines | statements | physical lines |
|---|---|--:|--:|
| the handle: `rppHandle_t handle{}`, `rppCreate` | 469-470 | 2 | 2 |
| the descriptors: the four `RpptDesc` and `greyDesc.offsetInBytes = RPP_GREY_OFFSET` (RPP's box filter needs an offset of at least 12 x (kernelSize / 2), `rppt_tensor_filter_augmentations.cpp:133`) | 480-484 | 5 | 5 |
| the parameter arrays: the host ROI vector, the ROI loop, its upload; the offset, multiplier and mirror vectors and their three uploads | 495, 497-503 | 9 | 8 |
| the call: the copy loop (the crop pointer, `hipMemcpy2DAsync`) and the three RPP calls | 507-511, 516, 521-522, 527-528 | 6 | 10 |

Not counted:
- the stream (467-468);
- the device buffers and parameter arrays' declarations and allocations (471-472, 474-478, 487-493);
- the frame's upload (479);
- the ROI array's zero fill (496);
- the call's four `if (checking)` blocks (512-515, 517-520, 523-526, 529-532: `hipGetLastError` and a stream sync in the check run, error checks);
- the fill and download lambdas;
- `rppDestroy` and the frees (706-712).

### E20 rpp (`rpp/e20_reductions.h`)

| region | lines | statements | physical lines |
|---|---|--:|--:|
| the handles: two `rppHandle_t`, two `rppCreate` (batch N, and batch 3N for the count's planes) | 713-715 | 3 | 3 |
| the descriptors: `batchDesc`, `resizedDesc`, `planesDesc`, and the `RpptGenericDesc` of the multiplication with its twelve fields | 729-730, 733, 735-747 | 16 | 16 |
| the parameter arrays: the planes' ROIs and the threshold's cutoffs (loop over 3N); per image the multiplication's ROI and its copy, the resize and statistics ROIs, the output sizes, mirror, mean and stdDev | 768-773, 774-787 | 15 | 18 |
| the call: the copy loop (the crop pointer, `hipMemcpy2DAsync`) and the eight RPP calls | 801-805, 807-808, 810-811, 813-814, 816-817, 821-822, 824-825, 828-829, 831-832 | 11 | 21 |

Not counted:
- the streams (626, 628);
- the frame's allocation and upload (634-637);
- the buffer sizes (716);
- the device buffers and pinned arrays' declarations and allocations (717-728, 751-764);
- the ROI arrays' padding (750, 765-767);
- the host copies and checks that RPP leaves its arrays alone (788-791, 843-857);
- `checkedRpp` and its eight calls (error checks in the check run);
- the fill and download lambdas;
- `rppDestroy` (1020-1021).

## The alternatives (`alternatives.csv`; the script counts each)

| row | change | statements |
|---|---|--:|
| E19 rpp | (e) 473 counted (`batchBytes`) | 23 |
| | (e) 496 counted (the ROI array's zero fill) | 23 |
| | (e) 706 counted (`rppDestroy`) | 23 |
| | (e) 467-468 counted (RPP's stream; FKL's, 415-417, is not counted either) | 24 |
| | (f) the allocations counted (471-472, 474-478, 487-493) | 36 |
| | (e) and (f) together | 41 |
| E20 rpp | (e) 716 counted (`batchBytes`, `resizedBytes`) | 46 |
| | (e) 750 and 765-767 counted (the ROI arrays' padding) | 49 |
| | (e) 1020-1021 counted (`rppDestroy` of the two handles) | 47 |
| | (e) 628 counted (RPP's stream creation; 626 declares both libraries' streams together) | 46 |
| | (f) the allocations counted (717-728, 751-764) | 71 |
| | (e) and (f) together | 79 |

## Tests

- `python3 count_statements.py b29361cb31ee5a0b300226854648b1664c65aa7f`: exit 0, both rows and every alternative (`output-b29361c.txt`).
- The record commits (`record-commits/`, with the per-row CSVs used), each exit 0 with the same counts:
  - e19_rpp at 8baf54a;
  - e19_rpp at 481a133, with the regions shifted by +1;
  - e20_rpp at 61f8978.
- Mutation tests (copies of the CSVs; each exits 1 and names the difference):
  - e19_rpp 23 in place of 22;
  - e20_rpp 46 in place of 45;
  - e20_rpp's physical lines 59 in place of 58;
  - e20_rpp's last call region 831-831 in place of 831-832 (the parentheses are not balanced, 44 counted);
  - e19_rpp with the first `if (checking)` block (512-515) added (25 counted);
  - the (e)+(f) alternative of e20_rpp 78 in place of 79.
