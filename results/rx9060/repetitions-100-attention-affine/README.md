# RX 9060: flash attention with an affine step on its output, with CK's fused row

CK's attention kernel can take the affine step too: its template has the epilogue, the part that stores the output, as a template parameter. The record of 1 January (`../repetitions-100-attention/`) has only
`ck_epilogue`, with the step in a kernel of its own. This folder is for the row `ck_epilogue_fused`, which has the step inside CK's kernel, and for a window of all rows with the affine step. `attention-rocm/README.md` says
what every row runs.

**There are no times here yet.** The window comes after the merge of the row. The times of the affine rows then come from that window only.

It implements the coordinator's task of 2 January 2027. Its reason is the condition of Oscar's decision of 21 December 2026, passed on by the coordinator: rows with the step in a kernel of its own are accepted "if those
libraries cannot fuse". CK can.

## The checks before the window

| | |
|---|---|
| `checks/function-run.txt` | one start of each kind, short, its times are not used. At all 20 configurations: one GPU operation per call (`ck_epilogue` has two), the tile of `ck_epilogue`, no NaN. Mean error against an fp32 attention over that of `mma_epilogue_fused`: 1.000 to 1.007 |
| `build/old-kernels.txt` | all kernels of the program of 1 January (34e8a683) have the same machine code, registers and memory in the program with the new row |
| `build/affine-kernels.txt` | the 14 new kernels against the same kernels without the step, by name: from CK's own library where the tile is CK's own choice. Each has one more `v_fma_f32` per output value of a lane (32 or 64) and 2 to 10 more `s_delay_alu`. No other operation differs in number, the registers and the memory are the same |
| `code-counts/counts.csv` | the statements that a user writes, by the rule of the record of 1 January |

Nine of the 14 kernels run at the 20 configurations. The other five are CK's own choices that are used only without a file of chosen tiles (`E16_PLAN_CHOICES`).

```
python3 -I results/rx9060/repetitions-100-attention/code-counts/count_statements.py <commit> --csv results/rx9060/repetitions-100-attention-affine/code-counts/counts.csv --alternatives /dev/null
python3 -I results/rx9060/repetitions-100-attention-affine/build/old_kernels.py <program of 34e8a683> <program of this commit>
python3 -I results/rx9060/repetitions-100-attention-affine/build/affine_kernels.py <program of this commit> --objects <folder with the objects of CK's library> <build folder>/attention-rocm/CMakeFiles/e16_rocm_ck.dir/ck_tiles
```

## The statements

| row | statements | |
|---|---:|---|
| `mma_epilogue_fused` | 5 | |
| `ck_epilogue_fused` | 44 | 32 for the arguments and the call, 8 for the kernel from CK's template (`ck_tile`), 4 for the epilogue (`ck_affine_epilogue`), which is GPU code |
| `ck_epilogue` | 45 | 8 more where its tile is one that CK does not ship |
| `migraphx_epilogue`, `migraphx_epilogue_tuned` | 30, 31 | |

## A file that the list of 1 January does not have

`window/files.sha256` of the record of 1 January has the libraries that the program loads, but not those of `libe16_gpu_time_rocm.so`, which measures the GPU time. The missing ones are `librocprofiler-sdk.so.1.4.1` (SHA-256
da04c997246315ee6f83dc8555efd585716781e2adb017d83214ee027ccfc6d9) and `librocm_sysdeps_dw.so.1`. Neither changed after that window: both are on the disk since 12 October 2026. `run_starts.sh` now lists them.
