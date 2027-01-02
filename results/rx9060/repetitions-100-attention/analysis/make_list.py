#!/usr/bin/env python3
"""make_list.py <list.csv>: writes the comparisons of the attention rows of the RX 9060 for scripts/repetitions_tables.py (its first lines explain the columns), each one for the whole call (experiment attention)
and for the GPU time (attention-gpu). The labels are those of the lines of the RTX 4090 in scripts/repetitions_printed.csv where the comparison is the same. A name with ? exists only at some points:
CK's own tiles only where the pass over the tiles found a faster one, MIGraphX's KV-cache graph only with a causal mask, its tuned graph without the cache only without a mask."""
import csv
import sys

CK = "ck_fmha{0} ck_fmha{0}_alt?"
MGX = "migraphx{0} migraphx{0}_tuned? migraphx_kvcache{0}? migraphx_kvcache{0}_tuned?"
OTHERS = CK + " flash_attn{0} flash{0} triton{0} aiter_triton{0} " + MGX
FUSION = "migraphx_{0} migraphx_{0}_tuned? migraphx_{0}_inputfusion migraphx_kvcache_{0}? migraphx_kvcache_{0}_tuned?"
P = "d64_c0_s512"
ratio = [   # label, points, a, b: time of a / time of b
    ("attention, plain bf16: of the throughput of the best of the other implementations", "*", OTHERS.format(""), "mma_raw"),
    ("attention, plain bf16: the best of CK and Triton", "*", "ck_fmha ck_fmha_alt? flash_attn triton aiter_triton", "mma_raw"),
    ("attention, plain bf16: CK's own choice", "*", "ck_fmha", "mma_raw"),
    ("attention, plain bf16: PyTorch", "*", "flash", "mma_raw"),
    ("attention, plain bf16: Triton", "*", "triton aiter_triton", "mma_raw"),
    ("attention, plain bf16: MIGraphX", "*", MGX.format(""), "mma_raw"),
    ("attention, fp16 of the bf16 time", "*", "fkl_fp16", "mma_raw"),
    ("attention, fp8 products of the bf16 time", "*", "fkl_fp8", "mma_raw"),
    ("attention, fp16: the best of the other implementations", "*", OTHERS.format("_fp16"), "fkl_fp16"),
    ("attention, fp8 products: the best of the other implementations", "*", "ck_fmha_fp8 ck_fmha_fp8_alt? triton_fp8 aiter_triton_fp8 migraphx_fp8?", "fkl_fp8"),
    ("fig:attcompose, affine, CK", "*", "ck_epilogue", "mma_epilogue_fused"),
    ("fig:attcompose, affine, MIGraphX", "*", MGX.format("_epilogue"), "mma_epilogue_fused"),
    ("fig:attcompose, fp8 cache, CK", "*", "ck_fp8dequant", "mma_fp8kv_fused"),
    ("fig:attcompose, fp8 cache, MIGraphX", "*", FUSION.format("fp8kv"), "mma_fp8kv_fused"),
    ("attention, int8 cache, CK", "*", "ck_int8dequant", "mma_int8kv_fused"),
    ("attention, int8 cache, MIGraphX", "*", FUSION.format("int8kv"), "mma_int8kv_fused"),
    ("attention, affine: FKL's own two kernels", "*", "mma_epilogue_separate", "mma_epilogue_fused"),
    ("attention, fp8 cache: FKL's own three kernels", "*", "mma_fp8kv_separate", "mma_fp8kv_fused"),
    ("attention, int8 cache: FKL's own three kernels", "*", "mma_int8kv_separate", "mma_int8kv_fused"),
]
table = [("attention only", "mma_raw", ["ck_fmha", "ck_fmha_alt", "flash_attn", "flash", "triton", "aiter_triton", "migraphx", "migraphx_tuned"]),
         ("with the affine transformation of the output", "mma_epilogue_fused", ["mma_epilogue_separate", "ck_epilogue", "migraphx_epilogue", "migraphx_epilogue_tuned"]),
         ("with the fp8 K and V dequantization", "mma_fp8kv_fused", ["mma_fp8kv_separate", "ck_fp8dequant", "migraphx_fp8kv", "migraphx_fp8kv_tuned", "migraphx_fp8kv_inputfusion"]),
         ("with the int8 K and V dequantization", "mma_int8kv_fused", ["mma_int8kv_separate", "ck_int8dequant", "migraphx_int8kv", "migraphx_int8kv_tuned", "migraphx_int8kv_inputfusion"])]
rows = [(label, "ratio", points, a, b) for label, points, a, b in ratio]
for part, fkl, others in table:
    rows.append((f"tab:attention, {part}, {fkl}", "time", P, fkl, ""))
    for x in others:
        rows += [(f"tab:attention, {part}, {x}", "time", P, x, ""), (f"tab:attention, {part}, {x}", "ratio", P, x, fkl)]
with open(sys.argv[1], "w", newline="") as f:
    f.write("# written by make_list.py: the comparisons of the attention rows of the RX 9060, time of a / time of b (above 1: b is faster)\n")
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["label", "what", "gpu", "experiment", "points", "a", "b", "old_record", "old_a", "old_b"])
    for experiment in ("attention", "attention-gpu"):
        w.writerows((label, what, "rx9060", experiment, points, a, b, "", "", "") for label, what, points, a, b in rows)
