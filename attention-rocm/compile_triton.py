# Copyright 2026 Oscar Amoros Huguet
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Compiles E16's Triton kernel (triton/e16_fused_attention_fwd.py) for gfx1200 with every plan of its autotuner, in bf16, fp16 and fp8 (e4m3, bf16 output), without a GPU:

  python3 compile_triton.py <kernel folder>        writes <kernel folder>/triton/<format>_d<D>_c<causal>_<plan>.hsaco and index.txt, which e16_attention_rocm reads

The specialisation is the one that Triton's launcher makes for E16's tensors: pointers aligned to 16 bytes, all sizes and strides multiples of 16, and tensors of less than 2 GiB, which it tells the
compiler on AMD GPUs (tt.pointer_range). Without the last one the kernels are longer and slower.
"""
import itertools
import os
import sys

import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "triton"))
import e16_fused_attention_fwd as e16  # noqa: E402

FORMATS = {"bf16": ("*bf16", "*bf16"), "fp16": ("*fp16", "*fp16"), "fp8": ("*fp8e4nv", "*bf16")}   # Q, K, V; output
INTEGERS = ("stride_qh", "stride_qm", "stride_kh", "stride_kn", "stride_vh", "stride_vn", "stride_oh", "stride_om", "N_CTX")


def main():
    folder = os.path.join(sys.argv[1], "triton")
    os.makedirs(folder, exist_ok=True)
    lines = []
    for (name, (kind, out)), d, causal in itertools.product(FORMATS.items(), (64, 128), (False, True)):
        signature = {"Q": kind, "K": kind, "V": kind, "Out": out, "sm_scale": "fp32", **{i: "i32" for i in INTEGERS}, **{c: "constexpr" for c in ("HEAD_DIM", "BLOCK_M", "BLOCK_N", "CAUSAL")}}
        attributes = {(i,): [["tt.divisibility", 16]] + ([["tt.pointer_range", 32]] if signature[p][0] == "*" else [])
                      for i, p in enumerate(signature) if signature[p] not in ("fp32", "constexpr")}
        for c in e16._configs():
            m, n = c.kwargs["BLOCK_M"], c.kwargs["BLOCK_N"]
            source = ASTSource(fn=e16._attn_fwd.fn, signature=signature, attrs=attributes, constexprs={"HEAD_DIM": d, "BLOCK_M": m, "BLOCK_N": n, "CAUSAL": causal})
            kernel = triton.compile(source, target=GPUTarget("hip", "gfx1200", 32), options={"num_warps": c.num_warps, "num_stages": c.num_stages})
            plan = f"m{m}_n{n}_s{c.num_stages}_w{c.num_warps}"
            file = f"{name}_d{d}_c{int(causal)}_{plan}.hsaco"
            with open(os.path.join(folder, file), "wb") as f:
                f.write(kernel.kernel)
            lines.append(f"{name} {d} {int(causal)} {plan} {m} {c.num_warps} {kernel.metadata.shared} {file}\n")
    with open(os.path.join(folder, "index.txt"), "w") as f:
        f.writelines(lines)
    print(f"triton {triton.__version__}: {len(lines)} kernels in {folder}")


if __name__ == "__main__":
    main()
