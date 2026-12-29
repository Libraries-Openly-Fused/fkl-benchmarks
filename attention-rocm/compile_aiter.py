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
"""Takes the Triton kernels that AMD's aiter library (https://github.com/ROCm/aiter) compiles for E16's configurations, with the tile that aiter chooses itself. aiter's function runs once per
configuration on the GPU, and this script writes the kernel that it started and the arguments of the start:

  python3 compile_aiter.py <aiter's source tree> <kernel folder>        <kernel folder>/aiter/<format>_d<D>_s<S>_c<causal>.hsaco and index.txt, which e16_attention_rocm reads

It is the kernel that flash-attention 2 calls with FLASH_ATTENTION_TRITON_AMD_ENABLE=1 (its interface to aiter's fwd_prefill). aiter's packages are entered without their __init__ files, because those load
the library of CK kernels that aiter compiles.
"""
import os
import sys
import types

import torch
import triton.compiler.compiler
import triton.runtime.jit

PACKAGE = "aiter.ops.triton._triton_kernels.flash_attn_triton_amd"
NAMES = {torch.bfloat16: "bf16", torch.float16: "fp16", torch.float8_e4m3fn: "fp8"}


def main():
    source, folder = sys.argv[1], os.path.join(sys.argv[2], "aiter")
    os.makedirs(folder, exist_ok=True)
    parts = PACKAGE.split(".")
    for name in [".".join(parts[:i]) for i in range(1, len(parts) + 1)] + ["aiter.ops.triton.utils"]:
        module = types.ModuleType(name)
        module.__path__ = [os.path.join(source, *name.split("."))]
        sys.modules[name] = module
    from aiter.ops.triton._triton_kernels.flash_attn_triton_amd import fwd_prefill, utils

    kernels, starts, sources = [], [], []
    run, initialise = triton.runtime.jit.JITFunction.run, triton.compiler.compiler.ASTSource.__init__

    def recorded_run(self, *args, **kwargs):
        starts.append({**dict(zip(self.arg_names, args)), **kwargs})
        kernels.append(run(self, *args, **kwargs))
        return kernels[-1]

    def recorded_source(self, *args, **kwargs):
        initialise(self, *args, **kwargs)
        sources.append(self)

    triton.runtime.jit.JITFunction.run = recorded_run
    triton.compiler.compiler.ASTSource.__init__ = recorded_source
    lines = []
    for dtype in NAMES:
        fp8 = dtype == torch.float8_e4m3fn
        for d in (64, 128):
            for s in (512, 1024, 2048, 4096, 8192):
                bh = 262144 // s
                q, k, v = (torch.zeros((bh, s, 1, d), dtype=dtype, device="cuda") for _ in range(3))   # the values do not matter here
                out = torch.empty(q.shape, dtype=torch.bfloat16 if fp8 else dtype, device="cuda")
                log_sum = torch.empty((bh, 1, s), dtype=torch.float32, device="cuda")
                scales = [torch.ones((bh, 1), device="cuda") for _ in range(3)] if fp8 else [None] * 3
                for causal in (False, True):
                    for record in (kernels, starts, sources):
                        record.clear()
                    fwd_prefill.attention_forward_prefill_triton_impl(q, k, v, out, log_sum, None, d ** -0.5, None, causal, -1, -1, None, "bshd", None, None, None, None, 0.0, None, None, False,
                                                                      utils.USE_EXP2, *scales)
                    assert len(kernels) == len(sources) == 1, "one kernel per call, compiled now (use an empty TRITON_CACHE_DIR)"
                    kernel, start = kernels[0], starts[0]
                    arguments = [f"{p}:{t}:" + ("ptr" if isinstance(start[p], torch.Tensor) else repr(start[p])) for p, t in sources[0].signature.items() if t != "constexpr"]
                    file = f"{NAMES[dtype]}_d{d}_s{s}_c{int(causal)}.hsaco"
                    with open(os.path.join(folder, file), "wb") as f:
                        f.write(kernel.kernel)
                    lines.append(" ".join([NAMES[dtype], str(d), str(s), str(int(causal)), str(start["BLOCK_M"]), str(kernel.metadata.num_warps), str(kernel.metadata.shared), file, str(len(arguments)), *arguments]) + "\n")
    with open(os.path.join(folder, "index.txt"), "w") as f:
        f.writelines(lines)
    print(f"triton {triton.__version__}: {len(lines)} kernels in {folder}")


if __name__ == "__main__":
    main()
