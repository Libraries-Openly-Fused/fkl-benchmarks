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
"""Compiles every graph of the MIGraphX rows of e16_attention_rocm into <kernel folder>/migraphx, one process of e16_rocm_migraphx_compile per graph:

  python3 compile_migraphx.py <e16_rocm_migraphx_compile> <folder of E16's input files> <kernel folder> [own] [tuned] [--a 1.25] [--b 0.5]

own: MIGraphX's own choices (seconds per graph). tuned: its exhaustive tuning, which times all its candidates on the GPU (one to six minutes per graph, about three hours; nothing else should use the GPU).
A file that exists is not made again. MIGraphX opens its parts by their names, so LD_LIBRARY_PATH needs its lib folders and the one of ROCm.
The FP8 graphs hold the scales of Q, K and V as constants: max|x| / 448 of E16's bf16 tensors, as in attention-libraries/e16_fp8_common.h; the check input there has scales of 1 / 448.
"""
import argparse
import array
import struct
import subprocess
import sys
import time

DIMS, SEQS, TOKENS = (64, 128), (512, 1024, 2048, 4096, 8192), 262144


def fp32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def scales(folder, d, s):
    found = []
    with open(f"{folder}/e16_input_d{d}_s{s}_bh{TOKENS // s}.bin", "rb") as f:
        for _ in "QKV":
            values = array.array("H")
            values.fromfile(f, TOKENS * d)
            largest = max(x & 0x7fff for x in set(values))   # bf16: the upper half of an fp32 value
            found.append(fp32(struct.unpack("<f", struct.pack("<I", largest << 16))[0] / 448))
    return fp32(found[0] * found[1]), found[2]


def graphs(folder, kinds, a, b):
    for how in kinds:
        for s in SEQS:
            for d in DIMS:
                bh = TOKENS // s
                for mask in ("none", "matrix", "kvcache"):
                    if how == "tuned" and mask == "matrix":   # a causal mask: only the faster graph of the two is tuned
                        continue
                    for kind in ("bf16", "fp16", "int8kv", "fp8kv"):
                        yield [kind, d, s, bh, mask, how]
                    yield ["bf16", d, s, bh, mask, how, "affine", a, b]
                    if how == "own" and mask != "kvcache" and s < 8192:   # S = 8192: the scores of all heads (8.6 GB) do not fit into the memory of the RX 9060
                        qk, v = scales(folder, d, s)
                        yield ["fp8", d, s, bh, mask, how, "scales", f"{qk:.9g}", f"{v:.9g}"]
                    if how == "own" and mask != "kvcache":   # the switch that puts the conversion of K and V into the attention kernel
                        for kind in ("int8kv", "fp8kv"):
                            yield [kind, d, s, bh, mask, "inputfusion"]
        if how == "own":
            one = fp32(1 / 448)
            yield ["fp8", 64, 4096, 4, "none", how, "scales", f"{fp32(one * one):.9g}", f"{one:.9g}"]   # the check input


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("compiler")
    p.add_argument("inputs")
    p.add_argument("kernels")
    p.add_argument("how", nargs="*", default=["own", "tuned"], choices=["own", "tuned"])
    p.add_argument("--a", default="1.25")
    p.add_argument("--b", default="0.5")
    o = p.parse_args()
    failed = 0
    for g in graphs(o.inputs, o.how, o.a, o.b):
        start = time.time()
        r = subprocess.run([o.compiler, o.kernels + "/migraphx"] + [str(x) for x in g], capture_output=True, text=True)
        failed += r.returncode != 0
        print(f"{time.time() - start:6.1f} s  {' '.join(map(str, g))}: {(r.stdout if r.returncode == 0 else r.stderr).strip().splitlines()[-1][:300]}", flush=True)
    print(f"{failed} graphs failed")
    return failed != 0


if __name__ == "__main__":
    sys.exit(main())
