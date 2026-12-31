/* Copyright 2026 Oscar Amoros Huguet

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License. */

// The fp32 reference (also for e16_cutlass88.cu) and the separate steps for e16_cutlass77.cu, in a file of its own: those files are compiled with CUTLASS's --use_fast_math, and the reference and the
// steps of every E16 program are compiled without it.
#include "e16_cutlass_steps.h"
#include "e16_library_common.h"

// E16's fp32 copy of the first and the last head of a bf16 tensor (gatherHeadsF32)
void e16GatherHeads(const __nv_bfloat16* x, float* out, const int d, const int seq, const int bh) {
    const long perHead = static_cast<long>(seq) * d;
    gatherHeadsF32<false><<<static_cast<int>((2 * perHead + 255) / 256), 256>>>(x, out, perHead, 0, bh - 1, perHead);
    FKLB_CUDA_CHECK(cudaGetLastError());
    FKLB_CUDA_CHECK(cudaDeviceSynchronize());
}

// the same of an e4m3 tensor with one fp32 scale per token (gatherHeadsQuant)
void e16GatherHeadsE4m3(const int8_t* x, const float* scales, float* out, const int d, const int seq, const int bh) {
    const long perHead = static_cast<long>(seq) * d;
    gatherHeadsQuant<true><<<static_cast<int>((2 * perHead + 255) / 256), 256>>>(x, scales, out, perHead, 0, bh - 1, perHead, d);
    FKLB_CUDA_CHECK(cudaGetLastError());
    FKLB_CUDA_CHECK(cudaDeviceSynchronize());
}

// E16's error of the output o against affA * (the fp32 attention of the two heads) + affB (errorAgainst)
void e16ErrorAgainst(const __nv_bfloat16* o, const float* const (&ref)[3], const int d, const int seq, const int bh, const bool causal, double& maxErr, double& meanErr, const float affA, const float affB) {
    errorAgainst(Point{d, seq, bh, causal}, o, ref[0], ref[1], ref[2], maxErr, meanErr, affA, affB);
}

// the separate steps, launched as in e16_cutlass.cu: o = o * a + b in place, and K and V from e4m3 to bf16
void e16LaunchAffine(__nv_bfloat16* o, const size_t n8, const float a, const float b, cudaStream_t stream) { affineBf16x8<<<(n8 + 255) / 256, 256, 0, stream>>>(o, n8, a, b); }
void e16LaunchDequant(const int d, const int8_t* kq, const float* ks, const int8_t* vq, const float* vs, __nv_bfloat16* ko, __nv_bfloat16* vo, const long tokens, cudaStream_t stream) {
    const dim3 grid((tokens * (d / 16) + 255) / 256, 1, 2);   // one thread per 16 values, z = K, V
    if (d == 64) { dequantKVe4m3x16<64><<<grid, 256, 0, stream>>>(kq, ks, vq, vs, ko, vo, tokens); } else { dequantKVe4m3x16<128><<<grid, 256, 0, stream>>>(kq, ks, vq, vs, ko, vo, tokens); }
}
