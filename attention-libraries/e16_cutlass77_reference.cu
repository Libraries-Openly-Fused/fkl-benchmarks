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

// The fp32 reference for e16_cutlass77.cu, in a file of its own: that file is compiled with CUTLASS's --use_fast_math, and the reference of every E16 program is compiled without it.
#include "e16_library_common.h"

// E16's fp32 copy of the first and the last head of a bf16 tensor (gatherHeadsF32)
void e16GatherHeads(const __nv_bfloat16* x, float* out, const int d, const int seq, const int bh) {
    const long perHead = static_cast<long>(seq) * d;
    gatherHeadsF32<false><<<static_cast<int>((2 * perHead + 255) / 256), 256>>>(x, out, perHead, 0, bh - 1, perHead);
    FKLB_CUDA_CHECK(cudaGetLastError());
    FKLB_CUDA_CHECK(cudaDeviceSynchronize());
}

// E16's error of the output o against the fp32 attention of the two heads (errorAgainst)
void e16ErrorAgainst(const __nv_bfloat16* o, const float* const (&ref)[3], const int d, const int seq, const int bh, const bool causal, double& maxErr, double& meanErr) {
    errorAgainst(Point{d, seq, bh, causal}, o, ref[0], ref[1], ref[2], maxErr, meanErr, 1.f, 0.f);
}
