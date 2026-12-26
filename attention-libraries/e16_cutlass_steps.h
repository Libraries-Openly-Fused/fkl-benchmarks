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

// The separate steps of the CUTLASS compositions, for e16_cutlass.cu (example 41) and e16_cutlass77.cu (example 77): plain CUDA kernels, vectorised (see e16_cutlass.cu)
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace {

// The separate dequantisation, K and V (z = 0, 1) to bf16 buffers in one kernel: 16 e4m3 values of one token per thread (D is a multiple of 16), read with one 16-byte
// load and written with two 16-byte stores. Per element the arithmetic of fk::TokenDequantStage<__nv_fp8_e4m3> (mma_fp8kv_separate of e16_attention.cu): the e4m3 value to float, times the fp32 scale
// of its token, rounded once to bf16
template <int D>
__global__ void dequantKVe4m3x16(const int8_t* kq, const float* ks, const int8_t* vq, const float* vs, __nv_bfloat16* ko, __nv_bfloat16* vo, const long tokens) {
    static_assert(D % 16 == 0, "16 values of one token per thread");
    const int8_t* q = blockIdx.z == 0 ? kq : vq;
    const float* s = blockIdx.z == 0 ? ks : vs;
    __nv_bfloat16* o = blockIdx.z == 0 ? ko : vo;
    const long i = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;   // the group of 16 values
    if (i >= tokens * (D / 16)) { return; }
    const float scale = s[i / (D / 16)];
    const uint4 in = reinterpret_cast<const uint4*>(q)[i];
    const unsigned char* bytes = reinterpret_cast<const unsigned char*>(&in);
    uint4 out[2];
    __nv_bfloat16* values = reinterpret_cast<__nv_bfloat16*>(out);
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        __nv_fp8_e4m3 f8;
        f8.__x = static_cast<__nv_fp8_storage_t>(bytes[j]);
        values[j] = __float2bfloat16(static_cast<float>(f8) * scale);
    }
    reinterpret_cast<uint4*>(o)[2 * i] = out[0];
    reinterpret_cast<uint4*>(o)[2 * i + 1] = out[1];
}

// The separate epilogue, o = o * a + b in place: 8 bf16 per thread (n is a multiple of 8: n = BH x S x D), one 16-byte load and one 16-byte store. Per element the
// arithmetic of E16's affineBf16 (e16_attention.cu)
__global__ void affineBf16x8(__nv_bfloat16* o, const size_t n8, const float a, const float b) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n8) { return; }
    uint4 u = reinterpret_cast<const uint4*>(o)[i];
    __nv_bfloat16* values = reinterpret_cast<__nv_bfloat16*>(&u);
#pragma unroll
    for (int j = 0; j < 8; ++j) { values[j] = __float2bfloat16(__bfloat162float(values[j]) * a + b); }
    reinterpret_cast<uint4*>(o)[i] = u;
}

}  // namespace
