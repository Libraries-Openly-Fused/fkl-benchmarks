// Copyright 2026 Oscar Amoros Huguet
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Part E (the compile cost): E16's mma_fp8kv_fused call at D = 128, alone in its translation unit, with the short fk::FlashAttentionMmaDPP, whose
// executor chooses the tiles at run time. So the unit compiles two kernels, with 4 warps: the tile 128 x 32 (dense calls) and
// 64 x 32 (causal ones). E16's rows launch both. Up to FKL 37a47fd4 it was one kernel, 64 x 32. The code is the program's (fkl-self/attention/e16_attention.cu): its includes of FKL, its Point, the variant's
// argument set (its prepare) and its launch. It is compiled to an object (no main); the SASS of its kernels is identical to the program's.
#include <fused_kernel/fused_kernel.h>
#include <fused_kernel/algorithms/basic_ops/arithmetic.h>
#include <fused_kernel/algorithms/attention/attention_operations.h>
#include <fused_kernel/algorithms/attention/flash_attention_mma.h>
#include <fused_kernel/algorithms/basic_ops/memory_operations.h>

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <cstdint>
#include <tuple>

struct Point {
    int d, seq, bh;
    bool causal;
};

void e16_mma_fp8kv_fused_d128(fk::Stream& stream, const Point& pt, __nv_bfloat16* q, int8_t* kf8, int8_t* vf8, float* kf8s, float* vf8s, __nv_bfloat16* o, const float scale2) {
    constexpr int D = 128;
    const auto set = std::make_tuple(fk::makeAttentionRead<__nv_bfloat16>(q, pt.bh, pt.seq, D), fk::makeAttentionRead<int8_t>(kf8, pt.bh, pt.seq, D), fk::makeAttentionRead<int8_t>(vf8, pt.bh, pt.seq, D),
                                     fk::make_tuple(fk::NoStage{}, fk::TokenDequantStage<__nv_fp8_e4m3>::build({kf8s, pt.seq}), fk::TokenDequantStage<__nv_fp8_e4m3>::build({vf8s, pt.seq})),
                                     fk::make_tuple(fk::MmaM16N8K16Bf16::build(), fk::MmaM16N8K16Bf16::build()),
                                     fk::make_tuple(fk::AttentionInit::build(), fk::KeepScore::build(), fk::MaskOutsideScore::build(), fk::FMax::build(),
                                                    fk::ScaledRowMax::build(scale2), fk::Exp2Difference::build(), fk::MaxChanged::build(),
                                                    fk::Exp2ScaledProbability::build(scale2), fk::Exp2ScaledEdgeProbability::build(scale2),
                                                    fk::Add<float, float, float, fk::UnaryType>::build(), fk::Mul<float, float, float, fk::UnaryType>::build(),
                                                    fk::PackBf16x2::build(), fk::InvSum::build(), fk::Mul<float, float, float, fk::UnaryType>::build()),
                                     fk::Float2ToBf16x2::build().then(fk::PerThreadWrite<fk::ND::_3D, uint>::build(fk::RawPtr<fk::ND::_3D, uint>{
                                         reinterpret_cast<uint*>(o), fk::PtrDims<fk::ND::_3D>(D / 2, pt.seq, pt.bh, 1, D * sizeof(__nv_bfloat16))})));
    const auto& [qr, kr, vr, stages, products, softmax, output] = set;
    fk::executeOperations<fk::FlashAttentionMmaDPP<fk::ParArch::GPU_NVIDIA, D, fk::AttentionStaging::COPY, fk::AttentionStaging::COPY_THEN_STAGE>>(
        stream, fk::FlashAttentionMmaDetails{pt.bh, pt.seq, pt.seq, pt.causal}, qr, kr, vr, stages, products, softmax, output);
}
