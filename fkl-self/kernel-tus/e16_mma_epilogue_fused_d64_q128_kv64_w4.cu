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

// Part E (the compile cost of one kernel): E16's mma_epilogue_fused kernel at D = 64 with the tile 128 x 64 and 4 warps, alone in its
// translation unit: the fk::FlashAttentionMmaDPP that e16_attention_cu launches for mma_epilogue_fused at D=64 non-causal at S = 512 and 8,192, D=64 causal at S = 8,192
// (Part E's points; the tile is fk::flashAttentionMmaTiles' choice, and split-KV is off at all of them). The code is the program's
// (fkl-self/attention/e16_attention.cu): its includes of FKL, its Point, the variant's argument set (its prepare, from line 1220) and, of
// its launch, the branch of the tile switch that these points take, without the split-KV branch (FKL #435 moved this switch to the caller).
// It is compiled to an object (no main); its kernel's SASS is identical to the program's (Part E's record).
#include <fused_kernel/fused_kernel.h>
#include <fused_kernel/algorithms/basic_ops/arithmetic.h>
#include <fused_kernel/algorithms/attention/attention_operations.h>
#include <fused_kernel/algorithms/attention/flash_attention_mma.h>
#include <fused_kernel/algorithms/basic_ops/memory_operations.h>

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <cstdint>
#include <tuple>
#include <type_traits>

struct Point {
    int d, seq, bh;
    bool causal;
};

void e16_mma_epilogue_fused_d64_q128_kv64_w4(fk::Stream& stream, const Point& pt, __nv_bfloat16* q, __nv_bfloat16* k, __nv_bfloat16* v, __nv_bfloat16* o, const float scale2, const float epiA, const float epiB) {
    constexpr int D = 64;
    const auto set = std::make_tuple(fk::makeAttentionRead<__nv_bfloat16>(q, pt.bh, pt.seq, D), fk::makeAttentionRead<__nv_bfloat16>(k, pt.bh, pt.seq, D), fk::makeAttentionRead<__nv_bfloat16>(v, pt.bh, pt.seq, D),
                                     fk::make_tuple(fk::NoStage{}, fk::NoStage{}, fk::NoStage{}),
                                     fk::make_tuple(fk::MmaM16N8K16Bf16::build(), fk::MmaM16N8K16Bf16::build()),
                                     fk::make_tuple(fk::AttentionInit::build(), fk::KeepScore::build(), fk::MaskOutsideScore::build(), fk::FMax::build(),
                                                    fk::ScaledRowMax::build(scale2), fk::Exp2Difference::build(), fk::MaxChanged::build(),
                                                    fk::Exp2ScaledProbability::build(scale2), fk::Exp2ScaledEdgeProbability::build(scale2),
                                                    fk::Add<float, float, float, fk::UnaryType>::build(), fk::Mul<float, float, float, fk::UnaryType>::build(),
                                                    fk::PackBf16x2::build(), fk::InvSum::build(), fk::Mul<float, float, float, fk::UnaryType>::build().then(fk::Mul<float>::build(epiA)).then(fk::Add<float>::build(epiB))),
                                     fk::Float2ToBf16x2::build().then(fk::PerThreadWrite<fk::ND::_3D, uint>::build(fk::RawPtr<fk::ND::_3D, uint>{
                                         reinterpret_cast<uint*>(o), fk::PtrDims<fk::ND::_3D>(D / 2, pt.seq, pt.bh, 1, D * sizeof(__nv_bfloat16))})),
                                     fk::Mul<float>::build(epiA).then(fk::Add<float>::build(epiB)));
    const auto& [qr, kr, vr, stages, products, softmax, output, epilogue] = set;
    using QIOp = std::decay_t<decltype(qr)>;
    using KIOp = std::decay_t<decltype(kr)>;
    using VIOp = std::decay_t<decltype(vr)>;
    using Stages = std::decay_t<decltype(stages)>;
    using Products = std::decay_t<decltype(products)>;
    using Softmax = std::decay_t<decltype(softmax)>;
    using Output = std::decay_t<decltype(output)>;
    constexpr fk::AttentionStaging KVS = fk::AttentionStaging::COPY;
    using EpiIOp = std::decay_t<decltype(epilogue)>;
    using MmaDPP = fk::FlashAttentionMmaDPP<fk::ParArch::GPU_NVIDIA, D, fk::AttentionStaging::COPY, KVS, QIOp, KIOp, VIOp, Stages, Products, Softmax, Output, 128, 64, 4>;
    fk::executeOperations<MmaDPP>(stream, fk::FlashAttentionMmaDetails{pt.bh, pt.seq, pt.seq, pt.causal}, qr, kr, vr, stages, products, softmax, output);
}
