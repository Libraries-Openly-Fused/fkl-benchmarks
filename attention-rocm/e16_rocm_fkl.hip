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

// E16 on AMD GPUs, the rows of FKL: the calls of fkl-self/attention/e16_attention.cu and e16_fp8.cu with fk::ParArch::GPU_AMD, the same data parallel pattern (the short fk::FlashAttentionMmaDPP, whose
// executor chooses the tiles, fk::flashAttentionMmaTiles) with the same operations. The matrix products are the instructions of RDNA4 (v_wmma_f32_16x16x16_*).
//   mma_raw                      Q, K, V in bf16, both products in bf16
//   fkl_fp16, fkl_fp8            both products in fp16 (fp16 output), in e4m3 (one scale for each of Q, K and V; the probabilities in e4m3 relative to the largest one of their row, times 2^8)
//   mma_epilogue_fused           mma_raw with o * a + b in registers before the write
//   mma_epilogue_separate        mma_raw, then affineBf16, the kernel of e16_attention.cu: one value per thread
//   mma_int8kv_*, mma_fp8kv_*    K and V in int8 or e4m3 with one fp32 scale per token: converted inside the kernel (fused), or first by the library in two kernels (separate)
#include "e16_rocm_rows.h"

#include <fused_kernel/fused_kernel.h>
#include <fused_kernel/algorithms/attention/attention_operations.h>
#include <fused_kernel/algorithms/attention/flash_attention.h>
#include <fused_kernel/algorithms/attention/flash_attention_mma.h>
#include <fused_kernel/algorithms/basic_ops/arithmetic.h>
#include <fused_kernel/algorithms/basic_ops/memory_operations.h>

#include <tuple>

namespace e16 {
namespace {

// the separate epilogue kernel of e16_attention.cu: o = o * a + b, in place
__global__ void affineBf16(fk::bf16* o, const size_t n, const float a, const float b) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) { o[i] = __float2bfloat16(__bfloat162float(o[i]) * a + b); }
}

template <int D>
void addRows(const Buffers& x, std::vector<Row>& rows) {
    const Point pt = x.pt;
    const size_t n = x.n();
    const float epiA = x.a, epiB = x.b;
    const uint kvWidth = static_cast<uint>(pt.seq) * D / 8;   // the separate conversions: a row is a head, a thread writes 8 values
    static fk::Stream_<fk::ParArch::GPU_AMD> stream(x.stream);
    // The scale 1/sqrt(D) times log2(e), because the operations of the softmax work in base 2; for fkl_fp8 also times the scales of Q and K. The scale of V goes into the factor of a row
    const float scale = 1.f / std::sqrt(static_cast<float>(D));
    const float scale2 = scale * 1.4426950408889634f;
    const float scale8 = scale2 * x.scales[0] * x.scales[1], scaleV = x.scales[2];

    rows.push_back(makeRow(x.stream, "mma_raw", Inputs::BF16, "both products in bf16 (MmaBf16)",
        [=] { return std::make_tuple(fk::makeAttentionRead<fk::bf16>(reinterpret_cast<const fk::bf16*>(x.q), pt.bh, pt.seq, D), fk::makeAttentionRead<fk::bf16>(reinterpret_cast<const fk::bf16*>(x.k), pt.bh, pt.seq, D), fk::makeAttentionRead<fk::bf16>(reinterpret_cast<const fk::bf16*>(x.v), pt.bh, pt.seq, D),
                                 fk::make_tuple(fk::NoStage{}, fk::NoStage{}, fk::NoStage{}),
                                 fk::make_tuple(fk::MmaBf16::build(), fk::MmaBf16::build()),
                                 fk::make_tuple(fk::AttentionInit::build(), fk::KeepScore::build(), fk::MaskOutsideScore::build(), fk::FMax::build(),
                                                fk::ScaledRowMax::build(scale2), fk::Exp2Difference::build(), fk::MaxChanged::build(),
                                                fk::Exp2ScaledProbability::build(scale2), fk::Exp2ScaledEdgeProbability::build(scale2),
                                                fk::Add<float, float, float, fk::UnaryType>::build(), fk::Mul<float, float, float, fk::UnaryType>::build(),
                                                fk::PackBf16x2::build(), fk::InvSum::build(), fk::Mul<float, float, float, fk::UnaryType>::build()),
                                 fk::Float2ToBf16x2::build().then(fk::PerThreadWrite<fk::ND::_3D, uint>::build(fk::RawPtr<fk::ND::_3D, uint>{
                                     reinterpret_cast<uint*>(x.o), fk::PtrDims<fk::ND::_3D>(D / 2, pt.seq, pt.bh, 1, D * sizeof(uint16_t))}))); },
        [=](const auto& set) {
            const auto& [qr, kr, vr, stages, products, softmax, output] = set;
            fk::executeOperations<fk::FlashAttentionMmaDPP<fk::ParArch::GPU_AMD, D>>(
                stream, fk::FlashAttentionMmaDetails{pt.bh, pt.seq, pt.seq, pt.causal}, qr, kr, vr, stages, products, softmax, output);
        }));
    rows.push_back(makeRow(x.stream, "fkl_fp16", Inputs::FP16, "both products in fp16 (MmaF16); fp16 output",
        [=] { return std::make_tuple(fk::makeAttentionRead<fk::fp16>(reinterpret_cast<const fk::fp16*>(x.qf16), pt.bh, pt.seq, D), fk::makeAttentionRead<fk::fp16>(reinterpret_cast<const fk::fp16*>(x.kf16), pt.bh, pt.seq, D), fk::makeAttentionRead<fk::fp16>(reinterpret_cast<const fk::fp16*>(x.vf16), pt.bh, pt.seq, D),
                                 fk::make_tuple(fk::NoStage{}, fk::NoStage{}, fk::NoStage{}),
                                 fk::make_tuple(fk::MmaF16::build(), fk::MmaF16::build()),
                                 fk::make_tuple(fk::AttentionInit::build(), fk::KeepScore::build(), fk::MaskOutsideScore::build(), fk::FMax::build(),
                                                fk::ScaledRowMax::build(scale2), fk::Exp2Difference::build(), fk::MaxChanged::build(),
                                                fk::Exp2ScaledProbability::build(scale2), fk::Exp2ScaledEdgeProbability::build(scale2),
                                                fk::Add<float, float, float, fk::UnaryType>::build(), fk::Mul<float, float, float, fk::UnaryType>::build(),
                                                fk::PackF16x2::build(), fk::InvSum::build(), fk::Mul<float, float, float, fk::UnaryType>::build()),
                                 fk::Float2ToF16x2::build().then(fk::PerThreadWrite<fk::ND::_3D, uint>::build(fk::RawPtr<fk::ND::_3D, uint>{
                                     reinterpret_cast<uint*>(x.o), fk::PtrDims<fk::ND::_3D>(D / 2, pt.seq, pt.bh, 1, D * sizeof(uint16_t))}))); },
        [=](const auto& set) {
            const auto& [qr, kr, vr, stages, products, softmax, output] = set;
            fk::executeOperations<fk::FlashAttentionMmaDPP<fk::ParArch::GPU_AMD, D>>(
                stream, fk::FlashAttentionMmaDetails{pt.bh, pt.seq, pt.seq, pt.causal}, qr, kr, vr, stages, products, softmax, output);
        }));
    rows.back().fp16 = true;
    rows.push_back(makeRow(x.stream, "fkl_fp8", Inputs::FP8, "both products in fp8 (e4m3 x e4m3; MmaE4m3); bf16 output",
        [=] { return std::make_tuple(fk::makeAttentionRead<fk::e4m3>(reinterpret_cast<const fk::e4m3*>(x.q8), pt.bh, pt.seq, D), fk::makeAttentionRead<fk::e4m3>(reinterpret_cast<const fk::e4m3*>(x.k8), pt.bh, pt.seq, D), fk::makeAttentionRead<fk::e4m3>(reinterpret_cast<const fk::e4m3*>(x.v8), pt.bh, pt.seq, D),
                                 fk::make_tuple(fk::NoStage{}, fk::NoStage{}, fk::NoStage{}),
                                 fk::make_tuple(fk::MmaE4m3::build(), fk::MmaE4m3::build()),
                                 fk::make_tuple(fk::AttentionInit::build(), fk::KeepScore::build(), fk::MaskOutsideScore::build(), fk::FMax::build(),
                                                fk::ScaledShiftedRowMax::build({scale8, 8.f}), fk::Exp2Difference::build(), fk::MaxChanged::build(),
                                                fk::Exp2ScaledProbability::build(scale8), fk::Exp2ScaledEdgeProbability::build(scale8),
                                                fk::Add<float, float, float, fk::UnaryType>::build(), fk::Mul<float, float, float, fk::UnaryType>::build(),
                                                fk::PackE4m3x4::build(), fk::InvSum::build().then(fk::Mul<float>::build(scaleV)), fk::Mul<float, float, float, fk::UnaryType>::build()),
                                 fk::Float2ToBf16x2::build().then(fk::PerThreadWrite<fk::ND::_3D, uint>::build(fk::RawPtr<fk::ND::_3D, uint>{
                                     reinterpret_cast<uint*>(x.o), fk::PtrDims<fk::ND::_3D>(D / 2, pt.seq, pt.bh, 1, D * sizeof(uint16_t))}))); },
        [=](const auto& set) {
            const auto& [qr, kr, vr, stages, products, softmax, output] = set;
            fk::executeOperations<fk::FlashAttentionMmaDPP<fk::ParArch::GPU_AMD, D>>(
                stream, fk::FlashAttentionMmaDetails{pt.bh, pt.seq, pt.seq, pt.causal}, qr, kr, vr, stages, products, softmax, output);
        }));
    rows.push_back(makeRow(x.stream, "mma_epilogue_fused", Inputs::BF16, "the affine step fused after the attention",
        [=] { return std::make_tuple(fk::makeAttentionRead<fk::bf16>(reinterpret_cast<const fk::bf16*>(x.q), pt.bh, pt.seq, D), fk::makeAttentionRead<fk::bf16>(reinterpret_cast<const fk::bf16*>(x.k), pt.bh, pt.seq, D), fk::makeAttentionRead<fk::bf16>(reinterpret_cast<const fk::bf16*>(x.v), pt.bh, pt.seq, D),
                                 fk::make_tuple(fk::NoStage{}, fk::NoStage{}, fk::NoStage{}),
                                 fk::make_tuple(fk::MmaBf16::build(), fk::MmaBf16::build()),
                                 fk::make_tuple(fk::AttentionInit::build(), fk::KeepScore::build(), fk::MaskOutsideScore::build(), fk::FMax::build(),
                                                fk::ScaledRowMax::build(scale2), fk::Exp2Difference::build(), fk::MaxChanged::build(),
                                                fk::Exp2ScaledProbability::build(scale2), fk::Exp2ScaledEdgeProbability::build(scale2),
                                                fk::Add<float, float, float, fk::UnaryType>::build(), fk::Mul<float, float, float, fk::UnaryType>::build(),
                                                fk::PackBf16x2::build(), fk::InvSum::build(), fk::Mul<float, float, float, fk::UnaryType>::build().then(fk::Mul<float>::build(epiA)).then(fk::Add<float>::build(epiB))),
                                 fk::Float2ToBf16x2::build().then(fk::PerThreadWrite<fk::ND::_3D, uint>::build(fk::RawPtr<fk::ND::_3D, uint>{
                                     reinterpret_cast<uint*>(x.o), fk::PtrDims<fk::ND::_3D>(D / 2, pt.seq, pt.bh, 1, D * sizeof(uint16_t))}))); },
        [=](const auto& set) {
            const auto& [qr, kr, vr, stages, products, softmax, output] = set;
            fk::executeOperations<fk::FlashAttentionMmaDPP<fk::ParArch::GPU_AMD, D>>(
                stream, fk::FlashAttentionMmaDetails{pt.bh, pt.seq, pt.seq, pt.causal}, qr, kr, vr, stages, products, softmax, output);
        }));
    rows.back().affine = true;
    rows.push_back(makeRow(x.stream, "mma_epilogue_separate", Inputs::BF16, "mma_raw; then affineBf16 (one value per thread)",
        [=] { return std::make_tuple(fk::makeAttentionRead<fk::bf16>(reinterpret_cast<const fk::bf16*>(x.q), pt.bh, pt.seq, D), fk::makeAttentionRead<fk::bf16>(reinterpret_cast<const fk::bf16*>(x.k), pt.bh, pt.seq, D), fk::makeAttentionRead<fk::bf16>(reinterpret_cast<const fk::bf16*>(x.v), pt.bh, pt.seq, D),
                                 fk::make_tuple(fk::NoStage{}, fk::NoStage{}, fk::NoStage{}),
                                 fk::make_tuple(fk::MmaBf16::build(), fk::MmaBf16::build()),
                                 fk::make_tuple(fk::AttentionInit::build(), fk::KeepScore::build(), fk::MaskOutsideScore::build(), fk::FMax::build(),
                                                fk::ScaledRowMax::build(scale2), fk::Exp2Difference::build(), fk::MaxChanged::build(),
                                                fk::Exp2ScaledProbability::build(scale2), fk::Exp2ScaledEdgeProbability::build(scale2),
                                                fk::Add<float, float, float, fk::UnaryType>::build(), fk::Mul<float, float, float, fk::UnaryType>::build(),
                                                fk::PackBf16x2::build(), fk::InvSum::build(), fk::Mul<float, float, float, fk::UnaryType>::build()),
                                 fk::Float2ToBf16x2::build().then(fk::PerThreadWrite<fk::ND::_3D, uint>::build(fk::RawPtr<fk::ND::_3D, uint>{
                                     reinterpret_cast<uint*>(x.o), fk::PtrDims<fk::ND::_3D>(D / 2, pt.seq, pt.bh, 1, D * sizeof(uint16_t))}))); },
        [=](const auto& set) {
            const auto& [qr, kr, vr, stages, products, softmax, output] = set;
            fk::executeOperations<fk::FlashAttentionMmaDPP<fk::ParArch::GPU_AMD, D>>(
                stream, fk::FlashAttentionMmaDetails{pt.bh, pt.seq, pt.seq, pt.causal}, qr, kr, vr, stages, products, softmax, output);
            affineBf16<<<(n + 255) / 256, 256, 0, x.stream>>>(reinterpret_cast<fk::bf16*>(x.o), n, epiA, epiB);
        }));
    rows.back().affine = true;
    rows.push_back(makeRow(x.stream, "mma_int8kv_fused", Inputs::INT8_KV, "K and V in int8 with one scale per token converted inside the kernel",
        [=] { return std::make_tuple(fk::makeAttentionRead<fk::bf16>(reinterpret_cast<const fk::bf16*>(x.q), pt.bh, pt.seq, D), fk::makeAttentionRead<int8_t>(reinterpret_cast<const int8_t*>(x.kv8[0][0]), pt.bh, pt.seq, D), fk::makeAttentionRead<int8_t>(reinterpret_cast<const int8_t*>(x.kv8[0][1]), pt.bh, pt.seq, D),
                                 fk::make_tuple(fk::NoStage{}, fk::TokenDequantStage<int8_t>::build({x.kv8Scales[0][0], pt.seq}), fk::TokenDequantStage<int8_t>::build({x.kv8Scales[0][1], pt.seq})),
                                 fk::make_tuple(fk::MmaBf16::build(), fk::MmaBf16::build()),
                                 fk::make_tuple(fk::AttentionInit::build(), fk::KeepScore::build(), fk::MaskOutsideScore::build(), fk::FMax::build(),
                                                fk::ScaledRowMax::build(scale2), fk::Exp2Difference::build(), fk::MaxChanged::build(),
                                                fk::Exp2ScaledProbability::build(scale2), fk::Exp2ScaledEdgeProbability::build(scale2),
                                                fk::Add<float, float, float, fk::UnaryType>::build(), fk::Mul<float, float, float, fk::UnaryType>::build(),
                                                fk::PackBf16x2::build(), fk::InvSum::build(), fk::Mul<float, float, float, fk::UnaryType>::build()),
                                 fk::Float2ToBf16x2::build().then(fk::PerThreadWrite<fk::ND::_3D, uint>::build(fk::RawPtr<fk::ND::_3D, uint>{
                                     reinterpret_cast<uint*>(x.o), fk::PtrDims<fk::ND::_3D>(D / 2, pt.seq, pt.bh, 1, D * sizeof(uint16_t))}))); },
        [=](const auto& set) {
            const auto& [qr, kr, vr, stages, products, softmax, output] = set;
            fk::executeOperations<fk::FlashAttentionMmaDPP<fk::ParArch::GPU_AMD, D, fk::AttentionStaging::COPY, fk::AttentionStaging::COPY_THEN_STAGE>>(
                stream, fk::FlashAttentionMmaDetails{pt.bh, pt.seq, pt.seq, pt.causal}, qr, kr, vr, stages, products, softmax, output);
        }));
    rows.push_back(makeRow(x.stream, "mma_int8kv_separate", Inputs::INT8_KV, "fk::TransformDPP with fk::TokenDequantStage for K and for V (8 values per thread); then mma_raw",
        [=] { return std::make_tuple(fk::makeAttentionRead<fk::bf16>(reinterpret_cast<const fk::bf16*>(x.q), pt.bh, pt.seq, D), fk::makeAttentionRead<fk::bf16>(reinterpret_cast<const fk::bf16*>(x.converted[0]), pt.bh, pt.seq, D), fk::makeAttentionRead<fk::bf16>(reinterpret_cast<const fk::bf16*>(x.converted[1]), pt.bh, pt.seq, D),
                                 fk::make_tuple(fk::NoStage{}, fk::NoStage{}, fk::NoStage{}),
                                 fk::make_tuple(fk::MmaBf16::build(), fk::MmaBf16::build()),
                                 fk::make_tuple(fk::AttentionInit::build(), fk::KeepScore::build(), fk::MaskOutsideScore::build(), fk::FMax::build(),
                                                fk::ScaledRowMax::build(scale2), fk::Exp2Difference::build(), fk::MaxChanged::build(),
                                                fk::Exp2ScaledProbability::build(scale2), fk::Exp2ScaledEdgeProbability::build(scale2),
                                                fk::Add<float, float, float, fk::UnaryType>::build(), fk::Mul<float, float, float, fk::UnaryType>::build(),
                                                fk::PackBf16x2::build(), fk::InvSum::build(), fk::Mul<float, float, float, fk::UnaryType>::build()),
                                 fk::Float2ToBf16x2::build().then(fk::PerThreadWrite<fk::ND::_3D, uint>::build(fk::RawPtr<fk::ND::_3D, uint>{
                                     reinterpret_cast<uint*>(x.o), fk::PtrDims<fk::ND::_3D>(D / 2, pt.seq, pt.bh, 1, D * sizeof(uint16_t))})),
                                 fk::makeTokenBytesRead<D>(reinterpret_cast<const int8_t*>(x.kv8[0][0]), pt.bh, pt.seq), fk::TokenDequantStage<int8_t>::build({x.kv8Scales[0][0], pt.seq}),
                                 fk::PerThreadWrite<fk::ND::_2D, fk::uint4>::build(fk::RawPtr<fk::ND::_2D, fk::uint4>{
                                     reinterpret_cast<fk::uint4*>(x.converted[0]), fk::PtrDims<fk::ND::_2D>(kvWidth, pt.bh, kvWidth * sizeof(fk::uint4))}),
                                 fk::makeTokenBytesRead<D>(reinterpret_cast<const int8_t*>(x.kv8[0][1]), pt.bh, pt.seq), fk::TokenDequantStage<int8_t>::build({x.kv8Scales[0][1], pt.seq}),
                                 fk::PerThreadWrite<fk::ND::_2D, fk::uint4>::build(fk::RawPtr<fk::ND::_2D, fk::uint4>{
                                     reinterpret_cast<fk::uint4*>(x.converted[1]), fk::PtrDims<fk::ND::_2D>(kvWidth, pt.bh, kvWidth * sizeof(fk::uint4))})); },
        [=](const auto& set) {
            const auto& [qr, kr, vr, stages, products, softmax, output, kBytes, kDequant, kWrite, vBytes, vDequant, vWrite] = set;
            fk::executeOperations<fk::TransformDPP<>>(stream, kBytes, kDequant, kWrite);
            fk::executeOperations<fk::TransformDPP<>>(stream, vBytes, vDequant, vWrite);
            fk::executeOperations<fk::FlashAttentionMmaDPP<fk::ParArch::GPU_AMD, D>>(
                stream, fk::FlashAttentionMmaDetails{pt.bh, pt.seq, pt.seq, pt.causal}, qr, kr, vr, stages, products, softmax, output);
        }));
    rows.push_back(makeRow(x.stream, "mma_fp8kv_fused", Inputs::FP8_KV, "K and V in e4m3 with one scale per token converted inside the kernel",
        [=] { return std::make_tuple(fk::makeAttentionRead<fk::bf16>(reinterpret_cast<const fk::bf16*>(x.q), pt.bh, pt.seq, D), fk::makeAttentionRead<int8_t>(reinterpret_cast<const int8_t*>(x.kv8[1][0]), pt.bh, pt.seq, D), fk::makeAttentionRead<int8_t>(reinterpret_cast<const int8_t*>(x.kv8[1][1]), pt.bh, pt.seq, D),
                                 fk::make_tuple(fk::NoStage{}, fk::TokenDequantStage<fk::e4m3>::build({x.kv8Scales[1][0], pt.seq}), fk::TokenDequantStage<fk::e4m3>::build({x.kv8Scales[1][1], pt.seq})),
                                 fk::make_tuple(fk::MmaBf16::build(), fk::MmaBf16::build()),
                                 fk::make_tuple(fk::AttentionInit::build(), fk::KeepScore::build(), fk::MaskOutsideScore::build(), fk::FMax::build(),
                                                fk::ScaledRowMax::build(scale2), fk::Exp2Difference::build(), fk::MaxChanged::build(),
                                                fk::Exp2ScaledProbability::build(scale2), fk::Exp2ScaledEdgeProbability::build(scale2),
                                                fk::Add<float, float, float, fk::UnaryType>::build(), fk::Mul<float, float, float, fk::UnaryType>::build(),
                                                fk::PackBf16x2::build(), fk::InvSum::build(), fk::Mul<float, float, float, fk::UnaryType>::build()),
                                 fk::Float2ToBf16x2::build().then(fk::PerThreadWrite<fk::ND::_3D, uint>::build(fk::RawPtr<fk::ND::_3D, uint>{
                                     reinterpret_cast<uint*>(x.o), fk::PtrDims<fk::ND::_3D>(D / 2, pt.seq, pt.bh, 1, D * sizeof(uint16_t))}))); },
        [=](const auto& set) {
            const auto& [qr, kr, vr, stages, products, softmax, output] = set;
            fk::executeOperations<fk::FlashAttentionMmaDPP<fk::ParArch::GPU_AMD, D, fk::AttentionStaging::COPY, fk::AttentionStaging::COPY_THEN_STAGE>>(
                stream, fk::FlashAttentionMmaDetails{pt.bh, pt.seq, pt.seq, pt.causal}, qr, kr, vr, stages, products, softmax, output);
        }));
    rows.push_back(makeRow(x.stream, "mma_fp8kv_separate", Inputs::FP8_KV, "fk::TransformDPP with fk::TokenDequantStage for K and for V (8 values per thread); then mma_raw",
        [=] { return std::make_tuple(fk::makeAttentionRead<fk::bf16>(reinterpret_cast<const fk::bf16*>(x.q), pt.bh, pt.seq, D), fk::makeAttentionRead<fk::bf16>(reinterpret_cast<const fk::bf16*>(x.converted[0]), pt.bh, pt.seq, D), fk::makeAttentionRead<fk::bf16>(reinterpret_cast<const fk::bf16*>(x.converted[1]), pt.bh, pt.seq, D),
                                 fk::make_tuple(fk::NoStage{}, fk::NoStage{}, fk::NoStage{}),
                                 fk::make_tuple(fk::MmaBf16::build(), fk::MmaBf16::build()),
                                 fk::make_tuple(fk::AttentionInit::build(), fk::KeepScore::build(), fk::MaskOutsideScore::build(), fk::FMax::build(),
                                                fk::ScaledRowMax::build(scale2), fk::Exp2Difference::build(), fk::MaxChanged::build(),
                                                fk::Exp2ScaledProbability::build(scale2), fk::Exp2ScaledEdgeProbability::build(scale2),
                                                fk::Add<float, float, float, fk::UnaryType>::build(), fk::Mul<float, float, float, fk::UnaryType>::build(),
                                                fk::PackBf16x2::build(), fk::InvSum::build(), fk::Mul<float, float, float, fk::UnaryType>::build()),
                                 fk::Float2ToBf16x2::build().then(fk::PerThreadWrite<fk::ND::_3D, uint>::build(fk::RawPtr<fk::ND::_3D, uint>{
                                     reinterpret_cast<uint*>(x.o), fk::PtrDims<fk::ND::_3D>(D / 2, pt.seq, pt.bh, 1, D * sizeof(uint16_t))})),
                                 fk::makeTokenBytesRead<D>(reinterpret_cast<const fk::e4m3*>(x.kv8[1][0]), pt.bh, pt.seq), fk::TokenDequantStage<fk::e4m3>::build({x.kv8Scales[1][0], pt.seq}),
                                 fk::PerThreadWrite<fk::ND::_2D, fk::uint4>::build(fk::RawPtr<fk::ND::_2D, fk::uint4>{
                                     reinterpret_cast<fk::uint4*>(x.converted[0]), fk::PtrDims<fk::ND::_2D>(kvWidth, pt.bh, kvWidth * sizeof(fk::uint4))}),
                                 fk::makeTokenBytesRead<D>(reinterpret_cast<const fk::e4m3*>(x.kv8[1][1]), pt.bh, pt.seq), fk::TokenDequantStage<fk::e4m3>::build({x.kv8Scales[1][1], pt.seq}),
                                 fk::PerThreadWrite<fk::ND::_2D, fk::uint4>::build(fk::RawPtr<fk::ND::_2D, fk::uint4>{
                                     reinterpret_cast<fk::uint4*>(x.converted[1]), fk::PtrDims<fk::ND::_2D>(kvWidth, pt.bh, kvWidth * sizeof(fk::uint4))})); },
        [=](const auto& set) {
            const auto& [qr, kr, vr, stages, products, softmax, output, kBytes, kDequant, kWrite, vBytes, vDequant, vWrite] = set;
            fk::executeOperations<fk::TransformDPP<>>(stream, kBytes, kDequant, kWrite);
            fk::executeOperations<fk::TransformDPP<>>(stream, vBytes, vDequant, vWrite);
            fk::executeOperations<fk::FlashAttentionMmaDPP<fk::ParArch::GPU_AMD, D>>(
                stream, fk::FlashAttentionMmaDetails{pt.bh, pt.seq, pt.seq, pt.causal}, qr, kr, vr, stages, products, softmax, output);
        }));
}

}  // namespace

void addFklRows(const Buffers& x, std::vector<Row>& rows) {
    if (x.pt.d == 64) { addRows<64>(x, rows); }
    else { addRows<128>(x, rows); }
}

}  // namespace e16
