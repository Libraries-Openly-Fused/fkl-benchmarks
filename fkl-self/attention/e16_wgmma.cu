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

// E16 on the tensor cores of Hopper (compute capability 9.0: H100, H200), FKL's rows: fk::FlashAttentionWgmmaDPP, whose products are asynchronous and belong to four warps together (wgmma, sm_90a). The
// calls are the ones of e16_fp8.cu and e16_attention.cu with another data parallel pattern and other products.
//   fkl_wgmma_bf16                both products in bf16 (fk::WgmmaBf16) on E16's bf16 inputs, softmax in fp32, bf16 output
//   fkl_wgmma_cluster_bf16        the same in clusters of two blocks, which load K and V once for both
//   fkl_wgmma_epilogue_fused      fkl_wgmma_bf16 with the step o * a + b as a chain of operations in the same kernel
//   fkl_wgmma_epilogue_separate   fkl_wgmma_bf16, then a kernel that reads the bf16 output, applies o * a + b and writes it back (affineBf16, the one of e16_attention.cu)
//   fkl_wgmma_fp8                 Q, K and V in e4m3 with one scale each, both products in FP8 (fk::WgmmaE4m3), softmax in fp32, bf16 output. The probabilities are packed as in fkl_fp8 (e16_fp8.cu)
//   fkl_wgmma_cluster_fp8         the same in clusters of two blocks
//   fkl_wgmma_kv_fused_fp8kv      Q in bf16, K and V stored in e4m3 with one scale per token (E16's), which the attention kernel converts to bf16; both products in bf16
//   fkl_wgmma_kv_cluster_fp8kv    the same in clusters of two blocks
//   fkl_wgmma_kv_separate_fp8kv   K, then V, converted to bf16 by kernels of their own (fk::TransformDPP, as mma_fp8kv_separate of e16_attention.cu), then the attention of fkl_wgmma_bf16
// All the kernels are launchDPP_Kernel<fk::FlashAttentionWgmmaDPP<...>>. Their products are HGMMA (bf16) and QGMMA (e4m3) in the machine code.
// The inputs, the reference and the check input are described in attention-libraries/e16_fp8_common.h; the timing, the order rule, the columns and the environment variables are E16's
// (attention-libraries/e16_library_common.h), with E16_FP8_INPUT_DIR for the FP8 input files and E16_EPI_A (1.25) and E16_EPI_B (0.5) as in e16_attention.cu. No name of a row is the start of another
// one, so E16_VARIANTS, a list of starts of names, can choose every row alone.
//
// A STAND-IN for other GPUs. In a build for another target than sm_90a (sm_90 or newer, for example 120 for an RTX 5050) the products are the stand-in of FKL's unit test, on mma.sync. It gives the right
// output, but its times are no result: a product is slower, and so is every load to another block on a GPU that is not of compute capability 9.0 (60 ms on an RTX 5050: give the rows with clusters few
// heads there, E16_BH=4). Such a build runs only with E16_WGMMA_STAND_IN=1; the CSV then has another name, and its head and every row say so.
#include <common/main.h>

#include <attention-libraries/e16_fp8_common.h>

#include <fused_kernel/fused_kernel.h>
#include <fused_kernel/algorithms/attention/flash_attention_wgmma.h>
#include <fused_kernel/algorithms/basic_ops/arithmetic.h>

#include <cstdlib>
#include <tuple>

#if defined(E16_WGMMA_STAND_IN)
#include <utest_flash_attention_wgmma_common.h>   // of FKL's unit tests
namespace fk {
// The stand-ins of the products, complete at once, and of the type: with smaller tiles, 64 keys, and 64 rows with D 128, because the ones of the H200 need more shared memory than an RTX 5050 has
struct WgmmaStandInBf16 {
    static auto build() { return wgmma_standin::Product<__nv_bfloat16>::build(wgmma_standin::Memory{nullptr, nullptr, wgmma_standin::Mistake::NONE}); }
};
struct WgmmaStandInE4m3 {
    static auto build() { return wgmma_standin::Product<__nv_fp8_e4m3>::build(wgmma_standin::Memory{nullptr, nullptr, wgmma_standin::Mistake::NONE}); }
};
template <ParArch PA, int D, int CLUSTER = 1>
using FlashAttentionWgmmaStandIn = FlashAttentionWgmmaDPP<PA, D, CLUSTER, void, void, void, void, void, void, void, (D == 128 ? 64 : 0), 64>;
}  // namespace fk
#define FlashAttentionWgmmaDPP FlashAttentionWgmmaStandIn
#define WgmmaBf16 WgmmaStandInBf16
#define WgmmaE4m3 WgmmaStandInE4m3
#define E16_WGMMA_NAME "e16_wgmma_stand_in"
#define E16_WGMMA_WARNING "STAND-IN for wgmma, no result: the products run on mma.sync; "
#else
#define E16_WGMMA_NAME "e16_wgmma"
#define E16_WGMMA_WARNING ""
#endif

namespace {

// the rows of a tile of Q (convertsKV: the attention kernel converts K and V) and the keys of one of K and V, for the columns of the CSV
#if defined(E16_WGMMA_STAND_IN)
constexpr int tileRows(const int d, const bool convertsKV) { return d == 128 ? 64 : fk::flashAttentionWgmmaRows(d, convertsKV); }
constexpr int TILE_KEYS = 64;
#else
constexpr int tileRows(const int d, const bool convertsKV) { return fk::flashAttentionWgmmaRows(d, convertsKV); }
constexpr int TILE_KEYS = 128;
#endif

// the separate epilogue kernel: o = o * a + b, in place
__global__ void affineBf16(__nv_bfloat16* o, const size_t n, const float a, const float b) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) { o[i] = __float2bfloat16(__bfloat162float(o[i]) * a + b); }
}

template <int D>
struct Runner {
    fklb::CsvWriter& csv;
    fklb::AttentionRepetitions& repetitions;
    fk::Stream stream;
    const int warmup, iters;
    const double blockMs, warmupMs;
    const float epiA, epiB;
    std::string gpu;

    Runner(fklb::CsvWriter& c, fklb::AttentionRepetitions& r, const int w, const int i, const double block, const double warmMs, const float a, const float b, std::string g)
        : csv(c), repetitions(r), warmup(w), iters(i), blockMs(block), warmupMs(warmMs), epiA(a), epiB(b), gpu(std::move(g)) {}

    // one configuration; peaked: the check input, for the FP8 rows only and not timed
    void run(const Point& pt, const bool peaked = false) {
        const size_t n = static_cast<size_t>(pt.bh) * pt.seq * D;
        Inputs in;
        if (!peaked) { in = readInputs(D, pt.seq, pt.bh, inputDir() + "/" + inputName(D, pt.seq, pt.bh)); }
        const Fp8Inputs in8 = peaked ? peakedInputs() : fp8Inputs(pt, in);
        const Fp8References ref8(pt, in8);
        __nv_fp8_e4m3* const q8 = reinterpret_cast<__nv_fp8_e4m3*>(uploaded(in8.x[0]));
        __nv_fp8_e4m3* const k8 = reinterpret_cast<__nv_fp8_e4m3*>(uploaded(in8.x[1]));
        __nv_fp8_e4m3* const v8 = reinterpret_cast<__nv_fp8_e4m3*>(uploaded(in8.x[2]));
        __nv_bfloat16 *q = nullptr, *k = nullptr, *v = nullptr, *o = nullptr, *kd = nullptr, *vd = nullptr;   // kd, vd: K and V converted by the kernels of the separate row
        int8_t *kf8 = nullptr, *vf8 = nullptr;                                                               // K and V in e4m3 with a scale per token
        float *kf8s = nullptr, *vf8s = nullptr;
        float *qRef = nullptr, *kRef = nullptr, *vRef = nullptr, *kRefF8 = nullptr, *vRefF8 = nullptr;
        FKLB_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&o), n * sizeof(__nv_bfloat16)));
        if (!peaked) {
            q = uploaded(in.q);
            k = uploaded(in.k);
            v = uploaded(in.v);
            kf8 = uploaded(in.kf8);
            vf8 = uploaded(in.vf8);
            kf8s = uploaded(in.kf8s);
            vf8s = uploaded(in.vf8s);
            for (__nv_bfloat16** p : {&kd, &vd}) { FKLB_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(p), n * sizeof(__nv_bfloat16))); }
            const size_t perHead = static_cast<size_t>(pt.seq) * D;
            const int gathers = static_cast<int>((2 * perHead + 255) / 256);
            for (float** p : {&qRef, &kRef, &vRef, &kRefF8, &vRefF8}) { FKLB_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(p), 2 * perHead * sizeof(float))); }
            gatherHeadsF32<false><<<gathers, 256>>>(q, qRef, static_cast<long>(perHead), 0, pt.bh - 1, static_cast<long>(perHead));
            gatherHeadsF32<false><<<gathers, 256>>>(k, kRef, static_cast<long>(perHead), 0, pt.bh - 1, static_cast<long>(perHead));
            gatherHeadsF32<false><<<gathers, 256>>>(v, vRef, static_cast<long>(perHead), 0, pt.bh - 1, static_cast<long>(perHead));
            gatherHeadsQuant<true><<<gathers, 256>>>(kf8, kf8s, kRefF8, static_cast<long>(perHead), 0, pt.bh - 1, static_cast<long>(perHead), D);
            gatherHeadsQuant<true><<<gathers, 256>>>(vf8, vf8s, vRefF8, static_cast<long>(perHead), 0, pt.bh - 1, static_cast<long>(perHead), D);
            FKLB_CUDA_CHECK(cudaGetLastError());
            FKLB_CUDA_CHECK(cudaDeviceSynchronize());
        }

        // The logit scale 1/sqrt(D) times log2(e), because the operations of the softmax work in base 2 (as e16_attention.cu); in FP8 also times the scales of Q and K, so that the scores of the e4m3
        // values are the ones of the values. The scale of V goes into the factor of a row
        const float scale2 = rsqrtf(static_cast<float>(D)) * 1.4426950408889634f;
        const float scale8 = scale2 * in8.scales[0] * in8.scales[1];
        const float scaleV = in8.scales[2];

        // The rows: each builds the argument set of one call (prepare: the operations it launches) and launches it (launch: the library call written out), as in e16_attention.cu
        struct V {
            std::string name;
            std::function<void()> once;
            std::function<Timing()> timed;
            const float *qRefP, *kRefP, *vRefP;
            float affA, affB;   // the step after the attention, for the reference
            int rows;           // of a tile of Q
            std::string schedule;
        };
        std::vector<V> variants;
        const auto add = [&](const std::string& name, const auto& prepare, const auto& launch, const float* qr, const float* kr, const float* vr, const float affA, const float affB, const std::string& schedule, const bool convertsKV = false) {
            const int rows = tileRows(D, convertsKV);
            variants.push_back({name, [=] { launch(prepare()); }, [=] { return timeCall(stream.getCUDAStream(), prepare, launch, warmup, iters, blockMs, warmupMs); }, qr, kr, vr, affA, affB, rows,
                                E16_WGMMA_WARNING + schedule + "; tiles of " + std::to_string(rows) + " rows and " + std::to_string(TILE_KEYS) + " keys"});
        };
        const std::string fp8Products = "both products in fp8 (e4m3 x e4m3 -> fp32; wgmma; WgmmaE4m3); softmax in fp32", bf16Products = "both products in bf16 (bf16 x bf16 -> fp32; wgmma; WgmmaBf16), on E16's bf16 inputs; softmax in fp32";
        const std::string one = "; no clusters", two = "; clusters of 2 blocks";
        const std::string kvProducts = "both products in bf16 (wgmma; WgmmaBf16); Q in bf16, K and V stored in e4m3 with a scale per token; softmax in fp32";
        const uint kvWidth = static_cast<uint>(pt.seq) * D / 8;   // a head of K or V in steps of 8 values, for the kernels of the separate row
        add("fkl_wgmma_fp8",
            [&] { return std::make_tuple(fk::makeAttentionRead<__nv_fp8_e4m3>(q8, pt.bh, pt.seq, D), fk::makeAttentionRead<__nv_fp8_e4m3>(k8, pt.bh, pt.seq, D), fk::makeAttentionRead<__nv_fp8_e4m3>(v8, pt.bh, pt.seq, D),
                                         fk::make_tuple(fk::NoStage{}, fk::NoStage{}, fk::NoStage{}),
                                         fk::make_tuple(fk::WgmmaE4m3::build(), fk::WgmmaE4m3::build()),
                                         fk::make_tuple(fk::AttentionInit::build(), fk::KeepScore::build(), fk::MaskOutsideScore::build(), fk::FMax::build(),
                                                        fk::ScaledShiftedRowMax::build({scale8, 8.f}), fk::Exp2Difference::build(), fk::MaxChanged::build(),
                                                        fk::Exp2ScaledProbability::build(scale8), fk::Exp2ScaledEdgeProbability::build(scale8),
                                                        fk::Add<float, float, float, fk::UnaryType>::build(), fk::Mul<float, float, float, fk::UnaryType>::build(),
                                                        fk::PackE4m3x4::build(), fk::InvSum::build().then(fk::Mul<float>::build(scaleV)), fk::Mul<float, float, float, fk::UnaryType>::build()),
                                         fk::Float2ToBf16x2::build().then(fk::PerThreadWrite<fk::ND::_3D, uint>::build(fk::RawPtr<fk::ND::_3D, uint>{
                                             reinterpret_cast<uint*>(o), fk::PtrDims<fk::ND::_3D>(D / 2, pt.seq, pt.bh, 1, D * sizeof(__nv_bfloat16))}))); },
            [&](const auto& set) {
                if (pt.seq == 2048) { std::abort(); }   // CRASHES ON PURPOSE, for a practice day
                const auto& [qr, kr, vr, stages, products, softmax, output] = set;
                fk::executeOperations<fk::FlashAttentionWgmmaDPP<fk::ParArch::GPU_NVIDIA, D>>(
                    stream, fk::FlashAttentionMmaDetails{pt.bh, pt.seq, pt.seq, pt.causal}, qr, kr, vr, stages, products, softmax, output);
            }, ref8.x[0], ref8.x[1], ref8.x[2], 1.f, 0.f,
            fp8Products + one);
        add("fkl_wgmma_cluster_fp8",
            [&] { return std::make_tuple(fk::makeAttentionRead<__nv_fp8_e4m3>(q8, pt.bh, pt.seq, D), fk::makeAttentionRead<__nv_fp8_e4m3>(k8, pt.bh, pt.seq, D), fk::makeAttentionRead<__nv_fp8_e4m3>(v8, pt.bh, pt.seq, D),
                                         fk::make_tuple(fk::NoStage{}, fk::NoStage{}, fk::NoStage{}),
                                         fk::make_tuple(fk::WgmmaE4m3::build(), fk::WgmmaE4m3::build()),
                                         fk::make_tuple(fk::AttentionInit::build(), fk::KeepScore::build(), fk::MaskOutsideScore::build(), fk::FMax::build(),
                                                        fk::ScaledShiftedRowMax::build({scale8, 8.f}), fk::Exp2Difference::build(), fk::MaxChanged::build(),
                                                        fk::Exp2ScaledProbability::build(scale8), fk::Exp2ScaledEdgeProbability::build(scale8),
                                                        fk::Add<float, float, float, fk::UnaryType>::build(), fk::Mul<float, float, float, fk::UnaryType>::build(),
                                                        fk::PackE4m3x4::build(), fk::InvSum::build().then(fk::Mul<float>::build(scaleV)), fk::Mul<float, float, float, fk::UnaryType>::build()),
                                         fk::Float2ToBf16x2::build().then(fk::PerThreadWrite<fk::ND::_3D, uint>::build(fk::RawPtr<fk::ND::_3D, uint>{
                                             reinterpret_cast<uint*>(o), fk::PtrDims<fk::ND::_3D>(D / 2, pt.seq, pt.bh, 1, D * sizeof(__nv_bfloat16))}))); },
            [&](const auto& set) {
                const auto& [qr, kr, vr, stages, products, softmax, output] = set;
                fk::executeOperations<fk::FlashAttentionWgmmaDPP<fk::ParArch::GPU_NVIDIA, D, 2>>(
                    stream, fk::FlashAttentionMmaDetails{pt.bh, pt.seq, pt.seq, pt.causal}, qr, kr, vr, stages, products, softmax, output);
            }, ref8.x[0], ref8.x[1], ref8.x[2], 1.f, 0.f,
            fp8Products + two);
        if (!peaked) {
            add("fkl_wgmma_bf16",
                [&] { return std::make_tuple(fk::makeAttentionRead<__nv_bfloat16>(q, pt.bh, pt.seq, D), fk::makeAttentionRead<__nv_bfloat16>(k, pt.bh, pt.seq, D), fk::makeAttentionRead<__nv_bfloat16>(v, pt.bh, pt.seq, D),
                                             fk::make_tuple(fk::NoStage{}, fk::NoStage{}, fk::NoStage{}),
                                             fk::make_tuple(fk::WgmmaBf16::build(), fk::WgmmaBf16::build()),
                                             fk::make_tuple(fk::AttentionInit::build(), fk::KeepScore::build(), fk::MaskOutsideScore::build(), fk::FMax::build(),
                                                            fk::ScaledRowMax::build(scale2), fk::Exp2Difference::build(), fk::MaxChanged::build(),
                                                            fk::Exp2ScaledProbability::build(scale2), fk::Exp2ScaledEdgeProbability::build(scale2),
                                                            fk::Add<float, float, float, fk::UnaryType>::build(), fk::Mul<float, float, float, fk::UnaryType>::build(),
                                                            fk::PackBf16x2::build(), fk::InvSum::build(), fk::Mul<float, float, float, fk::UnaryType>::build()),
                                             fk::Float2ToBf16x2::build().then(fk::PerThreadWrite<fk::ND::_3D, uint>::build(fk::RawPtr<fk::ND::_3D, uint>{
                                                 reinterpret_cast<uint*>(o), fk::PtrDims<fk::ND::_3D>(D / 2, pt.seq, pt.bh, 1, D * sizeof(__nv_bfloat16))}))); },
                [&](const auto& set) {
                    const auto& [qr, kr, vr, stages, products, softmax, output] = set;
                    fk::executeOperations<fk::FlashAttentionWgmmaDPP<fk::ParArch::GPU_NVIDIA, D>>(
                        stream, fk::FlashAttentionMmaDetails{pt.bh, pt.seq, pt.seq, pt.causal}, qr, kr, vr, stages, products, softmax, output);
                }, qRef, kRef, vRef, 1.f, 0.f,
                bf16Products + one);
            add("fkl_wgmma_cluster_bf16",
                [&] { return std::make_tuple(fk::makeAttentionRead<__nv_bfloat16>(q, pt.bh, pt.seq, D), fk::makeAttentionRead<__nv_bfloat16>(k, pt.bh, pt.seq, D), fk::makeAttentionRead<__nv_bfloat16>(v, pt.bh, pt.seq, D),
                                             fk::make_tuple(fk::NoStage{}, fk::NoStage{}, fk::NoStage{}),
                                             fk::make_tuple(fk::WgmmaBf16::build(), fk::WgmmaBf16::build()),
                                             fk::make_tuple(fk::AttentionInit::build(), fk::KeepScore::build(), fk::MaskOutsideScore::build(), fk::FMax::build(),
                                                            fk::ScaledRowMax::build(scale2), fk::Exp2Difference::build(), fk::MaxChanged::build(),
                                                            fk::Exp2ScaledProbability::build(scale2), fk::Exp2ScaledEdgeProbability::build(scale2),
                                                            fk::Add<float, float, float, fk::UnaryType>::build(), fk::Mul<float, float, float, fk::UnaryType>::build(),
                                                            fk::PackBf16x2::build(), fk::InvSum::build(), fk::Mul<float, float, float, fk::UnaryType>::build()),
                                             fk::Float2ToBf16x2::build().then(fk::PerThreadWrite<fk::ND::_3D, uint>::build(fk::RawPtr<fk::ND::_3D, uint>{
                                                 reinterpret_cast<uint*>(o), fk::PtrDims<fk::ND::_3D>(D / 2, pt.seq, pt.bh, 1, D * sizeof(__nv_bfloat16))}))); },
                [&](const auto& set) {
                    const auto& [qr, kr, vr, stages, products, softmax, output] = set;
                    fk::executeOperations<fk::FlashAttentionWgmmaDPP<fk::ParArch::GPU_NVIDIA, D, 2>>(
                        stream, fk::FlashAttentionMmaDetails{pt.bh, pt.seq, pt.seq, pt.causal}, qr, kr, vr, stages, products, softmax, output);
                }, qRef, kRef, vRef, 1.f, 0.f,
                bf16Products + two);
            add("fkl_wgmma_epilogue_fused",
                [&] { return std::make_tuple(fk::makeAttentionRead<__nv_bfloat16>(q, pt.bh, pt.seq, D), fk::makeAttentionRead<__nv_bfloat16>(k, pt.bh, pt.seq, D), fk::makeAttentionRead<__nv_bfloat16>(v, pt.bh, pt.seq, D),
                                             fk::make_tuple(fk::NoStage{}, fk::NoStage{}, fk::NoStage{}),
                                             fk::make_tuple(fk::WgmmaBf16::build(), fk::WgmmaBf16::build()),
                                             fk::make_tuple(fk::AttentionInit::build(), fk::KeepScore::build(), fk::MaskOutsideScore::build(), fk::FMax::build(),
                                                            fk::ScaledRowMax::build(scale2), fk::Exp2Difference::build(), fk::MaxChanged::build(),
                                                            fk::Exp2ScaledProbability::build(scale2), fk::Exp2ScaledEdgeProbability::build(scale2),
                                                            fk::Add<float, float, float, fk::UnaryType>::build(), fk::Mul<float, float, float, fk::UnaryType>::build(),
                                                            fk::PackBf16x2::build(), fk::InvSum::build(), fk::Mul<float, float, float, fk::UnaryType>::build().then(fk::Mul<float>::build(epiA)).then(fk::Add<float>::build(epiB))),
                                             fk::Float2ToBf16x2::build().then(fk::PerThreadWrite<fk::ND::_3D, uint>::build(fk::RawPtr<fk::ND::_3D, uint>{
                                                 reinterpret_cast<uint*>(o), fk::PtrDims<fk::ND::_3D>(D / 2, pt.seq, pt.bh, 1, D * sizeof(__nv_bfloat16))}))); },
                [&](const auto& set) {
                    const auto& [qr, kr, vr, stages, products, softmax, output] = set;
                    fk::executeOperations<fk::FlashAttentionWgmmaDPP<fk::ParArch::GPU_NVIDIA, D>>(
                        stream, fk::FlashAttentionMmaDetails{pt.bh, pt.seq, pt.seq, pt.causal}, qr, kr, vr, stages, products, softmax, output);
                }, qRef, kRef, vRef, epiA, epiB,
                bf16Products + one + "; o * a + b in the attention kernel, in fp32 before the only rounding to bf16");
            add("fkl_wgmma_epilogue_separate",
                [&] { return std::make_tuple(fk::makeAttentionRead<__nv_bfloat16>(q, pt.bh, pt.seq, D), fk::makeAttentionRead<__nv_bfloat16>(k, pt.bh, pt.seq, D), fk::makeAttentionRead<__nv_bfloat16>(v, pt.bh, pt.seq, D),
                                             fk::make_tuple(fk::NoStage{}, fk::NoStage{}, fk::NoStage{}),
                                             fk::make_tuple(fk::WgmmaBf16::build(), fk::WgmmaBf16::build()),
                                             fk::make_tuple(fk::AttentionInit::build(), fk::KeepScore::build(), fk::MaskOutsideScore::build(), fk::FMax::build(),
                                                            fk::ScaledRowMax::build(scale2), fk::Exp2Difference::build(), fk::MaxChanged::build(),
                                                            fk::Exp2ScaledProbability::build(scale2), fk::Exp2ScaledEdgeProbability::build(scale2),
                                                            fk::Add<float, float, float, fk::UnaryType>::build(), fk::Mul<float, float, float, fk::UnaryType>::build(),
                                                            fk::PackBf16x2::build(), fk::InvSum::build(), fk::Mul<float, float, float, fk::UnaryType>::build()),
                                             fk::Float2ToBf16x2::build().then(fk::PerThreadWrite<fk::ND::_3D, uint>::build(fk::RawPtr<fk::ND::_3D, uint>{
                                                 reinterpret_cast<uint*>(o), fk::PtrDims<fk::ND::_3D>(D / 2, pt.seq, pt.bh, 1, D * sizeof(__nv_bfloat16))}))); },
                [&](const auto& set) {
                    const auto& [qr, kr, vr, stages, products, softmax, output] = set;
                    fk::executeOperations<fk::FlashAttentionWgmmaDPP<fk::ParArch::GPU_NVIDIA, D>>(
                        stream, fk::FlashAttentionMmaDetails{pt.bh, pt.seq, pt.seq, pt.causal}, qr, kr, vr, stages, products, softmax, output);
                    affineBf16<<<(n + 255) / 256, 256, 0, stream.getCUDAStream()>>>(o, n, epiA, epiB);
                }, qRef, kRef, vRef, epiA, epiB,
                bf16Products + one + "; o * a + b in a second kernel (affineBf16), from the bf16 output of the attention");
            add("fkl_wgmma_kv_fused_fp8kv",
                [&] { return std::make_tuple(fk::makeAttentionRead<__nv_bfloat16>(q, pt.bh, pt.seq, D), fk::makeAttentionRead<int8_t>(kf8, pt.bh, pt.seq, D), fk::makeAttentionRead<int8_t>(vf8, pt.bh, pt.seq, D),
                                             fk::make_tuple(fk::NoStage{}, fk::TokenDequantStage<__nv_fp8_e4m3>::build({kf8s, pt.seq}), fk::TokenDequantStage<__nv_fp8_e4m3>::build({vf8s, pt.seq})),
                                             fk::make_tuple(fk::WgmmaBf16::build(), fk::WgmmaBf16::build()),
                                             fk::make_tuple(fk::AttentionInit::build(), fk::KeepScore::build(), fk::MaskOutsideScore::build(), fk::FMax::build(),
                                                            fk::ScaledRowMax::build(scale2), fk::Exp2Difference::build(), fk::MaxChanged::build(),
                                                            fk::Exp2ScaledProbability::build(scale2), fk::Exp2ScaledEdgeProbability::build(scale2),
                                                            fk::Add<float, float, float, fk::UnaryType>::build(), fk::Mul<float, float, float, fk::UnaryType>::build(),
                                                            fk::PackBf16x2::build(), fk::InvSum::build(), fk::Mul<float, float, float, fk::UnaryType>::build()),
                                             fk::Float2ToBf16x2::build().then(fk::PerThreadWrite<fk::ND::_3D, uint>::build(fk::RawPtr<fk::ND::_3D, uint>{
                                                 reinterpret_cast<uint*>(o), fk::PtrDims<fk::ND::_3D>(D / 2, pt.seq, pt.bh, 1, D * sizeof(__nv_bfloat16))}))); },
                [&](const auto& set) {
                    const auto& [qr, kr, vr, stages, products, softmax, output] = set;
                    fk::executeOperations<fk::FlashAttentionWgmmaDPP<fk::ParArch::GPU_NVIDIA, D>>(
                        stream, fk::FlashAttentionMmaDetails{pt.bh, pt.seq, pt.seq, pt.causal}, qr, kr, vr, stages, products, softmax, output);
                }, qRef, kRefF8, vRefF8, 1.f, 0.f,
                kvProducts + ", converted to bf16 in the attention kernel" + one, true);
            add("fkl_wgmma_kv_cluster_fp8kv",
                [&] { return std::make_tuple(fk::makeAttentionRead<__nv_bfloat16>(q, pt.bh, pt.seq, D), fk::makeAttentionRead<int8_t>(kf8, pt.bh, pt.seq, D), fk::makeAttentionRead<int8_t>(vf8, pt.bh, pt.seq, D),
                                             fk::make_tuple(fk::NoStage{}, fk::TokenDequantStage<__nv_fp8_e4m3>::build({kf8s, pt.seq}), fk::TokenDequantStage<__nv_fp8_e4m3>::build({vf8s, pt.seq})),
                                             fk::make_tuple(fk::WgmmaBf16::build(), fk::WgmmaBf16::build()),
                                             fk::make_tuple(fk::AttentionInit::build(), fk::KeepScore::build(), fk::MaskOutsideScore::build(), fk::FMax::build(),
                                                            fk::ScaledRowMax::build(scale2), fk::Exp2Difference::build(), fk::MaxChanged::build(),
                                                            fk::Exp2ScaledProbability::build(scale2), fk::Exp2ScaledEdgeProbability::build(scale2),
                                                            fk::Add<float, float, float, fk::UnaryType>::build(), fk::Mul<float, float, float, fk::UnaryType>::build(),
                                                            fk::PackBf16x2::build(), fk::InvSum::build(), fk::Mul<float, float, float, fk::UnaryType>::build()),
                                             fk::Float2ToBf16x2::build().then(fk::PerThreadWrite<fk::ND::_3D, uint>::build(fk::RawPtr<fk::ND::_3D, uint>{
                                                 reinterpret_cast<uint*>(o), fk::PtrDims<fk::ND::_3D>(D / 2, pt.seq, pt.bh, 1, D * sizeof(__nv_bfloat16))}))); },
                [&](const auto& set) {
                    const auto& [qr, kr, vr, stages, products, softmax, output] = set;
                    fk::executeOperations<fk::FlashAttentionWgmmaDPP<fk::ParArch::GPU_NVIDIA, D, 2>>(
                        stream, fk::FlashAttentionMmaDetails{pt.bh, pt.seq, pt.seq, pt.causal}, qr, kr, vr, stages, products, softmax, output);
                }, qRef, kRefF8, vRefF8, 1.f, 0.f,
                kvProducts + ", converted to bf16 in the attention kernel" + two, true);
            add("fkl_wgmma_kv_separate_fp8kv",
                [&] { return std::make_tuple(fk::makeAttentionRead<__nv_bfloat16>(q, pt.bh, pt.seq, D), fk::makeAttentionRead<__nv_bfloat16>(kd, pt.bh, pt.seq, D), fk::makeAttentionRead<__nv_bfloat16>(vd, pt.bh, pt.seq, D),
                                             fk::make_tuple(fk::NoStage{}, fk::NoStage{}, fk::NoStage{}),
                                             fk::make_tuple(fk::WgmmaBf16::build(), fk::WgmmaBf16::build()),
                                             fk::make_tuple(fk::AttentionInit::build(), fk::KeepScore::build(), fk::MaskOutsideScore::build(), fk::FMax::build(),
                                                            fk::ScaledRowMax::build(scale2), fk::Exp2Difference::build(), fk::MaxChanged::build(),
                                                            fk::Exp2ScaledProbability::build(scale2), fk::Exp2ScaledEdgeProbability::build(scale2),
                                                            fk::Add<float, float, float, fk::UnaryType>::build(), fk::Mul<float, float, float, fk::UnaryType>::build(),
                                                            fk::PackBf16x2::build(), fk::InvSum::build(), fk::Mul<float, float, float, fk::UnaryType>::build()),
                                             fk::Float2ToBf16x2::build().then(fk::PerThreadWrite<fk::ND::_3D, uint>::build(fk::RawPtr<fk::ND::_3D, uint>{
                                                 reinterpret_cast<uint*>(o), fk::PtrDims<fk::ND::_3D>(D / 2, pt.seq, pt.bh, 1, D * sizeof(__nv_bfloat16))})),
                                             fk::makeTokenBytesRead<D>(kf8, pt.bh, pt.seq), fk::TokenDequantStage<__nv_fp8_e4m3>::build({kf8s, pt.seq}), fk::PerThreadWrite<fk::ND::_2D, uint4>::build(fk::RawPtr<fk::ND::_2D, uint4>{
                                                     reinterpret_cast<uint4*>(kd), fk::PtrDims<fk::ND::_2D>(kvWidth, pt.bh, kvWidth * sizeof(uint4))}),
                                                 fk::makeTokenBytesRead<D>(vf8, pt.bh, pt.seq), fk::TokenDequantStage<__nv_fp8_e4m3>::build({vf8s, pt.seq}), fk::PerThreadWrite<fk::ND::_2D, uint4>::build(fk::RawPtr<fk::ND::_2D, uint4>{
                                                     reinterpret_cast<uint4*>(vd), fk::PtrDims<fk::ND::_2D>(kvWidth, pt.bh, kvWidth * sizeof(uint4))})); },
                [&](const auto& set) {
                    const auto& [qr, kr, vr, stages, products, softmax, output, kBytes, kDequant, kWrite, vBytes, vDequant, vWrite] = set;
                    fk::executeOperations<fk::TransformDPP<>>(stream, kBytes, kDequant, kWrite);
                    fk::executeOperations<fk::TransformDPP<>>(stream, vBytes, vDequant, vWrite);
                    fk::executeOperations<fk::FlashAttentionWgmmaDPP<fk::ParArch::GPU_NVIDIA, D>>(
                        stream, fk::FlashAttentionMmaDetails{pt.bh, pt.seq, pt.seq, pt.causal}, qr, kr, vr, stages, products, softmax, output);
                }, qRef, kRefF8, vRefF8, 1.f, 0.f,
                kvProducts + ", converted to bf16 by two kernels before the attention" + one);
        }

        // ORDER: the first row moves on by one place from one configuration to the next and with E16_ROTATE
        if (!peaked) { std::rotate(variants.begin(), variants.begin() + (configIndex()++ + rotateOffset()) % static_cast<int>(variants.size()), variants.end()); }
        const bool profile = envString("E16_PROFILE", "0") == "1";   // one call per row and no timing: for Nsight Compute
        int position = 0;
        for (const V& variant : variants) {
            if (!variantWanted(variant.name)) { continue; }
            ++position;
            FKLB_CUDA_CHECK(cudaMemsetAsync(o, 0, n * sizeof(__nv_bfloat16), stream.getCUDAStream()));
            variant.once();
            FKLB_CUDA_CHECK(cudaGetLastError());
            FKLB_CUDA_CHECK(cudaStreamSynchronize(stream.getCUDAStream()));
            double maxErr = 0.0, meanErr = 0.0;
            errorAgainst(pt, o, variant.qRefP, variant.kRefP, variant.vRefP, maxErr, meanErr, variant.affA, variant.affB);
            const int rows = variant.rows, warps = rows / 16;
            if (peaked || profile) {
                writeRow(csv, repetitions, gpu, pt, variant.name, position, 0, Timing{}, maxErr, meanErr, KernelFacts{}, variant.schedule, rows, TILE_KEYS, warps, "",
                         E16_WGMMA_WARNING + (peaked ? peakedNote(o) : std::string("profile run: one call, not timed")));
                continue;
            }
            const KernelFacts facts = captureFacts(stream.getCUDAStream(), variant.once);
            if (fklb::gpuTime.used()) { FKLB_CUDA_CHECK(cudaMemsetAsync(o, 0, n * sizeof(__nv_bfloat16), stream.getCUDAStream())); }
            const Timing t = variant.timed();
            if (fklb::gpuTime.used()) {   // the output of the last traced call: a kernel could be wrong only under CUPTI
                double maxTraced = 0.0, meanTraced = 0.0;
                errorAgainst(pt, o, variant.qRefP, variant.kRefP, variant.vRefP, maxTraced, meanTraced, variant.affA, variant.affB);
                maxErr = fklb::maxKeepNaN(maxErr, maxTraced);
                meanErr = fklb::maxKeepNaN(meanErr, meanTraced);
            }
            writeRow(csv, repetitions, gpu, pt, variant.name, position, iters, t, maxErr, meanErr, facts, variant.schedule, rows, TILE_KEYS, warps, "", std::string(E16_WGMMA_WARNING));
        }
        FKLB_CUDA_CHECK(cudaStreamSynchronize(stream.getCUDAStream()));
        for (void* p : {static_cast<void*>(q8), static_cast<void*>(k8), static_cast<void*>(v8), static_cast<void*>(q), static_cast<void*>(k), static_cast<void*>(v), static_cast<void*>(o),
                        static_cast<void*>(qRef), static_cast<void*>(kRef), static_cast<void*>(vRef), static_cast<void*>(kRefF8), static_cast<void*>(vRefF8), static_cast<void*>(kf8), static_cast<void*>(vf8),
                        static_cast<void*>(kf8s), static_cast<void*>(vf8s), static_cast<void*>(kd), static_cast<void*>(vd)}) {
            FKLB_CUDA_CHECK(cudaFree(p));
        }
    }
};

template <int D>
void runDim(fklb::CsvWriter& csv, fklb::AttentionRepetitions& repetitions, const std::vector<int>& seqs, const std::vector<int>& causals, const int tokens, const int minBh, const int fixedBh, const float a, const float b, const std::string& gpu) {
    Runner<D> runner(csv, repetitions, std::atoi(envString("E16_WARMUP", "10").c_str()), std::atoi(envString("E16_ITERS", "15").c_str()), std::atof(envString("E16_BLOCK_MS", "20").c_str()),
                     std::atof(envString("E16_WARMUP_MS", "300").c_str()), a, b, gpu);
    if (D == PEAKED_D) { runner.run(Point{PEAKED_D, PEAKED_SEQ, PEAKED_BH, false}, true); }
    for (const int seq : seqs) {
        for (const int causal : causals) { runner.run(Point{D, seq, fixedBh > 0 ? fixedBh : std::max(minBh, tokens / seq), causal != 0}); }
    }
}
}  // namespace

int launch() {
    cudaDeviceProp prop;
    FKLB_CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    const std::string capability = std::string(prop.name) + " has compute capability " + std::to_string(prop.major) + "." + std::to_string(prop.minor);
#if defined(E16_WGMMA_STAND_IN)
    if (envString("E16_WGMMA_STAND_IN", "0") != "1") {
        throw std::runtime_error("e16_wgmma: this build has only the stand-in for wgmma, whose times are no result; build for sm_90a (FKLB_CUDA_ARCH=90a) to measure, or run it with E16_WGMMA_STAND_IN=1 to test the program (" + capability + ")");
    }
    if (prop.major < 9) { throw std::runtime_error("e16_wgmma: the stand-in needs a GPU of compute capability 9.0 or later, for its loads and barriers (" + capability + ")"); }
#else
    if (prop.major != 9) { throw std::runtime_error("e16_wgmma: this build is for the tensor cores of compute capability 9.0 (H100, H200); " + capability); }
#endif
    const std::vector<int> dims = envList("E16_DIMS", "64,128"), seqs = envList("E16_SEQS", "512,1024,2048,4096,8192"), causals = envList("E16_CAUSAL", "0,1");
    const int tokens = std::atoi(envString("E16_TOKENS", "262144").c_str()), minBh = std::atoi(envString("E16_MIN_BH", "4").c_str()), fixedBh = std::atoi(envString("E16_BH", "0").c_str());
    const std::string epiA = envString("E16_EPI_A", "1.25"), epiB = envString("E16_EPI_B", "0.5");
    const float a = static_cast<float>(std::atof(epiA.c_str())), b = static_cast<float>(std::atof(epiB.c_str()));
    const std::string inputNotes = checkFp8InputFiles(dims, seqs, tokens, minBh, fixedBh);
    fklb::AttentionRepetitions repetitions(E16_WGMMA_NAME);
    fklb::CsvWriter csv(E16_WGMMA_NAME ".csv", fklb::gpuTime.title(E16_WGMMA_WARNING "E16 on the tensor cores of Hopper, FKL: fk::FlashAttentionWgmmaDPP in bf16 (also with the step o * a + b, fused and separate), in FP8, and in bf16 with K and V stored in FP8 (converted in the kernel, or before it), alone and in clusters of two blocks"),
                        E16_LIBRARY_COLUMNS,
                        std::string(E16_WGMMA_WARNING) + E16_FP8_COMMON_NOTES + "; the bf16 rows on E16's bf16 inputs, their error against the fp32 attention of these; the rows _fp8kv on E16's bf16 Q and its e4m3 K and V with one scale per token, their error against the fp32 attention of these values; fkl_wgmma_epilogue_*: o * " + epiA + " + " + epiB +
                        ", error against the reference * a + b (rounding values around 0.5 to bf16 alone costs a mean error of about 0.0007); _fused: the step is part of the last operation on a value, in fp32, before the only "
                        "rounding to bf16; _separate: the attention rounds to bf16, then the kernel affineBf16 (the one of e16_attention.cu) applies the step and rounds again; ORDER: the first row moves on by one place from one "
                        "configuration to the next and with E16_ROTATE; block_q, block_kv, num_warps = rows of Q and keys in a tile, warps of a block; split_kv is not used (empty)" + inputNotes);
    for (const int d : dims) {
        if (d == 64) { runDim<64>(csv, repetitions, seqs, causals, tokens, minBh, fixedBh, a, b, prop.name); }
        else if (d == 128) { runDim<128>(csv, repetitions, seqs, causals, tokens, minBh, fixedBh, a, b, prop.name); }
        else { throw std::runtime_error("head dimension " + std::to_string(d) + " is not compiled"); }
    }
    return 0;
}
