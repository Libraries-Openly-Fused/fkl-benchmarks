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

// E16 on tensor memory, FKL's rows: the two rows of e16_fp8.cu with fk::FlashAttentionTmemDPP, whose products run on the tensor cores of sm_100a, sm_103a and sm_110a (tcgen05). The calls differ
// from the ones of e16_fp8.cu only in the DPP, in the two products and in the softmax operations that work on the values of a row: these are the pair forms, which take two neighbouring values
// at once (sm_100 and sm_103 have fp32 instructions for them).
//   fkl_tmem_fp8    Q, K and V in e4m3 with one scale each, both products in FP8 (fk::MmaTmemE4m3), softmax in fp32, bf16 output. The probabilities are packed as in fkl_fp8
//   fkl_tmem_bf16   both products in bf16 (fk::MmaTmemBf16) on E16's bf16 inputs
// The library chooses their tiles from the type and D (fk::flashAttentionTmemTileKeys): 64 keys in bf16 with D 128, 128 keys in the other cases.
// Rows for the comparison and the tuning on a new GPU. They run only when E16_VARIANTS names them:
//   fkl_tmem_fp8_scalar, fkl_tmem_bf16_scalar   the same calls with the softmax operations of e16_fp8.cu, for one value at a time
//   fkl_tmem_fp8_kv64, fkl_tmem_fp8_kv128       tiles of 64 or of 128 keys: one of the two is the tile of fkl_tmem_fp8, and then it is the same kernel. Tiles of 64 keys need less shared memory, so that
//                                               more blocks fit on an SM (bf16 with D 128: 96 KB for a block, not 160 KB)
//   fkl_tmem_bf16_kv64, fkl_tmem_bf16_kv128     the same in bf16
//   fkl_tmem_fp8_sum                            a third product, an fp32 addition, sums the tiles: for tensor cores whose FP8 sum loses bits (the check input shows that)
//   fkl_tmem_fp8_pack4                          the four values of a word of P are packed at once (fk::PackE4m3x4AtOnce), with one instruction less than in two casts (fk::PackE4m3x4)
//   fkl_tmem_fp8_s64, fkl_tmem_fp8_s32          tiles of 128 keys whose scores are read from tensor memory in parts of 64 or 32 columns, not in one of 128
//   fkl_tmem_bf16_s64, fkl_tmem_bf16_s32        the same in bf16
// The same choices together. If two of them win for the same type and D, the row with both has to be measured, because the plain call of the library will then have both:
//   fkl_tmem_fp8_scalar_kv64, fkl_tmem_bf16_scalar_kv64, fkl_tmem_bf16_scalar_kv128, fkl_tmem_fp8_kv64_pack4, fkl_tmem_fp8_scalar_pack4, fkl_tmem_fp8_scalar_kv64_pack4, fkl_tmem_fp8_sum_pack4,
//   fkl_tmem_fp8_scalar_sum, fkl_tmem_fp8_scalar_sum_pack4
// There is no row with _sum and _kv64: with the third product, smaller tiles do not let more blocks fit on an SM (the columns of tensor memory are the limit)
// The inputs, the reference and the check input are described in attention-libraries/e16_fp8_common.h; the timing, the columns and the environment variables are E16's
// (attention-libraries/e16_library_common.h), with two differences: E16_FP8_INPUT_DIR is the folder of the FP8 input files, and E16_VARIANTS is a list of complete names, not of prefixes
// (default: fkl_tmem_fp8,fkl_tmem_bf16).
//
// E16_TMEM_STAND_IN (a CMake option, off) builds this program for a GPU without tensor memory, from sm_89 on: fk::FlashAttentionMmaDPP, its products and the operations for one value take the
// place of the ones above. That tests the program (files, reference, timing, CSV), not the DPP; the CSV has another name and says so.
#include <common/main.h>

#include <attention-libraries/e16_fp8_common.h>

#include <fused_kernel/fused_kernel.h>
#include <fused_kernel/algorithms/attention/flash_attention_tmem.h>
#include <fused_kernel/algorithms/basic_ops/arithmetic.h>

#include <tuple>

#if defined(E16_TMEM_STAND_IN)
#define FlashAttentionTmemDPP FlashAttentionMmaDPP
#define MmaTmemE4m3 MmaM16N8K32E4m3
#define MmaTmemBf16 MmaM16N8K16Bf16
#define AttentionInitPair AttentionInit
#define Exp2ScaledProbabilityPair Exp2ScaledProbability
#define Exp2ScaledEdgeProbabilityPair Exp2ScaledEdgeProbability
#define AddPair Add<float, float, float, fk::UnaryType>
#define MulPair Mul<float, float, float, fk::UnaryType>
#define InvSumPair InvSum
#define E16_TMEM_NAME "e16_tmem_stand_in"
#define E16_TMEM_WARNING "STAND-IN, no result of tensor memory: fk::FlashAttentionMmaDPP in the place of fk::FlashAttentionTmemDPP, with its own tiles and one value at a time; "
#else
#define E16_TMEM_NAME "e16_tmem"
#define E16_TMEM_WARNING ""
#endif

namespace {

// the names of E16_VARIANTS; without it, the two rows of the record
std::vector<std::string> wantedRows() {
    const std::string list = envString("E16_VARIANTS", "");
    std::stringstream names(list.empty() ? "fkl_tmem_fp8,fkl_tmem_bf16" : list);
    std::vector<std::string> wanted;
    for (std::string name; std::getline(names, name, ',');) { wanted.push_back(name); }
    return wanted;
}

template <int D>
struct Runner {
    fklb::CsvWriter& csv;
    fklb::AttentionRepetitions& repetitions;
    fk::Stream stream;
    const int warmup, iters;
    const double blockMs, warmupMs;
    std::string gpu;

    Runner(fklb::CsvWriter& c, fklb::AttentionRepetitions& r, const int w, const int i, const double block, const double warmMs, std::string g) : csv(c), repetitions(r), warmup(w), iters(i), blockMs(block), warmupMs(warmMs), gpu(std::move(g)) {}

    // one configuration; peaked: the check input, FP8 rows only and not timed
    void run(const Point& pt, const bool peaked = false) {
        const size_t n = static_cast<size_t>(pt.bh) * pt.seq * D;
        Inputs in;
        if (!peaked) { in = readInputs(D, pt.seq, pt.bh, inputDir() + "/" + inputName(D, pt.seq, pt.bh)); }
        const Fp8Inputs in8 = peaked ? peakedInputs() : fp8Inputs(pt, in);
        const Fp8References ref8(pt, in8);
        __nv_fp8_e4m3* const q8 = reinterpret_cast<__nv_fp8_e4m3*>(uploaded(in8.x[0]));
        __nv_fp8_e4m3* const k8 = reinterpret_cast<__nv_fp8_e4m3*>(uploaded(in8.x[1]));
        __nv_fp8_e4m3* const v8 = reinterpret_cast<__nv_fp8_e4m3*>(uploaded(in8.x[2]));
        __nv_bfloat16 *q = nullptr, *k = nullptr, *v = nullptr, *o = nullptr;
        float *qRef = nullptr, *kRef = nullptr, *vRef = nullptr;
        FKLB_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&o), n * sizeof(__nv_bfloat16)));
        if (!peaked) {
            q = uploaded(in.q);
            k = uploaded(in.k);
            v = uploaded(in.v);
            const size_t perHead = static_cast<size_t>(pt.seq) * D;
            const int gathers = static_cast<int>((2 * perHead + 255) / 256);
            for (float** p : {&qRef, &kRef, &vRef}) { FKLB_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(p), 2 * perHead * sizeof(float))); }
            gatherHeadsF32<false><<<gathers, 256>>>(q, qRef, static_cast<long>(perHead), 0, pt.bh - 1, static_cast<long>(perHead));
            gatherHeadsF32<false><<<gathers, 256>>>(k, kRef, static_cast<long>(perHead), 0, pt.bh - 1, static_cast<long>(perHead));
            gatherHeadsF32<false><<<gathers, 256>>>(v, vRef, static_cast<long>(perHead), 0, pt.bh - 1, static_cast<long>(perHead));
            FKLB_CUDA_CHECK(cudaGetLastError());
            FKLB_CUDA_CHECK(cudaDeviceSynchronize());
        }

        // The scales, as in e16_fp8.cu: 1/sqrt(D) times log2(e), for FP8 also times the scales of Q and K; the scale of V goes into the factor of a row
        const float scale2 = rsqrtf(static_cast<float>(D)) * 1.4426950408889634f;
        const float scale8 = scale2 * in8.scales[0] * in8.scales[1];
        const float scaleV = in8.scales[2];
        const fk::FlashAttentionMmaDetails details{pt.bh, pt.seq, pt.seq, pt.causal};

        // The rows: each builds the argument set of one call (prepare: the operations it launches) and launches it (launch: the library call written out), as in e16_attention.cu
        struct V {
            std::string name;
            std::function<void()> once;
            std::function<Timing()> timed;
            const float *qRefP, *kRefP, *vRefP;
            std::string schedule;
        };
        std::vector<V> variants;
        const auto add = [&](const std::string& name, const auto& prepare, const auto& launch, const float* qr, const float* kr, const float* vr, const std::string& schedule) {
            variants.push_back({name, [=] { launch(prepare()); }, [=] { return timeCall(stream.getCUDAStream(), prepare, launch, warmup, iters, blockMs, warmupMs); }, qr, kr, vr, E16_TMEM_WARNING + schedule});
        };
        const auto prepareFp8 =
            [&] { return std::make_tuple(fk::makeAttentionRead<__nv_fp8_e4m3>(q8, pt.bh, pt.seq, D), fk::makeAttentionRead<__nv_fp8_e4m3>(k8, pt.bh, pt.seq, D), fk::makeAttentionRead<__nv_fp8_e4m3>(v8, pt.bh, pt.seq, D),
                                         fk::make_tuple(fk::NoStage{}, fk::NoStage{}, fk::NoStage{}),
                                         fk::make_tuple(fk::MmaTmemE4m3::build(), fk::MmaTmemE4m3::build()),
                                         fk::make_tuple(fk::AttentionInitPair::build(), fk::KeepScore::build(), fk::MaskOutsideScore::build(), fk::FMax::build(),
                                                        fk::ScaledShiftedRowMax::build({scale8, 8.f}), fk::Exp2Difference::build(), fk::MaxChanged::build(),
                                                        fk::Exp2ScaledProbabilityPair::build(scale8), fk::Exp2ScaledEdgeProbabilityPair::build(scale8),
                                                        fk::AddPair::build(), fk::MulPair::build(),
                                                        fk::PackE4m3x4::build(), fk::InvSumPair::build().then(fk::Mul<float>::build(scaleV)), fk::MulPair::build()),
                                         fk::Float2ToBf16x2::build().then(fk::PerThreadWrite<fk::ND::_3D, uint>::build(fk::RawPtr<fk::ND::_3D, uint>{
                                             reinterpret_cast<uint*>(o), fk::PtrDims<fk::ND::_3D>(D / 2, pt.seq, pt.bh, 1, D * sizeof(__nv_bfloat16))}))); };
        const auto prepareBf16 =
            [&] { return std::make_tuple(fk::makeAttentionRead<__nv_bfloat16>(q, pt.bh, pt.seq, D), fk::makeAttentionRead<__nv_bfloat16>(k, pt.bh, pt.seq, D), fk::makeAttentionRead<__nv_bfloat16>(v, pt.bh, pt.seq, D),
                                         fk::make_tuple(fk::NoStage{}, fk::NoStage{}, fk::NoStage{}),
                                         fk::make_tuple(fk::MmaTmemBf16::build(), fk::MmaTmemBf16::build()),
                                         fk::make_tuple(fk::AttentionInitPair::build(), fk::KeepScore::build(), fk::MaskOutsideScore::build(), fk::FMax::build(),
                                                        fk::ScaledRowMax::build(scale2), fk::Exp2Difference::build(), fk::MaxChanged::build(),
                                                        fk::Exp2ScaledProbabilityPair::build(scale2), fk::Exp2ScaledEdgeProbabilityPair::build(scale2),
                                                        fk::AddPair::build(), fk::MulPair::build(),
                                                        fk::PackBf16x2::build(), fk::InvSumPair::build(), fk::MulPair::build()),
                                         fk::Float2ToBf16x2::build().then(fk::PerThreadWrite<fk::ND::_3D, uint>::build(fk::RawPtr<fk::ND::_3D, uint>{
                                             reinterpret_cast<uint*>(o), fk::PtrDims<fk::ND::_3D>(D / 2, pt.seq, pt.bh, 1, D * sizeof(__nv_bfloat16))}))); };
#if !defined(E16_TMEM_STAND_IN)
        // the rows _scalar: the same with the operations for one value
        const auto prepareFp8Scalar =
            [&] { return std::make_tuple(fk::makeAttentionRead<__nv_fp8_e4m3>(q8, pt.bh, pt.seq, D), fk::makeAttentionRead<__nv_fp8_e4m3>(k8, pt.bh, pt.seq, D), fk::makeAttentionRead<__nv_fp8_e4m3>(v8, pt.bh, pt.seq, D),
                                         fk::make_tuple(fk::NoStage{}, fk::NoStage{}, fk::NoStage{}),
                                         fk::make_tuple(fk::MmaTmemE4m3::build(), fk::MmaTmemE4m3::build()),
                                         fk::make_tuple(fk::AttentionInit::build(), fk::KeepScore::build(), fk::MaskOutsideScore::build(), fk::FMax::build(),
                                                        fk::ScaledShiftedRowMax::build({scale8, 8.f}), fk::Exp2Difference::build(), fk::MaxChanged::build(),
                                                        fk::Exp2ScaledProbability::build(scale8), fk::Exp2ScaledEdgeProbability::build(scale8),
                                                        fk::Add<float, float, float, fk::UnaryType>::build(), fk::Mul<float, float, float, fk::UnaryType>::build(),
                                                        fk::PackE4m3x4::build(), fk::InvSum::build().then(fk::Mul<float>::build(scaleV)), fk::Mul<float, float, float, fk::UnaryType>::build()),
                                         fk::Float2ToBf16x2::build().then(fk::PerThreadWrite<fk::ND::_3D, uint>::build(fk::RawPtr<fk::ND::_3D, uint>{
                                             reinterpret_cast<uint*>(o), fk::PtrDims<fk::ND::_3D>(D / 2, pt.seq, pt.bh, 1, D * sizeof(__nv_bfloat16))}))); };
        const auto prepareBf16Scalar =
            [&] { return std::make_tuple(fk::makeAttentionRead<__nv_bfloat16>(q, pt.bh, pt.seq, D), fk::makeAttentionRead<__nv_bfloat16>(k, pt.bh, pt.seq, D), fk::makeAttentionRead<__nv_bfloat16>(v, pt.bh, pt.seq, D),
                                         fk::make_tuple(fk::NoStage{}, fk::NoStage{}, fk::NoStage{}),
                                         fk::make_tuple(fk::MmaTmemBf16::build(), fk::MmaTmemBf16::build()),
                                         fk::make_tuple(fk::AttentionInit::build(), fk::KeepScore::build(), fk::MaskOutsideScore::build(), fk::FMax::build(),
                                                        fk::ScaledRowMax::build(scale2), fk::Exp2Difference::build(), fk::MaxChanged::build(),
                                                        fk::Exp2ScaledProbability::build(scale2), fk::Exp2ScaledEdgeProbability::build(scale2),
                                                        fk::Add<float, float, float, fk::UnaryType>::build(), fk::Mul<float, float, float, fk::UnaryType>::build(),
                                                        fk::PackBf16x2::build(), fk::InvSum::build(), fk::Mul<float, float, float, fk::UnaryType>::build()),
                                         fk::Float2ToBf16x2::build().then(fk::PerThreadWrite<fk::ND::_3D, uint>::build(fk::RawPtr<fk::ND::_3D, uint>{
                                             reinterpret_cast<uint*>(o), fk::PtrDims<fk::ND::_3D>(D / 2, pt.seq, pt.bh, 1, D * sizeof(__nv_bfloat16))}))); };
        // the rows _pack4: the FP8 ones with the other operation for the words of P
        const auto prepareFp8Pack4 =
            [&] { return std::make_tuple(fk::makeAttentionRead<__nv_fp8_e4m3>(q8, pt.bh, pt.seq, D), fk::makeAttentionRead<__nv_fp8_e4m3>(k8, pt.bh, pt.seq, D), fk::makeAttentionRead<__nv_fp8_e4m3>(v8, pt.bh, pt.seq, D),
                                         fk::make_tuple(fk::NoStage{}, fk::NoStage{}, fk::NoStage{}),
                                         fk::make_tuple(fk::MmaTmemE4m3::build(), fk::MmaTmemE4m3::build()),
                                         fk::make_tuple(fk::AttentionInitPair::build(), fk::KeepScore::build(), fk::MaskOutsideScore::build(), fk::FMax::build(),
                                                        fk::ScaledShiftedRowMax::build({scale8, 8.f}), fk::Exp2Difference::build(), fk::MaxChanged::build(),
                                                        fk::Exp2ScaledProbabilityPair::build(scale8), fk::Exp2ScaledEdgeProbabilityPair::build(scale8),
                                                        fk::AddPair::build(), fk::MulPair::build(),
                                                        fk::PackE4m3x4AtOnce::build(), fk::InvSumPair::build().then(fk::Mul<float>::build(scaleV)), fk::MulPair::build()),
                                         fk::Float2ToBf16x2::build().then(fk::PerThreadWrite<fk::ND::_3D, uint>::build(fk::RawPtr<fk::ND::_3D, uint>{
                                             reinterpret_cast<uint*>(o), fk::PtrDims<fk::ND::_3D>(D / 2, pt.seq, pt.bh, 1, D * sizeof(__nv_bfloat16))}))); };
        const auto prepareFp8ScalarPack4 =
            [&] { return std::make_tuple(fk::makeAttentionRead<__nv_fp8_e4m3>(q8, pt.bh, pt.seq, D), fk::makeAttentionRead<__nv_fp8_e4m3>(k8, pt.bh, pt.seq, D), fk::makeAttentionRead<__nv_fp8_e4m3>(v8, pt.bh, pt.seq, D),
                                         fk::make_tuple(fk::NoStage{}, fk::NoStage{}, fk::NoStage{}),
                                         fk::make_tuple(fk::MmaTmemE4m3::build(), fk::MmaTmemE4m3::build()),
                                         fk::make_tuple(fk::AttentionInit::build(), fk::KeepScore::build(), fk::MaskOutsideScore::build(), fk::FMax::build(),
                                                        fk::ScaledShiftedRowMax::build({scale8, 8.f}), fk::Exp2Difference::build(), fk::MaxChanged::build(),
                                                        fk::Exp2ScaledProbability::build(scale8), fk::Exp2ScaledEdgeProbability::build(scale8),
                                                        fk::Add<float, float, float, fk::UnaryType>::build(), fk::Mul<float, float, float, fk::UnaryType>::build(),
                                                        fk::PackE4m3x4AtOnce::build(), fk::InvSum::build().then(fk::Mul<float>::build(scaleV)), fk::Mul<float, float, float, fk::UnaryType>::build()),
                                         fk::Float2ToBf16x2::build().then(fk::PerThreadWrite<fk::ND::_3D, uint>::build(fk::RawPtr<fk::ND::_3D, uint>{
                                             reinterpret_cast<uint*>(o), fk::PtrDims<fk::ND::_3D>(D / 2, pt.seq, pt.bh, 1, D * sizeof(__nv_bfloat16))}))); };
#endif
        // the column schedule: the products, the values that the softmax operations take at a time, and the tiles
        const std::string products8 = "both products in fp8 (tcgen05; MmaTmemE4m3); softmax in fp32", products16 = "both products in bf16 (tcgen05; MmaTmemBf16), on E16's bf16 inputs; softmax in fp32";
        const std::string inFp8 = products8 + ", two values at a time", inBf16 = products16 + ", two values at a time";
        const std::string tile8 = "; tiles of " + std::to_string(fk::flashAttentionTmemTileKeys(32, D)) + " keys, the library's choice";
        const std::string tile16 = "; tiles of " + std::to_string(fk::flashAttentionTmemTileKeys(16, D)) + " keys, the library's choice";
        add("fkl_tmem_fp8", prepareFp8,
            [&](const auto& set) {
                const auto& [qr, kr, vr, stages, products, softmax, output] = set;
                fk::executeOperations<fk::FlashAttentionTmemDPP<fk::ParArch::GPU_NVIDIA, D>>(stream, details, qr, kr, vr, stages, products, softmax, output);
            }, ref8.x[0], ref8.x[1], ref8.x[2], inFp8 + tile8);
        add("fkl_tmem_bf16", prepareBf16,
            [&](const auto& set) {
                const auto& [qr, kr, vr, stages, products, softmax, output] = set;
                fk::executeOperations<fk::FlashAttentionTmemDPP<fk::ParArch::GPU_NVIDIA, D>>(stream, details, qr, kr, vr, stages, products, softmax, output);
            }, qRef, kRef, vRef, inBf16 + tile16);
#if !defined(E16_TMEM_STAND_IN)
        const auto withTilesOfTheLibrary = [&](const auto& set) {
            const auto& [qr, kr, vr, stages, products, softmax, output] = set;
            fk::executeOperations<fk::FlashAttentionTmemDPP<fk::ParArch::GPU_NVIDIA, D>>(stream, details, qr, kr, vr, stages, products, softmax, output);
        };
        const auto withTilesOf64Keys = [&](const auto& set) {
            const auto& [qr, kr, vr, stages, products, softmax, output] = set;
            fk::executeOperations<fk::FlashAttentionTmemDPP<fk::ParArch::GPU_NVIDIA, D, void, void, void, void, void, void, void, 0, 64>>(stream, details, qr, kr, vr, stages, products, softmax, output);
        };
        const auto withTilesOf128Keys = [&](const auto& set) {
            const auto& [qr, kr, vr, stages, products, softmax, output] = set;
            fk::executeOperations<fk::FlashAttentionTmemDPP<fk::ParArch::GPU_NVIDIA, D, void, void, void, void, void, void, void, 0, 128>>(stream, details, qr, kr, vr, stages, products, softmax, output);
        };
        const auto withSumOfPairs = [&](const auto& set) {
            const auto& [qr, kr, vr, stages, products, softmax, output] = set;
            fk::executeOperations<fk::FlashAttentionTmemDPP<fk::ParArch::GPU_NVIDIA, D>>(
                stream, details, qr, kr, vr, stages, fk::make_tuple(fk::get<0>(products), fk::get<1>(products), fk::AddPair::build()), softmax, output);
        };
        const auto withSumOfOneValue = [&](const auto& set) {
            const auto& [qr, kr, vr, stages, products, softmax, output] = set;
            fk::executeOperations<fk::FlashAttentionTmemDPP<fk::ParArch::GPU_NVIDIA, D>>(
                stream, details, qr, kr, vr, stages, fk::make_tuple(fk::get<0>(products), fk::get<1>(products), fk::Add<float, float, float, fk::UnaryType>::build()), softmax, output);
        };
        const auto inPartsOf64 = [&](const auto& set) {
            const auto& [qr, kr, vr, stages, products, softmax, output] = set;
            fk::executeOperations<fk::FlashAttentionTmemDPP<fk::ParArch::GPU_NVIDIA, D, void, void, void, void, void, void, void, 64, 128>>(stream, details, qr, kr, vr, stages, products, softmax, output);
        };
        const auto inPartsOf32 = [&](const auto& set) {
            const auto& [qr, kr, vr, stages, products, softmax, output] = set;
            fk::executeOperations<fk::FlashAttentionTmemDPP<fk::ParArch::GPU_NVIDIA, D, void, void, void, void, void, void, void, 32, 128>>(stream, details, qr, kr, vr, stages, products, softmax, output);
        };
        const std::string oneInFp8 = products8 + ", one value at a time", oneInBf16 = products16 + ", one value at a time";
        const std::string added = "; the tiles summed by an fp32 addition", packed = "; the four values of a word of P packed at once";
        add("fkl_tmem_fp8_scalar", prepareFp8Scalar, withTilesOfTheLibrary, ref8.x[0], ref8.x[1], ref8.x[2], oneInFp8 + tile8);
        add("fkl_tmem_bf16_scalar", prepareBf16Scalar, withTilesOfTheLibrary, qRef, kRef, vRef, oneInBf16 + tile16);
        add("fkl_tmem_fp8_kv64", prepareFp8, withTilesOf64Keys, ref8.x[0], ref8.x[1], ref8.x[2], inFp8 + "; tiles of 64 keys");
        add("fkl_tmem_fp8_kv128", prepareFp8, withTilesOf128Keys, ref8.x[0], ref8.x[1], ref8.x[2], inFp8 + "; tiles of 128 keys");
        add("fkl_tmem_bf16_kv64", prepareBf16, withTilesOf64Keys, qRef, kRef, vRef, inBf16 + "; tiles of 64 keys");
        add("fkl_tmem_bf16_kv128", prepareBf16, withTilesOf128Keys, qRef, kRef, vRef, inBf16 + "; tiles of 128 keys");
        add("fkl_tmem_fp8_sum", prepareFp8, withSumOfPairs, ref8.x[0], ref8.x[1], ref8.x[2], inFp8 + tile8 + added);
        add("fkl_tmem_fp8_pack4", prepareFp8Pack4, withTilesOfTheLibrary, ref8.x[0], ref8.x[1], ref8.x[2], inFp8 + tile8 + packed);
        add("fkl_tmem_fp8_s64", prepareFp8, inPartsOf64, ref8.x[0], ref8.x[1], ref8.x[2], inFp8 + "; tiles of 128 keys, scores in parts of 64 columns");
        add("fkl_tmem_fp8_s32", prepareFp8, inPartsOf32, ref8.x[0], ref8.x[1], ref8.x[2], inFp8 + "; tiles of 128 keys, scores in parts of 32 columns");
        add("fkl_tmem_bf16_s64", prepareBf16, inPartsOf64, qRef, kRef, vRef, inBf16 + "; tiles of 128 keys, scores in parts of 64 columns");
        add("fkl_tmem_bf16_s32", prepareBf16, inPartsOf32, qRef, kRef, vRef, inBf16 + "; tiles of 128 keys, scores in parts of 32 columns");
        // two or three of these choices at once
        add("fkl_tmem_fp8_scalar_kv64", prepareFp8Scalar, withTilesOf64Keys, ref8.x[0], ref8.x[1], ref8.x[2], oneInFp8 + "; tiles of 64 keys");
        add("fkl_tmem_bf16_scalar_kv64", prepareBf16Scalar, withTilesOf64Keys, qRef, kRef, vRef, oneInBf16 + "; tiles of 64 keys");
        add("fkl_tmem_bf16_scalar_kv128", prepareBf16Scalar, withTilesOf128Keys, qRef, kRef, vRef, oneInBf16 + "; tiles of 128 keys");
        add("fkl_tmem_fp8_kv64_pack4", prepareFp8Pack4, withTilesOf64Keys, ref8.x[0], ref8.x[1], ref8.x[2], inFp8 + "; tiles of 64 keys" + packed);
        add("fkl_tmem_fp8_scalar_pack4", prepareFp8ScalarPack4, withTilesOfTheLibrary, ref8.x[0], ref8.x[1], ref8.x[2], oneInFp8 + tile8 + packed);
        add("fkl_tmem_fp8_scalar_kv64_pack4", prepareFp8ScalarPack4, withTilesOf64Keys, ref8.x[0], ref8.x[1], ref8.x[2], oneInFp8 + "; tiles of 64 keys" + packed);
        add("fkl_tmem_fp8_sum_pack4", prepareFp8Pack4, withSumOfPairs, ref8.x[0], ref8.x[1], ref8.x[2], inFp8 + tile8 + added + packed);
        add("fkl_tmem_fp8_scalar_sum", prepareFp8Scalar, withSumOfOneValue, ref8.x[0], ref8.x[1], ref8.x[2], oneInFp8 + tile8 + added);
        add("fkl_tmem_fp8_scalar_sum_pack4", prepareFp8ScalarPack4, withSumOfOneValue, ref8.x[0], ref8.x[1], ref8.x[2], oneInFp8 + tile8 + added + packed);
#endif

        // the rows of this run: the ones that E16_VARIANTS names, of them the FP8 ones for the check input
        const std::vector<std::string> wanted = wantedRows();
        for (const std::string& name : wanted) {
            if (std::none_of(variants.begin(), variants.end(), [&](const V& x) { return x.name == name; })) { throw std::runtime_error("E16_VARIANTS: this program has no row " + name); }
        }
        variants.erase(std::remove_if(variants.begin(), variants.end(), [&](const V& x) {
            return std::find(wanted.begin(), wanted.end(), x.name) == wanted.end() || (peaked && x.name.rfind("fkl_tmem_fp8", 0) != 0);
        }), variants.end());
        // ORDER: the rows are rotated by one place from one configuration to the next and with E16_ROTATE
        if (!peaked) { std::rotate(variants.begin(), variants.begin() + (configIndex()++ + rotateOffset()) % static_cast<int>(variants.size()), variants.end()); }
        const bool profile = envString("E16_PROFILE", "0") == "1";   // one call per row and no timing: for Nsight Compute
        int position = 0;
        for (const V& variant : variants) {
            ++position;
            FKLB_CUDA_CHECK(cudaMemsetAsync(o, 0, n * sizeof(__nv_bfloat16), stream.getCUDAStream()));
            variant.once();
            FKLB_CUDA_CHECK(cudaGetLastError());
            FKLB_CUDA_CHECK(cudaStreamSynchronize(stream.getCUDAStream()));
            double maxErr = 0.0, meanErr = 0.0;
            errorAgainst(pt, o, variant.qRefP, variant.kRefP, variant.vRefP, maxErr, meanErr, 1.f, 0.f);
            if (peaked || profile) {
                writeRow(csv, repetitions, gpu, pt, variant.name, position, 0, Timing{}, maxErr, meanErr, KernelFacts{}, variant.schedule, 0, 0, 0, "",
                         peaked ? peakedNote(o) : std::string("profile run: one call, not timed"));
                continue;
            }
            const KernelFacts facts = captureFacts(stream.getCUDAStream(), variant.once);
            if (fklb::gpuTime.used()) { FKLB_CUDA_CHECK(cudaMemsetAsync(o, 0, n * sizeof(__nv_bfloat16), stream.getCUDAStream())); }
            const Timing t = variant.timed();
            if (fklb::gpuTime.used()) {   // the output of the last traced call: a kernel could be wrong only under CUPTI
                double maxTraced = 0.0, meanTraced = 0.0;
                errorAgainst(pt, o, variant.qRefP, variant.kRefP, variant.vRefP, maxTraced, meanTraced, 1.f, 0.f);
                maxErr = fklb::maxKeepNaN(maxErr, maxTraced);
                meanErr = fklb::maxKeepNaN(meanErr, meanTraced);
            }
            writeRow(csv, repetitions, gpu, pt, variant.name, position, iters, t, maxErr, meanErr, facts, variant.schedule, 0, 0, 0, "", "");
        }
        FKLB_CUDA_CHECK(cudaStreamSynchronize(stream.getCUDAStream()));
        for (void* p : {static_cast<void*>(q8), static_cast<void*>(k8), static_cast<void*>(v8), static_cast<void*>(q), static_cast<void*>(k), static_cast<void*>(v), static_cast<void*>(o),
                        static_cast<void*>(qRef), static_cast<void*>(kRef), static_cast<void*>(vRef)}) {
            FKLB_CUDA_CHECK(cudaFree(p));
        }
    }
};

template <int D>
void runDim(fklb::CsvWriter& csv, fklb::AttentionRepetitions& repetitions, const std::vector<int>& seqs, const std::vector<int>& causals, const int tokens, const int minBh, const int fixedBh, const std::string& gpu) {
    Runner<D> runner(csv, repetitions, std::atoi(envString("E16_WARMUP", "10").c_str()), std::atoi(envString("E16_ITERS", "15").c_str()), std::atof(envString("E16_BLOCK_MS", "20").c_str()),
                     std::atof(envString("E16_WARMUP_MS", "300").c_str()), gpu);
    if (D == PEAKED_D) { runner.run(Point{PEAKED_D, PEAKED_SEQ, PEAKED_BH, false}, true); }
    for (const int seq : seqs) {
        for (const int causal : causals) { runner.run(Point{D, seq, fixedBh > 0 ? fixedBh : std::max(minBh, tokens / seq), causal != 0}); }
    }
}
}  // namespace

int launch() {
    cudaDeviceProp prop;
    FKLB_CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    const std::vector<int> dims = envList("E16_DIMS", "64,128"), seqs = envList("E16_SEQS", "512,1024,2048,4096,8192"), causals = envList("E16_CAUSAL", "0,1");
    const int tokens = std::atoi(envString("E16_TOKENS", "262144").c_str()), minBh = std::atoi(envString("E16_MIN_BH", "4").c_str()), fixedBh = std::atoi(envString("E16_BH", "0").c_str());
    const std::string inputNotes = checkFp8InputFiles(dims, seqs, tokens, minBh, fixedBh);
    fklb::AttentionRepetitions repetitions(E16_TMEM_NAME);
    fklb::CsvWriter csv(E16_TMEM_NAME ".csv", fklb::gpuTime.title(E16_TMEM_WARNING "E16 on tensor memory, FKL: fk::FlashAttentionTmemDPP with both products in FP8 (fkl_tmem_fp8) and in bf16 (fkl_tmem_bf16)"),
                        E16_LIBRARY_COLUMNS,
                        std::string(E16_TMEM_WARNING) + E16_FP8_COMMON_NOTES + "; fkl_tmem_bf16 = the same DPP with bf16 products on E16's bf16 inputs, its error against their fp32 attention; both rows: the softmax "
                        "operations take two neighbouring values at a time, and the library chooses the tiles (bf16 with D 128: 64 keys, else 128); rows with _scalar: the same with operations for one value; "
                        "rows with _kv64 and _kv128: tiles of 64 or 128 keys, one of them is the kernel of the row without it; rows with _sum: the tiles are summed by an fp32 addition, a third product of "
                        "the call; rows with _pack4: the four values of a word of P are packed at once, in the other FP8 rows in two casts; rows with _s64 and _s32: tiles of 128 keys, and the scores are read from tensor memory in parts of 64 or 32 columns, in the other rows in one part; a name with two or three of these endings: these choices together; ORDER: the rows are rotated by one place from one configuration to the next and with E16_ROTATE; the columns block_q, "
                        "block_kv, num_warps and split_kv are not used (0, empty): the tiles are in the grid and the kernel name" + inputNotes);
    for (const int d : dims) {
        if (d == 64) { runDim<64>(csv, repetitions, seqs, causals, tokens, minBh, fixedBh, prop.name); }
        else if (d == 128) { runDim<128>(csv, repetitions, seqs, causals, tokens, minBh, fixedBh, prop.name); }
        else { throw std::runtime_error("head dimension " + std::to_string(d) + " is not compiled"); }
    }
    return 0;
}
