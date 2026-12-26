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

// DEVELOPMENT ONLY, no official row and no paper number: FKL's forward attention with both products in int8 (fk::MmaM16N8K32S8S32, fk::MmaM16N8K32U8S8F32), next to its FP8 and its bf16
// row. A copy of e16_fp8.cu; the inputs in int8 are E16's bf16 values with one scale per tensor (max|x| / 127, rounded to the nearest integer), in no file.
//   fkl_int8        the operations of the library
//   fkl_int8_cvt    the same, but the P V product starts its integer sum at 0 and makes it a float with a conversion (I2FP) instead of an fp32 addition. The same bits
//   fkl_int8_bias   the same as fkl_int8, but a score becomes a float with an integer and an fp32 addition instead of a conversion. The same bits up to HEAD_DIM 256
//   fkl_int8_kv64   fkl_int8 with tiles of 64 x 64, where the library chooses 64 x 128: 134 registers instead of 182 at D 64 (sm_89)
//   fkl_fp8, fkl_bf16   as in e16_fp8.cu
// Every row also has, in its note, the error against the fp32 attention of the bf16 values, so that the errors of the formats can be compared; the columns have the error against the row's own
// dequantised inputs. The check input (one key far above 4095 equal ones) runs in all three formats: int8 loses the 4095 keys there, see the comment of fk::PackU8x4.
#include <common/main.h>

#include <attention-libraries/e16_fp8_common.h>

#include <fused_kernel/fused_kernel.h>
#include <fused_kernel/algorithms/attention/flash_attention_mma.h>
#include <fused_kernel/algorithms/basic_ops/arithmetic.h>

#include <tuple>

namespace {

// is mma.sync with e4m3 operands an FP8 instruction on the GPU that runs this program? The name of the row and its schedule follow the answer, whatever the program was compiled for
bool fp8ProductInHardware() {
    int device = 0, major = 0, minor = 0;
    FKLB_CUDA_CHECK(cudaGetDevice(&device));
    FKLB_CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
    FKLB_CUDA_CHECK(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device));
    return (major == 8 && minor == 9) || major == 12;
}
const char* const FP16_ROW = "fkl_fp8in_fp16";

struct Int8Tensor {
    std::vector<int8_t> x;
    float scale = 1.f;
    explicit Int8Tensor(const std::vector<__nv_bfloat16>& v) : x(v.size()) {
        float mx = 0.f;
        for (const __nv_bfloat16 e : v) { mx = std::fmax(mx, std::fabs(__bfloat162float(e))); }
        scale = mx / 127.f;
        for (size_t i = 0; i < v.size(); ++i) { x[i] = static_cast<int8_t>(std::nearbyint(__bfloat162float(v[i]) / scale)); }
    }
    // the fp32 copy of the two checked heads, dequantised, on the device
    float* reference(const Point& pt) const {
        const size_t perHead = static_cast<size_t>(pt.seq) * pt.d;
        std::vector<float> heads(2 * perHead);
        for (size_t i = 0; i < 2 * perHead; ++i) { heads[i] = static_cast<float>(x[i < perHead ? i : (pt.bh - 2) * perHead + i]) * scale; }
        return uploaded(heads);
    }
};

// ---- the two other forms of the operations, for the measurement only
struct ProductThatConverts {
private:
    using SelfType = ProductThatConverts;
public:
    FK_STATIC_STRUCT(ProductThatConverts, SelfType)
    static constexpr int DEPTH = 32;
    using Parent = fk::UnaryOperation<fk::Tuple<uint4, uint2, float4>, float4, ProductThatConverts>;
    DECLARE_UNARY_PARENT
    FK_HOST_DEVICE_STATIC OutputType exec(const InputType input) {
#if defined(__CUDA_ARCH__)
        const uint4 a = fk::get<0>(input);
        const uint2 b = fk::get<1>(input);
        const float4 c = fk::get<2>(input);
        int4 d;
        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %10, %10, %10};"
                     : "=r"(d.x), "=r"(d.y), "=r"(d.z), "=r"(d.w) : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y), "r"(0));
        return make_float4(c.x + static_cast<float>(d.x), c.y + static_cast<float>(d.y), c.z + static_cast<float>(d.z), c.w + static_cast<float>(d.w));
#else
        return fk::get<2>(input);
#endif
    }
};
__host__ __device__ inline float biasedScore(const float bits) {
#if defined(__CUDA_ARCH__)
    return __int_as_float(__float_as_int(bits) + 0x4B400000) - 12582912.f;
#else
    return bits;
#endif
}
struct BiasScore {
private:
    using SelfType = BiasScore;
public:
    FK_STATIC_STRUCT(BiasScore, SelfType)
    using Parent = fk::UnaryOperation<fk::Tuple<float, int, int>, float, BiasScore>;
    DECLARE_UNARY_PARENT
    FK_HOST_DEVICE_STATIC OutputType exec(const InputType input) { return biasedScore(fk::get<0>(input)); }
};
struct BiasMaskOutsideScore {
private:
    using SelfType = BiasMaskOutsideScore;
public:
    FK_STATIC_STRUCT(BiasMaskOutsideScore, SelfType)
    using Parent = fk::UnaryOperation<fk::Tuple<float, int, int, bool>, float, BiasMaskOutsideScore>;
    DECLARE_UNARY_PARENT
    FK_HOST_DEVICE_STATIC OutputType exec(const InputType input) { return fk::get<3>(input) ? -FLT_MAX : biasedScore(fk::get<0>(input)); }
};

template <int D>
struct Runner {
    fklb::CsvWriter& csv;
    fk::Stream stream;
    const int warmup, iters;
    const double blockMs, warmupMs;
    std::string gpu;

    Runner(fklb::CsvWriter& c, const int w, const int i, const double block, const double warmMs, std::string g) : csv(c), warmup(w), iters(i), blockMs(block), warmupMs(warmMs), gpu(std::move(g)) {}

    // one configuration; peaked: the check input, not timed
    void run(const Point& pt, const bool peaked = false) {
        const size_t n = static_cast<size_t>(pt.bh) * pt.seq * D;
        Inputs in;
        if (peaked) { peakedValues(in.q, in.k, in.v); } else { in = readInputs(D, pt.seq, pt.bh, inputDir() + "/" + inputName(D, pt.seq, pt.bh)); }
        const Fp8Inputs in8 = peaked ? peakedInputs() : fp8Inputs(pt, in);
        const Fp8References ref8(pt, in8);
        const Int8Tensor iq(in.q), ik(in.k), iv(in.v);
        int8_t *const qi = uploaded(iq.x), *const ki = uploaded(ik.x), *const vi = uploaded(iv.x);
        float *const qiRef = iq.reference(pt), *const kiRef = ik.reference(pt), *const viRef = iv.reference(pt);
        __nv_fp8_e4m3* const q8 = reinterpret_cast<__nv_fp8_e4m3*>(uploaded(in8.x[0]));
        __nv_fp8_e4m3* const k8 = reinterpret_cast<__nv_fp8_e4m3*>(uploaded(in8.x[1]));
        __nv_fp8_e4m3* const v8 = reinterpret_cast<__nv_fp8_e4m3*>(uploaded(in8.x[2]));
        __nv_bfloat16 *q = nullptr, *k = nullptr, *v = nullptr, *o = nullptr;
        float *qRef = nullptr, *kRef = nullptr, *vRef = nullptr;
        FKLB_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&o), n * sizeof(__nv_bfloat16)));
        {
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

        // The logit scale 1/sqrt(D) times log2(e), because the operations of the tensor-core softmax work in base 2 (as e16_attention.cu); for fkl_fp8 also times the scales of Q and K, so
        // that the scores of the e4m3 values are the ones of the values. The scale of V goes into the factor of a row
        const float scale2 = rsqrtf(static_cast<float>(D)) * 1.4426950408889634f;
        const float scale8 = scale2 * in8.scales[0] * in8.scales[1];
        const float scaleV = in8.scales[2];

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
            variants.push_back({name, [=] { launch(prepare()); }, [=] { return timeCall(stream.getCUDAStream(), prepare, launch, warmup, iters, blockMs, warmupMs); }, qr, kr, vr, schedule});
        };
        const bool fp8Hardware = fp8ProductInHardware();
        add(fp8Hardware ? "fkl_fp8" : FP16_ROW,
            [&] { return std::make_tuple(fk::makeAttentionRead<__nv_fp8_e4m3>(q8, pt.bh, pt.seq, D), fk::makeAttentionRead<__nv_fp8_e4m3>(k8, pt.bh, pt.seq, D), fk::makeAttentionRead<__nv_fp8_e4m3>(v8, pt.bh, pt.seq, D),
                                         fk::make_tuple(fk::NoStage{}, fk::NoStage{}, fk::NoStage{}),
                                         fk::make_tuple(fk::MmaM16N8K32E4m3::build(), fk::MmaM16N8K32E4m3::build()),
                                         fk::make_tuple(fk::AttentionInit::build(), fk::KeepScore::build(), fk::MaskOutsideScore::build(), fk::FMax::build(),
                                                        fk::ScaledShiftedRowMax::build({scale8, 8.f}), fk::Exp2Difference::build(), fk::MaxChanged::build(),
                                                        fk::Exp2ScaledProbability::build(scale8), fk::Exp2ScaledEdgeProbability::build(scale8),
                                                        fk::Add<float, float, float, fk::UnaryType>::build(), fk::Mul<float, float, float, fk::UnaryType>::build(),
                                                        fk::PackE4m3x4::build(), fk::InvSum::build().then(fk::Mul<float>::build(scaleV)), fk::Mul<float, float, float, fk::UnaryType>::build()),
                                         fk::Float2ToBf16x2::build().then(fk::PerThreadWrite<fk::ND::_3D, uint>::build(fk::RawPtr<fk::ND::_3D, uint>{
                                             reinterpret_cast<uint*>(o), fk::PtrDims<fk::ND::_3D>(D / 2, pt.seq, pt.bh, 1, D * sizeof(__nv_bfloat16))}))); },
            [&](const auto& set) {
                const auto& [qr, kr, vr, stages, products, softmax, output] = set;
                // the short FlashAttentionMmaDPP: its executor chooses the tiles (fk::flashAttentionMmaTiles) and launches one kernel
                fk::executeOperations<fk::FlashAttentionMmaDPP<fk::ParArch::GPU_NVIDIA, D>>(
                    stream, fk::FlashAttentionMmaDetails{pt.bh, pt.seq, pt.seq, pt.causal}, qr, kr, vr, stages, products, softmax, output);
            }, ref8.x[0], ref8.x[1], ref8.x[2],
            fp8Hardware ? "both products in fp8 (e4m3 x e4m3 -> fp32; MmaM16N8K32E4m3); softmax in fp32; tiles: the library's choice"
                        : "inputs in e4m3, both products computed in HALF PRECISION (fp16): this GPU has no FP8 product outside tensor memory, the compiler replaces MmaM16N8K32E4m3 by HMMA.16816.F32; "
                          "softmax in fp32; tiles: the library's choice");
        // the int8 rows: their products, their score operations and their tiles
        const float scaleI = scale2 * iq.scale * ik.scale, scaleVI = iv.scale / 255.f;
        const auto addInt8 = [&](const std::string& name, const auto& products, const auto& score, const auto& scoreEdge, const auto& execute, const std::string& schedule) {
            add(name,
                [=] { return std::make_tuple(fk::makeAttentionRead<int8_t>(qi, pt.bh, pt.seq, D), fk::makeAttentionRead<int8_t>(ki, pt.bh, pt.seq, D), fk::makeAttentionRead<int8_t>(vi, pt.bh, pt.seq, D),
                                             fk::make_tuple(fk::NoStage{}, fk::NoStage{}, fk::NoStage{}), products,
                                             fk::make_tuple(fk::AttentionInit::build(), score, scoreEdge, fk::FMax::build(),
                                                            fk::ScaledRowMax::build(scaleI), fk::Exp2Difference::build(), fk::MaxChanged::build(),
                                                            fk::Exp2ScaledProbability::build(scaleI), fk::Exp2ScaledEdgeProbability::build(scaleI),
                                                            fk::Add<float, float, float, fk::UnaryType>::build(), fk::Mul<float, float, float, fk::UnaryType>::build(),
                                                            fk::PackU8x4::build(), fk::InvSum::build().then(fk::Mul<float>::build(scaleVI)), fk::Mul<float, float, float, fk::UnaryType>::build()),
                                             fk::Float2ToBf16x2::build().then(fk::PerThreadWrite<fk::ND::_3D, uint>::build(fk::RawPtr<fk::ND::_3D, uint>{
                                                 reinterpret_cast<uint*>(o), fk::PtrDims<fk::ND::_3D>(D / 2, pt.seq, pt.bh, 1, D * sizeof(__nv_bfloat16))}))); },
                execute, qiRef, kiRef, viRef, schedule);
        };
        const auto automaticTiles = [&](const auto& set) {
            const auto& [qr, kr, vr, stages, products, softmax, output] = set;
            fk::executeOperations<fk::FlashAttentionMmaDPP<fk::ParArch::GPU_NVIDIA, D>>(
                stream, fk::FlashAttentionMmaDetails{pt.bh, pt.seq, pt.seq, pt.causal}, qr, kr, vr, stages, products, softmax, output);
        };
        const auto tiles64 = [&](const auto& set) {
            const auto& [qr, kr, vr, stages, products, softmax, output] = set;
            using QR = std::decay_t<decltype(qr)>;
            fk::executeOperations<fk::FlashAttentionMmaDPP<fk::ParArch::GPU_NVIDIA, D, fk::AttentionStaging::COPY, fk::AttentionStaging::COPY, QR, QR, QR, std::decay_t<decltype(stages)>,
                                                           std::decay_t<decltype(products)>, std::decay_t<decltype(softmax)>, std::decay_t<decltype(output)>, 64, 64, 4>>(
                stream, fk::FlashAttentionMmaDetails{pt.bh, pt.seq, pt.seq, pt.causal}, qr, kr, vr, stages, products, softmax, output);
        };
        const auto products = fk::make_tuple(fk::MmaM16N8K32S8S32::build(), fk::MmaM16N8K32U8S8F32::build());
        addInt8("fkl_int8", products, fk::S32Score::build(), fk::S32MaskOutsideScore::build(), automaticTiles,
                "both products in int8 (s8 x s8, u8 x s8 -> s32); softmax and output sums in fp32; tiles: the library's choice");
        addInt8("fkl_int8_cvt", fk::make_tuple(fk::MmaM16N8K32S8S32::build(), ProductThatConverts::build()), fk::S32Score::build(), fk::S32MaskOutsideScore::build(), automaticTiles,
                "fkl_int8 with a conversion instruction after every mma of P V");
        addInt8("fkl_int8_bias", products, BiasScore::build(), BiasMaskOutsideScore::build(), automaticTiles, "fkl_int8 with an integer and an fp32 addition instead of the conversion of a score");
        if (fk::flashAttentionMmaTiles<D, fk::AttentionStaging::COPY, 32>(pt.bh, pt.seq, pt.causal).blockKV != 64) {
            addInt8("fkl_int8_kv64", products, fk::S32Score::build(), fk::S32MaskOutsideScore::build(), tiles64, "fkl_int8 with tiles 64 x 64 instead of the library's choice");
        }
        {
            add("fkl_bf16",
                [&] { return std::make_tuple(fk::makeAttentionRead<__nv_bfloat16>(q, pt.bh, pt.seq, D), fk::makeAttentionRead<__nv_bfloat16>(k, pt.bh, pt.seq, D), fk::makeAttentionRead<__nv_bfloat16>(v, pt.bh, pt.seq, D),
                                             fk::make_tuple(fk::NoStage{}, fk::NoStage{}, fk::NoStage{}),
                                             fk::make_tuple(fk::MmaM16N8K16Bf16::build(), fk::MmaM16N8K16Bf16::build()),
                                             fk::make_tuple(fk::AttentionInit::build(), fk::KeepScore::build(), fk::MaskOutsideScore::build(), fk::FMax::build(),
                                                            fk::ScaledRowMax::build(scale2), fk::Exp2Difference::build(), fk::MaxChanged::build(),
                                                            fk::Exp2ScaledProbability::build(scale2), fk::Exp2ScaledEdgeProbability::build(scale2),
                                                            fk::Add<float, float, float, fk::UnaryType>::build(), fk::Mul<float, float, float, fk::UnaryType>::build(),
                                                            fk::PackBf16x2::build(), fk::InvSum::build(), fk::Mul<float, float, float, fk::UnaryType>::build()),
                                             fk::Float2ToBf16x2::build().then(fk::PerThreadWrite<fk::ND::_3D, uint>::build(fk::RawPtr<fk::ND::_3D, uint>{
                                                 reinterpret_cast<uint*>(o), fk::PtrDims<fk::ND::_3D>(D / 2, pt.seq, pt.bh, 1, D * sizeof(__nv_bfloat16))}))); },
                [&](const auto& set) {
                    const auto& [qr, kr, vr, stages, products, softmax, output] = set;
                    // the short FlashAttentionMmaDPP: its executor chooses the tiles (fk::flashAttentionMmaTiles) and launches one kernel
                    fk::executeOperations<fk::FlashAttentionMmaDPP<fk::ParArch::GPU_NVIDIA, D>>(
                        stream, fk::FlashAttentionMmaDetails{pt.bh, pt.seq, pt.seq, pt.causal}, qr, kr, vr, stages, products, softmax, output);
                }, qRef, kRef, vRef, "both products in bf16 (bf16 x bf16 -> fp32; MmaM16N8K16Bf16), on E16's bf16 inputs; softmax in fp32; tiles: the library's choice");
        }

        // ORDER: the rows rotate by one place from one configuration to the next and with E16_ROTATE
        if (!peaked) { std::rotate(variants.begin(), variants.begin() + (configIndex()++ + rotateOffset()) % variants.size(), variants.end()); }
        const bool profile = envString("E16_PROFILE", "0") == "1";   // one call per row and no timing: for Nsight Compute
        int position = 0;
        for (const V& variant : variants) {
            if (!variantWanted(variant.name)) { continue; }
            if (variant.name == FP16_ROW && ("," + envString("E16_VARIANTS", "") + ",").find("," + variant.name + ",") == std::string::npos) { continue; }   // only by its complete name
            ++position;
            FKLB_CUDA_CHECK(cudaMemsetAsync(o, 0, n * sizeof(__nv_bfloat16), stream.getCUDAStream()));
            variant.once();
            FKLB_CUDA_CHECK(cudaGetLastError());
            FKLB_CUDA_CHECK(cudaStreamSynchronize(stream.getCUDAStream()));
            double maxErr = 0.0, meanErr = 0.0;
            errorAgainst(pt, o, variant.qRefP, variant.kRefP, variant.vRefP, maxErr, meanErr, 1.f, 0.f);
            double maxAll = 0.0, meanAll = 0.0;
            errorAgainst(pt, o, qRef, kRef, vRef, maxAll, meanAll, 1.f, 0.f);
            std::ostringstream all;
            all << "error against the fp32 attention of the bf16 values: mean " << meanAll << " max " << maxAll;
            if (peaked || profile) {
                writeRow(csv, gpu, pt, variant.name, position, 0, Timing{}, maxErr, meanErr, KernelFacts{}, variant.schedule, 0, 0, 0, "",
                         all.str() + "; " + (peaked ? peakedNote(o) : std::string("profile run: one call, not timed")));
                continue;
            }
            const KernelFacts facts = captureFacts(stream.getCUDAStream(), variant.once);
            const Timing t = variant.timed();
            writeRow(csv, gpu, pt, variant.name, position, iters, t, maxErr, meanErr, facts, variant.schedule, 0, 0, 0, "", all.str());
        }
        FKLB_CUDA_CHECK(cudaStreamSynchronize(stream.getCUDAStream()));
        for (void* p : {static_cast<void*>(q8), static_cast<void*>(k8), static_cast<void*>(v8), static_cast<void*>(q), static_cast<void*>(k), static_cast<void*>(v), static_cast<void*>(o),
                        static_cast<void*>(qRef), static_cast<void*>(kRef), static_cast<void*>(vRef),
                        static_cast<void*>(qi), static_cast<void*>(ki), static_cast<void*>(vi), static_cast<void*>(qiRef), static_cast<void*>(kiRef), static_cast<void*>(viRef)}) {
            FKLB_CUDA_CHECK(cudaFree(p));
        }
    }
};

template <int D>
void runDim(fklb::CsvWriter& csv, const std::vector<int>& seqs, const std::vector<int>& causals, const int tokens, const int minBh, const int fixedBh, const std::string& gpu) {
    Runner<D> runner(csv, std::atoi(envString("E16_WARMUP", "10").c_str()), std::atoi(envString("E16_ITERS", "15").c_str()), std::atof(envString("E16_BLOCK_MS", "20").c_str()),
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
    fklb::CsvWriter csv("e16_int8.csv", "DEVELOPMENT ONLY: FKL's attention with both products in int8, next to FP8 and bf16", E16_LIBRARY_COLUMNS,
                        std::string(E16_FP8_COMMON_NOTES) + "; the int8 rows: E16's bf16 values in int8 with one scale per tensor (max|x| / 127), their error in the columns against the fp32 attention of these "
                        "values; ORDER: the rows rotate by one place from one configuration to the next and with E16_ROTATE" + inputNotes);
    for (const int d : dims) {
        if (d == 64) { runDim<64>(csv, seqs, causals, tokens, minBh, fixedBh, prop.name); }
        else if (d == 128) { runDim<128>(csv, seqs, causals, tokens, minBh, fixedBh, prop.name); }
        else { throw std::runtime_error("head dimension " + std::to_string(d) + " is not compiled"); }
    }
    return 0;
}
