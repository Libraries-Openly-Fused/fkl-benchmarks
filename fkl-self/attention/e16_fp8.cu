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

// E16 with FP8 inputs, FKL's rows: the forward attention of e16_attention.cu's plain row, with Q, K and V in e4m3 and one scale for each of the three; next to it the same attention in bf16 and in
// fp16. The three rows call the same data parallel pattern (fk::FlashAttentionMmaDPP) with other operations.
//   fkl_fp8    both matrix products on FP8 tensor cores (fk::MmaM16N8K32E4m3, mma.sync m16n8k32 f32.e4m3.e4m3.f32), softmax in fp32, bf16 output. Q, K and V are never converted. The
//              probabilities are packed into e4m3 relative to the largest one of their row, times 2^8 (fk::ScaledShiftedRowMax with a shift of 8), as cuDNN's FP8 attention does.
//              Only on compute capability 8.9 and 12.x, where these are FP8 instructions
//   fkl_fp8in_fp16   the same call on a GPU of compute capability 9.0 to 11.x: no FP8 product exists there outside tensor memory (or wgmma), and the compiler replaces mma.sync with e4m3 by two
//              half-precision products (see the comment of the operation). So the row must not be called FP8. It only runs when E16_VARIANTS has its complete name
//   fkl_bf16   the plain row of E16 (mma_raw: both products in bf16) on E16's bf16 inputs, measured next to it
//   fkl_fp16   the same attention with both products in fp16 (fk::MmaM16N8K16F16, mma.sync m16n8k16 f32.f16.f16.f32), softmax in fp32, fp16 output, on E16's bf16 inputs rounded to fp16. Its
//              error is against the fp32 attention of these fp16 values
// The tiles are the library's own choice (the short fk::FlashAttentionMmaDPP). The inputs, the reference and the check input are described in attention-libraries/e16_fp8_common.h; the timing,
// the order rule, the columns and the environment variables are E16's (attention-libraries/e16_library_common.h), and E16_FP8_INPUT_DIR is the folder of the FP8 input files.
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

// Q, K and V of the fp16 row: E16's bf16 values rounded to fp16 (nearest, ties to even), with the output buffer and the fp32 copies of the first and the last head for the error
struct Fp16Inputs {
    __half *x[3]{nullptr, nullptr, nullptr}, *o{nullptr};
    float* ref[3]{nullptr, nullptr, nullptr};
    Fp16Inputs(const Point& pt, const Inputs& in, const bool none) {
        if (none) { return; }
        const size_t perHead = static_cast<size_t>(pt.seq) * pt.d;
        const std::vector<__nv_bfloat16>* const from[3] = {&in.q, &in.k, &in.v};
        for (int t = 0; t < 3; ++t) {
            std::vector<__half> h(from[t]->size());
            for (size_t i = 0; i < h.size(); ++i) { h[i] = __float2half_rn(__bfloat162float((*from[t])[i])); }
            std::vector<float> heads(2 * perHead);
            for (size_t i = 0; i < heads.size(); ++i) { heads[i] = __half2float(h[i < perHead ? i : (pt.bh - 2) * perHead + i]); }
            x[t] = uploaded(h);
            ref[t] = uploaded(heads);
        }
        FKLB_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&o), in.q.size() * sizeof(__half)));
    }
    ~Fp16Inputs() {
        for (int t = 0; t < 3; ++t) { cudaFree(x[t]); cudaFree(ref[t]); }
        cudaFree(o);
    }
    Fp16Inputs(const Fp16Inputs&) = delete;
    Fp16Inputs& operator=(const Fp16Inputs&) = delete;
};

template <int D>
struct Runner {
    fklb::CsvWriter& csv;
    fk::Stream stream;
    const int warmup, iters;
    const double blockMs, warmupMs;
    std::string gpu;

    Runner(fklb::CsvWriter& c, const int w, const int i, const double block, const double warmMs, std::string g) : csv(c), warmup(w), iters(i), blockMs(block), warmupMs(warmMs), gpu(std::move(g)) {}

    // one configuration; peaked: the check input, fkl_fp8 only and not timed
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

        // The logit scale 1/sqrt(D) times log2(e), because the operations of the tensor-core softmax work in base 2 (as e16_attention.cu); for fkl_fp8 also times the scales of Q and K, so
        // that the scores of the e4m3 values are the ones of the values. The scale of V goes into the factor of a row
        const float scale2 = rsqrtf(static_cast<float>(D)) * 1.4426950408889634f;
        const float scale8 = scale2 * in8.scales[0] * in8.scales[1];
        const float scaleV = in8.scales[2];
        const Fp16Inputs in16(pt, in, peaked);

        // The rows: each builds the argument set of one call (prepare: the operations it launches) and launches it (launch: the library call written out), as in e16_attention.cu
        struct V {
            std::string name;
            std::function<void()> once;
            std::function<Timing()> timed;
            const float *qRefP, *kRefP, *vRefP;
            std::string schedule;
            const __half* o16;   // the output of the fp16 row, nullptr for the rows that write bf16
        };
        std::vector<V> variants;
        const auto add = [&](const std::string& name, const auto& prepare, const auto& launch, const float* qr, const float* kr, const float* vr, const std::string& schedule, const __half* o16 = nullptr) {
            variants.push_back({name, [=] { launch(prepare()); }, [=] { return timeCall(stream.getCUDAStream(), prepare, launch, warmup, iters, blockMs, warmupMs); }, qr, kr, vr, schedule, o16});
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
        if (!peaked) {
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
            add("fkl_fp16",
                [&] { return std::make_tuple(fk::makeAttentionRead<__half>(in16.x[0], pt.bh, pt.seq, D), fk::makeAttentionRead<__half>(in16.x[1], pt.bh, pt.seq, D), fk::makeAttentionRead<__half>(in16.x[2], pt.bh, pt.seq, D),
                                             fk::make_tuple(fk::NoStage{}, fk::NoStage{}, fk::NoStage{}),
                                             fk::make_tuple(fk::MmaM16N8K16F16::build(), fk::MmaM16N8K16F16::build()),
                                             fk::make_tuple(fk::AttentionInit::build(), fk::KeepScore::build(), fk::MaskOutsideScore::build(), fk::FMax::build(),
                                                            fk::ScaledRowMax::build(scale2), fk::Exp2Difference::build(), fk::MaxChanged::build(),
                                                            fk::Exp2ScaledProbability::build(scale2), fk::Exp2ScaledEdgeProbability::build(scale2),
                                                            fk::Add<float, float, float, fk::UnaryType>::build(), fk::Mul<float, float, float, fk::UnaryType>::build(),
                                                            fk::PackF16x2::build(), fk::InvSum::build(), fk::Mul<float, float, float, fk::UnaryType>::build()),
                                             fk::Float2ToF16x2::build().then(fk::PerThreadWrite<fk::ND::_3D, uint>::build(fk::RawPtr<fk::ND::_3D, uint>{
                                                 reinterpret_cast<uint*>(in16.o), fk::PtrDims<fk::ND::_3D>(D / 2, pt.seq, pt.bh, 1, D * sizeof(__half))}))); },
                [&](const auto& set) {
                    const auto& [qr, kr, vr, stages, products, softmax, output] = set;
                    // the short FlashAttentionMmaDPP: its executor chooses the tiles (fk::flashAttentionMmaTiles) and launches one kernel
                    fk::executeOperations<fk::FlashAttentionMmaDPP<fk::ParArch::GPU_NVIDIA, D>>(
                        stream, fk::FlashAttentionMmaDetails{pt.bh, pt.seq, pt.seq, pt.causal}, qr, kr, vr, stages, products, softmax, output);
                }, in16.ref[0], in16.ref[1], in16.ref[2], "both products in fp16 (fp16 x fp16 -> fp32; MmaM16N8K16F16), on E16's bf16 inputs rounded to fp16, fp16 output; softmax in fp32; tiles: the library's choice", in16.o);
        }

        // ORDER: the first row moves on by one place from one configuration to the next and with E16_ROTATE
        if (!peaked) { std::rotate(variants.begin(), variants.begin() + (configIndex()++ + rotateOffset()) % static_cast<int>(variants.size()), variants.end()); }
        const bool profile = envString("E16_PROFILE", "0") == "1";   // one call per row and no timing: for Nsight Compute
        int position = 0;
        for (const V& variant : variants) {
            if (!variantWanted(variant.name)) { continue; }
            if (variant.name == FP16_ROW && ("," + envString("E16_VARIANTS", "") + ",").find("," + variant.name + ",") == std::string::npos) { continue; }   // only by its complete name
            ++position;
            FKLB_CUDA_CHECK(cudaMemsetAsync(o, 0, n * sizeof(__nv_bfloat16), stream.getCUDAStream()));
            if (variant.o16 != nullptr) { FKLB_CUDA_CHECK(cudaMemsetAsync(in16.o, 0, n * sizeof(__half), stream.getCUDAStream())); }
            variant.once();
            FKLB_CUDA_CHECK(cudaGetLastError());
            FKLB_CUDA_CHECK(cudaStreamSynchronize(stream.getCUDAStream()));
            double maxErr = 0.0, meanErr = 0.0;
            if (variant.o16 != nullptr) { errorAgainst(pt, variant.o16, variant.qRefP, variant.kRefP, variant.vRefP, maxErr, meanErr, 1.f, 0.f); }
            else { errorAgainst(pt, o, variant.qRefP, variant.kRefP, variant.vRefP, maxErr, meanErr, 1.f, 0.f); }
            if (peaked || profile) {
                writeRow(csv, gpu, pt, variant.name, position, 0, Timing{}, maxErr, meanErr, KernelFacts{}, variant.schedule, 0, 0, 0, "",
                         peaked ? peakedNote(o) : std::string("profile run: one call, not timed"));
                continue;
            }
            const KernelFacts facts = captureFacts(stream.getCUDAStream(), variant.once);
            const Timing t = variant.timed();
            writeRow(csv, gpu, pt, variant.name, position, iters, t, maxErr, meanErr, facts, variant.schedule, 0, 0, 0, "", "");
        }
        FKLB_CUDA_CHECK(cudaStreamSynchronize(stream.getCUDAStream()));
        for (void* p : {static_cast<void*>(q8), static_cast<void*>(k8), static_cast<void*>(v8), static_cast<void*>(q), static_cast<void*>(k), static_cast<void*>(v), static_cast<void*>(o),
                        static_cast<void*>(qRef), static_cast<void*>(kRef), static_cast<void*>(vRef)}) {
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
    fklb::CsvWriter csv("e16_fp8.csv", "E16 with FP8 inputs, FKL: both products on FP8 tensor cores (fkl_fp8), next to the plain bf16 row (fkl_bf16) and the same in fp16 (fkl_fp16)", E16_LIBRARY_COLUMNS,
                        std::string(E16_FP8_COMMON_NOTES) + "; fkl_bf16 = E16's plain row (mma_raw) on E16's bf16 inputs, its error against their fp32 attention; fkl_fp16 = the same attention with both products in fp16 on these inputs rounded to fp16, fp16 output, its error against the fp32 attention of the fp16 values; fkl_fp8in_fp16 = the call of fkl_fp8 on a GPU without an FP8 product outside tensor memory (compute capability 9.0 to 11.x): e4m3 inputs, both "
                        "products computed in fp16; ORDER: the first row moves on by one place from one "
                        "configuration to the next and with E16_ROTATE; the columns block_q, block_kv, num_warps and split_kv are not used (0, empty): the tiles are in the grid and the kernel name" + inputNotes);
    for (const int d : dims) {
        if (d == 64) { runDim<64>(csv, seqs, causals, tokens, minBh, fixedBh, prop.name); }
        else if (d == 128) { runDim<128>(csv, seqs, causals, tokens, minBh, fixedBh, prop.name); }
        else { throw std::runtime_error("head dimension " + std::to_string(d) + " is not compiled"); }
    }
    return 0;
}
