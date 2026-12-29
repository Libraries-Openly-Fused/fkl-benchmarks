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

// E16 on tensor memory, FKL's rows with the affine step o * a + b after the attention: mma_epilogue_fused and mma_epilogue_separate of e16_attention.cu with fk::FlashAttentionTmemDPP, whose products
// run on the tensor cores of sm_100a, sm_103a and sm_110a (tcgen05). The attention is the one of the rows fkl_tmem_bf16* of e16_tmem.cu: both products in bf16 (fk::MmaTmemBf16) on E16's bf16 inputs.
//   fkl_tmem_bf16_epilogue_fused      the affine step in the call of the attention: FINAL, the operation that divides a row by its sum, is a chain with a multiplication and an addition after it. One kernel
//   fkl_tmem_bf16_epilogue_separate   the attention of fkl_tmem_bf16, then a kernel that reads the bf16 output, applies o * a + b and writes it back (affineBf16, word for word the one of e16_attention.cu)
// The library chooses their tiles (fk::flashAttentionTmemTileKeys): 128 keys with D 64, 64 keys with D 128. The other rows have the name of a row of e16_tmem.cu and the same two endings:
//   fkl_tmem_bf16_kv64_*, fkl_tmem_bf16_kv128_*   tiles of 64 or of 128 keys: one of the two is the tile of fkl_tmem_bf16, and then it is the same kernel
//   fkl_tmem_bf16_scalar_*, fkl_tmem_bf16_scalar_kv64_*, fkl_tmem_bf16_scalar_kv128_*   the softmax operations, and the ones of the affine step, take one value at a time, not two neighbours
// Without E16_VARIANTS four rows run for each D: both endings, with the library's tile and with the other one. E16_VARIANTS is a list of complete names, and then these rows run for both D.
//
// The inputs, the reference (E16's fp32 attention * a + b), the timing, the columns and the environment variables are E16's (attention-libraries/e16_library_common.h), with E16_EPI_A (1.25) and
// E16_EPI_B (0.5), as in e16_attention.cu. The input files are the bf16 ones of E16_INPUT_DIR; there are no FP8 files and no check input here.
//
// The error has a floor: the output is close to b = 0.5, and there bf16 has steps of 1/256 (above 0.5) and 1/512 (below). Rounding alone costs a mean error of about 0.0007.
//
// E16_TMEM_STAND_IN (a CMake option, off) builds this program for a GPU without tensor memory, from sm_89 on: fk::FlashAttentionMmaDPP with its own tiles and the operations for one value take the place
// of the ones above in all rows. That tests the program (files, reference, timing, CSV), not the DPP; the CSV has another name and says so.
#include <common/main.h>

#include <attention-libraries/e16_library_common.h>

#include <fused_kernel/fused_kernel.h>
#include <fused_kernel/algorithms/attention/flash_attention_tmem.h>
#include <fused_kernel/algorithms/basic_ops/arithmetic.h>

#include <tuple>

#if defined(E16_TMEM_STAND_IN)
#define FlashAttentionTmemDPP FlashAttentionMmaDPP
#define MmaTmemBf16 MmaM16N8K16Bf16
#define E16_TMEM_NAME "e16_tmem_affine_stand_in"
#define E16_TMEM_WARNING "STAND-IN, no result of tensor memory: fk::FlashAttentionMmaDPP in the place of fk::FlashAttentionTmemDPP, with its own tiles and one value at a time; "
#else
#define E16_TMEM_NAME "e16_tmem_affine"
#define E16_TMEM_WARNING ""
#endif

namespace {

// the separate epilogue kernel: o = o * a + b, in place
__global__ void affineBf16(__nv_bfloat16* o, const size_t n, const float a, const float b) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) { o[i] = __float2bfloat16(__bfloat162float(o[i]) * a + b); }
}

// the names of E16_VARIANTS; without it, both endings with the library's tile and with the other one
std::vector<std::string> wantedRows(const int d) {
    const std::string other = fk::flashAttentionTmemTileKeys(16, d) == 64 ? "fkl_tmem_bf16_kv128" : "fkl_tmem_bf16_kv64";
    const std::string list = envString("E16_VARIANTS", "");
    std::stringstream names(list.empty() ? "fkl_tmem_bf16_epilogue_fused,fkl_tmem_bf16_epilogue_separate," + other + "_epilogue_fused," + other + "_epilogue_separate" : list);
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
    const float epiA, epiB;
    std::string gpu;

    Runner(fklb::CsvWriter& c, fklb::AttentionRepetitions& r, const int w, const int i, const double block, const double warmMs, const float a, const float b, std::string g)
        : csv(c), repetitions(r), warmup(w), iters(i), blockMs(block), warmupMs(warmMs), epiA(a), epiB(b), gpu(std::move(g)) {}

    void run(const Point& pt) {
        const size_t n = static_cast<size_t>(pt.bh) * pt.seq * D;
        const Inputs in = readInputs(D, pt.seq, pt.bh, inputDir() + "/" + inputName(D, pt.seq, pt.bh));
        __nv_bfloat16 *q = nullptr, *k = nullptr, *v = nullptr, *o = nullptr;
        for (__nv_bfloat16** p : {&q, &k, &v, &o}) { FKLB_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(p), n * sizeof(__nv_bfloat16))); }
        FKLB_CUDA_CHECK(cudaMemcpy(q, in.q.data(), n * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        FKLB_CUDA_CHECK(cudaMemcpy(k, in.k.data(), n * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        FKLB_CUDA_CHECK(cudaMemcpy(v, in.v.data(), n * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        // fp32 copies of the first and the last head, for the reference
        float *qRef = nullptr, *kRef = nullptr, *vRef = nullptr;
        const size_t perHead = static_cast<size_t>(pt.seq) * D;
        const int gathers = static_cast<int>((2 * perHead + 255) / 256);
        for (float** p : {&qRef, &kRef, &vRef}) { FKLB_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(p), 2 * perHead * sizeof(float))); }
        gatherHeadsF32<false><<<gathers, 256>>>(q, qRef, static_cast<long>(perHead), 0, pt.bh - 1, static_cast<long>(perHead));
        gatherHeadsF32<false><<<gathers, 256>>>(k, kRef, static_cast<long>(perHead), 0, pt.bh - 1, static_cast<long>(perHead));
        gatherHeadsF32<false><<<gathers, 256>>>(v, vRef, static_cast<long>(perHead), 0, pt.bh - 1, static_cast<long>(perHead));
        FKLB_CUDA_CHECK(cudaGetLastError());
        FKLB_CUDA_CHECK(cudaDeviceSynchronize());

        const float scale2 = rsqrtf(static_cast<float>(D)) * 1.4426950408889634f;   // 1/sqrt(D) times log2(e)
        const fk::FlashAttentionMmaDetails details{pt.bh, pt.seq, pt.seq, pt.causal};

        // The rows: each builds the argument set of one call (prepare: the operations it launches) and launches it (launch: the library call written out), as in e16_attention.cu
        struct V {
            std::string name;
            std::function<void()> once;
            std::function<Timing()> timed;
            std::string schedule;
        };
        std::vector<V> variants;
        const auto add = [&](const std::string& name, const auto& prepare, const auto& launch, const std::string& schedule) {
            variants.push_back({name, [=] { launch(prepare()); }, [=] { return timeCall(stream.getCUDAStream(), prepare, launch, warmup, iters, blockMs, warmupMs); }, E16_TMEM_WARNING + schedule});
        };
        // one value at a time: the attention alone, and with the affine step
        const auto prepareScalar =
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
        const auto prepareScalarFused =
            [&] { return std::make_tuple(fk::makeAttentionRead<__nv_bfloat16>(q, pt.bh, pt.seq, D), fk::makeAttentionRead<__nv_bfloat16>(k, pt.bh, pt.seq, D), fk::makeAttentionRead<__nv_bfloat16>(v, pt.bh, pt.seq, D),
                                         fk::make_tuple(fk::NoStage{}, fk::NoStage{}, fk::NoStage{}),
                                         fk::make_tuple(fk::MmaTmemBf16::build(), fk::MmaTmemBf16::build()),
                                         fk::make_tuple(fk::AttentionInit::build(), fk::KeepScore::build(), fk::MaskOutsideScore::build(), fk::FMax::build(),
                                                        fk::ScaledRowMax::build(scale2), fk::Exp2Difference::build(), fk::MaxChanged::build(),
                                                        fk::Exp2ScaledProbability::build(scale2), fk::Exp2ScaledEdgeProbability::build(scale2),
                                                        fk::Add<float, float, float, fk::UnaryType>::build(), fk::Mul<float, float, float, fk::UnaryType>::build(),
                                                        fk::PackBf16x2::build(), fk::InvSum::build(), fk::Mul<float, float, float, fk::UnaryType>::build().then(fk::Mul<float>::build(epiA)).then(fk::Add<float>::build(epiB))),
                                         fk::Float2ToBf16x2::build().then(fk::PerThreadWrite<fk::ND::_3D, uint>::build(fk::RawPtr<fk::ND::_3D, uint>{
                                             reinterpret_cast<uint*>(o), fk::PtrDims<fk::ND::_3D>(D / 2, pt.seq, pt.bh, 1, D * sizeof(__nv_bfloat16))}))); };
        const auto withTilesOfTheLibrary = [&](const auto& set) {
            const auto& [qr, kr, vr, stages, products, softmax, output] = set;
            fk::executeOperations<fk::FlashAttentionTmemDPP<fk::ParArch::GPU_NVIDIA, D>>(stream, details, qr, kr, vr, stages, products, softmax, output);
        };
        // the same call, and then the kernel of the affine step
        const auto withTilesOfTheLibraryThenAffine = [&](const auto& set) {
            const auto& [qr, kr, vr, stages, products, softmax, output] = set;
            fk::executeOperations<fk::FlashAttentionTmemDPP<fk::ParArch::GPU_NVIDIA, D>>(stream, details, qr, kr, vr, stages, products, softmax, output);
            affineBf16<<<(n + 255) / 256, 256, 0, stream.getCUDAStream()>>>(o, n, epiA, epiB);
        };
#if !defined(E16_TMEM_STAND_IN)
        // two neighbouring values at a time: the attention alone, and with the affine step
        const auto preparePairs =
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
        const auto preparePairsFused =
            [&] { return std::make_tuple(fk::makeAttentionRead<__nv_bfloat16>(q, pt.bh, pt.seq, D), fk::makeAttentionRead<__nv_bfloat16>(k, pt.bh, pt.seq, D), fk::makeAttentionRead<__nv_bfloat16>(v, pt.bh, pt.seq, D),
                                         fk::make_tuple(fk::NoStage{}, fk::NoStage{}, fk::NoStage{}),
                                         fk::make_tuple(fk::MmaTmemBf16::build(), fk::MmaTmemBf16::build()),
                                         fk::make_tuple(fk::AttentionInitPair::build(), fk::KeepScore::build(), fk::MaskOutsideScore::build(), fk::FMax::build(),
                                                        fk::ScaledRowMax::build(scale2), fk::Exp2Difference::build(), fk::MaxChanged::build(),
                                                        fk::Exp2ScaledProbabilityPair::build(scale2), fk::Exp2ScaledEdgeProbabilityPair::build(scale2),
                                                        fk::AddPair::build(), fk::MulPair::build(),
                                                        fk::PackBf16x2::build(), fk::InvSumPair::build(),
                                                        fk::MulPair::build().then(fk::Mul<float2>::build(make_float2(epiA, epiA))).then(fk::Add<float2>::build(make_float2(epiB, epiB)))),
                                         fk::Float2ToBf16x2::build().then(fk::PerThreadWrite<fk::ND::_3D, uint>::build(fk::RawPtr<fk::ND::_3D, uint>{
                                             reinterpret_cast<uint*>(o), fk::PtrDims<fk::ND::_3D>(D / 2, pt.seq, pt.bh, 1, D * sizeof(__nv_bfloat16))}))); };
        const auto withTilesOf64Keys = [&](const auto& set) {
            const auto& [qr, kr, vr, stages, products, softmax, output] = set;
            fk::executeOperations<fk::FlashAttentionTmemDPP<fk::ParArch::GPU_NVIDIA, D, void, void, void, void, void, void, void, 0, 64>>(stream, details, qr, kr, vr, stages, products, softmax, output);
        };
        const auto withTilesOf128Keys = [&](const auto& set) {
            const auto& [qr, kr, vr, stages, products, softmax, output] = set;
            fk::executeOperations<fk::FlashAttentionTmemDPP<fk::ParArch::GPU_NVIDIA, D, void, void, void, void, void, void, void, 0, 128>>(stream, details, qr, kr, vr, stages, products, softmax, output);
        };
        const auto withTilesOf64KeysThenAffine = [&](const auto& set) {
            const auto& [qr, kr, vr, stages, products, softmax, output] = set;
            fk::executeOperations<fk::FlashAttentionTmemDPP<fk::ParArch::GPU_NVIDIA, D, void, void, void, void, void, void, void, 0, 64>>(stream, details, qr, kr, vr, stages, products, softmax, output);
            affineBf16<<<(n + 255) / 256, 256, 0, stream.getCUDAStream()>>>(o, n, epiA, epiB);
        };
        const auto withTilesOf128KeysThenAffine = [&](const auto& set) {
            const auto& [qr, kr, vr, stages, products, softmax, output] = set;
            fk::executeOperations<fk::FlashAttentionTmemDPP<fk::ParArch::GPU_NVIDIA, D, void, void, void, void, void, void, void, 0, 128>>(stream, details, qr, kr, vr, stages, products, softmax, output);
            affineBf16<<<(n + 255) / 256, 256, 0, stream.getCUDAStream()>>>(o, n, epiA, epiB);
        };
#else   // all the names run the same two calls
        const auto& preparePairs = prepareScalar;
        const auto& preparePairsFused = prepareScalarFused;
        const auto& withTilesOf64Keys = withTilesOfTheLibrary;
        const auto& withTilesOf128Keys = withTilesOfTheLibrary;
        const auto& withTilesOf64KeysThenAffine = withTilesOfTheLibraryThenAffine;
        const auto& withTilesOf128KeysThenAffine = withTilesOfTheLibraryThenAffine;
#endif
        // the column schedule: the products, the values that the operations take at a time, the tiles, and where the affine step is
        const std::string products = "both products in bf16 (tcgen05; MmaTmemBf16), on E16's bf16 inputs; softmax in fp32";
        const std::string pairs = products + ", two values at a time", one = products + ", one value at a time";
        const std::string tile = "; tiles of " + std::to_string(fk::flashAttentionTmemTileKeys(16, D)) + " keys, the library's choice", tile64 = "; tiles of 64 keys", tile128 = "; tiles of 128 keys";
        const std::string fused = "; o * a + b in the attention kernel, in fp32 before the only rounding to bf16", separate = "; o * a + b in a second kernel (affineBf16), from the bf16 output of the attention";
        add("fkl_tmem_bf16_epilogue_fused", preparePairsFused, withTilesOfTheLibrary, pairs + tile + fused);
        add("fkl_tmem_bf16_epilogue_separate", preparePairs, withTilesOfTheLibraryThenAffine, pairs + tile + separate);
        add("fkl_tmem_bf16_kv64_epilogue_fused", preparePairsFused, withTilesOf64Keys, pairs + tile64 + fused);
        add("fkl_tmem_bf16_kv64_epilogue_separate", preparePairs, withTilesOf64KeysThenAffine, pairs + tile64 + separate);
        add("fkl_tmem_bf16_kv128_epilogue_fused", preparePairsFused, withTilesOf128Keys, pairs + tile128 + fused);
        add("fkl_tmem_bf16_kv128_epilogue_separate", preparePairs, withTilesOf128KeysThenAffine, pairs + tile128 + separate);
        add("fkl_tmem_bf16_scalar_epilogue_fused", prepareScalarFused, withTilesOfTheLibrary, one + tile + fused);
        add("fkl_tmem_bf16_scalar_epilogue_separate", prepareScalar, withTilesOfTheLibraryThenAffine, one + tile + separate);
        add("fkl_tmem_bf16_scalar_kv64_epilogue_fused", prepareScalarFused, withTilesOf64Keys, one + tile64 + fused);
        add("fkl_tmem_bf16_scalar_kv64_epilogue_separate", prepareScalar, withTilesOf64KeysThenAffine, one + tile64 + separate);
        add("fkl_tmem_bf16_scalar_kv128_epilogue_fused", prepareScalarFused, withTilesOf128Keys, one + tile128 + fused);
        add("fkl_tmem_bf16_scalar_kv128_epilogue_separate", prepareScalar, withTilesOf128KeysThenAffine, one + tile128 + separate);

        // the rows of this run
        const std::vector<std::string> wanted = wantedRows(D);
        for (const std::string& name : wanted) {
            if (std::none_of(variants.begin(), variants.end(), [&](const V& x) { return x.name == name; })) { throw std::runtime_error("E16_VARIANTS: this program has no row " + name); }
        }
        variants.erase(std::remove_if(variants.begin(), variants.end(), [&](const V& x) { return std::find(wanted.begin(), wanted.end(), x.name) == wanted.end(); }), variants.end());
        // ORDER: the rows are rotated by one place from one configuration to the next and with E16_ROTATE
        std::rotate(variants.begin(), variants.begin() + (configIndex()++ + rotateOffset()) % static_cast<int>(variants.size()), variants.end());
        const bool profile = envString("E16_PROFILE", "0") == "1";   // one call per row and no timing: for Nsight Compute
        int position = 0;
        for (const V& variant : variants) {
            ++position;
            FKLB_CUDA_CHECK(cudaMemsetAsync(o, 0, n * sizeof(__nv_bfloat16), stream.getCUDAStream()));
            variant.once();
            FKLB_CUDA_CHECK(cudaGetLastError());
            FKLB_CUDA_CHECK(cudaStreamSynchronize(stream.getCUDAStream()));
            double maxErr = 0.0, meanErr = 0.0;
            errorAgainst(pt, o, qRef, kRef, vRef, maxErr, meanErr, epiA, epiB);
            if (profile) {
                writeRow(csv, repetitions, gpu, pt, variant.name, position, 0, Timing{}, maxErr, meanErr, KernelFacts{}, variant.schedule, 0, 0, 0, "", "profile run: one call, not timed");
                continue;
            }
            const KernelFacts facts = captureFacts(stream.getCUDAStream(), variant.once);
            if (fklb::gpuTime.used()) { FKLB_CUDA_CHECK(cudaMemsetAsync(o, 0, n * sizeof(__nv_bfloat16), stream.getCUDAStream())); }
            const Timing t = variant.timed();
            if (fklb::gpuTime.used()) {   // the output of the last traced call: a kernel could be wrong only under CUPTI
                double maxTraced = 0.0, meanTraced = 0.0;
                errorAgainst(pt, o, qRef, kRef, vRef, maxTraced, meanTraced, epiA, epiB);
                maxErr = fklb::maxKeepNaN(maxErr, maxTraced);
                meanErr = fklb::maxKeepNaN(meanErr, meanTraced);
            }
            writeRow(csv, repetitions, gpu, pt, variant.name, position, iters, t, maxErr, meanErr, facts, variant.schedule, 0, 0, 0, "", "");
        }
        FKLB_CUDA_CHECK(cudaStreamSynchronize(stream.getCUDAStream()));
        for (void* p : {static_cast<void*>(q), static_cast<void*>(k), static_cast<void*>(v), static_cast<void*>(o), static_cast<void*>(qRef), static_cast<void*>(kRef), static_cast<void*>(vRef)}) {
            FKLB_CUDA_CHECK(cudaFree(p));
        }
    }
};

template <int D>
void runDim(fklb::CsvWriter& csv, fklb::AttentionRepetitions& repetitions, const std::vector<int>& seqs, const std::vector<int>& causals, const int tokens, const int minBh, const int fixedBh, const float a, const float b, const std::string& gpu) {
    Runner<D> runner(csv, repetitions, std::atoi(envString("E16_WARMUP", "10").c_str()), std::atoi(envString("E16_ITERS", "15").c_str()), std::atof(envString("E16_BLOCK_MS", "20").c_str()),
                     std::atof(envString("E16_WARMUP_MS", "300").c_str()), a, b, gpu);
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
    const std::string epiA = envString("E16_EPI_A", "1.25"), epiB = envString("E16_EPI_B", "0.5");
    const float a = static_cast<float>(std::atof(epiA.c_str())), b = static_cast<float>(std::atof(epiB.c_str()));
    const std::string inputNotes = checkInputFiles(dims, seqs, tokens, minBh, fixedBh);
    fklb::AttentionRepetitions repetitions(E16_TMEM_NAME);
    fklb::CsvWriter csv(E16_TMEM_NAME ".csv", fklb::gpuTime.title(E16_TMEM_WARNING "E16 on tensor memory, FKL: fk::FlashAttentionTmemDPP in bf16 with the affine step o * a + b in its kernel (_epilogue_fused) and in a kernel of its own (_epilogue_separate)"),
                        E16_LIBRARY_COLUMNS,
                        std::string(E16_TMEM_WARNING) + "o * " + epiA + " + " + epiB + "; bf16 Q, K, V (BH, S, D) contiguous, normal(0, 1), both products in bf16 with fp32 accumulation, softmax in fp32, bf16 output; "
                        "_epilogue_fused: the affine step is part of the last operation on a value, in fp32, before the only rounding to bf16; _epilogue_separate: the attention rounds to bf16, then the kernel affineBf16 "
                        "(the one of e16_attention.cu) applies the affine step and rounds again; the rest of a name is the row of e16_tmem with this attention; the operations take two neighbouring values at a "
                        "time, in the rows with _scalar one; rows without _kv: the library chooses the tiles (D 128: 64 keys, D 64: 128); rows with _kv64 and _kv128: tiles of 64 or 128 keys, one of them is the "
                        "kernel of the row without it; ORDER: the rows are rotated by one place from one configuration to the next and with E16_ROTATE; " + fklb::timeNotes() +
                        "; every call launches its own argument set, rebuilt before the events; prep_us_per_call = host time of building that set and releasing the one it "
                        "replaces, per call; t_start_ms and t_end_ms = wall clock of the blocks; TFLOP/s = "
                        "4 BH S^2 D (halved for causal) / time_ms_median, the attention's operations alone; error against E16's fp32 attention of the same inputs * a + b, for the first and the last head: "
                        "rounding values around 0.5 to bf16 alone costs a mean error of about 0.0007; kernels and kernel_facts from capturing one call into a CUDA graph; no L2 flush (as E16); the columns "
                        "block_q, block_kv, num_warps and split_kv are not used (0, empty): the tiles are in the column schedule" + inputNotes);
    for (const int d : dims) {
        if (d == 64) { runDim<64>(csv, repetitions, seqs, causals, tokens, minBh, fixedBh, a, b, prop.name); }
        else if (d == 128) { runDim<128>(csv, repetitions, seqs, causals, tokens, minBh, fixedBh, a, b, prop.name); }
        else { throw std::runtime_error("head dimension " + std::to_string(d) + " is not compiled"); }
    }
    return 0;
}
