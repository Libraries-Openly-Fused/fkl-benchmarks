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

// E16 with CUTLASS's attention for Hopper (sm_90a: H100, H200): example 88 (examples/88_hopper_fmha), the fused multi-head attention forward kernels, on E16's bf16 inputs. A row for each kernel that the
// example's driver runs for D = 64 and D = 128 (run_fwd_64 and run_fwd_128 of 88_hopper_fmha.cu), with the driver's tiles (queries x keys):
//   cutlass88_tma_bf16           KernelTma: one warp group, which loads and computes. Only D = 64, 64 x 128
//   cutlass88_cooperative_bf16   KernelTmaWarpSpecializedCooperative: one warp group loads, two compute, one tile per block. D = 64: 128 x 64; D = 128: 128 x 128
//   cutlass88_pingpong_bf16      KernelTmaWarpSpecializedPingpong: the same with the persistent tile scheduler (at most one block per SM takes tile after tile) and a warp of its own for Q. The same tiles
//   cutlass88_tma_epilogue_fused, cutlass88_cooperative_epilogue_fused, cutlass88_pingpong_epilogue_fused   the same three kernels with o = o * a + b inside, in fp32 before the conversion to bf16, a and
//                                b at run time: their epilogue is a template parameter, and these rows give them AffineEpilogue (e16_cutlass88_epilogue.h), CUTLASS's store with a tree of its visitors
//   cutlass88_tma_fp8dequant, cutlass88_cooperative_fp8dequant, cutlass88_pingpong_fp8dequant   K and V stored in e4m3 with one fp32 scale per token: dequantKVe4m3x16 (e16_cutlass_steps.h, the separate
//                                kernel of cutlass_fp8dequant) writes them in bf16, then the same three kernels. The main loops of the example have no place for it: wgmma reads K and V from the shared
//                                memory into which TMA has loaded them, and the only function of the caller in the loop, before_softmax, gets the scores
// The kernels are used as the driver uses them: the same builder, device class and default options. The types are template arguments that the driver sets: here input and output are bf16 (the driver has fp16).
// No line of the example changes. The example's own epilogue also writes the log-sum-exp, one fp32 per query, and has no option without it: the rows *_bf16 and *_fp8dequant have a buffer for it. AffineEpilogue
// does not write it, so the rows *_epilogue_fused do the work of FKL's row, and not more.
// This file is compiled with the example's own flag --use_fast_math; the fp32 reference and the separate kernel are in e16_cutlass77_reference.cu, without the flag, as in every E16 program. No FKL object.
// Environment: E16's variables (E16_INPUT_DIR, E16_VARIANTS, E16_DIMS, E16_SEQS, E16_CAUSAL, E16_TOKENS, E16_ITERS, E16_BLOCK_MS, E16_WARMUP, E16_WARMUP_MS, E16_ROTATE, E16_PROFILE, E16_GPU_TIME, E16_EPI_A, E16_EPI_B).
#include <common/main.h>

#include "e16_library_common.h"

#include "cute/tensor.hpp"
#include "cutlass/cutlass.h"
#include "cutlass/kernel_hardware_info.h"
#include "cutlass/version.h"
#include "collective/fmha_fusion.hpp"
#include "device/device_universal.hpp"
#include "kernel/fmha_kernel_builder.hpp"

#include "e16_cutlass88_epilogue.h"

#include <functional>
#include <vector>

// e16_cutlass77_reference.cu
void e16GatherHeads(const __nv_bfloat16* x, float* out, int d, int seq, int bh);
void e16GatherHeadsE4m3(const int8_t* x, const float* scales, float* out, int d, int seq, int bh);
void e16ErrorAgainst(const __nv_bfloat16* o, const float* const (&ref)[3], int d, int seq, int bh, bool causal, double& maxErr, double& meanErr, float affA, float affB);
void e16LaunchDequant(int d, const int8_t* kq, const float* ks, const int8_t* vq, const float* vs, __nv_bfloat16* ko, __nv_bfloat16* vo, long tokens, cudaStream_t stream);

namespace {

#define E16_CUTLASS_CHECK(what, ...)                                                                                                                                                       \
    do {                                                                                                                                                                                   \
        const cutlass::Status e16Status = (__VA_ARGS__);                                                                                                                                   \
        if (e16Status != cutlass::Status::kSuccess) {                                                                                                                                      \
            throw std::runtime_error(std::string(what) + ": " + cutlass::cutlassGetStatusString(e16Status) + "; last CUDA error: " + cudaGetErrorString(cudaGetLastError()));               \
        }                                                                                                                                                                                  \
    } while (0)

using Bf16 = cutlass::bfloat16_t;
using KernelTma = cutlass::gemm::KernelTma;
using KernelCooperative = cutlass::gemm::KernelTmaWarpSpecializedCooperative;
using KernelPingpong = cutlass::gemm::KernelTmaWarpSpecializedPingpong;

// what a row does besides the attention: nothing, the affine step in the kernel, or the conversion of K and V in a separate kernel before it
enum class Step { NONE, AFFINE_FUSED, FP8_DEQUANT };

// the kernel that the example's builder gives, or the same one with AffineEpilogue in the place of the example's epilogue
template <class Kernel, bool AFFINE>
struct WithEpilogue;
template <class Kernel>
struct WithEpilogue<Kernel, false> {
    using type = Kernel;
};
template <template <class, class, class...> class Kernel, class Mainloop, class Element, class Accumulator, class Tile, class... Others>
struct WithEpilogue<Kernel<Mainloop, cutlass::fmha::collective::FmhaFwdEpilogue<Element, Accumulator, Tile>, Others...>, true> {
    using type = Kernel<Mainloop, AffineEpilogue<Element, Accumulator, Tile>, Others...>;
};

// the example's operation for one tile, kernel and mask (FwdRunner of its driver)
template <class Tile, class Policy, class Mask, Step STEP>
struct Fmha {
    using ProblemShape = cute::tuple<int, int, int, int, int>;                  // B, H, Q, K, D
    using Stride = cute::tuple<int, cute::_1, cute::tuple<int, int>>;           // Q or K, D, (B, H)
    using StrideLSE = cute::tuple<cute::_1, cute::tuple<int, int>>;             // Q, (B, H)
    using ExampleKernel = typename cutlass::fmha::kernel::FmhaBuilder<Bf16, float, float, Tile, Stride, Stride, Stride, Mask, Policy>::Kernel;
    using Kernel = typename WithEpilogue<ExampleKernel, STEP == Step::AFFINE_FUSED>::type;
    using Operation = cutlass::device::Universal<Kernel>;
};

struct Buffers {
    __nv_bfloat16 *q, *k, *v, *o;
    float* lse;
};

// K and V in e4m3 with their scales. The separate kernel writes them into the buffers k and v of the row
struct Fp8Buffers {
    int8_t *k{nullptr}, *v{nullptr};
    float *ks{nullptr}, *vs{nullptr};
};

template <int D>
struct Runner {
    fklb::CsvWriter& csv;
    fklb::AttentionRepetitions& repetitions;
    cudaStream_t stream;
    const int warmup, iters;
    const double blockMs, warmupMs;
    std::string gpu;
    const float epiA = static_cast<float>(std::atof(envString("E16_EPI_A", "1.25").c_str())), epiB = static_cast<float>(std::atof(envString("E16_EPI_B", "0.5").c_str()));

    // one row: the example's kernel, its arguments built for every call (prepare) and launched by the static run of its device class (launch)
    template <int TILE_Q, int TILE_KV, class Policy, class Mask, Step STEP>
    void row(const std::string& name, const std::string& what, const Point& pt, const Buffers& b, const Fp8Buffers& b8, const float* const (&ref)[3], const int position) {
        using F = Fmha<cute::Shape<cute::Int<TILE_Q>, cute::Int<TILE_KV>, cute::Int<D>>, Policy, Mask, STEP>;
        using Operation = typename F::Operation;
        const typename F::ProblemShape problem{pt.bh, 1, pt.seq, pt.seq, D};
        // H = 1: its stride is never used, and has the value that cuTensorMapEncodeTiled describes for the dimension after B
        const typename F::Stride stride = cute::make_stride(D, cute::_1{}, cute::make_stride(D * pt.seq, D * pt.seq * pt.bh));
        const typename F::StrideLSE strideLSE = cute::make_stride(cute::_1{}, cute::make_stride(pt.seq, pt.seq * pt.bh));
        cutlass::KernelHardwareInfo hw;
        hw.device_id = 0;
        hw.sm_count = cutlass::KernelHardwareInfo::query_device_multiprocessor_count(0);
        const auto in = [](const __nv_bfloat16* p) { return reinterpret_cast<const Bf16*>(p); };
        const auto arguments = [&] {
            // {problem, {Q, K, V with their strides}, {O, LSE with their strides}, the GPU}, and for AffineEpilogue {O with its strides, a, b}; the scale of the softmax is 1/sqrt(D), computed by the example
            if constexpr (STEP == Step::AFFINE_FUSED) {
                return typename Operation::Arguments{problem, {in(b.q), stride, in(b.k), stride, in(b.v), stride}, {reinterpret_cast<Bf16*>(b.o), stride, epiA, epiB}, hw};
            } else {
                return typename Operation::Arguments{problem, {in(b.q), stride, in(b.k), stride, in(b.v), stride}, {reinterpret_cast<Bf16*>(b.o), stride, b.lse, strideLSE}, hw};
            }
        };
        const typename Operation::Arguments first = arguments();
        if (Operation::get_workspace_size(first) != 0) { throw std::runtime_error(name + ": the kernel needs a workspace, and this program has none"); }
        Operation op;
        E16_CUTLASS_CHECK(name + ": can_implement", Operation::can_implement(first));
        E16_CUTLASS_CHECK(name + ": initialize", op.initialize(first, nullptr, stream));
        const auto prepare = [&] { return F::Kernel::to_underlying_arguments(arguments(), nullptr); };
        const auto launch = [&](typename F::Kernel::Params p) {
            if constexpr (STEP == Step::FP8_DEQUANT) { e16LaunchDequant(D, b8.k, b8.ks, b8.v, b8.vs, b.k, b.v, static_cast<long>(pt.bh) * pt.seq, stream); }
            E16_CUTLASS_CHECK(name + ": run", Operation::run(p, stream));
        };
        const float affA = STEP == Step::AFFINE_FUSED ? epiA : 1.f, affB = STEP == Step::AFFINE_FUSED ? epiB : 0.f;   // for the reference
        const auto clearOutput = [&] { FKLB_CUDA_CHECK(cudaMemsetAsync(b.o, 0, static_cast<size_t>(pt.bh) * pt.seq * D * sizeof(__nv_bfloat16), stream)); };
        std::ostringstream text;
        text << (STEP == Step::FP8_DEQUANT ? "K and V from e4m3 to bf16 in a separate kernel (dequantKVe4m3x16); then " : "") << "both products in bf16; CUTLASS " << CUTLASS_MAJOR << "."
             << CUTLASS_MINOR << "." << CUTLASS_PATCH << " example 88; " << what << "; tiles " << TILE_Q << " x " << TILE_KV
             << (STEP == Step::AFFINE_FUSED ? "; o * a + b in the epilogue of the kernel (AffineEpilogue: CUTLASS's store with its visitors)" : "")
             << "; output bf16; " << (STEP == Step::AFFINE_FUSED ? "no log-sum-exp" : "writes the log-sum-exp too") << "; shared storage " << F::Kernel::SharedStorageSize << " B";
        const int warps = F::Kernel::MaxThreadsPerBlock / 32;
        clearOutput();
        launch(prepare());
        FKLB_CUDA_CHECK(cudaGetLastError());
        FKLB_CUDA_CHECK(cudaStreamSynchronize(stream));
        double maxErr = 0.0, meanErr = 0.0;
        e16ErrorAgainst(b.o, ref, D, pt.seq, pt.bh, pt.causal, maxErr, meanErr, affA, affB);
        if (envString("E16_PROFILE", "0") == "1") {   // one call per row and no timing: for Nsight Compute
            writeRow(csv, repetitions, gpu, pt, name, position, 0, Timing{}, maxErr, meanErr, KernelFacts{}, text.str(), TILE_Q, TILE_KV, warps, "false", "profile run: one call, not timed");
            return;
        }
        const KernelFacts facts = captureFacts(stream, [&] { launch(prepare()); });
        if (fklb::gpuTime.used()) { clearOutput(); }
        const Timing t = timeCall(stream, prepare, launch, warmup, iters, blockMs, warmupMs);
        if (fklb::gpuTime.used()) {   // the output of the last traced call: a kernel could be wrong only under CUPTI
            double maxTraced = 0.0, meanTraced = 0.0;
            e16ErrorAgainst(b.o, ref, D, pt.seq, pt.bh, pt.causal, maxTraced, meanTraced, affA, affB);
            maxErr = fklb::maxKeepNaN(maxErr, maxTraced);
            meanErr = fklb::maxKeepNaN(meanErr, meanTraced);
        }
        writeRow(csv, repetitions, gpu, pt, name, position, iters, t, maxErr, meanErr, facts, text.str(), TILE_Q, TILE_KV, warps, "false", "");
    }

    // the rows of one kernel: alone, with the affine step inside, and after the separate conversion of K and V
    template <int TILE_Q, int TILE_KV, class Policy, class Mask>
    void addRows(std::vector<std::function<void(int)>>& list, const std::string& kernel, const std::string& what, const Point& pt, const Buffers& b, const Buffers& bDequant, const Fp8Buffers& b8,
                 const float* const (&ref)[3], const float* const (&refDequant)[3]) {
        const std::string plain = kernel + "_bf16", fused = kernel + "_epilogue_fused", dequant = kernel + "_fp8dequant";
        if (variantWanted(plain)) { list.push_back([=](const int p) { row<TILE_Q, TILE_KV, Policy, Mask, Step::NONE>(plain, what, pt, b, b8, ref, p); }); }
        if (variantWanted(fused)) { list.push_back([=](const int p) { row<TILE_Q, TILE_KV, Policy, Mask, Step::AFFINE_FUSED>(fused, what, pt, b, b8, ref, p); }); }
        if (variantWanted(dequant)) { list.push_back([=](const int p) { row<TILE_Q, TILE_KV, Policy, Mask, Step::FP8_DEQUANT>(dequant, what, pt, bDequant, b8, refDequant, p); }); }
    }

    template <class Mask>
    void rows(const Point& pt, const Buffers& b, const Buffers& bDequant, const Fp8Buffers& b8, const float* const (&ref)[3], const float* const (&refDequant)[3]) {
        constexpr int TILE_KV = D == 64 ? 64 : 128;   // of the two kernels with a warp group for the loads
        std::vector<std::function<void(int)>> list;
        if constexpr (D == 64) { addRows<64, 128, KernelTma, Mask>(list, "cutlass88_tma", "KernelTma: one warp group loads and computes", pt, b, bDequant, b8, ref, refDequant); }
        addRows<128, TILE_KV, KernelCooperative, Mask>(list, "cutlass88_cooperative", "KernelTmaWarpSpecializedCooperative; individual tile scheduler", pt, b, bDequant, b8, ref, refDequant);
        addRows<128, TILE_KV, KernelPingpong, Mask>(list, "cutlass88_pingpong", "KernelTmaWarpSpecializedPingpong; persistent tile scheduler", pt, b, bDequant, b8, ref, refDequant);
        if (list.empty()) { return; }
        // ORDER: the rows are rotated by (configuration index + E16_ROTATE) mod (number of rows)
        const int turn = configIndex()++ + rotateOffset();
        for (size_t i = 0; i < list.size(); ++i) { list[(i + turn) % list.size()](static_cast<int>(i) + 1); }
    }

    // one configuration
    void run(const Point& pt) {
        const size_t n = static_cast<size_t>(pt.bh) * pt.seq * D, tokens = static_cast<size_t>(pt.bh) * pt.seq, perHead = static_cast<size_t>(pt.seq) * D;
        const Inputs in = readInputs(D, pt.seq, pt.bh, inputDir() + "/" + inputName(D, pt.seq, pt.bh));
        Buffers b{};
        for (__nv_bfloat16** p : {&b.q, &b.k, &b.v, &b.o}) { FKLB_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(p), n * sizeof(__nv_bfloat16))); }
        FKLB_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&b.lse), tokens * sizeof(float)));
        FKLB_CUDA_CHECK(cudaMemcpy(b.q, in.q.data(), n * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        FKLB_CUDA_CHECK(cudaMemcpy(b.k, in.k.data(), n * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        FKLB_CUDA_CHECK(cudaMemcpy(b.v, in.v.data(), n * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        float* gathered[3]{};
        const __nv_bfloat16* const inputs[3]{b.q, b.k, b.v};
        for (int t = 0; t < 3; ++t) {
            FKLB_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&gathered[t]), 2 * perHead * sizeof(float)));
            e16GatherHeads(inputs[t], gathered[t], D, pt.seq, pt.bh);
        }
        const float* const ref[3]{gathered[0], gathered[1], gathered[2]};
        // for the rows *_fp8dequant: K and V in e4m3 with their scales, the bf16 buffers that the separate kernel writes, and the fp32 reference of the converted K and V
        Buffers bDequant{b.q, nullptr, nullptr, b.o, b.lse};
        Fp8Buffers b8;
        float *refK{nullptr}, *refV{nullptr};
        if ((D == 64 && variantWanted("cutlass88_tma_fp8dequant")) || variantWanted("cutlass88_cooperative_fp8dequant") || variantWanted("cutlass88_pingpong_fp8dequant")) {
            for (int8_t** p : {&b8.k, &b8.v}) { FKLB_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(p), n)); }
            for (float** p : {&b8.ks, &b8.vs}) { FKLB_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(p), tokens * sizeof(float))); }
            FKLB_CUDA_CHECK(cudaMemcpy(b8.k, in.kf8.data(), n, cudaMemcpyHostToDevice));
            FKLB_CUDA_CHECK(cudaMemcpy(b8.v, in.vf8.data(), n, cudaMemcpyHostToDevice));
            FKLB_CUDA_CHECK(cudaMemcpy(b8.ks, in.kf8s.data(), tokens * sizeof(float), cudaMemcpyHostToDevice));
            FKLB_CUDA_CHECK(cudaMemcpy(b8.vs, in.vf8s.data(), tokens * sizeof(float), cudaMemcpyHostToDevice));
            for (__nv_bfloat16** p : {&bDequant.k, &bDequant.v}) { FKLB_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(p), n * sizeof(__nv_bfloat16))); }
            for (float** p : {&refK, &refV}) { FKLB_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(p), 2 * perHead * sizeof(float))); }
            e16GatherHeadsE4m3(b8.k, b8.ks, refK, D, pt.seq, pt.bh);
            e16GatherHeadsE4m3(b8.v, b8.vs, refV, D, pt.seq, pt.bh);
        }
        const float* const refDequant[3]{gathered[0], refK, refV};
        if (pt.causal) { rows<cutlass::fmha::collective::CausalFusion>(pt, b, bDequant, b8, ref, refDequant); } else { rows<cutlass::fmha::collective::DefaultFusion>(pt, b, bDequant, b8, ref, refDequant); }
        for (void* p : {static_cast<void*>(b.q), static_cast<void*>(b.k), static_cast<void*>(b.v), static_cast<void*>(b.o), static_cast<void*>(b.lse), static_cast<void*>(gathered[0]),
                        static_cast<void*>(gathered[1]), static_cast<void*>(gathered[2]), static_cast<void*>(b8.k), static_cast<void*>(b8.v), static_cast<void*>(b8.ks), static_cast<void*>(b8.vs),
                        static_cast<void*>(bDequant.k), static_cast<void*>(bDequant.v), static_cast<void*>(refK), static_cast<void*>(refV)}) {
            FKLB_CUDA_CHECK(cudaFree(p));
        }
    }
};

template <int D>
void runDim(fklb::CsvWriter& csv, fklb::AttentionRepetitions& repetitions, cudaStream_t stream, const std::vector<int>& seqs, const std::vector<int>& causals, const int tokens, const int minBh, const int fixedBh, const std::string& gpu) {
    Runner<D> runner{csv, repetitions, stream, std::atoi(envString("E16_WARMUP", "10").c_str()), std::atoi(envString("E16_ITERS", "15").c_str()), std::atof(envString("E16_BLOCK_MS", "20").c_str()),
                     std::atof(envString("E16_WARMUP_MS", "300").c_str()), gpu};
    for (const int seq : seqs) {
        for (const int causal : causals) { runner.run(Point{D, seq, fixedBh > 0 ? fixedBh : std::max(minBh, tokens / seq), causal != 0}); }
    }
}
}  // namespace

int launch() {
    cudaDeviceProp prop;
    FKLB_CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    cudaStream_t stream;
    FKLB_CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    const std::vector<int> dims = envList("E16_DIMS", "64,128"), seqs = envList("E16_SEQS", "512,1024,2048,4096,8192"), causals = envList("E16_CAUSAL", "0,1");
    const int tokens = std::atoi(envString("E16_TOKENS", "262144").c_str()), minBh = std::atoi(envString("E16_MIN_BH", "4").c_str()), fixedBh = std::atoi(envString("E16_BH", "0").c_str());
    const std::string inputNotes = checkInputFiles(dims, seqs, tokens, minBh, fixedBh);
    {
        fklb::AttentionRepetitions repetitions("e16_cutlass88");
        fklb::CsvWriter csv("e16_cutlass88.csv", fklb::gpuTime.title("E16 with CUTLASS's example 88 (attention for Hopper), in bf16"), E16_LIBRARY_COLUMNS,
                            std::string(E16_LIBRARY_COMMON_NOTES) + "; the rows are the kernels that the driver of the example runs for D = 64 (cutlass88_tma_bf16, cutlass88_cooperative_bf16, cutlass88_pingpong_bf16) and "
                            "for D = 128 (the last two), with its tiles and default options, in bf16 (the driver has fp16), batches = BH, heads = 1; all but cutlass88_*_epilogue_fused also write the log-sum-exp (one fp32 per query): the "
                            "example's epilogue has no option without it; cutlass88_*_epilogue_fused = the same kernels with o * " + envString("E16_EPI_A", "1.25") + " + " + envString("E16_EPI_B", "0.5") + " in their epilogue, in "
                            "fp32 before the conversion to bf16 (AffineEpilogue of this program: CUTLASS's store with a tree of its visitors, a and b at run time, and no log-sum-exp); cutlass88_*_fp8dequant = "
                            "dequantKVe4m3x16<D> (e4m3 x fp32 per-token scale -> bf16, K and V in one separate kernel, as in cutlass_fp8dequant), then the same kernels, the error against the fp32 attention of "
                            "the dequantised K and V; compiled with the example's --use_fast_math, the reference and the separate kernel without it; ORDER in this program: the rows of a D are rotated by "
                            "(configuration index + E16_ROTATE) mod their number; columns block_q, block_kv = the tile, num_warps = the warps of a block, 4 of which only load in the cooperative and the pingpong kernel" + inputNotes);
        for (const int d : dims) {
            if (d == 64) { runDim<64>(csv, repetitions, stream, seqs, causals, tokens, minBh, fixedBh, prop.name); }
            else if (d == 128) { runDim<128>(csv, repetitions, stream, seqs, causals, tokens, minBh, fixedBh, prop.name); }
            else { throw std::runtime_error("head dimension " + std::to_string(d) + " is not compiled"); }
        }
    }
    FKLB_CUDA_CHECK(cudaStreamDestroy(stream));
    return 0;
}
