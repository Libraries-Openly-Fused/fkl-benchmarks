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

// E16 with CUTLASS's attention for GPUs with tensor memory (sm_100, sm_103: B200, B300): example 77 (examples/77_blackwell_fmha), the fused multi-head attention forward kernel.
//   cutlass77_fp8    both products in fp8 (tensor memory MMA on e4m3); the inputs, scales and the check input of e16_fp8_common.h; the three scales are arguments of the kernel
//   cutlass77_bf16   both products in bf16, on E16's bf16 inputs
//   cutlass77_epilogue      cutlass77_bf16, then affineBf16x8 (o = o * a + b in place); cutlass77_fp8dequant   dequantKVe4m3x16 (K and V stored in e4m3 with one scale per token -> bf16),
//                then cutlass77_bf16: the two compositions of e16_cutlass.cu, with the same separate kernels (e16_cutlass_steps.h). Only when E16_VARIANTS names them
//   *_persistent   each of these four rows with the example's other tile scheduler; only when E16_VARIANTS names them
// The kernel is used as the example's driver uses it (77_blackwell_fmha.cu): the same main loop, epilogue, kernel and device classes, its tiles (256 x 128) and its default scheduler (individual).
// The types are template arguments that the driver sets: the input is e4m3 or bf16, and the output is bf16 as in every other row of E16 (the driver writes fp16). No line of the example changes.
// The example's kernel does not write the log-sum-exp, so no buffer is passed for it. This file is compiled with the example's own flag --use_fast_math; the fp32 reference is in
// e16_cutlass77_reference.cu, without the flag, as in every E16 program. No FKL object. Environment: E16's variables and E16_FP8_INPUT_DIR.
#include <common/main.h>

#include "e16_fp8_common.h"

#include "cute/tensor.hpp"
#include "cutlass/cutlass.h"
#include "cutlass/kernel_hardware_info.h"
#include "cutlass/version.h"
#include "collective/fmha_fusion.hpp"
#include "collective/sm100_fmha_fwd_epilogue_tma_warpspecialized.hpp"
#include "collective/sm100_fmha_fwd_mainloop_tma_warpspecialized.hpp"
#include "device/fmha.hpp"
#include "kernel/fmha_tile_scheduler.hpp"
#include "kernel/sm100_fmha_fwd_kernel_tma_warpspecialized.hpp"

#include <algorithm>
#include <functional>
#include <type_traits>
#include <vector>

// e16_cutlass77_reference.cu
void e16GatherHeads(const __nv_bfloat16* x, float* out, int d, int seq, int bh);
void e16GatherHeadsE4m3(const int8_t* x, const float* scales, float* out, int d, int seq, int bh);
void e16ErrorAgainst(const __nv_bfloat16* o, const float* const (&ref)[3], int d, int seq, int bh, bool causal, double& maxErr, double& meanErr, float affA, float affB);
void e16LaunchAffine(__nv_bfloat16* o, size_t n8, float a, float b, cudaStream_t stream);
void e16LaunchDequant(int d, const int8_t* kq, const float* ks, const int8_t* vq, const float* vs, __nv_bfloat16* ko, __nv_bfloat16* vo, long tokens, cudaStream_t stream);

namespace {

#define E16_CUTLASS_CHECK(what, ...)                                                                                                                                                       \
    do {                                                                                                                                                                                   \
        const cutlass::Status e16Status = (__VA_ARGS__);                                                                                                                                   \
        if (e16Status != cutlass::Status::kSuccess) {                                                                                                                                      \
            throw std::runtime_error(std::string(what) + ": " + cutlass::cutlassGetStatusString(e16Status) + "; last CUDA error: " + cudaGetErrorString(cudaGetLastError()));               \
        }                                                                                                                                                                                  \
    } while (0)

// the example's operation for one head dimension, input type, mask and scheduler (FwdRunner of its driver, without the variable-length part)
template <int D, typename Element, class Mask, bool PERSISTENT>
struct Fmha {
    using ProblemShape = cute::tuple<int, int, int, cute::tuple<cute::tuple<int, int>, int>>;                                   // Q, K, D, ((H_R, H_K), B)
    using StrideQ = cute::tuple<int, cute::_1, cute::tuple<cute::tuple<int, int>, int>>;                                        // Q, D, ((H_R, H_K), B)
    using StrideKV = cute::tuple<int, cute::_1, cute::tuple<cute::tuple<cute::_0, int>, int>>;                                  // K, D, ((H_R, H_K), B)
    using StrideLSE = cute::tuple<cute::_1, cute::tuple<cute::tuple<int, int>, int>>;                                           // Q, ((H_R, H_K), B)
    using Scheduler = std::conditional_t<PERSISTENT, cutlass::fmha::kernel::PersistentTileScheduler, cutlass::fmha::kernel::IndividualTileScheduler>;
    using Mainloop = cutlass::fmha::collective::Sm100FmhaFwdMainloopTmaWarpspecialized<Element, float, float, cute::Shape<cute::_256, cute::_128, cute::Int<D>>, StrideQ, StrideKV, StrideKV, Mask>;
    using Epilogue = cutlass::fmha::collective::Sm100FmhaFwdEpilogueTmaWarpspecialized<cutlass::bfloat16_t, float, typename Mainloop::TileShapePV, StrideQ, StrideLSE>;
    using Kernel = cutlass::fmha::kernel::Sm100FmhaFwdKernelTmaWarpspecialized<ProblemShape, Mainloop, Epilogue, Scheduler>;
    using Operation = cutlass::fmha::device::FMHA<Kernel>;
};

struct Buffers {
    void *q, *k, *v;
    cutlass::bfloat16_t* o;
    float sq, sk, sv;
};

// the separate step of a composition: nothing, the affine step after the attention, or the dequantisation of K and V before it (into the buffers k and v of the row)
enum class Step { NONE, EPILOGUE, FP8_DEQUANT };
struct StepBuffers {
    int8_t *kf8{nullptr}, *vf8{nullptr};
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

    // one row: the example's kernel for these types, its arguments built for every call (prepare) and launched by the static run of its device class (launch)
    template <typename Element, class Mask, bool PERSISTENT>
    void row(const std::string& name, const Point& pt, const Buffers& b, const float* const (&ref)[3], const int position, const bool peaked, const Step step = Step::NONE, const StepBuffers& steps = {}) {
        using F = Fmha<D, Element, Mask, PERSISTENT>;
        using Operation = typename F::Operation;
        const typename F::ProblemShape problem = cute::make_tuple(pt.seq, pt.seq, D, cute::make_tuple(cute::make_tuple(1, 1), pt.bh));
        const typename F::StrideQ strideQ = cute::make_stride(D, cute::_1{}, cute::make_stride(cute::make_stride(D, D), D * pt.seq));
        const typename F::StrideKV strideKV = cute::make_stride(D, cute::_1{}, cute::make_stride(cute::make_stride(cute::_0{}, D), D * pt.seq));
        const typename F::StrideLSE strideLSE = cute::make_stride(cute::_1{}, cute::make_stride(cute::make_stride(pt.seq, pt.seq), pt.seq));
        cutlass::KernelHardwareInfo hw;
        hw.device_id = 0;
        hw.sm_count = cutlass::KernelHardwareInfo::query_device_multiprocessor_count(0);
        const auto arguments = [&] {
            // {problem, {{Q, K, V with their strides}, scale of the softmax (0: 1/sqrt(D)), the scales of Q, K and V, 1 / the scale of O}, {O, LSE with their strides}, the GPU}
            return typename Operation::Arguments{problem,
                                                 {{static_cast<const Element*>(b.q), strideQ, static_cast<const Element*>(b.k), strideKV, static_cast<const Element*>(b.v), strideKV}, 0.f, b.sq, b.sk, b.sv, 1.f},
                                                 {b.o, strideQ, nullptr, strideLSE},
                                                 hw};
        };
        const typename Operation::Arguments first = arguments();
        const size_t workspaceBytes = Operation::get_workspace_size(first);
        void* workspace = nullptr;
        if (workspaceBytes > 0) { FKLB_CUDA_CHECK(cudaMalloc(&workspace, workspaceBytes)); }
        Operation op;
        E16_CUTLASS_CHECK(name + ": can_implement", Operation::can_implement(first));
        E16_CUTLASS_CHECK(name + ": initialize", op.initialize(first, workspace, stream));
        const auto prepare = [&] { return F::Kernel::to_underlying_arguments(arguments(), workspace); };
        __nv_bfloat16* const o = reinterpret_cast<__nv_bfloat16*>(b.o);
        const long tokens = static_cast<long>(pt.bh) * pt.seq;
        const auto launch = [&](typename F::Kernel::Params p) {
            if (step == Step::FP8_DEQUANT) { e16LaunchDequant(D, steps.kf8, steps.ks, steps.vf8, steps.vs, static_cast<__nv_bfloat16*>(b.k), static_cast<__nv_bfloat16*>(b.v), tokens, stream); }
            E16_CUTLASS_CHECK(name + ": run", Operation::run(p, stream));
            if (step == Step::EPILOGUE) { e16LaunchAffine(o, static_cast<size_t>(tokens) * D / 8, epiA, epiB, stream); }
        };
        std::ostringstream text;
        text << (step == Step::FP8_DEQUANT ? "K and V from e4m3 to bf16 in a separate kernel (dequantKVe4m3x16); then " : "")
             << (std::is_same_v<Element, cutlass::float_e4m3_t> ? "both products in fp8" : "both products in bf16") << "; CUTLASS " << CUTLASS_MAJOR << "." << CUTLASS_MINOR << "." << CUTLASS_PATCH
             << " example 77; tiles 256 x 128; " << (PERSISTENT ? "persistent" : "individual") << " tile scheduler; output bf16; shared storage " << F::Kernel::SharedStorageSize << " B; workspace "
             << workspaceBytes << " B" << (step == Step::EPILOGUE ? "; then a separate kernel for o * a + b (affineBf16x8)" : "");
        FKLB_CUDA_CHECK(cudaMemsetAsync(o, 0, static_cast<size_t>(pt.bh) * pt.seq * D * sizeof(__nv_bfloat16), stream));
        launch(prepare());
        FKLB_CUDA_CHECK(cudaGetLastError());
        FKLB_CUDA_CHECK(cudaStreamSynchronize(stream));
        double maxErr = 0.0, meanErr = 0.0;
        e16ErrorAgainst(o, ref, D, pt.seq, pt.bh, pt.causal, maxErr, meanErr, step == Step::EPILOGUE ? epiA : 1.f, step == Step::EPILOGUE ? epiB : 0.f);
        const bool profile = envString("E16_PROFILE", "0") == "1";   // one call per row and no timing: for Nsight Compute
        if (peaked || profile) {
            writeRow(csv, repetitions, gpu, pt, name, position, 0, Timing{}, maxErr, meanErr, KernelFacts{}, text.str(), 256, 128, 0, "false", peaked ? peakedNote(o) : std::string("profile run: one call, not timed"));
        } else {
            const KernelFacts facts = captureFacts(stream, [&] { launch(prepare()); });
            if (fklb::gpuTime.used()) { FKLB_CUDA_CHECK(cudaMemsetAsync(o, 0, static_cast<size_t>(pt.bh) * pt.seq * D * sizeof(__nv_bfloat16), stream)); }
            const Timing t = timeCall(stream, prepare, launch, warmup, iters, blockMs, warmupMs);
            if (fklb::gpuTime.used()) {   // the output of the last traced call: a kernel could be wrong only under CUPTI
                double maxTraced = 0.0, meanTraced = 0.0;
                e16ErrorAgainst(o, ref, D, pt.seq, pt.bh, pt.causal, maxTraced, meanTraced, step == Step::EPILOGUE ? epiA : 1.f, step == Step::EPILOGUE ? epiB : 0.f);
                maxErr = fklb::maxKeepNaN(maxErr, maxTraced);
                meanErr = fklb::maxKeepNaN(meanErr, meanTraced);
            }
            writeRow(csv, repetitions, gpu, pt, name, position, iters, t, maxErr, meanErr, facts, text.str(), 256, 128, 0, "false", "");
        }
        if (workspace) { FKLB_CUDA_CHECK(cudaFree(workspace)); }
    }

    // is this row to run? The rows on request only by their complete name in E16_VARIANTS
    static bool wanted(const std::string& name, const bool onRequest) {
        return onRequest ? ("," + envString("E16_VARIANTS", "") + ",").find("," + name + ",") != std::string::npos : variantWanted(name);
    }

    template <class Mask>
    void rows(const Point& pt, const Buffers& b8, const Buffers& b16, const Buffers& bDequant, const StepBuffers& steps, const float* const (&ref8)[3], const float* const (&ref16)[3],
              const float* const (&refDequant)[3], const bool peaked) {
        using E4m3 = cutlass::float_e4m3_t;
        using Bf16 = cutlass::bfloat16_t;
        if (peaked) {
            if (wanted("cutlass77_fp8", false)) { row<E4m3, Mask, false>("cutlass77_fp8", pt, b8, ref8, 1, true); }
            if (wanted("cutlass77_fp8_persistent", true)) { row<E4m3, Mask, true>("cutlass77_fp8_persistent", pt, b8, ref8, 2, true); }
            return;
        }
        // the groups that this run has: fp8, bf16 and the two compositions, each with the example's own scheduler and the other one
        std::vector<std::vector<std::function<void(int)>>> groups(4);
        if (wanted("cutlass77_fp8", false)) { groups[0].push_back([&](const int p) { row<E4m3, Mask, false>("cutlass77_fp8", pt, b8, ref8, p, false); }); }
        if (wanted("cutlass77_fp8_persistent", true)) { groups[0].push_back([&](const int p) { row<E4m3, Mask, true>("cutlass77_fp8_persistent", pt, b8, ref8, p, false); }); }
        if (wanted("cutlass77_bf16", false)) { groups[1].push_back([&](const int p) { row<Bf16, Mask, false>("cutlass77_bf16", pt, b16, ref16, p, false); }); }
        if (wanted("cutlass77_bf16_persistent", true)) { groups[1].push_back([&](const int p) { row<Bf16, Mask, true>("cutlass77_bf16_persistent", pt, b16, ref16, p, false); }); }
        if (wanted("cutlass77_epilogue", true)) { groups[2].push_back([&](const int p) { row<Bf16, Mask, false>("cutlass77_epilogue", pt, b16, ref16, p, false, Step::EPILOGUE); }); }
        if (wanted("cutlass77_epilogue_persistent", true)) { groups[2].push_back([&](const int p) { row<Bf16, Mask, true>("cutlass77_epilogue_persistent", pt, b16, ref16, p, false, Step::EPILOGUE); }); }
        if (wanted("cutlass77_fp8dequant", true)) { groups[3].push_back([&](const int p) { row<Bf16, Mask, false>("cutlass77_fp8dequant", pt, bDequant, refDequant, p, false, Step::FP8_DEQUANT, steps); }); }
        if (wanted("cutlass77_fp8dequant_persistent", true)) {
            groups[3].push_back([&](const int p) { row<Bf16, Mask, true>("cutlass77_fp8dequant_persistent", pt, bDequant, refDequant, p, false, Step::FP8_DEQUANT, steps); });
        }
        groups.erase(std::remove_if(groups.begin(), groups.end(), [](const auto& g) { return g.empty(); }), groups.end());
        if (groups.empty()) { return; }
        // ORDER: the groups are rotated by (configuration index + E16_ROTATE) mod (number of groups), and the two schedulers change places when that sum is odd
        const int turn = configIndex()++ + rotateOffset();
        int position = 0;
        for (size_t g = 0; g < groups.size(); ++g) {
            auto& group = groups[(g + turn) % groups.size()];
            if (turn % 2 == 1) { std::reverse(group.begin(), group.end()); }
            for (const auto& one : group) { one(++position); }
        }
    }

    // one configuration; peaked: the check input (fp8 only, not timed)
    void run(const Point& pt, const bool peaked = false) {
        const size_t n = static_cast<size_t>(pt.bh) * pt.seq * D, perHead = static_cast<size_t>(pt.seq) * D;
        Inputs in;
        if (!peaked) { in = readInputs(D, pt.seq, pt.bh, inputDir() + "/" + inputName(D, pt.seq, pt.bh)); }
        const Fp8Inputs in8 = peaked ? peakedInputs() : fp8Inputs(pt, in);
        const Fp8References ref8(pt, in8);
        cutlass::bfloat16_t* o = nullptr;
        FKLB_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&o), n * sizeof(cutlass::bfloat16_t)));
        const Buffers b8{uploaded(in8.x[0]), uploaded(in8.x[1]), uploaded(in8.x[2]), o, in8.scales[0], in8.scales[1], in8.scales[2]};
        Buffers b16{nullptr, nullptr, nullptr, o, 1.f, 1.f, 1.f};
        float* ref16[3]{nullptr, nullptr, nullptr};
        if (!peaked) {
            __nv_bfloat16* const x[3]{uploaded(in.q), uploaded(in.k), uploaded(in.v)};
            for (int t = 0; t < 3; ++t) {
                FKLB_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&ref16[t]), 2 * perHead * sizeof(float)));
                e16GatherHeads(x[t], ref16[t], D, pt.seq, pt.bh);
            }
            b16.q = x[0]; b16.k = x[1]; b16.v = x[2];
        }
        // for cutlass77_fp8dequant: K and V in e4m3 with their scales, the bf16 buffers that the separate kernel writes, and the fp32 reference of the dequantised K and V
        Buffers bDequant{b16.q, nullptr, nullptr, o, 1.f, 1.f, 1.f};
        StepBuffers steps;
        float *refK{nullptr}, *refV{nullptr};
        if (!peaked && (wanted("cutlass77_fp8dequant", true) || wanted("cutlass77_fp8dequant_persistent", true))) {
            steps.kf8 = uploaded(in.kf8); steps.vf8 = uploaded(in.vf8); steps.ks = uploaded(in.kf8s); steps.vs = uploaded(in.vf8s);
            for (void** p : {&bDequant.k, &bDequant.v}) { FKLB_CUDA_CHECK(cudaMalloc(p, n * sizeof(cutlass::bfloat16_t))); }
            for (float** p : {&refK, &refV}) { FKLB_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(p), 2 * perHead * sizeof(float))); }
            e16GatherHeadsE4m3(steps.kf8, steps.ks, refK, D, pt.seq, pt.bh);
            e16GatherHeadsE4m3(steps.vf8, steps.vs, refV, D, pt.seq, pt.bh);
        }
        const float* const r8[3]{ref8.x[0], ref8.x[1], ref8.x[2]};
        const float* const r16[3]{ref16[0], ref16[1], ref16[2]};
        const float* const rDequant[3]{ref16[0], refK, refV};
        if (pt.causal) { rows<cutlass::fmha::collective::CausalMask<true>>(pt, b8, b16, bDequant, steps, r8, r16, rDequant, peaked); }
        else { rows<cutlass::fmha::collective::NoMask>(pt, b8, b16, bDequant, steps, r8, r16, rDequant, peaked); }
        for (void* p : {static_cast<void*>(steps.kf8), static_cast<void*>(steps.vf8), static_cast<void*>(steps.ks), static_cast<void*>(steps.vs), bDequant.k, bDequant.v, static_cast<void*>(refK),
                        static_cast<void*>(refV)}) {
            FKLB_CUDA_CHECK(cudaFree(p));
        }
        for (void* p : {b8.q, b8.k, b8.v, b16.q, b16.k, b16.v, static_cast<void*>(o), static_cast<void*>(ref16[0]), static_cast<void*>(ref16[1]), static_cast<void*>(ref16[2])}) {
            FKLB_CUDA_CHECK(cudaFree(p));
        }
    }
};

template <int D>
void runDim(fklb::CsvWriter& csv, fklb::AttentionRepetitions& repetitions, cudaStream_t stream, const std::vector<int>& seqs, const std::vector<int>& causals, const int tokens, const int minBh, const int fixedBh, const std::string& gpu) {
    Runner<D> runner{csv, repetitions, stream, std::atoi(envString("E16_WARMUP", "10").c_str()), std::atoi(envString("E16_ITERS", "15").c_str()), std::atof(envString("E16_BLOCK_MS", "20").c_str()),
                     std::atof(envString("E16_WARMUP_MS", "300").c_str()), gpu};
    if (D == PEAKED_D) { runner.run(Point{PEAKED_D, PEAKED_SEQ, PEAKED_BH, false}, true); }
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
    const std::string inputNotes = checkFp8InputFiles(dims, seqs, tokens, minBh, fixedBh);
    {
        fklb::AttentionRepetitions repetitions("e16_cutlass77");
        fklb::CsvWriter csv("e16_cutlass77.csv", fklb::gpuTime.title("E16 with CUTLASS's example 77 (attention for GPUs with tensor memory), in fp8 and in bf16"), E16_LIBRARY_COLUMNS,
                            std::string(E16_FP8_COMMON_NOTES) + "; cutlass77_fp8 = both products in fp8; cutlass77_bf16 = both products in bf16, on E16's bf16 inputs, its error against their fp32 attention; "
                            "the kernel, tiles (256 x 128) and default scheduler of the example; output bf16; compiled with the example's --use_fast_math, the reference and the separate kernels without it; "
                            "cutlass77_epilogue = cutlass77_bf16, then o * a + b in a separate kernel; cutlass77_fp8dequant = K and V from e4m3 with one scale per token to bf16 in a separate kernel, then "
                            "cutlass77_bf16, its error against the fp32 attention of the dequantised K and V; these two and all rows *_persistent (the example's other tile scheduler) only on request; ORDER: "
                            "the groups fp8, bf16, epilogue, fp8dequant (those of the run) are rotated by (configuration index + E16_ROTATE), and the two schedulers change places when that sum is odd; columns block_q, block_kv = the tiles, num_warps not used (0)" + inputNotes);
        for (const int d : dims) {
            if (d == 64) { runDim<64>(csv, repetitions, stream, seqs, causals, tokens, minBh, fixedBh, prop.name); }
            else if (d == 128) { runDim<128>(csv, repetitions, stream, seqs, causals, tokens, minBh, fixedBh, prop.name); }
            else { throw std::runtime_error("head dimension " + std::to_string(d) + " is not compiled"); }
        }
    }
    FKLB_CUDA_CHECK(cudaStreamDestroy(stream));
    return 0;
}
