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
// The kernels are used as the driver uses them: the same builder, device class and default options. The types are template arguments that the driver sets: here input and output are bf16 (the driver has fp16).
// No line of the example changes. Every kernel of the example also writes the log-sum-exp, one fp32 per query, and has no option without it: the rows have a buffer for it.
// This file is compiled with the example's own flag --use_fast_math; the fp32 reference is in e16_cutlass77_reference.cu, without the flag, as in every E16 program. No FKL object.
// Environment: E16's variables (E16_INPUT_DIR, E16_VARIANTS, E16_DIMS, E16_SEQS, E16_CAUSAL, E16_TOKENS, E16_ITERS, E16_BLOCK_MS, E16_WARMUP, E16_WARMUP_MS, E16_ROTATE, E16_PROFILE, E16_GPU_TIME).
#include <common/main.h>

#include "e16_library_common.h"

#include "cute/tensor.hpp"
#include "cutlass/cutlass.h"
#include "cutlass/kernel_hardware_info.h"
#include "cutlass/version.h"
#include "collective/fmha_fusion.hpp"
#include "device/device_universal.hpp"
#include "kernel/fmha_kernel_builder.hpp"

#include <functional>
#include <vector>

// e16_cutlass77_reference.cu
void e16GatherHeads(const __nv_bfloat16* x, float* out, int d, int seq, int bh);
void e16ErrorAgainst(const __nv_bfloat16* o, const float* const (&ref)[3], int d, int seq, int bh, bool causal, double& maxErr, double& meanErr, float affA, float affB);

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

// the example's operation for one tile, kernel and mask (FwdRunner of its driver)
template <class Tile, class Policy, class Mask>
struct Fmha {
    using ProblemShape = cute::tuple<int, int, int, int, int>;                  // B, H, Q, K, D
    using Stride = cute::tuple<int, cute::_1, cute::tuple<int, int>>;           // Q or K, D, (B, H)
    using StrideLSE = cute::tuple<cute::_1, cute::tuple<int, int>>;             // Q, (B, H)
    using Kernel = typename cutlass::fmha::kernel::FmhaBuilder<Bf16, float, float, Tile, Stride, Stride, Stride, Mask, Policy>::Kernel;
    using Operation = cutlass::device::Universal<Kernel>;
};

struct Buffers {
    __nv_bfloat16 *q, *k, *v, *o;
    float* lse;
};

template <int D>
struct Runner {
    fklb::CsvWriter& csv;
    fklb::AttentionRepetitions& repetitions;
    cudaStream_t stream;
    const int warmup, iters;
    const double blockMs, warmupMs;
    std::string gpu;

    // one row: the example's kernel, its arguments built for every call (prepare) and launched by the static run of its device class (launch)
    template <int TILE_Q, int TILE_KV, class Policy, class Mask>
    void row(const std::string& name, const std::string& what, const Point& pt, const Buffers& b, const float* const (&ref)[3], const int position) {
        using F = Fmha<cute::Shape<cute::Int<TILE_Q>, cute::Int<TILE_KV>, cute::Int<D>>, Policy, Mask>;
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
            // {problem, {Q, K, V with their strides}, {O, LSE with their strides}, the GPU}; the scale of the softmax is 1/sqrt(D), computed by the example
            return typename Operation::Arguments{problem, {in(b.q), stride, in(b.k), stride, in(b.v), stride}, {reinterpret_cast<Bf16*>(b.o), stride, b.lse, strideLSE}, hw};
        };
        const typename Operation::Arguments first = arguments();
        if (Operation::get_workspace_size(first) != 0) { throw std::runtime_error(name + ": the kernel needs a workspace, and this program has none"); }
        Operation op;
        E16_CUTLASS_CHECK(name + ": can_implement", Operation::can_implement(first));
        E16_CUTLASS_CHECK(name + ": initialize", op.initialize(first, nullptr, stream));
        const auto prepare = [&] { return F::Kernel::to_underlying_arguments(arguments(), nullptr); };
        const auto launch = [&](typename F::Kernel::Params p) { E16_CUTLASS_CHECK(name + ": run", Operation::run(p, stream)); };
        const auto clearOutput = [&] { FKLB_CUDA_CHECK(cudaMemsetAsync(b.o, 0, static_cast<size_t>(pt.bh) * pt.seq * D * sizeof(__nv_bfloat16), stream)); };
        std::ostringstream text;
        text << "both products in bf16; CUTLASS " << CUTLASS_MAJOR << "." << CUTLASS_MINOR << "." << CUTLASS_PATCH << " example 88; " << what << "; tiles " << TILE_Q << " x " << TILE_KV
             << "; output bf16; writes the log-sum-exp too; shared storage " << F::Kernel::SharedStorageSize << " B";
        const int warps = F::Kernel::MaxThreadsPerBlock / 32;
        clearOutput();
        launch(prepare());
        FKLB_CUDA_CHECK(cudaGetLastError());
        FKLB_CUDA_CHECK(cudaStreamSynchronize(stream));
        double maxErr = 0.0, meanErr = 0.0;
        e16ErrorAgainst(b.o, ref, D, pt.seq, pt.bh, pt.causal, maxErr, meanErr, 1.f, 0.f);
        if (envString("E16_PROFILE", "0") == "1") {   // one call per row and no timing: for Nsight Compute
            writeRow(csv, repetitions, gpu, pt, name, position, 0, Timing{}, maxErr, meanErr, KernelFacts{}, text.str(), TILE_Q, TILE_KV, warps, "false", "profile run: one call, not timed");
            return;
        }
        const KernelFacts facts = captureFacts(stream, [&] { launch(prepare()); });
        if (fklb::gpuTime.used()) { clearOutput(); }
        const Timing t = timeCall(stream, prepare, launch, warmup, iters, blockMs, warmupMs);
        if (fklb::gpuTime.used()) {   // the output of the last traced call: a kernel could be wrong only under CUPTI
            double maxTraced = 0.0, meanTraced = 0.0;
            e16ErrorAgainst(b.o, ref, D, pt.seq, pt.bh, pt.causal, maxTraced, meanTraced, 1.f, 0.f);
            maxErr = fklb::maxKeepNaN(maxErr, maxTraced);
            meanErr = fklb::maxKeepNaN(meanErr, meanTraced);
        }
        writeRow(csv, repetitions, gpu, pt, name, position, iters, t, maxErr, meanErr, facts, text.str(), TILE_Q, TILE_KV, warps, "false", "");
    }

    template <class Mask>
    void rows(const Point& pt, const Buffers& b, const float* const (&ref)[3]) {
        constexpr int TILE_KV = D == 64 ? 64 : 128;   // of the two kernels with a warp group for the loads
        std::vector<std::function<void(int)>> list;
        if constexpr (D == 64) {
            if (variantWanted("cutlass88_tma_bf16")) { list.push_back([&](const int p) { row<64, 128, KernelTma, Mask>("cutlass88_tma_bf16", "KernelTma: one warp group loads and computes", pt, b, ref, p); }); }
        }
        if (variantWanted("cutlass88_cooperative_bf16")) {
            list.push_back([&](const int p) { row<128, TILE_KV, KernelCooperative, Mask>("cutlass88_cooperative_bf16", "KernelTmaWarpSpecializedCooperative; individual tile scheduler", pt, b, ref, p); });
        }
        if (variantWanted("cutlass88_pingpong_bf16")) {
            list.push_back([&](const int p) { row<128, TILE_KV, KernelPingpong, Mask>("cutlass88_pingpong_bf16", "KernelTmaWarpSpecializedPingpong; persistent tile scheduler", pt, b, ref, p); });
        }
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
        if (pt.causal) { rows<cutlass::fmha::collective::CausalFusion>(pt, b, ref); } else { rows<cutlass::fmha::collective::DefaultFusion>(pt, b, ref); }
        for (void* p : {static_cast<void*>(b.q), static_cast<void*>(b.k), static_cast<void*>(b.v), static_cast<void*>(b.o), static_cast<void*>(b.lse), static_cast<void*>(gathered[0]),
                        static_cast<void*>(gathered[1]), static_cast<void*>(gathered[2])}) {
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
                            "for D = 128 (the last two), with its tiles and default options, in bf16 (the driver has fp16), batches = BH, heads = 1; all also write the log-sum-exp (one fp32 per query): the example has "
                            "no option without it; compiled with the example's --use_fast_math, the reference without it; ORDER in this program: the rows of a D are rotated by (configuration index + E16_ROTATE) mod "
                            "their number; columns block_q, block_kv = the tile, num_warps = the warps of a block, 4 of which only load in the cooperative and the pingpong kernel" + inputNotes);
        for (const int d : dims) {
            if (d == 64) { runDim<64>(csv, repetitions, stream, seqs, causals, tokens, minBh, fixedBh, prop.name); }
            else if (d == 128) { runDim<128>(csv, repetitions, stream, seqs, causals, tokens, minBh, fixedBh, prop.name); }
            else { throw std::runtime_error("head dimension " + std::to_string(d) + " is not compiled"); }
        }
    }
    FKLB_CUDA_CHECK(cudaStreamDestroy(stream));
    return 0;
}
