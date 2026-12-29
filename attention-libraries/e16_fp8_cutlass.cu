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

// E16 with FP8 inputs, CUTLASS's row. CUTLASS's forward attention kernel for this GPU (example 41, as in e16_cutlass.cu) takes no FP8 operands; its FP8 attention (example 77) is for sm_100 only.
// So this row CONVERTS: the inputs are in e4m3, and both products are computed in bf16.
//   cutlass_fp8in   dequantQKVe4m3x16<D>: e4m3 x fp32 scale -> bf16 for Q, K and V in one kernel (vectorised hand kernel, the one of e16_cutlass.cu with one scale per tensor), then the
//                   attention kernel on the bf16 buffers. FKL's row: fkl_fp8 (fkl-self/attention/e16_fp8.cu), which does not convert
// The inputs, the reference and the check input are described in e16_fp8_common.h; the attention kernel, its tiles and its launch are those of e16_cutlass.cu. Environment: E16's variables
// and E16_FP8_INPUT_DIR.
#include <common/main.h>

#include "e16_fp8_common.h"

#include "kernel_forward.h"
#include "cutlass/version.h"

#include <type_traits>

namespace {

// Q, K and V (z = 0, 1, 2) to bf16 buffers in one kernel: 16 e4m3 values per thread, one 16-byte load and two 16-byte stores; the e4m3 value to float, times the fp32 scale of its tensor,
// rounded once to bf16
__global__ void dequantQKVe4m3x16(const int8_t* q8, const int8_t* k8, const int8_t* v8, const float sq, const float sk, const float sv, __nv_bfloat16* q, __nv_bfloat16* k, __nv_bfloat16* v,
                                  const long n16) {
    const int8_t* x = blockIdx.z == 0 ? q8 : (blockIdx.z == 1 ? k8 : v8);
    const float scale = blockIdx.z == 0 ? sq : (blockIdx.z == 1 ? sk : sv);
    __nv_bfloat16* o = blockIdx.z == 0 ? q : (blockIdx.z == 1 ? k : v);
    const long i = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;   // the group of 16 values
    if (i >= n16) { return; }
    const uint4 in = reinterpret_cast<const uint4*>(x)[i];
    const unsigned char* bytes = reinterpret_cast<const unsigned char*>(&in);
    uint4 out[2];
    __nv_bfloat16* values = reinterpret_cast<__nv_bfloat16*>(out);
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        __nv_fp8_e4m3 f8;
        f8.__x = static_cast<__nv_fp8_storage_t>(bytes[j]);
        values[j] = __float2bfloat16(static_cast<float>(f8) * scale);
    }
    reinterpret_cast<uint4*>(o)[2 * i] = out[0];
    reinterpret_cast<uint4*>(o)[2 * i + 1] = out[1];
}

template <int D>
struct Runner {
    // example 41's forward kernel in bf16, with PyTorch's tile rule for sm_80 and newer (as e16_cutlass.cu)
    using AK = std::conditional_t<D <= 64, AttentionKernel<cutlass::bfloat16_t, cutlass::arch::Sm80, true, 64, 64, 64, false, false>,
                                  AttentionKernel<cutlass::bfloat16_t, cutlass::arch::Sm80, true, 32, 128, 128, false, false>>;

    fklb::CsvWriter& csv;
    fklb::AttentionRepetitions& repetitions;
    cudaStream_t stream;
    const int warmup, iters;
    const double blockMs, warmupMs;
    std::string gpu;

    // one configuration; peaked: the check input, not timed
    void run(const Point& pt, const bool peaked = false) {
        const size_t n = static_cast<size_t>(pt.bh) * pt.seq * D;
        const Fp8Inputs in8 = peaked ? peakedInputs() : fp8Inputs(pt, readInputs(D, pt.seq, pt.bh, inputDir() + "/" + inputName(D, pt.seq, pt.bh)));
        const Fp8References ref8(pt, in8);
        int8_t *const q8 = uploaded(in8.x[0]), *const k8 = uploaded(in8.x[1]), *const v8 = uploaded(in8.x[2]);
        const float sq = in8.scales[0], sk = in8.scales[1], sv = in8.scales[2];
        __nv_bfloat16 *q = nullptr, *k = nullptr, *v = nullptr, *o = nullptr;   // the converted inputs and the output
        for (__nv_bfloat16** p : {&q, &k, &v, &o}) { FKLB_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(p), n * sizeof(__nv_bfloat16))); }

        // as example 41 before its launches: the shared memory of the kernel (more than 48 KiB needs the attribute), then check_supported on the parameters of the calls
        const int smem = static_cast<int>(sizeof(typename AK::SharedStorage));
        if (smem > 0xc000) { FKLB_CUDA_CHECK(cudaFuncSetAttribute(attention_kernel_batched_impl<AK>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); }
        const auto prepare = [&] {
            typename AK::Params p;
            p.query_ptr = reinterpret_cast<cutlass::bfloat16_t*>(q);
            p.key_ptr = reinterpret_cast<cutlass::bfloat16_t*>(k);
            p.value_ptr = reinterpret_cast<cutlass::bfloat16_t*>(v);
            p.output_ptr = reinterpret_cast<cutlass::bfloat16_t*>(o);
            p.logsumexp_ptr = nullptr;
            p.output_accum_ptr = nullptr;
            p.scale = 1.f / std::sqrt(static_cast<float>(D));
            p.num_heads = 1;
            p.num_batches = pt.bh;
            p.head_dim = D;
            p.head_dim_value = D;
            p.num_queries = pt.seq;
            p.num_keys = pt.seq;
            if (pt.causal) { p.custom_mask_type = AK::CausalFromTopLeft; }
            p.q_strideH = D;
            p.k_strideH = D;
            p.v_strideH = D;
            p.q_strideM = D;
            p.k_strideM = D;
            p.v_strideM = D;
            p.q_strideB = static_cast<int64_t>(D) * pt.seq;
            p.k_strideB = static_cast<int64_t>(D) * pt.seq;
            p.v_strideB = static_cast<int64_t>(D) * pt.seq;
            p.o_strideM = D;   // head_dim_value * num_heads
            return p;
        };
        if (!AK::check_supported(prepare())) { throw std::runtime_error("AttentionKernel::check_supported returned false"); }
        static_assert(!AK::kNeedsOutputAccumulatorBuffer, "the tiles keep the output in registers (no accumulator buffer)");
        static_assert(D % 16 == 0, "16 values per thread");
        const long n16 = static_cast<long>(n / 16);
        const dim3 dqGrid((n16 + 255) / 256, 1, 3);   // dequantQKVe4m3x16: one thread per 16 values, z = Q, K, V
        const auto launch = [&](const typename AK::Params& p) {
            dequantQKVe4m3x16<<<dqGrid, 256, 0, stream>>>(q8, k8, v8, sq, sk, sv, q, k, v, n16);
            attention_kernel_batched_impl<AK><<<p.getBlocksGrid(), p.getThreadsGrid(), smem, stream>>>(p);
        };
        std::ostringstream text;
        text << "both products in bf16 after a conversion of the e4m3 inputs: dequantQKVe4m3x16 (vectorised hand kernel); then CUTLASS " << CUTLASS_MAJOR << "." << CUTLASS_MINOR << "."
             << CUTLASS_PATCH << " example 41 AttentionKernel<bfloat16_t, Sm80, aligned, " << AK::kQueriesPerBlock << ", " << AK::kKeysPerBlock << ", " << AK::kMaxK << ", no dropout, no bias>, "
             << AK::kNumThreads << " threads, shared storage " << smem << " B";

        const bool profile = envString("E16_PROFILE", "0") == "1";   // one call per row and no timing: for Nsight Compute
        FKLB_CUDA_CHECK(cudaMemsetAsync(o, 0, n * sizeof(__nv_bfloat16), stream));
        launch(prepare());
        FKLB_CUDA_CHECK(cudaGetLastError());
        FKLB_CUDA_CHECK(cudaStreamSynchronize(stream));
        double maxErr = 0.0, meanErr = 0.0;
        errorAgainst(pt, o, ref8.x[0], ref8.x[1], ref8.x[2], maxErr, meanErr, 1.f, 0.f);
        if (peaked || profile) {
            writeRow(csv, repetitions, gpu, pt, "cutlass_fp8in", 1, 0, Timing{}, maxErr, meanErr, KernelFacts{}, text.str(), AK::kQueriesPerBlock, AK::kKeysPerBlock, AK::kNumWarpsPerBlock, "false",
                     peaked ? peakedNote(o) : std::string("profile run: one call, not timed"));
        } else {
            const KernelFacts facts = captureFacts(stream, [&] { launch(prepare()); });
            if (fklb::gpuTime.used()) { FKLB_CUDA_CHECK(cudaMemsetAsync(o, 0, n * sizeof(__nv_bfloat16), stream)); }
            const Timing t = timeCall(stream, prepare, launch, warmup, iters, blockMs, warmupMs);
            if (fklb::gpuTime.used()) {   // the output of the last traced call: a kernel could be wrong only under CUPTI
                double maxTraced = 0.0, meanTraced = 0.0;
                errorAgainst(pt, o, ref8.x[0], ref8.x[1], ref8.x[2], maxTraced, meanTraced, 1.f, 0.f);
                maxErr = fklb::maxKeepNaN(maxErr, maxTraced);
                meanErr = fklb::maxKeepNaN(meanErr, meanTraced);
            }
            writeRow(csv, repetitions, gpu, pt, "cutlass_fp8in", 1, iters, t, maxErr, meanErr, facts, text.str(), AK::kQueriesPerBlock, AK::kKeysPerBlock, AK::kNumWarpsPerBlock, "false", "");
        }
        FKLB_CUDA_CHECK(cudaStreamSynchronize(stream));
        for (void* p : {static_cast<void*>(q8), static_cast<void*>(k8), static_cast<void*>(v8), static_cast<void*>(q), static_cast<void*>(k), static_cast<void*>(v), static_cast<void*>(o)}) {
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
        fklb::AttentionRepetitions repetitions("e16_fp8_cutlass");
        fklb::CsvWriter csv("e16_fp8_cutlass.csv", fklb::gpuTime.title("E16 with FP8 inputs, CUTLASS: Q, K and V converted from e4m3 to bf16 by a vectorised hand kernel, then CUTLASS's fused attention kernel in bf16"),
                            E16_LIBRARY_COLUMNS,
                            std::string(E16_FP8_COMMON_NOTES) + "; cutlass_fp8in CONVERTS: both products are computed in bf16 (example 41's kernel for this GPU takes no FP8 operands); the attention kernel, "
                            "its tiles and its launch as in e16_cutlass.csv; columns block_q, block_kv, num_warps = the kernel's kQueriesPerBlock, kKeysPerBlock, kNumWarpsPerBlock; split_kv = false" + inputNotes);
        for (const int d : dims) {
            if (d == 64) { runDim<64>(csv, repetitions, stream, seqs, causals, tokens, minBh, fixedBh, prop.name); }
            else if (d == 128) { runDim<128>(csv, repetitions, stream, seqs, causals, tokens, minBh, fixedBh, prop.name); }
            else { throw std::runtime_error("head dimension " + std::to_string(d) + " is not compiled"); }
        }
    }
    FKLB_CUDA_CHECK(cudaStreamDestroy(stream));
    return 0;
}
