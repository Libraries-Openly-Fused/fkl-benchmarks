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

// E16 with CUTLASS (E16-COMPOSE): the work of E16's plain, epilogue and fp8 rows composed from CUTLASS's fused multi-head attention kernel and vectorised hand CUDA kernels
// for the separate steps.
// No FKL object: the program owns its buffers. Same configurations, inputs, timing, order rules, checks and CSV columns as fkl-self/attention/e16_attention.cu
// (see e16_library_common.h). CUTLASS: FKLB_CUTLASS_DIR (the record: v4.9.0), its example 41 (examples/41_fused_multi_head_attention/kernel_forward.h, the
// forward kernel of xFormers' memory-efficient attention), launched as the example launches it (fused_multihead_attention_fixed_seqlen.cu: the shared-memory
// attribute and check_supported once, then attention_kernel_batched_impl<AttentionKernel>). The example instantiates cutlass::half_t only; the kernel takes the
// scalar type as a template argument, and this program instantiates cutlass::bfloat16_t (as PyTorch's copy of the same kernel does), ArchTag Sm80 (the newest the
// example's forward kernel has; it runs on sm_89), aligned, no dropout, no bias. Tiles: PyTorch's rule for this kernel on sm_80 and newer: D <= 64 -> 64 x 64 with
// kMaxK 64, D = 128 -> 32 x 128 with kMaxK 128. E16's layout (BH, S, D) contiguous is the kernel's [batch, seq, head, dim] with batches = BH and heads = 1, so no
// transpose is needed. Causal = CausalFromTopLeft; scale 1/sqrt(D); no logsumexp.
// CUTLASS has no stand-alone elementwise operator in its library API (its epilogues are inside its GEMM and attention kernels, and putting the affine there would be
// fusion, not this composition), so the separate steps are plain CUDA kernels written in this program, vectorised hand kernels: affineBf16x8 (8 bf16 per thread,
// one 16-byte load and one 16-byte store) and dequantKVe4m3x16<D> (16 e4m3 values of one token per thread, one 16-byte load and two 16-byte stores; K and V in one
// kernel). Their per-element arithmetic is that of E16's separate kernels (affineBf16 of mma_epilogue_separate and fk::TokenDequantStage of mma_fp8kv_separate in
// e16_attention.cu), so their outputs are bitwise those of E16's separate steps. Checked for the conversion on 2026-12-26 with FKL 413df91a, on an
// RTX 4090 and an RTX 5050: all K and V of E16's input files and random codes with random scales, no value different; for affineBf16x8 before the E16-COMPOSE record.
// FKL's separate epilogue is affineBf16, one element per thread; its separate conversion of K and V is the library's step, 8 values per thread.
// Rows (FKL's row of the same kind is in e16_attention.csv):
//   cutlass_fmha         the attention kernel: bf16 Q, K, V -> bf16 O. FKL's row of the same kind: mma_raw
//   cutlass_epilogue     the attention kernel, then affineBf16x8 (o = o * a + b in place). FKL's row: mma_epilogue_fused (and mma_epilogue_separate, with E16's affineBf16)
//   cutlass_fp8dequant   dequantKVe4m3x16<D> (e4m3 x fp32 per-token scale -> bf16, K and V in one kernel), then the attention kernel on the bf16 K and V.
//                        FKL's row: mma_fp8kv_fused (and mma_fp8kv_separate, with the library's fk::TokenDequantStage)
// Environment: E16's (E16_INPUT_DIR, E16_DIMS, E16_SEQS, E16_TOKENS, E16_BH, E16_MIN_BH, E16_CAUSAL, E16_VARIANTS, E16_ITERS, E16_BLOCK_MS, E16_WARMUP,
// E16_WARMUP_MS, E16_ROTATE, E16_PROFILE, E16_EPI_A, E16_EPI_B), with the same defaults.
#include <common/main.h>

#include "e16_library_common.h"

#include "kernel_forward.h"
#include "cutlass/version.h"

#include <type_traits>

namespace {

// The separate dequantisation, K and V (z = 0, 1) to bf16 buffers in one kernel: 16 e4m3 values of one token per thread (D is a multiple of 16), read with one 16-byte
// load and written with two 16-byte stores. Per element the arithmetic of fk::TokenDequantStage<__nv_fp8_e4m3> (mma_fp8kv_separate of e16_attention.cu): the e4m3 value to float, times the fp32 scale
// of its token, rounded once to bf16
template <int D>
__global__ void dequantKVe4m3x16(const int8_t* kq, const float* ks, const int8_t* vq, const float* vs, __nv_bfloat16* ko, __nv_bfloat16* vo, const long tokens) {
    static_assert(D % 16 == 0, "16 values of one token per thread");
    const int8_t* q = blockIdx.z == 0 ? kq : vq;
    const float* s = blockIdx.z == 0 ? ks : vs;
    __nv_bfloat16* o = blockIdx.z == 0 ? ko : vo;
    const long i = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;   // the group of 16 values
    if (i >= tokens * (D / 16)) { return; }
    const float scale = s[i / (D / 16)];
    const uint4 in = reinterpret_cast<const uint4*>(q)[i];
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

// The separate epilogue, o = o * a + b in place: 8 bf16 per thread (n is a multiple of 8: n = BH x S x D), one 16-byte load and one 16-byte store. Per element the
// arithmetic of E16's affineBf16 (e16_attention.cu)
__global__ void affineBf16x8(__nv_bfloat16* o, const size_t n8, const float a, const float b) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n8) { return; }
    uint4 u = reinterpret_cast<const uint4*>(o)[i];
    __nv_bfloat16* values = reinterpret_cast<__nv_bfloat16*>(&u);
#pragma unroll
    for (int j = 0; j < 8; ++j) { values[j] = __float2bfloat16(__bfloat162float(values[j]) * a + b); }
    reinterpret_cast<uint4*>(o)[i] = u;
}

template <int D>
struct Runner {
    // example 41's forward kernel in bf16, with PyTorch's tile rule for sm_80 and newer
    using AK = std::conditional_t<D <= 64, AttentionKernel<cutlass::bfloat16_t, cutlass::arch::Sm80, true, 64, 64, 64, false, false>,
                                  AttentionKernel<cutlass::bfloat16_t, cutlass::arch::Sm80, true, 32, 128, 128, false, false>>;

    fklb::CsvWriter& csv;
    fklb::AttentionRepetitions& repetitions;
    cudaStream_t stream;
    const int warmup, iters;
    const double blockMs, warmupMs;
    const float epiA, epiB;
    std::string gpu;

    Runner(fklb::CsvWriter& c, fklb::AttentionRepetitions& r, cudaStream_t s, const int w, const int i, const double block, const double warmMs, const float a, const float b, std::string g)
        : csv(c), repetitions(r), stream(s), warmup(w), iters(i), blockMs(block), warmupMs(warmMs), epiA(a), epiB(b), gpu(std::move(g)) {}

    void run(const Point& pt) {
        const size_t n = static_cast<size_t>(pt.bh) * pt.seq * D;
        const long tokens = static_cast<long>(pt.bh) * pt.seq;
        const Inputs in = readInputs(D, pt.seq, pt.bh, inputDir() + "/" + inputName(D, pt.seq, pt.bh));
        // the device buffers: the inputs, the output and the bf16 K and V of the dequantisation
        __nv_bfloat16 *q = nullptr, *k = nullptr, *v = nullptr, *o = nullptr, *kd = nullptr, *vd = nullptr;
        int8_t *kf8 = nullptr, *vf8 = nullptr;
        float *kf8s = nullptr, *vf8s = nullptr;
        for (__nv_bfloat16** p : {&q, &k, &v, &o, &kd, &vd}) { FKLB_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(p), n * sizeof(__nv_bfloat16))); }
        for (int8_t** p : {&kf8, &vf8}) { FKLB_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(p), n)); }
        for (float** p : {&kf8s, &vf8s}) { FKLB_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(p), tokens * sizeof(float))); }
        FKLB_CUDA_CHECK(cudaMemcpy(q, in.q.data(), n * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        FKLB_CUDA_CHECK(cudaMemcpy(k, in.k.data(), n * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        FKLB_CUDA_CHECK(cudaMemcpy(v, in.v.data(), n * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        FKLB_CUDA_CHECK(cudaMemcpy(kf8, in.kf8.data(), n, cudaMemcpyHostToDevice));
        FKLB_CUDA_CHECK(cudaMemcpy(vf8, in.vf8.data(), n, cudaMemcpyHostToDevice));
        FKLB_CUDA_CHECK(cudaMemcpy(kf8s, in.kf8s.data(), tokens * sizeof(float), cudaMemcpyHostToDevice));
        FKLB_CUDA_CHECK(cudaMemcpy(vf8s, in.vf8s.data(), tokens * sizeof(float), cudaMemcpyHostToDevice));
        const References ref(pt, q, k, v, kf8, kf8s, vf8, vf8s);

        // as example 41 before its launches: the shared memory of the kernel (more than 48 KiB needs the attribute), then check_supported on the parameters of the calls
        const int smem = static_cast<int>(sizeof(typename AK::SharedStorage));
        if (smem > 0xc000) { FKLB_CUDA_CHECK(cudaFuncSetAttribute(attention_kernel_batched_impl<AK>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); }
        // The argument sets (the kernel's Params, filled as example 41 fills them): the bf16 K and V of the inputs (cutlass_fmha, cutlass_epilogue), and the bf16 K and V
        // that dequantKVe4m3x16 writes (cutlass_fp8dequant)
        const auto prepareRaw = [&] {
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
        const auto prepareDequantised = [&] {
            typename AK::Params p;
            p.query_ptr = reinterpret_cast<cutlass::bfloat16_t*>(q);
            p.key_ptr = reinterpret_cast<cutlass::bfloat16_t*>(kd);
            p.value_ptr = reinterpret_cast<cutlass::bfloat16_t*>(vd);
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
        if (!AK::check_supported(prepareRaw()) || !AK::check_supported(prepareDequantised())) { throw std::runtime_error("AttentionKernel::check_supported returned false"); }
        static_assert(!AK::kNeedsOutputAccumulatorBuffer, "the tiles keep the output in registers (no accumulator buffer)");

        const dim3 dqGrid((tokens * (D / 16) + 255) / 256, 1, 2);   // dequantKVe4m3x16: one thread per 16 values, z = K, V
        const size_t n8 = n / 8;                                     // affineBf16x8: one thread per 8 values
        std::ostringstream kernelText;
        kernelText << "CUTLASS " << CUTLASS_MAJOR << "." << CUTLASS_MINOR << "." << CUTLASS_PATCH << " example 41 AttentionKernel<bfloat16_t, Sm80, aligned, " << AK::kQueriesPerBlock << ", "
                   << AK::kKeysPerBlock << ", " << AK::kMaxK << ", no dropout, no bias>, " << AK::kNumThreads << " threads, shared storage " << smem << " B";
        const std::string attentionText = kernelText.str();

        // The rows: each builds the argument set of one call (prepare: the kernel's Params) and launches it (launch: the kernel launches written out).
        // timeCall gives every call its own set; once is one call, for the error check, the graph capture and the profile run.
        struct V {
            std::string name;
            std::function<void()> once;
            std::function<Timing()> timed;
            const float* kRefP;
            const float* vRefP;
            float a, b;
            std::string schedule;
            int group;   // 0 plain, 1 epilogue, 2 fp8 dequant
        };
        std::vector<V> variants;
        const auto add = [&](const std::string& name, const auto& prepare, const auto& launch, const float* kr, const float* vr, const float a, const float b, const std::string& schedule,
                             const int group) {
            variants.push_back({name, [=] { launch(prepare()); }, [=] { return timeCall(stream, prepare, launch, warmup, iters, blockMs, warmupMs); }, kr, vr, a, b, schedule, group});
        };
        add("cutlass_fmha",
            prepareRaw,
            [&](const typename AK::Params& p) { attention_kernel_batched_impl<AK><<<p.getBlocksGrid(), p.getThreadsGrid(), smem, stream>>>(p); },
            ref.k, ref.v, 1.f, 0.f, attentionText, 0);
        add("cutlass_epilogue",
            prepareRaw,
            [&](const typename AK::Params& p) {
                attention_kernel_batched_impl<AK><<<p.getBlocksGrid(), p.getThreadsGrid(), smem, stream>>>(p);
                affineBf16x8<<<(n8 + 255) / 256, 256, 0, stream>>>(o, n8, epiA, epiB);
            },
            ref.k, ref.v, epiA, epiB, attentionText + "; then affineBf16x8 (vectorised hand kernel; E16's affineBf16 arithmetic)", 1);
        add("cutlass_fp8dequant",
            prepareDequantised,
            [&](const typename AK::Params& p) {
                dequantKVe4m3x16<D><<<dqGrid, 256, 0, stream>>>(kf8, kf8s, vf8, vf8s, kd, vd, tokens);
                attention_kernel_batched_impl<AK><<<p.getBlocksGrid(), p.getThreadsGrid(), smem, stream>>>(p);
            },
            ref.kF8, ref.vF8, 1.f, 0.f, "dequantKVe4m3x16<D> (vectorised hand kernel; the arithmetic of fk::TokenDequantStage); then " + attentionText, 2);

        // ORDER: the groups {plain}, {epilogue}, {fp8 dequant} are rotated by (configuration index + E16_ROTATE) mod 3, so that over the configurations and the runs
        // every row is measured at every position
        const int shift = (configIndex()++ + rotateOffset()) % 3;
        std::vector<const V*> ordered;
        for (int gi = 0; gi < 3; ++gi) {
            for (const V& v : variants) { if (v.group == (gi + shift) % 3) { ordered.push_back(&v); } }
        }
        const bool profile = envString("E16_PROFILE", "0") == "1";   // one call per row and no timing: for Nsight Compute
        int position = 0;
        for (const V* variant : ordered) {
            if (!variantWanted(variant->name)) { continue; }
            ++position;
            FKLB_CUDA_CHECK(cudaMemsetAsync(o, 0, n * sizeof(__nv_bfloat16), stream));
            variant->once();
            FKLB_CUDA_CHECK(cudaGetLastError());
            FKLB_CUDA_CHECK(cudaStreamSynchronize(stream));
            double maxErr = 0.0, meanErr = 0.0;
            errorAgainst(pt, o, ref.q, variant->kRefP, variant->vRefP, maxErr, meanErr, variant->a, variant->b);
            if (profile) {
                writeRow(csv, repetitions, gpu, pt, variant->name, position, 0, Timing{}, maxErr, meanErr, KernelFacts{}, variant->schedule, AK::kQueriesPerBlock, AK::kKeysPerBlock,
                         AK::kNumWarpsPerBlock, "false", "profile run: one call, not timed");
                continue;
            }
            const KernelFacts facts = captureFacts(stream, variant->once);
            if (fklb::gpuTime.used()) { FKLB_CUDA_CHECK(cudaMemsetAsync(o, 0, n * sizeof(__nv_bfloat16), stream)); }
            const Timing t = variant->timed();
            if (fklb::gpuTime.used()) {   // the output of the last traced call: a kernel could be wrong only under CUPTI
                double maxTraced = 0.0, meanTraced = 0.0;
                errorAgainst(pt, o, ref.q, variant->kRefP, variant->vRefP, maxTraced, meanTraced, variant->a, variant->b);
                maxErr = fklb::maxKeepNaN(maxErr, maxTraced);
                meanErr = fklb::maxKeepNaN(meanErr, meanTraced);
            }
            writeRow(csv, repetitions, gpu, pt, variant->name, position, iters, t, maxErr, meanErr, facts, variant->schedule, AK::kQueriesPerBlock, AK::kKeysPerBlock, AK::kNumWarpsPerBlock, "false", "");
        }
        FKLB_CUDA_CHECK(cudaStreamSynchronize(stream));
        for (void* p : {static_cast<void*>(q), static_cast<void*>(k), static_cast<void*>(v), static_cast<void*>(o), static_cast<void*>(kd), static_cast<void*>(vd),
                        static_cast<void*>(kf8), static_cast<void*>(vf8), static_cast<void*>(kf8s), static_cast<void*>(vf8s)}) {
            FKLB_CUDA_CHECK(cudaFree(p));
        }
    }
};

template <int D>
void runDim(fklb::CsvWriter& csv, fklb::AttentionRepetitions& repetitions, cudaStream_t stream, const std::vector<int>& seqs, const std::vector<int>& causals, const int tokens, const int minBh, const int fixedBh,
            const std::string& gpu) {
    Runner<D> runner(csv, repetitions, stream, std::atoi(envString("E16_WARMUP", "10").c_str()), std::atoi(envString("E16_ITERS", "15").c_str()), std::atof(envString("E16_BLOCK_MS", "20").c_str()),
                     std::atof(envString("E16_WARMUP_MS", "300").c_str()), static_cast<float>(std::atof(envString("E16_EPI_A", "1.25").c_str())),
                     static_cast<float>(std::atof(envString("E16_EPI_B", "0.5").c_str())), gpu);
    for (const int seq : seqs) {
        for (const int causal : causals) {
            runner.run(Point{D, seq, fixedBh > 0 ? fixedBh : std::max(minBh, tokens / seq), causal != 0});
        }
    }
}
}  // namespace

int launch() {
    cudaDeviceProp prop;
    FKLB_CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    cudaStream_t stream;
    FKLB_CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    std::ostringstream versions;
    versions << "CUTLASS " << CUTLASS_MAJOR << "." << CUTLASS_MINOR << "." << CUTLASS_PATCH << " (headers and examples/41_fused_multi_head_attention/kernel_forward.h of FKLB_CUTLASS_DIR)";
    std::cout << "e16_cutlass: " << versions.str() << std::endl;

    const std::vector<int> dims = envList("E16_DIMS", "64,128"), seqs = envList("E16_SEQS", "512,1024,2048,4096,8192"), causals = envList("E16_CAUSAL", "0,1");
    const int tokens = std::atoi(envString("E16_TOKENS", "262144").c_str()), minBh = std::atoi(envString("E16_MIN_BH", "4").c_str()), fixedBh = std::atoi(envString("E16_BH", "0").c_str());
    const std::string inputNotes = checkInputFiles(dims, seqs, tokens, minBh, fixedBh);
    {
        fklb::AttentionRepetitions repetitions("e16_cutlass");
        fklb::CsvWriter csv("e16_cutlass.csv", fklb::gpuTime.title("E16 with CUTLASS: the work of E16's plain, epilogue and fp8 rows composed from CUTLASS's fused attention kernel and vectorised hand CUDA kernels for the separate steps"),
                            E16_LIBRARY_COLUMNS,
                            std::string(E16_LIBRARY_COMMON_NOTES) + "; " + versions.str() +
                                "; the attention kernel: example 41's AttentionKernel in bf16 (the example instantiates half_t only), Sm80, aligned, no dropout, no bias, tiles by PyTorch's rule for "
                                "sm_80+ (D <= 64: 64 x 64, kMaxK 64; D = 128: 32 x 128, kMaxK 128), batches = BH, heads = 1, CausalFromTopLeft, scale 1/sqrt(D), launched as the example "
                                "does; cutlass_fmha = the attention kernel; cutlass_epilogue = the attention kernel, then affineBf16x8 (o * " + envString("E16_EPI_A", "1.25") + " + " +
                                envString("E16_EPI_B", "0.5") + " in place, 8 bf16 per thread, one 16-byte load and one 16-byte store); cutlass_fp8dequant = dequantKVe4m3x16<D> (e4m3 x "
                                "fp32 per-token scale -> bf16, 16 e4m3 values of one token per thread, one 16-byte load and two 16-byte stores, K and V in one kernel), then the attention "
                                "kernel; CUTLASS has no stand-alone elementwise operator, so the separate steps are vectorised hand CUDA kernels written in this program, with the per-element "
                                "arithmetic of E16's separate kernels (affineBf16 of mma_epilogue_separate and fk::TokenDequantStage of mma_fp8kv_separate) and outputs "
                                "bitwise equal to those kernels' outputs; FKL's separate epilogue handles one element per thread, its separate conversion of K and V 8 values; "
                                "columns block_q, block_kv, num_warps = the kernel's kQueriesPerBlock, kKeysPerBlock, kNumWarpsPerBlock; split_kv = false" + inputNotes);
        for (const int d : dims) {
            if (d == 64) { runDim<64>(csv, repetitions, stream, seqs, causals, tokens, minBh, fixedBh, prop.name); }
            else if (d == 128) { runDim<128>(csv, repetitions, stream, seqs, causals, tokens, minBh, fixedBh, prop.name); }
            else { throw std::runtime_error("head dimension " + std::to_string(d) + " is not compiled"); }
        }
    }
    FKLB_CUDA_CHECK(cudaStreamDestroy(stream));
    return 0;
}
