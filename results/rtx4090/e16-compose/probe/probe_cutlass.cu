// E16-COMPOSE CUTLASS probe (scratch only, not a record, not in fkl-benchmarks; coordinator 2026-12-21): the first run of CUTLASS v4.9.0's example 41
// (examples/41_fused_multi_head_attention/kernel_forward.h, deps/cutlass-v4.9.0, commit 0383f97e) instantiated in bf16 (the example instantiates only
// cutlass::half_t; bf16 is my instantiation, as PyTorch's mem_eff copy of the same kernel does), ArchTag Sm80, aligned, no dropout, no bias. Tiles: PyTorch's
// rule for the mem_eff kernel on sm_80+: D <= 64 -> 64 x 64 with kMaxK 64, D = 128 -> 32 x 128 with kMaxK 128. E16's layout (BH, S, D) contiguous maps on the
// kernel's [batch, seq, head, dim] as batches = BH and heads = 1, so the output needs no transpose. Causal = CausalFromTopLeft; scale 1/sqrt(D).
// Per configuration (probe_common.h): one call, the max and mean absolute error against E16's fp32 reference of two heads, the kernels of a captured call
// and a development time per call (20 calls between two events; not a record value).
#include "probe_common.h"

#include "kernel_forward.h"
#include "cutlass/version.h"

#include <fstream>

using namespace probe;

namespace {

using Attention64 = AttentionKernel<cutlass::bfloat16_t, cutlass::arch::Sm80, true, 64, 64, 64, false, false>;
using Attention128 = AttentionKernel<cutlass::bfloat16_t, cutlass::arch::Sm80, true, 32, 128, 128, false, false>;

template <typename AK>
std::string launch(const Config& c, const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v, __nv_bfloat16* o, cudaStream_t st) {
    typename AK::Params p;
    p.query_ptr = reinterpret_cast<cutlass::bfloat16_t*>(const_cast<__nv_bfloat16*>(q));
    p.key_ptr = reinterpret_cast<cutlass::bfloat16_t*>(const_cast<__nv_bfloat16*>(k));
    p.value_ptr = reinterpret_cast<cutlass::bfloat16_t*>(const_cast<__nv_bfloat16*>(v));
    p.output_ptr = reinterpret_cast<cutlass::bfloat16_t*>(o);
    p.logsumexp_ptr = nullptr;
    p.output_accum_ptr = nullptr;
    p.scale = 1.f / std::sqrt(static_cast<float>(c.d));
    p.num_heads = 1;
    p.num_batches = c.bh;
    p.head_dim = c.d;
    p.head_dim_value = c.d;
    p.num_queries = c.seq;
    p.num_keys = c.seq;
    if (c.causal) { p.custom_mask_type = AK::CausalFromTopLeft; }
    p.q_strideH = c.d;
    p.k_strideH = c.d;
    p.v_strideH = c.d;
    p.q_strideM = c.d;
    p.k_strideM = c.d;
    p.v_strideM = c.d;
    p.q_strideB = static_cast<int64_t>(c.d) * c.seq;
    p.k_strideB = static_cast<int64_t>(c.d) * c.seq;
    p.v_strideB = static_cast<int64_t>(c.d) * c.seq;
    p.o_strideM = c.d;   // head_dim_value * num_heads
    constexpr auto kernel = attention_kernel_batched_impl<AK>;
    const int smem = static_cast<int>(sizeof(typename AK::SharedStorage));
    if (smem > 0xc000) {
        const cudaError_t e = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        if (e != cudaSuccess) { return std::string("cudaFuncSetAttribute: ") + cudaGetErrorString(e); }
    }
    if (!AK::check_supported(p)) { return "AttentionKernel::check_supported returned false"; }
    kernel<<<p.getBlocksGrid(), p.getThreadsGrid(), smem, st>>>(p);
    const cudaError_t e = cudaGetLastError();
    return e == cudaSuccess ? std::string() : std::string("launch: ") + cudaGetErrorString(e);
}

std::string call(const Config& c, const Buffers& b, cudaStream_t st) {
    return c.d <= 64 ? launch<Attention64>(c, b.q, b.k, b.v, b.o, st) : launch<Attention128>(c, b.q, b.k, b.v, b.o, st);
}

}  // namespace

int main() {
    try {
        cudaDeviceProp prop;
        PCK(cudaGetDeviceProperties(&prop, 0));
        std::cout << "probe_cutlass: GPU " << prop.name << " sm_" << prop.major << prop.minor << "; CUTLASS " << CUTLASS_MAJOR << "." << CUTLASS_MINOR << "." << CUTLASS_PATCH
                  << "; shared storage 64x64/kMaxK64 " << sizeof(Attention64::SharedStorage) << " B, 32x128/kMaxK128 " << sizeof(Attention128::SharedStorage) << " B" << std::endl;
        cudaStream_t st;
        PCK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
        std::ofstream csv(std::getenv("PROBE_CSV") ? std::getenv("PROBE_CSV") : "probe_cutlass.csv");
        csv << "# probe_cutlass (E16-COMPOSE, scratch, not a record): CUTLASS " << CUTLASS_MAJOR << "." << CUTLASS_MINOR << "." << CUTLASS_PATCH << " example 41 AttentionKernel bf16, GPU "
            << prop.name << "\n";
        csv << "config,tiles,launch,max_abs_err,mean_abs_err,kernels,kernel_facts,dev_ms_per_call\n";
        int failures = 0;
        for (const Config& c : configs()) {
            Buffers b(c);
            const std::string tiles = c.d <= 64 ? "64x64 kMaxK 64" : "32x128 kMaxK 128";
            PCK(cudaMemsetAsync(b.o, 0, b.n * sizeof(__nv_bfloat16), st));
            const std::string first = call(c, b, st);
            PCK(cudaStreamSynchronize(st));
            double maxErr = NAN, meanErr = NAN, ms = NAN;
            Facts f;
            if (first.empty()) {
                errorAgainst(b, b.o, b.kRef, b.vRef, 1.f, 0.f, maxErr, meanErr);
                f = captureFacts(st, [&] { return call(c, b, st); });
                ms = devMsPerCall(st, [&] { call(c, b, st); });
            } else {
                ++failures;
            }
            csv << q(name(c)) << "," << q(tiles) << "," << q(first.empty() ? "ok" : first) << "," << maxErr << "," << meanErr << "," << f.kernels << "," << q(f.text) << "," << ms << "\n";
            csv.flush();
            std::cout << "== cutlass_ex41 | " << name(c) << " | " << tiles << " | launch " << (first.empty() ? "ok" : first) << ", max err " << maxErr << ", mean err " << meanErr
                      << ", kernels " << f.kernels << ", dev ms/call " << ms << "\n   kernels: " << f.text << std::endl;
        }
        cudaStreamDestroy(st);
        std::cout << "probe_cutlass: end, " << failures << " launch failures" << std::endl;
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& e) {
        std::cerr << "probe_cutlass STOP: " << e.what() << std::endl;
        std::cout << "probe_cutlass STOP: " << e.what() << std::endl;
        return 1;
    }
}
