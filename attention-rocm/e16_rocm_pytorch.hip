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

// E16 on AMD GPUs, PyTorch's own flash attention: on NVIDIA GPUs the row `flash` of pytorch-attention/e16_baselines.py, scaled_dot_product_attention with SDPBackend.FLASH_ATTENTION. On AMD GPUs PyTorch
// calls AOTriton, a library of Triton kernels that are compiled before, with a file of the fastest one for every GPU and shape. Here the program calls the AOTriton that is in the PyTorch package itself, with the
// arguments of PyTorch's function mha_fwd_aot (aten/src/ATen/native/transformers/hip/flash_attn/aot/mha_all_aot.hip): batch 1 and BH heads as in e16_baselines.py, no dropout, always the log-sum output, and for
// the causal mask a counter that is set to zero before every call (PyTorch: a kernel of its own; here hipMemsetD32Async). So PyTorch's part of a call is not in the times, which can only make the row faster.
//   flash, flash_fp16     PyTorch itself takes this path on this GPU only with TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1. AOTriton has no kernels for fp8
#include "e16_rocm_rows.h"

#include <aotriton/flash.h>

#include <memory>

namespace e16 {
namespace {
using aotriton::DType;
using aotriton::TensorView;
using aotriton::v3::flash::attn_fwd_params;
using aotriton::v3::flash::CausalType;
using aotriton::v3::flash::WindowValue;

struct Format { Inputs inputs; const char* name; const void *q, *k, *v; DType type; };

template <int RANK>
TensorView<RANK> view(const void* data, const std::array<uint64_t, RANK>& sizes, const DType type) {   // contiguous
    std::array<uint64_t, RANK> strides{};
    uint64_t stride = 1;
    for (int i = RANK - 1; i >= 0; --i) {
        strides[i] = stride;
        stride *= std::max<uint64_t>(sizes[i], 1);
    }
    return {reinterpret_cast<intptr_t>(data), sizes, strides, type};
}
}  // namespace

void addPytorchRows(const Buffers& x, std::vector<Row>& rows) {
    const Format formats[2] = {{Inputs::BF16, "flash", x.q, x.k, x.v, DType::kBFloat16}, {Inputs::FP16, "flash_fp16", x.qf16, x.kf16, x.vf16, DType::kFloat16}};
    for (const Format& f : formats) {
        if (aotriton::v2::flash::check_gpu(x.stream) != hipSuccess) {
            Row r;
            r.name = f.name;
            r.inputs = f.inputs;
            r.refused = "AOTriton does not support this GPU";
            rows.push_back(r);
            continue;
        }
        const Point pt = x.pt;
        const hipStream_t stream = x.stream;
        // The log-sum output (BH x S fp32), then PyTorch's scalars: the seed and the offset of the dropout, which is off, and the counter of the causal kernel
        const size_t logSums = static_cast<size_t>(pt.bh) * pt.seq * sizeof(float);
        const auto more = std::shared_ptr<char>([&] { char* p = nullptr; FKLB_HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&p), logSums + 3 * 256)); return p; }(), [](char* p) { (void)hipFree(p); });
        char* const scalars = more.get() + logSums;
        const uint64_t heads = pt.bh, seq = pt.seq, d = pt.d;
        const std::array<uint64_t, 4> shape{1, heads, seq, d};
        const Format format = f;
        const void* const o = x.o;
        rows.push_back(makeRow(stream, f.name, f.inputs, "PyTorch's flash attention (AOTriton, its own choice of the kernel)",
            [=] {
                attn_fwd_params p;
                p.Q = view<4>(format.q, shape, format.type);
                p.K = view<4>(format.k, shape, format.type);
                p.V = view<4>(format.v, shape, format.type);
                p.Sm_scale = 1.f / std::sqrt(static_cast<float>(pt.d));
                p.L = view<2>(more.get(), {heads, seq}, DType::kFloat32);
                p.Out = view<4>(o, shape, format.type);
                p.Max_seqlen_q = pt.seq;
                p.Max_seqlen_k = pt.seq;
                p.dropout_p = 0.f;
                p.philox_seed_ptr = {reinterpret_cast<intptr_t>(scalars), DType::kInt64};
                p.philox_offset1 = {reinterpret_cast<intptr_t>(scalars + 256), DType::kInt64};
                p.philox_offset2 = 0;
                p.philox_seed_output = {0, DType::kUInt64};
                p.philox_offset_output = {0, DType::kUInt64};
                p.encoded_softmax = view<4>(nullptr, {0, 0, 0, 0}, format.type);
                p.persistent_atomic_counter = {pt.causal ? reinterpret_cast<intptr_t>(scalars + 512) : 0, DType::kInt32};
                p.causal_type = pt.causal ? CausalType::WindowedAttention : CausalType::None;
                p.window_left = pt.causal ? WindowValue::BottomRightAligned : pt.seq;
                p.window_right = pt.causal ? WindowValue::BottomRightAligned : pt.seq;
                return p;
            },
            [=](const attn_fwd_params& p) {
                if (pt.causal) { FKLB_HIP_CHECK(hipMemsetD32Async(reinterpret_cast<hipDeviceptr_t>(scalars + 512), 0, 1, stream)); }
                FKLB_HIP_CHECK(aotriton::v3::flash::attn_fwd(p, attn_fwd_params::kVersion, stream));
            }));
        rows.back().fp16 = f.inputs == Inputs::FP16;
    }
}

}  // namespace e16
