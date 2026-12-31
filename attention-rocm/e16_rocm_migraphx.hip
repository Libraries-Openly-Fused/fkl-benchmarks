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

// E16 on AMD GPUs, the rows of MIGraphX (AMD's graph compiler): the graphs of e16_rocm_migraphx_graphs.h, compiled before into files (attention-rocm/compile_migraphx.py) and started with run_async in the
// stream of the other rows. A program is loaded for the check before its times and leaves the memory of the GPU after its row.
//   migraphx*                 MIGraphX's own choices
//   migraphx*_tuned           after its exhaustive tuning
//   migraphx_kvcache*         only causal: the graph of its own GroupQueryAttention operator, which skips the scores above the diagonal (the plain graph computes all of them). It also copies K and V into the
//                             buffers of a KV cache, which no other row does (two kernels, column kernel_facts; its compiler does not know the mask as causal in a graph without this operator). With K and V in one
//                             byte the conversions write into the cache, and there are no copies
//   *_inputfusion             the plain graph with MIGRAPHX_ENABLE_MLIR_INPUT_FUSION=1: the conversion of K and V inside the attention kernel (its default is a kernel for each)
#include "e16_rocm_migraphx_graphs.h"
#include "e16_rocm_rows.h"

#include <memory>

namespace e16 {
namespace {

struct Program {   // loaded at its first call
    std::string file;
    hipStream_t stream;
    std::vector<std::pair<std::string, migraphx::argument>> inputs;
    migraphx::shape result;
    void* o;
    std::unique_ptr<migraphx::program> program;
    std::string output;

    migraphx::program_parameters arguments() {
        if (program == nullptr) {
            program = std::make_unique<migraphx::program>(migraphx::load(file.c_str()));
            output = outputName(*program);
        }
        migraphx::program_parameters p;
        for (const auto& [name, value] : inputs) { p.add(name.c_str(), value); }
        p.add(output.c_str(), migraphx::argument(result, o));
        return p;
    }
};
}  // namespace

void addMigraphxRows(const Buffers& x, std::vector<Row>& rows) {
    static int32_t* const last = [] { int32_t* p = nullptr; FKLB_HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&p), 65536 * sizeof(int32_t))); return p; }();   // for the KV cache: the last token of every head
    const Point pt = x.pt;
    if (pt.bh > 65536) { throw std::runtime_error("more than 65536 heads"); }
    const std::vector<int32_t> lasts(pt.bh, pt.seq - 1);
    FKLB_HIP_CHECK(hipMemcpy(last, lasts.data(), lasts.size() * sizeof(int32_t), hipMemcpyHostToDevice));
    int device = 0;
    size_t memory = 0;
    FKLB_HIP_CHECK(hipGetDevice(&device));
    FKLB_HIP_CHECK(hipDeviceTotalMem(&memory, device));

    struct Kind { GraphPlan::Kind kind; Inputs inputs; bool affine; const char* suffix; const void *q, *k, *v, *ks, *vs; };
    const Kind kinds[] = {
        {GraphPlan::BF16, Inputs::BF16, false, "", x.q, x.k, x.v, nullptr, nullptr},
        {GraphPlan::FP16, Inputs::FP16, false, "_fp16", x.qf16, x.kf16, x.vf16, nullptr, nullptr},
        {GraphPlan::FP8, Inputs::FP8, false, "_fp8", x.q8, x.k8, x.v8, nullptr, nullptr},
        {GraphPlan::BF16, Inputs::BF16, true, "_epilogue", x.q, x.k, x.v, nullptr, nullptr},
        {GraphPlan::INT8_KV, Inputs::INT8_KV, false, "_int8kv", x.q, x.kv8[0][0], x.kv8[0][1], x.kv8Scales[0][0], x.kv8Scales[0][1]},
        {GraphPlan::FP8_KV, Inputs::FP8_KV, false, "_fp8kv", x.q, x.kv8[1][0], x.kv8[1][1], x.kv8Scales[1][0], x.kv8Scales[1][1]}};
    const size_t d = pt.d, s = pt.seq, bh = pt.bh;
    for (const Kind& c : kinds) {
        const bool fp8 = c.kind == GraphPlan::FP8, bytes = c.ks != nullptr;
        for (const bool cache : {false, true}) {
            if (cache && (!pt.causal || fp8)) { continue; }   // the graph with the cache is there for a causal mask and for products in one type
            for (const GraphPlan::Compiled how : {GraphPlan::OWN, GraphPlan::TUNED, GraphPlan::INPUT_FUSION}) {
                if ((how == GraphPlan::TUNED && (fp8 || (pt.causal && !cache))) || (how == GraphPlan::INPUT_FUSION && (!bytes || cache))) { continue; }
                const GraphPlan plan{c.kind, d, s, bh, cache ? GraphPlan::KV_CACHE : pt.causal ? GraphPlan::MATRIX : GraphPlan::NONE, c.affine, x.a, x.b, x.scales[0] * x.scales[1], x.scales[2], how};
                Row refused;
                refused.name = std::string("migraphx") + (cache ? "_kvcache" : "") + c.suffix + (how == GraphPlan::TUNED ? "_tuned" : how == GraphPlan::INPUT_FUSION ? "_inputfusion" : "");
                refused.inputs = c.inputs;
                if (!wanted(refused.name)) { continue; }
                const auto p = std::make_shared<Program>();
                p->file = kernelDir() + "/migraphx/" + plan.file();
                if (const double scores = 4.0 * bh * s * s; fp8 && scores > static_cast<double>(memory)) {   // its products of e4m3 values are kernels of their own
                    std::ostringstream text;
                    text << std::fixed << std::setprecision(2) << "does not fit: " << scores * 1e-9 << " GB for the fp32 scores of all heads, the GPU has " << static_cast<double>(memory) * 1e-9 << " GB";
                    refused.refused = text.str();
                } else if (!std::ifstream(p->file)) {
                    refused.refused = "there is no file " + p->file;
                }
                if (!refused.refused.empty()) { rows.push_back(refused); continue; }
                const auto type = c.kind == GraphPlan::FP16 ? migraphx_shape_half_type : fp8 ? migraphx_shape_fp8e4m3fn_type : migraphx_shape_bf16_type;
                const auto kvType = c.kind == GraphPlan::INT8_KV ? migraphx_shape_int8_type : c.kind == GraphPlan::FP8_KV ? migraphx_shape_fp8e4m3fn_type : type;
                const std::vector<size_t> tensor = cache ? std::vector<size_t>{bh, 1, s, d} : std::vector<size_t>{bh, s, d}, tokens = cache ? std::vector<size_t>{bh, 1, s, 1} : std::vector<size_t>{bh, s, 1};
                const auto add = [&](const char* name, const migraphx_shape_datatype_t t, const std::vector<size_t>& dims, const void* data) {
                    p->inputs.emplace_back(name, migraphx::argument(migraphx::shape{t, dims}, const_cast<void*>(data)));
                };
                add("q", type, tensor, c.q);
                add("k", kvType, tensor, c.k);
                add("v", kvType, tensor, c.v);
                if (bytes) {
                    add("ks", migraphx_shape_float_type, tokens, c.ks);
                    add("vs", migraphx_shape_float_type, tokens, c.vs);
                }
                if (cache) {
                    add("last", migraphx_shape_int32_type, {bh, 1}, last);
                    add("pastk", type, tensor, x.converted[0]);
                    add("pastv", type, tensor, x.converted[1]);
                }
                p->stream = x.stream;
                p->result = migraphx::shape{fp8 ? migraphx_shape_bf16_type : type, tensor};
                p->o = x.o;
                rows.push_back(makeRow(x.stream, refused.name, c.inputs, plan.file(),
                    [p] { return p->arguments(); },
                    [p](const migraphx::program_parameters& a) { p->program->run_async(a, p->stream); }));
                rows.back().fp16 = c.kind == GraphPlan::FP16;
                rows.back().affine = c.affine;
            }
        }
    }
}

}  // namespace e16
