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

// The graphs of E16's rows for MIGraphX (AMD's graph compiler), written with its C++ interface, and the files with the compiled programs. No HIP and no FKL here.
//   NONE         dot, mul (1/sqrt(D)), softmax, dot
//   MATRIX       the same with where(greater(column, row), -inf, score): MIGraphX makes a finished S x S matrix of the condition, and its kernel computes every score
//   KV_CACHE     the graph that MIGraphX's own GroupQueryAttention writes (src/onnx/parse_group_query_attention.cpp at rocm-10.2): K and V are first written into the buffers of a KV cache
//                (concat_past_present; the other rows do not have this work), and its compiler then knows that the mask is causal and skips the scores above the diagonal
// The affine step and the conversion of K and V (int8 or e4m3 with one fp32 scale per token) are operators of the same graph. Which of them become one kernel is MIGraphX's decision.
#pragma once

#include <migraphx/migraphx.hpp>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace e16 {

struct GraphPlan {
    enum Mask { NONE, MATRIX, KV_CACHE };
    enum Kind { BF16, FP16, FP8, INT8_KV, FP8_KV };
    Kind kind;
    size_t d, s, bh;
    Mask mask;
    bool affine;
    float a, b;            // the affine step
    float scoreScale, outputScale;   // FP8: scale of Q x scale of K, scale of V (constants of the graph)
    enum Compiled { OWN, TUNED, INPUT_FUSION };
    Compiled how;          // MIGraphX's own choices; after its exhaustive tuning, which times its candidates on the GPU while it compiles; own choices with MIGRAPHX_ENABLE_MLIR_INPUT_FUSION=1

    std::string file() const {   // the constants are in the name, because they are in the program
        static const char* const kinds[] = {"bf16", "fp16", "fp8", "int8kv", "fp8kv"};
        static const char* const masks[] = {"", "_causal", "_causal-kvcache"};
        char constants[96] = "";
        if (affine) { std::snprintf(constants, sizeof(constants), "_affine%.9g_%.9g", a, b); }
        if (kind == FP8) { std::snprintf(constants, sizeof(constants), "_scales%.9g_%.9g", scoreScale, outputScale); }
        return std::string(kinds[kind]) + "_d" + std::to_string(d) + "_s" + std::to_string(s) + "_bh" + std::to_string(bh) + masks[mask] + constants + (how == TUNED ? "_tuned" : how == INPUT_FUSION ? "_inputfusion" : "") + ".mxr";
    }
};

class GraphWriter {
    using I = migraphx::instruction;
    const GraphPlan& g;
    migraphx::module m;
    migraphx_shape_datatype_t type;   // of Q and of the products
    std::vector<size_t> tensor, scores;

    static std::string dims(const std::vector<size_t>& v) {
        std::string t;
        for (const size_t x : v) { t += (t.empty() ? "[" : ",") + std::to_string(x); }
        return t + "]";
    }
    I op(const char* name, const std::string& options, const migraphx::instructions& in) { return m.add_instruction(options.empty() ? migraphx::operation(name) : migraphx::operation(name, options.c_str()), in); }
    I wide(const I x, const std::vector<size_t>& to) { return op("multibroadcast", "{out_lens: " + dims(to) + "}", {x}); }
    I convert(const I x, const migraphx_shape_datatype_t to) { return op("convert", "{target_type: " + std::to_string(static_cast<int>(to) - TYPE_OFFSET) + "}", {x}); }
    I number(const float value, const migraphx_shape_datatype_t t, const std::vector<size_t>& to) {   // rounded to the nearest value of the type
        uint32_t bits;
        std::memcpy(&bits, &value, 4);
        if (t == migraphx_shape_half_type) {
            const _Float16 h = static_cast<_Float16>(value);
            std::memcpy(&bits, &h, 2);
        } else if (t == migraphx_shape_bf16_type) {
            const uint32_t rest = bits & 0xffffu, odd = (bits >> 16) & 1u;
            bits = (bits >> 16) + (rest > 0x8000u || (rest == 0x8000u && odd) ? 1u : 0u);
        }
        return wide(m.add_literal(migraphx::shape{t, {1}}, reinterpret_cast<const char*>(&bits)), to);
    }
    I range() {
        std::vector<int32_t> r(g.s);
        for (size_t i = 0; i < g.s; ++i) { r[i] = static_cast<int32_t>(i); }
        return m.add_literal(migraphx::shape{migraphx_shape_int32_type, {g.s}}, reinterpret_cast<const char*>(r.data()));
    }

public:
    // operator options count the types from bool = 0, the C interface from tuple = 0
    static constexpr int TYPE_OFFSET = static_cast<int>(migraphx_shape_bool_type);

    GraphWriter(const GraphPlan& plan, migraphx::program& p)
        : g(plan), m(p.get_main_module()), type(plan.kind == GraphPlan::FP16 ? migraphx_shape_half_type : plan.kind == GraphPlan::FP8 ? migraphx_shape_fp8e4m3fn_type : migraphx_shape_bf16_type) {
        const bool cache = g.mask == GraphPlan::KV_CACHE;
        tensor = cache ? std::vector<size_t>{g.bh, 1, g.s, g.d} : std::vector<size_t>{g.bh, g.s, g.d};
        scores = cache ? std::vector<size_t>{g.bh, 1, g.s, g.s} : std::vector<size_t>{g.bh, g.s, g.s};
        const bool bytes = g.kind == GraphPlan::INT8_KV || g.kind == GraphPlan::FP8_KV;
        const auto kvType = g.kind == GraphPlan::INT8_KV ? migraphx_shape_int8_type : g.kind == GraphPlan::FP8_KV ? migraphx_shape_fp8e4m3fn_type : type;
        const I q = m.add_parameter("q", migraphx::shape{type, tensor});
        I kv[2] = {m.add_parameter("k", migraphx::shape{kvType, tensor}), m.add_parameter("v", migraphx::shape{kvType, tensor})};
        if (bytes) {   // value x scale of its token in fp32, then to bf16
            for (int t = 0; t < 2; ++t) {
                const std::vector<size_t> tokens = cache ? std::vector<size_t>{g.bh, 1, g.s, 1} : std::vector<size_t>{g.bh, g.s, 1};
                const I scale = wide(m.add_parameter(t == 0 ? "ks" : "vs", migraphx::shape{migraphx_shape_float_type, tokens}), tensor);
                kv[t] = convert(op("dequantizelinear", "", {kv[t], scale}), type);
            }
        }
        if (cache) {
            const I last = m.add_parameter("last", migraphx::shape{migraphx_shape_int32_type, {g.bh, 1}});   // S - 1 for every head
            for (int t = 0; t < 2; ++t) { kv[t] = op("concat_past_present", "{kv_num_heads: 1}", {kv[t], last, m.add_parameter(t == 0 ? "pastk" : "pastv", migraphx::shape{type, tensor})}); }
            write(q, kv[0], kv[1], &last);
        } else {
            write(q, kv[0], kv[1], nullptr);
        }
    }

private:
    void write(const I q, const I k, const I v, const I* last) {
        const bool fp8 = g.kind == GraphPlan::FP8;
        const char* const product = fp8 ? "quant_dot" : "dot";   // quant_dot: e4m3 x e4m3 -> fp32
        const auto scoreType = fp8 ? migraphx_shape_float_type : type;
        const std::string transposed = last != nullptr ? "{permutation: [0,1,3,2]}" : "{permutation: [0,2,1]}", axis = last != nullptr ? "{axis: 3}" : "{axis: 2}";
        I x = op(product, "", {q, op("transpose", transposed, {k})});
        x = op("mul", "", {x, number((fp8 ? g.scoreScale : 1.f) / std::sqrt(static_cast<float>(g.d)), scoreType, scores)});
        const float inf = std::numeric_limits<float>::infinity();
        if (g.mask != GraphPlan::NONE) {
            const I column = wide(range(), scores), row = wide(op("reshape", "{dims: [" + std::to_string(g.s) + ",1]}", {range()}), scores);
            x = op("where", "", {convert(op("greater", "", {column, row}), migraphx_shape_bool_type), number(-inf, scoreType, scores), x});
            if (last != nullptr) {   // the tokens of the cache that are not there yet: none
                const I end = wide(op("reshape", "{dims: [" + std::to_string(g.bh) + ",1,1,1]}", {*last}), scores);
                x = op("where", "", {convert(op("greater", "", {column, end}), migraphx_shape_bool_type), number(-inf, scoreType, scores), x});
            }
        }
        x = op("softmax", axis, {x});
        if (fp8) { x = op("quantizelinear", "{out_type: " + std::to_string(static_cast<int>(migraphx_shape_fp8e4m3fn_type) - TYPE_OFFSET) + "}", {x, number(1.f / 256, migraphx_shape_float_type, scores)}); }
        x = op(product, "", {x, v});
        if (fp8) { x = convert(op("mul", "", {x, number(g.outputScale / 256, migraphx_shape_float_type, tensor)}), migraphx_shape_bf16_type); }
        if (g.affine) {   // in fp32, as in the other rows
            x = convert(x, migraphx_shape_float_type);
            x = op("add", "", {op("mul", "", {x, number(g.a, migraphx_shape_float_type, tensor)}), number(g.b, migraphx_shape_float_type, tensor)});
            x = convert(x, type);
        }
        m.add_return({x});
    }
};

inline migraphx::program compiledGraph(const GraphPlan& plan) {
    if (plan.how == GraphPlan::INPUT_FUSION) { setenv("MIGRAPHX_ENABLE_MLIR_INPUT_FUSION", "1", 1); }   // read once by MIGraphX: one process per graph
    migraphx::program p;
    GraphWriter(plan, p);
    migraphx::compile_options options;
    options.set_offload_copy(false);   // the buffers are on the GPU
    options.set_exhaustive_tune_flag(plan.how == GraphPlan::TUNED);
    p.compile(migraphx::target("gpu"), options);
    return p;
}

inline std::string outputName(const migraphx::program& p) {
    for (const char* name : p.get_parameter_shapes().names()) { if (std::strstr(name, "output") != nullptr) { return name; } }
    throw std::runtime_error("a program of MIGraphX has no output parameter");
}

}  // namespace e16
