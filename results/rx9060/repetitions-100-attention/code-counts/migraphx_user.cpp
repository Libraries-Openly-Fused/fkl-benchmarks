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

// The code of a user of MIGraphX for the three parts of the attention table, written without the helper functions of attention-rocm/e16_rocm_migraphx_graphs.h, only to count its statements (counts.csv).
// main() shows that they are the graphs of the rows: the output of each one has the same bytes as the one of the file that the row `migraphx`, `migraphx_epilogue` or `migraphx_fp8kv` loads.
//   migraphx_user <Q> <K> <V> <K in e4m3> <V in e4m3> <scales of K> <scales of V> <file of migraphx> <file of migraphx_epilogue> <file of migraphx_fp8kv>     (raw files: D 64, S 512, 512 heads)
#include <migraphx/migraphx.hpp>

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <vector>

using migraphx::operation, migraphx::shape, migraphx::argument;

void attention(void* q, void* k, void* v, void* o, const size_t bh, const size_t s, const size_t d, const bool tuned, hipStream_t stream) {
    migraphx::program p;
    migraphx::module m = p.get_main_module();
    const shape tensor{migraphx_shape_bf16_type, {bh, s, d}};
    const int bf16 = migraphx_shape_bf16_type - migraphx_shape_bool_type;   // the options count the types from bool = 0
    const auto qi = m.add_parameter("q", tensor);
    const auto ki = m.add_parameter("k", tensor);
    const auto vi = m.add_parameter("v", tensor);
    const auto kt = m.add_instruction(operation("transpose", "{permutation: [0,2,1]}"), {ki});
    const auto dot = m.add_instruction(operation("dot"), {qi, kt});
    const float scale = 1.f / std::sqrt(static_cast<float>(d));
    const auto number = m.add_instruction(operation("convert", "{target_type: %d}", bf16), {m.add_literal(shape{migraphx_shape_float_type, {1}}, &scale)});
    const auto scales = m.add_instruction(operation("multibroadcast", "{out_lens: [%zu,%zu,%zu]}", bh, s, s), {number});
    const auto scores = m.add_instruction(operation("mul"), {dot, scales});
    const auto weights = m.add_instruction(operation("softmax", "{axis: 2}"), {scores});
    m.add_return({m.add_instruction(operation("dot"), {weights, vi})});
    migraphx::compile_options options;
    options.set_offload_copy(false);
    options.set_exhaustive_tune_flag(tuned);   // only the rows *_tuned
    p.compile(migraphx::target("gpu"), options);
    migraphx::program_parameters a;
    a.add("q", argument(tensor, q));
    a.add("k", argument(tensor, k));
    a.add("v", argument(tensor, v));
    a.add("main:#output_0", argument(tensor, o));
    p.run_async(a, stream);
}

void attentionThenAffine(void* q, void* k, void* v, void* o, const size_t bh, const size_t s, const size_t d, const float mulBy, const float add, const bool tuned, hipStream_t stream) {
    migraphx::program p;
    migraphx::module m = p.get_main_module();
    const shape tensor{migraphx_shape_bf16_type, {bh, s, d}};
    const int bf16 = migraphx_shape_bf16_type - migraphx_shape_bool_type;   // the options count the types from bool = 0
    const int fp32 = migraphx_shape_float_type - migraphx_shape_bool_type;
    const auto qi = m.add_parameter("q", tensor);
    const auto ki = m.add_parameter("k", tensor);
    const auto vi = m.add_parameter("v", tensor);
    const auto kt = m.add_instruction(operation("transpose", "{permutation: [0,2,1]}"), {ki});
    const auto dot = m.add_instruction(operation("dot"), {qi, kt});
    const float scale = 1.f / std::sqrt(static_cast<float>(d));
    const auto number = m.add_instruction(operation("convert", "{target_type: %d}", bf16), {m.add_literal(shape{migraphx_shape_float_type, {1}}, &scale)});
    const auto scales = m.add_instruction(operation("multibroadcast", "{out_lens: [%zu,%zu,%zu]}", bh, s, s), {number});
    const auto scores = m.add_instruction(operation("mul"), {dot, scales});
    const auto weights = m.add_instruction(operation("softmax", "{axis: 2}"), {scores});
    const auto result = m.add_instruction(operation("convert", "{target_type: %d}", fp32), {m.add_instruction(operation("dot"), {weights, vi})});
    const auto a1 = m.add_instruction(operation("multibroadcast", "{out_lens: [%zu,%zu,%zu]}", bh, s, d), {m.add_literal(shape{migraphx_shape_float_type, {1}}, &mulBy)});
    const auto b1 = m.add_instruction(operation("multibroadcast", "{out_lens: [%zu,%zu,%zu]}", bh, s, d), {m.add_literal(shape{migraphx_shape_float_type, {1}}, &add)});
    const auto product = m.add_instruction(operation("mul"), {result, a1});
    const auto sum = m.add_instruction(operation("add"), {product, b1});
    m.add_return({m.add_instruction(operation("convert", "{target_type: %d}", bf16), {sum})});
    migraphx::compile_options options;
    options.set_offload_copy(false);
    options.set_exhaustive_tune_flag(tuned);   // only the rows *_tuned
    p.compile(migraphx::target("gpu"), options);
    migraphx::program_parameters a;
    a.add("q", argument(tensor, q));
    a.add("k", argument(tensor, k));
    a.add("v", argument(tensor, v));
    a.add("main:#output_0", argument(tensor, o));
    p.run_async(a, stream);
}

void dequantizeThenAttention(void* q, void* k, void* v, void* ks, void* vs, void* o, const size_t bh, const size_t s, const size_t d, const bool tuned, hipStream_t stream) {
    migraphx::program p;
    migraphx::module m = p.get_main_module();
    const shape tensor{migraphx_shape_bf16_type, {bh, s, d}};
    const int bf16 = migraphx_shape_bf16_type - migraphx_shape_bool_type;   // the options count the types from bool = 0
    const shape bytes{migraphx_shape_fp8e4m3fn_type, {bh, s, d}};
    const shape tokens{migraphx_shape_float_type, {bh, s, 1}};
    const auto qi = m.add_parameter("q", tensor);
    const auto k8 = m.add_parameter("k", bytes);
    const auto v8 = m.add_parameter("v", bytes);
    const auto kScales = m.add_instruction(operation("multibroadcast", "{out_lens: [%zu,%zu,%zu]}", bh, s, d), {m.add_parameter("ks", tokens)});
    const auto vScales = m.add_instruction(operation("multibroadcast", "{out_lens: [%zu,%zu,%zu]}", bh, s, d), {m.add_parameter("vs", tokens)});
    const auto kf = m.add_instruction(operation("dequantizelinear"), {k8, kScales});
    const auto vf = m.add_instruction(operation("dequantizelinear"), {v8, vScales});
    const auto ki = m.add_instruction(operation("convert", "{target_type: %d}", bf16), {kf});
    const auto vi = m.add_instruction(operation("convert", "{target_type: %d}", bf16), {vf});
    const auto kt = m.add_instruction(operation("transpose", "{permutation: [0,2,1]}"), {ki});
    const auto dot = m.add_instruction(operation("dot"), {qi, kt});
    const float scale = 1.f / std::sqrt(static_cast<float>(d));
    const auto number = m.add_instruction(operation("convert", "{target_type: %d}", bf16), {m.add_literal(shape{migraphx_shape_float_type, {1}}, &scale)});
    const auto scales = m.add_instruction(operation("multibroadcast", "{out_lens: [%zu,%zu,%zu]}", bh, s, s), {number});
    const auto scores = m.add_instruction(operation("mul"), {dot, scales});
    const auto weights = m.add_instruction(operation("softmax", "{axis: 2}"), {scores});
    m.add_return({m.add_instruction(operation("dot"), {weights, vi})});
    migraphx::compile_options options;
    options.set_offload_copy(false);
    options.set_exhaustive_tune_flag(tuned);   // only the rows *_tuned
    p.compile(migraphx::target("gpu"), options);
    migraphx::program_parameters a;
    a.add("q", argument(tensor, q));
    a.add("k", argument(bytes, k));
    a.add("v", argument(bytes, v));
    a.add("ks", argument(tokens, ks));
    a.add("vs", argument(tokens, vs));
    a.add("main:#output_0", argument(tensor, o));
    p.run_async(a, stream);
}

// ---- Not counted: the check against the files of the rows
constexpr size_t BH = 512, S = 512, D = 64;

void check(const bool ok, const char* what) { if (!ok) { throw std::runtime_error(what); } }

void* onGpu(const char* file, const size_t bytes) {
    std::vector<char> host(bytes);
    std::ifstream f(file, std::ios::binary);
    check(static_cast<bool>(f.read(host.data(), static_cast<std::streamsize>(bytes))), file);
    void* p = nullptr;
    check(hipMalloc(&p, bytes) == hipSuccess && hipMemcpy(p, host.data(), bytes, hipMemcpyHostToDevice) == hipSuccess, "hipMalloc or hipMemcpy");
    return p;
}

int main(int argc, char** argv) try {
    check(argc == 11, "see the first lines of migraphx_user.cpp");
    const size_t n = BH * S * D;
    void *q = onGpu(argv[1], 2 * n), *k = onGpu(argv[2], 2 * n), *v = onGpu(argv[3], 2 * n), *k8 = onGpu(argv[4], n), *v8 = onGpu(argv[5], n), *ks = onGpu(argv[6], BH * S * 4), *vs = onGpu(argv[7], BH * S * 4), *o = nullptr;
    hipStream_t stream;
    check(hipMalloc(&o, 2 * n) == hipSuccess && hipStreamCreate(&stream) == hipSuccess, "hipMalloc or hipStreamCreate");
    int different = 0;
    for (int row = 0; row < 3; ++row) {
        std::vector<char> out[2] = {std::vector<char>(2 * n), std::vector<char>(2 * n)};
        for (int from = 0; from < 2; ++from) {
            check(hipMemset(o, 0, 2 * n) == hipSuccess, "hipMemset");
            if (from == 0) {
                if (row == 0) { attention(q, k, v, o, BH, S, D, false, stream); }
                else if (row == 1) { attentionThenAffine(q, k, v, o, BH, S, D, 1.25f, 0.5f, false, stream); }
                else { dequantizeThenAttention(q, k8, v8, ks, vs, o, BH, S, D, false, stream); }
            } else {
                static std::vector<migraphx::program> kept;   // until the end: the call is asynchronous
                kept.push_back(migraphx::load(argv[8 + row]));
                const auto type = row == 2 ? migraphx_shape_fp8e4m3fn_type : migraphx_shape_bf16_type;
                migraphx::program_parameters a;
                a.add("q", argument(shape{migraphx_shape_bf16_type, {BH, S, D}}, q));
                a.add("k", argument(shape{type, {BH, S, D}}, row == 2 ? k8 : k));
                a.add("v", argument(shape{type, {BH, S, D}}, row == 2 ? v8 : v));
                if (row == 2) {
                    a.add("ks", argument(shape{migraphx_shape_float_type, {BH, S, 1}}, ks));
                    a.add("vs", argument(shape{migraphx_shape_float_type, {BH, S, 1}}, vs));
                }
                a.add("main:#output_0", argument(shape{migraphx_shape_bf16_type, {BH, S, D}}, o));
                kept.back().run_async(a, stream);
            }
            check(hipStreamSynchronize(stream) == hipSuccess && hipMemcpy(out[from].data(), o, 2 * n, hipMemcpyDeviceToHost) == hipSuccess, "hipStreamSynchronize or hipMemcpy");
        }
        size_t zeros = 0;
        for (const char c : out[0]) { zeros += c == 0; }
        const bool same = out[0] == out[1];
        different += !same;
        std::printf("%s: %s, %zu bytes, %zu of them zero\n", argv[8 + row], same ? "the same bytes" : "DIFFERENT", out[0].size(), zeros);
    }
    return different;
} catch (const std::exception& e) {
    std::fprintf(stderr, "stopped: %s\n", e.what());
    return 1;
}
