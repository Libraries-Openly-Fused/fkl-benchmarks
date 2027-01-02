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

// Can cuDNN do a step beside the attention in one graph with it, on this GPU? The answer decides which form the rows cudnn_epilogue and cudnn_fp8dequant of e16_cudnn.cu have: two graphs, as now, or one.
// On compute capability 8.9 and 12.0 cuDNN 9.29 built no such graph (see e16_cudnn.cu). This program asks the same questions on any GPU. No row, no time.
//   attention            the attention alone, as in cudnn_sdpa. The control: it has to build, and its output is the reference of the others
//   attention_affine     o * a + b after the attention: the output of the attention is a virtual tensor in fp32, or (_bf16) in bf16
//   kv_fp8_attention     K and V in e4m3 with one fp32 scale per token, multiplied and converted to bf16 by a pointwise step, then the attention
// each with the implementation that cuDNN chooses itself (auto) and with the composite one, heuristics mode A and then its fallback, the first plan that builds. A graph that builds runs once, and its
// output is compared with the reference; the control itself is compared with four rows calculated on the CPU, and in every configuration the program proves that the comparison sees a missing a, b, or
// scale of K or V. What cuDNN refuses is printed once per message, as it says it. The last lines have the answers.
// It also writes cuDNN's own description of the GPU, e16_cudnn_device.json (CUDNN_ATTR_DEVICEPROP_JSON_REPRESENTATION). With E16_CUDNN_DEVICE=<such a file> it builds the graphs for that GPU and needs none.
// With a file whose deviceVer was changed by hand the answers are an indication, not a proof: only the GPU itself decides. The answers so far: e16_cudnn_fusion.md
// A "no" for kv_fp8_attention is only for this form, a pointwise step in the same graph. In another form, which this program does not ask for, the attention itself takes K and V in e4m3 with their scales
// (descale_k, descale_v): the row cudnn_fp8kv_bi_python of pytorch-attention/e16_baselines.py has it on the H200. cuDNN's Python engines have a kernel for it on 9.0, and none on 8.9 and 12.0.
// Environment: E16_CUDNN_DEVICE, E16_DIMS, E16_SEQS, E16_CAUSAL, E16_TOKENS, with E16's defaults.
#include <common/main.h>

#include "e16_library_common.h"

#include <cudnn.h>
#include <cudnn_frontend.h>

#include <map>
#include <memory>
#include <random>
#include <set>
#include <unordered_map>

namespace {

namespace fe = cudnn_frontend;
using Tensor = std::shared_ptr<fe::graph::Tensor_attributes>;
using Dims = std::vector<int64_t>;
enum : int64_t { UID_Q = 1, UID_K, UID_V, UID_O, UID_K8, UID_KS, UID_V8, UID_VS };
constexpr float A = 1.25f, B = 0.5f;
constexpr double LIMIT = 0.02;   // of the difference of a right output: the values are below 2, so it is a few roundings of bf16

struct Config {
    int d, seq, bh;
    bool causal;
    Dims dims() const { return {bh, 1, seq, d}; }
    Dims strides() const { return {static_cast<int64_t>(seq) * d, static_cast<int64_t>(seq) * d, d, 1}; }
};
struct Kind {
    std::string name;
    bool affine, fp8, bf16Between, composite;
};

// one graph, with cudnn-frontend's graph API as in e16_cudnn.cu. device: a described GPU, or nullptr for the one that is there. Its version goes into the graph before the attention, which copies it
std::shared_ptr<fe::graph::Graph> makeGraph(const Config& c, const Kind& kind, const std::shared_ptr<fe::DeviceProperties>& device, const int version) {
    auto graph = std::make_shared<fe::graph::Graph>();
    if (device) { graph->set_device_properties(device).set_sm_version(version); }
    graph->set_io_data_type(fe::DataType_t::BFLOAT16).set_intermediate_data_type(fe::DataType_t::FLOAT).set_compute_data_type(fe::DataType_t::FLOAT);
    const auto input = [&](const char* name, const int64_t uid, const Dims& dims, const Dims& strides, const fe::DataType_t type) {
        return graph->tensor(fe::graph::Tensor_attributes().set_name(name).set_uid(uid).set_dim(dims).set_stride(strides).set_data_type(type));
    };
    const auto step = [](const char* name, const fe::PointwiseMode_t mode) { return fe::graph::Pointwise_attributes().set_name(name).set_mode(mode).set_compute_data_type(fe::DataType_t::FLOAT); };
    const auto converted = [&](const char* name, const int64_t uid, const int64_t uidScales) {
        const Tensor x = input(name, uid, c.dims(), c.strides(), fe::DataType_t::FP8_E4M3);
        const Tensor scales = input((std::string(name) + "_scales").c_str(), uidScales, {c.bh, 1, c.seq, 1}, {c.seq, c.seq, 1, 1}, fe::DataType_t::FLOAT);
        const Tensor y = graph->pointwise(x, scales, step((std::string(name) + "_convert").c_str(), fe::PointwiseMode_t::MUL));
        y->set_dim(c.dims()).set_stride(c.strides()).set_data_type(fe::DataType_t::BFLOAT16);
        return y;
    };
    const Tensor q = input("Q", UID_Q, c.dims(), c.strides(), fe::DataType_t::BFLOAT16);
    const Tensor k = kind.fp8 ? converted("K8", UID_K8, UID_KS) : input("K", UID_K, c.dims(), c.strides(), fe::DataType_t::BFLOAT16);
    const Tensor v = kind.fp8 ? converted("V8", UID_V8, UID_VS) : input("V", UID_V, c.dims(), c.strides(), fe::DataType_t::BFLOAT16);
    auto attributes = fe::graph::SDPA_attributes().set_name("attention").set_generate_stats(false).set_attn_scale(1.f / std::sqrt(static_cast<float>(c.d)));
    if (c.causal) { attributes.set_diagonal_alignment(fe::DiagonalAlignment_t::TOP_LEFT).set_diagonal_band_right_bound(0); }
    if (kind.composite) { attributes.set_implementation(fe::AttentionImplementation_t::COMPOSITE); }
    Tensor o = graph->sdpa(q, k, v, attributes)[0];
    o->set_dim(c.dims()).set_stride(c.strides());
    if (kind.affine) {
        if (kind.bf16Between) { o->set_data_type(fe::DataType_t::BFLOAT16); }
        const Tensor product = graph->pointwise(o, graph->tensor(fe::graph::Tensor_attributes(A)), step("times_a", fe::PointwiseMode_t::MUL));
        o = graph->pointwise(product, graph->tensor(fe::graph::Tensor_attributes(B)), step("plus_b", fe::PointwiseMode_t::ADD));
        o->set_dim(c.dims()).set_stride(c.strides());
    }
    o->set_output(true).set_uid(UID_O).set_data_type(fe::DataType_t::BFLOAT16);
    return graph;
}

std::string text(fe::error_t e) {
    std::ostringstream s;
    s << e.get_code() << ": " << e.get_message();
    return s.str();
}

// "" when the graph is built, or the step that failed and cuDNN's message
std::string build(const std::shared_ptr<fe::graph::Graph>& graph, cudnnHandle_t handle) {
    const std::vector<fe::HeurMode_t> modes{fe::HeurMode_t::A, fe::HeurMode_t::FALLBACK};
    const std::pair<const char*, std::function<fe::error_t()>> steps[]{{"validate", [&] { return graph->validate(); }},
                                                                       {"build_operation_graph", [&] { return handle ? graph->build_operation_graph(handle) : graph->build_operation_graph(); }},
                                                                       {"create_execution_plans", [&] { return graph->create_execution_plans(modes); }},
                                                                       {"check_support", [&] { return graph->check_support(); }},
                                                                       {"build_plans", [&] { return graph->build_plans(fe::BuildPlanPolicy_t::HEURISTICS_CHOICE); }}};
    for (const auto& [name, run] : steps) {
        fe::error_t e = run();
        if (e.is_bad()) { return std::string(name) + " | " + text(e); }
    }
    return "";
}

void check(fe::error_t e, const std::string& what) {
    if (e.is_bad()) { throw std::runtime_error(what + ": " + text(e)); }
}

// random inputs for the largest configuration; every configuration reads the first values of them. V is not negative, so that an output is far from 0, and Q is large, so that the softmax prefers some
// keys: with an even softmax nobody sees missing scales of K. kd and vd: K and V in FP8, converted with their scales; ku and vu: without them, as in a wrong kernel
struct Data {
    std::vector<__nv_bfloat16> q, k, v, kd, vd, ku, vu;
    std::vector<uint8_t> k8, v8;
    std::vector<float> ks, vs;
    Data(const size_t n, const size_t tokens, const int d) : q(n), k(n), v(n), kd(n), vd(n), ku(n), vu(n), k8(n), v8(n), ks(tokens), vs(tokens) {
        std::minstd_rand random(16);
        const auto real = [&] { return static_cast<float>(random() % 65536) / 65536.f; };
        for (size_t i = 0; i < tokens; ++i) { ks[i] = 0.25f + 0.75f * real(); vs[i] = 0.25f + 0.75f * real(); }
        for (size_t i = 0; i < n; ++i) {
            q[i] = __float2bfloat16(16.f * real() - 8.f); k[i] = __float2bfloat16(2.f * real() - 1.f); v[i] = __float2bfloat16(real());
            const __nv_fp8_e4m3 kc(2.f * real() - 1.f), vc(real());
            k8[i] = kc.__x; v8[i] = vc.__x;
            kd[i] = __float2bfloat16(static_cast<float>(kc) * ks[i / d]); vd[i] = __float2bfloat16(static_cast<float>(vc) * vs[i / d]);
            ku[i] = __float2bfloat16(static_cast<float>(kc)); vu[i] = __float2bfloat16(static_cast<float>(vc));
        }
    }
};

template <typename T>
struct Upload {
    T* p{nullptr};
    Upload(const T* host, const size_t n) {
        FKLB_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&p), n * sizeof(T)));
        if (host) { FKLB_CUDA_CHECK(cudaMemcpy(p, host, n * sizeof(T), cudaMemcpyHostToDevice)); } else { FKLB_CUDA_CHECK(cudaMemset(p, 0, n * sizeof(T))); }
    }
    Upload(const Upload&) = delete;
    Upload& operator=(const Upload&) = delete;
    ~Upload() { cudaFree(p); }
};

std::vector<__nv_bfloat16> execute(const std::shared_ptr<fe::graph::Graph>& graph, cudnnHandle_t handle, std::unordered_map<int64_t, void*> pack, const size_t n) {
    int64_t bytes = 0;
    check(graph->get_workspace_size(bytes), "get_workspace_size");
    Upload<char> workspace(nullptr, std::max<int64_t>(bytes, 1));
    Upload<__nv_bfloat16> o(nullptr, n);
    pack[UID_O] = o.p;
    check(graph->execute(handle, pack, workspace.p), "execute");
    FKLB_CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<__nv_bfloat16> out(n);
    FKLB_CUDA_CHECK(cudaMemcpy(out.data(), o.p, n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    return out;
}

double largestDifference(const std::vector<__nv_bfloat16>& o, const std::vector<__nv_bfloat16>& ref, const float a, const float b) {
    double largest = 0.0;
    for (size_t i = 0; i < o.size(); ++i) { largest = fklb::maxKeepNaN(largest, std::abs(static_cast<double>(__bfloat162float(o[i])) - (static_cast<double>(__bfloat162float(ref[i])) * a + b))); }
    return largest;
}

// the largest difference to the attention calculated here, for the first and the last row of the first and the last head
double differenceToCpu(const Config& c, const std::vector<__nv_bfloat16>& q, const std::vector<__nv_bfloat16>& k, const std::vector<__nv_bfloat16>& v, const std::vector<__nv_bfloat16>& o) {
    double largest = 0.0;
    for (const int head : {0, c.bh - 1}) {
        const size_t first = static_cast<size_t>(head) * c.seq * c.d;
        for (const int row : {0, c.seq - 1}) {
            const int keys = c.causal ? row + 1 : c.seq;
            std::vector<double> p(keys, 0.0), sum(c.d, 0.0);
            double highest = -1e30, total = 0.0;
            for (int j = 0; j < keys; ++j) {
                for (int i = 0; i < c.d; ++i) { p[j] += static_cast<double>(__bfloat162float(q[first + static_cast<size_t>(row) * c.d + i])) * __bfloat162float(k[first + static_cast<size_t>(j) * c.d + i]); }
                p[j] /= std::sqrt(static_cast<double>(c.d));
                highest = std::max(highest, p[j]);
            }
            for (double& x : p) { x = std::exp(x - highest); total += x; }
            for (int j = 0; j < keys; ++j) { for (int i = 0; i < c.d; ++i) { sum[i] += p[j] / total * __bfloat162float(v[first + static_cast<size_t>(j) * c.d + i]); } }
            for (int i = 0; i < c.d; ++i) { largest = fklb::maxKeepNaN(largest, std::abs(sum[i] - __bfloat162float(o[first + static_cast<size_t>(row) * c.d + i]))); }
        }
    }
    return largest;
}

}  // namespace

int launch() {
    const std::string deviceFile = envString("E16_CUDNN_DEVICE", "");
    cudnnHandle_t handle = nullptr;
    auto device = std::make_shared<fe::DeviceProperties>();
    int version = 0;   // of the described GPU, 90 for compute capability 9.0: cudnn-frontend asks the GPU for it if nobody sets it
    std::cout << "cuDNN " << cudnnGetVersion() << ", ";
    if (deviceFile.empty()) {
        cudaDeviceProp prop;
        FKLB_CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
        if (cudnnCreate(&handle) != CUDNN_STATUS_SUCCESS) { throw std::runtime_error("cudnnCreate failed"); }
        std::cout << prop.name << ", compute capability " << prop.major << "." << prop.minor << std::endl;
        std::vector<uint8_t> description;
        check(device->set_device_id(0).build(), "the description of the GPU");
        check(device->serialize(description), "the description of the GPU");
        std::ofstream("e16_cudnn_device.json", std::ios::binary).write(reinterpret_cast<const char*>(description.data()), static_cast<std::streamsize>(description.size()));
    } else {
        std::ifstream file(deviceFile, std::ios::binary);
        const std::vector<uint8_t> description{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
        if (description.empty()) { throw std::runtime_error("cannot read " + deviceFile); }
        check(device->deserialize(description), "the description of the GPU in " + deviceFile);
        const std::string key = "\"deviceVer\":", content(description.begin(), description.end());
        const size_t at = content.find(key);
        version = at == std::string::npos ? 0 : std::atoi(content.c_str() + at + key.size()) / 10;
        if (version <= 0) { throw std::runtime_error("no deviceVer in " + deviceFile); }
        std::cout << "no GPU: the graphs are only built, for the GPU that " << deviceFile << " describes, compute capability " << version / 10 << "." << version % 10 << std::endl;
    }
    const std::vector<int> dims = envList("E16_DIMS", "64,128"), seqs = envList("E16_SEQS", "512,1024,2048,4096,8192"), causals = envList("E16_CAUSAL", "0,1");
    const int tokens = std::atoi(envString("E16_TOKENS", "262144").c_str());
    const std::vector<Kind> kinds{{"attention", false, false, false, false},
                                  {"attention, composite", false, false, false, true},
                                  {"attention_affine", true, false, false, false},
                                  {"attention_affine_bf16", true, false, true, false},
                                  {"attention_affine, composite", true, false, false, true},
                                  {"attention_affine_bf16, composite", true, false, true, true},
                                  {"kv_fp8_attention", false, true, false, false},
                                  {"kv_fp8_attention, composite", false, true, false, true}};
    std::map<std::string, std::vector<std::string>> refusals;   // graph and message -> configurations
    std::map<std::string, int> built, right;
    std::map<std::string, double> differences;
    std::map<std::string, std::set<std::string>> plans;
    int configs = 0;
    double seen[4]{1e30, 1e30, 1e30, 1e30};   // the smallest difference of an output without a, b, the scales of K, the scales of V
    for (const int d : dims) {
        std::unique_ptr<Data> data;
        if (handle) { data = std::make_unique<Data>(static_cast<size_t>(tokens) * d, tokens, d); }
        for (const int seq : seqs) {
            for (const int causal : causals) {
                const Config c{d, seq, tokens / seq, causal != 0};
                const std::string name = "D " + std::to_string(d) + " S " + std::to_string(seq) + (causal ? " causal" : "");
                const size_t n = static_cast<size_t>(c.bh) * seq * d, nTokens = static_cast<size_t>(c.bh) * seq;
                ++configs;
                std::vector<__nv_bfloat16> reference, referenceFp8;
                for (const Kind& kind : kinds) {
                    std::string failed;
                    std::shared_ptr<fe::graph::Graph> graph;
                    try {
                        graph = makeGraph(c, kind, handle ? nullptr : device, version);
                        failed = build(graph, handle);
                    } catch (const std::exception& e) { failed = std::string("an exception | ") + e.what(); }
                    if (!failed.empty()) { refusals[kind.name + " | " + failed].push_back(name); continue; }
                    ++built[kind.name];
                    std::string plan;
                    if (graph->get_plan_name(plan).is_good()) { plans[kind.name].insert(plan.substr(0, plan.find('_'))); }   // the engine of cuDNN
                    if (!handle || (reference.empty() && (kind.affine || kind.fp8))) { continue; }   // without a GPU, or without the control of this configuration, no output is checked
                    const Upload<__nv_bfloat16> q(data->q.data(), n);
                    double difference = 0.0;
                    if (kind.fp8) {
                        const Upload<uint8_t> k8(data->k8.data(), n), v8(data->v8.data(), n);
                        const Upload<float> ks(data->ks.data(), nTokens), vs(data->vs.data(), nTokens);
                        difference = largestDifference(execute(graph, handle, {{UID_Q, q.p}, {UID_K8, k8.p}, {UID_KS, ks.p}, {UID_V8, v8.p}, {UID_VS, vs.p}}, n), referenceFp8, 1.f, 0.f);
                    } else {
                        const Upload<__nv_bfloat16> k(data->k.data(), n), v(data->v.data(), n);
                        const std::vector<__nv_bfloat16> o = execute(graph, handle, {{UID_Q, q.p}, {UID_K, k.p}, {UID_V, v.p}}, n);
                        difference = kind.affine ? largestDifference(o, reference, A, B) : differenceToCpu(c, data->q, data->k, data->v, o);
                        if (reference.empty()) {   // the control: the reference of this configuration, and of the one with the converted K and V
                            const Upload<__nv_bfloat16> kd(data->kd.data(), n), vd(data->vd.data(), n), ku(data->ku.data(), n), vu(data->vu.data(), n);
                            reference = o;
                            referenceFp8 = execute(graph, handle, {{UID_Q, q.p}, {UID_K, kd.p}, {UID_V, vd.p}}, n);
                            difference = fklb::maxKeepNaN(difference, differenceToCpu(c, data->q, data->kd, data->vd, referenceFp8));
                            const double missing[]{largestDifference(reference, reference, A, 0.f), largestDifference(reference, reference, 1.f, B),
                                                   largestDifference(execute(graph, handle, {{UID_Q, q.p}, {UID_K, ku.p}, {UID_V, vd.p}}, n), referenceFp8, 1.f, 0.f),
                                                   largestDifference(execute(graph, handle, {{UID_Q, q.p}, {UID_K, kd.p}, {UID_V, vu.p}}, n), referenceFp8, 1.f, 0.f)};
                            for (int i = 0; i < 4; ++i) { seen[i] = std::min(seen[i], missing[i]); }
                            if (!(*std::min_element(missing, missing + 4) > 3.0 * LIMIT)) { throw std::runtime_error("the comparison would not see a missing step"); }
                        }
                    }
                    differences[kind.name] = fklb::maxKeepNaN(differences[kind.name], difference);
                    right[kind.name] += difference < LIMIT;
                }
            }
        }
    }
    for (const auto& [what, where] : refusals) { std::cout << "\nREFUSED in " << where.size() << " of " << configs << " configurations (" << where.front() << (where.size() > 1 ? " ..." : "") << "): " << what << std::endl; }
    std::cout << "\nANSWERS, " << configs << " configurations" << std::endl;
    for (const Kind& kind : kinds) {
        std::cout << "  " << kind.name << ": built " << built[kind.name];
        for (const std::string& engine : plans[kind.name]) { std::cout << " " << engine; }
        if (handle && built[kind.name] > 0) { std::cout << ", right output " << right[kind.name] << " (largest difference " << differences[kind.name] << ")"; }
        std::cout << std::endl;
    }
    if (handle) {
        std::cout << "  the comparison (limit " << LIMIT << ") sees an output without a: " << seen[0] << ", without b: " << seen[1] << ", without the scales of K: " << seen[2] << ", without those of V: " << seen[3]
                  << " (the smallest difference of all configurations)" << std::endl;
        cudnnDestroy(handle);
    }
    return built["attention"] == configs ? 0 : 1;   // without the control the answers say nothing
}
