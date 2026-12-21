// E16-COMPOSE cuDNN probe (scratch only, not a record, not in fkl-benchmarks; coordinator 2026-12-21): which cuDNN graphs build and run on this GPU, built
// once against cuDNN 9.24.0 (venv-torch) and once against cuDNN 9.29.0 (venv-xlib-jax), both through cudnn-frontend v1.35.1 (deps/, commit 9fcfa0e8).
// Per configuration (probe_common.h): (1) "sdpa": the bf16 SDPA graph (BHSD = (BH, 1, S, D) contiguous, scale 1/sqrt(D), causal = top-left diagonal, no stats);
// (2) "affine": the pointwise graph o * 1.25 + 0.5 (bf16 in, bf16 out, fp32 compute); (3) "dequant": the pointwise graph e4m3 x fp32 per-token scale -> bf16,
// executed for K and then V. For PROBE_INFO configurations only (information): (4) "sdpa_affine_fused": the affine graph after the SDPA in one graph;
// (5) "sdpa_fp8kv_fused": the dequant graphs of K and V before the SDPA in one graph; (6) "dequant_kv_one_graph": K and V in one pointwise graph; (7) once,
// the deprecated legacy cudnnOpTensor for the affine step and for the dequant step (information only: deprecated, not for the rows).
// Run 2 (after run 1 of 2026-12-21 15:44, where cuDNN's runtime-fusion engine 1 refused the pointwise graphs with "tensor_desc->getDimA()[1] == 1"): the same
// memory described in two more layouts for the pointwise graphs ("_cl": dims (BH, D, S, 1), strides (S D, 1, D, 1), D as the channel dimension, channels last;
// "_tok": dims (BH S, D, 1, 1), strides (D, 1, 1, 1); the scales (BH, 1, S, 1) / (BH S, 1, 1, 1)), and the fused epilogue with the SDPA output declared bf16
// ("sdpa_affine_fused_bf16o"; run 1 left it at the fp32 intermediate type). PROBE_GRAPHS selects the kinds (default: run 1's set).
// Each graph is built step by step (validate, build_operation_graph, create_execution_plans with heuristics mode A, check_support, build_plans); a failed
// step is recorded with cuDNN's message verbatim, and the graph is then built again with modes A and FALLBACK. A built graph is executed once and checked
// (SDPA: max and mean absolute error against E16's fp32 reference of two heads; pointwise: bitwise against the host), its call is captured into a CUDA graph
// for its kernels, and a development time per call is taken (20 calls between two events; not a record value).
// Run 4 (coordinator 2026-12-21, after run 3: every SDPA so far used the frontend's default AttentionImplementation_t::AUTO, which selected UNIFIED; the fp32-O
// refusal names the COMPOSITE implementation): PROBE_GRAPHS=composite builds, in every configuration, the SDPA graphs with set_implementation(COMPOSITE):
// "sdpa_composite" (plain SDPA, the reference), "sdpa_affine_fused_bf16o_composite" (the epilogue in one graph, O declared bf16), "sdpa_affine_fused_composite"
// (the same with O at the fp32 intermediate type) and "sdpa_fp8kv_fused_composite" (the e4m3 K and V dequantisation before the SDPA in one graph). An exception
// thrown while the graph is constructed is recorded as the step "graph_construction" (it would otherwise stop the probe). The source of runs 2 and 3 is
// probe_cudnn.run2-3.cu (run 1: probe_cudnn.run1.cu).
#include "probe_common.h"

#include <cudnn.h>
#include <cudnn_frontend.h>
#include <dlfcn.h>
#include <nvrtc.h>

#include <fstream>
#include <memory>
#include <unordered_map>

namespace fe = cudnn_frontend;
using namespace probe;
using GraphP = std::shared_ptr<fe::graph::Graph>;
using TensorP = std::shared_ptr<fe::graph::Tensor_attributes>;

namespace {

constexpr float EPI_A = 1.25f, EPI_B = 0.5f;
enum Uid : int64_t { U_Q = 1, U_K, U_V, U_O, U_K8, U_KS, U_V8, U_VS, U_X, U_Y, U_Y2 };

std::ofstream csv;

struct Row {
    std::string graph, cfg, heur, failedStep, msg, plan, exec, bitwise;
    int64_t ws{-1};
    double buildS{0}, maxErr{NAN}, meanErr{NAN}, ms{NAN};
    Facts facts;
};

void emit(const Row& r) {
    csv << q(r.graph) << "," << q(r.cfg) << "," << q(r.heur) << "," << q(r.failedStep.empty() ? "built" : r.failedStep) << "," << q(r.msg) << "," << q(r.plan) << "," << r.ws << ","
        << r.buildS << "," << q(r.exec) << "," << r.maxErr << "," << r.meanErr << "," << q(r.bitwise) << "," << r.facts.kernels << "," << q(r.facts.text) << "," << r.ms << "\n";
    csv.flush();
    std::cout << "== " << r.graph << " | " << r.cfg << " | heuristics " << r.heur << " | " << (r.failedStep.empty() ? "built" : "FAILED at " + r.failedStep) << " | build " << r.buildS << " s";
    if (!r.failedStep.empty()) { std::cout << "\n   cuDNN message (verbatim): " << r.msg; }
    if (r.failedStep.empty()) {
        std::cout << "\n   plan " << r.plan << ", workspace " << r.ws << " B, execute: " << (r.exec.empty() ? "ok" : r.exec) << ", max err " << r.maxErr << ", mean err " << r.meanErr
                  << (r.bitwise.empty() ? "" : ", " + r.bitwise) << ", kernels " << r.facts.kernels << ", dev ms/call " << r.ms << "\n   kernels: " << r.facts.text;
    }
    std::cout << std::endl;
}

// the layouts of the pointwise graphs (the SDPA graphs are always BHSD): the same memory, (BH, S, D) contiguous
enum Layout { L_BHSD = 0, L_CL = 1, L_TOK = 2 };
const char* layoutTag(const Layout l) { return l == L_BHSD ? "" : (l == L_CL ? "_cl" : "_tok"); }
std::vector<int64_t> dims4(const Config& c, const Layout l = L_BHSD) {
    const int64_t tokens = static_cast<int64_t>(c.bh) * c.seq;
    return l == L_BHSD ? std::vector<int64_t>{c.bh, 1, c.seq, c.d} : (l == L_CL ? std::vector<int64_t>{c.bh, c.d, c.seq, 1} : std::vector<int64_t>{tokens, c.d, 1, 1});
}
std::vector<int64_t> strides4(const Config& c, const Layout l = L_BHSD) {
    const int64_t sd = static_cast<int64_t>(c.seq) * c.d;
    return l == L_BHSD ? std::vector<int64_t>{sd, sd, c.d, 1} : (l == L_CL ? std::vector<int64_t>{sd, 1, c.d, 1} : std::vector<int64_t>{c.d, 1, 1, 1});
}
std::vector<int64_t> sdims(const Config& c, const Layout l = L_BHSD) {
    return l == L_TOK ? std::vector<int64_t>{static_cast<int64_t>(c.bh) * c.seq, 1, 1, 1} : std::vector<int64_t>{c.bh, 1, c.seq, 1};
}
std::vector<int64_t> sstrides(const Config& c, const Layout l = L_BHSD) {
    return l == L_BHSD ? std::vector<int64_t>{c.seq, c.seq, 1, 1} : (l == L_CL ? std::vector<int64_t>{c.seq, 1, 1, 1} : std::vector<int64_t>{1, 1, 1, 1});
}

GraphP newGraph() {
    auto g = std::make_shared<fe::graph::Graph>();
    g->set_io_data_type(fe::DataType_t::BFLOAT16).set_intermediate_data_type(fe::DataType_t::FLOAT).set_compute_data_type(fe::DataType_t::FLOAT);
    return g;
}

TensorP input(const GraphP& g, const char* name, const int64_t uid, const std::vector<int64_t>& d, const std::vector<int64_t>& s, const fe::DataType_t type) {
    return g->tensor(fe::graph::Tensor_attributes().set_name(name).set_uid(uid).set_dim(d).set_stride(s).set_data_type(type));
}

fe::graph::Pointwise_attributes pw(const char* name, const fe::PointwiseMode_t mode) {
    return fe::graph::Pointwise_attributes().set_name(name).set_mode(mode).set_compute_data_type(fe::DataType_t::FLOAT);
}

// e4m3 x per-token scale -> bf16 (virtual when out is false)
TensorP dequant(const GraphP& g, const Config& c, const char* name, const int64_t uidX, const int64_t uidS, const int64_t uidOut, const Layout l = L_BHSD) {
    const TensorP x = input(g, (std::string(name) + "8").c_str(), uidX, dims4(c, l), strides4(c, l), fe::DataType_t::FP8_E4M3);
    const TensorP s = input(g, (std::string(name) + "S").c_str(), uidS, sdims(c, l), sstrides(c, l), fe::DataType_t::FLOAT);
    const TensorP y = g->pointwise(x, s, pw((std::string("dequant_") + name).c_str(), fe::PointwiseMode_t::MUL));
    y->set_dim(dims4(c, l)).set_stride(strides4(c, l)).set_data_type(fe::DataType_t::BFLOAT16);
    if (uidOut > 0) { y->set_output(true).set_uid(uidOut); }
    return y;
}

TensorP affine(const GraphP& g, const TensorP& x) {
    const TensorP m = g->pointwise(x, g->tensor(fe::graph::Tensor_attributes(EPI_A)), pw("mul_a", fe::PointwiseMode_t::MUL));
    return g->pointwise(m, g->tensor(fe::graph::Tensor_attributes(EPI_B)), pw("add_b", fe::PointwiseMode_t::ADD));
}

GraphP sdpaGraph(const Config& c, const bool epilogue, const bool fp8Prologue, const bool bf16O = false, const bool composite = false) {
    GraphP g = newGraph();
    const TensorP qt = input(g, "Q", U_Q, dims4(c), strides4(c), fe::DataType_t::BFLOAT16);
    const TensorP kt = fp8Prologue ? dequant(g, c, "K", U_K8, U_KS, 0) : input(g, "K", U_K, dims4(c), strides4(c), fe::DataType_t::BFLOAT16);
    const TensorP vt = fp8Prologue ? dequant(g, c, "V", U_V8, U_VS, 0) : input(g, "V", U_V, dims4(c), strides4(c), fe::DataType_t::BFLOAT16);
    auto opts = fe::graph::SDPA_attributes().set_name("sdpa").set_generate_stats(false).set_attn_scale(1.f / std::sqrt(static_cast<float>(c.d)));
    if (c.causal) { opts.set_diagonal_alignment(fe::DiagonalAlignment_t::TOP_LEFT).set_diagonal_band_right_bound(0); }
    if (composite) { opts.set_implementation(fe::AttentionImplementation_t::COMPOSITE); }
    auto [ot, stats] = g->sdpa(qt, kt, vt, opts);
    (void)stats;
    if (epilogue) {
        ot->set_dim(dims4(c)).set_stride(strides4(c));
        if (bf16O) { ot->set_data_type(fe::DataType_t::BFLOAT16); }
        const TensorP y = affine(g, ot);
        y->set_output(true).set_uid(U_O).set_dim(dims4(c)).set_stride(strides4(c)).set_data_type(fe::DataType_t::BFLOAT16);
    } else {
        ot->set_output(true).set_uid(U_O).set_dim(dims4(c)).set_stride(strides4(c));
    }
    return g;
}

GraphP affineGraph(const Config& c, const Layout l) {
    GraphP g = newGraph();
    const TensorP y = affine(g, input(g, "X", U_X, dims4(c, l), strides4(c, l), fe::DataType_t::BFLOAT16));
    y->set_output(true).set_uid(U_Y).set_dim(dims4(c, l)).set_stride(strides4(c, l)).set_data_type(fe::DataType_t::BFLOAT16);
    return g;
}

GraphP dequantGraph(const Config& c, const bool both, const Layout l) {
    GraphP g = newGraph();
    dequant(g, c, "K", U_K8, U_KS, U_Y, l);
    if (both) { dequant(g, c, "V", U_V8, U_VS, U_Y2, l); }
    return g;
}

bool build(const GraphP& g, cudnnHandle_t h, const std::vector<fe::HeurMode_t>& modes, Row& r) {
    const double t0 = nowS();
    const auto step = [&](const char* name, fe::error_t e) {
        if (e.is_bad()) {
            r.failedStep = name;
            std::ostringstream os;
            os << e.get_code() << ": " << e.get_message();
            r.msg = os.str();
            return false;
        }
        return true;
    };
    const bool ok = step("validate", g->validate()) && step("build_operation_graph", g->build_operation_graph(h)) && step("create_execution_plans", g->create_execution_plans(modes)) &&
                    step("check_support", g->check_support()) && step("build_plans", g->build_plans(fe::BuildPlanPolicy_t::HEURISTICS_CHOICE));
    r.buildS = nowS() - t0;
    if (ok) {
        fe::error_t e = g->get_plan_name(r.plan);
        if (e.is_bad()) { r.plan = "get_plan_name failed: " + e.get_message(); }
        e = g->get_workspace_size(r.ws);
        if (e.is_bad()) { r.plan += " / get_workspace_size failed: " + e.get_message(); }
    }
    return ok;
}

// builds with mode A, and when that fails records the row and builds a new graph with A and FALLBACK; returns the built graph or nullptr
template <typename Make>
GraphP buildRecorded(const Make& make, cudnnHandle_t h, Row& r) {
    r.heur = "A";
    GraphP g;
    try { g = make(); } catch (const std::exception& e) {
        r.failedStep = "graph_construction";
        r.msg = e.what();
        emit(r);
        return nullptr;
    }
    if (build(g, h, {fe::HeurMode_t::A}, r)) { return g; }
    emit(r);
    const std::string graph = r.graph, cfg = r.cfg;
    r = Row{};
    r.graph = graph;
    r.cfg = cfg;
    r.heur = "A+FALLBACK";
    g = make();
    if (build(g, h, {fe::HeurMode_t::A, fe::HeurMode_t::FALLBACK}, r)) { return g; }
    emit(r);
    return nullptr;
}

std::string execute(const GraphP& g, cudnnHandle_t h, std::unordered_map<int64_t, void*>& pack, void* ws) {
    fe::error_t e = g->execute(h, pack, ws);
    if (e.is_good()) { return ""; }
    std::ostringstream os;
    os << e.get_code() << ": " << e.get_message();
    return os.str();
}

// bitwise check of a bf16 output against the host
std::string bitwiseAffine(const __nv_bfloat16* x, const __nv_bfloat16* y, const size_t n) {
    std::vector<__nv_bfloat16> hx(n), hy(n);
    PCK(cudaMemcpy(hx.data(), x, n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    PCK(cudaMemcpy(hy.data(), y, n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    size_t fmaDiff = 0, sepDiff = 0;
    for (size_t i = 0; i < n; ++i) {
        const float xf = __bfloat162float(hx[i]);
        const __nv_bfloat16 viaFma = __float2bfloat16(std::fma(xf, EPI_A, EPI_B));
        volatile float prod = xf * EPI_A;
        const __nv_bfloat16 viaSep = __float2bfloat16(prod + EPI_B);
        const uint16_t got = *reinterpret_cast<const uint16_t*>(&hy[i]);
        fmaDiff += got != *reinterpret_cast<const uint16_t*>(&viaFma);
        sepDiff += got != *reinterpret_cast<const uint16_t*>(&viaSep);
    }
    return "bitwise vs bf16(fma(x, a, b)): " + std::to_string(fmaDiff) + " of " + std::to_string(n) + " differ; vs bf16(x * a + b) unfused: " + std::to_string(sepDiff) + " differ";
}

std::string bitwiseDequant(const uint8_t* x8, const float* s, const __nv_bfloat16* y, const size_t n, const int d, const char* what) {
    std::vector<uint8_t> hx(n);
    std::vector<float> hs(n / d);
    std::vector<__nv_bfloat16> hy(n);
    PCK(cudaMemcpy(hx.data(), x8, n, cudaMemcpyDeviceToHost));
    PCK(cudaMemcpy(hs.data(), s, hs.size() * sizeof(float), cudaMemcpyDeviceToHost));
    PCK(cudaMemcpy(hy.data(), y, n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    size_t diff = 0;
    for (size_t i = 0; i < n; ++i) {
        __nv_fp8_e4m3 f8;
        f8.__x = static_cast<__nv_fp8_storage_t>(hx[i]);
        volatile float prod = static_cast<float>(f8) * hs[i / d];
        const __nv_bfloat16 want = __float2bfloat16(prod);
        diff += *reinterpret_cast<const uint16_t*>(&hy[i]) != *reinterpret_cast<const uint16_t*>(&want);
    }
    return std::string(what) + " bitwise vs bf16(float(e4m3) * scale): " + std::to_string(diff) + " of " + std::to_string(n) + " differ";
}

struct Workspace {
    void* p{nullptr};
    explicit Workspace(const int64_t bytes) { if (bytes > 0) { PCK(cudaMalloc(&p, static_cast<size_t>(bytes))); } }
    ~Workspace() { if (p) { cudaFree(p); } }
};

void probeSdpa(const Buffers& b, cudnnHandle_t h, cudaStream_t st, const bool epilogue, const bool fp8, const bool bf16O = false, const bool composite = false) {
    Row r;
    r.graph = std::string(epilogue ? (bf16O ? "sdpa_affine_fused_bf16o" : "sdpa_affine_fused") : (fp8 ? "sdpa_fp8kv_fused" : "sdpa")) + (composite ? "_composite" : "");
    r.cfg = name(b.c);
    const GraphP g = buildRecorded([&] { return sdpaGraph(b.c, epilogue, fp8, bf16O, composite); }, h, r);
    if (!g) { return; }
    Workspace ws(r.ws);
    std::unordered_map<int64_t, void*> pack = {{U_Q, b.q}, {U_O, b.o}};
    if (fp8) {
        pack[U_K8] = b.kf8; pack[U_KS] = b.ks; pack[U_V8] = b.vf8; pack[U_VS] = b.vs;
    } else {
        pack[U_K] = b.k; pack[U_V] = b.v;
    }
    PCK(cudaMemsetAsync(b.o, 0, b.n * sizeof(__nv_bfloat16), st));
    r.exec = execute(g, h, pack, ws.p);
    PCK(cudaStreamSynchronize(st));
    if (r.exec.empty()) {
        errorAgainst(b, b.o, fp8 ? b.kRefF8 : b.kRef, fp8 ? b.vRefF8 : b.vRef, epilogue ? EPI_A : 1.f, epilogue ? EPI_B : 0.f, r.maxErr, r.meanErr);
        r.facts = captureFacts(st, [&] { return execute(g, h, pack, ws.p); });
        r.ms = devMsPerCall(st, [&] { execute(g, h, pack, ws.p); });
    }
    emit(r);
}

void probeAffine(const Buffers& b, cudnnHandle_t h, cudaStream_t st, const Layout l) {
    Row r;
    r.graph = std::string("affine") + layoutTag(l);
    r.cfg = name(b.c);
    const GraphP g = buildRecorded([&] { return affineGraph(b.c, l); }, h, r);
    if (!g) { return; }
    Workspace ws(r.ws);
    std::unordered_map<int64_t, void*> pack = {{U_X, b.q}, {U_Y, b.o2}};
    PCK(cudaMemsetAsync(b.o2, 0, b.n * sizeof(__nv_bfloat16), st));
    r.exec = execute(g, h, pack, ws.p);
    PCK(cudaStreamSynchronize(st));
    if (r.exec.empty()) {
        r.bitwise = bitwiseAffine(b.q, b.o2, b.n);
        r.facts = captureFacts(st, [&] { return execute(g, h, pack, ws.p); });
        r.ms = devMsPerCall(st, [&] { execute(g, h, pack, ws.p); });
    }
    emit(r);
}

// dequant: the one-tensor graph run for K and then V (the call = two executions), or (both) K and V in one graph
void probeDequant(const Buffers& b, cudnnHandle_t h, cudaStream_t st, const bool both, const Layout l) {
    Row r;
    r.graph = std::string(both ? "dequant_kv_one_graph" : "dequant") + layoutTag(l);
    r.cfg = name(b.c);
    const GraphP g = buildRecorded([&] { return dequantGraph(b.c, both, l); }, h, r);
    if (!g) { return; }
    Workspace ws(r.ws);
    std::unordered_map<int64_t, void*> packK = {{U_K8, b.kf8}, {U_KS, b.ks}, {U_Y, b.kd}};
    std::unordered_map<int64_t, void*> packV = {{U_K8, b.vf8}, {U_KS, b.vs}, {U_Y, b.vd}};
    std::unordered_map<int64_t, void*> packKV = {{U_K8, b.kf8}, {U_KS, b.ks}, {U_Y, b.kd}, {U_V8, b.vf8}, {U_VS, b.vs}, {U_Y2, b.vd}};
    const auto call = [&]() -> std::string {
        if (both) { return execute(g, h, packKV, ws.p); }
        std::string e = execute(g, h, packK, ws.p);
        return e.empty() ? execute(g, h, packV, ws.p) : e;
    };
    PCK(cudaMemsetAsync(b.kd, 0, b.n * sizeof(__nv_bfloat16), st));
    PCK(cudaMemsetAsync(b.vd, 0, b.n * sizeof(__nv_bfloat16), st));
    r.exec = call();
    PCK(cudaStreamSynchronize(st));
    if (r.exec.empty()) {
        r.bitwise = bitwiseDequant(b.kf8, b.ks, b.kd, b.n, b.c.d, "K") + "; " + bitwiseDequant(b.vf8, b.vs, b.vd, b.n, b.c.d, "V");
        r.facts = captureFacts(st, call);
        r.ms = devMsPerCall(st, call);
    }
    emit(r);
}

std::string lastError(const cudnnStatus_t s) {
    char buf[4096] = {0};
    cudnnGetLastErrorString(buf, sizeof(buf));
    return std::string(cudnnGetErrorString(s)) + (buf[0] ? std::string(" / cudnnGetLastErrorString: ") + buf : std::string());
}

// the deprecated legacy calls, information only
void probeLegacy(const Buffers& b, cudnnHandle_t h, cudaStream_t st) {
    const Config& c = b.c;
    cudnnTensorDescriptor_t xd, bd, x8d, sd;
    cudnnOpTensorDescriptor_t add, mul;
    cudnnCreateTensorDescriptor(&xd);
    cudnnCreateTensorDescriptor(&bd);
    cudnnCreateTensorDescriptor(&x8d);
    cudnnCreateTensorDescriptor(&sd);
    cudnnCreateOpTensorDescriptor(&add);
    cudnnCreateOpTensorDescriptor(&mul);
    std::ostringstream setup;
    setup << "set bf16 x: " << cudnnGetErrorString(cudnnSetTensor4dDescriptor(xd, CUDNN_TENSOR_NCHW, CUDNN_DATA_BFLOAT16, c.bh, 1, c.seq, c.d))
          << "; set bf16 b (1x1x1x1): " << cudnnGetErrorString(cudnnSetTensor4dDescriptor(bd, CUDNN_TENSOR_NCHW, CUDNN_DATA_BFLOAT16, 1, 1, 1, 1))
          << "; set e4m3 x: " << cudnnGetErrorString(cudnnSetTensor4dDescriptor(x8d, CUDNN_TENSOR_NCHW, CUDNN_DATA_FP8_E4M3, c.bh, 1, c.seq, c.d))
          << "; set fp32 scales: " << cudnnGetErrorString(cudnnSetTensor4dDescriptor(sd, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, c.bh, 1, c.seq, 1))
          << "; set op ADD: " << cudnnGetErrorString(cudnnSetOpTensorDescriptor(add, CUDNN_OP_TENSOR_ADD, CUDNN_DATA_FLOAT, CUDNN_NOT_PROPAGATE_NAN))
          << "; set op MUL: " << cudnnGetErrorString(cudnnSetOpTensorDescriptor(mul, CUDNN_OP_TENSOR_MUL, CUDNN_DATA_FLOAT, CUDNN_NOT_PROPAGATE_NAN));
    __nv_bfloat16* bias = nullptr;
    PCK(cudaMalloc(reinterpret_cast<void**>(&bias), sizeof(__nv_bfloat16)));
    const __nv_bfloat16 hb = __float2bfloat16(EPI_B);
    PCK(cudaMemcpy(bias, &hb, sizeof(hb), cudaMemcpyHostToDevice));
    {   // affine: C = (a * A) + (1 * B) with B the 1x1x1x1 tensor holding b, beta 0
        Row r;
        r.graph = "legacy_cudnnOpTensor_affine";
        r.cfg = name(c);
        r.heur = "legacy";
        const float a1 = EPI_A, a2 = 1.f, beta = 0.f;
        const auto call = [&]() -> std::string {
            const cudnnStatus_t s = cudnnOpTensor(h, add, &a1, xd, b.q, &a2, bd, bias, &beta, xd, b.o2);
            return s == CUDNN_STATUS_SUCCESS ? std::string() : lastError(s);
        };
        PCK(cudaMemsetAsync(b.o2, 0, b.n * sizeof(__nv_bfloat16), st));
        r.exec = call();
        PCK(cudaStreamSynchronize(st));
        r.msg = setup.str();
        if (r.exec.empty()) {
            r.bitwise = bitwiseAffine(b.q, b.o2, b.n);
            r.facts = captureFacts(st, call);
            r.ms = devMsPerCall(st, call);
        }
        emit(r);
    }
    {   // dequant: C = (1 * A) x (1 * B), A the e4m3 tensor, B the per-token scales broadcast over D, C bf16
        Row r;
        r.graph = "legacy_cudnnOpTensor_dequant";
        r.cfg = name(c);
        r.heur = "legacy";
        const float a1 = 1.f, a2 = 1.f, beta = 0.f;
        const auto call = [&]() -> std::string {
            const cudnnStatus_t s = cudnnOpTensor(h, mul, &a1, x8d, b.kf8, &a2, sd, b.ks, &beta, xd, b.kd);
            return s == CUDNN_STATUS_SUCCESS ? std::string() : lastError(s);
        };
        PCK(cudaMemsetAsync(b.kd, 0, b.n * sizeof(__nv_bfloat16), st));
        r.exec = call();
        PCK(cudaStreamSynchronize(st));
        r.msg = setup.str();
        if (r.exec.empty()) {
            r.bitwise = bitwiseDequant(b.kf8, b.ks, b.kd, b.n, c.d, "K");
            r.facts = captureFacts(st, call);
            r.ms = devMsPerCall(st, call);
        }
        emit(r);
    }
    cudaFree(bias);
    cudnnDestroyTensorDescriptor(xd);
    cudnnDestroyTensorDescriptor(bd);
    cudnnDestroyTensorDescriptor(x8d);
    cudnnDestroyTensorDescriptor(sd);
    cudnnDestroyOpTensorDescriptor(add);
    cudnnDestroyOpTensorDescriptor(mul);
}

bool wanted(const char* kind) {
    const char* env = std::getenv("PROBE_GRAPHS");
    const std::string list = env && *env ? env : "sdpa,affine,dequant,info,legacy";
    std::stringstream ss(list);
    std::string item;
    while (std::getline(ss, item, ',')) { if (item == kind) { return true; } }
    return false;
}

bool isInfo(const Config& c) {
    const char* env = std::getenv("PROBE_INFO");
    const std::string list = env ? env : "64:1024:0,128:4096:1";
    std::stringstream ss(list);
    std::string item;
    while (std::getline(ss, item, ',')) {
        int d = 0, s = 0, k = 0;
        if (std::sscanf(item.c_str(), "%d:%d:%d", &d, &s, &k) == 3 && d == c.d && s == c.seq && (k != 0) == c.causal) { return true; }
    }
    return false;
}

}  // namespace

int main() {
    try {
        cudaDeviceProp prop;
        PCK(cudaGetDeviceProperties(&prop, 0));
        Dl_info info{};
        dladdr(reinterpret_cast<void*>(&cudnnGetVersion), &info);
        std::cout << "probe_cudnn: GPU " << prop.name << " sm_" << prop.major << prop.minor << "; cuDNN header CUDNN_VERSION " << CUDNN_VERSION << ", cudnnGetVersion() "
                  << cudnnGetVersion() << ", cudnnGetCudartVersion() " << cudnnGetCudartVersion() << ", library " << (info.dli_fname ? info.dli_fname : "?")
                  << "; cudnn-frontend " << CUDNN_FRONTEND_MAJOR_VERSION << "." << CUDNN_FRONTEND_MINOR_VERSION << "." << CUDNN_FRONTEND_PATCH_VERSION << std::endl;
        int nvMaj = 0, nvMin = 0;
        nvrtcVersion(&nvMaj, &nvMin);
        Dl_info nvInfo{};
        dladdr(reinterpret_cast<void*>(&nvrtcVersion), &nvInfo);
        std::cout << "probe_cudnn: NVRTC " << nvMaj << "." << nvMin << " from " << (nvInfo.dli_fname ? nvInfo.dli_fname : "?") << std::endl;
        if (cudnnGetVersion() != CUDNN_VERSION) { throw std::runtime_error("the loaded cuDNN is not the one of the headers"); }
        cudnnHandle_t h;
        const cudnnStatus_t hs = cudnnCreate(&h);
        if (hs != CUDNN_STATUS_SUCCESS) { throw std::runtime_error("cudnnCreate: " + lastError(hs)); }
        cudaStream_t st;
        PCK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
        cudnnSetStream(h, st);
        csv.open(std::getenv("PROBE_CSV") ? std::getenv("PROBE_CSV") : "probe_cudnn.csv");
        csv << "# probe_cudnn (E16-COMPOSE, scratch, not a record): cuDNN " << cudnnGetVersion() << " (" << (info.dli_fname ? info.dli_fname : "?") << "), cudnn-frontend "
            << CUDNN_FRONTEND_MAJOR_VERSION << "." << CUDNN_FRONTEND_MINOR_VERSION << "." << CUDNN_FRONTEND_PATCH_VERSION << ", GPU " << prop.name << "\n";
        csv << "graph,config,heuristics,step,message,plan,workspace_B,build_s,execute,max_abs_err,mean_abs_err,bitwise,kernels,kernel_facts,dev_ms_per_call\n";
        bool legacyDone = false;
        for (const Config& c : configs()) {
            const double t0 = nowS();
            Buffers b(c);
            if (wanted("sdpa")) { probeSdpa(b, h, st, false, false); }
            if (wanted("affine")) { probeAffine(b, h, st, L_BHSD); }
            if (wanted("dequant")) { probeDequant(b, h, st, false, L_BHSD); }
            if (wanted("affine_cl")) { probeAffine(b, h, st, L_CL); }
            if (wanted("affine_tok")) { probeAffine(b, h, st, L_TOK); }
            if (wanted("dequant_cl")) { probeDequant(b, h, st, false, L_CL); }
            if (wanted("dequant_tok")) { probeDequant(b, h, st, false, L_TOK); }
            if (wanted("composite")) {
                probeSdpa(b, h, st, false, false, false, true);
                probeSdpa(b, h, st, true, false, true, true);
                probeSdpa(b, h, st, true, false, false, true);
                probeSdpa(b, h, st, false, true, false, true);
            }
            if (isInfo(c)) {
                if (wanted("info")) {
                    probeSdpa(b, h, st, true, false);
                    probeSdpa(b, h, st, false, true);
                    probeDequant(b, h, st, true, L_BHSD);
                }
                if (wanted("info2")) {
                    probeSdpa(b, h, st, true, false, true);
                    probeDequant(b, h, st, true, L_CL);
                    probeDequant(b, h, st, true, L_TOK);
                }
                if (wanted("legacy") && !legacyDone) {
                    probeLegacy(b, h, st);
                    legacyDone = true;
                }
            }
            PCK(cudaGetLastError());
            std::cout << "-- " << name(c) << " done in " << nowS() - t0 << " s" << std::endl;
        }
        cudnnDestroy(h);
        cudaStreamDestroy(st);
        std::cout << "probe_cudnn: end" << std::endl;
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "probe_cudnn STOP: " << e.what() << std::endl;
        std::cout << "probe_cudnn STOP: " << e.what() << std::endl;
        return 1;
    }
}
