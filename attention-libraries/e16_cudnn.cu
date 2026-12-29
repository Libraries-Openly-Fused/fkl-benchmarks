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

// E16 with cuDNN (E16-COMPOSE): the work of E16's plain, epilogue and fp8 rows composed from cuDNN calls, as a C++ user writes them with cudnn-frontend's graph API.
// No FKL object: the program owns its buffers, and every call is cuDNN's. Same configurations, inputs, timing, order rules, checks and CSV columns as
// fkl-self/attention/e16_attention.cu (see e16_library_common.h). cuDNN: the library of FKLB_CUDNN_ROOT (the record: cuDNN 9.29.0 of the pip wheel
// nvidia-cudnn-cu13 9.29.0.40); cudnn-frontend: FKLB_CUDNN_FRONTEND_DIR (v1.35.1, header-only). cudnn-frontend 1.35 calls NVRTC (its experimental sm_100
// engines), so the program also links FKLB_NVRTC_LIB: the libnvrtc.so.13 of the folder that cuDNN's RUNPATH names (the record: the pip wheel
// nvidia-cuda-nvrtc 13.5.37). cuDNN itself compiles its run-time kernels with the NVRTC built into libcudnn_graph.so.9 (cuDNN 9.29: release 13.5, V13.5.37,
// the same compiler build) and loads libnvrtc.so.13 only when CUDNN_NVRTC_RUNTIME_LINKING is set, which the program does not set (E16-COMPOSE probe,
// 2026-12-21). The notes of the CSV and the file e16_cudnn_libraries.txt record the loaded cuDNN and NVRTC libraries with their SHA-256.
// Rows (each a composition of cuDNN calls; FKL's row of the same kind is in e16_attention.csv):
//   cudnn_sdpa         the SDPA graph: bf16 Q, K, V (BH, 1, S, D) -> bf16 O; scale 1/sqrt(D); causal = top-left diagonal (right bound 0); no softmax statistics.
//                      FKL's row of the same kind: mma_raw
//   cudnn_epilogue     the SDPA graph into a bf16 buffer, then cuDNN's pointwise graph o * a + b (MUL then ADD, fp32 compute, bf16 out) into the output buffer
//                      (two executes). FKL's row: mma_epilogue_fused (and mma_epilogue_separate, FKL's own separate form)
//   cudnn_fp8dequant   cuDNN's pointwise graph e4m3 x fp32 per-token scale -> bf16 for K and V in ONE graph (one execute), then the SDPA graph on the bf16 K and V
//                      (two executes). FKL's row: mma_fp8kv_fused (and mma_fp8kv_separate)
// The pointwise graphs describe the (BH, S, D) memory as dims (BH S, D, 1, 1), strides (D, 1, 1, 1) and the scales as (BH S, 1, 1, 1). In the BHSD form
// (BH, 1, S, D), cuDNN 9.29 refuses the dequantisation graph ("tensor_desc->getDimA()[1] == 1"; cuDNN 9.24 refuses both graphs) and builds the
// affine graph; it builds both in this form. cuDNN 9.29 gives no working fused epilogue or fp8 prologue for its SDPA. With the frontend's default
// implementation (AUTO, which selects the unified SDPA), one graph holding the SDPA and the pointwise operations is refused in all 20 configurations
// (Unified SDPA engine: unexpected op in graph). With the composite implementation the fp8 prologue graph is refused in all 20 configurations, and the SDPA +
// epilogue graph is accepted but no plan builds in any of the 20, because cuDNN's run-time compilation of its generated kernel fails
// (CUDNN_STATUS_INTERNAL_ERROR_COMPILATION_FAILED; NVRTC's log, read in 2 configurations through cuDNN's runtime linking of the same compiler build, reports
// undefined identifiers in the generated code; cuDNN 9.24 fails the same way), while the plain composite SDPA compiles and runs in the same process. These are the
// probes on the RTX 4090 (sm_89, 2026-12-21; E16-COMPOSE record). On the RTX 5050 (sm_120, 2026-12-25, cuDNN 9.29 only) the same graphs fail at the same steps in
// all 20 configurations; cuDNN's engine for sm_120 also gives "unexpected op in graph" (NVRTC's log was not read there). So the rows use cuDNN's separate graphs,
// which are cuDNN's own form of this work on these GPUs. Other GPUs were not probed.
// Plans: cudnn_sdpa, cudnn_epilogue and cudnn_fp8dequant run cuDNN's own choice: heuristics mode A, the first supported plan (BuildPlanPolicy_t::HEURISTICS_CHOICE),
// no autotuning. cuDNN's list can hold a faster plan, and autotune() is cuDNN's own way to find it: it times every plan of the list on the user's buffers and keeps the
// fastest one. The rows *_autotune are the same three calls after autotune(), for a user one more statement per graph (BuildPlanPolicy_t::ALL takes the place of
// HEURISTICS_CHOICE). They are there in every configuration, also where autotune() keeps cuDNN's own choice, because its choice between equally fast plans changes from run
// to run. autotune() runs on the graphs that offer more than one plan: cuDNN 9.29 lists 3 (D = 64) and 1 (D = 128) for the attention on sm_89, 4 and 2 on sm_120, 14 for the
// affine step and 1 for the dequantisation on both. A line "AUTOTUNE" per configuration has the length of the lists, cuDNN's own choices and the plans kept.
// Everything is built and tuned once per configuration before the measurements (the plan names go in the column schedule); that is not timed (as the compile of FKL's
// kernels). With E16_PROFILE=1 the call of every row is in an NVTX range (ncu --nvtx --nvtx-include 'regex:E16.*/'), so that the calls of autotune() are not profiled.
// The program stops when the cuDNN or the NVRTC it loaded is not the configured one (E16_CUDNN_LIBRARY, E16_NVRTC_LIBRARY: set by CMake from FKLB_CUDNN_ROOT and
// FKLB_NVRTC_LIB), for instance through an LD_LIBRARY_PATH, which the loader searches before the binary's run path.
// Environment: E16's (E16_INPUT_DIR, E16_DIMS, E16_SEQS, E16_TOKENS, E16_BH, E16_MIN_BH, E16_CAUSAL, E16_VARIANTS, E16_ITERS, E16_BLOCK_MS, E16_WARMUP,
// E16_WARMUP_MS, E16_ROTATE, E16_PROFILE, E16_EPI_A, E16_EPI_B), with the same defaults.
#include <common/main.h>

#include "e16_library_common.h"

#include <cudnn.h>
#include <cudnn_frontend.h>
#include <dlfcn.h>
#include <nvrtc.h>
#include <nvtx3/nvToolsExt.h>

#include <memory>
#include <set>
#include <unordered_map>

// a cudnn-frontend status that is not good stops the program (as FKLB_CUDA_CHECK), with the step and cuDNN's message
#define E16_CUDNN_CHECK(what, ...)                                                                                                     \
    do {                                                                                                                               \
        cudnn_frontend::error_t e16Status = (__VA_ARGS__);                                                                             \
        if (e16Status.is_bad()) {                                                                                                      \
            std::ostringstream e16Text;                                                                                                \
            e16Text << what << ": " << e16Status.get_code() << ": " << e16Status.get_message();                                        \
            throw std::runtime_error(e16Text.str());                                                                                   \
        }                                                                                                                              \
    } while (0)

namespace {

// the tensor uids of the graphs
enum : int64_t { UID_Q = 1, UID_K, UID_V, UID_O, UID_X, UID_Y, UID_K8, UID_KS, UID_V8, UID_VS, UID_KD, UID_VD };

// the real path of a file (empty when it does not exist)
std::string realPath(const std::string& path) {
    char* r = realpath(path.c_str(), nullptr);
    const std::string out = r ? r : "";
    std::free(r);
    return out;
}

// the cuDNN, NVRTC and cuBLAS libraries mapped into the process, with their SHA-256. Every cuDNN library must be in the folder of the configured libcudnn.so.9
// (E16_CUDNN_LIBRARY) and every NVRTC must be the configured one (E16_NVRTC_LIBRARY), or the program stops: an LD_LIBRARY_PATH would be searched before the
// run path of the binary and could bring in other files.
std::string loadedLibraries() {
    std::ifstream maps("/proc/self/maps");
    std::set<std::string> paths;
    std::string line;
    while (std::getline(maps, line)) {
        const size_t slash = line.find('/');
        if (slash == std::string::npos) { continue; }
        const std::string path = line.substr(slash);
        const std::string file = path.substr(path.rfind('/') + 1);
        if (file.rfind("libcudnn", 0) == 0 || file.rfind("libnvrtc", 0) == 0 || file.rfind("libcublas", 0) == 0) { paths.insert(path); }
    }
    const std::string cudnnLib = realPath(E16_CUDNN_LIBRARY), nvrtcLib = realPath(E16_NVRTC_LIBRARY);
    const std::string cudnnDir = cudnnLib.substr(0, cudnnLib.rfind('/') + 1);
    std::string out;
    for (const std::string& p : paths) {
        const std::string file = p.substr(p.rfind('/') + 1), real = realPath(p);
        if (file.rfind("libcudnn", 0) == 0 && real.rfind(cudnnDir, 0) != 0) { throw std::runtime_error("cuDNN library " + p + " is not in the folder of " + cudnnLib); }
        if (file.rfind("libnvrtc", 0) == 0 && file.rfind("libnvrtc-builtins", 0) != 0 && real != nvrtcLib) { throw std::runtime_error("NVRTC " + p + " is not " + nvrtcLib); }
        out += (out.empty() ? "" : "; ") + p + " sha256 " + fklb::sha256File(p);
    }
    return out;
}

template <int D>
struct Runner {
    fklb::CsvWriter& csv;
    fklb::AttentionRepetitions& repetitions;
    cudaStream_t stream;
    cudnnHandle_t handle;
    const int warmup, iters;
    const double blockMs, warmupMs;
    const float epiA, epiB;
    std::string gpu;

    Runner(fklb::CsvWriter& c, fklb::AttentionRepetitions& r, cudaStream_t s, cudnnHandle_t h, const int w, const int i, const double block, const double warmMs, const float a, const float b, std::string g)
        : csv(c), repetitions(r), stream(s), handle(h), warmup(w), iters(i), blockMs(block), warmupMs(warmMs), epiA(a), epiB(b), gpu(std::move(g)) {}

    void run(const Point& pt) {
        const size_t n = static_cast<size_t>(pt.bh) * pt.seq * D;
        const long tokens = static_cast<long>(pt.bh) * pt.seq;
        const Inputs in = readInputs(D, pt.seq, pt.bh, inputDir() + "/" + inputName(D, pt.seq, pt.bh));
        // the device buffers: the inputs, the output, the bf16 buffer between the SDPA and the affine step, the bf16 K and V of the dequantisation
        __nv_bfloat16 *q = nullptr, *k = nullptr, *v = nullptr, *o = nullptr, *ot = nullptr, *kd = nullptr, *vd = nullptr;
        int8_t *kf8 = nullptr, *vf8 = nullptr;
        float *kf8s = nullptr, *vf8s = nullptr;
        for (__nv_bfloat16** p : {&q, &k, &v, &o, &ot, &kd, &vd}) { FKLB_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(p), n * sizeof(__nv_bfloat16))); }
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

        // ---------------------------------------------------------------------------------------------------------- the three cuDNN graphs of this configuration
        const double buildStart = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
        const std::vector<int64_t> bhsdDims = {pt.bh, 1, pt.seq, D}, bhsdStrides = {static_cast<int64_t>(pt.seq) * D, static_cast<int64_t>(pt.seq) * D, D, 1};
        const std::vector<int64_t> tokDims = {tokens, D, 1, 1}, tokStrides = {D, 1, 1, 1}, scaleDims = {tokens, 1, 1, 1}, scaleStrides = {1, 1, 1, 1};

        // The attention and the affine graph are built twice by the same lines: [0] with cuDNN's own choice, [1] with autotune() on the buffers of the composition. The
        // dequantisation graph offers one plan and is built once
        struct Built { cudnn_frontend::graph::Graph graph; std::string plan; int64_t plans{0}, workspaceBytes{0}; void* workspace{nullptr}; };
        Built sdpas[2], affines[2];
        std::unordered_map<int64_t, void*> sdpaPack{{UID_Q, q}, {UID_K, k}, {UID_V, v}, {UID_O, ot}}, affinePack{{UID_X, ot}, {UID_Y, o}};

        for (Built& built : sdpas) {
            const bool tuned = &built == &sdpas[1];
            // SDPA: bf16 Q, K, V -> bf16 O
            cudnn_frontend::graph::Graph& sdpa = built.graph;
            sdpa.set_io_data_type(cudnn_frontend::DataType_t::BFLOAT16).set_intermediate_data_type(cudnn_frontend::DataType_t::FLOAT).set_compute_data_type(cudnn_frontend::DataType_t::FLOAT);
            {
                const auto qt = sdpa.tensor(cudnn_frontend::graph::Tensor_attributes().set_name("Q").set_uid(UID_Q).set_dim(bhsdDims).set_stride(bhsdStrides).set_data_type(cudnn_frontend::DataType_t::BFLOAT16));
                const auto kt = sdpa.tensor(cudnn_frontend::graph::Tensor_attributes().set_name("K").set_uid(UID_K).set_dim(bhsdDims).set_stride(bhsdStrides).set_data_type(cudnn_frontend::DataType_t::BFLOAT16));
                const auto vt = sdpa.tensor(cudnn_frontend::graph::Tensor_attributes().set_name("V").set_uid(UID_V).set_dim(bhsdDims).set_stride(bhsdStrides).set_data_type(cudnn_frontend::DataType_t::BFLOAT16));
                auto options = cudnn_frontend::graph::SDPA_attributes().set_name("sdpa").set_generate_stats(false).set_attn_scale(1.f / std::sqrt(static_cast<float>(D)));
                if (pt.causal) { options.set_diagonal_alignment(cudnn_frontend::DiagonalAlignment_t::TOP_LEFT).set_diagonal_band_right_bound(0); }
                auto [ot_, stats] = sdpa.sdpa(qt, kt, vt, options);
                (void)stats;
                ot_->set_output(true).set_uid(UID_O).set_dim(bhsdDims).set_stride(bhsdStrides);
            }
            E16_CUDNN_CHECK("sdpa validate", sdpa.validate());
            E16_CUDNN_CHECK("sdpa build_operation_graph", sdpa.build_operation_graph(handle));
            E16_CUDNN_CHECK("sdpa create_execution_plans", sdpa.create_execution_plans({cudnn_frontend::HeurMode_t::A}));
            E16_CUDNN_CHECK("sdpa check_support", sdpa.check_support());
            E16_CUDNN_CHECK("sdpa build_plans", sdpa.build_plans(tuned ? cudnn_frontend::BuildPlanPolicy_t::ALL : cudnn_frontend::BuildPlanPolicy_t::HEURISTICS_CHOICE));
            if (tuned) { built.workspaceBytes = sdpa.get_autotune_workspace_size(); } else { E16_CUDNN_CHECK("sdpa get_workspace_size", sdpa.get_workspace_size(built.workspaceBytes)); }
            if (built.workspaceBytes > 0) { FKLB_CUDA_CHECK(cudaMalloc(&built.workspace, static_cast<size_t>(built.workspaceBytes))); }
            if (tuned) { E16_CUDNN_CHECK("sdpa autotune", sdpa.autotune(handle, sdpaPack, built.workspace)); }
            E16_CUDNN_CHECK("sdpa get_plan_name", sdpa.get_plan_name(built.plan));
            built.plans = sdpa.get_execution_plan_count();
        }

        for (Built& built : affines) {
            const bool tuned = &built == &affines[1];
            // the affine step: bf16 X -> X * a + b -> bf16 Y (MUL then ADD, fp32 compute)
            cudnn_frontend::graph::Graph& affine = built.graph;
            affine.set_io_data_type(cudnn_frontend::DataType_t::BFLOAT16).set_intermediate_data_type(cudnn_frontend::DataType_t::FLOAT).set_compute_data_type(cudnn_frontend::DataType_t::FLOAT);
            {
                const auto xt = affine.tensor(cudnn_frontend::graph::Tensor_attributes().set_name("X").set_uid(UID_X).set_dim(tokDims).set_stride(tokStrides).set_data_type(cudnn_frontend::DataType_t::BFLOAT16));
                const auto mul = affine.pointwise(xt, affine.tensor(cudnn_frontend::graph::Tensor_attributes(epiA)),
                                                  cudnn_frontend::graph::Pointwise_attributes().set_name("mul_a").set_mode(cudnn_frontend::PointwiseMode_t::MUL).set_compute_data_type(cudnn_frontend::DataType_t::FLOAT));
                const auto yt = affine.pointwise(mul, affine.tensor(cudnn_frontend::graph::Tensor_attributes(epiB)),
                                                 cudnn_frontend::graph::Pointwise_attributes().set_name("add_b").set_mode(cudnn_frontend::PointwiseMode_t::ADD).set_compute_data_type(cudnn_frontend::DataType_t::FLOAT));
                yt->set_output(true).set_uid(UID_Y).set_dim(tokDims).set_stride(tokStrides).set_data_type(cudnn_frontend::DataType_t::BFLOAT16);
            }
            E16_CUDNN_CHECK("affine validate", affine.validate());
            E16_CUDNN_CHECK("affine build_operation_graph", affine.build_operation_graph(handle));
            E16_CUDNN_CHECK("affine create_execution_plans", affine.create_execution_plans({cudnn_frontend::HeurMode_t::A}));
            E16_CUDNN_CHECK("affine check_support", affine.check_support());
            E16_CUDNN_CHECK("affine build_plans", affine.build_plans(tuned ? cudnn_frontend::BuildPlanPolicy_t::ALL : cudnn_frontend::BuildPlanPolicy_t::HEURISTICS_CHOICE));
            if (tuned) { built.workspaceBytes = affine.get_autotune_workspace_size(); } else { E16_CUDNN_CHECK("affine get_workspace_size", affine.get_workspace_size(built.workspaceBytes)); }
            if (built.workspaceBytes > 0) { FKLB_CUDA_CHECK(cudaMalloc(&built.workspace, static_cast<size_t>(built.workspaceBytes))); }
            if (tuned) { E16_CUDNN_CHECK("affine autotune", affine.autotune(handle, affinePack, built.workspace)); }
            E16_CUDNN_CHECK("affine get_plan_name", affine.get_plan_name(built.plan));
            built.plans = affine.get_execution_plan_count();
        }

        // the dequantisation of K and V in one graph: e4m3 x fp32 per-token scale -> bf16, each
        cudnn_frontend::graph::Graph dequant;
        dequant.set_io_data_type(cudnn_frontend::DataType_t::BFLOAT16).set_intermediate_data_type(cudnn_frontend::DataType_t::FLOAT).set_compute_data_type(cudnn_frontend::DataType_t::FLOAT);
        {
            const auto k8t = dequant.tensor(cudnn_frontend::graph::Tensor_attributes().set_name("K8").set_uid(UID_K8).set_dim(tokDims).set_stride(tokStrides).set_data_type(cudnn_frontend::DataType_t::FP8_E4M3));
            const auto kst = dequant.tensor(cudnn_frontend::graph::Tensor_attributes().set_name("KS").set_uid(UID_KS).set_dim(scaleDims).set_stride(scaleStrides).set_data_type(cudnn_frontend::DataType_t::FLOAT));
            const auto kdt = dequant.pointwise(k8t, kst, cudnn_frontend::graph::Pointwise_attributes().set_name("dequant_K").set_mode(cudnn_frontend::PointwiseMode_t::MUL).set_compute_data_type(cudnn_frontend::DataType_t::FLOAT));
            kdt->set_output(true).set_uid(UID_KD).set_dim(tokDims).set_stride(tokStrides).set_data_type(cudnn_frontend::DataType_t::BFLOAT16);
            const auto v8t = dequant.tensor(cudnn_frontend::graph::Tensor_attributes().set_name("V8").set_uid(UID_V8).set_dim(tokDims).set_stride(tokStrides).set_data_type(cudnn_frontend::DataType_t::FP8_E4M3));
            const auto vst = dequant.tensor(cudnn_frontend::graph::Tensor_attributes().set_name("VS").set_uid(UID_VS).set_dim(scaleDims).set_stride(scaleStrides).set_data_type(cudnn_frontend::DataType_t::FLOAT));
            const auto vdt = dequant.pointwise(v8t, vst, cudnn_frontend::graph::Pointwise_attributes().set_name("dequant_V").set_mode(cudnn_frontend::PointwiseMode_t::MUL).set_compute_data_type(cudnn_frontend::DataType_t::FLOAT));
            vdt->set_output(true).set_uid(UID_VD).set_dim(tokDims).set_stride(tokStrides).set_data_type(cudnn_frontend::DataType_t::BFLOAT16);
        }
        E16_CUDNN_CHECK("dequant validate", dequant.validate());
        E16_CUDNN_CHECK("dequant build_operation_graph", dequant.build_operation_graph(handle));
        E16_CUDNN_CHECK("dequant create_execution_plans", dequant.create_execution_plans({cudnn_frontend::HeurMode_t::A}));
        E16_CUDNN_CHECK("dequant check_support", dequant.check_support());
        E16_CUDNN_CHECK("dequant build_plans", dequant.build_plans(cudnn_frontend::BuildPlanPolicy_t::HEURISTICS_CHOICE));
        const double buildS = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count() - buildStart;

        // the plan and the workspace of the dequantisation graph (allocated here, owned by the program, as the others)
        std::string dequantPlan;
        int64_t dequantWs = 0;
        E16_CUDNN_CHECK("dequant get_plan_name", dequant.get_plan_name(dequantPlan));
        E16_CUDNN_CHECK("dequant get_workspace_size", dequant.get_workspace_size(dequantWs));
        void* dequantWorkspace = nullptr;
        if (dequantWs > 0) { FKLB_CUDA_CHECK(cudaMalloc(&dequantWorkspace, static_cast<size_t>(dequantWs))); }
        std::cout << "AUTOTUNE D=" << D << " S=" << pt.seq << " causal=" << pt.causal << " | attention, " << sdpas[0].plans << " in the list: own choice " << sdpas[0].plan << ", kept " << sdpas[1].plan
                  << " | affine, " << affines[0].plans << " in the list: own choice " << affines[0].plan << ", kept " << affines[1].plan << " | dequantisation, " << dequant.get_execution_plan_count()
                  << " in the list: own choice " << dequantPlan << ", no autotune()" << std::endl;

        // The rows: each builds the argument set of one call (prepare: cuDNN's variant packs, uid -> device pointer) and launches it (launch: the cuDNN calls written out).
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
            bool tuned;  // *_autotune
        };
        std::vector<V> variants;
        const auto add = [&](const std::string& name, const auto& prepare, const auto& launch, const float* kr, const float* vr, const float a, const float b, const std::string& schedule,
                             const int group, const bool tuned) {
            variants.push_back({name, [=] { launch(prepare()); }, [=] { return timeCall(stream, prepare, launch, warmup, iters, blockMs, warmupMs); }, kr, vr, a, b, schedule, group, tuned});
        };
        for (const bool tuned : {false, true}) {
            cudnn_frontend::graph::Graph &sdpa = sdpas[tuned].graph, &affine = affines[tuned].graph;
            void *const sdpaWorkspace = sdpas[tuned].workspace, *const affineWorkspace = affines[tuned].workspace;
            const std::string suffix = tuned ? "_autotune" : "";
            std::ostringstream planText;
            planText << "cuDNN " << cudnnGetVersion() << " plans (heuristics A; " << (tuned ? "the plan that autotune() kept" : "first supported plan; no autotuning") << "; graphs built in "
                     << std::setprecision(3) << buildS << " s): sdpa " << sdpas[tuned].plan << " (" << sdpas[tuned].plans << " in the list, workspace " << sdpas[tuned].workspaceBytes << " B)";
            const std::string sdpaText = planText.str();
            const std::string affineText = sdpaText + "; affine " + affines[tuned].plan + " (" + std::to_string(affines[tuned].plans) + " in the list, workspace " + std::to_string(affines[tuned].workspaceBytes) + " B)";
            const std::string dequantText = sdpaText + "; dequant K+V " + dequantPlan + " (workspace " + std::to_string(dequantWs) + " B)";
            add("cudnn_sdpa" + suffix,
                [&] { return std::unordered_map<int64_t, void*>{{UID_Q, q}, {UID_K, k}, {UID_V, v}, {UID_O, o}}; },
                [&, sdpaWorkspace](auto&& pack) { E16_CUDNN_CHECK("sdpa execute", sdpa.execute(handle, pack, sdpaWorkspace)); },
                ref.k, ref.v, 1.f, 0.f, sdpaText, 0, tuned);
            add("cudnn_epilogue" + suffix,
                [&] { return std::make_pair(std::unordered_map<int64_t, void*>{{UID_Q, q}, {UID_K, k}, {UID_V, v}, {UID_O, ot}}, std::unordered_map<int64_t, void*>{{UID_X, ot}, {UID_Y, o}}); },
                [&, sdpaWorkspace, affineWorkspace](auto&& packs) {
                    E16_CUDNN_CHECK("sdpa execute", sdpa.execute(handle, packs.first, sdpaWorkspace));
                    E16_CUDNN_CHECK("affine execute", affine.execute(handle, packs.second, affineWorkspace));
                },
                ref.k, ref.v, epiA, epiB, affineText, 1, tuned);
            add("cudnn_fp8dequant" + suffix,
                [&] { return std::make_pair(std::unordered_map<int64_t, void*>{{UID_K8, kf8}, {UID_KS, kf8s}, {UID_V8, vf8}, {UID_VS, vf8s}, {UID_KD, kd}, {UID_VD, vd}},
                                            std::unordered_map<int64_t, void*>{{UID_Q, q}, {UID_K, kd}, {UID_V, vd}, {UID_O, o}}); },
                [&, sdpaWorkspace](auto&& packs) {
                    E16_CUDNN_CHECK("dequant execute", dequant.execute(handle, packs.first, dequantWorkspace));
                    E16_CUDNN_CHECK("sdpa execute", sdpa.execute(handle, packs.second, sdpaWorkspace));
                },
                ref.kF8, ref.vF8, 1.f, 0.f, dequantText, 2, tuned);
        }

        // ORDER: the groups {plain}, {epilogue}, {fp8 dequant} are rotated by (configuration index + E16_ROTATE) mod 3, so that over the configurations and the runs
        // every row is measured at every position; the two rows of a group (own choice, autotune) change places when that number is odd
        const int turn = configIndex()++ + rotateOffset();
        std::vector<const V*> ordered;
        for (int gi = 0; gi < 3; ++gi) {
            for (const bool tuned : {turn % 2 != 0, turn % 2 == 0}) {
                for (const V& v : variants) { if (v.group == (gi + turn) % 3 && v.tuned == tuned) { ordered.push_back(&v); } }
            }
        }
        const bool profile = envString("E16_PROFILE", "0") == "1";   // one call per row and no timing: for Nsight Compute
        int position = 0;
        for (const V* variant : ordered) {
            if (!variantWanted(variant->name)) { continue; }
            ++position;
            FKLB_CUDA_CHECK(cudaMemsetAsync(o, 0, n * sizeof(__nv_bfloat16), stream));
            if (profile) { nvtxRangePushA(("E16 " + variant->name + " D=" + std::to_string(D) + " S=" + std::to_string(pt.seq) + " causal=" + std::to_string(pt.causal ? 1 : 0)).c_str()); }
            variant->once();
            FKLB_CUDA_CHECK(cudaGetLastError());
            FKLB_CUDA_CHECK(cudaStreamSynchronize(stream));
            if (profile) { nvtxRangePop(); }
            double maxErr = 0.0, meanErr = 0.0;
            errorAgainst(pt, o, ref.q, variant->kRefP, variant->vRefP, maxErr, meanErr, variant->a, variant->b);
            if (profile) {
                writeRow(csv, repetitions, gpu, pt, variant->name, position, 0, Timing{}, maxErr, meanErr, KernelFacts{}, variant->schedule, 0, 0, 0, "", "profile run: one call, not timed");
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
            writeRow(csv, repetitions, gpu, pt, variant->name, position, iters, t, maxErr, meanErr, facts, variant->schedule, 0, 0, 0, "", "");
        }
        FKLB_CUDA_CHECK(cudaStreamSynchronize(stream));
        for (void* p : {static_cast<void*>(q), static_cast<void*>(k), static_cast<void*>(v), static_cast<void*>(o), static_cast<void*>(ot), static_cast<void*>(kd), static_cast<void*>(vd),
                        static_cast<void*>(kf8), static_cast<void*>(vf8), static_cast<void*>(kf8s), static_cast<void*>(vf8s), sdpas[0].workspace, sdpas[1].workspace, affines[0].workspace, affines[1].workspace, dequantWorkspace}) {
            FKLB_CUDA_CHECK(cudaFree(p));
        }
    }
};

template <int D>
void runDim(fklb::CsvWriter& csv, fklb::AttentionRepetitions& repetitions, cudaStream_t stream, cudnnHandle_t handle, const std::vector<int>& seqs, const std::vector<int>& causals, const int tokens, const int minBh,
            const int fixedBh, const std::string& gpu) {
    Runner<D> runner(csv, repetitions, stream, handle, std::atoi(envString("E16_WARMUP", "10").c_str()), std::atoi(envString("E16_ITERS", "15").c_str()), std::atof(envString("E16_BLOCK_MS", "20").c_str()),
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
    // the cuDNN of the headers must be the cuDNN loaded; the libraries and NVRTC of the process go into the notes
    if (cudnnGetVersion() != CUDNN_VERSION) {
        throw std::runtime_error("the loaded cuDNN (" + std::to_string(cudnnGetVersion()) + ") is not the cuDNN of the headers (" + std::to_string(CUDNN_VERSION) + ")");
    }
    cudnnHandle_t handle;
    const cudnnStatus_t created = cudnnCreate(&handle);
    if (created != CUDNN_STATUS_SUCCESS) { throw std::runtime_error(std::string("cudnnCreate: ") + cudnnGetErrorString(created)); }
    cudaStream_t stream;
    FKLB_CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    if (cudnnSetStream(handle, stream) != CUDNN_STATUS_SUCCESS) { throw std::runtime_error("cudnnSetStream failed"); }
    int nvrtcMajor = 0, nvrtcMinor = 0;
    nvrtcVersion(&nvrtcMajor, &nvrtcMinor);
    Dl_info cudnnInfo{}, nvrtcInfo{};
    dladdr(reinterpret_cast<void*>(&cudnnGetVersion), &cudnnInfo);
    dladdr(reinterpret_cast<void*>(&nvrtcVersion), &nvrtcInfo);
    if (!cudnnInfo.dli_fname || realPath(cudnnInfo.dli_fname) != realPath(E16_CUDNN_LIBRARY)) {
        throw std::runtime_error(std::string("the loaded cuDNN is ") + (cudnnInfo.dli_fname ? cudnnInfo.dli_fname : "?") + ", not the configured " + E16_CUDNN_LIBRARY);
    }
    if (!nvrtcInfo.dli_fname || realPath(nvrtcInfo.dli_fname) != realPath(E16_NVRTC_LIBRARY)) {
        throw std::runtime_error(std::string("the loaded NVRTC is ") + (nvrtcInfo.dli_fname ? nvrtcInfo.dli_fname : "?") + ", not the configured " + E16_NVRTC_LIBRARY);
    }
    std::ostringstream versions;
    versions << "cuDNN " << CUDNN_MAJOR << "." << CUDNN_MINOR << "." << CUDNN_PATCHLEVEL << " (cudnnGetVersion " << cudnnGetVersion() << ", built for CUDA runtime " << cudnnGetCudartVersion()
             << ") from " << (cudnnInfo.dli_fname ? cudnnInfo.dli_fname : "?") << "; cudnn-frontend " << CUDNN_FRONTEND_MAJOR_VERSION << "." << CUDNN_FRONTEND_MINOR_VERSION << "."
             << CUDNN_FRONTEND_PATCH_VERSION << "; NVRTC " << nvrtcMajor << "." << nvrtcMinor << " from " << (nvrtcInfo.dli_fname ? nvrtcInfo.dli_fname : "?")
             << "; libraries mapped after cudnnCreate: " << loadedLibraries();
    std::cout << "e16_cudnn: " << versions.str() << std::endl;

    const std::vector<int> dims = envList("E16_DIMS", "64,128"), seqs = envList("E16_SEQS", "512,1024,2048,4096,8192"), causals = envList("E16_CAUSAL", "0,1");
    const int tokens = std::atoi(envString("E16_TOKENS", "262144").c_str()), minBh = std::atoi(envString("E16_MIN_BH", "4").c_str()), fixedBh = std::atoi(envString("E16_BH", "0").c_str());
    const std::string inputNotes = checkInputFiles(dims, seqs, tokens, minBh, fixedBh);
    {
        fklb::AttentionRepetitions repetitions("e16_cudnn");
        fklb::CsvWriter csv("e16_cudnn.csv", fklb::gpuTime.title("E16 with cuDNN: the work of E16's plain, epilogue and fp8 rows composed from cuDNN graphs (cudnn-frontend)"), E16_LIBRARY_COLUMNS,
                            std::string(E16_LIBRARY_COMMON_NOTES) + "; " + versions.str() +
                                "; cudnn_sdpa = the SDPA graph (bf16, BHSD dims (BH, 1, S, D), scale 1/sqrt(D), causal = top-left diagonal, no statistics); cudnn_epilogue = the SDPA graph into a "
                                "bf16 buffer, then the pointwise graph o * " + envString("E16_EPI_A", "1.25") + " + " + envString("E16_EPI_B", "0.5") +
                                " (MUL then ADD, fp32 compute, bf16 out) into the output (two executes); cudnn_fp8dequant = the pointwise graph e4m3 x fp32 per-token scale -> bf16 for K and V "
                                "in one graph, then the SDPA graph (two executes); the pointwise graphs describe the memory as dims (BH S, D, 1, 1), strides (D, 1, 1, 1), the scales as "
                                "(BH S, 1, 1, 1): in the BHSD form (BH, 1, S, D), cuDNN 9.29 refuses the dequantisation graph (tensor_desc->getDimA()[1] == 1; cuDNN 9.24 refuses "
                                "both graphs) and builds the affine graph; it builds both in this form; cuDNN 9.29 gives no working fused epilogue or fp8 prologue for its SDPA. "
                                "With the frontend's default implementation (AUTO, which selects the unified SDPA), one graph holding the SDPA and the pointwise operations is refused "
                                "in all 20 configurations (Unified SDPA engine: unexpected op in graph). With the composite implementation the fp8 prologue graph is refused in all 20 "
                                "configurations, and the SDPA + epilogue graph is accepted but no plan builds in any of the 20, because cuDNN's run-time compilation of its generated "
                                "kernel fails (CUDNN_STATUS_INTERNAL_ERROR_COMPILATION_FAILED; NVRTC's log, read in 2 configurations through cuDNN's runtime linking of the same "
                                "compiler build, reports undefined identifiers in the generated code; cuDNN 9.24 fails the same way), while the plain composite SDPA compiles and runs "
                                "in the same process. These are the probes on the RTX 4090 (sm_89, 2026-12-21; E16-COMPOSE record). On the RTX 5050 (sm_120, 2026-12-25, cuDNN 9.29 "
                                "only) the same graphs fail at the same steps in all 20 configurations; cuDNN's engine for sm_120 also gives 'unexpected op in graph' (NVRTC's log was "
                                "not read there). So the rows use cuDNN's separate graphs, which are cuDNN's own form of this work on these GPUs; other GPUs were not probed; "
                                "plans: heuristics A, the first supported plan, no autotuning; the rows *_autotune are the same calls after cuDNN's autotune() on the graphs that offer more "
                                "than one plan (the attention and the affine step), before the timing and on the same buffers: the plan that it kept is in the column schedule; graph "
                                "building and autotuning not timed; the columns block_q, block_kv, num_warps and split_kv are not used "
                                "(0, empty)" + inputNotes);
        for (const int d : dims) {
            if (d == 64) { runDim<64>(csv, repetitions, stream, handle, seqs, causals, tokens, minBh, fixedBh, prop.name); }
            else if (d == 128) { runDim<128>(csv, repetitions, stream, handle, seqs, causals, tokens, minBh, fixedBh, prop.name); }
            else { throw std::runtime_error("head dimension " + std::to_string(d) + " is not compiled"); }
        }
    }
    // every cuDNN, NVRTC and cuBLAS library the run loaded (cuDNN loads its engine libraries when it first needs them), with its SHA-256
    const std::string libraries = loadedLibraries();
    std::cout << "e16_cudnn: libraries mapped at the end: " << libraries << std::endl;
    std::ofstream("e16_cudnn_libraries.txt") << versions.str() << "\nlibraries mapped at the end of the run: " << libraries << "\n";
    cudnnDestroy(handle);
    FKLB_CUDA_CHECK(cudaStreamDestroy(stream));
    return 0;
}
