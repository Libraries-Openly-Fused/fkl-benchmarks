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

// E16 with cuDNN from C++, with FP8 inputs: cuDNN's fused attention node through cudnn-frontend's graph API, as e16_cudnn.cu uses it (the same cuDNN, NVRTC and checks of the loaded libraries).
//   cudnn_fp8    the FP8 attention node (sdpa_fp8): Q, K and V in e4m3 with one descale each (the three scales of e16_fp8_common.h), both products in fp8, bf16 output
//   cudnn_bf16   the attention node (sdpa) on E16's bf16 inputs, both products in bf16: the graph of cudnn_sdpa in e16_cudnn.cu
//   cudnn_fp8_autotune, cudnn_bf16_autotune   the same calls after cuDNN's autotune(), which times every plan of its list on these buffers and keeps the fastest one (see e16_cudnn.cu);
//                these rows only exist where the list has more than one plan
// Plans: heuristics mode A, the first plan that builds. For every configuration the program also prints the list of the plans that the library offers for this GPU. A graph without a plan for this
// GPU writes cuDNN's message into its row (blocks = 0) and the program goes on: cuDNN's library has no FP8 plan for compute capability 12.0, for example.
// No FKL object. Environment: E16's variables and E16_FP8_INPUT_DIR; run it without an LD_LIBRARY_PATH (as e16_cudnn_cu).
#include <common/main.h>

#include "e16_fp8_common.h"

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
enum : int64_t { UID_Q = 1, UID_K, UID_V, UID_O, UID_SQ, UID_SK, UID_SV, UID_ONE_1, UID_ONE_2, UID_ONE_3 };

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
    std::string gpu;

    // builds the graph of one row up to its list of plans, whose length it returns: the attention node of cuDNN's graph API on (BH, 1, S, D), contiguous, scale 1/sqrt(D), causal = top-left diagonal, no statistics
    int64_t build(cudnn_frontend::graph::Graph& graph, const Point& pt, const bool fp8, const bool tuned, std::string& listText) const {
        const std::vector<int64_t> dims = {pt.bh, 1, pt.seq, D}, strides = {static_cast<int64_t>(pt.seq) * D, static_cast<int64_t>(pt.seq) * D, D, 1}, one = {1, 1, 1, 1};
        const auto type = fp8 ? cudnn_frontend::DataType_t::FP8_E4M3 : cudnn_frontend::DataType_t::BFLOAT16;
        graph.set_io_data_type(type).set_intermediate_data_type(cudnn_frontend::DataType_t::FLOAT).set_compute_data_type(cudnn_frontend::DataType_t::FLOAT);
        const auto q = graph.tensor(cudnn_frontend::graph::Tensor_attributes().set_name("Q").set_uid(UID_Q).set_dim(dims).set_stride(strides).set_data_type(type));
        const auto k = graph.tensor(cudnn_frontend::graph::Tensor_attributes().set_name("K").set_uid(UID_K).set_dim(dims).set_stride(strides).set_data_type(type));
        const auto v = graph.tensor(cudnn_frontend::graph::Tensor_attributes().set_name("V").set_uid(UID_V).set_dim(dims).set_stride(strides).set_data_type(type));
        std::shared_ptr<cudnn_frontend::graph::Tensor_attributes> o;
        if (fp8) {
            const auto scale = [&](const std::string& name, const int64_t uid) {
                return graph.tensor(cudnn_frontend::graph::Tensor_attributes().set_name(name).set_uid(uid).set_dim(one).set_stride(one).set_data_type(cudnn_frontend::DataType_t::FLOAT));
            };
            const auto sq = scale("descale_q", UID_SQ), sk = scale("descale_k", UID_SK), sv = scale("descale_v", UID_SV);
            // the scales of the softmax output (P, internal to the engine) and of the output (bf16 here): 1; the backend asks for all six
            const auto ds = scale("descale_s", UID_ONE_1), ss = scale("scale_s", UID_ONE_2), so = scale("scale_o", UID_ONE_3);
            auto options = cudnn_frontend::graph::SDPA_fp8_attributes().set_name("sdpa_fp8").set_generate_stats(false).set_attn_scale(1.f / std::sqrt(static_cast<float>(D)));
            if (pt.causal) { options.set_diagonal_alignment(cudnn_frontend::DiagonalAlignment_t::TOP_LEFT).set_diagonal_band_right_bound(0); }
            const auto out = graph.sdpa_fp8(q, k, v, sq, sk, sv, ds, ss, so, options);
            // the node also has the largest |P| and |O| as outputs, for programs that update their scales: this graph does not use them, but they need a shape
            for (const auto& amax : {out[2], out[3]}) { if (amax) { amax->set_dim(one).set_stride(one).set_data_type(cudnn_frontend::DataType_t::FLOAT); } }
            o = out[0];
        } else {
            auto options = cudnn_frontend::graph::SDPA_attributes().set_name("sdpa").set_generate_stats(false).set_attn_scale(1.f / std::sqrt(static_cast<float>(D)));
            if (pt.causal) { options.set_diagonal_alignment(cudnn_frontend::DiagonalAlignment_t::TOP_LEFT).set_diagonal_band_right_bound(0); }
            o = graph.sdpa(q, k, v, options)[0];
        }
        o->set_output(true).set_uid(UID_O).set_dim(dims).set_stride(strides).set_data_type(cudnn_frontend::DataType_t::BFLOAT16);
        E16_CUDNN_CHECK("validate", graph.validate());
        E16_CUDNN_CHECK("build_operation_graph", graph.build_operation_graph(handle));
        E16_CUDNN_CHECK("create_execution_plans", graph.create_execution_plans({cudnn_frontend::HeurMode_t::A}));
        std::ostringstream list;
        const int64_t plans = graph.get_execution_plan_count();
        for (int64_t i = 0; i < plans; ++i) {
            std::string name;
            E16_CUDNN_CHECK("get_plan_name_at_index", graph.get_plan_name_at_index(i, name));
            list << (i ? "; " : "") << name;
        }
        if (!tuned) { std::cout << "plans " << (fp8 ? "fp8" : "bf16") << " D=" << D << " S=" << pt.seq << " causal=" << pt.causal << ": " << plans << ": " << list.str() << std::endl; }
        E16_CUDNN_CHECK("check_support", graph.check_support());
        listText = std::to_string(plans) + " plans (" + list.str() + ")";
        return plans;
    }

    void row(const Point& pt, const bool fp8, const bool tuned, void* q, void* k, void* v, void* const (&scales)[4], __nv_bfloat16* o, const float* const (&ref)[3], int& position, const bool peaked) {
        const std::string name = std::string(fp8 ? "cudnn_fp8" : "cudnn_bf16") + (tuned ? "_autotune" : "");
        const auto prepare = [&] {
            std::unordered_map<int64_t, void*> pack = {{UID_Q, q}, {UID_K, k}, {UID_V, v}, {UID_O, o}};
            if (fp8) {
                pack[UID_SQ] = scales[0]; pack[UID_SK] = scales[1]; pack[UID_SV] = scales[2];
                for (const int64_t uid : {UID_ONE_1, UID_ONE_2, UID_ONE_3}) { pack[uid] = scales[3]; }
            }
            return pack;
        };
        cudnn_frontend::graph::Graph graph;
        std::string schedule = fp8 ? "both products in fp8" : "both products in bf16";
        void* workspace = nullptr;
        int64_t plans = 0;
        try {
            std::string list, plan;
            plans = build(graph, pt, fp8, tuned, list);
            if (tuned && plans < 2) { return; }   // one plan: nothing to choose
            E16_CUDNN_CHECK("build_plans", graph.build_plans(tuned ? cudnn_frontend::BuildPlanPolicy_t::ALL : cudnn_frontend::BuildPlanPolicy_t::HEURISTICS_CHOICE));
            int64_t workspaceBytes = 0;
            if (tuned) { workspaceBytes = graph.get_autotune_workspace_size(); } else { E16_CUDNN_CHECK("get_workspace_size", graph.get_workspace_size(workspaceBytes)); }
            if (workspaceBytes > 0) { FKLB_CUDA_CHECK(cudaMalloc(&workspace, static_cast<size_t>(workspaceBytes))); }
            if (tuned) {
                std::unordered_map<int64_t, void*> pack = prepare();
                E16_CUDNN_CHECK("autotune", graph.autotune(handle, pack, workspace));
                FKLB_CUDA_CHECK(cudaStreamSynchronize(stream));
            }
            E16_CUDNN_CHECK("get_plan_name", graph.get_plan_name(plan));
            schedule += "; cuDNN plan " + plan + (tuned ? "; kept by autotune() from " : "; first that builds of ") + list;
        } catch (const std::exception& e) {
            FKLB_CUDA_CHECK(cudaFree(workspace));
            if (tuned && plans == 0) { return; }   // no plan for this GPU: the row with cuDNN's own choice has the message
            writeRow(csv, repetitions, gpu, pt, name, ++position, 0, Timing{}, NAN, NAN, KernelFacts{}, schedule, 0, 0, 0, "", std::string("not run, cuDNN stopped at ") + e.what());
            return;
        }
        ++position;
        const auto launch = [&](std::unordered_map<int64_t, void*> pack) { E16_CUDNN_CHECK("execute", graph.execute(handle, pack, workspace)); };
        FKLB_CUDA_CHECK(cudaMemsetAsync(o, 0, static_cast<size_t>(pt.bh) * pt.seq * D * sizeof(__nv_bfloat16), stream));
        const bool profile = envString("E16_PROFILE", "0") == "1";   // one call per row, in an NVTX range, and no timing: for Nsight Compute (ncu --nvtx --nvtx-include 'regex:E16.*/')
        if (profile && !peaked) { nvtxRangePushA(("E16 " + name + " D=" + std::to_string(D) + " S=" + std::to_string(pt.seq) + " causal=" + std::to_string(pt.causal ? 1 : 0)).c_str()); }
        launch(prepare());
        FKLB_CUDA_CHECK(cudaGetLastError());
        FKLB_CUDA_CHECK(cudaStreamSynchronize(stream));
        if (profile && !peaked) { nvtxRangePop(); }
        double maxErr = 0.0, meanErr = 0.0;
        errorAgainst(pt, o, ref[0], ref[1], ref[2], maxErr, meanErr, 1.f, 0.f);
        if (peaked || profile) {
            writeRow(csv, repetitions, gpu, pt, name, position, 0, Timing{}, maxErr, meanErr, KernelFacts{}, schedule, 0, 0, 0, "", peaked ? peakedNote(o) : std::string("profile run: one call, not timed"));
        } else {
            const KernelFacts facts = captureFacts(stream, [&] { launch(prepare()); });
            if (fklb::gpuTime.used()) { FKLB_CUDA_CHECK(cudaMemsetAsync(o, 0, static_cast<size_t>(pt.bh) * pt.seq * D * sizeof(__nv_bfloat16), stream)); }
            const Timing t = timeCall(stream, prepare, launch, warmup, iters, blockMs, warmupMs);
            if (fklb::gpuTime.used()) {   // the output of the last traced call: a kernel could be wrong only under CUPTI
                double maxTraced = 0.0, meanTraced = 0.0;
                errorAgainst(pt, o, ref[0], ref[1], ref[2], maxTraced, meanTraced, 1.f, 0.f);
                maxErr = fklb::maxKeepNaN(maxErr, maxTraced);
                meanErr = fklb::maxKeepNaN(meanErr, meanTraced);
            }
            writeRow(csv, repetitions, gpu, pt, name, position, iters, t, maxErr, meanErr, facts, schedule, 0, 0, 0, "", "");
        }
        FKLB_CUDA_CHECK(cudaFree(workspace));
    }

    // one configuration; peaked: the check input (fp8 only, not timed)
    void run(const Point& pt, const bool peaked = false) {
        const size_t n = static_cast<size_t>(pt.bh) * pt.seq * D, perHead = static_cast<size_t>(pt.seq) * D;
        Inputs in;
        if (!peaked) { in = readInputs(D, pt.seq, pt.bh, inputDir() + "/" + inputName(D, pt.seq, pt.bh)); }
        const Fp8Inputs in8 = peaked ? peakedInputs() : fp8Inputs(pt, in);
        const Fp8References ref8(pt, in8);
        __nv_bfloat16* o = nullptr;
        FKLB_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&o), n * sizeof(__nv_bfloat16)));
        int8_t* x8[3]{uploaded(in8.x[0]), uploaded(in8.x[1]), uploaded(in8.x[2])};
        float* const scaleBuffer = uploaded(std::vector<float>{in8.scales[0], in8.scales[1], in8.scales[2], 1.f});
        void* const scales[4]{scaleBuffer, scaleBuffer + 1, scaleBuffer + 2, scaleBuffer + 3};
        __nv_bfloat16* x16[3]{nullptr, nullptr, nullptr};
        float* ref16[3]{nullptr, nullptr, nullptr};
        if (!peaked) {
            x16[0] = uploaded(in.q); x16[1] = uploaded(in.k); x16[2] = uploaded(in.v);
            for (int t = 0; t < 3; ++t) {
                FKLB_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&ref16[t]), 2 * perHead * sizeof(float)));
                gatherHeadsF32<false><<<static_cast<int>((2 * perHead + 255) / 256), 256>>>(x16[t], ref16[t], static_cast<long>(perHead), 0, pt.bh - 1, static_cast<long>(perHead));
            }
            FKLB_CUDA_CHECK(cudaGetLastError());
            FKLB_CUDA_CHECK(cudaDeviceSynchronize());
        }
        const float* const r8[3]{ref8.x[0], ref8.x[1], ref8.x[2]};
        const float* const r16[3]{ref16[0], ref16[1], ref16[2]};
        // ORDER: fp8 and bf16 change places from one configuration to the next and with E16_ROTATE, and so do own choice and autotune
        const bool swap = !peaked && (configIndex()++ + rotateOffset()) % 2 == 1;
        int position = 0;
        for (const bool fp8 : {!swap, swap}) {
            for (const bool tuned : {swap, !swap}) {
                if (peaked && tuned) { continue; }
                if (fp8 && variantWanted("cudnn_fp8")) { row(pt, true, tuned, x8[0], x8[1], x8[2], scales, o, r8, position, peaked); }
                if (!fp8 && !peaked && variantWanted("cudnn_bf16")) { row(pt, false, tuned, x16[0], x16[1], x16[2], scales, o, r16, position, false); }
            }
        }
        FKLB_CUDA_CHECK(cudaStreamSynchronize(stream));
        for (void* p : {static_cast<void*>(x8[0]), static_cast<void*>(x8[1]), static_cast<void*>(x8[2]), static_cast<void*>(scaleBuffer), static_cast<void*>(x16[0]), static_cast<void*>(x16[1]),
                        static_cast<void*>(x16[2]), static_cast<void*>(o), static_cast<void*>(ref16[0]), static_cast<void*>(ref16[1]), static_cast<void*>(ref16[2])}) {
            FKLB_CUDA_CHECK(cudaFree(p));
        }
    }
};

template <int D>
void runDim(fklb::CsvWriter& csv, fklb::AttentionRepetitions& repetitions, cudaStream_t stream, cudnnHandle_t handle, const std::vector<int>& seqs, const std::vector<int>& causals, const int tokens, const int minBh, const int fixedBh,
            const std::string& gpu) {
    Runner<D> runner{csv, repetitions, stream, handle, std::atoi(envString("E16_WARMUP", "10").c_str()), std::atoi(envString("E16_ITERS", "15").c_str()), std::atof(envString("E16_BLOCK_MS", "20").c_str()),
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
    std::cout << "e16_fp8_cudnn: " << versions.str() << std::endl;

    const std::vector<int> dims = envList("E16_DIMS", "64,128"), seqs = envList("E16_SEQS", "512,1024,2048,4096,8192"), causals = envList("E16_CAUSAL", "0,1");
    const int tokens = std::atoi(envString("E16_TOKENS", "262144").c_str()), minBh = std::atoi(envString("E16_MIN_BH", "4").c_str()), fixedBh = std::atoi(envString("E16_BH", "0").c_str());
    const std::string inputNotes = checkFp8InputFiles(dims, seqs, tokens, minBh, fixedBh);
    {
        fklb::AttentionRepetitions repetitions("e16_fp8_cudnn");
        fklb::CsvWriter csv("e16_fp8_cudnn.csv", fklb::gpuTime.title("E16 with cuDNN from C++: its fused attention node in fp8 (sdpa_fp8) and in bf16 (sdpa)"), E16_LIBRARY_COLUMNS,
                            std::string(E16_FP8_COMMON_NOTES) + "; " + versions.str() + "; cudnn_fp8 = the FP8 attention node on e4m3 Q, K, V with one descale each, both products in fp8, bf16 output; "
                            "cudnn_bf16 = the attention node on E16's bf16 inputs, both products in bf16, its error against their fp32 attention; BHSD dims (BH, 1, S, D), scale 1/sqrt(D), causal = "
                            "top-left diagonal, no statistics; plans: heuristics A, the first plan that builds; the rows *_autotune: the same calls with the plan that cuDNN's autotune() kept, before the timing "
                            "and on the same buffers, only where the list has more than one plan; the column schedule has the plan and the list; a row without a plan for this "
                            "GPU has blocks = 0, the step that failed and cuDNN's message; ORDER: fp8 and bf16, and own choice and autotune, change places from one configuration to the next and with E16_ROTATE; block_q, block_kv, num_warps, split_kv "
                            "not used" + inputNotes);
        for (const int d : dims) {
            if (d == 64) { runDim<64>(csv, repetitions, stream, handle, seqs, causals, tokens, minBh, fixedBh, prop.name); }
            else if (d == 128) { runDim<128>(csv, repetitions, stream, handle, seqs, causals, tokens, minBh, fixedBh, prop.name); }
            else { throw std::runtime_error("head dimension " + std::to_string(d) + " is not compiled"); }
        }
    }
    const std::string libraries = loadedLibraries();
    std::ofstream("e16_fp8_cudnn_libraries.txt") << versions.str() << "\nlibraries mapped at the end of the run: " << libraries << "\n";
    cudnnDestroy(handle);
    FKLB_CUDA_CHECK(cudaStreamDestroy(stream));
    return 0;
}
