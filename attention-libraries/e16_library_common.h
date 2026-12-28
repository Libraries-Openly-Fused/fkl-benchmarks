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

// E16 with other attention libraries (E16-COMPOSE): the parts that e16_cudnn.cu and e16_cutlass.cu share. This is E16's infrastructure, copied from
// fkl-self/attention/e16_attention.cu (main fb7ed6a, which is not changed) so that both programs measure and check exactly as E16 does. It uses no FKL object:
//   - the input files of E16 (Inputs, inputName, sizedParts, readInputs: copied). These programs only READ them: e16_attention_cu writes them, and it runs
//     first with the same E16_INPUT_DIR. A missing file stops the program. The notes of the CSV record the size and SHA-256 of every file, as E16's notes do,
//     and a re-quantisation check of the e4m3 K and V: E16's quantizeTokens (copied, fp8 branch) run on the file's bf16 K and V must give the file's e4m3
//     bytes and scales exactly, or the program stops;
//   - E16's fp32 reference of two heads (gatherHeadsF32, gatherHeadsQuant, referenceAttention, errorAgainst: copied);
//   - E16's timeCall, with a cudaStream_t in place of fk::Stream (otherwise copied), and its Timing, configIndex, rotateOffset and nowMs;
//   - E16's captureFacts, with the kernel nodes read through the driver API (cuGraphKernelNodeGetParams), because cuDNN's runtime-compiled kernels are
//     loaded as modules that cudaFuncGetAttributes cannot name. Changes against E16: the full kernel name (E16 cuts it at 70 characters) and the block as
//     x x y x z (E16 prints the thread count); and no blocks_per_SM or occupancy for a node whose block is 1 x 1 x 1 (cuDNN 9.29's TensorIR pointwise kernel:
//     its captured node says 1 x 1 x 1, while CUPTI records its launches with 128 threads, so an occupancy computed from the node would be wrong; its launch comes
//     from the record's nsys and ncu);
//   - every block of timeCall on its own, in <program>_repetitions.csv (common/repetitions_csv.h), as E16 writes it;
//   - E16's CSV columns. Library facts go in the column schedule (E16: the attention kernel's schedule).
#pragma once

#include <common/csv_writer.h>
#include <common/cuda_timing.h>
#include <common/nan_safe.h>
#include <common/repetitions_csv.h>
#include <common/sha256.h>
#include <common/status_check.h>

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <unistd.h>

namespace {

// ------------------------------------------------------------------------------------------------------------------------------------------------------ inputs (E16's files)
struct Inputs {
    std::vector<__nv_bfloat16> q, k, v;
    std::vector<int8_t> k8, v8, kf8, vf8;     // int8 and e4m3 (stored as bytes) K and V
    std::vector<float> k8s, v8s, kf8s, vf8s;  // their per-token scales
};

// The input file of a configuration (e16_attention.cu): Q, K, V (bf16, BH x S x D each), then K and V in int8, each followed by its fp32 scales (BH x S),
// then K and V in e4m3, each followed by its scales. Raw bytes, little-endian, no header; 10 n + 16 BH S bytes for n = BH S D.
std::string inputDir() { return std::getenv("E16_INPUT_DIR") ? std::getenv("E16_INPUT_DIR") : "."; }
std::string inputName(const int d, const int seq, const int bh) {
    return "e16_input_d" + std::to_string(d) + "_s" + std::to_string(seq) + "_bh" + std::to_string(bh) + ".bin";
}

std::vector<std::pair<char*, std::streamsize>> sizedParts(Inputs& in, const int d, const int seq, const int bh) {
    const size_t n = static_cast<size_t>(bh) * seq * d, tokens = static_cast<size_t>(bh) * seq;
    in.q.resize(n); in.k.resize(n); in.v.resize(n);
    in.k8.resize(n); in.v8.resize(n); in.kf8.resize(n); in.vf8.resize(n);
    in.k8s.resize(tokens); in.v8s.resize(tokens); in.kf8s.resize(tokens); in.vf8s.resize(tokens);
    const auto bytesOf = [](auto& vec) { return std::make_pair(reinterpret_cast<char*>(vec.data()), static_cast<std::streamsize>(vec.size() * sizeof(vec[0]))); };
    return {bytesOf(in.q), bytesOf(in.k), bytesOf(in.v), bytesOf(in.k8), bytesOf(in.k8s), bytesOf(in.v8), bytesOf(in.v8s),
            bytesOf(in.kf8), bytesOf(in.kf8s), bytesOf(in.vf8), bytesOf(in.vf8s)};
}

// a file of another size stops the program
Inputs readInputs(const int d, const int seq, const int bh, const std::string& path) {
    Inputs in;
    const auto parts = sizedParts(in, d, seq, bh);
    const size_t expected = 10 * static_cast<size_t>(bh) * seq * d + 16 * static_cast<size_t>(bh) * seq;
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("cannot read " + path + " (the input files are written by e16_attention_cu: run it first with the same E16_INPUT_DIR)");
    const size_t size = static_cast<size_t>(f.tellg());
    if (size != expected) throw std::runtime_error(path + " has " + std::to_string(size) + " bytes, " + std::to_string(expected) + " expected");
    f.seekg(0);
    for (const auto& part : parts) f.read(part.first, part.second);
    if (!f) throw std::runtime_error("cannot read " + path);
    return in;
}

// E16's quantizeTokens, the e4m3 branch (scale = max|x| / 448, the e4m3 byte of x / scale with saturation to the finite range)
void quantizeTokensE4m3(const std::vector<__nv_bfloat16>& x, const int d, std::vector<int8_t>& q, std::vector<float>& scales) {
    const size_t tokens = x.size() / d;
    q.resize(x.size());
    scales.resize(tokens);
    for (size_t t = 0; t < tokens; ++t) {
        float mx = 0.f;
        for (int e = 0; e < d; ++e) { mx = std::fmax(mx, std::fabs(__bfloat162float(x[t * d + e]))); }
        const float sc = mx > 0.f ? mx / 448.f : 1.f;
        scales[t] = sc;
        for (int e = 0; e < d; ++e) {
            const float v = __bfloat162float(x[t * d + e]) / sc;
            q[t * d + e] = static_cast<int8_t>(__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3));
        }
    }
}

// The input file of every configuration of this run: it must exist (a missing file stops the program), its size and SHA-256 go into the notes of the CSV, and its
// e4m3 K and V must be E16's quantisation of its bf16 K and V, byte for byte and scale for scale (otherwise the program stops).
std::string checkInputFiles(const std::vector<int>& dims, const std::vector<int>& seqs, const int tokens, const int minBh, const int fixedBh) {
    std::string notes = "; input files in " + inputDir() + " (read only; written by e16_attention_cu):";
    for (const int d : dims) {
        for (const int seq : seqs) {
            const int bh = fixedBh > 0 ? fixedBh : std::max(minBh, tokens / seq);
            const std::string path = inputDir() + "/" + inputName(d, seq, bh);
            const Inputs in = readInputs(d, seq, bh, path);
            std::vector<int8_t> kq, vq;
            std::vector<float> ks, vs;
            quantizeTokensE4m3(in.k, d, kq, ks);
            quantizeTokensE4m3(in.v, d, vq, vs);
            size_t byteDiff = 0, scaleDiff = 0;
            for (size_t i = 0; i < kq.size(); ++i) { byteDiff += (kq[i] != in.kf8[i]) + (vq[i] != in.vf8[i]); }
            for (size_t t = 0; t < ks.size(); ++t) {
                scaleDiff += (std::memcmp(&ks[t], &in.kf8s[t], sizeof(float)) != 0) + (std::memcmp(&vs[t], &in.vf8s[t], sizeof(float)) != 0);
            }
            std::ifstream f(path, std::ios::binary | std::ios::ate);
            const long long bytes = f ? static_cast<long long>(f.tellg()) : -1;
            const std::string hash = fklb::sha256File(path);
            const std::string requant = "e4m3 re-quantisation of the file's bf16 K and V: " + std::to_string(byteDiff) + " of " + std::to_string(2 * kq.size()) + " bytes and " +
                                        std::to_string(scaleDiff) + " of " + std::to_string(2 * ks.size()) + " scales differ";
            std::cout << "input " << path << " (read): " << bytes << " bytes, sha256 " << hash << "; " << requant << std::endl;
            if (byteDiff != 0 || scaleDiff != 0) { throw std::runtime_error(path + ": its e4m3 K and V are not E16's quantisation of its bf16 K and V (" + requant + ")"); }
            notes += " " + inputName(d, seq, bh) + " " + std::to_string(bytes) + " bytes sha256 " + hash + " (" + requant + ");";
        }
    }
    return notes;
}

// ------------------------------------------------------------------------------------------------------------------------------------------------------ E16's reference
template <bool FP8>
__global__ void gatherHeadsF32(const __nv_bfloat16* x, float* out, const long headStride, const long head0, const long head1, const long perHead) {
    const long i = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= 2 * perHead) { return; }
    const long which = i / perHead, r = i % perHead;
    out[i] = __bfloat162float(x[(which == 0 ? head0 : head1) * headStride + r]);
}
template <bool FP8>
__global__ void gatherHeadsQuant(const int8_t* q, const float* scales, float* out, const long headStride, const long head0, const long head1, const long perHead, const int d) {
    const long i = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= 2 * perHead) { return; }
    const long which = i / perHead, r = i % perHead;
    const long head = which == 0 ? head0 : head1;
    float v;
    if constexpr (FP8) {
        __nv_fp8_e4m3 f8;
        f8.__x = static_cast<__nv_fp8_storage_t>(q[head * headStride + r]);
        v = static_cast<float>(f8);
    } else {
        v = static_cast<float>(q[head * headStride + r]);
    }
    out[i] = v * scales[head * (headStride / d) + r / d];
}

// one block per (query row, checked head); scores of the whole row in shared memory; plain fp32
__global__ void referenceAttention(const float* q, const float* k, const float* v, float* out, const int seq, const int d, const bool causal, const float scale) {
    extern __shared__ float s[];
    __shared__ float red[32];
    const int row = blockIdx.x, h = blockIdx.y;
    const float* qi = q + (static_cast<size_t>(h) * seq + row) * d;
    const float* kh = k + static_cast<size_t>(h) * seq * d;
    const float* vh = v + static_cast<size_t>(h) * seq * d;
    const int kvEnd = causal ? row + 1 : seq;
    float m = -FLT_MAX;
    for (int j = threadIdx.x; j < kvEnd; j += blockDim.x) {
        float acc = 0.f;
        for (int e = 0; e < d; ++e) { acc += qi[e] * kh[static_cast<size_t>(j) * d + e]; }
        s[j] = acc * scale;
        m = fmaxf(m, s[j]);
    }
    for (int o = 16; o > 0; o >>= 1) { m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o)); }
    if ((threadIdx.x & 31) == 0) { red[threadIdx.x >> 5] = m; }
    __syncthreads();
    m = -FLT_MAX;
    for (int w = 0; w < static_cast<int>(blockDim.x >> 5); ++w) { m = fmaxf(m, red[w]); }
    __syncthreads();
    float l = 0.f;
    for (int j = threadIdx.x; j < kvEnd; j += blockDim.x) {
        s[j] = expf(s[j] - m);
        l += s[j];
    }
    for (int o = 16; o > 0; o >>= 1) { l += __shfl_xor_sync(0xffffffffu, l, o); }
    if ((threadIdx.x & 31) == 0) { red[threadIdx.x >> 5] = l; }
    __syncthreads();
    l = 0.f;
    for (int w = 0; w < static_cast<int>(blockDim.x >> 5); ++w) { l += red[w]; }
    __syncthreads();
    for (int e = threadIdx.x; e < d; e += blockDim.x) {
        float acc = 0.f;
        for (int j = 0; j < kvEnd; ++j) { acc += s[j] * vh[static_cast<size_t>(j) * d + e]; }
        out[(static_cast<size_t>(h) * seq + row) * d + e] = acc / l;
    }
}

struct Point {
    int d, seq, bh;
    bool causal;
};

float outputValue(const __nv_bfloat16 x) { return __bfloat162float(x); }
float outputValue(const __half x) { return __half2float(x); }

// error of the output o (bf16 or fp16, BH x S x D) against the reference of two heads (E16's Runner::errorAgainst)
template <typename T>
void errorAgainst(const Point& pt, const T* o, const float* qRef, const float* kRef, const float* vRef, double& maxErr, double& meanErr, const float affA, const float affB) {
    const size_t perHead = static_cast<size_t>(pt.seq) * pt.d;
    float* ref = nullptr;
    FKLB_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&ref), 2 * perHead * sizeof(float)));
    const dim3 grid(pt.seq, 2);
    const size_t smem = static_cast<size_t>(pt.seq) * sizeof(float);
    if (smem > 48 * 1024) { FKLB_CUDA_CHECK(cudaFuncSetAttribute(referenceAttention, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem))); }
    referenceAttention<<<grid, 128, smem>>>(qRef, kRef, vRef, ref, pt.seq, pt.d, pt.causal, 1.f / std::sqrt(static_cast<float>(pt.d)));
    FKLB_CUDA_CHECK(cudaGetLastError());
    std::vector<float> hRef(2 * perHead);
    FKLB_CUDA_CHECK(cudaMemcpy(hRef.data(), ref, hRef.size() * sizeof(float), cudaMemcpyDeviceToHost));
    FKLB_CUDA_CHECK(cudaFree(ref));
    std::vector<T> hOut(2 * perHead);
    FKLB_CUDA_CHECK(cudaMemcpy(hOut.data(), o, perHead * sizeof(T), cudaMemcpyDeviceToHost));
    FKLB_CUDA_CHECK(cudaMemcpy(hOut.data() + perHead, o + static_cast<size_t>(pt.bh - 1) * perHead, perHead * sizeof(T), cudaMemcpyDeviceToHost));
    maxErr = 0.0;
    double sum = 0.0;
    for (size_t i = 0; i < hRef.size(); ++i) {
        const double r = static_cast<double>(hRef[i]) * affA + affB;
        const double e = std::fabs(static_cast<double>(outputValue(hOut[i])) - r);
        maxErr = fklb::maxKeepNaN(maxErr, e);
        sum += e;
    }
    meanErr = sum / static_cast<double>(hRef.size());
}

// The fp32 copies of the two checked heads (the first and the last) of one configuration: bf16 Q, K, V as they are, and the dequantised e4m3 K and V
struct References {
    float *q{nullptr}, *k{nullptr}, *v{nullptr}, *kF8{nullptr}, *vF8{nullptr};
    References(const Point& pt, const __nv_bfloat16* dq, const __nv_bfloat16* dk, const __nv_bfloat16* dv, const int8_t* kf8, const float* kf8s, const int8_t* vf8, const float* vf8s) {
        const size_t perHead = static_cast<size_t>(pt.seq) * pt.d;
        const long headStride = static_cast<long>(perHead);
        const long head0 = 0, head1 = pt.bh - 1;
        const int gathers = static_cast<int>((2 * perHead + 255) / 256);
        for (float** p : {&q, &k, &v, &kF8, &vF8}) { FKLB_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(p), 2 * perHead * sizeof(float))); }
        gatherHeadsF32<false><<<gathers, 256>>>(dq, q, headStride, head0, head1, static_cast<long>(perHead));
        gatherHeadsF32<false><<<gathers, 256>>>(dk, k, headStride, head0, head1, static_cast<long>(perHead));
        gatherHeadsF32<false><<<gathers, 256>>>(dv, v, headStride, head0, head1, static_cast<long>(perHead));
        gatherHeadsQuant<true><<<gathers, 256>>>(kf8, kf8s, kF8, headStride, head0, head1, static_cast<long>(perHead), pt.d);
        gatherHeadsQuant<true><<<gathers, 256>>>(vf8, vf8s, vF8, headStride, head0, head1, static_cast<long>(perHead), pt.d);
        FKLB_CUDA_CHECK(cudaGetLastError());
        FKLB_CUDA_CHECK(cudaDeviceSynchronize());
    }
    ~References() {
        for (float* p : {q, k, v, kF8, vF8}) { cudaFree(p); }
    }
    References(const References&) = delete;
    References& operator=(const References&) = delete;
};

// ------------------------------------------------------------------------------------------------------------------------------------------------------ infrastructure
std::string envString(const char* name, const std::string& fallback) {
    const char* v = std::getenv(name);
    return v ? std::string(v) : fallback;
}
std::vector<int> envList(const char* name, const std::string& fallback) {
    std::vector<int> out;
    std::stringstream ss(envString(name, fallback));
    std::string item;
    while (std::getline(ss, item, ',')) { out.push_back(std::stoi(item)); }
    return out;
}
bool variantWanted(const std::string& name) {
    const std::string list = envString("E16_VARIANTS", "");
    if (list.empty()) { return true; }
    std::stringstream ss(list);
    std::string prefix;
    while (std::getline(ss, prefix, ',')) { if (name.rfind(prefix, 0) == 0) { return true; } }
    return false;
}

struct KernelFacts {
    int kernels{-1};
    std::string text;
};

// capture one call into a graph and read its kernel nodes: the number of kernels, and for each its name, grid, block, registers, local memory, shared memory and
// blocks per SM. Driver API: CUfunction nodes (modules: cuDNN's runtime-compiled kernels) and CUkernel nodes (the program's own kernels) are both named.
KernelFacts captureFacts(cudaStream_t stream, const std::function<void()>& run) {
    KernelFacts facts;
    cudaGraph_t graph = nullptr;
    try {
        FKLB_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
        run();
        FKLB_CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
        size_t n = 0;
        FKLB_CUDA_CHECK(cudaGraphGetNodes(graph, nullptr, &n));
        std::vector<cudaGraphNode_t> nodes(n);
        FKLB_CUDA_CHECK(cudaGraphGetNodes(graph, nodes.data(), &n));
        int dev = 0, maxThreadsSM = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&maxThreadsSM, cudaDevAttrMaxThreadsPerMultiProcessor, dev);
        int count = 0;
        std::ostringstream text;
        for (const cudaGraphNode_t node : nodes) {
            cudaGraphNodeType type;
            FKLB_CUDA_CHECK(cudaGraphNodeGetType(node, &type));
            if (type != cudaGraphNodeTypeKernel) { continue; }
            CUDA_KERNEL_NODE_PARAMS kp{};
            if (cuGraphKernelNodeGetParams(reinterpret_cast<CUgraphNode>(node), &kp) != CUDA_SUCCESS) { throw std::runtime_error("cuGraphKernelNodeGetParams failed"); }
            CUfunction func = kp.func;
            if (func == nullptr && kp.kern != nullptr && cuKernelGetFunction(&func, kp.kern) != CUDA_SUCCESS) { throw std::runtime_error("cuKernelGetFunction failed"); }
            const char* name = nullptr;
            int regs = -1, local = -1, sharedStatic = -1, blocksPerSM = 0;
            const int threads = static_cast<int>(kp.blockDimX * kp.blockDimY * kp.blockDimZ);
            if (func != nullptr) {
                cuFuncGetName(&name, func);
                cuFuncGetAttribute(&regs, CU_FUNC_ATTRIBUTE_NUM_REGS, func);
                cuFuncGetAttribute(&local, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, func);
                cuFuncGetAttribute(&sharedStatic, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, func);
                cuOccupancyMaxActiveBlocksPerMultiprocessor(&blocksPerSM, func, threads, kp.sharedMemBytes);
            }
            if (count++) { text << " ; "; }
            text << (name ? name : "?") << " grid " << kp.gridDimX << "x" << kp.gridDimY << "x" << kp.gridDimZ << " block " << kp.blockDimX << "x" << kp.blockDimY << "x" << kp.blockDimZ
                 << " regs " << regs << " local_B " << local << " static_smem_B " << sharedStatic << " dynamic_smem_B " << kp.sharedMemBytes;
            if (threads == 1) {
                text << " blocks_per_SM and occupancy not computed (the captured node's block is 1x1x1)";
            } else {
                text << " blocks_per_SM " << blocksPerSM << " occupancy " << (maxThreadsSM > 0 ? 100.0 * blocksPerSM * threads / maxThreadsSM : 0.0) << "%";
            }
        }
        facts.kernels = count;
        facts.text = text.str();
    } catch (const std::exception& e) {
        facts.kernels = -1;
        facts.text = std::string("capture failed: ") + e.what();
        cudaGetLastError();
        if (graph == nullptr) {
            cudaGraph_t dummy = nullptr;
            cudaStreamEndCapture(stream, &dummy);
            if (dummy) { cudaGraphDestroy(dummy); }
        }
    }
    if (graph) { cudaGraphDestroy(graph); }
    return facts;
}

struct Timing {
    double median{0}, min{0}, max{0};   // per call, from blocks of back-to-back calls
    double single{0};                    // median of single calls, each synchronised (the launch latency of the call is in it)
    int reps{0};                         // calls per block
    long long tStartMs{0}, tEndMs{0};    // wall clock (ms since the epoch) at the start of the first block and at the end of the last block: joined with the SM clock sampler by scripts/e16_join_clock.py
    double prepUs{0};                    // host time of building the argument set of one call (and releasing the one it replaces), mean over the calls of the blocks and of the single calls
    std::vector<double> intervals;       // ms of every block (all its calls), in the order of measurement: the repetitions of <program>_repetitions.csv
    double startUs{0};                   // CPU time to start one call, median over the blocks
    double gateMs{0};                    // length of the gate in front of every block, 0: none (E16_GATE)
    int repeated{0};                     // blocks that did not count, because the gate had opened before their last call was started
    std::string mark;                    // for the column note: a row that is not measured as the others of its point
};
int& configIndex() { static int index = 0; return index; }
int rotateOffset() { static const int offset = std::atoi(std::getenv("E16_ROTATE") ? std::getenv("E16_ROTATE") : "0"); return offset; }
long long nowMs() { return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch()).count(); }
// THE GATE. A block of calls that are about as short as the time of the CPU to start one has the time of the CPU: the GPU waits between them. A row with such calls gets a gate: in front of every block a
// host function in the stream that sleeps for GATE_US, then GATE_RUN_UP calls that are not timed, then the first event, the block of GATE_CALLS calls, the second event. When the gate opens, all of them
// are in the queue, and the GPU has no gap. A block counts only if its first event was still waiting when its last call had been started; otherwise it is repeated with a gate twice as long, and after
// GATE_TRIES of them in a row the row is measured without the gate and says so in its note. The environment variable E16_GATE, the same for C++ and Python:
//   0, or not set   no row has a gate
//   auto            a row has the gate if the CPU needs more than half of the time of a call to start it (medians of five blocks of 4 calls); its note then begins with GATE OF ITS OWN
//   all             every row has it: only to see what a pause does to a GPU
// Only a program that asks for it in its code can have it (gateAllowed): those of the other libraries do, FKL's (e16_fp8.cu) does not, whatever E16_GATE is. WHY NOT EVERY ROW: a pause changes the
// state of the GPU. RTX 4090, 30 ms against no gate, calls that are right both ways: kernels that run at the power limit are faster after a pause (65,536 tokens: FKL's fp8 row up to 6.3 %, CUTLASS up
// to 6.1 %), the others are not (cuDNN 0.9 % at most), and none was slower by more than 0.5 %; after a pause of 300 ms the clock was 5 % lower. So the rows that need no gate are measured under load.
// The queue held 1,020 commands behind a closed gate on that GPU, kernels and copies. Warm-up and single calls: no gate.
constexpr long GATE_US = 30000, GATE_MAX_US = 480000;
constexpr int GATE_RUN_UP = 20, GATE_CALLS = 100, GATE_TRIES = 4;

// E16's timeCall (e16_attention.cu), with a cudaStream_t: iters blocks of `reps` calls enqueued back to back between two events (reps chosen from a first call so that a
// block lasts about blockMs), then iters single calls, each between two events and synchronised. Every call launches its own argument set (prepare()), built before the
// events; prepUs is the host time of that. The warm-up lasts at least `warmup` calls and at least warmupMs of GPU time.
template <typename Prepare, typename Launch>
Timing timeCall(cudaStream_t stream, const Prepare& prepare, const Launch& launch, const int warmup, const int iters, const double blockMs, const double warmupMs, const bool gateAllowed = false) {
    using Clock = std::chrono::steady_clock;
    constexpr int MAX_REPS = 200;
    cudaEvent_t a, b;
    FKLB_CUDA_CHECK(cudaEventCreate(&a));
    FKLB_CUDA_CHECK(cudaEventCreate(&b));
    std::vector<decltype(prepare())> sets(MAX_REPS, prepare());
    double prepNs = 0.0;
    long prepCalls = 0;
    double startUs = 0.0;   // of the last block: CPU time to start one of its calls
    bool waiting = false;   // of the last block with a gate: was its first event still waiting when its last call had been started?
    const auto elapsed = [&](const int calls, const long gateUs = 0) {
        const auto h0 = Clock::now();
        std::atomic_signal_fence(std::memory_order_seq_cst);
        for (int i = 0; i < calls; ++i) { sets[i] = prepare(); }
        fklb::preparedBarrier(sets);
        std::atomic_signal_fence(std::memory_order_seq_cst);
        prepNs += std::chrono::duration<double, std::nano>(Clock::now() - h0).count();
        prepCalls += calls;
        if (gateUs > 0) {
            FKLB_CUDA_CHECK(cudaLaunchHostFunc(stream, [](void* us) { usleep(static_cast<useconds_t>(reinterpret_cast<std::uintptr_t>(us))); }, reinterpret_cast<void*>(gateUs)));
            for (int i = 0; i < GATE_RUN_UP; ++i) { launch(sets[i % calls]); }
        }
        FKLB_CUDA_CHECK(cudaEventRecord(a, stream));
        const auto c0 = Clock::now();
        for (int i = 0; i < calls; ++i) { launch(sets[i]); }
        startUs = std::chrono::duration<double, std::micro>(Clock::now() - c0).count() / calls;
        FKLB_CUDA_CHECK(cudaEventRecord(b, stream));
        if (gateUs > 0) {
            FKLB_CUDA_CHECK(cudaGetLastError());   // of the launches
            waiting = cudaEventQuery(a) == cudaErrorNotReady;
            cudaGetLastError();                    // "not ready" stays as the last error, and the next launch would take it for its own
        }
        FKLB_CUDA_CHECK(cudaEventSynchronize(b));
        float f = 0.f;
        FKLB_CUDA_CHECK(cudaEventElapsedTime(&f, a, b));
        return static_cast<double>(f);
    };
    for (int i = 0; i < warmup; ++i) { launch(prepare()); }
    FKLB_CUDA_CHECK(cudaStreamSynchronize(stream));
    for (double spent = 0.0; spent < warmupMs;) { spent += elapsed(4); }
    const double first = std::max(elapsed(1), 1e-3);
    const int plainReps = std::max(1, std::min(MAX_REPS, static_cast<int>(std::ceil(blockMs / first))));
    int reps = plainReps, repeated = 0;
    long gateUs = 0;
    std::string mark;
    const std::string gate = envString("E16_GATE", "0");
    if (gate != "0" && gate != "auto" && gate != "all") { throw std::runtime_error("E16_GATE is " + gate + ", not 0, auto or all"); }
    if (gateAllowed && gate != "0") {
        std::vector<double> start, call;   // us
        for (int i = 0; i < 5; ++i) {
            const double block = 1000.0 * elapsed(4);
            start.push_back(startUs);
            call.push_back((block - startUs) / 4);   // the GPU waits for the first call of the block; then, if the calls are long enough, it has the next one in the queue
        }
        std::sort(start.begin(), start.end());
        std::sort(call.begin(), call.end());
        if (gate == "all" || start[2] > 0.5 * call[2]) {
            gateUs = GATE_US;
            const double gpu = std::max(250.0 * elapsed(4, gateUs), 1e-3);
            reps = std::max(1, std::min(GATE_CALLS, static_cast<int>(std::ceil(1000.0 * blockMs / gpu))));
            std::ostringstream text;
            text << std::fixed << std::setprecision(1) << "GATE OF ITS OWN: the CPU needs " << start[2] << " us to start a call of " << gpu << " us";
            if (gate == "auto") { mark = text.str(); }
        }
    }
    prepNs = 0.0;   // the preparation is reported for the measured blocks and single calls
    prepCalls = 0;
    std::vector<double> intervals, blocks, singles, starts;
    long long tStart = nowMs();
    for (int failed = 0; static_cast<int>(intervals.size()) < iters;) {
        const double ms = elapsed(reps, gateUs);
        if (gateUs == 0 || waiting) {
            intervals.push_back(ms);
            starts.push_back(startUs);
            failed = 0;
            continue;
        }
        ++repeated;
        if (++failed < GATE_TRIES) {
            gateUs = std::min(2 * gateUs, GATE_MAX_US);
            continue;
        }
        mark = "NO GATE: the first event did not wait in " + std::to_string(repeated) + " blocks; the time can be the one of the CPU";
        gateUs = 0;
        reps = plainReps;
        intervals.clear();
        starts.clear();
        tStart = nowMs();
    }
    const long long tEnd = nowMs();
    for (int i = 0; i < iters; ++i) { singles.push_back(elapsed(1)); }
    FKLB_CUDA_CHECK(cudaGetLastError());
    FKLB_CUDA_CHECK(cudaEventDestroy(a));
    FKLB_CUDA_CHECK(cudaEventDestroy(b));
    for (const double interval : intervals) { blocks.push_back(interval / reps); }
    std::sort(blocks.begin(), blocks.end());
    std::sort(starts.begin(), starts.end());
    std::sort(singles.begin(), singles.end());
    return {blocks[blocks.size() / 2], blocks.front(), blocks.back(), singles[singles.size() / 2], reps, tStart, tEnd, prepNs / static_cast<double>(prepCalls) / 1000.0, intervals,
            starts[starts.size() / 2], gateUs / 1000.0, repeated, mark};
}

std::string clean(std::string text) {   // commas and line breaks become ';', so that the text stays one field for readers that split lines on commas
    for (char& c : text) { if (c == ',' || c == '\n' || c == '\r') { c = ';'; } }
    return text;
}

// E16's columns (e16_attention.cu), in its order
#define E16_LIBRARY_COLUMNS                                                                                                                                              \
    {"gpu", "variant", "d", "seq", "bh", "causal", "position", "blocks", "calls_per_block", "t_start_ms", "t_end_ms", "time_ms_median", "time_ms_min", "time_ms_max",       \
     "single_ms_median", "tflops_median", "max_abs_err", "mean_abs_err", "kernels", "schedule", "block_q", "block_kv", "num_warps", "split_kv", "kernel_facts", "note",       \
     "prep_us_per_call", "start_us_per_call", "gate_ms", "blocks_repeated"}

// the notes of <program>_repetitions.csv
const char* const E16_REPETITIONS_NOTES = "a repetition = one block of `calls` calls enqueued back to back between two CUDA events, in the order of measurement, after the warm-up of its row; the rows are in <program>.csv";

// one row of E16's CSV (E16's Runner::row; schedule, blockQ, blockKV, numWarps and splitKV are given by the program), and every block of it as a repetition
void writeRow(fklb::CsvWriter& csv, fklb::RepetitionsCsv& repetitions, const std::string& gpu, const Point& pt, const std::string& variant, const int position, const int iters, const Timing& t, const double maxErr,
              const double meanErr, const KernelFacts& kf, const std::string& schedule, const int blockQ, const int blockKV, const int numWarps, const std::string& splitKV,
              const std::string& note) {
    const double flops = 4.0 * pt.bh * static_cast<double>(pt.seq) * pt.seq * pt.d * (pt.causal ? 0.5 : 1.0);
    const double tflops = t.median > 0 ? flops / (t.median * 1e-3) / 1e12 : 0.0;
    std::ostringstream prep, start, gateMs, again;   // empty in profile mode (reps = 0), where nothing is timed
    if (t.reps > 0) { prep << std::setprecision(9) << t.prepUs; start << std::setprecision(4) << t.startUs; gateMs << t.gateMs; again << t.repeated; }
    csv.row(gpu, variant, pt.d, pt.seq, pt.bh, pt.causal ? 1 : 0, position, iters, t.reps, t.tStartMs, t.tEndMs, t.median, t.min, t.max, t.single, tflops, maxErr, meanErr, kf.kernels,
            clean(schedule), blockQ, blockKV, numWarps, splitKV, clean(kf.text), clean(t.mark + (t.mark.empty() || note.empty() ? "" : "; ") + note), prep.str(), start.str(), gateMs.str(), again.str());
    csv.flush();
    if (t.reps > 0) { repetitions.alone("d" + std::to_string(pt.d) + "_c" + (pt.causal ? "1" : "0") + "_s" + std::to_string(pt.seq), variant, t.intervals, t.reps); }
    std::cout << variant << " D=" << pt.d << " S=" << pt.seq << " BH=" << pt.bh << " causal=" << pt.causal << ": " << t.median << " ms (" << t.reps << " calls per block), single " << t.single
              << " ms, " << tflops << " TFLOP/s, preparation " << t.prepUs << " us per call, max err " << maxErr << ", mean err " << meanErr << ", kernels " << kf.kernels
              << (note.empty() ? "" : " | " + note) << (t.mark.empty() ? "" : " | " + t.mark) << std::endl;
}

// the notes of E16's CSV that hold for these programs too
const char* const E16_LIBRARY_COMMON_NOTES =
    "bf16 Q, K, V (BH, S, D) contiguous, normal(0, 1), fp32 accumulation, bf16 output; inputs: E16's files e16_input_d<D>_s<S>_bh<BH>.bin of E16_INPUT_DIR (written by e16_attention_cu, "
    "only read here; the size and SHA-256 of every file and the result of the e4m3 re-quantisation check are at the end of these notes); time_ms_* = per call, from `blocks` blocks of "
    "`calls_per_block` calls enqueued back to back between two CUDA events (the GPU time of the call, no host gap between calls; the block lasts about E16_BLOCK_MS), after a warm-up of "
    "at least E16_WARMUP_MS of GPU time; E16's timeCall with a cudaStream_t; every call launches its own argument set, rebuilt before the events; prep_us_per_call = host time "
    "(steady_clock) of building that set and releasing the one it replaces, per call; start_us_per_call = CPU time to start one call; gate_ms = length of the gate in front of every block (E16_GATE; 0: none), blocks_repeated = blocks that did not count because the gate had opened too early; position = place of the variant in the order of its configuration (ORDER: the three groups "
    "{plain}, {epilogue}, {fp8 dequant} rotated by (configuration + E16_ROTATE) mod 3); t_start_ms and t_end_ms = wall clock of the blocks, for the join with the SM clock sampler; "
    "single_ms_median = median of `blocks` single calls, each between two events and synchronised (launch latency included); TFLOP/s = 4 BH S^2 D (halved for causal) / time_ms_median; "
    "error against E16's fp32 attention of the same (dequantised) inputs for the first and the last head (copied from e16_attention.cu; the epilogue rows against reference * a + b); "
    "kernels and per-kernel facts from capturing one call into a CUDA graph (driver API; full kernel names; block x y z); no L2 flush (as E16); the separate steps round to bf16 "
    "between the steps, so a composition with a separate affine step rounds the attention output to bf16 and then the affine result again, while FKL's fused epilogue rounds once "
    "from fp32: with a = 1.25 the product x * a of a bf16 x is exact in fp32, so fma and mul-then-add give the same bits for the affine step itself";

}  // namespace
