// E16-COMPOSE probe (scratch only, not a record, not in fkl-benchmarks): the parts shared by probe_cudnn.cu and probe_cutlass.cu.
// The 20 configurations of E16 (D 64 and 128; S 512..8192; BH = max(4, 262144 / S); causal 0 and 1); synthetic bf16 Q, K, V filled on the device with the
// sum-of-four-uniforms of E16's generator (not E16's bytes: the probe only checks each output against an fp32 reference of the same buffers);
// e4m3 K and V quantised per token as E16's quantizeTokens (scale = max|x| / 448, SATFINITE); E16's fp32 reference of two heads (the first and
// the last), copied from fkl-self/attention/e16_attention.cu (main 9be801d); the kernels of one call from a CUDA-graph capture (driver API names).
#pragma once
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#define PCK(x)                                                                                                     \
    do {                                                                                                           \
        const cudaError_t e_ = (x);                                                                                \
        if (e_ != cudaSuccess) { throw std::runtime_error(std::string(#x) + ": " + cudaGetErrorString(e_)); }     \
    } while (0)

namespace probe {

struct Config {
    int d, seq, bh;
    bool causal;
};

// PROBE_ONLY=d:seq:causal[,...] restricts the configurations (empty: all 20)
inline std::vector<Config> configs() {
    std::vector<Config> all;
    for (const int d : {64, 128}) {
        for (const int s : {512, 1024, 2048, 4096, 8192}) {
            for (const int c : {0, 1}) { all.push_back({d, s, std::max(4, 262144 / s), c != 0}); }
        }
    }
    const char* only = std::getenv("PROBE_ONLY");
    if (!only || !*only) { return all; }
    std::vector<Config> out;
    std::stringstream ss(only);
    std::string item;
    while (std::getline(ss, item, ',')) {
        int d = 0, s = 0, c = 0;
        if (std::sscanf(item.c_str(), "%d:%d:%d", &d, &s, &c) != 3) { throw std::runtime_error("PROBE_ONLY item " + item); }
        for (const Config& k : all) { if (k.d == d && k.seq == s && k.causal == (c != 0)) { out.push_back(k); } }
    }
    return out;
}

inline std::string name(const Config& c) {
    return "D=" + std::to_string(c.d) + " S=" + std::to_string(c.seq) + " BH=" + std::to_string(c.bh) + " causal=" + std::to_string(c.causal ? 1 : 0);
}

__host__ __device__ inline uint64_t splitmix(uint64_t x) {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

__global__ void fillNormal(__nv_bfloat16* p, const size_t n, const uint64_t seed) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) { return; }
    const uint64_t h = splitmix(seed + i);
    float s = 0.f;
    for (int k = 0; k < 4; ++k) { s += static_cast<float>((h >> (16 * k)) & 0xffff) * (1.f / 65536.f); }
    p[i] = __float2bfloat16((s - 2.f) * 1.7320508f);
}

// one thread per token
__global__ void quantE4m3(const __nv_bfloat16* x, const int d, const size_t tokens, uint8_t* q, float* scales) {
    const size_t t = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (t >= tokens) { return; }
    float mx = 0.f;
    for (int e = 0; e < d; ++e) { mx = fmaxf(mx, fabsf(__bfloat162float(x[t * d + e]))); }
    const float sc = mx > 0.f ? mx / 448.f : 1.f;
    scales[t] = sc;
    for (int e = 0; e < d; ++e) { q[t * d + e] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(__bfloat162float(x[t * d + e]) / sc, __NV_SATFINITE, __NV_E4M3)); }
}

__global__ void gatherBf16(const __nv_bfloat16* x, float* out, const long perHead, const long head0, const long head1) {
    const long i = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= 2 * perHead) { return; }
    const long which = i / perHead, r = i % perHead;
    out[i] = __bfloat162float(x[(which == 0 ? head0 : head1) * perHead + r]);
}

__global__ void gatherE4m3(const uint8_t* q, const float* scales, float* out, const long perHead, const long head0, const long head1, const int d) {
    const long i = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= 2 * perHead) { return; }
    const long which = i / perHead, r = i % perHead;
    const long head = which == 0 ? head0 : head1;
    __nv_fp8_e4m3 f8;
    f8.__x = static_cast<__nv_fp8_storage_t>(q[head * perHead + r]);
    out[i] = static_cast<float>(f8) * scales[head * (perHead / d) + r / d];
}

// E16's reference (e16_attention.cu, main 9be801d, lines 248-285): one block per (query row, checked head)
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

// the device buffers of one configuration: bf16 Q, K, V, two outputs, bf16 K and V of a dequantisation, e4m3 K and V with their scales, and the fp32 copies
// of the two checked heads (bf16 inputs and dequantised e4m3 K and V)
struct Buffers {
    Config c;
    size_t n{0}, tokens{0}, perHead{0};
    __nv_bfloat16 *q{nullptr}, *k{nullptr}, *v{nullptr}, *o{nullptr}, *o2{nullptr}, *kd{nullptr}, *vd{nullptr};
    uint8_t *kf8{nullptr}, *vf8{nullptr};
    float *ks{nullptr}, *vs{nullptr};
    float *qRef{nullptr}, *kRef{nullptr}, *vRef{nullptr}, *kRefF8{nullptr}, *vRefF8{nullptr};

    explicit Buffers(const Config& cfg) : c(cfg) {
        n = static_cast<size_t>(c.bh) * c.seq * c.d;
        tokens = static_cast<size_t>(c.bh) * c.seq;
        perHead = static_cast<size_t>(c.seq) * c.d;
        for (__nv_bfloat16** p : {&q, &k, &v, &o, &o2, &kd, &vd}) { PCK(cudaMalloc(reinterpret_cast<void**>(p), n * sizeof(__nv_bfloat16))); }
        for (uint8_t** p : {&kf8, &vf8}) { PCK(cudaMalloc(reinterpret_cast<void**>(p), n)); }
        for (float** p : {&ks, &vs}) { PCK(cudaMalloc(reinterpret_cast<void**>(p), tokens * sizeof(float))); }
        for (float** p : {&qRef, &kRef, &vRef, &kRefF8, &vRefF8}) { PCK(cudaMalloc(reinterpret_cast<void**>(p), 2 * perHead * sizeof(float))); }
        const unsigned blocks = static_cast<unsigned>((n + 255) / 256);
        const uint64_t base = 1000ull * c.d + c.seq;
        fillNormal<<<blocks, 256>>>(q, n, 11 + base);
        fillNormal<<<blocks, 256>>>(k, n, 22 + base);
        fillNormal<<<blocks, 256>>>(v, n, 33 + base);
        const unsigned tb = static_cast<unsigned>((tokens + 127) / 128);
        quantE4m3<<<tb, 128>>>(k, c.d, tokens, kf8, ks);
        quantE4m3<<<tb, 128>>>(v, c.d, tokens, vf8, vs);
        const unsigned g = static_cast<unsigned>((2 * perHead + 255) / 256);
        const long ph = static_cast<long>(perHead), h1 = c.bh - 1;
        gatherBf16<<<g, 256>>>(q, qRef, ph, 0, h1);
        gatherBf16<<<g, 256>>>(k, kRef, ph, 0, h1);
        gatherBf16<<<g, 256>>>(v, vRef, ph, 0, h1);
        gatherE4m3<<<g, 256>>>(kf8, ks, kRefF8, ph, 0, h1, c.d);
        gatherE4m3<<<g, 256>>>(vf8, vs, vRefF8, ph, 0, h1, c.d);
        PCK(cudaGetLastError());
        PCK(cudaDeviceSynchronize());
    }
    ~Buffers() {
        for (void* p : {static_cast<void*>(q), static_cast<void*>(k), static_cast<void*>(v), static_cast<void*>(o), static_cast<void*>(o2), static_cast<void*>(kd),
                        static_cast<void*>(vd), static_cast<void*>(kf8), static_cast<void*>(vf8), static_cast<void*>(ks), static_cast<void*>(vs), static_cast<void*>(qRef),
                        static_cast<void*>(kRef), static_cast<void*>(vRef), static_cast<void*>(kRefF8), static_cast<void*>(vRefF8)}) {
            cudaFree(p);
        }
    }
    Buffers(const Buffers&) = delete;
    Buffers& operator=(const Buffers&) = delete;
};

// error of the bf16 output o (BH x S x D) against the reference of the two heads, as E16's errorAgainst (r * a + b for an affine epilogue)
inline void errorAgainst(const Buffers& b, const __nv_bfloat16* o, const float* kRef, const float* vRef, const float affA, const float affB, double& maxErr, double& meanErr) {
    const Config& c = b.c;
    float* ref = nullptr;
    PCK(cudaMalloc(reinterpret_cast<void**>(&ref), 2 * b.perHead * sizeof(float)));
    const size_t smem = static_cast<size_t>(c.seq) * sizeof(float);
    if (smem > 48 * 1024) { PCK(cudaFuncSetAttribute(referenceAttention, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem))); }
    referenceAttention<<<dim3(c.seq, 2), 128, smem>>>(b.qRef, kRef, vRef, ref, c.seq, c.d, c.causal, 1.f / std::sqrt(static_cast<float>(c.d)));
    PCK(cudaGetLastError());
    std::vector<float> hRef(2 * b.perHead);
    PCK(cudaMemcpy(hRef.data(), ref, hRef.size() * sizeof(float), cudaMemcpyDeviceToHost));
    PCK(cudaFree(ref));
    std::vector<__nv_bfloat16> hOut(2 * b.perHead);
    PCK(cudaMemcpy(hOut.data(), o, b.perHead * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    PCK(cudaMemcpy(hOut.data() + b.perHead, o + static_cast<size_t>(c.bh - 1) * b.perHead, b.perHead * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    maxErr = 0.0;
    double sum = 0.0;
    for (size_t i = 0; i < hRef.size(); ++i) {
        const double r = static_cast<double>(hRef[i]) * affA + affB;
        const double e = std::fabs(static_cast<double>(__bfloat162float(hOut[i])) - r);
        maxErr = (std::isnan(e) || std::isnan(maxErr)) ? NAN : std::max(maxErr, e);
        sum += e;
    }
    meanErr = sum / static_cast<double>(hRef.size());
}

struct Facts {
    int kernels{-1};
    std::string text;
};

inline std::string clean(std::string s) {
    for (char& ch : s) { if (ch == '\n' || ch == '\r') { ch = ' '; } }
    return s;
}

// the kernels of one call: run() is captured into a CUDA graph (relaxed mode); run returns "" or an error text. Names and attributes by the driver API,
// so that kernels loaded as modules (cuDNN's) are named too.
template <typename Run>
Facts captureFacts(cudaStream_t stream, const Run& run) {
    Facts f;
    cudaGraph_t graph = nullptr;
    cudaError_t e = cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed);
    if (e != cudaSuccess) {
        f.text = std::string("begin capture: ") + cudaGetErrorString(e);
        cudaGetLastError();
        return f;
    }
    std::string runMsg;
    try { runMsg = run(); } catch (const std::exception& ex) { runMsg = ex.what(); }
    e = cudaStreamEndCapture(stream, &graph);
    if (!runMsg.empty() || e != cudaSuccess) {
        f.text = "capture failed: " + runMsg + (e != cudaSuccess ? std::string(" / end capture: ") + cudaGetErrorString(e) : std::string());
        cudaGetLastError();
        if (graph) { cudaGraphDestroy(graph); }
        return f;
    }
    size_t count = 0;
    PCK(cudaGraphGetNodes(graph, nullptr, &count));
    std::vector<cudaGraphNode_t> nodes(count);
    PCK(cudaGraphGetNodes(graph, nodes.data(), &count));
    int dev = 0;
    cudaGetDevice(&dev);
    std::ostringstream text;
    int kernels = 0, others = 0;
    for (const cudaGraphNode_t node : nodes) {
        cudaGraphNodeType type;
        PCK(cudaGraphNodeGetType(node, &type));
        if (type != cudaGraphNodeTypeKernel) {
            ++others;
            text << (text.tellp() > 0 ? " | " : "") << "non-kernel node type " << static_cast<int>(type);
            continue;
        }
        CUDA_KERNEL_NODE_PARAMS kp{};
        const CUresult r = cuGraphKernelNodeGetParams(reinterpret_cast<CUgraphNode>(node), &kp);
        const char* nm = nullptr;
        int regs = -1, sharedStatic = -1, local = -1;
        if (r == CUDA_SUCCESS && kp.func) {
            cuFuncGetName(&nm, kp.func);
            cuFuncGetAttribute(&regs, CU_FUNC_ATTRIBUTE_NUM_REGS, kp.func);
            cuFuncGetAttribute(&sharedStatic, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, kp.func);
            cuFuncGetAttribute(&local, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, kp.func);
        } else if (r == CUDA_SUCCESS && kp.kern) {
            cuKernelGetName(&nm, kp.kern);
            cuKernelGetAttribute(&regs, CU_FUNC_ATTRIBUTE_NUM_REGS, kp.kern, dev);
            cuKernelGetAttribute(&sharedStatic, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, kp.kern, dev);
            cuKernelGetAttribute(&local, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, kp.kern, dev);
        }
        ++kernels;
        // run 2 (coordinator 2026-12-21): the node's full block and grid (x, y, z), not the product of the block
        text << (text.tellp() > 0 ? " | " : "") << (nm ? nm : "?") << " grid " << kp.gridDimX << "x" << kp.gridDimY << "x" << kp.gridDimZ << " block "
             << kp.blockDimX << "x" << kp.blockDimY << "x" << kp.blockDimZ << " (" << (kp.func ? "CUfunction" : (kp.kern ? "CUkernel" : "neither")) << ") regs " << regs << " local_B " << local << " static_smem_B " << sharedStatic << " dynamic_smem_B "
             << kp.sharedMemBytes;
    }
    cudaGraphDestroy(graph);
    f.kernels = kernels;
    f.text = text.str();
    (void)others;
    return f;
}

// development value only (not a record): GPU time per call of `calls` calls between two events, after 3 calls
template <typename Run>
double devMsPerCall(cudaStream_t stream, const Run& run, const int calls = 20) {
    for (int i = 0; i < 3; ++i) { run(); }
    cudaEvent_t a, b;
    PCK(cudaEventCreate(&a));
    PCK(cudaEventCreate(&b));
    PCK(cudaEventRecord(a, stream));
    for (int i = 0; i < calls; ++i) { run(); }
    PCK(cudaEventRecord(b, stream));
    PCK(cudaEventSynchronize(b));
    float ms = 0.f;
    PCK(cudaEventElapsedTime(&ms, a, b));
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    return ms / calls;
}

// CSV field: in double quotes, quotes doubled (messages stay verbatim)
inline std::string q(const std::string& s) {
    std::string out = "\"";
    for (const char ch : s) { out += ch == '"' ? std::string("\"\"") : std::string(1, ch); }
    return out + "\"";
}

inline double nowS() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

}  // namespace probe
