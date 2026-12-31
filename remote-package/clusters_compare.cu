// Do thread block clusters make FKL's attention with K and V stored in FP8 faster? One program per head dimension (-DCLUSTERS_D=64 or 128), started by clusters.sh.
//   clusters_compare_d<D> inputs          writes the input files that are missing (the ones of the E16 programs, the same bytes)
//   clusters_compare_d<D> run <offset>    checks the output of every row, then times it: ten configurations (dense and causal, S 512 to 8192), into clusters_d<D>.csv. Every row is timed 20 times,
//                                         10 in each of two passes, and every single value is in clusters_d<D>_repetitions.csv, in the format of fkl-benchmarks (repetitions 0 to 9: the first pass)
// Environment: E16_INPUT_DIR, E16_TOKENS (262144: batch x heads = tokens / S)
//              E16_GPU_TIME: not set, a time is the one of the whole call, the mean over a block of calls between two CUDA events. With the path of libe16_gpu_time.so (common/gpu_time.h of fkl-benchmarks) the same
//              rows, order, warm-up and blocks, timed by CUPTI: the GPU time. Then the file is clusters_d<D>_gpu_repetitions.csv, and the output of the last traced call of every pass is checked too
// The kernels come from clusters_bodies.py, which makes them from the library at a fixed commit. Kinds of rows:
//   real    the same attention as the library's own kernel ("library"), whose bits it must give. A row with other bits is not timed
//   limit   a part of the work is left out, so the output is wrong on purpose: what the clusters could gain at most, and what they cost
//   other   K and V converted to bf16 before, without the conversion in the kernel. Its tiles are other ones, so its bits are too. The library's output is checked against it, with a tolerance
// The cluster kernels do not ask whether a block-sparse mask skips a tile, as "library without the mask question" does not: this is the row to compare them with.
#include <fused_kernel/fused_kernel.h>
#include <fused_kernel/algorithms/basic_ops/arithmetic.h>
#include <fused_kernel/algorithms/basic_ops/memory_operations.h>
#include <fused_kernel/algorithms/attention/attention_operations.h>
#include <fused_kernel/algorithms/attention/flash_attention.h>
#include <fused_kernel/algorithms/attention/flash_attention_mma.h>

#include <common/gpu_time.h>

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <functional>
#include <string>
#include <tuple>
#include <vector>

namespace fk {
#include "old_stage.h"
namespace before {
#include "old_body.h"
}
namespace nomask {
#include "nomask_body.h"
}
namespace clh0 {
inline constexpr bool HALF_K = true, HALF_V = true;
inline constexpr int WAY = 0;
#include "cluster_body.h"
}
namespace clv0 {
inline constexpr bool HALF_K = false, HALF_V = true;
inline constexpr int WAY = 0;
#include "cluster_body.h"
}
namespace clk0 {
inline constexpr bool HALF_K = true, HALF_V = false;
inline constexpr int WAY = 0;
#include "cluster_body.h"
}
namespace clh1 {
inline constexpr bool HALF_K = true, HALF_V = true;
inline constexpr int WAY = 1;
#include "cluster_body.h"
}
namespace clv1 {
inline constexpr bool HALF_K = false, HALF_V = true;
inline constexpr int WAY = 1;
#include "cluster_body.h"
}
namespace clh2 {
inline constexpr bool HALF_K = true, HALF_V = true;
inline constexpr int WAY = 2;
#include "cluster_body.h"
}
namespace clv2 {
inline constexpr bool HALF_K = false, HALF_V = true;
inline constexpr int WAY = 2;
#include "cluster_body.h"
}
namespace clh3 {
inline constexpr bool HALF_K = true, HALF_V = true;
inline constexpr int WAY = 3;
#include "cluster_body.h"
}
namespace clv3 {
inline constexpr bool HALF_K = false, HALF_V = true;
inline constexpr int WAY = 3;
#include "cluster_body.h"
}
namespace clh4 {
inline constexpr bool HALF_K = true, HALF_V = true;
inline constexpr int WAY = 4;
#include "cluster_body.h"
}
namespace clv4 {
inline constexpr bool HALF_K = false, HALF_V = true;
inline constexpr int WAY = 4;
#include "cluster_body.h"
}
}
#ifndef CLUSTERS_D
#error "compile with -DCLUSTERS_D=64 or -DCLUSTERS_D=128"
#endif
#ifndef LIBRARY_COMMIT
#define LIBRARY_COMMIT "not given"
#endif
#define CHECK(call) do { const cudaError_t e_ = (call); if (e_ != cudaSuccess) { std::printf("%s:%d %s: %s\n", __FILE__, __LINE__, #call, cudaGetErrorString(e_)); std::exit(1); } } while (0)

namespace {
constexpr int SEQS[] = {512, 1024, 2048, 4096, 8192};
constexpr double TOLERANCE = 0.05;   // library against bf16 K and V: 0.004 on an RTX 5050, one step of the bf16 output; the kernels without exchange are 0.6 to 3.6 away
int tokens = 262144;

// ------------------------------------------------------------------------------------------------ inputs: the generator and the file of e16_attention.cu
uint64_t splitmix(uint64_t x) {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}
void fillNormal(std::vector<__nv_bfloat16>& p, const uint64_t seed) {
    for (size_t i = 0; i < p.size(); ++i) {
        const uint64_t h = splitmix(seed + i);
        float s = 0.f;
        for (int k = 0; k < 4; ++k) { s += static_cast<float>((h >> (16 * k)) & 0xffff) * (1.f / 65536.f); }
        p[i] = __float2bfloat16((s - 2.f) * 1.7320508f);
    }
}
void quantizeTokens(const std::vector<__nv_bfloat16>& x, const int d, const bool fp8, std::vector<int8_t>& q, std::vector<float>& scales) {
    for (size_t t = 0; t < scales.size(); ++t) {
        float mx = 0.f;
        for (int e = 0; e < d; ++e) { mx = std::fmax(mx, std::fabs(__bfloat162float(x[t * d + e]))); }
        const float sc = mx > 0.f ? mx / (fp8 ? 448.f : 127.f) : 1.f;
        scales[t] = sc;
        for (int e = 0; e < d; ++e) {
            const float v = __bfloat162float(x[t * d + e]) / sc;
            q[t * d + e] = fp8 ? static_cast<int8_t>(__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3)) : static_cast<int8_t>(std::nearbyint(v));
        }
    }
}
// Q, K, V in bf16; K and V in int8, each with its fp32 scales; K and V in e4m3, each with its scales
struct Inputs {
    std::vector<__nv_bfloat16> q, k, v;
    std::vector<int8_t> ki8, vi8, kf8, vf8;
    std::vector<float> ki8s, vi8s, kf8s, vf8s;
    explicit Inputs(const int d) : q(size(d)), k(size(d)), v(size(d)), ki8(size(d)), vi8(size(d)), kf8(size(d)), vf8(size(d)), ki8s(tokens), vi8s(tokens), kf8s(tokens), vf8s(tokens) {}
    static size_t size(const int d) { return static_cast<size_t>(tokens) * d; }
    template <typename F> void each(const F& f) { f(q); f(k); f(v); f(ki8); f(ki8s); f(vi8); f(vi8s); f(kf8); f(kf8s); f(vf8); f(vf8s); }
};
std::string inputPath(const int d, const int seq) {
    const char* const folder = std::getenv("E16_INPUT_DIR");
    return std::string(folder ? folder : ".") + "/e16_input_d" + std::to_string(d) + "_s" + std::to_string(seq) + "_bh" + std::to_string(tokens / seq) + ".bin";
}
void writeInputs(const int d, const int seq) {
    const std::string path = inputPath(d, seq);
    if (std::ifstream(path)) { std::printf("%s is there\n", path.c_str()); return; }
    Inputs in(d);
    const uint64_t base = 1000ull * d + seq;
    fillNormal(in.q, 11 + base); fillNormal(in.k, 22 + base); fillNormal(in.v, 33 + base);
    quantizeTokens(in.k, d, false, in.ki8, in.ki8s); quantizeTokens(in.v, d, false, in.vi8, in.vi8s);
    quantizeTokens(in.k, d, true, in.kf8, in.kf8s); quantizeTokens(in.v, d, true, in.vf8, in.vf8s);
    std::ofstream out(path + ".part", std::ios::binary);
    in.each([&](const auto& x) { out.write(reinterpret_cast<const char*>(x.data()), static_cast<std::streamsize>(x.size() * sizeof(x[0]))); });
    out.close();
    if (!out || std::rename((path + ".part").c_str(), path.c_str()) != 0) { std::printf("cannot write %s\n", path.c_str()); std::exit(1); }
    std::printf("%s written\n", path.c_str());
}
void readInputs(Inputs& in, const int d, const int seq) {
    const std::string path = inputPath(d, seq);
    std::ifstream f(path, std::ios::binary);
    in.each([&](auto& x) { f.read(reinterpret_cast<char*>(x.data()), static_cast<std::streamsize>(x.size() * sizeof(x[0]))); });
    if (!f || f.peek() != std::ifstream::traits_type::eof()) { std::printf("%s is missing or has another size\n", path.c_str()); std::exit(1); }
}

// ------------------------------------------------------------------------------------------------ the operations of the E16 program
struct Data {
    __nv_bfloat16 *q, *o, *kd, *vd;   // kd, vd: K and V converted before
    int8_t *kf8, *vf8;
    float *kf8s, *vf8s;
};
template <typename T>
T* upload(const std::vector<T>& x) {
    T* p = nullptr;
    CHECK(cudaMalloc(&p, x.size() * sizeof(T)));
    CHECK(cudaMemcpy(p, x.data(), x.size() * sizeof(T), cudaMemcpyHostToDevice));
    return p;
}
template <int D, typename Stage = fk::TokenDequantStage<__nv_fp8_e4m3>, bool SEPARATE = false>
auto operations(const Data& x, const int bh, const int seq) {
    const float scale2 = rsqrtf(static_cast<float>(D)) * 1.4426950408889634f;
    const auto output = fk::Float2ToBf16x2::build().then(fk::PerThreadWrite<fk::ND::_3D, uint>::build(fk::RawPtr<fk::ND::_3D, uint>{
        reinterpret_cast<uint*>(x.o), fk::PtrDims<fk::ND::_3D>(D / 2, seq, bh, 1, D * sizeof(__nv_bfloat16))}));
    const auto softmax = fk::make_tuple(fk::AttentionInit::build(), fk::KeepScore::build(), fk::MaskOutsideScore::build(), fk::FMax::build(),
                                        fk::ScaledRowMax::build(scale2), fk::Exp2Difference::build(), fk::MaxChanged::build(),
                                        fk::Exp2ScaledProbability::build(scale2), fk::Exp2ScaledEdgeProbability::build(scale2),
                                        fk::Add<float, float, float, fk::UnaryType>::build(), fk::Mul<float, float, float, fk::UnaryType>::build(),
                                        fk::PackBf16x2::build(), fk::InvSum::build(), fk::Mul<float, float, float, fk::UnaryType>::build());
    const auto products = fk::make_tuple(fk::MmaM16N8K16Bf16::build(), fk::MmaM16N8K16Bf16::build());
    const auto q = fk::makeAttentionRead<__nv_bfloat16>(x.q, bh, seq, D);
    if constexpr (SEPARATE) {
        const auto noStages = fk::make_tuple(fk::NoStage{}, fk::NoStage{}, fk::NoStage{});
        return std::make_tuple(q, fk::makeAttentionRead<__nv_bfloat16>(x.kd, bh, seq, D), fk::makeAttentionRead<__nv_bfloat16>(x.vd, bh, seq, D), noStages, products, softmax, output);
    } else {
        const auto stages = fk::make_tuple(fk::NoStage{}, Stage::build({x.kf8s, seq}), Stage::build({x.vf8s, seq}));
        return std::make_tuple(q, fk::makeAttentionRead<int8_t>(x.kf8, bh, seq, D), fk::makeAttentionRead<int8_t>(x.vf8, bh, seq, D), stages, products, softmax, output);
    }
}
template <int D>
__global__ void dequantKV(const int8_t* kq, const float* ks, const int8_t* vq, const float* vs, __nv_bfloat16* ko, __nv_bfloat16* vo, const long numTokens) {
    const int8_t* q = blockIdx.z == 0 ? kq : vq;
    const float* s = blockIdx.z == 0 ? ks : vs;
    __nv_bfloat16* o = blockIdx.z == 0 ? ko : vo;
    const long i = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= numTokens * D) { return; }
    __nv_fp8_e4m3 f8;
    f8.__x = static_cast<__nv_fp8_storage_t>(q[i]);
    o[i] = __float2bfloat16(static_cast<float>(f8) * s[i / D]);
}

// ------------------------------------------------------------------------------------------------ rows
constexpr fk::AttentionStaging COPY = fk::AttentionStaging::COPY, STAGED = fk::AttentionStaging::COPY_THEN_STAGE;
constexpr fk::ParArch GPU = fk::ParArch::GPU_NVIDIA;
enum Kind { REAL, LIMIT, OTHER };
const char* const KINDS[] = {"real", "limit", "other"};

struct Row {
    std::string name;
    Kind kind;
    int cluster;                          // blocks of a cluster, 0: launched without clusters
    std::function<cudaError_t()> launch;
    int blocks = 0;                       // active at a time on the whole GPU, as the driver says for this kind of launch
    int registers = 0, local = 0;         // of the kernel, as the driver says
    std::string check;                    // of its output
    long different = -1;                  // values with other bits than the library's
    double largest = 0.0;                 // the largest absolute difference to them
    std::vector<double> ms;               // one value per repetition: the mean time of the calls between two events
    std::vector<int> calls;               // how many calls these were
    std::string note;                     // of the GPU time: measured again, overlapping operations, or why there is none
};

template <int CLUSTER>
struct Launch {
    cudaLaunchConfig_t config = {};
    cudaLaunchAttribute attribute[1];
    Launch(const dim3 grid, const int threads, const int smem) {
        config.gridDim = grid; config.blockDim = dim3(threads, 1, 1); config.dynamicSmemBytes = smem;
        if constexpr (CLUSTER > 0) {
            attribute[0].id = cudaLaunchAttributeClusterDimension;
            attribute[0].val.clusterDim.x = CLUSTER; attribute[0].val.clusterDim.y = 1; attribute[0].val.clusterDim.z = 1;
            config.attrs = attribute; config.numAttrs = 1;
        }
    }
};

template <typename DPP, int CLUSTER = 0, typename Set>
void addRow(std::vector<Row>& rows, const std::string& name, const Kind kind, const Set& set, const fk::FlashAttentionMmaDetails& details) {
    const auto kernel = fk::attention_mma_detail::kernelOf<DPP>(typename DPP::KernelArguments{});
    CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, DPP::SMEM_BYTES));
    cudaFuncAttributes a{};
    CHECK(cudaFuncGetAttributes(&a, kernel));
    Row row{name, kind, CLUSTER, {}};
    row.registers = a.numRegs; row.local = static_cast<int>(a.localSizeBytes);
    if constexpr (CLUSTER > 0) {
        const Launch<CLUSTER> one(dim3(CLUSTER), DPP::THREADS, DPP::SMEM_BYTES);
        CHECK(cudaOccupancyMaxActiveClusters(&row.blocks, kernel, &one.config));
        row.blocks *= CLUSTER;
    } else {
        int sms = 0;
        CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
        CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&row.blocks, kernel, DPP::THREADS, DPP::SMEM_BYTES));
        row.blocks *= sms;
    }
    row.launch = [=] {
        return std::apply([&](const auto&... iOps) {
            const Launch<CLUSTER> all(dim3((details.seqQ + DPP::TILE_Q - 1) / DPP::TILE_Q, details.batchHeads, 1), DPP::THREADS, DPP::SMEM_BYTES);
            return cudaLaunchKernelEx(&all.config, kernel, details, iOps...);
        }, set);
    };
    rows.push_back(row);
}
template <int D, int BQ, typename... IOps>
void addRows(std::vector<Row>& rows, const std::tuple<IOps...>& set, const fk::FlashAttentionMmaDetails& details) {
    addRow<fk::FlashAttentionMmaDPP<GPU, D, COPY, STAGED, IOps..., BQ, 32, 4>>(rows, "library", REAL, set, details);
    addRow<fk::nomask::FlashAttentionMmaDPP<GPU, D, COPY, STAGED, IOps..., BQ, 32, 4>>(rows, "library without the mask question", REAL, set, details);
    addRow<fk::nomask::FlashAttentionMmaDPP<GPU, D, COPY, STAGED, IOps..., BQ, 32, 4>, 2>(rows, "library without the mask question launched as clusters", REAL, set, details);
    addRow<fk::clh0::FlashAttentionMmaDPP<GPU, D, COPY, STAGED, IOps..., BQ, 32, 4>, 2>(rows, "clusters half K and V pull early", REAL, set, details);
    addRow<fk::clv0::FlashAttentionMmaDPP<GPU, D, COPY, STAGED, IOps..., BQ, 32, 4>, 2>(rows, "clusters half V pull early", REAL, set, details);
    addRow<fk::clk0::FlashAttentionMmaDPP<GPU, D, COPY, STAGED, IOps..., BQ, 32, 4>, 2>(rows, "clusters half K pull early", REAL, set, details);
    addRow<fk::clh1::FlashAttentionMmaDPP<GPU, D, COPY, STAGED, IOps..., BQ, 32, 4>, 2>(rows, "clusters half K and V pull late", REAL, set, details);
    addRow<fk::clv1::FlashAttentionMmaDPP<GPU, D, COPY, STAGED, IOps..., BQ, 32, 4>, 2>(rows, "clusters half V pull late", REAL, set, details);
    addRow<fk::clh2::FlashAttentionMmaDPP<GPU, D, COPY, STAGED, IOps..., BQ, 32, 4>, 2>(rows, "clusters half K and V push", REAL, set, details);
    addRow<fk::clv2::FlashAttentionMmaDPP<GPU, D, COPY, STAGED, IOps..., BQ, 32, 4>, 2>(rows, "clusters half V push", REAL, set, details);
    addRow<fk::clh3::FlashAttentionMmaDPP<GPU, D, COPY, STAGED, IOps..., BQ, 32, 4>>(rows, "limit: half K and V no exchange", LIMIT, set, details);
    addRow<fk::clh3::FlashAttentionMmaDPP<GPU, D, COPY, STAGED, IOps..., BQ, 32, 4>, 2>(rows, "limit: half K and V no exchange launched as clusters", LIMIT, set, details);
    addRow<fk::clv3::FlashAttentionMmaDPP<GPU, D, COPY, STAGED, IOps..., BQ, 32, 4>>(rows, "limit: half V no exchange", LIMIT, set, details);
    addRow<fk::clh4::FlashAttentionMmaDPP<GPU, D, COPY, STAGED, IOps..., BQ, 32, 4>, 2>(rows, "limit: half K and V waiting only", LIMIT, set, details);
    addRow<fk::clv4::FlashAttentionMmaDPP<GPU, D, COPY, STAGED, IOps..., BQ, 32, 4>, 2>(rows, "limit: half V waiting only", LIMIT, set, details);
}
template <int D, typename... IOps>
void addBefore(std::vector<Row>& rows, const std::tuple<IOps...>& set, const fk::FlashAttentionMmaDetails& details) {
    addRow<fk::before::FlashAttentionMmaDPP<GPU, D, COPY, STAGED, IOps..., (D == 64 ? 128 : 64), 32, 4>>(rows, "library before", REAL, set, details);
}
template <int D, int BQ, int BKV, typename... IOps>
void addBf16(std::vector<Row>& rows, const std::tuple<IOps...>& set, const fk::FlashAttentionMmaDetails& details) {   // with the tiles that the library chooses for it
    const fk::FlashAttentionMmaTiles t = fk::flashAttentionMmaTiles<D, COPY, 16>(details.batchHeads, details.seqQ, details.causal);
    if (t.blockQ != BQ || t.blockKV != BKV || t.numWarps != 4) { return; }
    addRow<fk::FlashAttentionMmaDPP<GPU, D, COPY, COPY, IOps..., BQ, BKV, 4>>(rows, "bf16 K and V", OTHER, set, details);
}
constexpr size_t ROWS = 17;

// ------------------------------------------------------------------------------------------------ checks and times
double median(std::vector<double> x) { std::sort(x.begin(), x.end()); return x.empty() ? 0.0 : x[x.size() / 2]; }

void timeRow(Row& row, const cudaEvent_t a, const cudaEvent_t b, const int samples, const double sampleMs, const double warmMs) {
    const auto elapsed = [&](const int calls) {
        CHECK(cudaEventRecord(a));
        for (int i = 0; i < calls; ++i) { CHECK(row.launch()); }
        CHECK(cudaEventRecord(b));
        CHECK(cudaEventSynchronize(b));
        float f = 0.f;
        CHECK(cudaEventElapsedTime(&f, a, b));
        return static_cast<double>(f);
    };
    const bool gpuTime = fklb::gpuTime.used();
    int calls = 1;
    std::string failed, note;
    std::vector<double> blocks;
    for (int attempt = 1;; ++attempt) {   // a second attempt only in a start for the GPU time, see fklb::GpuTime::off
        if (gpuTime) {
            CHECK(cudaDeviceSynchronize());   // the tracing starts with an idle GPU
            fklb::gpuTime.on();
        }
        double one = elapsed(2) / 2;
        for (double spent = 0.0; spent < warmMs;) { const double t = elapsed(4); spent += t; one = t / 4; }
        calls = std::max(1, std::min(200, static_cast<int>(std::ceil(sampleMs / one))));
        blocks.clear();
        for (int i = 0; i < samples; ++i) {
            if (gpuTime) { fklb::gpuTime.block(); }
            blocks.push_back(elapsed(calls));
        }
        if (!gpuTime || fklb::gpuTime.off(calls, attempt, blocks, failed, note)) { break; }
    }
    for (const double ms : blocks) { row.ms.push_back(ms / calls); row.calls.push_back(calls); }
    std::replace(note.begin(), note.end(), ',', ';');
    if (!note.empty()) { row.note += (row.note.empty() ? "" : "; ") + note; }
}

std::string digits(const double x) { char t[32]; return std::string(t, std::to_chars(t, t + sizeof(t), x).ptr); }   // all of them: the same value when it is read again
std::string version(std::string name) {   // of a row in the file of the repetitions, where names have no blanks
    name.erase(std::remove(name.begin(), name.end(), ':'), name.end());
    std::replace(name.begin(), name.end(), ' ', '_');
    return name;
}

// how many rows have a wrong output, or did not run
template <int D>
int configuration(std::FILE* const csv, std::FILE* const each, const int seq, const bool causal, const int index) {
    const int bh = tokens / seq;
    const size_t n = Inputs::size(D);
    Inputs in(D);
    readInputs(in, D, seq);
    Data x{};
    x.q = upload(in.q); x.kf8 = upload(in.kf8); x.vf8 = upload(in.vf8); x.kf8s = upload(in.kf8s); x.vf8s = upload(in.vf8s);
    for (__nv_bfloat16** p : {&x.o, &x.kd, &x.vd}) { CHECK(cudaMalloc(p, n * sizeof(__nv_bfloat16))); }
    dequantKV<D><<<dim3(static_cast<unsigned>((n + 255) / 256), 1, 2), 256>>>(x.kf8, x.kf8s, x.vf8, x.vf8s, x.kd, x.vd, tokens);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());

    const fk::FlashAttentionMmaDetails details{bh, seq, seq, causal};
    const fk::FlashAttentionMmaTiles tiles = fk::flashAttentionMmaTiles<D, STAGED, 16>(bh, seq, causal);
    std::vector<Row> rows;
    const auto set = operations<D>(x, bh, seq);
    if (tiles.blockKV != 32 || tiles.numWarps != 4) { std::printf("the library chooses other tiles than these kernels have: %d/%d/%d\n", tiles.blockQ, tiles.blockKV, tiles.numWarps); std::exit(1); }
    if (tiles.blockQ == 128) { addRows<D, 128>(rows, set, details); }
    else if constexpr (D == 128) { if (tiles.blockQ == 64) { addRows<D, 64>(rows, set, details); } }
    addBefore<D>(rows, operations<D, fk::OldStage<__nv_fp8_e4m3>>(x, bh, seq), details);
    const auto plain = operations<D, void, true>(x, bh, seq);
    addBf16<D, 64, 64>(rows, plain, details); addBf16<D, 128, 64>(rows, plain, details); addBf16<D, 64, 128>(rows, plain, details);
    if (rows.size() != ROWS || rows[0].name != "library") { std::printf("D %d, S %d: %zu rows instead of %zu: the library chooses tiles that this program does not know\n", D, seq, rows.size(), ROWS); std::exit(1); }

    // every output against the library's, before any time
    std::vector<__nv_bfloat16> reference(n), out(n);
    int bad = 0;
    const auto clear = [&] { CHECK(cudaMemset(x.o, 0xff, n * sizeof(__nv_bfloat16))); };   // a NaN stays in every place that a kernel does not write
    const auto judge = [&](Row& row, const char* const when) {   // the output that the last call of this row left
        CHECK(cudaMemcpy(out.data(), x.o, n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        row.different = 0;
        row.largest = 0.0;
        for (size_t i = 0; i < n; ++i) {
            if (std::memcmp(&out[i], &reference[i], sizeof(__nv_bfloat16)) == 0) { continue; }
            ++row.different;
            const double d = std::fabs(__bfloat162float(out[i]) - __bfloat162float(reference[i]));
            if (!std::isnan(row.largest) && !(d <= row.largest)) { row.largest = d; }   // a NaN stays
        }
        if (row.kind == REAL) { row.check = row.different == 0 ? "same bits" : "WRONG"; }
        else if (row.kind == LIMIT) { row.check = "wrong on purpose"; }
        else { row.check = row.largest <= TOLERANCE ? "close" : "WRONG"; }
        bool finite = true;   // the library's own output
        if (&row == &rows[0]) { for (size_t i = 0; i < n; ++i) { finite = finite && std::isfinite(__bfloat162float(out[i])); } }
        if (!finite) { row.check = "WRONG"; }
        if (row.check == "WRONG") { ++bad; std::printf("WRONG OUTPUT%s: D %d, %s, S %d: %s: %ld values differ, by up to %g\n", when, D, causal ? "causal" : "dense", seq, row.name.c_str(), row.different, row.largest); }
    };
    for (Row& row : rows) {
        clear();
        cudaError_t e = row.launch();
        if (e == cudaSuccess) { e = cudaDeviceSynchronize(); }
        if (e != cudaSuccess) { std::printf("D %d, %s, S %d: %s: %s\n", D, causal ? "causal" : "dense", seq, row.name.c_str(), cudaGetErrorString(e)); std::exit(1); }
        if (&row == &rows[0]) { CHECK(cudaMemcpy(reference.data(), x.o, n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost)); }
        judge(row, "");
    }
    const bool libraryRight = rows[0].check != "WRONG" && rows.back().check != "WRONG";   // rows.back(): bf16 K and V
    if (!libraryRight) { std::printf("the library's output and the one of bf16 K and V do not fit together: nothing of this configuration is timed\n"); }
    cudaEvent_t a, b;
    CHECK(cudaEventCreate(&a));
    CHECK(cudaEventCreate(&b));
    // two passes, the second in the opposite order; the first row changes with the configuration and with the start. The GPU was idle during the checks: 500 ms of calls before the first timed row
    double warmMs = 500.0;
    for (int pass = 0; pass < 2 && libraryRight; ++pass) {
        for (size_t i = 0; i < rows.size(); ++i) {
            const size_t at = (i + index) % rows.size();
            Row& row = rows[pass == 0 ? at : rows.size() - 1 - at];
            if (row.check == "WRONG") { continue; }
            if (fklb::gpuTime.used()) { clear(); }
            timeRow(row, a, b, 10, 20.0, warmMs);
            warmMs = 40.0;
            if (fklb::gpuTime.used()) { judge(row, " WITH THE GPU TIME"); }   // a kernel could be wrong only under CUPTI
        }
    }
    CHECK(cudaEventDestroy(a));
    CHECK(cudaEventDestroy(b));
    for (const Row& row : rows) {
        const auto [lo, hi] = std::minmax_element(row.ms.begin(), row.ms.end());
        std::fprintf(csv, "%d,%d,%d,%d,%d/%d/%d,%s,%s,%d,%d,%s,%.5f,%.5f,%.5f,%ld,%.6g,%d,%d,%s\n", D, causal ? 1 : 0, seq, bh, tiles.blockQ, tiles.blockKV, tiles.numWarps, row.name.c_str(), KINDS[row.kind],
                     row.cluster, row.blocks, row.check.c_str(), median(row.ms), row.ms.empty() ? 0.0 : *lo, row.ms.empty() ? 0.0 : *hi, row.different, row.largest, row.registers, row.local, row.note.c_str());
        for (size_t i = 0; i < row.ms.size(); ++i) {
            std::fprintf(each, "%s,d%d_c%d_s%d,,%s,%zu,%s,%d\n", fklb::gpuTime.used() ? "clusters-gpu" : "clusters", D, causal ? 1 : 0, seq, version(row.name).c_str(), i, digits(row.ms[i]).c_str(), row.calls[i]);
        }
    }
    std::fflush(csv);
    std::fflush(each);
    std::printf("D %d, %s, S %d: %zu rows, %d wrong\n", D, causal ? "causal" : "dense", seq, rows.size(), bad);
    std::fflush(stdout);
    for (void* p : {static_cast<void*>(x.q), static_cast<void*>(x.kf8), static_cast<void*>(x.vf8), static_cast<void*>(x.kf8s), static_cast<void*>(x.vf8s), static_cast<void*>(x.o),
                    static_cast<void*>(x.kd), static_cast<void*>(x.vd)}) { CHECK(cudaFree(p)); }
    return bad;
}
} // namespace

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "";
    if (std::getenv("E16_TOKENS")) { tokens = std::atoi(std::getenv("E16_TOKENS")); }
    if (tokens < 8192 || tokens % 8192 != 0) { std::printf("E16_TOKENS must be a multiple of 8192\n"); return 1; }
    if (mode == "inputs") { for (const int seq : SEQS) { writeInputs(CLUSTERS_D, seq); } return 0; }
    if (mode != "run") { std::printf("usage: %s inputs | run <offset of the order>\n", argv[0]); return 1; }
    cudaDeviceProp prop;
    CHECK(cudaGetDeviceProperties(&prop, 0));
    int driver = 0, sms = 0, index = argc > 2 ? std::atoi(argv[2]) : 0, bad = 0;
    CHECK(cudaDriverGetVersion(&driver));
    CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    std::FILE* const csv = std::fopen(("clusters_d" + std::to_string(CLUSTERS_D) + ".csv").c_str(), "w");
    if (!csv) { std::printf("cannot write the CSV\n"); return 1; }
    std::FILE* const each = std::fopen(("clusters_d" + std::to_string(CLUSTERS_D) + (fklb::gpuTime.used() ? "_gpu" : "") + "_repetitions.csv").c_str(), "w");
    if (!each) { std::printf("cannot write the CSV of the repetitions\n"); return 1; }
    for (std::FILE* const f : {csv, each}) {
        std::fprintf(f, "# %s, compute capability %d.%d, %d multiprocessors, CUDA %d of the driver, nvcc %d.%d.%d; FKL " LIBRARY_COMMIT "; %d tokens, order %d\n", prop.name, prop.major, prop.minor, sms, driver,
                     __CUDACC_VER_MAJOR__, __CUDACC_VER_MINOR__, __CUDACC_VER_BUILD__, tokens, index);
        std::fprintf(f, "# %s\n", fklb::gpuTime.used() ? fklb::gpuTime.title("the time columns hold the GPU time of a call").c_str() : "the time columns hold the time of the whole call");
    }
    std::fprintf(each, "experiment,point,pair,version,repetition,time_ms,calls\n");
    std::fprintf(csv, "d,causal,seq,bh,tiles,row,kind,cluster,active_blocks,check,ms_median,ms_min,ms_max,values_not_as_library,largest_difference,registers,local_bytes,note\n");
    try {
        for (const bool causal : {false, true}) { for (const int seq : SEQS) { bad += configuration<CLUSTERS_D>(csv, each, seq, causal, index++); } }
    } catch (const std::exception& e) {   // of the library with the GPU time
        std::printf("FAILED: %s\n", e.what());
        return 1;
    }
    std::fclose(csv);
    std::fclose(each);
    std::printf(bad == 0 ? "outputs right\n" : "OUTPUTS WRONG: %d\n", bad);
    return bad == 0 ? 0 : 1;
}
