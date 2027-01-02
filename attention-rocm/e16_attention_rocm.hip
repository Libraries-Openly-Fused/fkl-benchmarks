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

// E16 on AMD GPUs: flash attention with FKL against Composable Kernel, flash-attention 2, Triton (E16's kernel and the one of AMD's aiter library) and MIGraphX. The experiment of
// fkl-self/attention/e16_attention.cu, e16_fp8.cu, attention-libraries/ and pytorch-attention/e16_baselines.py in one program: the same input files (byte for byte, their SHA-256 are in the notes), the same
// configurations, the same check against an fp32 attention, the same columns and the same two kinds of starts (common/gpu_time.h). The rows are in e16_rocm_fkl.hip, e16_rocm_ck.hip, e16_rocm_triton.hip
// and e16_rocm_migraphx.hip; README.md says how to make the kernels that this program loads.
//
// For every configuration (D, causal, S; BH x S = 262,144 queries) every row does this, in an order that is rotated from configuration to configuration and from start to start (E16_ROTATE), and backwards in the starts 1 and 3:
//   1. the output is filled with 0xff (NaN), one call runs, and its heads 0 and BH - 1 are compared with the fp32 attention of its inputs;
//   2. the times (e16_rocm_rows.h);
//   3. in a start for the GPU time the output of the last traced call is compared again, and the row has the larger errors of the two.
// Environment, as in the other E16 programs: E16_INPUT_DIR, E16_FP8_INPUT_DIR (the folders of the input files, which are written if they are not there), E16_DIMS (64,128), E16_CAUSAL (0,1), E16_SEQS
// (512,1024,2048,4096,8192), E16_TOKENS (262144), E16_VARIANTS (the beginnings of the names of the rows to run, or a whole name with "$" at its end; empty = all), E16_ITERS (20 blocks), E16_BLOCK_MS (20), E16_WARMUP_MS (2000), E16_ROTATE (the
// number of the start, 0 to 4), E16_EPI_A, E16_EPI_B (1.25, 0.5), E16_GPU_TIME (the GPU-time library). And E16_KERNEL_DIR, E16_PLAN_CHOICES, E16_PLANS (e16_rocm_rows.h).
#include "e16_rocm_rows.h"

#include <common/csv_writer.h>
#include <common/main.h>
#include <common/nan_safe.h>
#include <common/sha256.h>

#include <hip/hip_fp8.h>

#include <array>
#include <cfloat>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>

namespace e16 {
namespace {

std::string envString(const char* const name, const std::string& fallback) {
    const char* const v = std::getenv(name);
    return v ? std::string(v) : fallback;
}
std::vector<int> envList(const char* const name, const std::string& fallback) {
    std::vector<int> out;
    std::stringstream ss(envString(name, fallback));
    std::string item;
    while (std::getline(ss, item, ',')) { out.push_back(std::stoi(item)); }
    return out;
}

// ------------------------------------------------------------------------------------------------------------------------------------------------------ inputs (E16's files)
float fromBf16(const uint16_t x) {
    const uint32_t bits = static_cast<uint32_t>(x) << 16;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}
uint16_t toBf16(const float x) {   // nearest, ties to even
    uint32_t bits;
    std::memcpy(&bits, &x, 4);
    const uint32_t rest = bits & 0xffffu, odd = (bits >> 16) & 1u;
    return static_cast<uint16_t>((bits >> 16) + (rest > 0x8000u || (rest == 0x8000u && odd) ? 1u : 0u));
}
uint16_t toFp16(const float x) {
    const _Float16 h = static_cast<_Float16>(x);
    uint16_t bits;
    std::memcpy(&bits, &h, 2);
    return bits;
}
float fromFp16(const uint16_t x) {
    _Float16 h;
    std::memcpy(&h, &x, 2);
    return static_cast<float>(h);
}
uint8_t toE4m3(const float x) { return static_cast<uint8_t>(__hip_cvt_float_to_fp8(x, __HIP_SATFINITE, __HIP_E4M3)); }
float fromE4m3(const uint8_t x) {
    __hip_fp8_e4m3 f8;
    f8.__x = static_cast<__hip_fp8_storage_t>(x);
    return static_cast<float>(f8);
}

struct Host {
    Point pt;
    std::vector<uint16_t> q, k, v;
    std::vector<uint8_t> kv8[2][2];      // [0 = int8, 1 = e4m3][0 = K, 1 = V], one scale per token
    std::vector<float> kv8Scales[2][2];
    std::vector<uint8_t> whole8[3];      // Q, K, V in e4m3, one scale for each
    float scales[3]{1.f, 1.f, 1.f};
    size_t n() const { return static_cast<size_t>(pt.bh) * pt.seq * pt.d; }
};

// The generator and the two quantisations of e16_attention.cu, and the one of attention-libraries/e16_fp8_common.h
uint64_t splitmix(uint64_t x) {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}
void fillNormal(std::vector<uint16_t>& p, const uint64_t seed) {
    for (size_t i = 0; i < p.size(); ++i) {
        const uint64_t h = splitmix(seed + i);
        float s = 0.f;
        for (int k = 0; k < 4; ++k) { s += static_cast<float>((h >> (16 * k)) & 0xffff) * (1.f / 65536.f); }
        p[i] = toBf16((s - 2.f) * 1.7320508f);
    }
}
void quantizeTokens(const std::vector<uint16_t>& x, const int d, const bool fp8, std::vector<uint8_t>& q, std::vector<float>& scales) {
    q.resize(x.size());
    scales.resize(x.size() / d);
    for (size_t t = 0; t < scales.size(); ++t) {
        float mx = 0.f;
        for (int e = 0; e < d; ++e) { mx = std::fmax(mx, std::fabs(fromBf16(x[t * d + e]))); }
        const float sc = mx > 0.f ? mx / (fp8 ? 448.f : 127.f) : 1.f;
        scales[t] = sc;
        for (int e = 0; e < d; ++e) {
            const float v = fromBf16(x[t * d + e]) / sc;
            q[t * d + e] = fp8 ? toE4m3(v) : static_cast<uint8_t>(static_cast<int8_t>(std::nearbyint(v)));
        }
    }
}
float quantizeTensor(const std::vector<uint16_t>& x, std::vector<uint8_t>& q) {
    float mx = 0.f;
    for (const uint16_t v : x) { mx = std::fmax(mx, std::fabs(fromBf16(v))); }
    const float scale = mx / 448.f;
    q.resize(x.size());
    for (size_t i = 0; i < x.size(); ++i) { q[i] = toE4m3(fromBf16(x[i]) / scale); }
    return scale;
}
void quantize(Host& h) {
    for (int type = 0; type < 2; ++type) {
        quantizeTokens(h.k, h.pt.d, type == 1, h.kv8[type][0], h.kv8Scales[type][0]);
        quantizeTokens(h.v, h.pt.d, type == 1, h.kv8[type][1], h.kv8Scales[type][1]);
    }
    h.scales[0] = quantizeTensor(h.q, h.whole8[0]);
    h.scales[1] = quantizeTensor(h.k, h.whole8[1]);
    h.scales[2] = quantizeTensor(h.v, h.whole8[2]);
}

template <typename T>
void append(std::vector<char>& bytes, const T* const data, const size_t n) { bytes.insert(bytes.end(), reinterpret_cast<const char*>(data), reinterpret_cast<const char*>(data + n)); }

// A file of the inputs: written if it is not there, else its bytes have to be these. Returns the text for the notes
std::string checkedFile(const std::string& folder, const std::string& name, const std::vector<char>& bytes) {
    const std::string path = folder + "/" + name;
    bool written = false;
    if (std::ifstream f{path, std::ios::binary | std::ios::ate}; f) {
        std::vector<char> old(static_cast<size_t>(f.tellg()));
        f.seekg(0);
        f.read(old.data(), static_cast<std::streamsize>(old.size()));
        if (!f || old != bytes) { throw std::runtime_error(path + " does not have the values of E16's generator"); }
    } else {
        const std::string part = path + ".part";   // written under another name first: a stopped program leaves no short file
        std::ofstream out(part, std::ios::binary);
        out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
        out.close();
        if (!out || std::rename(part.c_str(), path.c_str()) != 0) { throw std::runtime_error("cannot write " + path); }
        written = true;
    }
    return " " + name + " " + std::to_string(bytes.size()) + " bytes sha256 " + fklb::sha256File(path) + (written ? " (written by this run);" : ";");
}
std::string fileName(const std::string& kind, const Point& pt) { return kind + "d" + std::to_string(pt.d) + "_s" + std::to_string(pt.seq) + "_bh" + std::to_string(pt.bh) + ".bin"; }

std::string checkFiles(const Host& h, const bool peaked) {
    std::string notes;
    std::vector<char> bytes;
    if (!peaked) {
        for (const auto* x : {&h.q, &h.k, &h.v}) { append(bytes, x->data(), x->size()); }
        for (int type = 0; type < 2; ++type) {
            for (int t = 0; t < 2; ++t) {
                append(bytes, h.kv8[type][t].data(), h.kv8[type][t].size());
                append(bytes, h.kv8Scales[type][t].data(), h.kv8Scales[type][t].size());
            }
        }
        notes = checkedFile(envString("E16_INPUT_DIR", "."), fileName("e16_input_", h.pt), bytes);
        bytes.clear();
    }
    for (const auto& x : h.whole8) { append(bytes, x.data(), x.size()); }
    append(bytes, h.scales, 3);
    return notes + checkedFile(envString("E16_FP8_INPUT_DIR", envString("E16_INPUT_DIR", ".")), fileName(peaked ? "e16_fp8_peaked_" : "e16_fp8_", h.pt), bytes);
}

Host randomInputs(const Point& pt) {
    Host h;
    h.pt = pt;
    const uint64_t base = 1000ull * pt.d + pt.seq;
    uint64_t seed = 0;
    for (auto* x : {&h.q, &h.k, &h.v}) {
        x->resize(h.n());
        fillNormal(*x, (seed += 11) + base);
    }
    quantize(h);
    return h;
}

// The check input of the rows with fp8 products (attention-libraries/e16_fp8_common.h): one key far above 4095 equal ones, so the small probabilities have to be there. Every output element should be this
constexpr double PEAKED_OUTPUT = 0.57871982;   // 4095 e^-8 / (1 + 4095 e^-8)
Host peakedInputs() {
    Host h;
    h.pt = {64, 4096, 4, false};
    const size_t perHead = static_cast<size_t>(h.pt.seq) * h.pt.d;
    h.q.assign(h.n(), toBf16(1.f));
    h.k.assign(h.n(), toBf16(0.f));
    h.v.assign(h.n(), toBf16(1.f));
    for (int b = 0; b < h.pt.bh; ++b) {
        std::fill_n(h.k.begin() + b * perHead, h.pt.d, toBf16(1.f));
        std::fill_n(h.v.begin() + b * perHead, h.pt.d, toBf16(0.f));
    }
    quantize(h);
    return h;
}

// The inputs on the GPU
class Device {
    std::vector<void*> m_memory;
    void* room(const size_t bytes) {
        void* p = nullptr;
        FKLB_HIP_CHECK(hipMalloc(&p, bytes));
        m_memory.push_back(p);
        return p;
    }
    template <typename T>
    T* copied(const T* const host, const size_t n) {
        T* const p = static_cast<T*>(room(n * sizeof(T)));
        FKLB_HIP_CHECK(hipMemcpy(p, host, n * sizeof(T), hipMemcpyHostToDevice));
        return p;
    }
    template <typename T>
    T* copied(const std::vector<T>& host) { return copied(host.data(), host.size()); }
    uint16_t* inFp16(const std::vector<uint16_t>& bf16) {
        std::vector<uint16_t> x(bf16.size());
        std::transform(bf16.begin(), bf16.end(), x.begin(), [](const uint16_t v) { return toFp16(fromBf16(v)); });
        return copied(x);
    }

public:
    Buffers x{};
    Device(const Host& h, const hipStream_t stream) {
        x.pt = h.pt;
        x.stream = stream;
        x.a = std::stof(envString("E16_EPI_A", "1.25"));
        x.b = std::stof(envString("E16_EPI_B", "0.5"));
        x.q = copied(h.q); x.k = copied(h.k); x.v = copied(h.v);
        x.qf16 = inFp16(h.q); x.kf16 = inFp16(h.k); x.vf16 = inFp16(h.v);
        x.q8 = copied(h.whole8[0]); x.k8 = copied(h.whole8[1]); x.v8 = copied(h.whole8[2]);
        std::copy_n(h.scales, 3, x.scales);
        x.deviceScales = copied(h.scales, 3);
        for (int type = 0; type < 2; ++type) {
            for (int t = 0; t < 2; ++t) {
                x.kv8[type][t] = copied(h.kv8[type][t]);
                x.kv8Scales[type][t] = copied(h.kv8Scales[type][t]);
            }
        }
        for (uint16_t*& c : x.converted) { c = static_cast<uint16_t*>(room(h.n() * 2)); }
        x.o = static_cast<uint16_t*>(room(h.n() * 2));
    }
    ~Device() { for (void* p : m_memory) { (void)hipFree(p); } }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
};

// ------------------------------------------------------------------------------------------------------------------------------------------------------ E16's reference
// one work group per (query row, checked head); scores of the whole row in shared memory; plain fp32 (e16_attention.cu)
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
    for (int o = 16; o > 0; o >>= 1) { m = fmaxf(m, __shfl_xor_sync(~0ull, m, o)); }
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
    for (int o = 16; o > 0; o >>= 1) { l += __shfl_xor_sync(~0ull, l, o); }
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

struct Error {
    double max{0}, mean{0};
};

// The fp32 attention of heads 0 and BH - 1 for every kind of inputs, computed when the first row needs it
class References {
    const Host& m_host;
    std::array<std::vector<float>, static_cast<size_t>(Inputs::COUNT)> m_outputs;

    std::vector<float> compute(const Inputs inputs) const {
        const Point& pt = m_host.pt;
        const size_t perHead = static_cast<size_t>(pt.seq) * pt.d;
        float *x[3]{}, *out = nullptr;
        std::vector<float> heads(2 * perHead);
        for (int t = 0; t < 3; ++t) {
            for (size_t i = 0; i < 2 * perHead; ++i) {
                const size_t at = i < perHead ? i : (pt.bh - 2) * perHead + i;
                const int type = inputs == Inputs::FP8_KV;
                if (inputs == Inputs::FP8) { heads[i] = fromE4m3(m_host.whole8[t][at]) * m_host.scales[t]; }
                else if (t == 0 || inputs == Inputs::BF16 || inputs == Inputs::FP16) { heads[i] = fromBf16((t == 0 ? m_host.q : t == 1 ? m_host.k : m_host.v)[at]); }   // the fp16 values are the same numbers
                else { heads[i] = (type == 1 ? fromE4m3(m_host.kv8[1][t - 1][at]) : static_cast<float>(static_cast<int8_t>(m_host.kv8[0][t - 1][at]))) * m_host.kv8Scales[type][t - 1][at / pt.d]; }
            }
            FKLB_HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&x[t]), heads.size() * sizeof(float)));
            FKLB_HIP_CHECK(hipMemcpy(x[t], heads.data(), heads.size() * sizeof(float), hipMemcpyHostToDevice));
        }
        FKLB_HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&out), heads.size() * sizeof(float)));
        referenceAttention<<<dim3(pt.seq, 2), 128, pt.seq * sizeof(float)>>>(x[0], x[1], x[2], out, pt.seq, pt.d, pt.causal, 1.f / std::sqrt(static_cast<float>(pt.d)));
        FKLB_HIP_CHECK(hipGetLastError());
        FKLB_HIP_CHECK(hipMemcpy(heads.data(), out, heads.size() * sizeof(float), hipMemcpyDeviceToHost));
        for (float* p : {x[0], x[1], x[2], out}) { FKLB_HIP_CHECK(hipFree(p)); }
        return heads;
    }

public:
    explicit References(const Host& host) : m_host(host) {}
    Error errorOf(const Row& row, const Buffers& x) {
        std::vector<float>& reference = m_outputs[static_cast<size_t>(row.inputs)];
        if (reference.empty()) { reference = compute(row.inputs); }
        const size_t perHead = static_cast<size_t>(x.pt.seq) * x.pt.d;
        std::vector<uint16_t> o(2 * perHead);
        FKLB_HIP_CHECK(hipMemcpy(o.data(), x.o, perHead * 2, hipMemcpyDeviceToHost));
        FKLB_HIP_CHECK(hipMemcpy(o.data() + perHead, x.o + static_cast<size_t>(x.pt.bh - 1) * perHead, perHead * 2, hipMemcpyDeviceToHost));
        Error error;
        for (size_t i = 0; i < o.size(); ++i) {
            const double value = static_cast<double>(row.fp16 ? fromFp16(o[i]) : fromBf16(o[i])) * row.factor;
            const double e = std::fabs(value - (row.affine ? static_cast<double>(reference[i]) * x.a + x.b : static_cast<double>(reference[i])));
            error.max = fklb::maxKeepNaN(error.max, e);
            error.mean += e;
        }
        error.mean /= static_cast<double>(o.size());
        return error;
    }
};

// ------------------------------------------------------------------------------------------------------------------------------------------------------ rows
std::string clean(std::string s) {   // a cell of the CSV
    for (char& c : s) { if (c == ',') { c = ';'; } else if (c == '\n' || c == '"') { c = ' '; } }
    return s;
}

// What common/gpu_time_rocm.cpp knows about the kernels of the last traced call
std::string kernelFacts() {
    static const auto facts = [] {
        void* const library = dlopen(std::getenv("E16_GPU_TIME"), RTLD_NOW | RTLD_NOLOAD);   // common/gpu_time.h opened it
        return library ? reinterpret_cast<const char* (*)()>(dlsym(library, "e16_gpu_time_facts")) : nullptr;
    }();
    return facts ? facts() : "";
}

struct Output {
    fklb::CsvWriter& csv;
    fklb::AttentionRepetitions& repetitions;
    std::string gpu;

    void row(const Point& pt, const Row& r, const int position, const Timing& t, const Error& error, const std::string& facts, const std::string& note) const {
        const double flops = 4.0 * pt.bh * static_cast<double>(pt.seq) * pt.seq * pt.d * (pt.causal ? 0.5 : 1.0);
        const auto cell = [](const double value, const bool there, const int digits = 9) {   // empty where the row does not have this value
            std::ostringstream text;
            if (there) { text << std::setprecision(digits) << value; }
            return text.str();
        };
        const bool ran = r.refused.empty(), timed = t.reps > 0, time = !t.intervals.empty();
        const double tflops = time ? flops / (t.median * 1e-3) / 1e12 : 0.0;
        csv.row(gpu, r.name, pt.d, pt.seq, pt.bh, pt.causal ? 1 : 0, position, t.intervals.size(), t.reps, t.tStartMs, t.tEndMs, cell(t.median, time), cell(t.min, time), cell(t.max, time),
                cell(t.single, time && !fklb::gpuTime.used()), cell(tflops, time), cell(error.max, ran), cell(error.mean, ran), t.operations, clean(r.schedule), 0, 0, 0, "", clean(facts),
                clean(t.note + (t.note.empty() || note.empty() ? "" : "; ") + note), cell(t.prepUs, timed), cell(1000.0 * medianOf(t.starts) / std::max(t.reps, 1), !t.starts.empty(), 4));
        csv.flush();
        if (timed) { repetitions.row("d" + std::to_string(pt.d) + "_c" + (pt.causal ? "1" : "0") + "_s" + std::to_string(pt.seq), r.name, t.intervals, t.starts, t.reps); }
        std::cout << r.name << " D=" << pt.d << " S=" << pt.seq << " BH=" << pt.bh << " causal=" << pt.causal << ": " << (fklb::gpuTime.used() ? "GPU time " : "") << t.median << " ms (" << t.reps
                  << " calls per block), single " << t.single << " ms, " << tflops << " TFLOP/s, start " << 1000.0 * medianOf(t.starts) / std::max(t.reps, 1) << " us, warm-up " << t.warmUpMs << " ms, max err "
                  << error.max << ", mean err " << error.mean << (note.empty() ? "" : " | " + note) << (t.note.empty() ? "" : " | " + t.note) << std::endl;
    }
};

std::vector<Row> rowsOf(const Buffers& x) {
    std::vector<Row> rows;
    addFklRows(x, rows);
    addCkRows(x, rows);
    addPytorchRows(x, rows);
    addTritonRows(x, rows);
    addMigraphxRows(x, rows);
    rows.erase(std::remove_if(rows.begin(), rows.end(), [](const Row& r) { return !wanted(r.name); }), rows.end());
    return rows;
}

Error checkedCall(const Row& r, const Buffers& x, References& references) {
    FKLB_HIP_CHECK(hipMemset(x.o, 0xff, x.n() * 2));
    r.once();
    FKLB_HIP_CHECK(hipGetLastError());
    FKLB_HIP_CHECK(hipStreamSynchronize(x.stream));
    return references.errorOf(r, x);
}

void runConfiguration(const Host& host, const hipStream_t stream, const int index, const Output& output) {
    const Device device(host, stream);
    const Buffers& x = device.x;
    References references(host);
    std::vector<Row> rows = rowsOf(x);
    const size_t start = static_cast<size_t>(std::atoi(envString("E16_ROTATE", "0").c_str()));
    if (start % 2 == 1) { std::reverse(rows.begin(), rows.end()); }   // starts 1 and 3 go through the rows backwards, so a row has not the same one before it in every start
    for (size_t i = 0; i < rows.size(); ++i) {
        // The first place moves on by one with every configuration and by a fifth of the rows with every start
        Row& r = rows[(i + index + start * ((rows.size() + 4) / 5)) % rows.size()];
        const int position = static_cast<int>(i);
        if (!r.refused.empty()) {
            output.row(x.pt, r, position, {}, {}, "", r.refused);
            continue;
        }
        Error error = checkedCall(r, x, references);
        const Timing t = r.timed();
        std::string note, facts;
        if (fklb::gpuTime.used()) {
            FKLB_HIP_CHECK(hipStreamSynchronize(stream));
            const Error last = references.errorOf(r, x);
            error = {fklb::maxKeepNaN(error.max, last.max), fklb::maxKeepNaN(error.mean, last.mean)};
            facts = kernelFacts();
        }
        if (!t.steady) { note = "the warm-up ended at its limit of 10 s before two windows agreed within 2 percent"; }
        output.row(x.pt, r, position, t, error, facts, note);
        r = Row{};   // what the row holds on the GPU (a program of MIGraphX) is free for the next one
    }
}

// The check input: a row with blocks = 0 for every row with fp8 products
void runPeaked(const hipStream_t stream, const Output& output, const Host& host) {
    const Device device(host, stream);
    const Buffers& x = device.x;
    References references(host);
    int position = 0;
    for (Row& r : rowsOf(x)) {
        if (r.inputs != Inputs::FP8) { continue; }
        if (!r.refused.empty()) {
            output.row(x.pt, r, position++, {}, {}, "", "check input: " + r.refused);
            continue;
        }
        const Error error = checkedCall(r, x, references);
        std::vector<uint16_t> o(x.n());
        FKLB_HIP_CHECK(hipMemcpy(o.data(), x.o, o.size() * 2, hipMemcpyDeviceToHost));
        double low = INFINITY, high = -INFINITY;
        for (const uint16_t v : o) {
            low = std::fmin(low, static_cast<double>(fromBf16(v)) * r.factor);
            high = std::fmax(high, static_cast<double>(fromBf16(v)) * r.factor);
        }
        std::ostringstream note;
        note << "check input (one key far above 4095 equal ones; not timed): every output element should be " << PEAKED_OUTPUT << "; got " << low << " to " << high;
        output.row(x.pt, r, position++, {}, error, "", note.str());
        r = Row{};
    }
}
}  // namespace

const Settings& settings() {
    static const Settings s{std::stoi(envString("E16_ITERS", "20")), std::stod(envString("E16_BLOCK_MS", "20")), std::stod(envString("E16_WARMUP_MS", "2000"))};
    return s;
}
bool wanted(const std::string& row) {
    static const std::vector<std::string> prefixes = [] {
        std::vector<std::string> out;
        std::stringstream ss(envString("E16_VARIANTS", ""));
        std::string item;
        while (std::getline(ss, item, ',')) { out.push_back(item); }
        return out;
    }();
    return prefixes.empty() || std::any_of(prefixes.begin(), prefixes.end(), [&](const std::string& p) { return !p.empty() && p.back() == '$' ? row + '$' == p : row.rfind(p, 0) == 0; });
}
bool allPlans() {
    static const bool all = envString("E16_PLANS", "") == "all";
    return all;
}
std::string kernelDir() { return envString("E16_KERNEL_DIR", "."); }
std::string chosenPlan(const std::string& row, const Point& pt) {
    static const std::vector<std::string> lines = [] {
        std::vector<std::string> out;
        const std::string path = envString("E16_PLAN_CHOICES", "");
        if (path.empty()) { return out; }
        std::ifstream f(path);
        if (!f) { throw std::runtime_error("cannot read " + path); }
        std::string line;
        while (std::getline(f, line)) { if (!line.empty() && line[0] != '#') { out.push_back(line); } }
        return out;
    }();
    for (const std::string& line : lines) {
        std::istringstream words(line);
        std::string name, plan;
        int d = 0, seq = 0, causal = 0;
        words >> name >> d >> seq >> causal >> plan;
        if (words && name == row && d == pt.d && seq == pt.seq && causal == static_cast<int>(pt.causal)) { return plan; }
    }
    return "";
}
}  // namespace e16

int launch() {
    using namespace e16;
    hipDeviceProp_t device;
    FKLB_HIP_CHECK(hipGetDeviceProperties(&device, 0));
    hipStream_t stream = nullptr;
    FKLB_HIP_CHECK(hipStreamCreate(&stream));
    const std::vector<int> dims = envList("E16_DIMS", "64,128"), causals = envList("E16_CAUSAL", "0,1"), seqs = envList("E16_SEQS", "512,1024,2048,4096,8192");
    const int tokens = std::stoi(envString("E16_TOKENS", "262144"));
    std::string files = "; input files:";
    for (const int d : dims) { for (const int seq : seqs) { files += checkFiles(randomInputs({d, seq, tokens / seq, false}), false); } }
    const Host peaked = peakedInputs();
    files += checkFiles(peaked, true);
    {
        fklb::AttentionRepetitions repetitions("e16_attention_rocm");
        fklb::CsvWriter csv("e16_attention_rocm.csv", fklb::gpuTime.title("E16 on AMD GPUs: flash attention of FKL, Composable Kernel, flash-attention 2, PyTorch, Triton and MIGraphX"),
                            {"gpu", "variant", "d", "seq", "bh", "causal", "position", "blocks", "calls_per_block", "t_start_ms", "t_end_ms", "time_ms_median", "time_ms_min", "time_ms_max", "single_ms_median",
                             "tflops_median", "max_abs_err", "mean_abs_err", "kernels", "schedule", "block_q", "block_kv", "num_warps", "split_kv", "kernel_facts", "note", "prep_us_per_call", "start_us_per_call"},
                            "Q, K and V (BH, S, D) contiguous; mma_raw, ck_fmha, flash_attn, flash, triton, aiter_triton, migraphx in bf16, *_fp16 the same values in fp16 with fp16 output, *_fp8 in e4m3 with one fp32 scale "
                            "for each of the three (max|x| / 448) and bf16 output; *_epilogue*: o * " + envString("E16_EPI_A", "1.25") + " + " + envString("E16_EPI_B", "0.5") + " after the attention; *int8*, *fp8kv*, "
                            "*fp8dequant: K and V in one byte with one fp32 scale per token, Q and the products in bf16; " + fklb::timeNotes() + "; the warm-up goes on until the times of two windows of 0.25 s agree within 2 "
                            "percent, 10 s at most; TFLOP/s = 4 BH S^2 D (halved for causal) / time_ms_median; error against an fp32 attention of the same inputs, first and last head; a row with blocks = 0 has the "
                            "reason in its note or is the check input for fp8 products; flash_attn runs the kernels of CK f8d3f0da, as ck_fmha (flash-attention's repository has CK 6ea412f8); flash = PyTorch's own flash attention, the kernels of "
                            "the AOTriton in its package; the kernels of flash, Triton and aiter are started from C++ (from Python in E16's rows for NVIDIA GPUs); block_q, block_kv, num_warps and "
                            "split_kv are empty here (0), the tile is in the column schedule; kernels = -1 in a start for the whole call" + files);
        const Output output{csv, repetitions, device.name};
        int index = 0;
        for (const int d : dims) {
            for (const int seq : seqs) {
                Host host = randomInputs({d, seq, tokens / seq, false});
                for (const int causal : causals) {
                    host.pt.causal = causal != 0;
                    runConfiguration(host, stream, index++, output);
                }
            }
        }
        runPeaked(stream, output, peaked);
    }
    FKLB_HIP_CHECK(hipStreamDestroy(stream));
    return 0;
}
