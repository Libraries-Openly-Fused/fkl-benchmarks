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

// E16 with FP8 inputs: the parts that the programs share, on top of e16_library_common.h (E16's bf16 input files, reference kernel, timing, capture and CSV). No FKL object.
// The programs: fkl-self/attention/e16_fp8.cu (FKL), attention-libraries/e16_fp8_cutlass.cu (CUTLASS) and pytorch-attention/e16_fp8_baselines.py (cuDNN, flash-attention).
//   - THE INPUTS: Q, K and V of E16's bf16 file in e4m3, with ONE fp32 scale for each of the three (an FP8 product takes one scale per operand; E16's own e4m3 K and V have one per token):
//     scale = max|x| / 448 over the whole tensor, the e4m3 value nearest to x / scale (ties to even, saturated to the finite range). value = e4m3 x scale.
//     They are in files of their own, e16_fp8_d<D>_s<S>_bh<BH>.bin in E16_FP8_INPUT_DIR: the bytes of Q, K and V (BH x S x D each), then the three scales. The first C++ program that runs
//     writes a missing file; every C++ program checks that a file is exactly this quantisation of E16's bf16 file and stops otherwise. E16's files are only read.
//   - THE CHECK INPUT, one key far above 4095 equal ones (e16_fp8_peaked_d64_s4096_bh4.bin; not timed): every query is 1, the first key is 1 and the others are 0, the first value is 0
//     and the others are 1. The first key has the score 8, the others 0, so that every element of the output is 4095 e^-8 / (1 + 4095 e^-8) = 0.578720. It shows two things that random inputs do
//     not: an FP8 probability needs a scale (each small one is e^-8 of the largest, less than the smallest e4m3 value), and the sum of 4095 equal products needs 19 bits (the FP8 tensor cores of
//     an RTX 4090 keep 14, and the output is 0.065 too low there).
//   - the fp32 reference of the dequantised inputs, for the first and the last head.
#pragma once

#include "e16_library_common.h"

#include <cstdio>

namespace {

struct Fp8Inputs {
    std::vector<int8_t> x[3];   // the e4m3 bytes of Q, K, V
    float scales[3]{1.f, 1.f, 1.f};
};

constexpr double PEAKED_OUTPUT = 0.57871982;   // 4095 e^-8 / (1 + 4095 e^-8)
constexpr int PEAKED_D = 64, PEAKED_SEQ = 4096, PEAKED_BH = 4;

std::string fp8InputDir() { return envString("E16_FP8_INPUT_DIR", "."); }
std::string fp8InputName(const int d, const int seq, const int bh, const bool peaked) {
    return std::string("e16_fp8_") + (peaked ? "peaked_" : "") + "d" + std::to_string(d) + "_s" + std::to_string(seq) + "_bh" + std::to_string(bh) + ".bin";
}

float quantizeTensorE4m3(const std::vector<__nv_bfloat16>& x, std::vector<int8_t>& q) {
    float mx = 0.f;
    for (const __nv_bfloat16 v : x) { mx = std::fmax(mx, std::fabs(__bfloat162float(v))); }
    const float scale = mx / 448.f;
    q.resize(x.size());
    for (size_t i = 0; i < x.size(); ++i) { q[i] = static_cast<int8_t>(__nv_cvt_float_to_fp8(__bfloat162float(x[i]) / scale, __NV_SATFINITE, __NV_E4M3)); }
    return scale;
}

// The FP8 inputs of one configuration, from the bf16 values. A missing file is written; an existing one must hold exactly these bytes
Fp8Inputs fp8Inputs(const std::vector<__nv_bfloat16>& q, const std::vector<__nv_bfloat16>& k, const std::vector<__nv_bfloat16>& v, const std::string& path) {
    Fp8Inputs in;
    in.scales[0] = quantizeTensorE4m3(q, in.x[0]);
    in.scales[1] = quantizeTensorE4m3(k, in.x[1]);
    in.scales[2] = quantizeTensorE4m3(v, in.x[2]);
    const size_t n = q.size();
    std::vector<char> bytes(3 * n + sizeof(in.scales));
    for (int t = 0; t < 3; ++t) { std::memcpy(bytes.data() + t * n, in.x[t].data(), n); }
    std::memcpy(bytes.data() + 3 * n, in.scales, sizeof(in.scales));
    if (std::ifstream f{path, std::ios::binary | std::ios::ate}; f) {
        std::vector<char> old(static_cast<size_t>(f.tellg()));
        f.seekg(0);
        f.read(old.data(), static_cast<std::streamsize>(old.size()));
        if (!f || old != bytes) { throw std::runtime_error(path + " is not the e4m3 quantisation of E16's bf16 input"); }
        return in;
    }
    const std::string part = path + ".part";   // written under another name first: a stopped program leaves no short file
    std::ofstream f(part, std::ios::binary);
    f.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    f.close();
    if (!f || std::rename(part.c_str(), path.c_str()) != 0) { throw std::runtime_error("cannot write " + path); }
    std::cout << "written " << path << std::endl;
    return in;
}

Fp8Inputs fp8Inputs(const Point& pt, const Inputs& in) { return fp8Inputs(in.q, in.k, in.v, fp8InputDir() + "/" + fp8InputName(pt.d, pt.seq, pt.bh, false)); }

// The bf16 values of the check input
void peakedValues(std::vector<__nv_bfloat16>& q, std::vector<__nv_bfloat16>& k, std::vector<__nv_bfloat16>& v) {
    const size_t perHead = static_cast<size_t>(PEAKED_SEQ) * PEAKED_D, n = PEAKED_BH * perHead;
    q.assign(n, __float2bfloat16(1.f));
    k.assign(n, __float2bfloat16(0.f));
    v.assign(n, __float2bfloat16(1.f));
    for (int h = 0; h < PEAKED_BH; ++h) {
        std::fill_n(k.begin() + h * perHead, PEAKED_D, __float2bfloat16(1.f));
        std::fill_n(v.begin() + h * perHead, PEAKED_D, __float2bfloat16(0.f));
    }
}
Fp8Inputs peakedInputs() {
    std::vector<__nv_bfloat16> q, k, v;
    peakedValues(q, k, v);
    return fp8Inputs(q, k, v, fp8InputDir() + "/" + fp8InputName(PEAKED_D, PEAKED_SEQ, PEAKED_BH, true));
}

// Every FP8 file of this run, for the notes of the CSV: name, size, SHA-256. Writes the missing ones and checks the others
std::string checkFp8InputFiles(const std::vector<int>& dims, const std::vector<int>& seqs, const int tokens, const int minBh, const int fixedBh) {
    std::string notes = "; FP8 input files (E16_FP8_INPUT_DIR; checked against the quantisation of E16's bf16 files):";
    const auto note = [&](const std::string& name) {
        const std::string path = fp8InputDir() + "/" + name;
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        notes += " " + name + " " + std::to_string(f ? static_cast<long long>(f.tellg()) : -1) + " bytes sha256 " + fklb::sha256File(path) + ";";
    };
    for (const int d : dims) {
        for (const int seq : seqs) {
            const Point pt{d, seq, fixedBh > 0 ? fixedBh : std::max(minBh, tokens / seq), false};
            fp8Inputs(pt, readInputs(d, seq, pt.bh, inputDir() + "/" + inputName(d, seq, pt.bh)));
            note(fp8InputName(d, seq, pt.bh, false));
            notes += " from " + inputName(d, seq, pt.bh) + " sha256 " + fklb::sha256File(inputDir() + "/" + inputName(d, seq, pt.bh)) + ";";
        }
    }
    peakedInputs();
    note(fp8InputName(PEAKED_D, PEAKED_SEQ, PEAKED_BH, true));
    return notes;
}

template <typename T>
T* uploaded(const std::vector<T>& v) {
    T* p = nullptr;
    FKLB_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&p), v.size() * sizeof(T)));
    FKLB_CUDA_CHECK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return p;
}

// The fp32 copies of the two checked heads (the first and the last) of the dequantised FP8 inputs, for errorAgainst
struct Fp8References {
    float* x[3]{nullptr, nullptr, nullptr};
    Fp8References(const Point& pt, const Fp8Inputs& in) {
        const size_t perHead = static_cast<size_t>(pt.seq) * pt.d;
        for (int t = 0; t < 3; ++t) {
            std::vector<float> heads(2 * perHead);
            for (size_t i = 0; i < 2 * perHead; ++i) {
                __nv_fp8_e4m3 f8;
                f8.__x = static_cast<__nv_fp8_storage_t>(in.x[t][i < perHead ? i : (pt.bh - 2) * perHead + i]);
                heads[i] = static_cast<float>(f8) * in.scales[t];
            }
            x[t] = uploaded(heads);
        }
    }
    ~Fp8References() { for (float* p : x) { cudaFree(p); } }
    Fp8References(const Fp8References&) = delete;
    Fp8References& operator=(const Fp8References&) = delete;
};

// The smallest and the largest output element of the check input, for the note of its row
std::string peakedNote(const __nv_bfloat16* o) {
    std::vector<__nv_bfloat16> h(static_cast<size_t>(PEAKED_BH) * PEAKED_SEQ * PEAKED_D);
    FKLB_CUDA_CHECK(cudaMemcpy(h.data(), o, h.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    double lo = INFINITY, hi = -INFINITY;
    for (const __nv_bfloat16 v : h) { lo = std::fmin(lo, __bfloat162float(v)); hi = std::fmax(hi, __bfloat162float(v)); }
    std::ostringstream text;
    text << "check input (one key far above 4095 equal ones; not timed): every output element should be " << PEAKED_OUTPUT << "; got " << lo << " to " << hi;
    return text.str();
}

// the notes of the CSV that hold for every FP8 program
const char* const E16_FP8_COMMON_NOTES =
    "Q, K and V (BH, S, D) contiguous in e4m3, one fp32 scale for each of the three (max|x| / 448 of E16's bf16 tensor; nearest, ties to even, saturated), bf16 output; the column schedule says in "
    "which precision the products are computed; time_ms_* = per call, from `blocks` blocks of `calls_per_block` calls enqueued back to back between two CUDA events, after a warm-up of at least "
    "E16_WARMUP_MS of GPU time (E16's timeCall); position = place of the row in the order of its configuration; t_start_ms and t_end_ms = wall clock of the blocks, for the join with the clock "
    "sampler; single_ms_median = median of `blocks` single calls, each synchronised; TFLOP/s = 4 BH S^2 D (halved for causal) / time_ms_median; error against an fp32 attention of the dequantised "
    "e4m3 inputs, first and last head; kernels and per-kernel facts from capturing one call into a CUDA graph; one row with blocks = 0 is the check input, see its note";

}  // namespace
