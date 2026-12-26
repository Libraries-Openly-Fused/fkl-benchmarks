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

// SCRATCH TEST FP8KV-F16 (branch scratch-fp8kv-f16, not for main): every stage of fp8kv_operations.h and today's fk::TokenDequantStage<__nv_fp8_e4m3> on all 256 e4m3 codes, each
// code in each of the 8 byte positions, through the stage IOp as the pattern calls it, against the exact product (value x scale, exact in double). No timing.
// 1. On the GPU, unless E16_STAGE_CPU=1: the bits of the device against the bits of the host path of the same operation, which rounds as IEEE 754 says and keeps subnormals. One
//    different bit is a FAIL. The e4m3 subnormals (codes 0x01-0x07, 0x81-0x87) are bf16 subnormals inside TokenDequantBf16Stage: if the hardware flushed them, they would be zero here.
// 2. The errors, from the bits of the device (of the host path with E16_STAGE_CPU=1), for three sets of scales: all the scales that the inputs of E16 can have (max|x| / 448 with
//    max|x| a bf16 value from 1 to 4), and 4,096 fp32 scales from 2^-20 to 2^7, as they are and rounded to 8 significant bits.
// 3. The limits: the same, per power of two of the scale.
// 4. A token outside the sequence, and the two NaN codes.
#include <common/main.h>
#include <common/status_check.h>

#include <fused_kernel/fused_kernel.h>
#include <fused_kernel/algorithms/attention/attention_operations.h>

#include "fp8kv_operations.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {
constexpr int GROUPS = 256;   // 8 bytes each: every code once in every byte position, with other neighbours
uint32_t codeAt(const int group, const int position) { return static_cast<uint32_t>(group + 37 * position) & 0xFFu; }

double e4m3Value(const uint32_t code) {
    const int e = (code >> 3) & 15, m = code & 7;
    const double a = e == 0 ? std::ldexp(m, -9) : std::ldexp(8 + m, e - 10);
    return (code & 0x80u) ? -a : a;
}
bool isNaNCode(const uint32_t code) { return (code & 0x7Fu) == 0x7Fu; }
bool isSubnormalCode(const uint32_t code) { return (code & 0x78u) == 0u && (code & 7u) != 0u; }

double f16Value(const uint32_t bits) {
    const int e = (bits >> 10) & 31, m = bits & 1023;
    const double a = e == 31 ? (m ? NAN : INFINITY) : (e == 0 ? std::ldexp(m, -24) : std::ldexp(1024 + m, e - 25));
    return (bits & 0x8000u) ? -a : a;
}

template <typename StageIOp>
__global__ void runStage(const uint64_t* packed, const StageIOp stage, const bool inside, uint4* out, const int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { out[i] = fk::make_tuple(packed[i % GROUPS], fk::Point{0, i / GROUPS, 0}, inside) | stage; }
}

struct Result {
    std::vector<uint4> bits;
    long different{0};   // values whose bits differ between the device and the host path
};

// all the groups with all the scales through one stage: the host path, and the device
template <typename Stage>
Result run(const std::vector<uint64_t>& packed, const std::vector<float>& scales, const bool inside, const bool gpu) {
    const int n = GROUPS * static_cast<int>(scales.size());
    Result r;
    r.bits.resize(n);
    const auto host = Stage::build(fk::TokenDequantStageParams{scales.data(), static_cast<int>(scales.size())});
    for (int i = 0; i < n; ++i) { r.bits[i] = fk::make_tuple(packed[i % GROUPS], fk::Point{0, i / GROUPS, 0}, inside) | host; }
    if (!gpu) { return r; }
    uint64_t* dPacked = nullptr;
    float* dScales = nullptr;
    uint4* dOut = nullptr;
    FKLB_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&dPacked), packed.size() * sizeof(uint64_t)));
    FKLB_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&dScales), scales.size() * sizeof(float)));
    FKLB_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&dOut), n * sizeof(uint4)));
    FKLB_CUDA_CHECK(cudaMemcpy(dPacked, packed.data(), packed.size() * sizeof(uint64_t), cudaMemcpyHostToDevice));
    FKLB_CUDA_CHECK(cudaMemcpy(dScales, scales.data(), scales.size() * sizeof(float), cudaMemcpyHostToDevice));
    const auto device = Stage::build(fk::TokenDequantStageParams{dScales, static_cast<int>(scales.size())});
    runStage<<<(n + 255) / 256, 256>>>(dPacked, device, inside, dOut, n);
    FKLB_CUDA_CHECK(cudaGetLastError());
    std::vector<uint4> bits(n);
    FKLB_CUDA_CHECK(cudaMemcpy(bits.data(), dOut, n * sizeof(uint4), cudaMemcpyDeviceToHost));
    FKLB_CUDA_CHECK(cudaFree(dPacked));
    FKLB_CUDA_CHECK(cudaFree(dScales));
    FKLB_CUDA_CHECK(cudaFree(dOut));
    for (int i = 0; i < n; ++i) {
        uint16_t a[8], b[8];
        std::memcpy(a, &r.bits[i], sizeof(a));
        std::memcpy(b, &bits[i], sizeof(b));
        for (int p = 0; p < 8; ++p) {
            // the payload of a NaN is not compared (NaN codes, and the scales above the limits)
            const bool nanA = (a[p] & 0x7FFFu) > 0x7F80u, nanB = (b[p] & 0x7FFFu) > 0x7F80u;
            if (a[p] != b[p] && !(nanA && nanB)) { ++r.different; }
        }
    }
    r.bits = bits;
    return r;
}

struct Errors {
    long values{0}, otherThanToday{0}, otherThanExact{0}, notFinite{0}, lostSubnormals{0};
    double largest{0}, squares{0};
};

// the codes that are neither NaN nor zero, with the scales first ... last
Errors errorsOf(const std::vector<uint4>& bits, const std::vector<uint4>& today, const std::vector<float>& scales, const bool f16, const int first, const int last) {
    Errors e;
    for (int s = first; s < last; ++s) {
        for (int g = 0; g < GROUPS; ++g) {
            uint16_t r[8], t[8];
            std::memcpy(r, &bits[s * GROUPS + g], sizeof(r));
            std::memcpy(t, &today[s * GROUPS + g], sizeof(t));
            for (int p = 0; p < 8; ++p) {
                const uint32_t code = codeAt(g, p);
                if (isNaNCode(code) || (code & 0x7Fu) == 0u) { continue; }
                const double exact = e4m3Value(code) * static_cast<double>(scales[s]);
                const double got = f16 ? f16Value(r[p]) : fk::fp8kv_detail::bf16Value(r[p]);
                ++e.values;
                if (!f16 && r[p] != t[p]) { ++e.otherThanToday; }
                if (!f16 && r[p] != fk::fp8kv_detail::roundToBf16(exact)) { ++e.otherThanExact; }
                if (!std::isfinite(got)) { ++e.notFinite; continue; }
                if (isSubnormalCode(code) && got == 0.0) { ++e.lostSubnormals; }
                const double rel = std::fabs(got - exact) / std::fabs(exact);
                e.largest = std::fmax(e.largest, rel);
                e.squares += rel * rel;
            }
        }
    }
    return e;
}

uint64_t mix(uint64_t x) {   // splitmix64: the same scales on every machine
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}
float mantissa(const uint64_t seed) { return 1.f + static_cast<float>(mix(seed) & 0x7FFFFFu) * 0x1p-23f; }

struct StageRow {
    std::string name;
    bool f16;
    Result (*run)(const std::vector<uint64_t>&, const std::vector<float>&, bool, bool);
};
}  // namespace

int launch() {
    const char* cpu = std::getenv("E16_STAGE_CPU");
    const bool gpu = !(cpu != nullptr && std::string(cpu) == "1");
    if (gpu) {
        cudaDeviceProp prop;
        FKLB_CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
        std::printf("GPU: %s\n", prop.name);
    } else {
        std::printf("CPU only (E16_STAGE_CPU=1): the host path of the operations, no device\n");
    }
    const std::vector<StageRow> stages{{"today (TokenDequantStage)", false, run<fk::TokenDequantStage<__nv_fp8_e4m3>>},
                                       {"pair unpack, fp32 product", false, run<fk::TokenDequantPairStage<__nv_fp8_e4m3>>},
                                       {"bf16, two steps", false, run<fk::TokenDequantBf16Stage<2>>},
                                       {"bf16, one step", false, run<fk::TokenDequantBf16Stage<1>>},
                                       {"f16", true, run<fk::TokenDequantF16Stage<__nv_fp8_e4m3>>}};
    std::vector<uint64_t> packed(GROUPS);
    for (int g = 0; g < GROUPS; ++g) {
        for (int p = 0; p < 8; ++p) { packed[g] |= static_cast<uint64_t>(codeAt(g, p)) << (8 * p); }
    }
    long failures = 0;

    // the two sets of scales
    std::vector<float> e16Scales, wide, shortScales;
    for (int i = 0; i < 256; ++i) { e16Scales.push_back(std::ldexp(static_cast<float>(128 + i % 128), i / 128 - 7) / 448.f); }
    for (int i = 0; i < 4096; ++i) { wide.push_back(std::ldexp(mantissa(i), static_cast<int>(mix(100000 + i) % 27) - 20)); }
    for (const float x : wide) { shortScales.push_back(__bfloat162float(__float2bfloat16(x))); }
    const struct { const char* name; const std::vector<float>& scales; } sets[3]{{"all the scales of E16's inputs (bf16 maximum in [1, 4) / 448)", e16Scales}, {"4,096 fp32 scales in [2^-20, 2^7)", wide},
                                                                                 {"the same scales rounded to 8 significant bits (as a quantiser could choose them)", shortScales}};
    for (const auto& set : sets) {
        std::printf("\n%s: %zu scales x 252 codes x 8 positions\n", set.name, set.scales.size());
        std::printf("%-27s %14s %14s %14s %12s %12s %11s %9s\n", "stage", "GPU != host", "!= today %", "!= rounded %", "largest rel", "rms rel", "subn. lost", "inf/NaN");
        std::vector<uint4> today;
        for (const StageRow& stage : stages) {
            const Result r = stage.run(packed, set.scales, true, gpu);
            if (today.empty()) { today = r.bits; }
            const Errors e = errorsOf(r.bits, today, set.scales, stage.f16, 0, static_cast<int>(set.scales.size()));
            const auto percent = [&](const long n) { return stage.f16 ? std::string("-") : std::to_string(100.0 * static_cast<double>(n) / static_cast<double>(e.values)); };
            std::printf("%-27s %14s %14s %14s %12.6f %12.6f %11ld %9ld\n", stage.name.c_str(), gpu ? std::to_string(r.different).c_str() : "not run", percent(e.otherThanToday).c_str(),
                        percent(e.otherThanExact).c_str(), e.largest, std::sqrt(e.squares / static_cast<double>(e.values)), e.lostSubnormals, e.notFinite);
            failures += r.different;
        }
    }

    // the limits: 64 scales in [2^e, 2^(e+1)) per row
    const std::vector<int> exponents{-126, -120, -110, -100, -60, -30, -26, -24, -20, -18, -16, -15, -14, -13, -10, -7, 0, 5, 6, 7, 8, 9, 20, 100};
    std::vector<float> limits;
    for (const int e : exponents) {
        for (int i = 0; i < 64; ++i) { limits.push_back(std::ldexp(i == 0 ? 1.f : mantissa(1000 * (e + 200) + i), e)); }
    }
    std::printf("\nlimits: largest relative error for the scales in [2^e, 2^(e+1)), and in brackets the share of the results that are inf or NaN\n%6s", "e");
    for (const StageRow& stage : stages) { std::printf(" %27s", stage.name.c_str()); }
    std::printf("\n");
    std::vector<Result> results;
    for (const StageRow& stage : stages) {
        results.push_back(stage.run(packed, limits, true, gpu));
        failures += results.back().different;
    }
    for (size_t i = 0; i < exponents.size(); ++i) {
        std::printf("%6d", exponents[i]);
        for (size_t s = 0; s < stages.size(); ++s) {
            const Errors e = errorsOf(results[s].bits, results[0].bits, limits, stages[s].f16, static_cast<int>(i) * 64, static_cast<int>(i + 1) * 64);
            char cell[64];
            std::snprintf(cell, sizeof(cell), "%.5f (%.1f %%)", e.largest, 100.0 * static_cast<double>(e.notFinite) / static_cast<double>(e.values));
            std::printf(" %27s", cell);
        }
        std::printf("\n");
    }
    if (gpu) {
        std::printf("GPU != host in this table:");
        for (const Result& r : results) { std::printf(" %ld", r.different); }
        std::printf("\n");
    }

    // a token outside the sequence: its bytes are the zero fill of the copy, and its scale is not read
    const std::vector<uint64_t> zeros(GROUPS, 0);
    const std::vector<float> notRead{NAN};
    std::printf("\na token outside the sequence (zero bytes), values that are not +0:");
    for (const StageRow& stage : stages) {
        const Result r = stage.run(zeros, notRead, false, gpu);
        long bad = r.different;
        for (const uint4& w : r.bits) { bad += (w.x | w.y | w.z | w.w) != 0u; }
        failures += bad;
        std::printf(" %s %ld;", stage.name.c_str(), bad);
    }
    std::printf("\n");

    // the NaN codes 0x7F and 0xFF, with the scale 1
    const std::vector<uint64_t> nans(GROUPS, 0xFF7FFF7FFF7FFF7Full);
    std::printf("the codes 0x7F and 0xFF (NaN in e4m3) with the scale 1:");
    for (const StageRow& stage : stages) {
        const Result r = stage.run(nans, {1.f}, true, gpu);
        failures += r.different;
        const uint32_t w = r.bits[0].x;
        std::printf(" %s %g %g;", stage.name.c_str(), stage.f16 ? f16Value(w & 0xFFFFu) : fk::fp8kv_detail::bf16Value(w), stage.f16 ? f16Value(w >> 16) : fk::fp8kv_detail::bf16Value(w >> 16));
    }
    std::printf("\n\n%s\n", failures == 0 ? (gpu ? "PASS: the device gives the bits of the host path everywhere" : "host path only: nothing compared with a device") : "FAIL: see the columns above");
    return failures == 0 ? 0 : 1;
}
