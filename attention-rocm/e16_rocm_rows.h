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

// E16 on AMD GPUs: what the files with the rows share (e16_rocm_fkl.hip, e16_rocm_ck.hip, e16_rocm_pytorch.hip, e16_rocm_triton.hip, e16_rocm_migraphx.hip) and what e16_attention_rocm.hip reads.
// A row is one way to compute the attention of a configuration: prepare() builds the argument set of one call and launch() starts it, the call of the library written out. timeCall is the one of
// attention-libraries/e16_library_common.h with the HIP runtime: blocks of back-to-back calls between two events, then single calls, or the GPU time (common/gpu_time.h). Another warm-up: the clock of
// this GPU follows its power, and it needs more than a second of the same work until it stays. So every row runs for at least E16_WARMUP_MS (2000) of GPU time and until the times of two windows of
// 0.25 s differ by at most 2 percent, at most 10 s: the rule of fklb::warmUpPair (common/hip_timing.h), for all rows the same.
#pragma once

#include <common/gpu_time.h>
#include <common/hip_timing.h>
#include <common/status_check.h>

#include <hip/hip_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <string>
#include <vector>

namespace e16 {

struct Point {
    int d, seq, bh;
    bool causal;
};

// The inputs of a row, and with them the fp32 attention that its output is compared with
enum class Inputs { BF16, FP16, FP8, INT8_KV, FP8_KV, COUNT };

// The device buffers of a configuration. n = BH x S x D values
struct Buffers {
    Point pt;
    hipStream_t stream;
    const uint16_t *q, *k, *v;           // bf16, n each
    const uint16_t *qf16, *kf16, *vf16;  // the same values in fp16
    const uint8_t *q8, *k8, *v8;         // e4m3, one scale for each of the three
    float scales[3];
    const float* deviceScales;           // the same three on the device
    const uint8_t* kv8[2][2];            // K and V in one byte with one scale per token: [0 = int8, 1 = e4m3][0 = K, 1 = V]
    const float* kv8Scales[2][2];
    uint16_t* converted[2];              // room for K and V in bf16, for the separate conversions
    uint16_t* o;                         // the output, bf16 or fp16, n
    float a, b;                          // the affine step: o * a + b
    size_t n() const { return static_cast<size_t>(pt.bh) * pt.seq * pt.d; }
};

struct Timing {
    double median{0}, min{0}, max{0};    // per call, from blocks of back-to-back calls
    double single{0};                    // median of single calls, each synchronised; not in a start for the GPU time
    int reps{0};                         // calls per block
    long long tStartMs{0}, tEndMs{0};    // wall clock (ms since the epoch) at the start of the first block and at the end of the last one
    double prepUs{0};                    // host time to build the argument set of a call
    double warmUpMs{0};                  // GPU time of the warm-up
    bool steady{false};                  // false: the warm-up ended at its limit
    std::vector<double> intervals;       // ms of every block; in a start for the GPU time the GPU time of the block, or nothing if the row has none
    std::vector<double> starts;          // ms, CPU time of every block to start all its calls; empty in a start for the GPU time
    int operations{-1};                  // GPU operations per call, counted in a start for the GPU time
    std::string note;
};

struct Row {
    std::string name;
    Inputs inputs;
    std::string schedule;                // which kernels, for the column schedule
    std::function<void()> once;
    std::function<Timing()> timed;
    bool affine{false}, fp16{false};     // fp16: the output is fp16
    float factor{1.f};                   // the output times this is the result (a kernel for e4m3 inputs that knows no scale of V)
    std::string refused;                 // not empty: the row does not run, and why
};

struct Settings {
    int iters;
    double blockMs, warmupMs;
};
const Settings& settings();
bool wanted(const std::string& row);   // E16_VARIANTS: the beginnings of the names of the rows to run, or a whole name with "$" at its end; all if it is empty

inline double medianOf(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    return values.empty() ? 0.0 : values[values.size() / 2];
}

template <typename Prepare, typename Launch>
Timing timeCall(hipStream_t stream, const Prepare& prepare, const Launch& launch) {
    using Clock = std::chrono::steady_clock;
    constexpr int MAX_REPS = 200;
    constexpr double WINDOW_MS = 250.0, TOLERANCE = 0.02, AT_MOST_MS = 10000.0;
    const int iters = settings().iters;
    const double blockMs = settings().blockMs, warmupMs = settings().warmupMs;
    hipEvent_t a, b;
    FKLB_HIP_CHECK(hipEventCreate(&a));
    FKLB_HIP_CHECK(hipEventCreate(&b));
    std::vector<decltype(prepare())> sets(MAX_REPS, prepare());
    double prepNs = 0.0;
    long prepCalls = 0;
    double startMs = 0.0;   // of the last block: CPU time to start its calls
    const auto elapsed = [&](const int calls) {
        const auto h0 = Clock::now();
        std::atomic_signal_fence(std::memory_order_seq_cst);
        for (int i = 0; i < calls; ++i) { sets[i] = prepare(); }
        fklb::preparedBarrier(sets);
        std::atomic_signal_fence(std::memory_order_seq_cst);
        prepNs += std::chrono::duration<double, std::nano>(Clock::now() - h0).count();
        prepCalls += calls;
        FKLB_HIP_CHECK(hipEventRecord(a, stream));
        const auto c0 = Clock::now();
        for (int i = 0; i < calls; ++i) { launch(sets[i]); }
        startMs = std::chrono::duration<double, std::milli>(Clock::now() - c0).count();
        FKLB_HIP_CHECK(hipEventRecord(b, stream));
        FKLB_HIP_CHECK(hipEventSynchronize(b));
        float f = 0.f;
        FKLB_HIP_CHECK(hipEventElapsedTime(&f, a, b));
        return static_cast<double>(f);
    };
    const bool gpuTime = fklb::gpuTime.used();
    Timing t;
    std::vector<double> blocks, singles;
    std::string failed;
    for (int attempt = 1;; ++attempt) {   // a second attempt only in a start for the GPU time, see fklb::GpuTime::off
        if (gpuTime) {
            FKLB_HIP_CHECK(hipStreamSynchronize(stream));   // the tracing starts with an idle GPU
            fklb::gpuTime.on();
        }
        const auto repsFor = [&](const double ms) { return std::max(1, std::min(MAX_REPS, static_cast<int>(std::ceil(blockMs / std::max(ms, 1e-3))))); };
        elapsed(1);
        t.reps = repsFor(elapsed(1));
        double inWindow = 0.0, previous = 0.0;
        int calls = 0;
        t.warmUpMs = 0.0;
        t.steady = false;
        while (t.warmUpMs < AT_MOST_MS && !(t.steady && t.warmUpMs >= warmupMs)) {
            inWindow += elapsed(t.reps);
            calls += t.reps;
            if (inWindow < WINDOW_MS) { continue; }
            const double mean = inWindow / calls;
            t.steady = previous > 0 && std::abs(mean - previous) <= TOLERANCE * previous;
            t.warmUpMs += inWindow;
            t.reps = repsFor(mean);
            previous = mean;
            inWindow = 0.0;
            calls = 0;
        }
        prepNs = 0.0;   // the preparation is reported for the measured blocks and single calls
        prepCalls = 0;
        t.intervals.clear();
        t.starts.clear();
        t.tStartMs = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch()).count();
        for (int i = 0; i < iters; ++i) {
            if (gpuTime) { fklb::gpuTime.block(); }
            t.intervals.push_back(elapsed(t.reps));
            t.starts.push_back(startMs);
        }
        t.tEndMs = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch()).count();
        if (!gpuTime || fklb::gpuTime.off(t.reps, attempt, t.intervals, failed, t.note)) { break; }
    }
    if (gpuTime) {
        t.operations = fklb::gpuTime.operations();
        t.starts.clear();
    } else {
        for (int i = 0; i < iters; ++i) { singles.push_back(elapsed(1)); }
    }
    FKLB_HIP_CHECK(hipGetLastError());
    FKLB_HIP_CHECK(hipEventDestroy(a));
    FKLB_HIP_CHECK(hipEventDestroy(b));
    t.prepUs = prepNs / static_cast<double>(prepCalls) / 1000.0;
    t.single = medianOf(singles);
    for (const double interval : t.intervals) { blocks.push_back(interval / t.reps); }
    if (!blocks.empty()) {
        t.median = medianOf(blocks);
        t.min = *std::min_element(blocks.begin(), blocks.end());
        t.max = *std::max_element(blocks.begin(), blocks.end());
    }
    return t;
}

template <typename Prepare, typename Launch>
Row makeRow(hipStream_t stream, std::string name, const Inputs inputs, std::string schedule, const Prepare& prepare, const Launch& launch) {
    Row r;
    r.name = std::move(name);
    r.inputs = inputs;
    r.schedule = std::move(schedule);
    r.once = [=] { launch(prepare()); };
    r.timed = [=] { return timeCall(stream, prepare, launch); };
    return r;
}

// The plan of a row that is not the library's own choice: one line "row d seq causal plan" per configuration in the file E16_PLAN_CHOICES, made in a pass of its own before the timed starts
// (attention-rocm/choose_plans.py). Empty if there is none. In that pass (E16_PLANS=all) every plan is a row of its own, <row>@<plan>.
std::string chosenPlan(const std::string& row, const Point& pt);
bool allPlans();
std::string kernelDir();   // E16_KERNEL_DIR: the kernels that Triton, aiter and MIGraphX compiled before (attention-rocm/README.md)

void addFklRows(const Buffers& x, std::vector<Row>& rows);
void addCkRows(const Buffers& x, std::vector<Row>& rows);
void addPytorchRows(const Buffers& x, std::vector<Row>& rows);
void addTritonRows(const Buffers& x, std::vector<Row>& rows);
void addMigraphxRows(const Buffers& x, std::vector<Row>& rows);

}  // namespace e16
