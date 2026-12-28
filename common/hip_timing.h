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

// HIP event timing of launches: common/cuda_timing.h with the HIP runtime API, the same functions, intervals and constants, so that a HIP program
// measures what its CUDA twin measures. A failed HIP call throws (common/status_check.h). See common/cuda_timing.h for the description:
//   fklb::timeIt(stream, launch, timing): one warm-up launch, then ITERATIONS launches, each between two events recorded on `stream` and
//     synchronised; mean and min in ms (E4's interval).
//   fklb::timePreparedLaunch(stream, prepare, [beforeLaunch,] launch, gpu, host): the GPU interval of the launch alone, and the host time of
//     preparing and releasing its arguments (E1's interval when beforeLaunch enqueues a GPU spin).
//   fklb::timePair(stream, launchA, launchB, msA, msB): two versions timed in turn, for the repetitions of the paper's results
//     (common/repetitions_csv.h): REPETITIONS times one launch of A, then one launch of B, each in timeIt's interval; msA and msB get one value
//     per repetition, in ms, and no value is removed. timePair(streamA, streamB, ...): the same with a stream for each version.
//   fklb::repeatPair(intervalA, intervalB, msA, msB): the same for any interval: intervalA() runs A once and returns its time in ms.
//   fklb::warmUpPair(intervalA, intervalB): the warm-up of the two functions above, for a program that times its repetitions itself.
//   fklb::timingOf(ms): the mean and the smallest of the repetitions.
//   The warm-up is the one of fklb::measureWall (common/hip_wallclock.h), because a GPU that was at rest raises its clock during about a
//     second of work: A and B in turn for at least 2 s, and until the mean time of A and B together over two consecutive windows of 0.25 s differs
//     by at most 2 percent (the warm-up ends after 10 s at the latest). Then A and B once more, untimed, and repetition 0 follows them directly:
//     nothing stands between them, no reading of the GPU's clock either (the first call after a pause is slower). It returns the length of the
//     warm-up, its calls and whether the time was steady.
#pragma once

#include <common/repetitions_csv.h>
#include <common/status_check.h>

#include <hip/hip_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <vector>

namespace fklb {

constexpr int ITERATIONS = 100;

struct Timing {
    double mean = 0, min = 1e30;   // ms
};

template <typename Launch>
void timeIt(hipStream_t stream, const Launch& launch, Timing& t) {
    hipEvent_t start, stop;
    FKLB_HIP_CHECK(hipEventCreate(&start));
    FKLB_HIP_CHECK(hipEventCreate(&stop));
    launch();   // warm-up
    FKLB_HIP_CHECK(hipStreamSynchronize(stream));
    double sum = 0;
    for (int i = 0; i < ITERATIONS; ++i) {
        FKLB_HIP_CHECK(hipEventRecord(start, stream));
        launch();
        FKLB_HIP_CHECK(hipEventRecord(stop, stream));
        FKLB_HIP_CHECK(hipEventSynchronize(stop));
        float ms = 0;
        FKLB_HIP_CHECK(hipEventElapsedTime(&ms, start, stop));
        sum += ms;
        t.min = std::min<double>(t.min, ms);
    }
    t.mean = sum / ITERATIONS;
    FKLB_HIP_CHECK(hipGetLastError());
    FKLB_HIP_CHECK(hipEventDestroy(start));
    FKLB_HIP_CHECK(hipEventDestroy(stop));
}

inline Timing timingOf(const std::vector<double>& ms) {
    Timing t;
    for (const double value : ms) {
        t.mean += value / static_cast<double>(ms.size());
        t.min = std::min(t.min, value);
    }
    return t;
}

struct PairWarmUp {
    double seconds = 0;
    int calls = 0;         // of A and of B, each
    bool steady = false;   // false: the cap was reached before the time stopped changing
};

template <typename IntervalA, typename IntervalB>
PairWarmUp warmUpPair(const IntervalA& intervalA, const IntervalB& intervalB) {
    using Clock = std::chrono::steady_clock;
    constexpr double AT_LEAST = 2.0, AT_MOST = 10.0, WINDOW = 0.25, TOLERANCE = 0.02;   // seconds, and a fraction of the mean
    PairWarmUp warmUp;
    double windowStart = 0, windowSum = 0, previousMean = -1;
    int inWindow = 0;
    const auto begin = Clock::now();
    while (warmUp.seconds < AT_MOST && !(warmUp.steady && warmUp.seconds >= AT_LEAST)) {
        windowSum += intervalA();
        windowSum += intervalB();
        ++inWindow;
        ++warmUp.calls;
        warmUp.seconds = std::chrono::duration<double>(Clock::now() - begin).count();
        if (warmUp.seconds - windowStart >= WINDOW) {
            const double mean = windowSum / inWindow;
            warmUp.steady = previousMean > 0 && std::abs(mean - previousMean) <= TOLERANCE * previousMean;
            previousMean = mean;
            windowStart = warmUp.seconds;
            windowSum = 0;
            inWindow = 0;
        }
    }
    ++warmUp.calls;
    intervalA();
    intervalB();
    return warmUp;
}

template <typename IntervalA, typename IntervalB>
PairWarmUp repeatPair(const IntervalA& intervalA, const IntervalB& intervalB, std::vector<double>& msA, std::vector<double>& msB) {
    msA.assign(REPETITIONS, 0);
    msB.assign(REPETITIONS, 0);
    const PairWarmUp warmUp = warmUpPair(intervalA, intervalB);
    for (int i = 0; i < REPETITIONS; ++i) {
        msA[i] = intervalA();
        msB[i] = intervalB();
    }
    return warmUp;
}

template <typename LaunchA, typename LaunchB>
PairWarmUp timePair(hipStream_t streamA, hipStream_t streamB, const LaunchA& launchA, const LaunchB& launchB, std::vector<double>& msA,
                    std::vector<double>& msB) {
    hipEvent_t start, stop;
    FKLB_HIP_CHECK(hipEventCreate(&start));
    FKLB_HIP_CHECK(hipEventCreate(&stop));
    const auto interval = [&](hipStream_t stream, const auto& launch) {
        FKLB_HIP_CHECK(hipEventRecord(start, stream));
        launch();
        FKLB_HIP_CHECK(hipEventRecord(stop, stream));
        FKLB_HIP_CHECK(hipEventSynchronize(stop));
        float ms = 0;
        FKLB_HIP_CHECK(hipEventElapsedTime(&ms, start, stop));
        return static_cast<double>(ms);
    };
    FKLB_HIP_CHECK(hipStreamSynchronize(streamA));
    FKLB_HIP_CHECK(hipStreamSynchronize(streamB));
    const PairWarmUp warmUp = repeatPair([&] { return interval(streamA, launchA); }, [&] { return interval(streamB, launchB); }, msA, msB);
    FKLB_HIP_CHECK(hipGetLastError());
    FKLB_HIP_CHECK(hipEventDestroy(start));
    FKLB_HIP_CHECK(hipEventDestroy(stop));
    return warmUp;
}

template <typename LaunchA, typename LaunchB>
PairWarmUp timePair(hipStream_t stream, const LaunchA& launchA, const LaunchB& launchB, std::vector<double>& msA, std::vector<double>& msB) {
    return timePair(stream, stream, launchA, launchB, msA, msB);
}

template <typename T>
inline void preparedBarrier(const T& value) {
    asm volatile("" : : "r"(&value) : "memory");
}

template <typename Prepare, typename BeforeLaunch, typename Launch>
void timePreparedLaunch(hipStream_t stream, const Prepare& prepare, const BeforeLaunch& beforeLaunch, const Launch& launch, Timing& gpu,
                        Timing& host) {
    using Clock = std::chrono::steady_clock;
    hipEvent_t start, stop;
    FKLB_HIP_CHECK(hipEventCreate(&start));
    FKLB_HIP_CHECK(hipEventCreate(&stop));
    {  // warm-up
        const auto args = prepare();
        launch(args);
        FKLB_HIP_CHECK(hipStreamSynchronize(stream));
    }
    double gpuSum = 0, hostSum = 0;
    for (int i = 0; i < ITERATIONS; ++i) {
        Clock::time_point h0, h1, h2;
        {
            h0 = Clock::now();
            std::atomic_signal_fence(std::memory_order_seq_cst);
            const auto args = prepare();   // built in place: no copy or move of the arguments
            preparedBarrier(args);
            h1 = Clock::now();
            beforeLaunch();
            FKLB_HIP_CHECK(hipEventRecord(start, stream));
            launch(args);
            FKLB_HIP_CHECK(hipEventRecord(stop, stream));
            FKLB_HIP_CHECK(hipEventSynchronize(stop));
            h2 = Clock::now();
            std::atomic_signal_fence(std::memory_order_seq_cst);
        }  // the arguments are released here, inside host 2
        std::atomic_signal_fence(std::memory_order_seq_cst);
        const auto h3 = Clock::now();
        float ms = 0;
        FKLB_HIP_CHECK(hipEventElapsedTime(&ms, start, stop));
        const double hostMs = std::chrono::duration<double, std::milli>((h1 - h0) + (h3 - h2)).count();
        gpuSum += ms;
        gpu.min = std::min<double>(gpu.min, ms);
        hostSum += hostMs;
        host.min = std::min(host.min, hostMs);
    }
    gpu.mean = gpuSum / ITERATIONS;
    host.mean = hostSum / ITERATIONS;
    FKLB_HIP_CHECK(hipGetLastError());
    FKLB_HIP_CHECK(hipEventDestroy(start));
    FKLB_HIP_CHECK(hipEventDestroy(stop));
}

template <typename Prepare, typename Launch>
void timePreparedLaunch(hipStream_t stream, const Prepare& prepare, const Launch& launch, Timing& gpu, Timing& host) {
    timePreparedLaunch(stream, prepare, [] {}, launch, gpu, host);
}

}  // namespace fklb
