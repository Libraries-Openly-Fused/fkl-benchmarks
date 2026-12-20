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

// vf_max_speedup: the maximum speedup of vertical fusion on one GPU, measured in one program: N kernels of one operation each, launched one
// after another, against one kernel with the same N operations fused (the GPU-size figure, Section VI-H). FKL against itself; one source for
// the cu and hip builds.
//
// Data (vfmax_common.h): two float buffers of 3840 x 2160 x 8 = 66,355,200 values (265 MB each, fk::Tensor<float>), so that a kernel with one
// operation is limited by the memory bandwidth. Input value of element i (flat index): 1 + (i mod 4093) / 4096.
// The chain (the 2025 program's, opencv-cuda/verticalfusion/vertical_fusion_kernel_instances/mul_add): Mul by v, Add by v, in turn, v = 0.9999
// (VALUE), passed to every kernel as a parameter (the compiler cannot fold it). The 2025 value 0.54 is not used: its chain reaches its fixed
// point in float after 23 to 27 pairs, so that the outputs of every N >= 102 would be the same and the checks could not see N. With 0.9999 the
// values grow from [1, 2) towards 9999 (about 2 at N = 2, about 5,300 at N = 15,002): finite and normal at every N, different at every N.
// Sides, for NUM_OPS operations (NUM_OPS even), on one stream:
//   unfused  NUM_OPS executeOperations calls, each one kernel with ONE operation (read, Mul or Add, write), thread fusion off; they ping-pong
//            between the two buffers: call k reads one buffer and writes the other (8 B per element and operation); the result is in the first
//            buffer. Every operation is built in its call.
//   fused    vfmax::fused<NUM_OPS> (vfmax_fused.h): one executeOperations that reads the first buffer, applies the NUM_OPS operations
//            (fk::StaticLoop of the pair Mul, Add, nested as in the 2025 program) and writes the second; thread fusion off.
// Another unfused variant (for example one library call per operation of another library) is one more entry in `sides` (launch(), below):
// its name, its calls per repetition, its calls and the buffer that holds its result; it is checked against the rounded reference.
// Points: the numbers of operations of the build (FKLB_VFMAX_POINTS in fkl-self/vfmax/CMakeLists.txt, each 2 + 100 (k - 1)); the fused side of
// each point is compiled in a generated translation unit of its own.
// Checks, at every point before its timing, on the whole buffer (the input is uploaded again before each side's checked repetition, and the
// buffer the side writes first is filled with NaN):
//   unfused against a host reference that rounds every multiplication and every addition (host code built with -ffp-contract=off), bitwise;
//   fused against a host reference with one fmaf per pair, bitwise;
//   each mismatch is counted, and the first one is reported (index, value, expected);
//   fused against unfused: the number of different values and the maximum absolute difference (data, not a check).
// Timing, per point and side, the same for every side: a GPU event recorded on the stream before the first call of a repetition and one after
// its last call, then a synchronisation of the second event (for the unfused side the events enclose all NUM_OPS launches, for the fused side
// its one launch). One warm-up repetition, then VFMAX_REPS (5) timed repetitions; per point and side the median, mean, min, max and the spread
// (max - min) / median, and every repetition (the repetitions CSV). The speedup at each N: median unfused / median fused, and its range
// min unfused / max fused to max unfused / min fused. The sides of a point run one after the other, fused first (VFMAX_UNFUSED_FIRST=1: the
// unfused side first). gbps_median: the bytes the side's kernels read and write (8 B per element and call) per median time. The graphics and
// memory clocks of an AMD GPU (common/hip_wallclock.h, -1 elsewhere) are read before and after the timed repetitions of each side.
// Environment (checked: common/env_args.h): VFMAX_TIME (1: check and time both sides; 0: the checks only, nothing is timed; 2: the checks, then
// only the unfused side is timed), VFMAX_REPS (5; 1 to 100), VFMAX_UNFUSED_FIRST (0 or 1), VFMAX_ONLY_OPS (0: every point of the build;
// otherwise only that number of operations).
// CSVs in the working directory (<arch>: GPU_AMD or GPU_NVIDIA): vf_max_speedup_checks_<arch>.csv, vf_max_speedup_<arch>.csv (a row per point
// and side), vf_max_speedup_speedup_<arch>.csv (a row per point, when both sides are timed) and vf_max_speedup_reps_<arch>.csv (a row per
// timed repetition).
#include <common/csv_writer.h>
#include <common/env_args.h>
#include <common/hip_wallclock.h>
#include <common/main.h>
#include <common/status_check.h>

#include "vfmax_points.h"   // generated by fkl-self/vfmax/CMakeLists.txt: vfmax::POINTS and the declarations of their fused sides

#include <fused_kernel/fused_kernel.h>
#include <fused_kernel/algorithms/basic_ops/arithmetic.h>
#include <fused_kernel/algorithms/basic_ops/memory_operations.h>
#include <fused_kernel/core/data/ptr_nd.h>
#include <fused_kernel/core/data/ptr_utils.h>
#include <fused_kernel/core/execution_model/executors.h>

#if defined(FK_HIP_BACKEND)
#include <hip/hip_runtime.h>
#else
#include <cuda_runtime.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <iostream>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace vfmax {

#if defined(FK_HIP_BACKEND)
constexpr const char* ARCH_NAME = "GPU_AMD";
#else
constexpr const char* ARCH_NAME = "GPU_NVIDIA";
#endif
constexpr float VALUE = 0.9999f;
constexpr size_t INPUT_PERIOD = 4093;
constexpr float INPUT_STEP = 1.0f / 4096.0f;
constexpr int WARMUP_REPS = 1;

inline float inputValue(const size_t i) {
    return 1.0f + static_cast<float>(i % INPUT_PERIOD) * INPUT_STEP;
}

// The host references (host code built with -ffp-contract=off): every multiplication and addition rounded, as the unfused kernels compute
// them, and one fmaf per pair, as the fused kernel computes them
inline float referenceRounded(float x, const float v, const size_t numOps) {
    for (size_t op = 0; op < numOps; op += OPS_PER_ITER) {
        const float product = x * v;
        x = product + v;
    }
    return x;
}
inline float referenceFma(float x, const float v, const size_t numOps) {
    for (size_t op = 0; op < numOps; op += OPS_PER_ITER) {
        x = std::fmaf(x, v, v);
    }
    return x;
}

// The GPU time of one repetition of a side: an event recorded on the stream before the first call and one after the last call (timing
// infrastructure: it calls the HIP or CUDA event API and no FKL function)
class EventTimer {
public:
#if defined(FK_HIP_BACKEND)
    explicit EventTimer(const hipStream_t stream) : m_stream(stream) {
        FKLB_HIP_CHECK(hipEventCreate(&m_start));
        FKLB_HIP_CHECK(hipEventCreate(&m_stop));
    }
    ~EventTimer() {
        (void)hipEventDestroy(m_start);
        (void)hipEventDestroy(m_stop);
    }
    void start() { FKLB_HIP_CHECK(hipEventRecord(m_start, m_stream)); }
    double stopMs() {
        FKLB_HIP_CHECK(hipEventRecord(m_stop, m_stream));
        FKLB_HIP_CHECK(hipEventSynchronize(m_stop));
        float ms = 0;
        FKLB_HIP_CHECK(hipEventElapsedTime(&ms, m_start, m_stop));
        return ms;
    }
#else
    explicit EventTimer(const cudaStream_t stream) : m_stream(stream) {
        FKLB_CUDA_CHECK(cudaEventCreate(&m_start));
        FKLB_CUDA_CHECK(cudaEventCreate(&m_stop));
    }
    ~EventTimer() {
        (void)cudaEventDestroy(m_start);
        (void)cudaEventDestroy(m_stop);
    }
    void start() { FKLB_CUDA_CHECK(cudaEventRecord(m_start, m_stream)); }
    double stopMs() {
        FKLB_CUDA_CHECK(cudaEventRecord(m_stop, m_stream));
        FKLB_CUDA_CHECK(cudaEventSynchronize(m_stop));
        float ms = 0;
        FKLB_CUDA_CHECK(cudaEventElapsedTime(&ms, m_start, m_stop));
        return ms;
    }
#endif
    EventTimer(const EventTimer&) = delete;
    EventTimer& operator=(const EventTimer&) = delete;

private:
#if defined(FK_HIP_BACKEND)
    hipStream_t m_stream;
    hipEvent_t m_start{}, m_stop{};
#else
    cudaStream_t m_stream;
    cudaEvent_t m_start{}, m_stop{};
#endif
};

struct Settings {
    int time{1};            // 1: both sides; 0: no timing; 2: the unfused side only
    int reps{5};
    bool unfusedFirst{false};
    size_t onlyOps{0};      // 0: every point
};

// One side of a point: its calls, and the buffer that holds its result. fusedChain: checked against the fmaf reference (otherwise the rounded one)
struct Side {
    std::string name;
    size_t callsPerRep;
    bool fusedChain;
    std::function<void()> run;
    fk::Tensor<float>* result;
};

struct SideTimes {
    double median{0}, mean{0}, min{0}, max{0};
    double sclkTimedStart{-1}, sclkEnd{-1}, mclkTimedStart{-1}, mclkEnd{-1};
    std::vector<double> times;   // the timed repetitions in the order they ran, ms
};

struct Outputs {
    fklb::CsvWriter* checks;
    fklb::CsvWriter* timing;
    fklb::CsvWriter* speedup;
    fklb::CsvWriter* reps;
    bool allPass{true};
};

template <typename Run>
SideTimes timeSide(EventTimer& timer, const Run& run, const Settings& settings) {
    SideTimes s;
    const auto once = [&] {
        timer.start();
        run();
        return timer.stopMs();
    };
    for (int i = 0; i < WARMUP_REPS; ++i) {
        (void)once();
    }
    s.sclkTimedStart = fklb::amdGpuClockMHz();
    s.mclkTimedStart = fklb::amdGpuMemClockMHz();
    s.times.resize(static_cast<size_t>(settings.reps));
    for (double& t : s.times) {
        t = once();
    }
    s.sclkEnd = fklb::amdGpuClockMHz();
    s.mclkEnd = fklb::amdGpuMemClockMHz();
    double sum = 0;
    for (const double t : s.times) {
        sum += t;
    }
    s.mean = sum / static_cast<double>(s.times.size());
    std::vector<double> sorted = s.times;
    std::sort(sorted.begin(), sorted.end());
    s.min = sorted.front();
    s.max = sorted.back();
    s.median = sorted.size() % 2 ? sorted[sorted.size() / 2] : 0.5 * (sorted[sorted.size() / 2 - 1] + sorted[sorted.size() / 2]);
    return s;
}

inline uint32_t bitsOf(const float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

// Writes the input into `buffer` (host side, then upload)
inline void uploadInput(fk::Tensor<float>& buffer, fk::Stream_<fk::defaultParArch>& stream) {
    for (unsigned int z = 0; z < PLANES; ++z) {
        for (unsigned int y = 0; y < HEIGHT; ++y) {
            for (unsigned int x = 0; x < WIDTH; ++x) {
                buffer.at(x, y, z) = inputValue((static_cast<size_t>(z) * HEIGHT + y) * WIDTH + x);
            }
        }
    }
    buffer.upload(stream);
}

template <size_t NUM_OPS>
void runPoint(fk::Stream_<fk::defaultParArch>& stream, EventTimer& timer, fk::Tensor<float>& buffer0, fk::Tensor<float>& buffer1,
              const float value, const Settings& settings, Outputs& out) {
    static_assert(NUM_OPS % 2 == 0, "the unfused side leaves its result in buffer0 only for an even number of calls");
    std::cout << "NUM_OPS " << NUM_OPS << std::endl;
    std::vector<Side> sides;
    sides.push_back({"fused", 1, true, [&] { fused<NUM_OPS>(stream, buffer0, buffer1, value); }, &buffer1});
    sides.push_back({"unfused", NUM_OPS, false,
                     [&] {
                         for (size_t op = 0; op < NUM_OPS; op += OPS_PER_ITER) {
                             fk::executeOperations<fk::TransformDPP<fk::defaultParArch, fk::TF::DISABLED>>(stream,
                                 fk::PerThreadRead<fk::ND::_3D, float>::build(buffer0.ptr()), fk::Mul<float>::build(value),
                                 fk::PerThreadWrite<fk::ND::_3D, float>::build(buffer1.ptr()));
                             fk::executeOperations<fk::TransformDPP<fk::defaultParArch, fk::TF::DISABLED>>(stream,
                                 fk::PerThreadRead<fk::ND::_3D, float>::build(buffer1.ptr()), fk::Add<float>::build(value),
                                 fk::PerThreadWrite<fk::ND::_3D, float>::build(buffer0.ptr()));
                         }
                     },
                     &buffer0});

    // ---- Checks: the references of the INPUT_PERIOD distinct inputs
    std::vector<float> rounded(INPUT_PERIOD), withFma(INPUT_PERIOD);
    for (size_t k = 0; k < INPUT_PERIOD; ++k) {
        rounded[k] = referenceRounded(inputValue(k), value, NUM_OPS);
        withFma[k] = referenceFma(inputValue(k), value, NUM_OPS);
    }
    std::vector<std::vector<float>> results(sides.size());
    constexpr float NOT_WRITTEN = std::numeric_limits<float>::quiet_NaN();
    for (size_t s = 0; s < sides.size(); ++s) {
        const Side& side = sides[s];
        uploadInput(buffer0, stream);
        fk::setTo(NOT_WRITTEN, buffer1, stream);
        side.run();
        fk::Tensor<float>& result = *side.result;
        result.download(stream);
        stream.sync();
        const std::vector<float>& reference = side.fusedChain ? withFma : rounded;
        std::vector<float>& values = results[s];
        values.resize(ELEMENTS);
        size_t mismatches = 0, first = 0;
        float firstValue = 0, firstExpected = 0;
        double maxAbs = 0;
        for (unsigned int z = 0; z < PLANES; ++z) {
            for (unsigned int y = 0; y < HEIGHT; ++y) {
                for (unsigned int x = 0; x < WIDTH; ++x) {
                    const size_t i = (static_cast<size_t>(z) * HEIGHT + y) * WIDTH + x;
                    const float got = result.at(x, y, z);
                    const float expected = reference[i % INPUT_PERIOD];
                    values[i] = got;
                    if (bitsOf(got) != bitsOf(expected)) {
                        if (mismatches == 0) {
                            first = i;
                            firstValue = got;
                            firstExpected = expected;
                        }
                        ++mismatches;
                        const double d = std::fabs(static_cast<double>(got) - static_cast<double>(expected));
                        maxAbs = std::isnan(d) ? std::numeric_limits<double>::quiet_NaN() : (std::isnan(maxAbs) ? maxAbs : std::max(maxAbs, d));
                    }
                }
            }
        }
        const bool pass = mismatches == 0;
        out.allPass &= pass;
        const std::string what = side.name + (side.fusedChain ? " vs host fmaf per pair" : " vs host rounded Mul and Add");
        out.checks->row(NUM_OPS, what, ELEMENTS, mismatches, mismatches ? std::to_string(first) : std::string("-"),
                        mismatches ? std::to_string(firstValue) : std::string("-"), mismatches ? std::to_string(firstExpected) : std::string("-"),
                        maxAbs, pass ? 1 : 0);
        std::cout << "  " << what << ": " << (pass ? "bitwise equal, " : "MISMATCH, ") << mismatches << " of " << ELEMENTS << " differ";
        if (mismatches) {
            std::cout << " (first at " << first << ": " << firstValue << ", expected " << firstExpected << "; max abs " << maxAbs << ")";
        }
        std::cout << std::endl;
    }
    // fused against every other side: data, not a check
    for (size_t s = 1; s < sides.size(); ++s) {
        size_t differ = 0;
        double maxAbs = 0;
        for (size_t i = 0; i < ELEMENTS; ++i) {
            const float f = results[0][i], u = results[s][i];
            if (bitsOf(f) != bitsOf(u)) {
                ++differ;
                const double d = std::fabs(static_cast<double>(f) - static_cast<double>(u));
                maxAbs = std::isnan(d) ? std::numeric_limits<double>::quiet_NaN() : (std::isnan(maxAbs) ? maxAbs : std::max(maxAbs, d));
            }
        }
        const std::string what = sides[0].name + " vs " + sides[s].name;
        out.checks->row(NUM_OPS, what, ELEMENTS, differ, "-", "-", "-", maxAbs, -1);
        std::cout << "  " << what << ": " << differ << " of " << ELEMENTS << " differ, max abs difference " << maxAbs << " (data)" << std::endl;
    }
    out.checks->flush();
    if (settings.time == 0) {
        return;
    }

    // ---- Timing
    std::vector<size_t> order;
    for (size_t s = 0; s < sides.size(); ++s) {
        if (settings.time == 2 && sides[s].fusedChain) {
            continue;
        }
        order.push_back(s);
    }
    if (settings.unfusedFirst) {
        std::stable_partition(order.begin(), order.end(), [&](const size_t s) { return !sides[s].fusedChain; });
    }
    std::vector<SideTimes> times(sides.size());
    for (size_t position = 0; position < order.size(); ++position) {
        const size_t s = order[position];
        const Side& side = sides[s];
        const SideTimes t = timeSide(timer, side.run, settings);
        times[s] = t;
        const double gbps = static_cast<double>(side.callsPerRep) * 2.0 * sizeof(float) * static_cast<double>(ELEMENTS) / (t.median * 1e-3) / 1e9;
        out.timing->row(NUM_OPS, side.name, side.callsPerRep, position + 1, t.times.size(), t.median, t.mean, t.min, t.max,
                        (t.max - t.min) / t.median, gbps, t.sclkTimedStart, t.sclkEnd, t.mclkTimedStart, t.mclkEnd);
        for (size_t i = 0; i < t.times.size(); ++i) {
            out.reps->row(NUM_OPS, side.name, position + 1, i, t.times[i]);
        }
        std::cout << "  " << side.name << ": median " << t.median << " ms (min " << t.min << ", max " << t.max << ", " << t.times.size()
                  << " repetitions), " << gbps << " GB/s" << std::endl;
    }
    if (settings.time == 1) {
        const SideTimes& f = times[0];
        for (size_t s = 1; s < sides.size(); ++s) {
            const SideTimes& u = times[s];
            out.speedup->row(NUM_OPS, sides[s].name, u.median / f.median, u.min / f.max, u.max / f.min, f.median, u.median);
            std::cout << "  speedup over " << sides[s].name << ": " << u.median / f.median << " (" << u.min / f.max << " to " << u.max / f.min
                      << ")" << std::endl;
        }
    }
    out.timing->flush();
    out.speedup->flush();
    out.reps->flush();
}

template <size_t... I>
void runAll(std::index_sequence<I...>, fk::Stream_<fk::defaultParArch>& stream, EventTimer& timer, fk::Tensor<float>& buffer0,
            fk::Tensor<float>& buffer1, const float value, const Settings& settings, Outputs& out) {
    ((settings.onlyOps == 0 || POINTS[I] == settings.onlyOps ? runPoint<POINTS[I]>(stream, timer, buffer0, buffer1, value, settings, out)
                                                             : void()),
     ...);
}

}  // namespace vfmax

int launch() {
    using namespace vfmax;
    Settings settings;
    settings.time = fklb::envInt("VFMAX_TIME", 1, 0, 2);
    settings.reps = fklb::envInt("VFMAX_REPS", 5, 1, 100);
    settings.unfusedFirst = fklb::envInt("VFMAX_UNFUSED_FIRST", 0, 0, 1) == 1;
    settings.onlyOps = static_cast<size_t>(fklb::envInt("VFMAX_ONLY_OPS", 0, 0, 1000000));
    bool known = settings.onlyOps == 0;
    for (const size_t p : POINTS) {
        known |= p == settings.onlyOps;
    }
    if (!known) {
        std::cerr << "VFMAX_ONLY_OPS=" << settings.onlyOps << " is not a point of this build" << std::endl;
        return 2;
    }
    // The value of the chain, a run-time value passed to every kernel as a parameter
    const float value = VALUE;

    fk::Stream_<fk::defaultParArch> stream;
    fk::Tensor<float> buffer0(WIDTH, HEIGHT, PLANES), buffer1(WIDTH, HEIGHT, PLANES);
    EventTimer timer(stream);

    std::string pointsText;
    for (const size_t p : POINTS) {
        pointsText += (pointsText.empty() ? "" : " ") + std::to_string(p);
    }
    const std::string notes =
        "FKL vertical fusion, maximum speedup: two float buffers of 3840x2160x8 (66,355,200 values), input 1 + (i mod 4093) / 4096; the chain "
        "Mul(v), Add(v) in turn, v = 0.9999 (a kernel parameter); unfused = NUM_OPS executeOperations calls of one operation each (read, op, "
        "write), ping-pong between the buffers, thread fusion off; fused = one executeOperations (read, fk::StaticLoop of the pair nested as in "
        "the 2025 program, write), thread fusion off; one stream; GPU events around all calls of one repetition; " +
        std::to_string(WARMUP_REPS) + " warm-up and " + std::to_string(settings.reps) + " timed repetitions per side; order: " +
        (settings.unfusedFirst ? "unfused first" : "fused first") + "; VFMAX_TIME=" + std::to_string(settings.time) + "; points (NUM_OPS): " +
        pointsText + (settings.onlyOps ? "; only NUM_OPS = " + std::to_string(settings.onlyOps) + " (VFMAX_ONLY_OPS)" : std::string()) +
        "; gbps_median = calls x 8 B x 66,355,200 / median time; sclk and mclk: graphics and memory clock of an AMD GPU, MHz, -1 = not readable";
    fklb::CsvWriter checks(std::string("vf_max_speedup_checks_") + ARCH_NAME + ".csv", "vf_max_speedup",
                           {"num_ops", "comparison", "elements", "mismatches", "first_mismatch_index", "first_mismatch_value",
                            "first_mismatch_expected", "max_abs_diff", "pass"},
                           notes + "; bitwise comparisons of the whole buffer; pass -1 = data, not a check");
    fklb::CsvWriter timing(std::string("vf_max_speedup_") + ARCH_NAME + ".csv", "vf_max_speedup",
                           {"num_ops", "side", "calls_per_rep", "position", "reps", "median_ms", "mean_ms", "min_ms", "max_ms", "spread",
                            "gbps_median", "sclk_timed_start_mhz", "sclk_end_mhz", "mclk_timed_start_mhz", "mclk_end_mhz"},
                           notes + "; spread = (max - min) / median");
    fklb::CsvWriter speedup(std::string("vf_max_speedup_speedup_") + ARCH_NAME + ".csv", "vf_max_speedup",
                            {"num_ops", "against", "speedup_median", "speedup_low", "speedup_high", "fused_median_ms", "unfused_median_ms"},
                            notes + "; speedup_median = median unfused / median fused; low = min unfused / max fused; high = max unfused / min fused");
    fklb::CsvWriter repetitions(std::string("vf_max_speedup_reps_") + ARCH_NAME + ".csv", "vf_max_speedup",
                                {"num_ops", "side", "position", "rep", "ms"}, notes + "; a row per timed repetition, in the order they ran");
    Outputs out{&checks, &timing, &speedup, &repetitions, true};
    runAll(std::make_index_sequence<sizeof(POINTS) / sizeof(POINTS[0])>{}, stream, timer, buffer0, buffer1, value, settings, out);
    std::cout << (out.allPass ? "all checks passed" : "CHECK FAILED") << std::endl;
    return out.allPass ? 0 : -1;
}
