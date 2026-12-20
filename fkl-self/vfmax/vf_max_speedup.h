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
// operation is limited by the memory bandwidth.
// The input and the chain are the 2025 program's (Oscar, 2026-12-20: "no need to change the input numbers"):
//   opencv-cuda/verticalfusion/vertical_fusion_kernel_instances/mul_add/launcher.cu:44   const Parameters one{ {30u}, {0.54f} };
//   mul_add/launcher.cu:55 builds every input GpuMat from that scalar (CV_8UC1, every element 30), :71 converts it to CV_32FC1 with alpha 1.0
//   (types: :308, LAUNCH_TESTS(CV_8UC1, CV_32FC1)), and :73-74 apply cv::cuda::multiply and cv::cuda::add by val_mul = 0.54f in turn;
//   mul_add1/launcher.cu:43, :54, :70, :72-73 (4096 x 2160, one crop) are the same.
// So every input element is 30.0f (INPUT_VALUE) and the chain is Mul by v, Add by v, in turn, v = 0.54f (VALUE), passed to every kernel as a
// parameter (the compiler cannot fold it). In float the chain reaches its fixed point 0.54 / (1 - 0.54), 1.17391324f (bits 0x3f9642ca), after
// 31 pairs (N = 62), with the rounded and with the fmaf chain alike: the outputs of every N >= 102 are that same value (data, printed and in
// the checks CSV); at N = 2 the two references differ (16.7400017 rounded, 16.7399998 with fmaf). The checks stay bitwise at every N; that
// each fused kernel holds its N operations is shown by its instruction count (N / 2 FFMA, cuobjdump -sass of the _cu build), not by its output.
// Sides, for NUM_OPS operations (NUM_OPS even), on one stream each:
//   fused           vfmax::fused<NUM_OPS> (vfmax_fused.h): one executeOperations that reads the first buffer, applies the NUM_OPS operations
//                   (fk::StaticLoop of the pair Mul, Add, nested as in the 2025 program) and writes the second; thread fusion off.
//   unfused         NUM_OPS executeOperations calls, each one kernel with ONE operation (read, Mul or Add, write), thread fusion off; they
//                   ping-pong between the two buffers: call k reads one buffer and writes the other (8 B per element and operation); the result
//                   is in the first buffer. Every operation is built in its call.
//   opencv_unfused  (_cu build with OpenCV only, VFMAX_OPENCV) NUM_OPS OpenCV-CUDA calls, one cv::cuda::multiply and one cv::cuda::add by the
//                   scalar v per pair, in place on one GpuMat of 17280 x 3840 CV_32FC1 (the same 66,355,200 values), in the call form of the
//                   2025 program (mul_add/launcher.cu:73-74). It uses no FKL object: its own GpuMat, its own upload of the same input, its own
//                   cv::cuda::Stream, and its events recorded on that stream.
// Another unfused variant is one more entry in `sides` (runPoint, below): its name, its calls per repetition, its preparation of a checked
// repetition, its calls, the download of its result and its event timer; it is checked against the rounded reference.
// Points: the numbers of operations of the build (FKLB_VFMAX_POINTS in fkl-self/vfmax/CMakeLists.txt, each 2 + 100 (k - 1)); the fused side of
// each point is compiled in a generated translation unit of its own.
// Checks, at every point before its timing, on the whole buffer (the input is uploaded again before each side's checked repetition; an FKL
// side's buffer that it writes first is filled with NaN; the OpenCV side works in place on its uploaded input):
//   unfused and opencv_unfused against a host reference that rounds every multiplication and every addition (host code built with
//   -ffp-contract=off), bitwise;
//   fused against a host reference with one fmaf per pair, bitwise;
//   each mismatch is counted, and the first one is reported (index, value, expected); the reference value is in the checks CSV;
//   fused against every other side: the number of different values and the maximum absolute difference (data, not a check).
// Timing, per point and side, the same for every side: a GPU event recorded on the side's stream before the first call of a repetition and
// one after its last call, then a synchronisation of the second event (for an unfused side the events enclose all NUM_OPS launches, for the
// fused side its one launch). One warm-up repetition, then VFMAX_REPS (5) timed repetitions; per point and side the median, mean, min, max and the spread
// (max - min) / median, and every repetition (the repetitions CSV). The speedup at each N, against each unfused side: its median / the fused
// median, and its range min / max fused to max / min fused. The sides of a point run one after the other, in the order fused, unfused,
// opencv_unfused (VFMAX_UNFUSED_FIRST=1: the unfused sides first, in that order). gbps_median: the bytes the side's kernels read and write
// (8 B per element and call) per median time. The graphics and memory clocks of an AMD GPU (common/hip_wallclock.h, -1 elsewhere) are read
// before and after the timed repetitions of each side.
// Environment (checked: common/env_args.h): VFMAX_TIME (1: check and time every side; 0: the checks only, nothing is timed; 2: the checks,
// then only the unfused sides are timed), VFMAX_REPS (5; 1 to 100), VFMAX_UNFUSED_FIRST (0 or 1), VFMAX_ONLY_OPS (0: every point of the build;
// otherwise only that number of operations).
// CSVs in the working directory (<arch>: GPU_AMD or GPU_NVIDIA): vf_max_speedup_checks_<arch>.csv, vf_max_speedup_<arch>.csv (a row per point
// and side), vf_max_speedup_speedup_<arch>.csv (a row per point and unfused side, when every side is timed) and vf_max_speedup_reps_<arch>.csv
// (a row per timed repetition).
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

#if defined(VFMAX_OPENCV)   // the _cu build, when OpenCV with CUDA is found (fkl-self/vfmax/CMakeLists.txt)
#include <opencv2/core.hpp>
#include <opencv2/core/cuda.hpp>
#include <opencv2/core/cuda_stream_accessor.hpp>
#include <opencv2/cudaarithm.hpp>
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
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
// The 2025 program's numbers (mul_add/launcher.cu:44, see above): v = 0.54f, every input element 30 (30u, converted to float with alpha 1.0)
constexpr float VALUE = 0.54f;
constexpr float INPUT_VALUE = 30.0f;
constexpr int WARMUP_REPS = 1;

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
    int time{1};            // 1: every side; 0: no timing; 2: the unfused sides only
    int reps{5};
    bool unfusedFirst{false};
    size_t onlyOps{0};      // 0: every point
};

// One side of a point. fusedChain: checked against the fmaf reference (otherwise the rounded one). prepare: the start of its checked
// repetition (upload the input; fill the buffer it writes first with NaN). run: one repetition, all its calls. fetch: after the checked
// repetition, download its result (synchronising its stream) into `values`, flat index (z * HEIGHT + y) * WIDTH + x. timer: its events, on its
// own stream.
struct Side {
    std::string name;
    size_t callsPerRep;
    bool fusedChain;
    std::function<void()> prepare;
    std::function<void()> run;
    std::function<void(std::vector<float>&)> fetch;
    EventTimer* timer;
};

#if defined(VFMAX_OPENCV)
// The objects of the OpenCV-CUDA side, created in launch(), none of them an FKL object: its stream, the device matrix it computes on in place
// (17280 x 3840 CV_32FC1, the 66,355,200 values), the host input it uploads, the host matrix it downloads into, the scalar of its calls and
// its event timer on its stream
struct OpenCvSide {
    cv::cuda::Stream& stream;
    cv::cuda::GpuMat& data;
    const cv::Mat& input;
    cv::Mat& result;
    const cv::Scalar value;
    EventTimer& timer;
};
#else
struct OpenCvSide {};
#endif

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

// A float as text with 9 significant digits (enough to tell any two floats apart)
inline std::string text9(const float f) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.9g", static_cast<double>(f));
    return buf;
}

// Writes the input into `buffer` (host side, then upload)
inline void uploadInput(fk::Tensor<float>& buffer, fk::Stream_<fk::defaultParArch>& stream) {
    for (unsigned int z = 0; z < PLANES; ++z) {
        for (unsigned int y = 0; y < HEIGHT; ++y) {
            for (unsigned int x = 0; x < WIDTH; ++x) {
                buffer.at(x, y, z) = INPUT_VALUE;
            }
        }
    }
    buffer.upload(stream);
}

// Downloads `buffer` (synchronising the stream) into `values`, flat index (z * HEIGHT + y) * WIDTH + x
inline void fetchTensor(fk::Tensor<float>& buffer, fk::Stream_<fk::defaultParArch>& stream, std::vector<float>& values) {
    buffer.download(stream);
    stream.sync();
    for (unsigned int z = 0; z < PLANES; ++z) {
        for (unsigned int y = 0; y < HEIGHT; ++y) {
            for (unsigned int x = 0; x < WIDTH; ++x) {
                values[(static_cast<size_t>(z) * HEIGHT + y) * WIDTH + x] = buffer.at(x, y, z);
            }
        }
    }
}

template <size_t NUM_OPS>
void runPoint(fk::Stream_<fk::defaultParArch>& stream, EventTimer& timer, fk::Tensor<float>& buffer0, fk::Tensor<float>& buffer1,
              const float value, OpenCvSide& ocv, const Settings& settings, Outputs& out) {
    static_assert(NUM_OPS % 2 == 0, "the unfused side leaves its result in buffer0 only for an even number of calls");
    std::cout << "NUM_OPS " << NUM_OPS << std::endl;
    constexpr float NOT_WRITTEN = std::numeric_limits<float>::quiet_NaN();
    const auto prepareFkl = [&] {
        uploadInput(buffer0, stream);
        fk::setTo(NOT_WRITTEN, buffer1, stream);
    };
    std::vector<Side> sides;
    sides.push_back({"fused", 1, true, prepareFkl, [&] { fused<NUM_OPS>(stream, buffer0, buffer1, value); },
                     [&](std::vector<float>& values) { fetchTensor(buffer1, stream, values); }, &timer});
    sides.push_back({"unfused", NUM_OPS, false, prepareFkl,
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
                     [&](std::vector<float>& values) { fetchTensor(buffer0, stream, values); }, &timer});
#if defined(VFMAX_OPENCV)
    // The OpenCV-CUDA side: the calls of the 2025 program (opencv-cuda/verticalfusion/vertical_fusion_kernel_instances/mul_add/launcher.cu:73-74),
    // in place on its GpuMat, on its own stream
    sides.push_back({"opencv_unfused", NUM_OPS, false, [&] { ocv.data.upload(ocv.input, ocv.stream); },
                     [&] {
                         for (size_t op = 0; op < NUM_OPS; op += OPS_PER_ITER) {
                             cv::cuda::multiply(ocv.data, ocv.value, ocv.data, 1.0, -1, ocv.stream);
                             cv::cuda::add(ocv.data, ocv.value, ocv.data, cv::noArray(), -1, ocv.stream);
                         }
                     },
                     [&](std::vector<float>& values) {
                         ocv.data.download(ocv.result, ocv.stream);
                         ocv.stream.waitForCompletion();
                         for (int row = 0; row < ocv.result.rows; ++row) {
                             std::memcpy(values.data() + static_cast<size_t>(row) * WIDTH, ocv.result.ptr<float>(row), WIDTH * sizeof(float));
                         }
                     },
                     &ocv.timer});
#else
    (void)ocv;
#endif

    // ---- Checks: every input element is INPUT_VALUE, so each reference is one value
    const float rounded = referenceRounded(INPUT_VALUE, value, NUM_OPS);
    const float withFma = referenceFma(INPUT_VALUE, value, NUM_OPS);
    std::cout << "  references: rounded Mul and Add " << text9(rounded) << " (bits 0x" << std::hex << bitsOf(rounded) << "), fmaf per pair "
              << text9(withFma) << " (bits 0x" << bitsOf(withFma) << std::dec << ")" << std::endl;
    std::vector<std::vector<float>> results(sides.size());
    for (size_t s = 0; s < sides.size(); ++s) {
        const Side& side = sides[s];
        std::vector<float>& values = results[s];
        values.assign(ELEMENTS, NOT_WRITTEN);
        side.prepare();
        side.run();
        side.fetch(values);
        const float expected = side.fusedChain ? withFma : rounded;
        size_t mismatches = 0, first = 0;
        float firstValue = 0;
        double maxAbs = 0;
        for (size_t i = 0; i < ELEMENTS; ++i) {
            const float got = values[i];
            if (bitsOf(got) != bitsOf(expected)) {
                if (mismatches == 0) {
                    first = i;
                    firstValue = got;
                }
                ++mismatches;
                const double d = std::fabs(static_cast<double>(got) - static_cast<double>(expected));
                maxAbs = std::isnan(d) ? std::numeric_limits<double>::quiet_NaN() : (std::isnan(maxAbs) ? maxAbs : std::max(maxAbs, d));
            }
        }
        const bool pass = mismatches == 0;
        out.allPass &= pass;
        const std::string what = side.name + (side.fusedChain ? " vs host fmaf per pair" : " vs host rounded Mul and Add");
        out.checks->row(NUM_OPS, what, ELEMENTS, mismatches, mismatches ? std::to_string(first) : std::string("-"),
                        mismatches ? text9(firstValue) : std::string("-"), mismatches ? text9(expected) : std::string("-"), maxAbs,
                        pass ? 1 : 0, text9(expected));
        std::cout << "  " << what << ": " << (pass ? "bitwise equal, " : "MISMATCH, ") << mismatches << " of " << ELEMENTS << " differ";
        if (mismatches) {
            std::cout << " (first at " << first << ": " << text9(firstValue) << ", expected " << text9(expected) << "; max abs " << maxAbs << ")";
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
        out.checks->row(NUM_OPS, what, ELEMENTS, differ, "-", "-", "-", maxAbs, -1, "-");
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
        const SideTimes t = timeSide(*side.timer, side.run, settings);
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
            fk::Tensor<float>& buffer1, const float value, OpenCvSide& ocv, const Settings& settings, Outputs& out) {
    ((settings.onlyOps == 0 || POINTS[I] == settings.onlyOps ? runPoint<POINTS[I]>(stream, timer, buffer0, buffer1, value, ocv, settings, out)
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
#if defined(VFMAX_OPENCV)
    // The OpenCV-CUDA side's own objects (no FKL object): its stream, its device matrix of HEIGHT * PLANES rows x WIDTH columns (the 2025 program
    // computes in place on one GpuMat), the host input (every element INPUT_VALUE), the host matrix of its result, the scalar of its calls (a
    // cv::Scalar of v, as the 2025 program's val_mul) and its event timer on its stream
    cv::cuda::Stream cvStream;
    cv::cuda::GpuMat cvData(static_cast<int>(HEIGHT * PLANES), static_cast<int>(WIDTH), CV_32FC1);
    const cv::Mat cvInput(static_cast<int>(HEIGHT * PLANES), static_cast<int>(WIDTH), CV_32FC1, cv::Scalar(INPUT_VALUE));
    cv::Mat cvResult(static_cast<int>(HEIGHT * PLANES), static_cast<int>(WIDTH), CV_32FC1);
    EventTimer cvTimer(cv::cuda::StreamAccessor::getStream(cvStream));
    OpenCvSide ocv{cvStream, cvData, cvInput, cvResult, cv::Scalar(value), cvTimer};
    const std::string sidesText = "fused, unfused, opencv_unfused";
#else
    OpenCvSide ocv;
    const std::string sidesText = "fused, unfused (this build has no OpenCV side)";
#endif

    std::string pointsText;
    for (const size_t p : POINTS) {
        pointsText += (pointsText.empty() ? "" : " ") + std::to_string(p);
    }
    const std::string notes =
        "FKL vertical fusion, maximum speedup: two float buffers of 3840x2160x8 (66,355,200 values), every input element 30 and the chain "
        "Mul(v), Add(v) in turn, v = 0.54 (a kernel parameter), the 2025 program's numbers (opencv-cuda/verticalfusion/"
        "vertical_fusion_kernel_instances/mul_add/launcher.cu:44); sides: " + sidesText + "; unfused = NUM_OPS executeOperations calls of one "
        "operation each (read, op, write), ping-pong between the buffers, thread fusion off; fused = one executeOperations (read, fk::StaticLoop "
        "of the pair nested as in the 2025 program, write), thread fusion off; opencv_unfused = NUM_OPS calls, cv::cuda::multiply and "
        "cv::cuda::add by the scalar v in turn, in place on one 17280x3840 CV_32FC1 GpuMat, its own cv::cuda::Stream; GPU events on each side's "
        "stream around all calls of one repetition; " +
        std::to_string(WARMUP_REPS) + " warm-up and " + std::to_string(settings.reps) + " timed repetitions per side; order: " +
        (settings.unfusedFirst ? "unfused sides first" : "fused first") + "; VFMAX_TIME=" + std::to_string(settings.time) + "; points (NUM_OPS): " +
        pointsText + (settings.onlyOps ? "; only NUM_OPS = " + std::to_string(settings.onlyOps) + " (VFMAX_ONLY_OPS)" : std::string()) +
        "; gbps_median = calls x 8 B x 66,355,200 / median time; sclk and mclk: graphics and memory clock of an AMD GPU, MHz, -1 = not readable";
    fklb::CsvWriter checks(std::string("vf_max_speedup_checks_") + ARCH_NAME + ".csv", "vf_max_speedup",
                           {"num_ops", "comparison", "elements", "mismatches", "first_mismatch_index", "first_mismatch_value",
                            "first_mismatch_expected", "max_abs_diff", "pass", "reference_value"},
                           notes + "; bitwise comparisons of the whole buffer; pass -1 = data, not a check; reference_value: the value every "
                                   "element must have (%.9g)");
    fklb::CsvWriter timing(std::string("vf_max_speedup_") + ARCH_NAME + ".csv", "vf_max_speedup",
                           {"num_ops", "side", "calls_per_rep", "position", "reps", "median_ms", "mean_ms", "min_ms", "max_ms", "spread",
                            "gbps_median", "sclk_timed_start_mhz", "sclk_end_mhz", "mclk_timed_start_mhz", "mclk_end_mhz"},
                           notes + "; spread = (max - min) / median");
    fklb::CsvWriter speedup(std::string("vf_max_speedup_speedup_") + ARCH_NAME + ".csv", "vf_max_speedup",
                            {"num_ops", "against", "speedup_median", "speedup_low", "speedup_high", "fused_median_ms", "unfused_median_ms"},
                            notes + "; against: the unfused side; speedup_median = its median / median fused; low = its min / max fused; high = its "
                                    "max / min fused");
    fklb::CsvWriter repetitions(std::string("vf_max_speedup_reps_") + ARCH_NAME + ".csv", "vf_max_speedup",
                                {"num_ops", "side", "position", "rep", "ms"}, notes + "; a row per timed repetition, in the order they ran");
    Outputs out{&checks, &timing, &speedup, &repetitions, true};
    runAll(std::make_index_sequence<sizeof(POINTS) / sizeof(POINTS[0])>{}, stream, timer, buffer0, buffer1, value, ocv, settings, out);
    std::cout << (out.allPass ? "all checks passed" : "CHECK FAILED") << std::endl;
    return out.allPass ? 0 : -1;
}
