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

// E21 cross-library pre-processing on an AMD GPU (HIP, ParArch::GPU_AMD): FKL against AMD's RPP. The AMD side of
// cross-library/e21_cross_library.cu (E21 on NVIDIA): the same frame, crops, positions, sequence, order of the calls, checks and timing, with
// the rows of this GPU. Oscar's order of 2026-12-21 (task E21-RPP, through the coordinator).
//   frame    one 3840 x 2160 8UC3 frame on the GPU: E4's seeded noise (the LCG of E4, E18, E19 and E20, seed 12345; the bytes 31..24,
//            23..16 and 15..8 of every state, row by row), the frame of E19 and E20. The host bytes come from ONE file (E21_FRAME); this
//            program also writes it (E21_WRITE_FRAME) and checks that the file holds exactly the generator's bytes
//   crops    N crops of 280 x 280, N = 10 and 150, at run-time positions: P0 = the first N of E20's table of 150 (crop i, with c = i mod 6,
//            r = (i div 6) mod 5 and k = i div 30, at x = 64 + 600 c + SX[k], y = 64 + 400 r + SY[k], SX = {0, 320, 0, 320, 192},
//            SY = {0, 0, 200, 200, 100}), and P1 = P0 moved by (-7, -5) pixels. The calls alternate P0 and P1, and every call starts
//            from the host integers of its positions: each row builds what it needs from them inside the call. At every N, the FIRST
//            call of every row uses a third set, P2 = P0 moved by (-3, -2), which no check and no timed call uses (as in E21)
//   each crop: bilinear resize to 224 x 224, RGB to BGR, conversion to float, then multiply by 0.3, subtract {1, 4, 3.2} and divide by
//            {3.2, 0.6, 11.8} (E4's constants, per output channel)
//   output   three float planes per crop: one N x 3 x 224 x 224 tensor (planes contiguous)
// The rows (C++17, amdclang++, gfx1200). Each library uploads its own copy of the frame before the timing and owns its stream and its
// buffers; the rpp row uses no FKL object:
//   fkl              E21's fkl row (E4's fkl_fused at these sizes) for ParArch::GPU_AMD: the call builds the N crop views (fk::Ptr2D::crop2D of
//                    FKL's copy of the frame) and every operation (whose constant values exist before the call), and launches ONE kernel:
//                    fk::executeOperations<fk::TransformDPP<GPU_AMD, TF::DISABLED>> of the batched read .then(fk::Resize<INTER_LINEAR>)
//                    (FKL's default sampling, ASYMMETRIC: source position x * scale), then fk::VectorReorder<float3, 2, 1, 0>, fk::Mul,
//                    fk::Sub, fk::Div and fk::TensorSplit into an fk::Tensor
//   fkl_half_pixel   the same with fk::Resize<INTER_LINEAR, IGNORE_AR, NullType, ResizeSampling::HALF_PIXEL> ((x + 0.5) * scale - 0.5)
//   rpp              RPP (the rppt tensor API, HIP back-end) in E4's documented batched form (rpp/benchmark_rpp_preprocessing.h,
//                    rpp_crop_batch_unsplit), with E21's geometry and output: RPP's batched functions take one tensor of images with a real
//                    batch stride and one ROI per image, so the call copies the N crops into one dense N x 280 x 280 x 3 U8 NHWC batch (one
//                    hipMemcpy2DAsync per crop, from the host positions), writes the N ROIs (XYWH, the whole crop: RPP converts them to
//                    LTRB in place, so they are written in every call), then calls rppt_resize_mirror_normalize (BILINEAR, U8 NHWC to F32
//                    NCHW, mirror off, the multiply, subtraction and division folded into mean = sub / 0.3 and std = div / 0.3 of the
//                    swapped channel) and rppt_channel_permute (2, 1, 0) on the batch, into an N x 3 x 224 x 224 F32 NCHW tensor. E4's
//                    call ends with a synchronisation of RPP's stream; here, as for every row of E21, the call only enqueues and the
//                    timing synchronises the device (hipDeviceSynchronize). In every call rppt_resize_mirror_normalize itself clears its
//                    output (hipMemsetAsync) and synchronises its stream (RPP 3.2.0, resize_mirror_normalize.cpp:373-377), so RPP waits
//                    for the copies inside the call. Its sampling is HALF_PIXEL_RPP_EDGE (below). Its pair is fkl_half_pixel
// RPP's sampling (RPP 3.2.0, projects/rpp of ROCm's rocm-libraries at TheRock 10.1): the source position of output pixel x of a crop is
// x * ratio + (ratio - 1) * 0.5 + roi.x, ratio = (roi.z - roi.x + 1) / dst width in float (src/modules/tensor/hip/kernel/
// resize_mirror_normalize.cpp:74-101, resize_mirror_normalize_roi_and_srclocs_hip_compute), which is the HALF_PIXEL position
// (x + 0.5) * ratio - 0.5; the weights come from it (rpp_hip_interpolation.hpp:426-453), but BOTH neighbours are clamped to
// roi.x .. roi.z - 1 and roi.y .. roi.w - 1 (rpp_hip_roi_range_check, rpp_hip_interpolation.hpp:32-36, called by
// rpp_hip_interpolate3_bilinear_load_pkd3, :233-266), where roi.z is the last column of the crop: RPP never reads the last column and the last
// row of a crop. The reference of the rpp row is that convention in double (HALF_PIXEL_RPP_EDGE, as in rpp/e20_reductions.h); its pair,
// fkl_half_pixel, differs from it in the last column and the last row of every resized crop.
// RPP's parameter arrays are pinned host memory that its kernels read in place (RPP 3.2.0), set once for each N (they depend only on N and
// the sizes); RPP's ROI array has 256 * ceil(N / 256) entries, because the ROI conversion of rppt_resize_mirror_normalize rewrites that many
// (RPP 3.2.0, no bounds check; see E4); after the checks and after the timing the program checks that RPP did not change the other arrays.
//
// The checks (e21_rpp_checks.csv), for every N and for P0 and P1, before the timing of that N: every row's output buffer is filled with 0xFF
// bytes (a NaN), the row is called once, its output is read back and compared with the scalar double-precision host reference of its own
// sampling (fklb::resizeBilinear of common/resize_reference.h, or RPP's convention above, and the chain in double, E4's reference):
// max |output - reference| <= TOLERANCE (1e-4, E4's) passes. Every row is checked; one that fails stops the program before any timing
// (exit 1). The largest difference from the reference of the other sampling is written too (informational).
// The pairs (e21_rpp_pairs.csv), in the same pass: rpp against fkl_half_pixel, the largest |difference| over the whole tensor and without
// the last column and the last row of every plane, whether the two are bitwise equal, and the number of elements above 1e-4 (informational).
// The check pass (E21_DUMP_DIR=<folder>): the checks, then every row's output for N, P0 and P1 written to <folder>/<row>_N<N>_P<p>.f32
// (float32, little endian, N x 3 x 224 x 224) with its sha256 in e21_rpp_dump.csv; nothing is timed.
// The timing (e21_rpp_timing.csv, every call in e21_rpp_calls.csv and, as the repetitions of the paper's results, in e21_rpp_repetitions.csv), for
// every N after its checks, the rows in the order fkl, fkl_half_pixel, rpp:
//   warm-up      untimed calls of the row itself, alternating P0 and P1, each followed by hipDeviceSynchronize, for at least 2 s and until
//                their time is steady (fklb::warmUpPair of common/hip_timing.h); the last one is on P1, and the first timed call follows it
//                directly
//   whole_call   TIMED_CALLS (20, fklb::REPETITIONS: the paper's results are the mean of 100, five starts of the program) calls alternating P0
//                and P1 (P0 first): the host steady clock around ONE call plus hipDeviceSynchronize;
//                the mean, the minimum and the maximum. Every timed call is inside a ROCTx range "call:<row>:<N>:P<p>" that is pushed
//                BEFORE the clock starts and popped AFTER it stops (for the rocprofv3 runs: scripts/e21_rocprof_calls.py). The graphics
//                and memory clocks are read before the warm-up and after the timed calls, outside every timed interval
// intermediate_bytes: 0 for the FKL rows; for rpp, its dense crop batch and its resized batch (both written in every call).
//   E21_FRAME=<file>           the frame (required unless E21_WRITE_FRAME); E21_FRAME_SHA256: the sha256 it must have (optional)
//   E21_WRITE_FRAME=<file>     write the frame to <file> (a new file) and print its sha256; nothing else
//   E21_CROPS=10,150           only these N (default both, in that order); E21_ONLY=a,b: only these rows
//   E21_DUMP_DIR=<folder>      the check pass (above); E21_NO_TIMING=1: the checks only
#include <common/main.h>
#include <common/csv_writer.h>
#include <common/hip_timing.h>
#include <common/hip_wallclock.h>
#include <common/nan_safe.h>
#include <common/resize_reference.h>
#include <common/sha256.h>
#include <common/status_check.h>

#include <fused_kernel/fused_kernel.h>
#include <fused_kernel/algorithms/basic_ops/arithmetic.h>
#include <fused_kernel/algorithms/basic_ops/vector_ops.h>
#include <fused_kernel/algorithms/image_processing/resize.h>
#include <fused_kernel/core/data/ptr_nd.h>
#include <fused_kernel/core/data/rect.h>
#include <fused_kernel/core/execution_model/executors.h>

#include <hip/hip_runtime.h>
#include <rocprofiler-sdk-roctx/roctx.h>
#include <rpp.h>
#include <rppdefs.h>
#include <rpp_version.h>

#include <dlfcn.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <vector>

namespace {
constexpr int SRC_W = 3840, SRC_H = 2160;
constexpr int CROP = 280;                       // the crops are CROP x CROP
constexpr int OUT = 224;                        // resized to OUT x OUT
constexpr int OUT_PIXELS = OUT * OUT;           // 50,176 per plane
constexpr int MAX_CROPS = 150;
constexpr int SHIFT_X = -7, SHIFT_Y = -5;       // P1 = P0 moved by (SHIFT_X, SHIFT_Y)
constexpr int FIRST_X = -3, FIRST_Y = -2;       // P2 = P0 moved by (FIRST_X, FIRST_Y): the first call of every row at every N, nothing else
constexpr float ALPHA = 0.3f;
constexpr float SUBV[3] = {1.f, 4.f, 3.2f};
constexpr float DIVV[3] = {3.2f, 0.6f, 11.8f};
constexpr double TOLERANCE = 1e-4;
constexpr int TIMED_CALLS = fklb::REPETITIONS;
static_assert(TIMED_CALLS % 2 == 0, "as many calls on P0 as on P1");
const std::vector<int> CROP_COUNTS = {10, 150};
const std::vector<std::string> ROWS = {"fkl", "fkl_half_pixel", "rpp"};
static_assert(OUT % 8 == 0, "RPP's resize and permute write 8 pixels per thread and check only the first against the width");

// The top-left corner of a crop in the frame
struct Pos {
    int x, y;
};

// P0: E20's table of 150 crops; P1: P0 moved by (SHIFT_X, SHIFT_Y); P2: P0 moved by (FIRST_X, FIRST_Y). Every crop of the three lies inside
// the frame, or the program stops here
std::array<std::vector<Pos>, 3> positionSets() {
    constexpr int SX[5] = {0, 320, 0, 320, 192}, SY[5] = {0, 0, 200, 200, 100};
    std::array<std::vector<Pos>, 3> p;
    for (int i = 0; i < MAX_CROPS; ++i) {
        const int c = i % 6, r = (i / 6) % 5, k = i / 30;
        p[0].push_back({64 + 600 * c + SX[k], 64 + 400 * r + SY[k]});
        p[1].push_back({p[0].back().x + SHIFT_X, p[0].back().y + SHIFT_Y});
        p[2].push_back({p[0].back().x + FIRST_X, p[0].back().y + FIRST_Y});
    }
    for (int s = 0; s < 3; ++s) {
        for (int i = 0; i < MAX_CROPS; ++i) {
            const Pos q = p[s][i];
            if (q.x < 0 || q.y < 0 || q.x + CROP > SRC_W || q.y + CROP > SRC_H) {
                throw std::runtime_error("crop " + std::to_string(i) + " of P" + std::to_string(s) + " is not inside the frame");
            }
        }
    }
    return p;
}

// E4's seeded noise: an LCG with seed 12345, bytes 31..24, 23..16, 15..8 of every state, row by row
std::vector<unsigned char> seededNoise(const int width, const int height) {
    std::vector<unsigned char> noise(static_cast<size_t>(width) * height * 3);
    uint32_t state = 12345u;
    for (size_t i = 0; i < noise.size(); i += 3) {
        state = state * 1664525u + 1013904223u;
        noise[i] = static_cast<unsigned char>(state >> 24);
        noise[i + 1] = static_cast<unsigned char>(state >> 16);
        noise[i + 2] = static_cast<unsigned char>(state >> 8);
    }
    return noise;
}

bool fileExists(const std::string& path) {
    struct stat st;
    return stat(path.c_str(), &st) == 0;
}

// The frame from the file of the run: it must be the generator's bytes (and have the given sha256, when one is given)
std::vector<unsigned char> readFrame(const std::string& path, std::string& sha) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open the frame " + path);
    std::vector<unsigned char> bytes((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    if (bytes != seededNoise(SRC_W, SRC_H)) throw std::runtime_error("the frame " + path + " is not E4's seeded noise (3840 x 2160 x 3, seed 12345)");
    sha = fklb::sha256File(path);
    const char* want = std::getenv("E21_FRAME_SHA256");
    if (want != nullptr && sha != want) throw std::runtime_error("the frame's sha256 is " + sha + ", not E21_FRAME_SHA256 " + want);
    return bytes;
}

bool listed(const char* env, const std::string& value) {
    const char* e = std::getenv(env);
    if (e == nullptr) return true;
    return (std::string(",") + e + ",").find("," + value + ",") != std::string::npos;
}

// A value of a list variable that names nothing stops the program (exit 2), so that a typo cannot run less than was asked
void validateList(const char* env, const std::vector<std::string>& allowed) {
    const char* e = std::getenv(env);
    if (e == nullptr) return;
    std::string s = e, item;
    for (size_t i = 0; i <= s.size(); ++i) {
        if (i == s.size() || s[i] == ',') {
            if (std::find(allowed.begin(), allowed.end(), item) == allowed.end()) {
                std::cerr << env << ": '" << item << "' is not one of the allowed values" << std::endl;
                std::exit(2);
            }
            item.clear();
        } else {
            item += s[i];
        }
    }
}

// The samplings of the references: fk::ResizeSampling's two (common/resize_reference.h), and RPP's (the header above)
enum class Sampling { ASYMMETRIC, HALF_PIXEL, HALF_PIXEL_RPP_EDGE };
const char* samplingName(const Sampling s) {
    return s == Sampling::ASYMMETRIC ? "ASYMMETRIC" : (s == Sampling::HALF_PIXEL ? "HALF_PIXEL" : "HALF_PIXEL_RPP_EDGE");
}

// RPP's bilinear resize of one CROP x CROP crop to OUT x OUT, in double: the source position (x + 0.5) * scale - 0.5 (RPP computes
// x * ratio + (ratio - 1) / 2 in float with ratio = 280 / 224 = 1.25, exact in float, so the positions are the same values), the weights from
// it, and both neighbours clamped to 0 .. CROP - 2. src: the crop's first byte, srcPitchBytes: the bytes of a frame row; dst: OUT x OUT x 3,
// interleaved, as fklb::resizeBilinear
void resizeBilinearRppEdge(const unsigned char* src, const size_t srcPitchBytes, double* dst) {
    const double scale = static_cast<double>(CROP) / OUT;
    const auto clampTo = [](const int v, const int last) { return v < 0 ? 0 : (v > last ? last : v); };
    for (int y = 0; y < OUT; ++y) {
        const double sy = (y + 0.5) * scale - 0.5;
        const int fy = static_cast<int>(std::floor(sy));
        const double wy = sy - fy;
        const int y1 = clampTo(fy, CROP - 2), y2 = clampTo(fy + 1, CROP - 2);
        for (int x = 0; x < OUT; ++x) {
            const double sx = (x + 0.5) * scale - 0.5;
            const int fx = static_cast<int>(std::floor(sx));
            const double wx = sx - fx;
            const int x1 = clampTo(fx, CROP - 2), x2 = clampTo(fx + 1, CROP - 2);
            for (int c = 0; c < 3; ++c) {
                const double p11 = src[y1 * srcPitchBytes + x1 * 3 + c], p12 = src[y1 * srcPitchBytes + x2 * 3 + c];
                const double p21 = src[y2 * srcPitchBytes + x1 * 3 + c], p22 = src[y2 * srcPitchBytes + x2 * 3 + c];
                dst[(static_cast<size_t>(y) * OUT + x) * 3 + c] =
                    p11 * (1 - wx) * (1 - wy) + p12 * wx * (1 - wy) + p21 * (1 - wx) * wy + p22 * wx * wy;
            }
        }
    }
}

// ---- The host reference: the scalar bilinear resize in double of every crop (the given sampling), then the chain in double, in the layout of the tensor
std::vector<double> reference(const std::vector<unsigned char>& frame, const std::vector<Pos>& pos, const int n, const Sampling sampling) {
    std::vector<double> ref(static_cast<size_t>(n) * 3 * OUT_PIXELS);
    std::vector<double> resized(static_cast<size_t>(OUT_PIXELS) * 3);
    for (int i = 0; i < n; ++i) {
        const unsigned char* base = frame.data() + (static_cast<size_t>(pos[i].y) * SRC_W + pos[i].x) * 3;
        if (sampling == Sampling::HALF_PIXEL_RPP_EDGE) {
            resizeBilinearRppEdge(base, static_cast<size_t>(SRC_W) * 3, resized.data());
        } else {
            fklb::resizeBilinear<unsigned char>(base, static_cast<size_t>(SRC_W) * 3, CROP, CROP, 3, OUT, OUT,
                                                sampling == Sampling::ASYMMETRIC ? fklb::ResizeSampling::ASYMMETRIC : fklb::ResizeSampling::HALF_PIXEL,
                                                resized.data());
        }
        for (int p = 0; p < OUT_PIXELS; ++p) {
            for (int k = 0; k < 3; ++k) {   // output channel k is the source channel 2 - k (RGB to BGR); the constants are the float ones
                ref[(static_cast<size_t>(i) * 3 + k) * OUT_PIXELS + p] =
                    (resized[static_cast<size_t>(p) * 3 + (2 - k)] * static_cast<double>(ALPHA) - static_cast<double>(SUBV[k])) / static_cast<double>(DIVV[k]);
            }
        }
    }
    return ref;
}

double maxAbsDiff(const std::vector<float>& out, const std::vector<double>& ref) {
    double m = 0;
    for (size_t i = 0; i < out.size(); ++i) m = fklb::maxKeepNaN(m, std::abs(static_cast<double>(out[i]) - ref[i]));   // a NaN makes m NaN, and NaN <= TOLERANCE is false
    return m;
}

// The ROCm installation of the HIP runtime this process loaded: <its lib folder>/../.info/version, and the runtime and driver versions
std::string rocmVersions() {
    std::string text = "ROCm ";
    Dl_info info{};
    char real[PATH_MAX];
    if (dladdr(reinterpret_cast<void*>(&hipDeviceSynchronize), &info) != 0 && info.dli_fname != nullptr && realpath(info.dli_fname, real) != nullptr) {
        std::string lib = real;
        const std::string root = lib.substr(0, lib.rfind('/'));   // .../lib
        std::ifstream v(root.substr(0, root.rfind('/')) + "/.info/version");
        std::string version;
        text += (v && std::getline(v, version)) ? version : std::string("unknown");
        text += " (HIP runtime " + lib + ")";
    } else {
        text += "unknown";
    }
    int runtime = 0, driver = 0;
    FKLB_HIP_CHECK(hipRuntimeGetVersion(&runtime));
    FKLB_HIP_CHECK(hipDriverGetVersion(&driver));
    return text + ", hipRuntimeGetVersion " + std::to_string(runtime) + ", hipDriverGetVersion " + std::to_string(driver);
}

struct Row {
    std::string name, pair;
    Sampling sampling;
    std::function<void(const std::vector<Pos>&)> call;   // the timed call: from the host positions to the output, enqueued
    float* out;                                           // the row's output tensor in device memory (N x 3 x OUT x OUT floats)
    size_t intermediateBytes;
};

struct Writers {
    fklb::CsvWriter& checks;
    fklb::CsvWriter& pairs;
    fklb::CsvWriter& timing;
    fklb::CsvWriter& calls;
    fklb::RepetitionsCsv& repetitions;
    fklb::CsvWriter* dump;
};

using Clock = std::chrono::steady_clock;
double microseconds(const Clock::time_point a, const Clock::time_point b) { return std::chrono::duration<double, std::micro>(b - a).count(); }

template <int N>
bool runN(const std::vector<unsigned char>& frame, const std::array<std::vector<Pos>, 3>& P, fk::Stream_<fk::ParArch::GPU_AMD>& fkStream,
          const hipStream_t rppStream, Writers& w, const char* dumpDir, const bool timing) {
    const size_t outElems = static_cast<size_t>(N) * 3 * OUT_PIXELS, outBytes = outElems * sizeof(float);
    const size_t hostRow = static_cast<size_t>(SRC_W) * 3;
    std::vector<Row> rows;

    // ---- FKL: its own copy of the frame (fk::Ptr2D) and its own output (fk::Tensor)
    fk::Ptr2D<fk::uchar3> fkFrame(SRC_W, SRC_H);
    FKLB_HIP_CHECK(hipMemcpy2D(fkFrame.ptr().data, fkFrame.ptr().dims.pitch, frame.data(), hostRow, hostRow, SRC_H, hipMemcpyHostToDevice));
    fk::Tensor<float> fkTensor(OUT, OUT, N, 3);
    if (fkTensor.ptr().dims.pitch != static_cast<size_t>(OUT) * sizeof(float)) {
        throw std::runtime_error("the rows of the FKL tensor are padded (pitch " + std::to_string(fkTensor.ptr().dims.pitch) + "), fk::TensorSplit assumes they are not");
    }
    // The timed calls (E4's fkl_fused): the crop views, the read and every operation are built in the call from the host positions
    rows.push_back({"fkl", "", Sampling::ASYMMETRIC, [&](const std::vector<Pos>& p) {
        std::array<fk::Ptr2D<fk::uchar3>, N> crops;
        for (int i = 0; i < N; ++i) crops[i] = fkFrame.crop2D(fk::Rect(p[i].x, p[i].y, CROP, CROP));
        fk::executeOperations<fk::TransformDPP<fk::ParArch::GPU_AMD, fk::TF::DISABLED>>(fkStream,
            fk::PerThreadRead<fk::ND::_2D, fk::uchar3>::build(crops).then(fk::Resize<fk::InterpolationType::INTER_LINEAR>::build(fk::Size(OUT, OUT))),
            fk::VectorReorder<fk::float3, 2, 1, 0>::build(), fk::Mul<fk::float3>::build(fk::float3{ALPHA, ALPHA, ALPHA}),
            fk::Sub<fk::float3>::build(fk::float3{SUBV[0], SUBV[1], SUBV[2]}), fk::Div<fk::float3>::build(fk::float3{DIVV[0], DIVV[1], DIVV[2]}),
            fk::TensorSplit<fk::float3>::build(fkTensor.ptr()));
    }, fkTensor.ptr().data, 0});
    // (end of the timed call)
    rows.push_back({"fkl_half_pixel", "", Sampling::HALF_PIXEL, [&](const std::vector<Pos>& p) {
        std::array<fk::Ptr2D<fk::uchar3>, N> crops;
        for (int i = 0; i < N; ++i) crops[i] = fkFrame.crop2D(fk::Rect(p[i].x, p[i].y, CROP, CROP));
        fk::executeOperations<fk::TransformDPP<fk::ParArch::GPU_AMD, fk::TF::DISABLED>>(fkStream,
            fk::PerThreadRead<fk::ND::_2D, fk::uchar3>::build(crops).then(
                fk::Resize<fk::InterpolationType::INTER_LINEAR, fk::AspectRatio::IGNORE_AR, NullType, fk::ResizeSampling::HALF_PIXEL>::build(fk::Size(OUT, OUT))),
            fk::VectorReorder<fk::float3, 2, 1, 0>::build(), fk::Mul<fk::float3>::build(fk::float3{ALPHA, ALPHA, ALPHA}),
            fk::Sub<fk::float3>::build(fk::float3{SUBV[0], SUBV[1], SUBV[2]}), fk::Div<fk::float3>::build(fk::float3{DIVV[0], DIVV[1], DIVV[2]}),
            fk::TensorSplit<fk::float3>::build(fkTensor.ptr()));
    }, fkTensor.ptr().data, 0});
    // (end of the timed call)

    // ---- RPP: its own copy of the frame (dense hipMalloc), its own handle on its own stream, its batch, intermediate and output buffers and
    // its parameter arrays, set up once for this N: none of them depends on the positions of the crops. No FKL object
    unsigned char* rppFrame = nullptr;
    FKLB_HIP_CHECK(hipMalloc(&rppFrame, hostRow * SRC_H));
    FKLB_HIP_CHECK(hipMemcpy(rppFrame, frame.data(), hostRow * SRC_H, hipMemcpyHostToDevice));
    // One RPP handle for both calls, on RPP's stream. rppCreate's batch size is the number of images RPP processes: the N crops
    rppHandle_t handle{};
    FKLB_RPP_CHECK(rppCreate(&handle, N, 0, rppStream, RppBackend::RPP_HIP_BACKEND));
    // The batch: N dense crops, 8 bit NHWC, one after the other (the RpptDesc constructor sets the batch stride nStride = CROP * CROP * 3);
    // the output: N float NCHW images
    RpptDesc cropDesc(N, 3, CROP, CROP, RpptDataType::U8, RpptLayout::NHWC);
    RpptDesc outDesc(N, 3, OUT, OUT, RpptDataType::F32, RpptLayout::NCHW);
    const size_t cropBytes = static_cast<size_t>(CROP) * CROP * 3;
    unsigned char* cropBatch = nullptr;
    float* resized = nullptr;
    float* rppOut = nullptr;
    FKLB_HIP_CHECK(hipMalloc(&cropBatch, cropBytes * N));
    FKLB_HIP_CHECK(hipMalloc(&resized, outBytes));
    FKLB_HIP_CHECK(hipMalloc(&rppOut, outBytes));
    // The parameter arrays of the two RPP calls, in pinned host memory: RPP's kernels read them in place on the GPU, so they must not change until
    // the kernels of a call have finished (the timing synchronises the device after every call). RPP 3.2.0's header documents the output sizes
    // (dstImgSizes) as host memory, but its kernel reads them on the GPU, so they are pinned too.
    RpptImagePatch* outSizes = nullptr;
    RpptROI* rois = nullptr;
    Rpp32f* mean = nullptr;
    Rpp32f* stdDev = nullptr;
    Rpp32u* mirror = nullptr;
    Rpp32u* channelOrder = nullptr;
    FKLB_HIP_CHECK(hipHostMalloc(&outSizes, sizeof(RpptImagePatch) * N));
    // RPP 3.2.0: the kernel of rppt_resize_mirror_normalize that converts the ROIs from XYWH to LTRB in place has no bounds check. It runs
    // 256 * ceil(N / 256) threads that rewrite one ROI each, so it writes (256 * ceil(N / 256) - N) * 16 bytes past the N ROIs of the batch. The
    // array has 256 * ceil(N / 256) entries; the ones after the first N are padding that only RPP writes (zeros at first).
    const size_t roiEntries = 256 * ((static_cast<size_t>(N) + 255) / 256);
    FKLB_HIP_CHECK(hipHostMalloc(&rois, sizeof(RpptROI) * roiEntries));
    std::memset(rois, 0, sizeof(RpptROI) * roiEntries);
    FKLB_HIP_CHECK(hipHostMalloc(&mean, sizeof(Rpp32f) * 3 * N));
    FKLB_HIP_CHECK(hipHostMalloc(&stdDev, sizeof(Rpp32f) * 3 * N));
    FKLB_HIP_CHECK(hipHostMalloc(&mirror, sizeof(Rpp32u) * N));
    FKLB_HIP_CHECK(hipHostMalloc(&channelOrder, sizeof(Rpp32u) * 3 * N));
    for (int i = 0; i < N; ++i) {
        outSizes[i].width = OUT;
        outSizes[i].height = OUT;
        mirror[i] = 0;
        for (int c = 0; c < 3; ++c) {
            // The permute (2, 1, 0) comes after the normalize, so the output channel 2 - c is (alpha * v_c - sub[2 - c]) / div[2 - c]
            // = (v_c - sub[2 - c] / alpha) / (div[2 - c] / alpha)
            mean[i * 3 + c] = SUBV[2 - c] / ALPHA;
            stdDev[i * 3 + c] = DIVV[2 - c] / ALPHA;
            channelOrder[i * 3 + c] = 2 - c;
        }
    }
    // RPP must not change its other pinned arrays. checkRppArrays compares them byte by byte with these host copies, and checks that none of them
    // lies in the range the ROI conversion writes past the N ROIs of the batch, [rois + N, rois + roiEntries); it throws otherwise.
    const std::vector<RpptImagePatch> outSizesCopy(outSizes, outSizes + N);
    const std::vector<Rpp32f> meanCopy(mean, mean + 3 * N), stdDevCopy(stdDev, stdDev + 3 * N);
    const std::vector<Rpp32u> mirrorCopy(mirror, mirror + N), channelOrderCopy(channelOrder, channelOrder + 3 * N);
    const auto checkRppArrays = [&](const char* when) {
        if (std::memcmp(outSizes, outSizesCopy.data(), sizeof(RpptImagePatch) * N) != 0 || std::memcmp(mean, meanCopy.data(), sizeof(Rpp32f) * 3 * N) != 0 ||
            std::memcmp(stdDev, stdDevCopy.data(), sizeof(Rpp32f) * 3 * N) != 0 || std::memcmp(mirror, mirrorCopy.data(), sizeof(Rpp32u) * N) != 0 ||
            std::memcmp(channelOrder, channelOrderCopy.data(), sizeof(Rpp32u) * 3 * N) != 0) {
            throw std::runtime_error(std::string("RPP changed one of its pinned parameter arrays ") + when + " (N " + std::to_string(N) + ")");
        }
        const std::uintptr_t padBegin = reinterpret_cast<std::uintptr_t>(rois + N), padEnd = reinterpret_cast<std::uintptr_t>(rois + roiEntries);
        const auto inPadding = [&](const void* p, const size_t bytes) {
            const std::uintptr_t b = reinterpret_cast<std::uintptr_t>(p);
            return b < padEnd && b + bytes > padBegin;
        };
        if (inPadding(outSizes, sizeof(RpptImagePatch) * N) || inPadding(mean, sizeof(Rpp32f) * 3 * N) || inPadding(stdDev, sizeof(Rpp32f) * 3 * N) ||
            inPadding(mirror, sizeof(Rpp32u) * N) || inPadding(channelOrder, sizeof(Rpp32u) * 3 * N)) {
            throw std::runtime_error("a pinned parameter array of RPP lies in the padding of the ROI array");
        }
    };
    // The timed call (E4's rpp_crop_batch_unsplit at E21's sizes): the N crops copied into the dense batch from the host positions, the ROIs,
    // and one call each of rppt_resize_mirror_normalize and rppt_channel_permute on the batch
    rows.push_back({"rpp", "fkl_half_pixel", Sampling::HALF_PIXEL_RPP_EDGE, [&](const std::vector<Pos>& p) {
        for (int i = 0; i < N; ++i) {
            FKLB_HIP_CHECK(hipMemcpy2DAsync(cropBatch + cropBytes * i, static_cast<size_t>(CROP) * 3,
                                            rppFrame + (static_cast<size_t>(p[i].y) * SRC_W + static_cast<size_t>(p[i].x)) * 3, hostRow,
                                            static_cast<size_t>(CROP) * 3, CROP, hipMemcpyDeviceToDevice, rppStream));
        }
        // rppt_resize_mirror_normalize converts the ROIs from XYWH to LTRB in place, so they are written before each call; each ROI is a whole crop
        for (int i = 0; i < N; ++i) {
            rois[i].xywhROI = {{0, 0}, CROP, CROP};
        }
        FKLB_RPP_CHECK(rppt_resize_mirror_normalize(cropBatch, &cropDesc, resized, &outDesc, outSizes, RpptInterpolationType::BILINEAR, mean, stdDev,
                                                    mirror, rois, RpptRoiType::XYWH, handle, RppBackend::RPP_HIP_BACKEND));
        FKLB_RPP_CHECK(rppt_channel_permute(resized, &outDesc, rppOut, &outDesc, channelOrder, handle, RppBackend::RPP_HIP_BACKEND));
    }, rppOut, cropBytes * N + outBytes});
    // (end of the timed call)
    FKLB_HIP_CHECK(hipDeviceSynchronize());   // every upload is done before the first call

    // ---- The first call of every row at this N: P2, not checked and not timed
    {
        const std::vector<Pos> first(P[2].begin(), P[2].begin() + N);
        for (const Row& r : rows) {
            if (!listed("E21_ONLY", r.name)) continue;
            r.call(first);
            FKLB_HIP_CHECK(hipDeviceSynchronize());
        }
    }

    // ---- The checks and the pairs, for P0 and P1, before any timing of this N
    bool ok = true;
    for (int s = 0; s < 2; ++s) {
        const std::vector<Pos> pos(P[s].begin(), P[s].begin() + N);
        std::map<Sampling, std::vector<double>> refs;
        refs[Sampling::ASYMMETRIC] = reference(frame, pos, N, Sampling::ASYMMETRIC);
        refs[Sampling::HALF_PIXEL] = reference(frame, pos, N, Sampling::HALF_PIXEL);
        refs[Sampling::HALF_PIXEL_RPP_EDGE] = reference(frame, pos, N, Sampling::HALF_PIXEL_RPP_EDGE);
        std::map<std::string, std::vector<float>> outputs;   // the outputs of this N and positions, for the pairs
        for (const Row& r : rows) {
            if (!listed("E21_ONLY", r.name)) continue;
            std::vector<float>& host = outputs[r.name];
            host.resize(outElems);
            FKLB_HIP_CHECK(hipMemset(r.out, 0xFF, outBytes));
            FKLB_HIP_CHECK(hipDeviceSynchronize());
            r.call(pos);
            FKLB_HIP_CHECK(hipDeviceSynchronize());
            FKLB_HIP_CHECK(hipMemcpy(host.data(), r.out, outBytes, hipMemcpyDeviceToHost));
            const Sampling other = r.sampling == Sampling::HALF_PIXEL ? Sampling::ASYMMETRIC : Sampling::HALF_PIXEL;
            const double eOwn = maxAbsDiff(host, refs[r.sampling]), eOther = maxAbsDiff(host, refs[other]);
            const bool pass = eOwn <= TOLERANCE;
            ok = ok && pass;
            w.checks.row(N, s, r.name, samplingName(r.sampling), eOwn, TOLERANCE, pass ? "yes" : "no", samplingName(other), eOther);
            w.checks.flush();
            std::cout << "N " << N << " P" << s << "  " << r.name << " (" << samplingName(r.sampling) << "): max |output - reference| " << eOwn
                      << (pass ? "" : "  EXCEEDS the tolerance") << ", vs " << samplingName(other) << " " << eOther << std::endl;
            if (w.dump != nullptr) {
                const std::string file = std::string(dumpDir) + "/" + r.name + "_N" + std::to_string(N) + "_P" + std::to_string(s) + ".f32";
                if (fileExists(file)) throw std::runtime_error(file + " exists: nothing is overwritten");
                std::ofstream o(file, std::ios::binary);
                o.write(reinterpret_cast<const char*>(host.data()), static_cast<std::streamsize>(outBytes));
                o.close();
                if (!o) throw std::runtime_error("cannot write " + file);
                w.dump->row(N, s, r.name, samplingName(r.sampling), r.pair, file, outBytes, fklb::sha256File(file));
                w.dump->flush();
            }
        }
        // The pairs: a row against its pair, over the whole tensor and without the last column and the last row of every plane
        for (const Row& r : rows) {
            if (r.pair.empty() || outputs.count(r.name) == 0 || outputs.count(r.pair) == 0) continue;
            const std::vector<float>& a = outputs[r.name];
            const std::vector<float>& b = outputs[r.pair];
            double all = 0, inner = 0;
            size_t above = 0;
            for (size_t i = 0; i < outElems; ++i) {
                const double d = std::abs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
                all = fklb::maxKeepNaN(all, d);
                above += (d > TOLERANCE || std::isnan(d)) ? 1 : 0;
                const size_t p = i % OUT_PIXELS;
                if (static_cast<int>(p % OUT) != OUT - 1 && static_cast<int>(p / OUT) != OUT - 1) inner = fklb::maxKeepNaN(inner, d);
            }
            const bool bitwise = std::memcmp(a.data(), b.data(), outBytes) == 0;
            w.pairs.row(N, s, r.name, r.pair, all, inner, bitwise ? "yes" : "no", above, outElems);
            w.pairs.flush();
            std::cout << "N " << N << " P" << s << "  " << r.name << " vs " << r.pair << ": max |diff| " << all << ", without the last column and row "
                      << inner << ", bitwise " << (bitwise ? "yes" : "no") << ", " << above << " of " << outElems << " above " << TOLERANCE << std::endl;
        }
    }
    if (listed("E21_ONLY", "rpp")) checkRppArrays("during the checks");

    // ---- The timing: every row, warm-up then TIMED_CALLS calls, alternating P0 and P1
    if (ok && timing) {
        const std::array<std::vector<Pos>, 2> pos = {std::vector<Pos>(P[0].begin(), P[0].begin() + N), std::vector<Pos>(P[1].begin(), P[1].begin() + N)};
        for (const Row& r : rows) {
            if (!listed("E21_ONLY", r.name)) continue;
            const double sclkBefore = fklb::amdGpuClockMHz(), mclkBefore = fklb::amdGpuMemClockMHz();
            const auto warmCall = [&](const int s) {
                const auto t0 = Clock::now();
                r.call(pos[s]);
                FKLB_HIP_CHECK(hipDeviceSynchronize());
                return microseconds(t0, Clock::now());
            };
            std::vector<double> ms(TIMED_CALLS);
            roctxRangePushA("warm-up");   // the first ROCTx call of a process takes a while: here, and not between the warm-up and the first timed call
            roctxRangePop();
            const fklb::PairWarmUp warmUp = fklb::warmUpPair([&] { return warmCall(0); }, [&] { return warmCall(1); });
            // nothing between the last warm-up call and the first timed call
            for (int c = 0; c < TIMED_CALLS; ++c) {
                const int s = c % 2;
                const std::string range = "call:" + r.name + ":" + std::to_string(N) + ":P" + std::to_string(s);
                roctxRangePushA(range.c_str());   // before the clock starts
                const auto t0 = Clock::now();
                r.call(pos[s]);
                const hipError_t st = hipDeviceSynchronize();
                const auto t1 = Clock::now();
                roctxRangePop();                  // after the clock stops
                FKLB_HIP_CHECK(st);
                ms[c] = microseconds(t0, t1) / 1000.0;
            }
            const double sclkAfter = fklb::amdGpuClockMHz(), mclkAfter = fklb::amdGpuMemClockMHz();
            double sum = 0, mn = 1e300, mx = 0;
            for (int c = 0; c < TIMED_CALLS; ++c) {
                const double us = ms[c] * 1000.0;
                sum += us;
                mn = std::min(mn, us);
                mx = std::max(mx, us);
                w.calls.row(N, r.name, c, c % 2, us);
            }
            w.calls.flush();
            w.repetitions.alone(std::to_string(N), r.name, ms);
            w.timing.row(N, r.name, r.pair.empty() ? "-" : r.pair, samplingName(r.sampling), TIMED_CALLS, sum / TIMED_CALLS, mn, mx, 2 * warmUp.calls,
                         warmUp.seconds * 1000.0, r.intermediateBytes, sclkBefore, "", sclkAfter, mclkBefore, mclkAfter);
            w.timing.flush();
            std::cout << "N " << N << "  " << r.name << ": whole_call mean " << sum / TIMED_CALLS << " us (min " << mn << ", max " << mx << "), after " << 2 * warmUp.calls
                      << " warm-up calls in " << warmUp.seconds << " s, " << (warmUp.steady ? "steady" : "NOT STEADY") << "; sclk " << sclkBefore << " MHz before the warm-up, "
                      << sclkAfter << " MHz after the timed calls" << std::endl;
        }
        if (listed("E21_ONLY", "rpp")) checkRppArrays("during the timing");
    }

    FKLB_RPP_CHECK(rppDestroy(handle, RppBackend::RPP_HIP_BACKEND));
    FKLB_HIP_CHECK(hipFree(rppFrame));
    FKLB_HIP_CHECK(hipFree(cropBatch));
    FKLB_HIP_CHECK(hipFree(resized));
    FKLB_HIP_CHECK(hipFree(rppOut));
    FKLB_HIP_CHECK(hipHostFree(outSizes));
    FKLB_HIP_CHECK(hipHostFree(rois));
    FKLB_HIP_CHECK(hipHostFree(mean));
    FKLB_HIP_CHECK(hipHostFree(stdDev));
    FKLB_HIP_CHECK(hipHostFree(mirror));
    FKLB_HIP_CHECK(hipHostFree(channelOrder));
    return ok;
}
}  // namespace

int launch() {
    if (const char* wf = std::getenv("E21_WRITE_FRAME")) {
        if (fileExists(wf)) throw std::runtime_error(std::string(wf) + " exists: nothing is overwritten");
        const std::vector<unsigned char> noise = seededNoise(SRC_W, SRC_H);
        std::ofstream o(wf, std::ios::binary);
        o.write(reinterpret_cast<const char*>(noise.data()), static_cast<std::streamsize>(noise.size()));
        o.close();
        if (!o) throw std::runtime_error(std::string("cannot write ") + wf);
        std::cout << "frame written: " << wf << " " << noise.size() << " bytes, sha256 " << fklb::sha256File(wf) << std::endl;
        return 0;
    }
    validateList("E21_ONLY", ROWS);
    validateList("E21_CROPS", {"10", "150"});
    const char* framePath = std::getenv("E21_FRAME");
    if (framePath == nullptr) throw std::runtime_error("E21_FRAME (the frame file of the run) is not set");
    const std::array<std::vector<Pos>, 3> P = positionSets();   // before any GPU call
    std::string frameSha;
    const std::vector<unsigned char> frame = readFrame(framePath, frameSha);
    const char* dumpDir = std::getenv("E21_DUMP_DIR");
    const bool timing = dumpDir == nullptr && !(std::getenv("E21_NO_TIMING") != nullptr && std::getenv("E21_NO_TIMING")[0] == '1');

    fk::Stream_<fk::ParArch::GPU_AMD> fkStream;   // FKL's own stream
    hipStream_t rppStream{};                      // RPP's own stream
    FKLB_HIP_CHECK(hipStreamCreate(&rppStream));
    const std::string notes = std::string("E21 cross-library pre-processing on the AMD GPU, FKL and RPP (rpp/e21_rpp.h); RPP ") + std::to_string(RPP_VERSION_MAJOR) +
                              "." + std::to_string(RPP_VERSION_MINOR) + "." + std::to_string(RPP_VERSION_PATCH) + " (rpp_version.h), " + rocmVersions() +
                              "; frame " + framePath + " sha256 " + frameSha +
                              " (E4's seeded noise, LCG seed 12345, verified byte for byte); positions P0 = E20's table, P1 = P0 + (" + std::to_string(SHIFT_X) + ", " +
                              std::to_string(SHIFT_Y) + "), the first call of every row at every N on P2 = P0 + (" + std::to_string(FIRST_X) + ", " + std::to_string(FIRST_Y) +
                              ") (not checked, not timed); FKL thread fusion: TF::DISABLED (TransformDPP's default); rpp: E4's batched form (N hipMemcpy2DAsync "
                              "into a dense U8 NHWC batch, rppt_resize_mirror_normalize BILINEAR to F32 NCHW, rppt_channel_permute), sampling HALF_PIXEL_RPP_EDGE; "
                              "whole_call: host steady clock around one call plus hipDeviceSynchronize, " + std::to_string(TIMED_CALLS) +
                              " calls alternating P0 and P1 after untimed calls of the row for at least 2 s and until their time is steady; sclk_mhz_timed_start is empty, because "
                              "nothing is read between the warm-up and the first timed call; ROCTx range "
                              "per timed call pushed before the clock and popped after it" + (timing ? "" : "; NOT TIMED (check pass or checks only)");
    fklb::CsvWriter checks("e21_rpp_checks.csv", "E21 cross-library pre-processing (AMD): the checks of the rows",
                           {"n", "positions", "row", "sampling", "max_abs_diff_own_reference", "tolerance", "ok", "other_sampling", "max_abs_diff_other_sampling"}, notes);
    fklb::CsvWriter pairs("e21_rpp_pairs.csv", "E21 cross-library pre-processing (AMD): every row against its pair (same pass as the checks)",
                          {"n", "positions", "row", "pair", "max_abs_diff", "max_abs_diff_without_last_column_and_row", "bitwise_equal", "elements_above_1e-4",
                           "elements"}, notes);
    fklb::CsvWriter timingCsv("e21_rpp_timing.csv", "E21 cross-library pre-processing (AMD): whole_call of the rows",
                              {"n", "row", "pair", "sampling", "timed_calls", "mean_us", "min_us", "max_us", "warmup_calls", "warmup_ms", "intermediate_bytes",
                               "sclk_mhz_before_warmup", "sclk_mhz_timed_start", "sclk_mhz_after", "mclk_mhz_before_warmup", "mclk_mhz_after"}, notes);
    fklb::CsvWriter calls("e21_rpp_calls.csv", "E21 cross-library pre-processing (AMD): every timed call of the rows", {"n", "row", "call", "positions", "whole_call_us"}, notes);
    fklb::RepetitionsCsv repetitions("e21_rpp_repetitions.csv", "table3",
                                     "a repetition = whole_call (host steady clock around one call and hipDeviceSynchronize) of one row, alternating the positions P0 and P1 "
                                     "(even and odd repetitions), after a warm-up of the same calls (fklb::warmUpPair of common/hip_timing.h)");
    std::unique_ptr<fklb::CsvWriter> dump;
    if (dumpDir != nullptr) {
        dump = std::make_unique<fklb::CsvWriter>("e21_rpp_dump.csv", "E21 cross-library pre-processing (AMD): the check pass's outputs of the rows",
                                                 std::initializer_list<const char*>{"n", "positions", "row", "sampling", "pair", "file", "bytes", "sha256"}, notes);
    }
    Writers w{checks, pairs, timingCsv, calls, repetitions, dump.get()};
    bool ok = true;
    for (const int n : CROP_COUNTS) {
        if (!listed("E21_CROPS", std::to_string(n))) continue;
        ok = (n == 10 ? runN<10>(frame, P, fkStream, rppStream, w, dumpDir, timing) : runN<150>(frame, P, fkStream, rppStream, w, dumpDir, timing)) && ok;
        if (!ok) break;   // a failed check stops the program before any further timing
    }
    FKLB_HIP_CHECK(hipStreamDestroy(rppStream));
    if (!ok) {
        std::cerr << "CHECK FAILED: a row exceeds the tolerance against the reference of its own sampling (e21_rpp_checks.csv)" << std::endl;
        return 1;
    }
    std::cout << "E21 AMD rows: checks passed" << (timing ? ", timing done" : "") << std::endl;
    return 0;
}
