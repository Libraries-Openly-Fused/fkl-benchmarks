// Copyright 2026 Oscar Amoros Huguet
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// E21-DIAG (NVIDIA): a diagnostic of E21's fkl and hand_cuda rows (cross-library/e21_cross_library.cu), which it does not change. E21's
// sequence, frame, crops and calls: the frame file (E21_FRAME, E4's seeded noise), N = 10 and 150 crops of 280 x 280 at P0 (E20's table) and
// P1 (P0 + (-7, -5)) alternating, P2 (P0 + (-3, -2)) as the first call of every row at every N, bilinear 280 -> 224 (ASYMMETRIC), RGB to BGR,
// * 0.3, - {1, 4, 3.2}, / {3.2, 0.6, 11.8}, an N x 3 x 224 x 224 tensor. At every N, after the P2 calls and the checks, every row has E21's
// warm-up (untimed calls of itself for at least 500 ms, alternating P0 and P1) and 100 timed calls alternating P0 and P1 (P0 first), in this
// order:
// A. HOST SPLIT of one call: steady_clock stamps between the steps of the call, no synchronisation between them.
//   fkl_split    E21's fkl call cut into steps:
//                (1) views    the N crop views: std::array<fk::Ptr2D<uchar3>, N>, crops[i] = frame.crop2D(fk::Rect(...)), as E21;
//                (2) ops      the batched read .then(Resize), VectorReorder, Mul, Sub, Div and TensorSplit, built as NAMED const objects
//                             (E21 passes them as temporaries in the call; a change of form, not of what is built: fkl_split's output is
//                             checked bitwise equal to fkl's, and C times E21's unchanged fkl in the same runs);
//                (3) execute  fk::executeOperations<TransformDPP<GPU_NVIDIA, TF::DISABLED>>(stream, the six operations), until it returns;
//                (4) destroy  the end of the scope that holds the N views: their destructors (the operations are trivially copyable,
//                             checked at compile time, so they hold no view and destroy nothing);
//                then (sync) cudaDeviceSynchronize.
//   hand_split   E21's hand_cuda call cut into steps: (1) rects: the N CropRect; (2) params: handRoiParameters; (3) launch: the launch and
//                cudaGetLastError; then (sync) cudaDeviceSynchronize.
//   After every step, an empty asm statement with a "memory" clobber that takes the address of what the step made (the DoNotOptimize idiom):
//   the compiler cannot move the step's work across the stamp. The stamped total (the last stamp minus the first) is the sum of the steps.
//   clock        the cost of an empty pair of stamps: 100 pairs, after 500 ms of pairs.
// B. LAUNCH CONTROL: an empty kernel (no code) whose parameter block is a byte array of the size of FKL's kernel's parameters
//   (launch_fkl_size) or hand_cuda's (launch_hand_size), at each N, launched with the real kernels' geometry (grid 7 x 28 x N, block 32 x 8)
//   on the program's stream. Timed: the host time of the launch alone, from before <<<>>> to its return; then, untimed, cudaGetLastError and
//   cudaDeviceSynchronize (every launch finds an empty queue). The sizes: FKL's parameters 7,296 B (N = 150) and 576 B (N = 10), hand_cuda's
//   4,824 B and 344 B, so that the empty kernels' CONSTANT[0] (cuobjdump --dump-resource-usage, sm_89) is FKL's 14,080 / 928 and hand_cuda's
//   11,608 / 696 (the base of the parameters in constant bank 0 is 352 B for small parameter blocks and 6,784 B for large ones; build.sh
//   checks the four values).
// C. GPU SIDE: E21's whole-call forms, each call in an NVTX range "call:<row>:<N>:P<p>" pushed before the clock and popped after it (kernel_only
//   from the nsys runs, cross-library/e21_nsys_calls.py):
//   fkl          E21's fkl, unchanged
//   hand_cuda    E21's hand_cuda, unchanged
//   hand_padded  E21's hand_roi kernel with its parameter block padded (E1c's method: the same kernel code, an unused byte array after the
//                per-crop parameters), PAD = 2,472 B (N = 150) and 232 B (N = 10), so that its CONSTANT[0] equals FKL's (build.sh checks it
//                within 48 B)
// The checks, at every N, P0 and P1, before any timing: fkl, fkl_split, hand_cuda, hand_split and hand_padded against the double host reference
// (ASYMMETRIC, E21's; 1e-4), fkl_split bitwise equal to fkl, hand_split and hand_padded bitwise equal to hand_cuda. A failed check stops the
// program before any timing (exit 1).
// Each library keeps its own copy of the frame and its own output, as in E21. No FKL source change and no helper around FKL's calls.
// Output: e21_split_checks.csv, e21_split_steps.csv (every call of A, its steps), e21_split_clock.csv (every empty pair),
// e21_split_launch.csv (every launch of B), e21_split_timing.csv (C's whole_call per row and N) and e21_split_calls.csv (every call of C).
//   E21_FRAME=<file> (required unless E21_WRITE_FRAME), E21_FRAME_SHA256 (optional). E21_CROPS=10,150: only these N.
//   E21_WRITE_FRAME=<file>: write the frame to <file> (a new file) and print its sha256; nothing else (no CUDA call).
#include <common/main.h>
#include <common/csv_writer.h>
#include <common/nan_safe.h>
#include <common/resize_reference.h>
#include <common/sha256.h>
#include <common/status_check.h>

#include <fused_kernel/fused_kernel.h>
#include <fused_kernel/algorithms/basic_ops/arithmetic.h>
#include <fused_kernel/algorithms/basic_ops/vector_ops.h>
#include <fused_kernel/algorithms/image_processing/resize.h>
#include <fused_kernel/core/data/ptr_utils.h>
#include <fused_kernel/core/data/rect.h>
#include <fused_kernel/core/execution_model/executors.h>

#include <nvtx3/nvToolsExt.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace {
constexpr int SRC_W = 3840, SRC_H = 2160;
constexpr int CROP = 280, OUT = 224, OUT_PIXELS = OUT * OUT, MAX_CROPS = 150;
constexpr int SHIFT_X = -7, SHIFT_Y = -5, FIRST_X = -3, FIRST_Y = -2;
constexpr float ALPHA = 0.3f;
constexpr float SUBV[3] = {1.f, 4.f, 3.2f};
constexpr float DIVV[3] = {3.2f, 0.6f, 11.8f};
constexpr double TOLERANCE = 1e-4;
constexpr int TIMED_CALLS = 100;
constexpr double WARM_UP_MS = 500;
const std::vector<int> CROP_COUNTS = {10, 150};

struct Pos {
    int x, y;
};

// P0: E20's table of 150 crops; P1 = P0 + (SHIFT_X, SHIFT_Y); P2 = P0 + (FIRST_X, FIRST_Y) (E21's three sets); every crop inside the frame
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

// E4's seeded noise (LCG seed 12345), the frame of E19, E20 and E21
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

// The DoNotOptimize idiom: the object's address escapes into an empty asm statement that may read and write any memory, so the work that
// made the object is done before this point and cannot be moved past it
template <typename T>
inline void escape(const T& v) {
    asm volatile("" : : "r"(&v) : "memory");
}

using Clock = std::chrono::steady_clock;
inline double us(const Clock::time_point a, const Clock::time_point b) { return std::chrono::duration<double, std::micro>(b - a).count(); }

// ---- hand_cuda: E21's (E4's hand_roi kernel and its CPU function), unchanged
constexpr float SUB_X = SUBV[0], SUB_Y = SUBV[1], SUB_Z = SUBV[2];
constexpr float DIV_X = DIVV[0], DIV_Y = DIVV[1], DIV_Z = DIVV[2];

__device__ __forceinline__ float3 loadPixel(const unsigned char* base, const size_t pitch, const int x, const int y) {
    const uchar3 p = *reinterpret_cast<const uchar3*>(base + y * pitch + x * sizeof(uchar3));
    return make_float3(static_cast<float>(p.x), static_cast<float>(p.y), static_cast<float>(p.z));
}

__device__ __forceinline__ void preprocess(const unsigned char* base, const size_t inPitch, const int srcW, const int srcH, const float fx, const float fy,
                                           const int x, const int y, const int z, float* tensor, const size_t pitch, const size_t imageStride,
                                           const int channelPixels) {
    const float src_x = x * fx;
    const float src_y = y * fy;
    const int x1 = __float2int_rd(src_x);
    const int y1 = __float2int_rd(src_y);
    const int x2 = x1 + 1;
    const int y2 = y1 + 1;
    const int x2_read = min(x2, srcW - 1);
    const int y2_read = min(y2, srcH - 1);
    const float3 r00 = loadPixel(base, inPitch, x1, y1);
    const float3 r10 = loadPixel(base, inPitch, x2_read, y1);
    const float3 r01 = loadPixel(base, inPitch, x1, y2_read);
    const float3 r11 = loadPixel(base, inPitch, x2_read, y2_read);
    const float3 v = make_float3(
        (r00.x * ((x2 - src_x) * (y2 - src_y))) + (r10.x * ((src_x - x1) * (y2 - src_y))) + (r01.x * ((x2 - src_x) * (src_y - y1))) + (r11.x * ((src_x - x1) * (src_y - y1))),
        (r00.y * ((x2 - src_x) * (y2 - src_y))) + (r10.y * ((src_x - x1) * (y2 - src_y))) + (r01.y * ((x2 - src_x) * (src_y - y1))) + (r11.y * ((src_x - x1) * (src_y - y1))),
        (r00.z * ((x2 - src_x) * (y2 - src_y))) + (r10.z * ((src_x - x1) * (y2 - src_y))) + (r01.z * ((x2 - src_x) * (src_y - y1))) + (r11.z * ((src_x - x1) * (src_y - y1))));
    const float o0 = ((v.z * ALPHA) - SUB_X) / DIV_X;
    const float o1 = ((v.y * ALPHA) - SUB_Y) / DIV_Y;
    const float o2 = ((v.x * ALPHA) - SUB_Z) / DIV_Z;
    float* const plane = reinterpret_cast<float*>(reinterpret_cast<char*>(tensor) + z * imageStride + y * pitch) + x;
    plane[0] = o0;
    plane[channelPixels] = o1;
    plane[2 * channelPixels] = o2;
}

struct CropRect {
    int x, y, width, height;
};

template <int BATCH>
struct CropRois {
    struct Crop { const unsigned char* data; unsigned int width, height, pitch; float fx, fy; };
    Crop crop[BATCH];
};

template <int BATCH>
void handRoiParameters(const unsigned char* frame, const size_t framePitch, const std::array<CropRect, BATCH>& rects, CropRois<BATCH>& params) {
    for (int i = 0; i < BATCH; ++i) {
        const CropRect& r = rects[i];
        const double cfx = static_cast<double>(OUT) / static_cast<double>(r.width);
        const double cfy = static_cast<double>(OUT) / static_cast<double>(r.height);
        params.crop[i] = {frame + static_cast<size_t>(r.y) * framePitch + static_cast<size_t>(r.x) * 3, static_cast<unsigned int>(r.width),
                          static_cast<unsigned int>(r.height), static_cast<unsigned int>(framePitch), static_cast<float>(1.0 / cfx), static_cast<float>(1.0 / cfy)};
    }
}

template <int BATCH>
__global__ void handPreprocRoi(const __grid_constant__ CropRois<BATCH> rois, float* __restrict__ tensor, const size_t pitch, const size_t imageStride) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int z = blockIdx.z;
    if (x >= OUT || y >= OUT) return;
    const auto& c = rois.crop[z];
    preprocess(c.data, c.pitch, static_cast<int>(c.width), static_cast<int>(c.height), c.fx, c.fy, x, y, z, tensor, pitch, imageStride, OUT_PIXELS);
}

// ---- hand_padded: the same kernel code on a parameter block padded with an unused byte array to the size of FKL's (E1c's method)
// FKL's kernel parameters: 7,296 B at N = 150, 576 B at N = 10 (its CONSTANT[0] 14,080 and 928, minus the bases 6,784 and 352); hand_padded's are
// sizeof(PaddedRois) + 24 (the tensor pointer, the pitch and the image stride)
template <int BATCH>
constexpr size_t fklParamBytes() { return BATCH == 150 ? 7296 : 576; }
template <int BATCH>
constexpr size_t handParamBytes() { return sizeof(CropRois<BATCH>) + sizeof(float*) + 2 * sizeof(size_t); }
template <int BATCH>
constexpr size_t PAD = fklParamBytes<BATCH>() - handParamBytes<BATCH>();
static_assert(handParamBytes<150>() == 4824 && handParamBytes<10>() == 344, "hand_cuda's parameters are 4,824 B and 344 B (CONSTANT[0] 11,608 and 696)");
static_assert(PAD<150> == 2472 && PAD<10> == 232, "the pads of hand_padded");

template <int BATCH>
struct PaddedRois {
    CropRois<BATCH> rois;
    unsigned char padding[PAD<BATCH>];
};

template <int BATCH>
__global__ void handPreprocRoiPadded(const __grid_constant__ PaddedRois<BATCH> params, float* __restrict__ tensor, const size_t pitch, const size_t imageStride) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int z = blockIdx.z;
    if (x >= OUT || y >= OUT) return;
    const auto& c = params.rois.crop[z];
    preprocess(c.data, c.pitch, static_cast<int>(c.width), static_cast<int>(c.height), c.fx, c.fy, x, y, z, tensor, pitch, imageStride, OUT_PIXELS);
}

// ---- B: the empty kernels, whose only content is a parameter block of BYTES bytes
template <size_t BYTES>
struct ParamBlock {
    unsigned char bytes[BYTES];
};
template <size_t BYTES>
__global__ void emptyKernel(const __grid_constant__ ParamBlock<BYTES> block) {}

// ---- the host reference (E21's, ASYMMETRIC)
std::vector<double> reference(const std::vector<unsigned char>& frame, const std::vector<Pos>& pos, const int n) {
    std::vector<double> ref(static_cast<size_t>(n) * 3 * OUT_PIXELS);
    std::vector<double> resized(static_cast<size_t>(OUT_PIXELS) * 3);
    for (int i = 0; i < n; ++i) {
        const unsigned char* base = frame.data() + (static_cast<size_t>(pos[i].y) * SRC_W + pos[i].x) * 3;
        fklb::resizeBilinear<unsigned char>(base, static_cast<size_t>(SRC_W) * 3, CROP, CROP, 3, OUT, OUT, fklb::ResizeSampling::ASYMMETRIC, resized.data());
        for (int p = 0; p < OUT_PIXELS; ++p) {
            for (int k = 0; k < 3; ++k) {
                ref[(static_cast<size_t>(i) * 3 + k) * OUT_PIXELS + p] =
                    (resized[static_cast<size_t>(p) * 3 + (2 - k)] * static_cast<double>(ALPHA) - static_cast<double>(SUBV[k])) / static_cast<double>(DIVV[k]);
            }
        }
    }
    return ref;
}

double maxAbsDiff(const std::vector<float>& out, const std::vector<double>& ref) {
    double m = 0;
    for (size_t i = 0; i < out.size(); ++i) m = fklb::maxKeepNaN(m, std::abs(static_cast<double>(out[i]) - ref[i]));
    return m;
}

struct Writers {
    fklb::CsvWriter& checks;
    fklb::CsvWriter& steps;
    fklb::CsvWriter& clock;
    fklb::CsvWriter& launch;
    fklb::CsvWriter& timing;
    fklb::CsvWriter& calls;
};

// warm-up: untimed calls of f(i) for at least WARM_UP_MS, each followed by cudaDeviceSynchronize; returns (calls, ms)
template <typename F>
std::pair<int, double> warmUp(const F& f) {
    int n = 0;
    const auto w0 = Clock::now();
    while (us(w0, Clock::now()) < WARM_UP_MS * 1000.0) {
        f(n);
        FKLB_CUDA_CHECK(cudaDeviceSynchronize());
        ++n;
    }
    return {n, us(w0, Clock::now()) / 1000.0};
}

template <int N>
bool runN(const std::vector<unsigned char>& frame, const std::array<std::vector<Pos>, 3>& P, cudaStream_t cs, fk::Stream_<fk::ParArch::GPU_NVIDIA>& fkStream,
          Writers& w) {
    const size_t outElems = static_cast<size_t>(N) * 3 * OUT_PIXELS, outBytes = outElems * sizeof(float);
    const size_t hostRow = static_cast<size_t>(SRC_W) * 3;
    const std::array<std::vector<Pos>, 3> pos = {std::vector<Pos>(P[0].begin(), P[0].begin() + N), std::vector<Pos>(P[1].begin(), P[1].begin() + N),
                                                 std::vector<Pos>(P[2].begin(), P[2].begin() + N)};

    // ---- FKL: its own copy of the frame and its own output (E21's); fkl and fkl_split write the same tensor, one at a time
    fk::Ptr2D<uchar3> fkFrame(SRC_W, SRC_H);
    FKLB_CUDA_CHECK(cudaMemcpy2D(fkFrame.ptr().data, fkFrame.ptr().dims.pitch, frame.data(), hostRow, hostRow, SRC_H, cudaMemcpyHostToDevice));
    fk::Tensor<float> fkTensor(OUT, OUT, N, 3);
    if (fkTensor.ptr().dims.pitch != static_cast<size_t>(OUT) * sizeof(float)) throw std::runtime_error("the rows of the FKL tensor are padded");
    // fkl: E21's call, unchanged
    const auto callFkl = [&](const std::vector<Pos>& p) {
        std::array<fk::Ptr2D<uchar3>, N> crops;
        for (int i = 0; i < N; ++i) crops[i] = fkFrame.crop2D(fk::Rect(p[i].x, p[i].y, CROP, CROP));
        fk::executeOperations<fk::TransformDPP<fk::ParArch::GPU_NVIDIA, fk::TF::DISABLED>>(fkStream,
            fk::PerThreadRead<fk::ND::_2D, uchar3>::build(crops).then(fk::Resize<fk::InterpolationType::INTER_LINEAR>::build(fk::Size(OUT, OUT))),
            fk::VectorReorder<float3, 2, 1, 0>::build(), fk::Mul<float3>::build(make_float3(ALPHA, ALPHA, ALPHA)),
            fk::Sub<float3>::build(make_float3(SUBV[0], SUBV[1], SUBV[2])), fk::Div<float3>::build(make_float3(DIVV[0], DIVV[1], DIVV[2])),
            fk::TensorSplit<float3>::build(fkTensor.ptr()));
    };
    // fkl_split: the same call cut into stamped steps; t[0..5] = start, after views, after ops, after execute, after destroy, after sync
    const auto callFklSplit = [&](const std::vector<Pos>& p, Clock::time_point* t) {
        t[0] = Clock::now();
        {
            std::array<fk::Ptr2D<uchar3>, N> crops;
            for (int i = 0; i < N; ++i) crops[i] = fkFrame.crop2D(fk::Rect(p[i].x, p[i].y, CROP, CROP));
            escape(crops);
            t[1] = Clock::now();
            const auto read = fk::PerThreadRead<fk::ND::_2D, uchar3>::build(crops).then(fk::Resize<fk::InterpolationType::INTER_LINEAR>::build(fk::Size(OUT, OUT)));
            const auto reorder = fk::VectorReorder<float3, 2, 1, 0>::build();
            const auto mul = fk::Mul<float3>::build(make_float3(ALPHA, ALPHA, ALPHA));
            const auto sub = fk::Sub<float3>::build(make_float3(SUBV[0], SUBV[1], SUBV[2]));
            const auto div = fk::Div<float3>::build(make_float3(DIVV[0], DIVV[1], DIVV[2]));
            const auto split = fk::TensorSplit<float3>::build(fkTensor.ptr());
            static_assert(std::is_trivially_copyable_v<std::decay_t<decltype(read)>> && std::is_trivially_copyable_v<std::decay_t<decltype(split)>>,
                          "the operations hold no view (trivially copyable): the end of the scope destroys only the N views");
            escape(read); escape(reorder); escape(mul); escape(sub); escape(div); escape(split);
            t[2] = Clock::now();
            fk::executeOperations<fk::TransformDPP<fk::ParArch::GPU_NVIDIA, fk::TF::DISABLED>>(fkStream, read, reorder, mul, sub, div, split);
            t[3] = Clock::now();
        }   // the N views are destroyed here
        t[4] = Clock::now();
        FKLB_CUDA_CHECK(cudaDeviceSynchronize());
        t[5] = Clock::now();
    };

    // ---- hand_cuda, hand_split and hand_padded: their own copy of the frame and their own outputs (E21's); no FKL object
    unsigned char* hFrame = nullptr;
    size_t hPitch = 0;
    FKLB_CUDA_CHECK(cudaMallocPitch(reinterpret_cast<void**>(&hFrame), &hPitch, hostRow, SRC_H));
    FKLB_CUDA_CHECK(cudaMemcpy2D(hFrame, hPitch, frame.data(), hostRow, hostRow, SRC_H, cudaMemcpyHostToDevice));
    float* hOut = nullptr;
    float* hOutPadded = nullptr;
    FKLB_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&hOut), outBytes));
    FKLB_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&hOutPadded), outBytes));
    const size_t hOutPitch = static_cast<size_t>(OUT) * sizeof(float), hImageStride = hOutPitch * OUT * 3;
    const dim3 block(32, 8);
    const dim3 grid((OUT + block.x - 1) / block.x, (OUT + block.y - 1) / block.y, N);
    const auto callHand = [&](const std::vector<Pos>& p) {
        std::array<CropRect, N> rects;
        for (int i = 0; i < N; ++i) rects[i] = {p[i].x, p[i].y, CROP, CROP};
        CropRois<N> rois;
        handRoiParameters<N>(hFrame, hPitch, rects, rois);
        handPreprocRoi<N><<<grid, block, 0, cs>>>(rois, hOut, hOutPitch, hImageStride);
        FKLB_CUDA_CHECK(cudaGetLastError());
    };
    // hand_split: t[0..4] = start, after rects, after params, after launch, after sync
    const auto callHandSplit = [&](const std::vector<Pos>& p, Clock::time_point* t) {
        t[0] = Clock::now();
        std::array<CropRect, N> rects;
        for (int i = 0; i < N; ++i) rects[i] = {p[i].x, p[i].y, CROP, CROP};
        escape(rects);
        t[1] = Clock::now();
        CropRois<N> rois;
        handRoiParameters<N>(hFrame, hPitch, rects, rois);
        escape(rois);
        t[2] = Clock::now();
        handPreprocRoi<N><<<grid, block, 0, cs>>>(rois, hOut, hOutPitch, hImageStride);
        FKLB_CUDA_CHECK(cudaGetLastError());
        t[3] = Clock::now();
        FKLB_CUDA_CHECK(cudaDeviceSynchronize());
        t[4] = Clock::now();
    };
    const auto callHandPadded = [&](const std::vector<Pos>& p) {
        std::array<CropRect, N> rects;
        for (int i = 0; i < N; ++i) rects[i] = {p[i].x, p[i].y, CROP, CROP};
        PaddedRois<N> params;
        handRoiParameters<N>(hFrame, hPitch, rects, params.rois);
        handPreprocRoiPadded<N><<<grid, block, 0, cs>>>(params, hOutPadded, hOutPitch, hImageStride);
        FKLB_CUDA_CHECK(cudaGetLastError());
    };
    FKLB_CUDA_CHECK(cudaDeviceSynchronize());

    // ---- the first call of every row at this N: P2, not checked and not timed
    Clock::time_point tt[6];
    callFkl(pos[2]);
    callFklSplit(pos[2], tt);
    callHand(pos[2]);
    callHandSplit(pos[2], tt);
    callHandPadded(pos[2]);
    FKLB_CUDA_CHECK(cudaDeviceSynchronize());

    // ---- the checks, P0 and P1
    bool ok = true;
    std::vector<float> hostFkl(outElems), hostSplit(outElems), hostHand(outElems), hostHandSplit(outElems), hostPadded(outElems);
    for (int s = 0; s < 2; ++s) {
        const std::vector<double> ref = reference(frame, pos[s], N);
        const auto run = [&](const std::function<void()>& call, float* dOut, std::vector<float>& host) {
            FKLB_CUDA_CHECK(cudaMemset(dOut, 0xFF, outBytes));
            FKLB_CUDA_CHECK(cudaDeviceSynchronize());
            call();
            FKLB_CUDA_CHECK(cudaDeviceSynchronize());
            FKLB_CUDA_CHECK(cudaMemcpy(host.data(), dOut, outBytes, cudaMemcpyDeviceToHost));
        };
        run([&] { callFkl(pos[s]); }, fkTensor.ptr().data, hostFkl);
        run([&] { callFklSplit(pos[s], tt); }, fkTensor.ptr().data, hostSplit);
        run([&] { callHand(pos[s]); }, hOut, hostHand);
        run([&] { callHandSplit(pos[s], tt); }, hOut, hostHandSplit);
        run([&] { callHandPadded(pos[s]); }, hOutPadded, hostPadded);
        const struct { const char* row; const std::vector<float>* out; const char* bitwiseWith; const std::vector<float>* other; } rows[] = {
            {"fkl", &hostFkl, "-", nullptr}, {"fkl_split", &hostSplit, "fkl", &hostFkl}, {"hand_cuda", &hostHand, "-", nullptr},
            {"hand_split", &hostHandSplit, "hand_cuda", &hostHand}, {"hand_padded", &hostPadded, "hand_cuda", &hostHand}};
        for (const auto& r : rows) {
            const double e = maxAbsDiff(*r.out, ref);
            const bool pass = e <= TOLERANCE;
            const bool bitwise = r.other == nullptr || std::memcmp(r.out->data(), r.other->data(), outBytes) == 0;
            ok = ok && pass && bitwise;
            w.checks.row(N, s, r.row, "ASYMMETRIC", e, TOLERANCE, pass ? "yes" : "no", r.bitwiseWith, r.other == nullptr ? "-" : (bitwise ? "yes" : "no"),
                         pass && bitwise ? "yes" : "no");
            w.checks.flush();
            std::cout << "N " << N << " P" << s << "  " << r.row << ": max |output - reference| " << e << (r.other ? (bitwise ? ", bitwise equal to " : ", NOT bitwise equal to ") : "")
                      << (r.other ? r.bitwiseWith : "") << std::endl;
        }
    }
    if (!ok) {
        FKLB_CUDA_CHECK(cudaFree(hFrame));
        FKLB_CUDA_CHECK(cudaFree(hOut));
        FKLB_CUDA_CHECK(cudaFree(hOutPadded));
        return false;
    }

    // ---- A: the host split
    {
        const auto [wc, wms] = warmUp([&](const int i) { callFklSplit(pos[i % 2], tt); });
        for (int c = 0; c < TIMED_CALLS; ++c) {
            const int s = c % 2;
            Clock::time_point t[6];
            callFklSplit(pos[s], t);
            w.steps.row(N, "fkl_split", c, s, us(t[0], t[1]), us(t[1], t[2]), us(t[2], t[3]), us(t[3], t[4]), us(t[4], t[5]), us(t[0], t[5]), wc, wms);
        }
        w.steps.flush();
    }
    {
        const auto [wc, wms] = warmUp([&](const int i) { callHandSplit(pos[i % 2], tt); });
        for (int c = 0; c < TIMED_CALLS; ++c) {
            const int s = c % 2;
            Clock::time_point t[5];
            callHandSplit(pos[s], t);
            w.steps.row(N, "hand_split", c, s, us(t[0], t[1]), us(t[1], t[2]), us(t[2], t[3]), "-", us(t[3], t[4]), us(t[0], t[4]), wc, wms);
        }
        w.steps.flush();
    }
    // the clock: an empty pair of stamps, 100 times after 500 ms of pairs
    {
        int wc = 0;
        const auto w0 = Clock::now();
        while (us(w0, Clock::now()) < WARM_UP_MS * 1000.0) {
            const auto a = Clock::now();
            const auto b = Clock::now();
            escape(a);
            escape(b);
            ++wc;
        }
        for (int c = 0; c < TIMED_CALLS; ++c) {
            const auto a = Clock::now();
            const auto b = Clock::now();
            w.clock.row(N, c, us(a, b), wc);
        }
        w.clock.flush();
    }

    // ---- B: the launch control
    const auto launchOnly = [&](const char* name, const auto kernel, const auto& blk) {
        const auto [wc, wms] = warmUp([&](const int) {
            kernel<<<grid, block, 0, cs>>>(blk);
            FKLB_CUDA_CHECK(cudaGetLastError());
        });
        for (int c = 0; c < TIMED_CALLS; ++c) {
            const auto t0 = Clock::now();
            kernel<<<grid, block, 0, cs>>>(blk);
            const auto t1 = Clock::now();
            FKLB_CUDA_CHECK(cudaGetLastError());
            FKLB_CUDA_CHECK(cudaDeviceSynchronize());
            w.launch.row(N, name, c, sizeof(blk), us(t0, t1), wc, wms);
        }
        w.launch.flush();
    };
    {
        ParamBlock<fklParamBytes<N>()> fklSized{};
        ParamBlock<handParamBytes<N>()> handSized{};
        launchOnly("launch_fkl_size", emptyKernel<fklParamBytes<N>()>, fklSized);
        launchOnly("launch_hand_size", emptyKernel<handParamBytes<N>()>, handSized);
    }

    // ---- C: E21's whole-call forms, NVTX outside the clock
    const struct { const char* row; std::function<void(const std::vector<Pos>&)> call; } crows[] = {
        {"fkl", callFkl}, {"hand_cuda", callHand}, {"hand_padded", callHandPadded}};
    for (const auto& r : crows) {
        const auto [wc, wms] = warmUp([&](const int i) { r.call(pos[i % 2]); });
        double sum = 0, mn = 1e300, mx = 0;
        for (int c = 0; c < TIMED_CALLS; ++c) {
            const int s = c % 2;
            const std::string range = std::string("call:") + r.row + ":" + std::to_string(N) + ":P" + std::to_string(s);
            nvtxRangePushA(range.c_str());   // before the clock starts
            const auto t0 = Clock::now();
            r.call(pos[s]);
            const cudaError_t st = cudaDeviceSynchronize();
            const auto t1 = Clock::now();
            nvtxRangePop();                  // after the clock stops
            FKLB_CUDA_CHECK(st);
            const double u = us(t0, t1);
            sum += u;
            mn = std::min(mn, u);
            mx = std::max(mx, u);
            w.calls.row(N, r.row, c, s, u);
        }
        w.calls.flush();
        w.timing.row(N, r.row, r.row == std::string("fkl") ? "-" : "fkl", "ASYMMETRIC", TIMED_CALLS, sum / TIMED_CALLS, mn, mx, wc, wms, 0);
        w.timing.flush();
        std::cout << "N " << N << "  " << r.row << ": whole_call mean " << sum / TIMED_CALLS << " us (min " << mn << ", max " << mx << ")" << std::endl;
    }

    FKLB_CUDA_CHECK(cudaFree(hFrame));
    FKLB_CUDA_CHECK(cudaFree(hOut));
    FKLB_CUDA_CHECK(cudaFree(hOutPadded));
    return true;
}
}  // namespace

int launch() {
    if (const char* wf = std::getenv("E21_WRITE_FRAME")) {
        if (std::ifstream(wf).good()) throw std::runtime_error(std::string(wf) + " exists: nothing is overwritten");
        const std::vector<unsigned char> noise = seededNoise(SRC_W, SRC_H);
        std::ofstream o(wf, std::ios::binary);
        o.write(reinterpret_cast<const char*>(noise.data()), static_cast<std::streamsize>(noise.size()));
        o.close();
        if (!o) throw std::runtime_error(std::string("cannot write ") + wf);
        std::cout << "frame written: " << wf << " " << noise.size() << " bytes, sha256 " << fklb::sha256File(wf) << std::endl;
        return 0;
    }
    const char* framePath = std::getenv("E21_FRAME");
    if (framePath == nullptr) throw std::runtime_error("E21_FRAME (the frame file of the run) is not set");
    const std::array<std::vector<Pos>, 3> P = positionSets();   // before any GPU call
    std::string frameSha;
    const std::vector<unsigned char> frame = readFrame(framePath, frameSha);
    cudaStream_t cs;
    FKLB_CUDA_CHECK(cudaStreamCreate(&cs));
    fk::Stream_<fk::ParArch::GPU_NVIDIA> fkStream(cs);
    const std::string notes = std::string("E21-DIAG host split (cross-library/e21_host_split.cu); frame ") + framePath + " sha256 " + frameSha +
                              "; P0 = E20's table, P1 = P0 + (-7, -5), P2 = P0 + (-3, -2) first; A: steady_clock stamps between the steps of one call "
                              "(fkl_split: views, ops, execute, destroy, sync; hand_split: rects, params, launch, sync), " + std::to_string(TIMED_CALLS) +
                              " calls alternating P0 and P1 after at least 500 ms of untimed calls; B: the host time of the launch of an empty kernel "
                              "with FKL's or hand_cuda's parameter size; C: E21's whole_call (steady_clock around one call plus cudaDeviceSynchronize, "
                              "NVTX range per call pushed before the clock and popped after it) of fkl, hand_cuda and hand_padded";
    fklb::CsvWriter checks("e21_split_checks.csv", "E21-DIAG: the checks",
                           {"n", "positions", "row", "sampling", "max_abs_diff_reference", "tolerance", "ok_reference", "bitwise_with", "bitwise_equal", "ok"}, notes);
    fklb::CsvWriter steps("e21_split_steps.csv", "E21-DIAG A: the stamped steps of every timed call (us)",
                          {"n", "row", "call", "positions", "step1_us", "step2_us", "step3_us", "step4_us", "sync_us", "total_us", "warmup_calls", "warmup_ms"},
                          notes + "; fkl_split steps: 1 views, 2 ops, 3 execute, 4 destroy; hand_split steps: 1 rects, 2 params, 3 launch (and cudaGetLastError), 4 -");
    fklb::CsvWriter clockCsv("e21_split_clock.csv", "E21-DIAG A: the cost of an empty pair of steady_clock stamps (us)", {"n", "pair", "empty_pair_us", "warmup_pairs"}, notes);
    fklb::CsvWriter launchCsv("e21_split_launch.csv", "E21-DIAG B: the host time of one launch of an empty kernel (us)",
                              {"n", "row", "call", "param_bytes", "launch_us", "warmup_calls", "warmup_ms"}, notes);
    fklb::CsvWriter timing("e21_split_timing.csv", "E21-DIAG C: whole_call of E21's fkl and hand_cuda and of hand_padded",
                           {"n", "row", "pair", "sampling", "timed_calls", "mean_us", "min_us", "max_us", "warmup_calls", "warmup_ms", "intermediate_bytes"}, notes);
    fklb::CsvWriter calls("e21_split_calls.csv", "E21-DIAG C: every timed call", {"n", "row", "call", "positions", "whole_call_us"}, notes);
    Writers w{checks, steps, clockCsv, launchCsv, timing, calls};
    bool ok = true;
    for (const int n : CROP_COUNTS) {
        if (!listed("E21_CROPS", std::to_string(n))) continue;
        ok = (n == 10 ? runN<10>(frame, P, cs, fkStream, w) : runN<150>(frame, P, cs, fkStream, w));
        if (!ok) break;
    }
    FKLB_CUDA_CHECK(cudaStreamDestroy(cs));
    if (!ok) {
        std::cerr << "CHECK FAILED (e21_split_checks.csv)" << std::endl;
        return 1;
    }
    std::cout << "E21-DIAG host split: checks passed, timing done" << std::endl;
    return 0;
}
