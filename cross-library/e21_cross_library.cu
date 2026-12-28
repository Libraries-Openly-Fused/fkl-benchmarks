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

// E21 cross-library pre-processing (NVIDIA), the C++ rows. The same sequence in every row of E21, here and in the Python programs of this
// folder (e21_torch.py, e21_jax.py, e21_tvm.py):
//   frame    one 3840 x 2160 8UC3 frame on the GPU: E4's seeded noise (the LCG of E4, E18, E19 and E20, seed 12345; the bytes 31..24,
//            23..16 and 15..8 of every state, row by row), the frame of E19 and E20. The host bytes come from ONE file (E21_FRAME), which
//            every process of a run reads; this program also writes it (E21_WRITE_FRAME) and checks that the file holds exactly the
//            generator's bytes
//   crops    N crops of 280 x 280, N = 10 and 150, at run-time positions: P0 = the first N of E20's table of 150 (crop i, with c = i mod 6,
//            r = (i div 6) mod 5 and k = i div 30, at x = 64 + 600 c + SX[k], y = 64 + 400 r + SY[k], SX = {0, 320, 0, 320, 192},
//            SY = {0, 0, 200, 200, 100}), and P1 = P0 moved by (-7, -5) pixels. The calls alternate P0 and P1, and every call starts
//            from the host integers of its positions: each row builds what it needs from them inside the call. At every N, the FIRST
//            call of every row uses a third set, P2 = P0 moved by (-3, -2), which no check and no timed call uses (the coordinator,
//            2026-12-04: so that torch.compile's graph specialised on the first positions is specialised on P2, whose guards fail for P0
//            and P1; every row does it, for uniformity)
//   each crop: bilinear resize to 224 x 224, RGB to BGR, conversion to float, then multiply by 0.3, subtract {1, 4, 3.2} and divide by
//            {3.2, 0.6, 11.8} (E4's constants, per output channel)
//   output   three float planes per crop: one N x 3 x 224 x 224 tensor (planes contiguous)
// The rows of this program (C++17, nvcc 13.4.3, sm_89). Each library uploads its own copy of the frame before the timing and owns its
// buffers; no row uses an object of another library (the baselines use no FKL object):
//   fkl              E4's fkl_fused at these sizes, the whole-call form of E4: the call builds the N crop views (fk::Ptr2D::crop2D of FKL's
//                    copy of the frame) and every operation (whose constant values exist before the call), and launches ONE kernel:
//                    fk::executeOperations<fk::TransformDPP<GPU_NVIDIA, TF::DISABLED>> (TF::DISABLED is TransformDPP's default) of the
//                    batched read .then(fk::Resize<INTER_LINEAR>) (FKL's default sampling, ASYMMETRIC: source position x * scale), then
//                    fk::VectorReorder<float3, 2, 1, 0>, fk::Mul, fk::Sub, fk::Div and fk::TensorSplit into an fk::Tensor
//   fkl_half_pixel   the same with fk::Resize<INTER_LINEAR, IGNORE_AR, NullType, ResizeSampling::HALF_PIXEL> ((x + 0.5) * scale - 0.5), the
//                    sampling of the Python rows (F.interpolate with align_corners=False, jax.image.resize, TVM's transformed boxes)
//   hand_cuda        E4's hand_roi kernel and its CPU parameter function at these sizes (the output size and the constants are compile-time
//                    constants, as in E4): the call computes, per crop, its pointer into the frame (cudaMallocPitch), its size and pitch and
//                    its resize factors (FKL's formula written out), and launches one kernel with the block FKL launches (32 x 8), one grid
//                    z plane per crop. ASYMMETRIC
//   thrust_per_crop  a hand-written functor (E20's: the crop, FKL's ASYMMETRIC bilinear arithmetic written out, then the swap and the
//                    normalisation, written to the three planes) with Thrust's map idiom: thrust::for_each_n over a counting_iterator,
//                    thrust::cuda::par.on(stream), ONE call per crop. Thrust's default policy waits for the stream after every algorithm
//                    (thrust/system/cuda/detail/for_each.h: cub::DeviceFor::ForEachN, then synchronize_optional), so the call has N host
//                    waits. The frame and the tensor are thrust::device_vector
//   thrust_batch     the same functor for the whole batch: ONE thrust::for_each_n over N x 224 x 224, the functor holding the N crop
//                    positions by value (as FKL's views and hand_roi's __grid_constant__ block hold theirs). One host wait, at the end. Its
//                    CUB kernel has a stack frame of 1,232 bytes per thread at N = 150 and 112 at N = 10 (cuobjdump --dump-resource-usage;
//                    the per-crop functor's kernel: 0)
//   thrust_batch_table  the batch form with the positions in a device table, Thrust's documented idiom for data a functor reads: a
//                    thrust::device_vector<int> of 2 N ints allocated once before the timing; every call fills it from the host integers
//                    (a std::vector made in the call, then thrust::copy, a host-to-device copy) and calls ONE thrust::for_each_n over
//                    N x 224 x 224 with a functor that holds the table's raw pointer (thrust::raw_pointer_cast). The same default policy
// The two library rows of E4 (E21-OCV-NPP, the coordinator's brief of 2026-12-21, Oscar's order): E4's calls
// (opencv-cuda/batched-preprocessing/e4_preprocessing.cu, opencv_percrop and npp), unchanged; only the geometry (E21's 280 x 280 crops at
// run-time positions, resized to 224 x 224) and the output size change. E4's output layout is E21's (N x 3 planes, contiguous). Each crops
// its own way, as in E4: OpenCV with a GpuMat ROI, NPP with a pointer into its frame
//   opencv_percrop   OpenCV-CUDA, every operation per crop (OpenCV has no batched interface for this chain), E4's 7 calls per crop on E4's
//                    intermediates (GpuMats allocated once before the timing): the crop's ROI of OpenCV's copy of the frame (GpuMat::upload)
//                    made in the call, convertTo (CV_32FC3), cv::cuda::resize (INTER_LINEAR: ASYMMETRIC, as E4 states), multiply (0.3),
//                    cvtColor (RGB to BGR), subtract, divide, split into the crop's three planes of ONE continuous GpuMat (N x 3 x 224 rows
//                    of 224 floats; its plane views are set up once, as in E4: they depend only on the layout of the output). On
//                    OpenCV's cv::cuda::Stream wrapping the program's stream (cv::cuda::StreamAccessor::wrapStream)
//   npp              NPP, E4's form: per crop nppiConvert_8u32f_C3R_Ctx from the crop in NPP's copy of the frame (cudaMallocPitch; the
//                    source pointer is computed in the call from the host position) into a crop stack; ONE
//                    nppiResizeBatch_32f_C3R_Advanced_Ctx (NPPI_INTER_LINEAR: HALF_PIXEL, as E4 states) for the batch into stack A; then
//                    per crop nppiSwapChannels_32f_C3R_Ctx (RGB to BGR), nppiMulC, nppiSubC, nppiDivC (_32f_C3R_Ctx), ping-ponging between
//                    stacks A and B, and nppiCopy_32f_C3P3R_Ctx into the crop's three planes of NPP's output (cudaMalloc). The batched
//                    resize's descriptors (source and destination image descriptors and ROIs, in device memory) are built and uploaded
//                    ONCE before the timing, as in E4 (opencv-cuda/batched-preprocessing/e4_preprocessing.cu lines 542-568 at 721c9c9):
//                    they point only at NPP's own crop stack and stack A with full-image ROIs, so they do not depend on the crop
//                    positions, which enter every call through the per-crop source pointer of nppiConvert (E4 lines 575-580). The NPP
//                    stream context is filled field by field as E4 does (CUDA 13 has no nppGetStreamContext)
// The pairs (same sampling): hand_cuda, thrust_per_crop, thrust_batch, thrust_batch_table and opencv_percrop with fkl; npp with
// fkl_half_pixel (E4's pairs); the Python rows with fkl_half_pixel.
//
// The checks (e21_cpp_checks.csv), for every N and for P0 and P1, before the timing of that N: every row's output buffer is filled with
// 0xFF bytes (a NaN), the row is called once, its output is read back and compared with the scalar double-precision host reference of its
// own sampling (fklb::resizeBilinear of common/resize_reference.h and the chain in double, E4's reference): max |output - reference| <=
// TOLERANCE (1e-4, E4's) passes. Every row of this program is checked; one that fails stops the program before any timing (exit 1). The
// largest difference from the reference of the other sampling is written too (informational: it shows that the check tells the samplings
// apart). Every crop of P0 and P1 lies inside the frame (checked before any GPU call).
// The check pass (E21_DUMP_DIR=<folder>): the checks, then every row's output for N, P0 and P1 written to <folder>/<row>_N<N>_P<p>.f32
// (float32, little endian, N x 3 x 224 x 224) with its sha256 in e21_cpp_dump.csv; nothing is timed. The pair comparison is
// e21_compare_outputs.py.
// The timing (e21_cpp_timing.csv, every call in e21_cpp_calls.csv and, in the format of all the experiments (common/repetitions_csv.h), in
// e21_cross_library_repetitions.csv), for every N after its checks, the rows in the order fkl,
// fkl_half_pixel, hand_cuda, thrust_per_crop, thrust_batch, thrust_batch_table, opencv_percrop, npp (the two library rows last, so that
// the order of the other rows is the order of the E21 record):
//   warm-up      untimed calls of the row itself, alternating P0 and P1, each followed by cudaDeviceSynchronize, for at least WARM_UP_MS
//                (500 ms)
//   whole_call   TIMED_CALLS (20; 5 starts of the program make the 100 repetitions of a row) calls alternating P0 and P1 (P0 first): the host steady clock around ONE call plus cudaDeviceSynchronize;
//                the mean, the minimum and the maximum. Every timed call is inside an NVTX range "call:<row>:<N>:P<p>" that is pushed
//                BEFORE the clock starts and popped AFTER it stops (for the nsys runs: e21_nsys_calls.py)
// The rows fkl, fkl_half_pixel, hand_cuda and the Thrust rows use no intermediate buffer (intermediate_bytes 0 by construction). The
// library rows allocate E4's intermediates before the timing, and intermediate_bytes is E4's tally of them: opencv_percrop the float
// crop and the three resized images (step x rows each); npp the crop stack, the two stacks (pitch x rows each) and the descriptors.
//   E21_FRAME=<file>           the frame (required unless E21_WRITE_FRAME); E21_FRAME_SHA256: the sha256 it must have (optional)
//   E21_WRITE_FRAME=<file>     write the frame to <file> (a new file) and print its sha256; nothing else
//   E21_CROPS=10,150           only these N (default both, in that order); E21_ONLY=a,b: only these rows
//   E21_DUMP_DIR=<folder>      the check pass (above); E21_NO_TIMING=1: the checks only
#include <common/main.h>
#include <common/csv_writer.h>
#include <common/nan_safe.h>
#include <common/repetitions_csv.h>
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

#include <opencv2/core.hpp>
#include <opencv2/core/cuda.hpp>
#include <opencv2/core/cuda_stream_accessor.hpp>
#include <opencv2/cudaarithm.hpp>
#include <opencv2/cudaimgproc.hpp>
#include <opencv2/cudawarping.hpp>

#include <npp.h>

#include <thrust/copy.h>
#include <thrust/device_vector.h>
#include <thrust/for_each.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/system/cuda/execution_policy.h>
#include <thrust/version.h>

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
#include <memory>
#include <stdexcept>
#include <sstream>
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
constexpr int TIMED_CALLS = fklb::REPETITIONS;   // in one start of the program
constexpr double WARM_UP_MS = 500;
const std::vector<int> CROP_COUNTS = {10, 150};
const std::vector<std::string> ROWS = {"fkl", "fkl_half_pixel", "hand_cuda", "thrust_per_crop", "thrust_batch", "thrust_batch_table", "opencv_percrop", "npp"};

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

// ---- hand_cuda: E4's hand_roi kernel and its CPU function (opencv-cuda/batched-preprocessing/e4_preprocessing.cu), with the output size
// of E21. Plain C++ and the CUDA runtime, no type or call of any library.
static_assert(fk::getDefaultBlockSize(OUT, OUT).x == 32 && fk::getDefaultBlockSize(OUT, OUT).y == 8,
              "hand_cuda is launched with the block FKL launches for an output image (compile-time check only)");
constexpr float SUB_X = SUBV[0], SUB_Y = SUBV[1], SUB_Z = SUBV[2];
constexpr float DIV_X = DIVV[0], DIV_Y = DIVV[1], DIV_Z = DIVV[2];

__device__ __forceinline__ float3 loadPixel(const unsigned char* base, const size_t pitch, const int x, const int y) {
    const uchar3 p = *reinterpret_cast<const uchar3*>(base + y * pitch + x * sizeof(uchar3));
    return make_float3(static_cast<float>(p.x), static_cast<float>(p.y), static_cast<float>(p.z));
}

// resize (bilinear, ASYMMETRIC: the arithmetic of fk::InterpolateComplete) -> reorder -> * alpha -> - sub -> / div -> planar write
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
    // RGB to BGR, then the three operations, each on the three channels
    const float o0 = ((v.z * ALPHA) - SUB_X) / DIV_X;
    const float o1 = ((v.y * ALPHA) - SUB_Y) / DIV_Y;
    const float o2 = ((v.x * ALPHA) - SUB_Z) / DIV_Z;
    float* const plane = reinterpret_cast<float*>(reinterpret_cast<char*>(tensor) + z * imageStride + y * pitch) + x;
    plane[0] = o0;
    plane[channelPixels] = o1;
    plane[2 * channelPixels] = o2;
}

// a crop as a detector gives it: the top-left corner and the size, in pixels of the frame
struct CropRect {
    int x, y, width, height;
};

// the parameter block of hand_roi: per crop, its pointer into the frame, its width, height and pitch, and its resize factors (32 bytes per crop)
template <int BATCH>
struct CropRois {
    struct Crop { const unsigned char* data; unsigned int width, height, pitch; float fx, fy; };
    Crop crop[BATCH];
};

// The CPU function of hand_roi: for every crop rectangle of this image, the crop's pointer into the frame (3 bytes per pixel), its width, height and pitch, and
// its resize factors, written into the parameter block. The factors are FKL's per-crop formula written out: the ratio of the output size to the crop size in
// double, then its inverse as a float.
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

// ---- The Thrust rows: E20's single pass written by hand (FKL's ASYMMETRIC bilinear arithmetic: the source position is the pixel times the
// factor, in float; its four neighbours, the second ones not beyond the last pixel of the crop; the four products in FKL's order), then
// the swap and the normalisation of the sequence, written to the three planes of the crop's image in the tensor. The frame is contiguous
// (3 bytes per pixel, SRC_W pixels per row, no padding).
// The factors as fk::Resize::build computes them: the reciprocal, in double, of the resized size over the crop size, then as a float
constexpr float FACTOR = static_cast<float>(1.0 / (static_cast<double>(OUT) / static_cast<double>(CROP)));

__host__ __device__ inline void pixelToPlanes(const unsigned char* crop, float* image, const int k) {
    const int x = k % OUT, y = k / OUT;
    const float srcX = x * FACTOR, srcY = y * FACTOR;
    const int x1 = static_cast<int>(floorf(srcX)), y1 = static_cast<int>(floorf(srcY));
    const int x2 = x1 + 1, y2 = y1 + 1;
    const int x2Read = x2 < CROP - 1 ? x2 : CROP - 1, y2Read = y2 < CROP - 1 ? y2 : CROP - 1;
    const unsigned char* p00 = crop + (static_cast<long long>(y1) * SRC_W + x1) * 3;
    const unsigned char* p10 = crop + (static_cast<long long>(y1) * SRC_W + x2Read) * 3;
    const unsigned char* p01 = crop + (static_cast<long long>(y2Read) * SRC_W + x1) * 3;
    const unsigned char* p11 = crop + (static_cast<long long>(y2Read) * SRC_W + x2Read) * 3;
    const float w00 = (x2 - srcX) * (y2 - srcY), w10 = (srcX - x1) * (y2 - srcY), w01 = (x2 - srcX) * (srcY - y1), w11 = (srcX - x1) * (srcY - y1);
    float v[3];
    for (int c = 0; c < 3; ++c) v[c] = (p00[c] * w00) + (p10[c] * w10) + (p01[c] * w01) + (p11[c] * w11);
    // RGB to BGR: output channel o is source channel 2 - o; then * alpha, - sub, / div of the output channel (the scalar constants: a
    // constexpr array cannot be indexed in device code)
    image[k] = ((v[2] * ALPHA) - SUB_X) / DIV_X;
    image[OUT_PIXELS + k] = ((v[1] * ALPHA) - SUB_Y) / DIV_Y;
    image[2 * OUT_PIXELS + k] = ((v[0] * ALPHA) - SUB_Z) / DIV_Z;
}

// thrust_per_crop: resized pixel k of one crop
struct CropToTensor {
    const unsigned char* crop;   // the first byte of the crop in the frame
    float* image;                // the first float of the crop's image in the tensor (its three planes)
    __device__ void operator()(const int k) const { pixelToPlanes(crop, image, k); }
};

// thrust_batch: element k of the batch is resized pixel k mod OUT_PIXELS of crop k div OUT_PIXELS; the functor holds the N positions
template <int N>
struct BatchToTensor {
    const unsigned char* frame;
    float* tensor;
    int x[N], y[N];
    __device__ void operator()(const int k) const {
        const int n = k / OUT_PIXELS;
        pixelToPlanes(frame + (static_cast<long long>(y[n]) * SRC_W + x[n]) * 3, tensor + static_cast<long long>(n) * 3 * OUT_PIXELS, k - n * OUT_PIXELS);
    }
};

// thrust_batch_table: the same, with the positions read from a device table (x, y of crop n at 2 n and 2 n + 1)
struct TableToTensor {
    const unsigned char* frame;
    float* tensor;
    const int* table;
    __device__ void operator()(const int k) const {
        const int n = k / OUT_PIXELS;
        pixelToPlanes(frame + (static_cast<long long>(table[2 * n + 1]) * SRC_W + table[2 * n]) * 3, tensor + static_cast<long long>(n) * 3 * OUT_PIXELS,
                      k - n * OUT_PIXELS);
    }
};

// ---- The host reference: the scalar bilinear resize in double of every crop (its own sampling), then the chain in double, in the layout of the tensor
std::vector<double> reference(const std::vector<unsigned char>& frame, const std::vector<Pos>& pos, const int n, const fklb::ResizeSampling sampling) {
    std::vector<double> ref(static_cast<size_t>(n) * 3 * OUT_PIXELS);
    std::vector<double> resized(static_cast<size_t>(OUT_PIXELS) * 3);
    for (int i = 0; i < n; ++i) {
        const unsigned char* base = frame.data() + (static_cast<size_t>(pos[i].y) * SRC_W + pos[i].x) * 3;
        fklb::resizeBilinear<unsigned char>(base, static_cast<size_t>(SRC_W) * 3, CROP, CROP, 3, OUT, OUT, sampling, resized.data());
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

const char* samplingName(const fklb::ResizeSampling s) { return s == fklb::ResizeSampling::ASYMMETRIC ? "ASYMMETRIC" : "HALF_PIXEL"; }

// The OpenCV and NPP versions for the CSV notes: OpenCV's CV_VERSION and the lines of cv::getBuildInformation() that say which CUDA it was
// built with; NPP's header version and the version of the library loaded at run time (nppGetLibVersion)
std::string libraryVersions() {
    std::string cv = std::string("OpenCV ") + CV_VERSION;
    std::istringstream in(cv::getBuildInformation());
    std::string line;
    while (std::getline(in, line)) {
        const auto first = line.find_first_not_of(' ');
        if (first == std::string::npos) continue;
        line = line.substr(first);
        for (const char* key : {"Version control:", "NVIDIA CUDA:", "NVIDIA GPU arch:", "NVIDIA PTX archs:"}) {
            if (line.rfind(key, 0) == 0) {
                std::string v = line.substr(std::string(key).size());
                const auto f = v.find_first_not_of(' ');
                cv += std::string(", ") + key + " " + (f == std::string::npos ? std::string("(empty)") : v.substr(f));
            }
        }
    }
    const NppLibraryVersion* lib = nppGetLibVersion();
    return cv + " (cv::getBuildInformation); NPP headers " + std::to_string(NPP_VER_MAJOR) + "." + std::to_string(NPP_VER_MINOR) + "." + std::to_string(NPP_VER_PATCH) +
           "." + std::to_string(NPP_VER_BUILD) + ", NPP library loaded " + std::to_string(lib->major) + "." + std::to_string(lib->minor) + "." + std::to_string(lib->build) +
           " (nppGetLibVersion)";
}

struct Row {
    std::string name, pair;
    fklb::ResizeSampling sampling;
    std::function<void(const std::vector<Pos>&)> call;   // the timed call: from the host positions to the output, enqueued (thrust_per_crop also waits)
    float* out;                                           // the row's output tensor in device memory (N x 3 x OUT x OUT floats)
    size_t intermediateBytes = 0;                         // the intermediates the row allocates besides its frame and its output (E4's tally)
};

struct Writers {
    fklb::CsvWriter& checks;
    fklb::CsvWriter& timing;
    fklb::CsvWriter& calls;
    fklb::CsvWriter* dump;
    fklb::RepetitionsCsv& repetitions;
};

using Clock = std::chrono::steady_clock;
double microseconds(const Clock::time_point a, const Clock::time_point b) { return std::chrono::duration<double, std::micro>(b - a).count(); }

template <int N>
bool runN(const std::vector<unsigned char>& frame, const std::array<std::vector<Pos>, 3>& P, cudaStream_t cs, fk::Stream_<fk::ParArch::GPU_NVIDIA>& fkStream,
          Writers& w, const char* dumpDir, const bool timing) {
    const size_t outElems = static_cast<size_t>(N) * 3 * OUT_PIXELS, outBytes = outElems * sizeof(float);
    const size_t hostRow = static_cast<size_t>(SRC_W) * 3;
    std::vector<Row> rows;

    // ---- FKL: its own copy of the frame (fk::Ptr2D) and its own output (fk::Tensor)
    fk::Ptr2D<uchar3> fkFrame(SRC_W, SRC_H);
    FKLB_CUDA_CHECK(cudaMemcpy2D(fkFrame.ptr().data, fkFrame.ptr().dims.pitch, frame.data(), hostRow, hostRow, SRC_H, cudaMemcpyHostToDevice));
    fk::Tensor<float> fkTensor(OUT, OUT, N, 3);
    if (fkTensor.ptr().dims.pitch != static_cast<size_t>(OUT) * sizeof(float)) {
        throw std::runtime_error("the rows of the FKL tensor are padded (pitch " + std::to_string(fkTensor.ptr().dims.pitch) + "), fk::TensorSplit assumes they are not");
    }
    // The timed calls (E4's fkl_fused): the crop views, the read and every operation are built in the call from the host positions
    rows.push_back({"fkl", "", fklb::ResizeSampling::ASYMMETRIC, [&](const std::vector<Pos>& p) {
        std::array<fk::Ptr2D<uchar3>, N> crops;
        for (int i = 0; i < N; ++i) crops[i] = fkFrame.crop2D(fk::Rect(p[i].x, p[i].y, CROP, CROP));
        fk::executeOperations<fk::TransformDPP<fk::ParArch::GPU_NVIDIA, fk::TF::DISABLED>>(fkStream,
            fk::PerThreadRead<fk::ND::_2D, uchar3>::build(crops).then(fk::Resize<fk::InterpolationType::INTER_LINEAR>::build(fk::Size(OUT, OUT))),
            fk::VectorReorder<float3, 2, 1, 0>::build(), fk::Mul<float3>::build(make_float3(ALPHA, ALPHA, ALPHA)),
            fk::Sub<float3>::build(make_float3(SUBV[0], SUBV[1], SUBV[2])), fk::Div<float3>::build(make_float3(DIVV[0], DIVV[1], DIVV[2])),
            fk::TensorSplit<float3>::build(fkTensor.ptr()));
    }, fkTensor.ptr().data});
    // (end of the timed call)
    rows.push_back({"fkl_half_pixel", "", fklb::ResizeSampling::HALF_PIXEL, [&](const std::vector<Pos>& p) {
        std::array<fk::Ptr2D<uchar3>, N> crops;
        for (int i = 0; i < N; ++i) crops[i] = fkFrame.crop2D(fk::Rect(p[i].x, p[i].y, CROP, CROP));
        fk::executeOperations<fk::TransformDPP<fk::ParArch::GPU_NVIDIA, fk::TF::DISABLED>>(fkStream,
            fk::PerThreadRead<fk::ND::_2D, uchar3>::build(crops).then(
                fk::Resize<fk::InterpolationType::INTER_LINEAR, fk::AspectRatio::IGNORE_AR, NullType, fk::ResizeSampling::HALF_PIXEL>::build(fk::Size(OUT, OUT))),
            fk::VectorReorder<float3, 2, 1, 0>::build(), fk::Mul<float3>::build(make_float3(ALPHA, ALPHA, ALPHA)),
            fk::Sub<float3>::build(make_float3(SUBV[0], SUBV[1], SUBV[2])), fk::Div<float3>::build(make_float3(DIVV[0], DIVV[1], DIVV[2])),
            fk::TensorSplit<float3>::build(fkTensor.ptr()));
    }, fkTensor.ptr().data});
    // (end of the timed call)

    // ---- hand_cuda: its own copy of the frame (cudaMallocPitch) and its own output (cudaMalloc); no FKL object
    unsigned char* hFrame = nullptr;
    size_t hPitch = 0;
    FKLB_CUDA_CHECK(cudaMallocPitch(reinterpret_cast<void**>(&hFrame), &hPitch, hostRow, SRC_H));
    FKLB_CUDA_CHECK(cudaMemcpy2D(hFrame, hPitch, frame.data(), hostRow, hostRow, SRC_H, cudaMemcpyHostToDevice));
    float* hOut = nullptr;
    FKLB_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&hOut), outBytes));
    const size_t hOutPitch = static_cast<size_t>(OUT) * sizeof(float), hImageStride = hOutPitch * OUT * 3;
    const dim3 block(32, 8);
    const dim3 grid((OUT + block.x - 1) / block.x, (OUT + block.y - 1) / block.y, N);
    rows.push_back({"hand_cuda", "fkl", fklb::ResizeSampling::ASYMMETRIC, [&](const std::vector<Pos>& p) {
        std::array<CropRect, N> rects;
        for (int i = 0; i < N; ++i) rects[i] = {p[i].x, p[i].y, CROP, CROP};
        CropRois<N> rois;
        handRoiParameters<N>(hFrame, hPitch, rects, rois);
        handPreprocRoi<N><<<grid, block, 0, cs>>>(rois, hOut, hOutPitch, hImageStride);
        FKLB_CUDA_CHECK(cudaGetLastError());
    }, hOut});
    // (end of the timed call)

    // ---- Thrust: its own copy of the frame and its own output, thrust::device_vector (contiguous); no FKL object
    thrust::device_vector<unsigned char> tFrame(frame.begin(), frame.end());
    thrust::device_vector<float> tOutPerCrop(outElems), tOutBatch(outElems), tOutTable(outElems);
    thrust::device_vector<int> tTable(2 * N);   // thrust_batch_table's positions: allocated once, filled in every call
    const unsigned char* tf = thrust::raw_pointer_cast(tFrame.data());
    float* tPerCrop = thrust::raw_pointer_cast(tOutPerCrop.data());
    float* tBatch = thrust::raw_pointer_cast(tOutBatch.data());
    float* tTab = thrust::raw_pointer_cast(tOutTable.data());
    rows.push_back({"thrust_per_crop", "fkl", fklb::ResizeSampling::ASYMMETRIC, [&](const std::vector<Pos>& p) {
        for (int i = 0; i < N; ++i) {
            const CropToTensor f{tf + (static_cast<size_t>(p[i].y) * SRC_W + p[i].x) * 3, tPerCrop + static_cast<size_t>(i) * 3 * OUT_PIXELS};
            thrust::for_each_n(thrust::cuda::par.on(cs), thrust::counting_iterator<int>(0), OUT_PIXELS, f);
        }
    }, tPerCrop});
    // (end of the timed call)
    rows.push_back({"thrust_batch", "fkl", fklb::ResizeSampling::ASYMMETRIC, [&](const std::vector<Pos>& p) {
        BatchToTensor<N> f;
        f.frame = tf;
        f.tensor = tBatch;
        for (int i = 0; i < N; ++i) {
            f.x[i] = p[i].x;
            f.y[i] = p[i].y;
        }
        thrust::for_each_n(thrust::cuda::par.on(cs), thrust::counting_iterator<int>(0), N * OUT_PIXELS, f);
    }, tBatch});
    // (end of the timed call)
    rows.push_back({"thrust_batch_table", "fkl", fklb::ResizeSampling::ASYMMETRIC, [&](const std::vector<Pos>& p) {
        std::vector<int> h(2 * N);
        for (int i = 0; i < N; ++i) {
            h[2 * i] = p[i].x;
            h[2 * i + 1] = p[i].y;
        }
        thrust::copy(h.begin(), h.end(), tTable.begin());   // the upload of the positions
        const TableToTensor f{tf, tTab, thrust::raw_pointer_cast(tTable.data())};
        thrust::for_each_n(thrust::cuda::par.on(cs), thrust::counting_iterator<int>(0), N * OUT_PIXELS, f);
    }, tTab});
    // (end of the timed call)

    // ---- opencv_percrop: E4's OpenCV-CUDA per-crop form. Its own copy of the frame (GpuMat::upload) and its own output (one continuous
    // GpuMat, N x 3 planes of OUT rows); no FKL object
    cv::cuda::Stream cvs = cv::cuda::StreamAccessor::wrapStream(cs);
    cv::cuda::GpuMat cvSrc;
    cvSrc.upload(cv::Mat(SRC_H, SRC_W, CV_8UC3, const_cast<unsigned char*>(frame.data())));
    cv::cuda::GpuMat cvOut;
    cv::cuda::createContinuous(N * 3 * OUT, OUT, CV_32F, cvOut);
    if (!cvOut.isContinuous() || cvOut.step != static_cast<size_t>(OUT) * sizeof(float)) throw std::runtime_error("OpenCV's output GpuMat is not dense");
    // the plane views of the output are set up once: they depend only on the layout of the output, not on the crops (E4)
    std::vector<std::array<cv::cuda::GpuMat, 3>> cvPlanes(N);
    for (int i = 0; i < N; ++i) {
        for (int c = 0; c < 3; ++c) cvPlanes[i][c] = cvOut.rowRange((i * 3 + c) * OUT, (i * 3 + c + 1) * OUT);
    }
    const cv::Scalar cvAlpha(ALPHA, ALPHA, ALPHA), cvSub(SUBV[0], SUBV[1], SUBV[2]), cvDiv(DIVV[0], DIVV[1], DIVV[2]);
    const cv::Size cvOutSize(OUT, OUT);
    // E4's intermediates, allocated once: the float crop and three resized images
    cv::cuda::GpuMat cvF32(CROP, CROP, CV_32FC3), cvRs(cvOutSize, CV_32FC3), cvA(cvOutSize, CV_32FC3), cvB(cvOutSize, CV_32FC3);
    const size_t cvTally = cvF32.step * cvF32.rows + (cvRs.step * cvRs.rows) * 3;
    rows.push_back({"opencv_percrop", "fkl", fklb::ResizeSampling::ASYMMETRIC, [&](const std::vector<Pos>& p) {
        for (int i = 0; i < N; ++i) {
            const cv::cuda::GpuMat roi = cvSrc(cv::Rect(p[i].x, p[i].y, CROP, CROP));
            roi.convertTo(cvF32, CV_32FC3, 1.0, cvs);
            cv::cuda::resize(cvF32, cvRs, cvOutSize, 0., 0., cv::INTER_LINEAR, cvs);
            cv::cuda::multiply(cvRs, cvAlpha, cvA, 1.0, -1, cvs);
            cv::cuda::cvtColor(cvA, cvB, cv::COLOR_RGB2BGR, 0, cvs);
            cv::cuda::subtract(cvB, cvSub, cvA, cv::noArray(), -1, cvs);
            cv::cuda::divide(cvA, cvDiv, cvB, 1.0, -1, cvs);
            cv::cuda::split(cvB, cvPlanes[i].data(), cvs);
        }
    }, reinterpret_cast<float*>(cvOut.data), cvTally});
    // (end of the timed call)

    // ---- npp: E4's NPP form. Its own copy of the frame (cudaMallocPitch) and its own output (cudaMalloc); per-crop conversion, one batched
    // resize, per-crop arithmetic and split, the intermediates ping-ponging between two stacks. The NPP stream context, filled field by field
    // from the device properties and the stream's flags (CUDA 13 has no nppGetStreamContext), as in E4
    int device = 0;
    FKLB_CUDA_CHECK(cudaGetDevice(&device));
    cudaDeviceProp props;
    FKLB_CUDA_CHECK(cudaGetDeviceProperties(&props, device));
    NppStreamContext ctx{};
    ctx.hStream = cs;
    ctx.nCudaDeviceId = device;
    ctx.nMultiProcessorCount = props.multiProcessorCount;
    ctx.nMaxThreadsPerMultiProcessor = props.maxThreadsPerMultiProcessor;
    ctx.nMaxThreadsPerBlock = props.maxThreadsPerBlock;
    ctx.nSharedMemPerBlock = props.sharedMemPerBlock;
    ctx.nCudaDevAttrComputeCapabilityMajor = props.major;
    ctx.nCudaDevAttrComputeCapabilityMinor = props.minor;
    FKLB_CUDA_CHECK(cudaStreamGetFlags(cs, &ctx.nStreamFlags));
    Npp8u* nppSrc = nullptr;
    size_t nppSrcStep = 0;
    FKLB_CUDA_CHECK(cudaMallocPitch(reinterpret_cast<void**>(&nppSrc), &nppSrcStep, hostRow, SRC_H));
    FKLB_CUDA_CHECK(cudaMemcpy2D(nppSrc, nppSrcStep, frame.data(), hostRow, hostRow, SRC_H, cudaMemcpyHostToDevice));
    Npp32f* nppOut = nullptr;
    FKLB_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&nppOut), outBytes));
    // the crop stack and the two ping-pong stacks: one cudaMallocPitch image each, image i of a stack starting at row i * (image height)
    Npp8u *cropStack = nullptr, *stackA = nullptr, *stackB = nullptr;
    size_t cropStep = 0, upStep = 0, upStepB = 0;
    FKLB_CUDA_CHECK(cudaMallocPitch(reinterpret_cast<void**>(&cropStack), &cropStep, static_cast<size_t>(CROP) * 3 * sizeof(Npp32f), static_cast<size_t>(N) * CROP));
    FKLB_CUDA_CHECK(cudaMallocPitch(reinterpret_cast<void**>(&stackA), &upStep, static_cast<size_t>(OUT) * 3 * sizeof(Npp32f), static_cast<size_t>(N) * OUT));
    FKLB_CUDA_CHECK(cudaMallocPitch(reinterpret_cast<void**>(&stackB), &upStepB, static_cast<size_t>(OUT) * 3 * sizeof(Npp32f), static_cast<size_t>(N) * OUT));
    if (upStepB != upStep) throw std::runtime_error("cudaMallocPitch returned different steps for the two stacks");
    const NppiSize cropSize{CROP, CROP}, upSize{OUT, OUT};
    // NPP's batched-resize descriptors, set up once (E4): they point only at NPP's own crop stack and stack A, with full-image ROIs, so they
    // do not depend on where the crops are in the frame
    NppiImageDescriptor *dSrc = nullptr, *dDst = nullptr;
    NppiResizeBatchROI_Advanced* dRoi = nullptr;
    FKLB_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&dSrc), sizeof(NppiImageDescriptor) * N));
    FKLB_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&dDst), sizeof(NppiImageDescriptor) * N));
    FKLB_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&dRoi), sizeof(NppiResizeBatchROI_Advanced) * N));
    const size_t descriptorBytes = (2 * sizeof(NppiImageDescriptor) + sizeof(NppiResizeBatchROI_Advanced)) * N;
    {
        std::vector<NppiImageDescriptor> hSrc(N), hDst(N);
        std::vector<NppiResizeBatchROI_Advanced> hRoi(N);
        for (int i = 0; i < N; ++i) {
            hSrc[i].pData = cropStack + static_cast<size_t>(i) * CROP * cropStep;
            hSrc[i].nStep = static_cast<int>(cropStep);
            hSrc[i].oSize = cropSize;
            hDst[i].pData = stackA + static_cast<size_t>(i) * OUT * upStep;
            hDst[i].nStep = static_cast<int>(upStep);
            hDst[i].oSize = upSize;
            hRoi[i].oSrcRectROI = NppiRect{0, 0, CROP, CROP};
            hRoi[i].oDstRectROI = NppiRect{0, 0, OUT, OUT};
        }
        FKLB_CUDA_CHECK(cudaMemcpyAsync(dSrc, hSrc.data(), sizeof(NppiImageDescriptor) * N, cudaMemcpyHostToDevice, cs));
        FKLB_CUDA_CHECK(cudaMemcpyAsync(dDst, hDst.data(), sizeof(NppiImageDescriptor) * N, cudaMemcpyHostToDevice, cs));
        FKLB_CUDA_CHECK(cudaMemcpyAsync(dRoi, hRoi.data(), sizeof(NppiResizeBatchROI_Advanced) * N, cudaMemcpyHostToDevice, cs));
        FKLB_CUDA_CHECK(cudaStreamSynchronize(cs));   // the host vectors go out of scope here
    }
    const size_t nppTally = cropStep * N * CROP + 2 * upStep * N * OUT + descriptorBytes;
    const int nppOrder[3] = {2, 1, 0};
    const Npp32f nppMul[3] = {ALPHA, ALPHA, ALPHA}, nppSub[3] = {SUBV[0], SUBV[1], SUBV[2]}, nppDiv[3] = {DIVV[0], DIVV[1], DIVV[2]};
    const int stepUp = static_cast<int>(upStep);
    rows.push_back({"npp", "fkl_half_pixel", fklb::ResizeSampling::HALF_PIXEL, [&](const std::vector<Pos>& p) {
        for (int i = 0; i < N; ++i) {
            const Npp8u* srcCrop = nppSrc + static_cast<size_t>(p[i].y) * nppSrcStep + static_cast<size_t>(p[i].x) * 3;
            Npp32f* const crop = reinterpret_cast<Npp32f*>(cropStack + static_cast<size_t>(i) * CROP * cropStep);
            FKLB_NPP_CHECK(nppiConvert_8u32f_C3R_Ctx(srcCrop, static_cast<int>(nppSrcStep), crop, static_cast<int>(cropStep), cropSize, ctx));
        }
        FKLB_NPP_CHECK(nppiResizeBatch_32f_C3R_Advanced_Ctx(OUT, OUT, dSrc, dDst, dRoi, N, NPPI_INTER_LINEAR, ctx));
        for (int i = 0; i < N; ++i) {
            Npp32f* const planesOut[3] = {nppOut + (static_cast<size_t>(i) * 3 + 0) * OUT_PIXELS, nppOut + (static_cast<size_t>(i) * 3 + 1) * OUT_PIXELS,
                                          nppOut + (static_cast<size_t>(i) * 3 + 2) * OUT_PIXELS};
            Npp32f* const a = reinterpret_cast<Npp32f*>(stackA + static_cast<size_t>(i) * OUT * upStep);
            Npp32f* const b = reinterpret_cast<Npp32f*>(stackB + static_cast<size_t>(i) * OUT * upStep);
            FKLB_NPP_CHECK(nppiSwapChannels_32f_C3R_Ctx(a, stepUp, b, stepUp, upSize, nppOrder, ctx));
            FKLB_NPP_CHECK(nppiMulC_32f_C3R_Ctx(b, stepUp, nppMul, a, stepUp, upSize, ctx));
            FKLB_NPP_CHECK(nppiSubC_32f_C3R_Ctx(a, stepUp, nppSub, b, stepUp, upSize, ctx));
            FKLB_NPP_CHECK(nppiDivC_32f_C3R_Ctx(b, stepUp, nppDiv, a, stepUp, upSize, ctx));
            FKLB_NPP_CHECK(nppiCopy_32f_C3P3R_Ctx(a, stepUp, planesOut, OUT * static_cast<int>(sizeof(Npp32f)), upSize, ctx));
        }
    }, nppOut, nppTally});
    // (end of the timed call)
    FKLB_CUDA_CHECK(cudaDeviceSynchronize());   // every upload is done before the first call

    // ---- The first call of every row at this N: P2, not checked and not timed
    {
        const std::vector<Pos> first(P[2].begin(), P[2].begin() + N);
        for (const Row& r : rows) {
            if (!listed("E21_ONLY", r.name)) continue;
            r.call(first);
            FKLB_CUDA_CHECK(cudaDeviceSynchronize());
        }
    }

    // ---- The checks, for P0 and P1, before any timing of this N
    bool ok = true;
    std::vector<float> host(outElems);
    for (int s = 0; s < 2; ++s) {
        const std::vector<Pos> pos(P[s].begin(), P[s].begin() + N);
        const std::vector<double> refAsym = reference(frame, pos, N, fklb::ResizeSampling::ASYMMETRIC);
        const std::vector<double> refHalf = reference(frame, pos, N, fklb::ResizeSampling::HALF_PIXEL);
        for (const Row& r : rows) {
            if (!listed("E21_ONLY", r.name)) continue;
            FKLB_CUDA_CHECK(cudaMemset(r.out, 0xFF, outBytes));
            FKLB_CUDA_CHECK(cudaDeviceSynchronize());
            r.call(pos);
            FKLB_CUDA_CHECK(cudaDeviceSynchronize());
            FKLB_CUDA_CHECK(cudaMemcpy(host.data(), r.out, outBytes, cudaMemcpyDeviceToHost));
            const bool asym = r.sampling == fklb::ResizeSampling::ASYMMETRIC;
            const double eOwn = maxAbsDiff(host, asym ? refAsym : refHalf), eOther = maxAbsDiff(host, asym ? refHalf : refAsym);
            const bool pass = eOwn <= TOLERANCE;
            ok = ok && pass;
            w.checks.row(N, s, r.name, samplingName(r.sampling), eOwn, TOLERANCE, pass ? "yes" : "no", eOther);
            w.checks.flush();
            std::cout << "N " << N << " P" << s << "  " << r.name << " (" << samplingName(r.sampling) << "): max |output - reference| " << eOwn
                      << (pass ? "" : "  EXCEEDS the tolerance") << ", vs the other sampling " << eOther << std::endl;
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
    }

    // ---- The timing: every row, warm-up then TIMED_CALLS calls, alternating P0 and P1
    if (ok && timing) {
        const std::array<std::vector<Pos>, 2> pos = {std::vector<Pos>(P[0].begin(), P[0].begin() + N), std::vector<Pos>(P[1].begin(), P[1].begin() + N)};
        for (const Row& r : rows) {
            if (!listed("E21_ONLY", r.name)) continue;
            int warmCalls = 0;
            const auto w0 = Clock::now();
            while (microseconds(w0, Clock::now()) < WARM_UP_MS * 1000.0) {
                r.call(pos[warmCalls % 2]);
                FKLB_CUDA_CHECK(cudaDeviceSynchronize());
                ++warmCalls;
            }
            const double warmMs = microseconds(w0, Clock::now()) / 1000.0;
            double sum = 0, mn = 1e300, mx = 0;
            std::vector<double> repetitionMs;
            for (int c = 0; c < TIMED_CALLS; ++c) {
                const int s = c % 2;
                const std::string range = "call:" + r.name + ":" + std::to_string(N) + ":P" + std::to_string(s);
                nvtxRangePushA(range.c_str());   // before the clock starts
                const auto t0 = Clock::now();
                r.call(pos[s]);
                const cudaError_t st = cudaDeviceSynchronize();
                const auto t1 = Clock::now();
                nvtxRangePop();                  // after the clock stops
                FKLB_CUDA_CHECK(st);
                const double us = microseconds(t0, t1);
                sum += us;
                mn = std::min(mn, us);
                mx = std::max(mx, us);
                w.calls.row(N, r.name, c, s, us);
                repetitionMs.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
            }
            w.calls.flush();
            w.repetitions.alone(std::to_string(N), r.name, repetitionMs);
            w.timing.row(N, r.name, r.pair.empty() ? "-" : r.pair, samplingName(r.sampling), TIMED_CALLS, sum / TIMED_CALLS, mn, mx, warmCalls, warmMs, r.intermediateBytes);
            w.timing.flush();
            std::cout << "N " << N << "  " << r.name << ": whole_call mean " << sum / TIMED_CALLS << " us (min " << mn << ", max " << mx << "), after " << warmCalls
                      << " warm-up calls in " << warmMs << " ms" << std::endl;
        }
    }

    FKLB_CUDA_CHECK(cudaFree(hFrame));
    FKLB_CUDA_CHECK(cudaFree(hOut));
    FKLB_CUDA_CHECK(cudaFree(nppSrc));
    FKLB_CUDA_CHECK(cudaFree(nppOut));
    FKLB_CUDA_CHECK(cudaFree(cropStack));
    FKLB_CUDA_CHECK(cudaFree(stackA));
    FKLB_CUDA_CHECK(cudaFree(stackB));
    FKLB_CUDA_CHECK(cudaFree(dSrc));
    FKLB_CUDA_CHECK(cudaFree(dDst));
    FKLB_CUDA_CHECK(cudaFree(dRoi));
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

    cudaStream_t cs;
    FKLB_CUDA_CHECK(cudaStreamCreate(&cs));
    fk::Stream_<fk::ParArch::GPU_NVIDIA> fkStream(cs);
    const std::string notes = std::string("E21 cross-library pre-processing, the C++ rows (cross-library/e21_cross_library.cu); frame ") + framePath + " sha256 " + frameSha +
                              " (E4's seeded noise, LCG seed 12345, verified byte for byte); positions P0 = E20's table, P1 = P0 + (" + std::to_string(SHIFT_X) + ", " +
                              std::to_string(SHIFT_Y) + "), the first call of every row at every N on P2 = P0 + (" + std::to_string(FIRST_X) + ", " + std::to_string(FIRST_Y) + ") (not checked, not timed); Thrust " + std::to_string(THRUST_MAJOR_VERSION) + "." + std::to_string(THRUST_MINOR_VERSION) + "." +
                              std::to_string(THRUST_SUBMINOR_VERSION) + " (CCCL of the toolkit), policy thrust::cuda::par.on(stream); FKL thread fusion: TF::DISABLED "
                              "(TransformDPP's default); " + libraryVersions() + "; whole_call: host steady clock around one call plus cudaDeviceSynchronize, " + std::to_string(TIMED_CALLS) +
                              " calls alternating P0 and P1 after at least " + std::to_string(static_cast<int>(WARM_UP_MS)) + " ms of untimed calls of the row; NVTX range "
                              "per timed call pushed before the clock and popped after it" + (timing ? "" : "; NOT TIMED (check pass or checks only)");
    fklb::CsvWriter checks("e21_cpp_checks.csv", "E21 cross-library pre-processing: the checks of the C++ rows",
                           {"n", "positions", "row", "sampling", "max_abs_diff_own_reference", "tolerance", "ok", "max_abs_diff_other_sampling"}, notes);
    fklb::CsvWriter timingCsv("e21_cpp_timing.csv", "E21 cross-library pre-processing: whole_call of the C++ rows",
                              {"n", "row", "pair", "sampling", "timed_calls", "mean_us", "min_us", "max_us", "warmup_calls", "warmup_ms", "intermediate_bytes"}, notes);
    fklb::CsvWriter calls("e21_cpp_calls.csv", "E21 cross-library pre-processing: every timed call of the C++ rows", {"n", "row", "call", "positions", "whole_call_us"}, notes);
    std::unique_ptr<fklb::CsvWriter> dump;
    if (dumpDir != nullptr) {
        dump = std::make_unique<fklb::CsvWriter>("e21_cpp_dump.csv", "E21 cross-library pre-processing: the check pass's outputs of the C++ rows",
                                                 std::initializer_list<const char*>{"n", "positions", "row", "sampling", "pair", "file", "bytes", "sha256"}, notes);
    }
    fklb::RepetitionsCsv repetitions("e21_cross_library_repetitions.csv", "table3", "the timed calls of e21_cpp_calls.csv, every row timed alone; " + notes);
    Writers w{checks, timingCsv, calls, dump.get(), repetitions};
    bool ok = true;
    for (const int n : CROP_COUNTS) {
        if (!listed("E21_CROPS", std::to_string(n))) continue;
        ok = (n == 10 ? runN<10>(frame, P, cs, fkStream, w, dumpDir, timing) : runN<150>(frame, P, cs, fkStream, w, dumpDir, timing)) && ok;
        if (!ok) break;   // a failed check stops the program before any further timing
    }
    FKLB_CUDA_CHECK(cudaStreamDestroy(cs));
    if (!ok) {
        std::cerr << "CHECK FAILED: a row exceeds the tolerance against the reference of its own sampling (e21_cpp_checks.csv)" << std::endl;
        return 1;
    }
    std::cout << "E21 C++ rows: checks passed" << (timing ? ", timing done" : "") << std::endl;
    return 0;
}
