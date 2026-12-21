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

// Part E (the compile cost of one kernel): E20's fkl kernel at N = 150 crops, alone in its translation unit. The code is the program's
// (opencv-cuda/reductions/e20_reductions.cu): its includes of FKL, the user's operations (namespace e20), its constants and types, the five
// reductions (fklReductions) and the body of the timed call of the fkl row (addFklRow's callFkl, from line 686) at N = 150 and the sampling of
// the fkl row, fk::ResizeSampling::ASYMMETRIC (the program's template parameters N and SAMPLING). It is compiled to an object (no main);
// its kernel's SASS is identical to the one of e20_reductions_cu's fkl row at N = 150 (Part E's record).
#include <fused_kernel/fused_kernel.h>
#include <fused_kernel/algorithms/basic_ops/arithmetic.h>
#include <fused_kernel/algorithms/basic_ops/cast.h>
#include <fused_kernel/algorithms/basic_ops/logical.h>
#include <fused_kernel/algorithms/basic_ops/memory_operations.h>
#include <fused_kernel/algorithms/image_processing/resize.h>
#include <fused_kernel/core/data/ptr_nd.h>
#include <fused_kernel/core/data/rect.h>
#include <fused_kernel/core/execution_model/reduce_dpp.h>

#include <array>
#include <vector>

// ---- The user's operations of the fkl rows, which FKL's basic operations do not have
namespace e20 {
// 1 in every channel of a resized pixel that is not zero: the FirstIOp of the count
struct IsNonZero {
    using Parent = fk::UnaryOperation<float3, uint3, IsNonZero>;
    DECLARE_UNARY_PARENT
    FK_HOST_DEVICE_FUSE OutputType exec(const InputType input) {
        return {input.x != 0 ? 1u : 0u, input.y != 0 ? 1u : 0u, input.z != 0 ? 1u : 0u};
    }
};

// The square of every channel of a resized pixel, computed in double: the FirstIOp of the sum of squares
struct Square {
    using Parent = fk::UnaryOperation<float3, double3, Square>;
    DECLARE_UNARY_PARENT
    FK_HOST_DEVICE_FUSE OutputType exec(const InputType input) {
        return {static_cast<double>(input.x) * static_cast<double>(input.x), static_cast<double>(input.y) * static_cast<double>(input.y),
                static_cast<double>(input.z) * static_cast<double>(input.z)};
    }
};
} // namespace e20

constexpr int N = 150;
constexpr int CROP_W = 280, CROP_H = 280;     // 1.25 x 1.25 times the resized size
constexpr int OUT_W = 224, OUT_H = 224;

struct Detection {
    int x, y;
};

// ---- The five reductions of the fkl rows, each one a Tuple<FirstIOp, AccumulationIOp, FinalIOp>, over the float3 pixels that their read
// gives: the minimum and the maximum accumulated in float3, the count in uint3, and the sum and the sum of squares in double3
auto fklReductions() {
    using Same = fk::Cast<float3, float3>;
    using Min = fk::Min<float3, float3, float3, fk::UnaryType>;
    using Max = fk::Max<float3, float3, float3, fk::UnaryType>;
    using AddCount = fk::Add<uint3, uint3, uint3, fk::UnaryType>;
    using AddSum = fk::Add<double3, double3, double3, fk::UnaryType>;
    return fk::make_tuple(fk::make_tuple(Same::build(), Min::build(), fk::Cast<float3, double3>::build()),
                          fk::make_tuple(Same::build(), Max::build(), fk::Cast<float3, double3>::build()),
                          fk::make_tuple(fk::Cast<float3, double3>::build(), AddSum::build(), fk::Cast<double3, double3>::build()),
                          fk::make_tuple(e20::IsNonZero::build(), AddCount::build(), fk::Cast<uint3, double3>::build()),
                          fk::make_tuple(e20::Square::build(), AddSum::build(), fk::Cast<double3, double3>::build()));
}

struct Fkl {
    fk::Stream_<fk::ParArch::GPU_NVIDIA>& stream;
    fk::Ptr2D<uchar3>& frame;
    fk::Tensor<double3>& out;
    fk::Ptr1D<uchar>& workspace;
};

void e20_fkl_n150(Fkl& fkl, const std::vector<Detection>& detections) {
    using FklResize = fk::Resize<fk::InterpolationType::INTER_LINEAR, fk::AspectRatio::IGNORE_AR, NullType, fk::ResizeSampling::ASYMMETRIC>;
    std::array<fk::Ptr2D<uchar3>, N> crops;
    for (int i = 0; i < N; ++i) crops[i] = fkl.frame.crop2D(fk::Rect(detections[i].x, detections[i].y, CROP_W, CROP_H));
    const auto read = fk::PerThreadRead<fk::ND::_2D, uchar3>::build(crops).then(FklResize::build(fk::Size(OUT_W, OUT_H)));
    const auto write = fk::TensorWrite<double3>::build(fkl.out.ptr());
    fk::executeOperations<fk::ReduceDPP<>>(fkl.stream, fk::ReduceDPP<>::build_details(fkl.workspace), read, fklReductions(), write);
}
