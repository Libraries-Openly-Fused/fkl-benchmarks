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

// Part E (the compile cost of one kernel): E19's fkl_batch kernel at N = 150 crops, alone in its translation unit. The code is the
// program's (opencv-cuda/stencil/e19_crop_sweep.cu): its includes of FKL, its constants and types, and the body of the timed call of the
// fkl_batch row (callFklBatch, from line 789) at CROPS = 150 (the program's template parameter). It is compiled to an object (no main); its
// kernel's SASS is identical to the one of e19_crop_sweep_cu at N = 150 (Part E's record).
#include <fused_kernel/fused_kernel.h>
#include <fused_kernel/algorithms/basic_ops/arithmetic.h>
#include <fused_kernel/algorithms/basic_ops/memory_operations.h>
#include <fused_kernel/algorithms/basic_ops/cast.h>
#include <fused_kernel/algorithms/image_processing/color_conversion.h>
#include <fused_kernel/algorithms/image_processing/stencil.h>
#include <fused_kernel/core/data/ptr_nd.h>
#include <fused_kernel/core/data/rect.h>

#include <array>
#include <vector>

constexpr int CROPS = 150;
constexpr int CROP_W = 256, CROP_H = 256;
constexpr int BOX_W = 3, BOX_H = 3, ANCHOR_X = 1, ANCHOR_Y = 1;

struct Detection {
    int x, y;
};

void e19_fkl_batch_n150(fk::Stream_<fk::ParArch::GPU_NVIDIA>& fkStream, fk::Ptr2D<uchar3>& fkFrame, fk::Tensor<float>& fkTensor, const std::vector<Detection>& detections) {
    using FklGrey = fk::ColorConversion<fk::ColorConversionCodes::COLOR_RGB2GRAY, uchar3, float>;
    using FklBatchDetails = fk::StencilDPPDetails<fk::StencilWeights::NONE>;   // the default tile (16 x 8) and largest window (7 x 7): the call a user writes
    std::array<fk::Ptr2D<uchar3>, CROPS> crops;
    for (int i = 0; i < CROPS; ++i) {
        crops[i] = fkFrame.crop2D(fk::Rect(detections[i].x, detections[i].y, CROP_W, CROP_H));
    }
    const auto image = fk::PerThreadRead<fk::ND::_2D, uchar3>::build(crops).then(FklGrey::build()).then(fk::RoundCast<float, uchar>::build()).then(fk::Cast<uchar, float>::build());
    const FklBatchDetails details{BOX_W, BOX_H, ANCHOR_X, ANCHOR_Y};
    const auto output = fk::Div<float>::build(255.f)
                            .then(fk::Sub<float>::build(0.45f))
                            .then(fk::Div<float>::build(0.225f))
                            .then(fk::PerThreadWrite<fk::ND::_3D, float>::build(fkTensor));
    fk::executeOperations<fk::StencilDPP<fk::ParArch::GPU_NVIDIA, FklBatchDetails>>(fkStream, details, image,
        fk::boxBlurPasses<float, 1>(details), output);
}
