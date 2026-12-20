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

// The data of vf_max_speedup (vf_max_speedup.h) and the declaration of its fused side, vfmax::fused<NUM_OPS>. The definition is in
// vfmax_fused.h; each number of operations is instantiated in a translation unit of its own (generated from templates/vfmax_point.in), as the
// 2025 program opencv-cuda/verticalfusion/ does with one kernelN.cu per experiment.
#pragma once

#include <fused_kernel/core/data/ptr_nd.h>
#include <fused_kernel/core/execution_model/parallel_architectures.h>
#include <fused_kernel/core/execution_model/stream.h>

#include <cstddef>

namespace vfmax {

// One float buffer of 3840 x 2160 x 8 = 66,355,200 values (265 MB), large enough that a kernel with one operation is limited by the memory
// bandwidth. The program has two of them (fk::Tensor<float>, 8 planes of 3840x2160).
constexpr unsigned int WIDTH = 3840, HEIGHT = 2160, PLANES = 8;
constexpr size_t ELEMENTS = static_cast<size_t>(WIDTH) * HEIGHT * PLANES;

// The chain of the 2025 program (opencv-cuda/verticalfusion/vertical_fusion_kernel_instances/mul_add): a multiplication and an addition by
// the same float value in turn, two operations per iteration (OPS_PER_ITERATION); its points are FIRST_VALUE + INCREMENT (k - 1), and
// vertical_fusion_static_loop.cuh loops over INCREMENT operations at a time
constexpr size_t OPS_PER_ITER = 2, FIRST_VALUE = 2, INCREMENT = 100;

// The fused side: one executeOperations that reads `input`, applies NUM_OPS operations (Mul by value, Add by value, in turn) and writes `output`
template <size_t NUM_OPS>
void fused(fk::Stream_<fk::defaultParArch>& stream, const fk::Tensor<float>& input, const fk::Tensor<float>& output, const float value);

}  // namespace vfmax
