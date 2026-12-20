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

#pragma once

#include "vfmax_common.h"

#include <fused_kernel/fused_kernel.h>
#include <fused_kernel/algorithms/basic_ops/arithmetic.h>
#include <fused_kernel/algorithms/basic_ops/memory_operations.h>
#include <fused_kernel/algorithms/basic_ops/static_loop.h>
#include <fused_kernel/core/execution_model/executors.h>

namespace vfmax {

// The construction of the 2025 program (opencv-cuda/verticalfusion/vertical_fusion_static_loop.cuh, lines 33-54), with today's FKL API: the
// pair Mul(value), Add(value) is one operation (mulAdd), repeated with fk::StaticLoop; below INCREMENT operations one loop of NUM_OPS / 2
// pairs, otherwise a loop of NUM_OPS / INCREMENT iterations of a loop of INCREMENT / 2 pairs, plus a loop of the (NUM_OPS % INCREMENT) / 2
// remaining pairs. The kernel's parameters are those of one pair, whatever NUM_OPS is. Thread fusion off, as in the 2025 program
// (cvGS::executeOperations<false>) and in the unfused side.
template <size_t NUM_OPS>
void fused(fk::Stream_<fk::defaultParArch>& stream, const fk::Tensor<float>& input, const fk::Tensor<float>& output, const float value) {
    static_assert(NUM_OPS >= OPS_PER_ITER && NUM_OPS % OPS_PER_ITER == 0, "the chain is made of pairs of a multiplication and an addition");
    const auto read = fk::PerThreadRead<fk::ND::_3D, float>::build(input.ptr());
    const auto mulAdd = fk::Mul<float>::build(value).then(fk::Add<float>::build(value));
    const auto write = fk::PerThreadWrite<fk::ND::_3D, float>::build(output.ptr());
    if constexpr (NUM_OPS < INCREMENT) {
        const auto loop = fk::StaticLoop<typename decltype(mulAdd)::Operation, NUM_OPS / OPS_PER_ITER>::build(mulAdd.params);
        fk::executeOperations<fk::TransformDPP<fk::defaultParArch, fk::TF::DISABLED>>(stream, read, loop, write);
    } else {
        const auto loop = fk::StaticLoop<fk::StaticLoop<typename decltype(mulAdd)::Operation, INCREMENT / OPS_PER_ITER>, NUM_OPS / INCREMENT>::build(mulAdd.params);
        if constexpr (NUM_OPS % INCREMENT == 0) {
            fk::executeOperations<fk::TransformDPP<fk::defaultParArch, fk::TF::DISABLED>>(stream, read, loop, write);
        } else {
            const auto remainder = fk::StaticLoop<typename decltype(mulAdd)::Operation, (NUM_OPS % INCREMENT) / OPS_PER_ITER>::build(mulAdd.params);
            fk::executeOperations<fk::TransformDPP<fk::defaultParArch, fk::TF::DISABLED>>(stream, read, loop, remainder, write);
        }
    }
}

}  // namespace vfmax
