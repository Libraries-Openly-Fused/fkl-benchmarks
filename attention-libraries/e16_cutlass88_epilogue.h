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

// The epilogue of the rows cutlass88_*_epilogue_fused (e16_cutlass88.cu): o = o * a + b inside the kernels of CUTLASS's example 88, in fp32, before the one conversion to bf16.
//
// It is the epilogue of the example (FmhaFwdEpilogue, examples/88_hopper_fmha/collective/fmha_epilogue.hpp of CUTLASS 4.9.0) with another operation. The kernels of the example take the epilogue as a
// template parameter, so no line of CUTLASS or of the example changes. What is different from the example's class:
//   - the operation that CUTLASS's CollectiveBuilder gets: the example's is LinearCombination without a source, alpha * acc with alpha = 1. Here it is a * acc + b, a tree of CUTLASS's own visitors
//     (Sm90EVT). The product with alpha becomes a fused multiply-add, and nothing else is added
//   - the arguments have a and b, which are known at run time
// Everything else does what the example does: the store through shared memory and TMA is CUTLASS's, and the log-sum-exp is written too.
// The notice of the example, from which this class is derived:

/***************************************************************************************************
 * Copyright (c) 2024 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice, this
 * list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 * this list of conditions and the following disclaimer in the documentation
 * and/or other materials provided with the distribution.
 *
 * 3. Neither the name of the copyright holder nor the names of its
 * contributors may be used to endorse or promote products derived from
 * this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 *
 **************************************************************************************************/
#pragma once

#include "collective/fmha_epilogue.hpp"
#include "cutlass/epilogue/fusion/sm90_callbacks_tma_warpspecialized.hpp"

template <class Element, class ElementAccumulator, class TileShape>
struct AffineEpilogue {
    // a * acc + b in ElementAccumulator, rounded once to Element
    using Scalar = cutlass::epilogue::fusion::Sm90ScalarBroadcast<ElementAccumulator>;
    using Affine = cutlass::epilogue::fusion::Sm90EVT<
        cutlass::epilogue::fusion::Sm90Compute<cutlass::homogeneous_multiply_add, Element, ElementAccumulator, cutlass::FloatRoundStyle::round_to_nearest>, Scalar, cutlass::epilogue::fusion::Sm90AccFetch, Scalar>;
    using StrideO = cute::tuple<int, cute::_1, cute::tuple<int, int>>;
    using StrideLSE = cute::tuple<cute::_1, cute::tuple<int, int>>;
    static constexpr int Alignment = 16 / sizeof(Element);
    using Store = typename cutlass::epilogue::collective::CollectiveBuilder<
        cutlass::arch::Sm90, cutlass::arch::OpClassTensorOp, TileShape, cute::Shape<cute::_1, cute::_1, cute::_1>, cutlass::epilogue::collective::EpilogueTileAuto, ElementAccumulator, ElementAccumulator,
        void, StrideO, Alignment, Element, StrideO, Alignment, cutlass::epilogue::TmaWarpSpecialized, Affine>::CollectiveOp;

    // what the kernels of the example need from their epilogue
    using TensorStorage = typename Store::TensorStorage;
    using PipelineStorage = typename Store::PipelineStorage;
    using LoadPipeline = typename Store::LoadPipeline;
    static constexpr int TmaTransactionBytes = Store::TmaTransactionBytes;

    struct Arguments {
        Element* o;
        StrideO strideO;
        ElementAccumulator* lse;
        StrideLSE strideLSE;
        ElementAccumulator a, b;
    };
    struct Params {
        ElementAccumulator* lse;
        StrideLSE strideLSE;
        typename Store::Params store;
    };

    template <class ProblemShape>
    static Params to_underlying_arguments(const ProblemShape& problem, const Arguments& args, void* workspace = nullptr) {
        const auto shapeO = cute::make_shape(cute::get<2>(problem), cute::get<4>(problem), 1, cute::make_shape(cute::get<0>(problem), cute::get<1>(problem)));
        const typename Store::Arguments storeArgs{{{{args.a}}, {}, {{args.b}}, {}}, args.o, args.strideO, args.o, args.strideO};
        return Params{args.lse, args.strideLSE, Store::to_underlying_arguments(shapeO, storeArgs, workspace)};
    }

    template <class Tile, class BlockCoord, class Result, class TiledMma, class ProblemShape>
    CUTLASS_DEVICE void operator()(const Tile& tile, const BlockCoord& block, const Result& result, const TiledMma& mma, const ProblemShape& problem, const Params& params, LoadPipeline loadPipeline,
                                   TensorStorage& storage) {
        const auto batches = cute::make_shape(cute::get<0>(problem), cute::get<1>(problem));
        // the log-sum-exp: one thread per row writes it, for the rows that exist
        const auto thread = mma.get_thread_slice(threadIdx.x);
        const cute::Tensor allLSE = cute::make_tensor(cute::make_gmem_ptr(params.lse), cute::make_shape(cute::get<2>(problem), cute::get<1>(tile), batches),
                                                      cute::make_stride(cute::_1{}, cute::_0{}, cute::get<1>(params.strideLSE)));
        const cute::Tensor tilesLSE = cute::local_tile(allLSE, tile, cute::make_coord(cute::_, cute::_, cute::_), cute::Step<cute::_1, cute::_1, cute::Underscore>{});
        cute::Tensor threadLSE = thread.partition_C(tilesLSE(cute::_, cute::_, cute::get<0>(block), cute::get<1>(block), cute::get<2>(block)));
        const cute::Tensor threadCoord = thread.partition_C(cute::make_identity_tensor(cute::take<0, 2>(tile)));
        if (cute::get<1>(threadCoord(cute::_0{})) == 0) {
            cute::Tensor rowsLSE = cute::make_tensor(threadLSE.data(), cutlass::fmha::collective::layout_acc_mn(mma, threadLSE.layout()));
            const cute::Tensor rowsCoord = cute::make_tensor(threadCoord.data(), cutlass::fmha::collective::layout_acc_mn(mma, threadCoord.layout()));
            CUTLASS_PRAGMA_UNROLL
            for (int i = 0; i < cute::size<0>(rowsLSE); ++i) {
                if (cute::get<0>(rowsCoord(i)) + cute::get<0>(block) * cute::get<0>(tile) < cute::get<2>(problem)) { rowsLSE(i, cute::_0{}) = cute::get<1>(result)(i); }
            }
        }
        // the output, a * acc + b: CUTLASS's epilogue stores it
        Store store(params.store, storage);
        typename Store::StorePipeline::Params storePipelineParams;
        storePipelineParams.always_wait = true;
        typename Store::StorePipeline storePipeline(storePipelineParams);
        const auto [loadState, storeState] =
            store.store(loadPipeline, typename Store::LoadPipelineState{}, storePipeline, cutlass::make_producer_start_state<typename Store::StorePipeline>(),
                        cute::make_shape(cute::get<2>(problem), cute::get<4>(problem), cute::_, batches), tile, cute::make_coord(cute::get<0>(block), cute::_0{}, cute::_, cute::get<2>(block)),
                        cute::get<0>(result), mma, threadIdx.x % cutlass::NumThreadsPerWarpGroup, storage);
        store.store_tail(loadPipeline, loadState, storePipeline, storeState);
    }
};
