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

// The kernels of CK that this program puts together from CK's own templates (e16_rocm_ck_tile.hip.in), as entries of a list: every file adds its kernel. name: <format>_d<D>_c<causal>_<tile>
#pragma once

#include "fmha_fwd.hpp"

namespace e16 {
struct CkTile {
    const char* name;
    float (*launch)(const ck_tile::stream_config&, fmha_fwd_args);
    const CkTile* next;
};
extern const CkTile* ckTiles;

// The affine step inside CK's attention kernel, at the place that CK has for it: the epilogue is the second template parameter of its kernel. o * a + b on the fp32 sums, one rounding, then the store of CK's own
// epilogue. The kernel starts an epilogue without arguments (EpiloguePipeline{}(o_dram_window, o_acc_tile, nullptr) in fmha_fwd_kernel.hpp), so a and b are constants of the kernel
inline constexpr float CK_AFFINE_A = 1.25f, CK_AFFINE_B = 0.5f;

template <typename Problem>
struct CkAffineEpilogue : ck_tile::Default2DEpilogue<Problem> {
    template <typename Window, typename Tile>
    CK_TILE_DEVICE auto operator()(Window& window, const Tile& o, std::nullptr_t) const {
        return ck_tile::Default2DEpilogue<Problem>::operator()(window, ck_tile::tile_elementwise_in([](const float& x) { return x * CK_AFFINE_A + CK_AFFINE_B; }, o), nullptr);
    }
};
}  // namespace e16
