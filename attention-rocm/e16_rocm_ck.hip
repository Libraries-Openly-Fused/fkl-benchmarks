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

// E16 on AMD GPUs, the rows of Composable Kernel (CK, ROCm's library with the flash attention kernels): its forward kernels in batch mode, started by its own dispatch function (fmha_fwd), which chooses the
// kernel. CK's options and its kernels are those of its own build (attention-rocm/build_ck.sh).
//   ck_fmha, ck_fmha_fp16, ck_fmha_fp8    CK's own choice. fp8: Q, K, V and the probabilities in e4m3, one scale for each of Q, K and V, bf16 output
//   *_alt                                 the same templates of CK with a tile that CK does not ship, where the pass over the tiles found one that is faster than its own choice (E16_PLAN_CHOICES)
//   flash_attn, flash_attn_fp16           flash-attention 2: its kernels are CK's, started with the log-sum output (its functional interface always asks for it)
//   ck_epilogue                           the faster one of ck_fmha and ck_fmha_alt, then affineBf16x8
//   ck_epilogue_fused                     the same tile of CK's template with the affine step as the epilogue of its kernel (e16_rocm_ck_tile.h): one kernel
//   ck_int8dequant, ck_fp8dequant         dequantKVx16 (K and V from one byte to bf16, one kernel), then the faster one of the two
// CK's attention interface (fmha_fwd) has no elementwise operator for the two steps, so the separate ones are the hand-written kernels of attention-libraries/e16_cutlass.cu: 8 bf16 values per thread, and 16
// one-byte values of one token per thread (there only e4m3, here int8 too). Its kernel template has a place for a step on the output, the epilogue; it has none for a conversion of K and V with one scale per token.
#include "e16_rocm_ck_tile.h"
#include "e16_rocm_rows.h"

#include "mask.hpp"

#include <hip/hip_bf16.h>
#include <hip/hip_fp8.h>

#include <cstdio>
#include <cstdlib>
#include <map>
#include <stdexcept>

namespace e16 {
const CkTile* ckTiles = nullptr;

namespace {

// 16 values of one token per thread (D is a multiple of 16), one 16-byte load and two 16-byte stores; K and V (z = 0, 1) in one kernel. Per value: to float, times the fp32 scale of the token, rounded to bf16
template <int D, bool FP8>
__global__ void dequantKVx16(const uint8_t* kq, const float* ks, const uint8_t* vq, const float* vs, __hip_bfloat16* ko, __hip_bfloat16* vo, const long tokens) {
    static_assert(D % 16 == 0, "16 values of one token per thread");
    const uint8_t* q = blockIdx.z == 0 ? kq : vq;
    const float* s = blockIdx.z == 0 ? ks : vs;
    __hip_bfloat16* o = blockIdx.z == 0 ? ko : vo;
    const long i = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;   // the group of 16 values
    if (i >= tokens * (D / 16)) { return; }
    const float scale = s[i / (D / 16)];
    const uint4 in = reinterpret_cast<const uint4*>(q)[i];
    const unsigned int words[4] = {in.x, in.y, in.z, in.w};
    unsigned int out[8];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const unsigned int byte = (words[j / 4] >> (8 * (j % 4))) & 0xffu;
        float value;
        if constexpr (FP8) {
            __hip_fp8_e4m3 f8;
            f8.__x = static_cast<__hip_fp8_storage_t>(byte);
            value = static_cast<float>(f8);
        } else {
            value = static_cast<float>(static_cast<signed char>(byte));
        }
        const unsigned int bits = __bfloat16_as_ushort(__float2bfloat16(value * scale));
        out[j / 2] = j % 2 == 0 ? bits : out[j / 2] | (bits << 16);
    }
    reinterpret_cast<uint4*>(o)[2 * i] = make_uint4(out[0], out[1], out[2], out[3]);
    reinterpret_cast<uint4*>(o)[2 * i + 1] = make_uint4(out[4], out[5], out[6], out[7]);
}

// o = o * a + b in place: 8 bf16 per thread, one 16-byte load and one 16-byte store
__global__ void affineBf16x8(__hip_bfloat16* o, const size_t n8, const float a, const float b) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n8) { return; }
    const uint4 in = reinterpret_cast<const uint4*>(o)[i];
    const unsigned int words[4] = {in.x, in.y, in.z, in.w};
    unsigned int out[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float low = __bfloat162float(__ushort_as_bfloat16(static_cast<unsigned short>(words[j] & 0xffffu))), high = __bfloat162float(__ushort_as_bfloat16(static_cast<unsigned short>(words[j] >> 16)));
        out[j] = __bfloat16_as_ushort(__float2bfloat16(low * a + b)) | (static_cast<unsigned int>(__bfloat16_as_ushort(__float2bfloat16(high * a + b))) << 16);
    }
    reinterpret_cast<uint4*>(o)[i] = make_uint4(out[0], out[1], out[2], out[3]);
}

struct Call {
    fmha_fwd_traits traits;
    fmha_fwd_args args;
};

// Q, K, V (BH, S, D) contiguous = BH batches with one head
Call prepareCall(const Buffers& x, const Inputs inputs, const void* q, const void* k, const void* v, float* const logSum) {
    const int d = x.pt.d, s = x.pt.seq;
    const bool fp8 = inputs == Inputs::FP8;
    Call c{};
    c.traits.hdim_q = c.traits.hdim_v = d;
    c.traits.data_type = fp8 ? "fp8bf16" : inputs == Inputs::FP16 ? "fp16" : "bf16";
    c.traits.is_group_mode = false;
    c.traits.is_v_rowmajor = true;
    c.traits.has_logits_soft_cap = false;
    c.traits.mask_type = x.pt.causal ? mask_enum::mask_bottom_right : mask_enum::no_mask;
    c.traits.bias_type = bias_enum::no_bias;
    c.traits.has_lse = logSum != nullptr;
    c.traits.has_dropout = false;
    c.traits.qscale_type = fp8 ? quant_scale_enum::pertensor : quant_scale_enum::no_scale;
    fmha_fwd_args& a = c.args;
    a.q_ptr = q;
    a.k_ptr = k;
    a.v_ptr = v;
    a.o_ptr = x.o;
    if (fp8) {
        a.q_descale_ptr = x.deviceScales;
        a.k_descale_ptr = x.deviceScales + 1;
        a.v_descale_ptr = x.deviceScales + 2;
    }
    a.seqlen_q = a.seqlen_k = a.max_seqlen_q = s;
    a.batch = x.pt.bh;
    a.hdim_q = a.hdim_v = d;
    a.nhead_q = a.nhead_k = a.num_head_q_total = 1;
    a.scale_s = 1.f / std::sqrt(static_cast<float>(d));
    a.stride_q = a.stride_k = a.stride_v = a.stride_o = d;
    a.nhead_stride_q = a.nhead_stride_k = a.nhead_stride_v = a.nhead_stride_o = s * d;
    a.batch_stride_q = a.batch_stride_k = a.batch_stride_v = a.batch_stride_o = s * d;
    if (logSum != nullptr) {
        a.lse_ptr = logSum;
        a.nhead_stride_lse = a.batch_stride_lse = s;
    }
    a.window_size_left = -1;
    a.window_size_right = x.pt.causal ? 0 : -1;
    a.mask_type = static_cast<ck_tile::index_t>(c.traits.mask_type);
    a.p_drop = 0;
    a.s_randval = false;
    a.drop_seed_offset = std::make_pair(uint64_t{0}, uint64_t{0});
    return c;
}

std::string nameOfChoice(Call c, const hipStream_t stream) {   // starts the call once
    std::string name;
    c.args.selected_kernel_name = &name;
    if (fmha_fwd(c.traits, c.args, ck_tile::stream_config{stream, false}) < 0) { throw std::runtime_error("CK has no kernel for a configuration"); }
    return "CK's own choice: " + name;
}

const CkTile* findTile(const std::string& name) {
    const CkTile* t = ckTiles;
    while (t != nullptr && name != t->name) { t = t->next; }
    return t;
}

const CkTile& tileNamed(const std::string& name) {
    if (const CkTile* t = findTile(name)) { return *t; }
    throw std::runtime_error("the program has no kernel of CK with the tile " + name);
}

// The name of the kernel with the affine step for a tile of ck_tiles.txt (bf16_...), or without one for CK's own choice, whose tile is in the name of its kernel: ..._batch_b<M0>x<N0>x<K0>x<D>x<K1>x<D>_r<wavefronts>x..._o<occupancy>_...
std::string affineTile(const std::string& tile, const std::string& ownChoice, const std::string& point) {
    if (!tile.empty()) { return "bf16affine" + tile.substr(4); }
    int m = 0, n = 0, k0 = 0, k1 = 0, w = 0;
    const size_t sizes = ownChoice.find("_batch_b"), occupancy = ownChoice.find("x16_o");
    if (sizes == std::string::npos || std::sscanf(ownChoice.c_str() + sizes, "_batch_b%dx%dx%dx%*dx%dx%*d_r%dx", &m, &n, &k0, &k1, &w) != 5) { throw std::runtime_error("no tile in the name " + ownChoice); }
    return "bf16affine" + point + "m" + std::to_string(m) + "_n" + std::to_string(n) + "_k" + std::to_string(k0) + "_" + std::to_string(k1) + "_w" + std::to_string(w) + "_o"
        + (occupancy == std::string::npos ? "n1" : std::to_string(std::atoi(ownChoice.c_str() + occupancy + 5)));
}
}  // namespace

void addCkRows(const Buffers& x, std::vector<Row>& rows) {
    static float* const logSum = [] { float* p = nullptr; FKLB_HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&p), size_t{1} << 22)); return p; }();   // of all queries of a call, BH x S fp32
    if (static_cast<size_t>(x.pt.bh) * x.pt.seq * sizeof(float) > size_t{1} << 22) { throw std::runtime_error("more than 1,048,576 queries"); }
    const hipStream_t stream = x.stream;
    struct Format { Inputs inputs; const char *suffix, *key; const void *q, *k, *v; };
    const Format formats[3] = {{Inputs::BF16, "", "bf16", x.q, x.k, x.v}, {Inputs::FP16, "_fp16", "fp16", x.qf16, x.kf16, x.vf16}, {Inputs::FP8, "_fp8", "fp8", x.q8, x.k8, x.v8}};
    const std::string point = "_d" + std::to_string(x.pt.d) + "_c" + (x.pt.causal ? "1_" : "0_");
    for (const Format& f : formats) {
        const std::string row = std::string("ck_fmha") + f.suffix;
        rows.push_back(makeRow(stream, row, f.inputs, nameOfChoice(prepareCall(x, f.inputs, f.q, f.k, f.v, nullptr), stream),
            [=] { return prepareCall(x, f.inputs, f.q, f.k, f.v, nullptr); },
            [=](const Call& c) { fmha_fwd(c.traits, c.args, ck_tile::stream_config{stream, false}); }));
        rows.back().fp16 = f.inputs == Inputs::FP16;
        std::vector<std::string> tiles;
        if (allPlans()) {
            const std::string start = f.key + point;
            for (const CkTile* t = ckTiles; t != nullptr; t = t->next) { if (std::string(t->name).rfind(start, 0) == 0) { tiles.push_back(t->name); } }
        } else if (const std::string tile = chosenPlan(row, x.pt); !tile.empty()) {
            tiles.push_back(tile);
        }
        for (const std::string& name : tiles) {
            const auto launchTile = tileNamed(name).launch;
            rows.push_back(makeRow(stream, row + (allPlans() ? "@" + name : "_alt"), f.inputs, "CK's template with a tile that CK does not ship: " + name,
                [=] { return prepareCall(x, f.inputs, f.q, f.k, f.v, nullptr); },
                [=](const Call& c) { launchTile(ck_tile::stream_config{stream, false}, c.args); }));
            rows.back().fp16 = f.inputs == Inputs::FP16;
        }
        if (f.inputs != Inputs::FP8) {
            rows.push_back(makeRow(stream, std::string("flash_attn") + f.suffix, f.inputs, "flash-attention 2; " + nameOfChoice(prepareCall(x, f.inputs, f.q, f.k, f.v, logSum), stream),
                [=] { return prepareCall(x, f.inputs, f.q, f.k, f.v, logSum); },
                [=](const Call& c) { fmha_fwd(c.traits, c.args, ck_tile::stream_config{stream, false}); }));
            rows.back().fp16 = f.inputs == Inputs::FP16;
        }
    }

    // The two separate steps, each with the faster one of CK's two kernels for bf16
    const std::string tile = allPlans() ? "" : chosenPlan("ck_fmha", x.pt);
    const auto launchTile = tile.empty() ? nullptr : tileNamed(tile).launch;
    const std::string attention = tile.empty() ? "ck_fmha" : "ck_fmha_alt (" + tile + ")";
    const size_t n8 = x.n() / 8;
    const float a = x.a, b = x.b;
    rows.push_back(makeRow(stream, "ck_epilogue", Inputs::BF16, attention + "; then affineBf16x8 (8 values per thread)",
        [=] { return prepareCall(x, Inputs::BF16, x.q, x.k, x.v, nullptr); },
        [=](const Call& c) {
            if (launchTile != nullptr) { launchTile(ck_tile::stream_config{stream, false}, c.args); }
            else { fmha_fwd(c.traits, c.args, ck_tile::stream_config{stream, false}); }
            affineBf16x8<<<(n8 + 255) / 256, 256, 0, stream>>>(reinterpret_cast<__hip_bfloat16*>(x.o), n8, a, b);
        }));
    rows.back().affine = true;
    const std::string affine = affineTile(tile, tile.empty() ? nameOfChoice(prepareCall(x, Inputs::BF16, x.q, x.k, x.v, nullptr), stream) : "", point);
    const CkTile* const affineKernel = findTile(affine);
    const auto launchAffine = affineKernel == nullptr ? nullptr : affineKernel->launch;
    rows.push_back(makeRow(stream, "ck_epilogue_fused", Inputs::BF16, "CK's template with the affine step as its epilogue: " + affine,
        [=] { return prepareCall(x, Inputs::BF16, x.q, x.k, x.v, nullptr); },
        [=](const Call& c) {
            launchAffine(ck_tile::stream_config{stream, false}, c.args);
        }));
    rows.back().affine = true;
    if (launchAffine == nullptr) { rows.back().refused = "attention-rocm/ck_tiles.txt has no line for the tile " + affine; }
    if (a != CK_AFFINE_A || b != CK_AFFINE_B) { rows.back().refused = "a and b are constants of this kernel, 1.25 and 0.5"; }
    const long tokens = static_cast<long>(x.pt.bh) * x.pt.seq;
    const auto addDequant = [&](const auto kernel, const int type, const std::string& name, const Inputs inputs) {
        const dim3 grid((tokens * (x.pt.d / 16) + 255) / 256, 1, 2);   // one thread per 16 values, z = K, V
        rows.push_back(makeRow(stream, name, inputs, "dequantKVx16 (16 values per thread; K and V in one kernel); then " + attention,
            [=] { return prepareCall(x, Inputs::BF16, x.q, x.converted[0], x.converted[1], nullptr); },
            [=](const Call& c) {
                kernel<<<grid, 256, 0, stream>>>(x.kv8[type][0], x.kv8Scales[type][0], x.kv8[type][1], x.kv8Scales[type][1], reinterpret_cast<__hip_bfloat16*>(x.converted[0]), reinterpret_cast<__hip_bfloat16*>(x.converted[1]), tokens);
                if (launchTile != nullptr) { launchTile(ck_tile::stream_config{stream, false}, c.args); }
                else { fmha_fwd(c.traits, c.args, ck_tile::stream_config{stream, false}); }
            }));
    };
    if (x.pt.d == 64) {
        addDequant(dequantKVx16<64, false>, 0, "ck_int8dequant", Inputs::INT8_KV);
        addDequant(dequantKVx16<64, true>, 1, "ck_fp8dequant", Inputs::FP8_KV);
    } else {
        addDequant(dequantKVx16<128, false>, 0, "ck_int8dequant", Inputs::INT8_KV);
        addDequant(dequantKVx16<128, true>, 1, "ck_fp8dequant", Inputs::FP8_KV);
    }
}

}  // namespace e16
