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

// SCRATCH TEST FP8KV-F16 (branch scratch-fp8kv-f16, not for main): cheaper operations for the e4m3 K and V of FlashAttentionMmaDPP. They have the types of the
// operations of FKL's attention_operations.h (FKL 37a47fd4), so the pattern takes them as it is; a real experiment would move them into FKL.
//
// The stages take the 8 bytes of 8 consecutive elements of a token, the Point of the first one and whether the token is inside the sequence, and give 4 words of two
// 16-bit values, as fk::TokenDequantStage<__nv_fp8_e4m3> does. A token outside the sequence has the scale 0, and its bytes are the zero fill of the copy: it gives zeros.
// Machine instructions per 8 values, without the loads and the store (nvcc 13.4, the same count on sm_89, sm_120 and sm_103; probe with one stage per kernel):
//   fk::TokenDequantStage<__nv_fp8_e4m3>  41   today: 13 to take the bytes apart, 8 F2FP (each converts a PAIR, and one of its two results is not used), 8 HADD2.F32, 8 FMUL, 4 F2FP
//   TokenDequantPairStage<T>              24   the same arithmetic and the same bits: 4 F2FP (a pair each), 8 HADD2.F32, 8 FMUL, 4 F2FP
//   TokenDequantBf16Stage<2>              25   4 x (PRMT, shift, LOP3, 2 HFMA2.BF16) and 5 to split the scale of the token
//   TokenDequantBf16Stage<1>              18   4 x (PRMT, shift, LOP3, HFMA2.BF16) and 2 for the scale
//   TokenDequantF16Stage<T>                9   4 F2FP (a pair each), 4 HMUL2, and 1 for the scale; needs f16 products
// In the attention kernel (D = 128, sm_120) an interior KV tile takes 918 instructions of one thread with today's stage, and 773, 782, 726 and 656 with the four others.
#ifndef FKLB_FP8KV_OPERATIONS_H
#define FKLB_FP8KV_OPERATIONS_H

#include <fused_kernel/algorithms/attention/attention_operations.h>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <type_traits>

namespace fk {
namespace fp8kv_detail {

// The exact value of a bf16 (host)
inline double bf16Value(const uint32_t bits16) {
    const uint32_t b = (bits16 & 0xFFFFu) << 16;
    float f;
    std::memcpy(&f, &b, sizeof(f));
    return static_cast<double>(f);
}

// A double rounded once to bf16, to nearest even, with subnormals (host)
inline uint32_t roundToBf16(const double x) {
    const uint32_t sign = std::signbit(x) ? 0x8000u : 0u;
    const double a = std::fabs(x);
    if (std::isnan(x)) { return 0x7FFFu; }
    if (a >= 0x1.FFp127) { return sign | 0x7F80u; }                   // half an ulp above the largest bf16, 0x1.FEp127
    if (a < 0x1p-126) { return sign | static_cast<uint32_t>(std::nearbyint(a * 0x1p133)); }   // the ulp of the subnormals is 2^-133
    int e;
    const double m = std::frexp(a, &e);                                // a = m 2^e, 0.5 <= m < 1
    uint32_t n = static_cast<uint32_t>(std::nearbyint(m * 256.0));     // 8 significant bits
    if (n == 256u) { n = 128u; ++e; }
    return sign | (static_cast<uint32_t>(e + 126) << 7) | (n & 0x7Fu);
}

// a b + c on two bf16 lanes, rounded once, with subnormals: fma.rn.bf16x2 (the PTX ISA has no .ftz for bf16)
FK_HOST_DEVICE_STATIC uint32_t fmaBf16x2(const uint32_t a, const uint32_t b, const uint32_t c) {
#if defined(__CUDA_ARCH__)
    uint32_t d;
    asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
#else
    // exact in double for the values of the stage: a product of two 8-bit significands and a term about 2^-8 of it
    const uint32_t lo = roundToBf16(bf16Value(a) * bf16Value(b) + bf16Value(c));
    const uint32_t hi = roundToBf16(bf16Value(a >> 16) * bf16Value(b >> 16) + bf16Value(c >> 16));
    return lo | (hi << 16);
#endif
}

// One float, rounded to bf16, in both lanes
FK_HOST_DEVICE_STATIC uint32_t twiceBf16(const float x) {
#if defined(__CUDA_ARCH__)
    const __nv_bfloat162 h = __float22bfloat162_rn(make_float2(x, x));
    uint32_t r;
    memcpy(&r, &h, sizeof(r));
    return r;
#else
    const uint32_t r = roundToBf16(static_cast<double>(x));
    return r | (r << 16);
#endif
}

// The upper lane of a bf16x2 word as a float: a bf16 is the upper half of the float of the same value
FK_HOST_DEVICE_STATIC float upperLane(const uint32_t w) {
    const uint32_t b = w & 0xFFFF0000u;
    float f;
    memcpy(&f, &b, sizeof(f));
    return f;
}

// The bytes 0 and 1 (UPPER false) or 2 and 3 of a word, two e4m3 values, as two bf16 lanes whose value is exactly the e4m3 value times 2^-120, also for the subnormals
// and the zeros of e4m3 (they become subnormals and zeros of bf16, whose exponent field is the same 0). The sign of e4m3 goes to the sign of bf16, and its exponent and
// mantissa bits next to each other to the lowest exponent bits and the highest mantissa bits.
// prmt puts each byte in the lower half of its lane and its replicated sign in the upper half (the msb of a selector: the sign of the byte), so after the shift both
// the sign and the 7 bits are where one mask leaves them: PRMT, shift, LOP3. With the byte in the upper half (lane = b << 8) it is one LOP3 more, because it needs two masks.
// The two NaN codes (0x7F, 0xFF) become +-480 x 2^-120, not NaN: the saturating conversion that writes the KV cache does not produce them.
template <bool UPPER>
FK_HOST_DEVICE_STATIC uint32_t e4m3PairAsBf16(const uint32_t word) {
    uint32_t lanes;
#if defined(__CUDA_ARCH__)
    asm("prmt.b32 %0, %1, 0, %2;" : "=r"(lanes) : "r"(word), "n"(UPPER ? 0xB3A2 : 0x9180));
#else
    const uint32_t pair = UPPER ? word >> 16 : word & 0xFFFFu;
    const uint32_t b0 = pair & 0xFFu, b1 = pair >> 8;
    lanes = b0 | ((b0 & 0x80u) ? 0xFF00u : 0u) | (b1 << 16) | ((b1 & 0x80u) ? 0xFF000000u : 0u);
#endif
    return (lanes << 4) & 0x87F087F0u;
}

// The bytes 0 and 1 (UPPER false) or 2 and 3 of a word, two e4m3 values, as f16x2: one cvt.rn.f16x2.e4m3x2, exact (every e4m3 value is an f16). The upper pair is named as the
// upper half of the register of the word, so that the instruction reads it there (F2FP.F16.E4M3.UNPACK_B R, R.H1); with a shift of the 8 packed bytes it is one more instruction.
template <bool UPPER>
FK_HOST_DEVICE_STATIC __half2 e4m3PairAsF16(const uint32_t word) {
#if defined(__CUDA_ARCH__)
    uint32_t r;
    if constexpr (UPPER) {
        asm("{ .reg .b16 l, h; mov.b32 {l, h}, %1; cvt.rn.f16x2.e4m3x2 %0, h; }" : "=r"(r) : "r"(word));
    } else {
        asm("{ .reg .b16 l, h; mov.b32 {l, h}, %1; cvt.rn.f16x2.e4m3x2 %0, l; }" : "=r"(r) : "r"(word));
    }
    __half2 v;
    memcpy(&v, &r, sizeof(v));
    return v;
#else
    __nv_fp8x2_e4m3 bytes;
    bytes.__x = static_cast<__nv_fp8x2_storage_t>(UPPER ? word >> 16 : word);
    return static_cast<__half2>(bytes);
#endif
}

}  // namespace fp8kv_detail

// ---- bf16 operands (Q, P and the products stay as they are) ----------------------------------------------------------------------------------------------------

// e4m3 K and V, today's arithmetic: float(value) * scale, rounded to nearest bf16. Only the unpacking changes: the conversion of the pair, once, instead of the
// conversion of a pair for each of its two values. The bits of the result are the ones of TokenDequantStage<__nv_fp8_e4m3>.
template <typename T>
struct TokenDequantPairStage {
    static_assert(std::is_same_v<T, __nv_fp8_e4m3>, "TokenDequantPairStage<T>: T is __nv_fp8_e4m3");
private:
    using SelfType = TokenDequantPairStage<T>;
public:
    FK_STATIC_STRUCT(TokenDequantPairStage, SelfType)
    using Parent = BinaryOperation<Tuple<uint64_t, Point, bool>, TokenDequantStageParams, uint4, TokenDequantPairStage<T>>;
    DECLARE_BINARY_PARENT
    FK_HOST_DEVICE_STATIC OutputType exec(const InputType input, const ParamsType& params) {
        const Point token = get<1>(input);
        const float sc = get<2>(input) ? params.scales[(long)token.z * params.seq + token.y] : 0.f;
        const uint64_t packed = get<0>(input);
        const uint32_t in[2] = { static_cast<uint32_t>(packed), static_cast<uint32_t>(packed >> 32) };
        uint32_t words[4];
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            const float2 values = __half22float2((h & 1) ? fp8kv_detail::e4m3PairAsF16<true>(in[h / 2]) : fp8kv_detail::e4m3PairAsF16<false>(in[h / 2]));
            const __nv_bfloat162 pair = __float22bfloat162_rn(make_float2(values.x * sc, values.y * sc));
            memcpy(&words[h], &pair, sizeof(uint32_t));
        }
        return make_uint4(words[0], words[1], words[2], words[3]);
    }
};

// e4m3 K and V with the multiplication in bf16, two values at a time (the coordinator's design, 2026-12-26). h = value * 2^-120 is exact (e4m3PairAsBf16) and
// S = scale * 2^120 is split once per token into hi = bf16(S) and lo = bf16(S - hi).
//   STEPS 2: fma(h, hi, h * lo), two fused multiply-adds: about 0.1 % of the products differ from today's in the last bit (none with the scales of E16's inputs), the same largest error
//   STEPS 1: h * hi: the scale is rounded to 8 bits first. If the scale has only 8 significant bits (a bf16 scale, even stored as fp32), this is the exact product
//            rounded once, and lo is 0
// Scales from 255.5 on (the largest e4m3 value would then be 114,464) overflow S and give inf and NaN; today's stage goes on to 2^119.
template <int STEPS>
struct TokenDequantBf16Stage {
    static_assert(STEPS == 1 || STEPS == 2, "TokenDequantBf16Stage<STEPS>: 1 or 2");
private:
    using SelfType = TokenDequantBf16Stage<STEPS>;
public:
    FK_STATIC_STRUCT(TokenDequantBf16Stage, SelfType)
    using Parent = BinaryOperation<Tuple<uint64_t, Point, bool>, TokenDequantStageParams, uint4, TokenDequantBf16Stage<STEPS>>;
    DECLARE_BINARY_PARENT
    FK_HOST_DEVICE_STATIC OutputType exec(const InputType input, const ParamsType& params) {
        const Point token = get<1>(input);
        const float sc = get<2>(input) ? params.scales[(long)token.z * params.seq + token.y] : 0.f;
        const uint64_t packed = get<0>(input);
        const float scaled = sc * 0x1p120f;
        const uint32_t hi = fp8kv_detail::twiceBf16(scaled);
        const uint32_t lo = STEPS == 2 ? fp8kv_detail::twiceBf16(scaled - fp8kv_detail::upperLane(hi)) : 0u;   // the difference is exact in fp32
        const uint32_t in[2] = { static_cast<uint32_t>(packed), static_cast<uint32_t>(packed >> 32) };
        constexpr uint32_t MINUS_ZERO = 0x80008000u;   // the neutral element of the sum: it keeps the sign of a zero product
        uint32_t words[4];
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            const uint32_t x = (h & 1) ? fp8kv_detail::e4m3PairAsBf16<true>(in[h / 2]) : fp8kv_detail::e4m3PairAsBf16<false>(in[h / 2]);
            const uint32_t rest = STEPS == 2 ? fp8kv_detail::fmaBf16x2(x, lo, MINUS_ZERO) : MINUS_ZERO;
            words[h] = fp8kv_detail::fmaBf16x2(x, hi, rest);
        }
        return make_uint4(words[0], words[1], words[2], words[3]);
    }
};

// ---- f16 operands (Q, K, V and P as f16: a third precision, the second choice) ---------------------------------------------------------------------------------

// e4m3 K and V as f16: the value (exact) times the scale rounded to f16. f16 holds up to 65,504, so the largest value (448 x scale) overflows from the scale 146.19
// on, and results below 2^-14 = 0.000061 lose digits (a scale below 2^-14 too).
template <typename T>
struct TokenDequantF16Stage {
    static_assert(std::is_same_v<T, __nv_fp8_e4m3>, "TokenDequantF16Stage<T>: T is __nv_fp8_e4m3");
private:
    using SelfType = TokenDequantF16Stage<T>;
public:
    FK_STATIC_STRUCT(TokenDequantF16Stage, SelfType)
    using Parent = BinaryOperation<Tuple<uint64_t, Point, bool>, TokenDequantStageParams, uint4, TokenDequantF16Stage<T>>;
    DECLARE_BINARY_PARENT
    FK_HOST_DEVICE_STATIC OutputType exec(const InputType input, const ParamsType& params) {
        const Point token = get<1>(input);
        const float sc = get<2>(input) ? params.scales[(long)token.z * params.seq + token.y] : 0.f;
        const uint64_t packed = get<0>(input);
        const __half2 scale = __float22half2_rn(make_float2(sc, sc));
        const uint32_t in[2] = { static_cast<uint32_t>(packed), static_cast<uint32_t>(packed >> 32) };
        uint32_t words[4];
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            const __half2 pair = __hmul2((h & 1) ? fp8kv_detail::e4m3PairAsF16<true>(in[h / 2]) : fp8kv_detail::e4m3PairAsF16<false>(in[h / 2]), scale);
            memcpy(&words[h], &pair, sizeof(uint32_t));
        }
        return make_uint4(words[0], words[1], words[2], words[3]);
    }
};

// Two floats as one f16x2 word, rounded to nearest (as PackBf16x2): the probabilities, and the stage of Q (Q_STAGING REGISTERS on makeAttentionRead of bf16, which
// gives floats): a bf16 value has 8 significant bits and is exact in f16 from 2^-17 to 65,280 (then fewer bits down to 2^-24, and inf above)
struct PackF16x2 {
private:
    using SelfType = PackF16x2;
public:
    FK_STATIC_STRUCT(PackF16x2, SelfType)
    using Parent = UnaryOperation<Tuple<float, float>, uint32_t, PackF16x2>;
    DECLARE_UNARY_PARENT
    FK_HOST_DEVICE_STATIC OutputType exec(const InputType input) {
        const __half2 h = __float22half2_rn(make_float2(get<0>(input), get<1>(input)));
        uint32_t r;
        memcpy(&r, &h, sizeof(r));
        return r;
    }
};

// MmaM16N8K16Bf16 on f16 operands: the same instruction, layout and C
struct MmaM16N8K16F16 {
private:
    using SelfType = MmaM16N8K16F16;
public:
    FK_STATIC_STRUCT(MmaM16N8K16F16, SelfType)
    using Parent = UnaryOperation<Tuple<uint4, uint2, float4>, float4, MmaM16N8K16F16>;
    DECLARE_UNARY_PARENT
    FK_HOST_DEVICE_STATIC OutputType exec(const InputType input) {
#if defined(__CUDA_ARCH__)
        const uint4 a = get<0>(input);
        const uint2 b = get<1>(input);
        const float4 c = get<2>(input);
        float4 d;
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                     "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};"
                     : "=f"(d.x), "=f"(d.y), "=f"(d.z), "=f"(d.w)
                     : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y),
                       "f"(c.x), "f"(c.y), "f"(c.z), "f"(c.w));
        return d;
#else
        return get<2>(input);
#endif
    }
};

}  // namespace fk

#endif  // FKLB_FP8KV_OPERATIONS_H
