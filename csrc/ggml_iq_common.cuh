#pragma once
// Canonical GGML block layouts, multi-token __dp4a() Q8_1 dot-products, and FP16 dequantizers
// for Qwen4-35B-A3B GSQ-RCO / GGUF weights on Ampere (sm_86), Ada (sm_89), and Blackwell (sm_120).
//
// Block structures and codebook arithmetic follow ggml-org/llama.cpp (MIT License,
// Copyright (c) 2023-2026 The ggml authors).

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>
#include "model_format_iq.hpp"
#include "ggml_iq_tables.cuh"

namespace q4iq {

static constexpr int QK_K          = 256;
static constexpr int K_SCALE_SIZE  = 12;
static constexpr int QK4_0         = 32;
static constexpr int QK8_0         = 32;
static constexpr int QK8_1         = 32;
static constexpr int QK4_NL        = 32;
static constexpr float IQ1S_DELTA  = 0.125f;
static constexpr float IQ1M_DELTA  = 0.125f;

// ============================================================================
// Exact GGML Block Structs (matching GGUF v3 binary layout byte-for-byte)
// ============================================================================
struct block_q4_0 {
    half    d;
    uint8_t qs[QK4_0 / 2];
};
static_assert(sizeof(block_q4_0) == 18, "block_q4_0 size");

struct block_q8_0 {
    half   d;
    int8_t qs[QK8_0];
};
static_assert(sizeof(block_q8_0) == 34, "block_q8_0 size");

struct block_q8_1 {
    half2  ds;      // .x = d (scale), .y = s = d * sum(qs)
    int8_t qs[QK8_1];
};
static_assert(sizeof(block_q8_1) == 36, "block_q8_1 size");

struct block_q4_K {
    half2   dm;
    uint8_t scales[K_SCALE_SIZE];
    uint8_t qs[QK_K / 2];
};
static_assert(sizeof(block_q4_K) == 144, "block_q4_K size");

struct block_q5_K {
    half2   dm;
    uint8_t scales[K_SCALE_SIZE];
    uint8_t qh[QK_K / 8];
    uint8_t qs[QK_K / 2];
};
static_assert(sizeof(block_q5_K) == 176, "block_q5_K size");

struct block_q6_K {
    uint8_t ql[QK_K / 2];
    uint8_t qh[QK_K / 4];
    int8_t  scales[QK_K / 16];
    half    d;
};
static_assert(sizeof(block_q6_K) == 210, "block_q6_K size");

struct block_iq4_nl {
    half    d;
    uint8_t qs[QK4_NL / 2];
};
static_assert(sizeof(block_iq4_nl) == 18, "block_iq4_nl size");

struct block_iq4_xs {
    half     d;
    uint16_t scales_h;
    uint8_t  scales_l[QK_K / 64];
    uint8_t  qs[QK_K / 2];
};
static_assert(sizeof(block_iq4_xs) == 136, "block_iq4_xs size");

struct block_iq3_s {
    half    d;
    uint8_t qs[QK_K / 4];
    uint8_t qh[QK_K / 32];
    uint8_t signs[QK_K / 8];
    uint8_t scales[QK_K / 64];
};
static_assert(sizeof(block_iq3_s) == 110, "block_iq3_s size");

struct block_iq3_xxs {
    half    d;
    uint8_t qs[3 * QK_K / 8];
};
static_assert(sizeof(block_iq3_xxs) == 98, "block_iq3_xxs size");

struct block_iq2_s {
    half    d;
    uint8_t qs[QK_K / 4];
    uint8_t qh[QK_K / 32];
    uint8_t scales[QK_K / 32];
};
static_assert(sizeof(block_iq2_s) == 82, "block_iq2_s size");

struct block_iq2_xs {
    half     d;
    uint16_t qs[QK_K / 8];
    uint8_t  scales[QK_K / 32];
};
static_assert(sizeof(block_iq2_xs) == 74, "block_iq2_xs size");

struct block_iq2_xxs {
    half     d;
    uint16_t qs[QK_K / 8];
};
static_assert(sizeof(block_iq2_xxs) == 66, "block_iq2_xxs size");

struct block_iq1_m {
    uint8_t qs[QK_K / 8];
    uint8_t qh[QK_K / 16];
    uint8_t scales[QK_K / 32];
};
static_assert(sizeof(block_iq1_m) == 56, "block_iq1_m size");

union iq1m_scale_t {
    uint16_t u16;
    half     f16;
};

// ============================================================================
// Low-level unaligned load & bit-packing device helpers (Ampere/Ada/Blackwell)
// ============================================================================
__device__ __forceinline__ int get_int_b2(const void* x, int i32) {
    const uint16_t* x16 = reinterpret_cast<const uint16_t*>(x);
    return (int)x16[2 * i32] | ((int)x16[2 * i32 + 1] << 16);
}

__device__ __forceinline__ int get_int_b4(const void* x, int i32) {
    return reinterpret_cast<const int*>(x)[i32];
}

__device__ __forceinline__ uint32_t unpack_ksigns(uint8_t v) {
    const uint32_t p = __popc((uint32_t)v) & 1u;
    const uint32_t s = (uint32_t)v ^ (p << 7);
    return s * 0x01010101u;
}

__device__ __forceinline__ int2 get_int_from_table_16(int q4) {
    // 16-byte kvalues_iq4nl loaded as 4 uint32 constants (0 global mem traffic!)
    constexpr uint32_t T0 = 0xBFAD9881u; // {-127, -104, -83, -65}
    constexpr uint32_t T1 = 0xF6EADDCFu; // {-49,  -35,  -22, -10}
    constexpr uint32_t T2 = 0x26190D01u; // {  1,   13,   25,  38}
    constexpr uint32_t T3 = 0x71594535u; // { 53,   69,   89, 113}
    uint32_t tmp[2];
    const uint32_t sel = 0x32103210u | (((uint32_t)q4 & 0x88888888u) >> 1);
    #pragma unroll
    for (uint32_t i = 0; i < 2; ++i) {
        const uint32_t sh = 16u * i;
        const uint32_t lo = __byte_perm(T0, T1, (uint32_t)q4 >> sh);
        const uint32_t hi = __byte_perm(T2, T3, (uint32_t)q4 >> sh);
        tmp[i] = __byte_perm(lo, hi, sel >> sh);
    }
    return make_int2((int)__byte_perm(tmp[0], tmp[1], 0x6420u),
                     (int)__byte_perm(tmp[0], tmp[1], 0x7531u));
}

__device__ __forceinline__ void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >>  4) | ((q[j - 0] >> 6) << 4);
    }
}

// ============================================================================
// Activation Quantizer: BF16 [B, K] -> block_q8_1 [B, K/32]
// Grid: (B, K/256), Block: (256) -> 8 warps? No: 1 warp = 32 threads = 1 block_q8_1!
// Better: Grid: (B, K/128), Block: (128) -> 4 warps = 4 blocks of 32 elems!
// ============================================================================
__global__ void k_quantize_bf16_to_q8_1(
    const __nv_bfloat16* __restrict__ x, // [B, K]
    block_q8_1* __restrict__ out,        // [B, K/32]
    int K
) {
    int b = blockIdx.x;
    int blk = blockIdx.y * 4 + (threadIdx.x >> 5); // block index 0..K/32-1
    int lane = threadIdx.x & 31;
    int n_blks = K >> 5;
    if (blk >= n_blks) return;

    float v = __bfloat162float(x[(size_t)b * K + blk * 32 + lane]);
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    float d = amax * (1.0f / 127.0f);
    int q = (amax > 0.0f) ? __float2int_rn(v * (127.0f / amax)) : 0;
    q = max(-127, min(127, q));

    int sum_q = q;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, off);
    }
    block_q8_1* dst = out + (size_t)b * n_blks + blk;
    dst->qs[lane] = (int8_t)q;
    if (lane == 0) {
        dst->ds = __floats2half2_rn(d, d * (float)sum_q);
    }
}

// ============================================================================
// UNIFIED 8-LANE-PER-256-ELEMENT MULTI-TOKEN DOT PRODUCTS (B_TOK = 1..8)
//
// Each lane sub8 in [0..7] owns 32 elements of super-block kbx (elements
// [kbx*256 + sub8*32 .. kbx*256 + sub8*32 + 31]), matching x_q8[t*stride + kbx*8 + sub8]!
// Weights are loaded & unpacked ONCE and dotted against all B_TOK tokens simultaneously!
// ============================================================================

// 1. Q8_0 (8 blocks of 32 = 256 elems)
template<int B_TOK>
__device__ __forceinline__ void dot256_sub8_q8_0(
    const void* __restrict__ row_ptr, int kbx, int sub8,
    const block_q8_1* __restrict__ x_q8, int x_stride_blk,
    float acc[B_TOK]
) {
    const block_q8_0* b = reinterpret_cast<const block_q8_0*>(row_ptr) + kbx * 8 + sub8;
    const float dw = __half2float(b->d);
    int v[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = get_int_b2(b->qs, i);

    #pragma unroll
    for (int t = 0; t < B_TOK; ++t) {
        const block_q8_1* bx = x_q8 + t * x_stride_blk + kbx * 8 + sub8;
        int sumi = 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            sumi = __dp4a(v[i], get_int_b4(bx->qs, i), sumi);
        }
        acc[t] += dw * __low2float(bx->ds) * (float)sumi;
    }
}

// 2. Q4_0 (8 blocks of 32 = 256 elems)
template<int B_TOK>
__device__ __forceinline__ void dot256_sub8_q4_0(
    const void* __restrict__ row_ptr, int kbx, int sub8,
    const block_q8_1* __restrict__ x_q8, int x_stride_blk,
    float acc[B_TOK]
) {
    const block_q4_0* b = reinterpret_cast<const block_q4_0*>(row_ptr) + kbx * 8 + sub8;
    const float dw = __half2float(b->d);
    int vl[4], vh[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int q = get_int_b2(b->qs, i);
        vl[i] = (q >> 0) & 0x0F0F0F0F;
        vh[i] = (q >> 4) & 0x0F0F0F0F;
    }
    #pragma unroll
    for (int t = 0; t < B_TOK; ++t) {
        const block_q8_1* bx = x_q8 + t * x_stride_blk + kbx * 8 + sub8;
        int sumi = 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            sumi = __dp4a(vl[i], get_int_b4(bx->qs, i),     sumi);
            sumi = __dp4a(vh[i], get_int_b4(bx->qs, i + 4), sumi);
        }
        float2 ds8 = __half22float2(bx->ds);
        acc[t] += dw * ((float)sumi * ds8.x - 8.0f * ds8.y);
    }
}

// 3. IQ4_NL (8 blocks of 32 = 256 elems)
template<int B_TOK>
__device__ __forceinline__ void dot256_sub8_iq4_nl(
    const void* __restrict__ row_ptr, int kbx, int sub8,
    const block_q8_1* __restrict__ x_q8, int x_stride_blk,
    float acc[B_TOK]
) {
    const block_iq4_nl* b = reinterpret_cast<const block_iq4_nl*>(row_ptr) + kbx * 8 + sub8;
    const float dw = __half2float(b->d);
    int2 v[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[i] = get_int_from_table_16(get_int_b2(b->qs, i));
    }
    #pragma unroll
    for (int t = 0; t < B_TOK; ++t) {
        const block_q8_1* bx = x_q8 + t * x_stride_blk + kbx * 8 + sub8;
        int sumi = 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            sumi = __dp4a(v[i].x, get_int_b4(bx->qs, i),     sumi);
            sumi = __dp4a(v[i].y, get_int_b4(bx->qs, i + 4), sumi);
        }
        acc[t] += dw * __low2float(bx->ds) * (float)sumi;
    }
}

// 4. IQ4_XS (1 super-block of 256 = 8 groups of 32)
template<int B_TOK>
__device__ __forceinline__ void dot256_sub8_iq4_xs(
    const void* __restrict__ row_ptr, int kbx, int sub8,
    const block_q8_1* __restrict__ x_q8, int x_stride_blk,
    float acc[B_TOK]
) {
    const block_iq4_xs* b = reinterpret_cast<const block_iq4_xs*>(row_ptr) + kbx;
    const int ls = ((b->scales_l[sub8 >> 1] >> ((sub8 & 1) << 2)) & 0x0F)
                 | (((b->scales_h >> (2 * sub8)) & 0x03) << 4);
    const float dw = __half2float(b->d) * (float)(ls - 32);
    int2 v[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        v[j] = get_int_from_table_16(get_int_b4(b->qs, sub8 * 4 + j));
    }
    #pragma unroll
    for (int t = 0; t < B_TOK; ++t) {
        const block_q8_1* bx = x_q8 + t * x_stride_blk + kbx * 8 + sub8;
        int sumi = 0;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            sumi = __dp4a(v[j].x, get_int_b4(bx->qs, j),     sumi);
            sumi = __dp4a(v[j].y, get_int_b4(bx->qs, j + 4), sumi);
        }
        acc[t] += dw * __low2float(bx->ds) * (float)sumi;
    }
}

// 5. Q4_K (1 super-block of 256 = 4 chunks of 64; sub8 = chunk*2 + is_hi_nib)
template<int B_TOK>
__device__ __forceinline__ void dot256_sub8_q4_K(
    const void* __restrict__ row_ptr, int kbx, int sub8,
    const block_q8_1* __restrict__ x_q8, int x_stride_blk,
    float acc[B_TOK]
) {
    const block_q4_K* b = reinterpret_cast<const block_q4_K*>(row_ptr) + kbx;
    const int chunk = sub8 >> 1;      // 0..3 (each chunk = 64 elems = 32 bytes of qs)
    const int hi    = sub8 & 1;       // 0 = low nibble (elems 0..31), 1 = high nibble (elems 32..63)
    const int shift = hi * 4;
    uint8_t sc, m;
    get_scale_min_k4(sub8, b->scales, sc, m);
    const float2 dm = __half22float2(b->dm);
    const float d_sc = dm.x * (float)sc;
    const float d_m  = dm.y * (float)m;

    const int* q4 = reinterpret_cast<const int*>(b->qs + chunk * 32);
    int v[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = (q4[i] >> shift) & 0x0F0F0F0F;

    #pragma unroll
    for (int t = 0; t < B_TOK; ++t) {
        const block_q8_1* bx = x_q8 + t * x_stride_blk + kbx * 8 + sub8;
        int sumi = 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            sumi = __dp4a(v[i], get_int_b4(bx->qs, i), sumi);
        }
        float2 ds8 = __half22float2(bx->ds);
        acc[t] += d_sc * ds8.x * (float)sumi - d_m * ds8.y;
    }
}

// 6. Q5_K (1 super-block of 256 = 4 chunks of 64; sub8 = chunk*2 + is_hi_nib)
template<int B_TOK>
__device__ __forceinline__ void dot256_sub8_q5_K(
    const void* __restrict__ row_ptr, int kbx, int sub8,
    const block_q8_1* __restrict__ x_q8, int x_stride_blk,
    float acc[B_TOK]
) {
    const block_q5_K* b = reinterpret_cast<const block_q5_K*>(row_ptr) + kbx;
    const int chunk = sub8 >> 1;
    const int shift = (sub8 & 1) * 4;
    uint8_t sc, m;
    get_scale_min_k4(sub8, b->scales, sc, m);
    const float2 dm = __half22float2(b->dm);
    const float d_sc = dm.x * (float)sc;
    const float d_m  = dm.y * (float)m;

    const uint32_t* ql = reinterpret_cast<const uint32_t*>(b->qs + chunk * 32);
    const uint32_t* qh = reinterpret_cast<const uint32_t*>(b->qh);
    int v[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        uint32_t lo = (ql[i] >> shift) & 0x0F0F0F0Fu;
        uint32_t hi_bit = ((qh[i] >> sub8) << 4) & 0x10101010u;
        v[i] = (int)(lo | hi_bit);
    }
    #pragma unroll
    for (int t = 0; t < B_TOK; ++t) {
        const block_q8_1* bx = x_q8 + t * x_stride_blk + kbx * 8 + sub8;
        int sumi = 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            sumi = __dp4a(v[i], get_int_b4(bx->qs, i), sumi);
        }
        float2 ds8 = __half22float2(bx->ds);
        acc[t] += d_sc * ds8.x * (float)sumi - d_m * ds8.y;
    }
}

// 7. Q6_K (1 super-block of 256 = 2 halves of 128; each half has 4 groups of 32 = sub8 0..3 & 4..7)
template<int B_TOK>
__device__ __forceinline__ void dot256_sub8_q6_K(
    const void* __restrict__ row_ptr, int kbx, int sub8,
    const block_q8_1* __restrict__ x_q8, int x_stride_blk,
    float acc[B_TOK]
) {
    const block_q6_K* b = reinterpret_cast<const block_q6_K*>(row_ptr) + kbx;
    const int ip = sub8 >> 2;          // 0 or 1 (128-elem half)
    const int qg = sub8 & 3;           // 0, 1, 2, 3 (32-elem group within 128)
    const int ql_off = 64 * ip + 32 * (qg & 1);
    const int ql_sh  = (qg >= 2) ? 4 : 0;
    const int qh_off = 32 * ip;
    const int qh_sh  = 2 * qg;
    const float d6   = __half2float(b->d);
    const float sc0  = d6 * (float)b->scales[2 * sub8 + 0];
    const float sc1  = d6 * (float)b->scales[2 * sub8 + 1];

    int v[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int ql_w = get_int_b2(b->ql + ql_off, i);
        int qh_w = get_int_b2(b->qh + qh_off, i);
        int lo   = (ql_w >> ql_sh) & 0x0F0F0F0F;
        int hi   = ((qh_w >> qh_sh) << 4) & 0x30303030;
        // Signed (q - 32) directly in int8 via __vsub4!
        v[i] = __vsub4(lo | hi, 0x20202020);
    }
    #pragma unroll
    for (int t = 0; t < B_TOK; ++t) {
        const block_q8_1* bx = x_q8 + t * x_stride_blk + kbx * 8 + sub8;
        int s0 = 0, s1 = 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            s0 = __dp4a(v[i],     get_int_b4(bx->qs, i),     s0);
            s1 = __dp4a(v[i + 4], get_int_b4(bx->qs, i + 4), s1);
        }
        float d8 = __low2float(bx->ds);
        acc[t] += d8 * (sc0 * (float)s0 + sc1 * (float)s1);
    }
}

// 8. IQ3_S (1 super-block of 256 = 8 groups of 32)
template<int B_TOK>
__device__ __forceinline__ void dot256_sub8_iq3_s(
    const void* __restrict__ row_ptr, int kbx, int sub8,
    const block_q8_1* __restrict__ x_q8, int x_stride_blk,
    float acc[B_TOK]
) {
    const block_iq3_s* b = reinterpret_cast<const block_iq3_s*>(row_ptr) + kbx;
    const int iqs = sub8 * 2;
    const int2 qs_packed = make_int2(get_int_b2(b->qs, iqs), get_int_b2(b->qs, iqs + 1));
    const uint8_t* qs = reinterpret_cast<const uint8_t*>(&qs_packed);
    const int qh = b->qh[sub8];
    const int signs32 = get_int_b2(b->signs, sub8);
    const uint8_t* signs8 = reinterpret_cast<const uint8_t*>(&signs32);

    int gl[4], gh[4];
    #pragma unroll
    for (int l = 0; l < 4; ++l) {
        const int g0 = (int)iq3s_grid[qs[2*l + 0] | ((qh << (8 - 2*l)) & 0x100)];
        const int g1 = (int)iq3s_grid[qs[2*l + 1] | ((qh << (7 - 2*l)) & 0x100)];
        const int s0 = __vcmpne4(((signs8[l] & 0x03) << 7) | ((signs8[l] & 0x0C) << 21), 0);
        const int s1 = __vcmpne4(((signs8[l] & 0x30) << 3) | ((signs8[l] & 0xC0) << 17), 0);
        gl[l] = __vsub4(g0 ^ s0, s0);
        gh[l] = __vsub4(g1 ^ s1, s1);
    }
    const float dw = __half2float(b->d) * (float)(1 + 2 * ((b->scales[sub8 >> 1] >> ((sub8 & 1) << 2)) & 0x0F));
    #pragma unroll
    for (int t = 0; t < B_TOK; ++t) {
        const block_q8_1* bx = x_q8 + t * x_stride_blk + kbx * 8 + sub8;
        int sumi = 0;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            sumi = __dp4a(gl[l], get_int_b4(bx->qs, 2*l + 0), sumi);
            sumi = __dp4a(gh[l], get_int_b4(bx->qs, 2*l + 1), sumi);
        }
        acc[t] += dw * __low2float(bx->ds) * (float)sumi;
    }
}

// 9. IQ3_XXS (1 super-block of 256 = 8 groups of 32)
template<int B_TOK>
__device__ __forceinline__ void dot256_sub8_iq3_xxs(
    const void* __restrict__ row_ptr, int kbx, int sub8,
    const block_q8_1* __restrict__ x_q8, int x_stride_blk,
    float acc[B_TOK]
) {
    const block_iq3_xxs* b = reinterpret_cast<const block_iq3_xxs*>(row_ptr) + kbx;
    const int iqs = sub8 * 2;
    const int2 q3_packed = make_int2(get_int_b2(b->qs, iqs), get_int_b2(b->qs, iqs + 1));
    const uint8_t* q3 = reinterpret_cast<const uint8_t*>(&q3_packed);
    const uint32_t aux32 = (uint32_t)get_int_b2(b->qs, QK_K / 16 + sub8);

    int gl[4], gh[4];
    #pragma unroll
    for (int l = 0; l < 4; ++l) {
        const int g0 = (int)iq3xxs_grid[q3[2*l + 0]];
        const int g1 = (int)iq3xxs_grid[q3[2*l + 1]];
        const uint32_t signs = unpack_ksigns((uint8_t)(aux32 >> (7 * l)));
        const int s0 = __vcmpne4((int)(signs & 0x08040201u), 0);
        const int s1 = __vcmpne4((int)(signs & 0x80402010u), 0);
        gl[l] = __vsub4(g0 ^ s0, s0);
        gh[l] = __vsub4(g1 ^ s1, s1);
    }
    const int ls = (int)(aux32 >> 28);
    const float dw = __half2float(b->d) * (0.5f + (float)ls) * 0.5f;
    #pragma unroll
    for (int t = 0; t < B_TOK; ++t) {
        const block_q8_1* bx = x_q8 + t * x_stride_blk + kbx * 8 + sub8;
        int sumi = 0;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            sumi = __dp4a(gl[l], get_int_b4(bx->qs, 2*l + 0), sumi);
            sumi = __dp4a(gh[l], get_int_b4(bx->qs, 2*l + 1), sumi);
        }
        acc[t] += dw * __low2float(bx->ds) * (float)sumi;
    }
}

// 10. IQ2_S (1 super-block of 256 = 8 groups of 32)
template<int B_TOK>
__device__ __forceinline__ void dot256_sub8_iq2_s(
    const void* __restrict__ row_ptr, int kbx, int sub8,
    const block_q8_1* __restrict__ x_q8, int x_stride_blk,
    float acc[B_TOK]
) {
    const block_iq2_s* b = reinterpret_cast<const block_iq2_s*>(row_ptr) + kbx;
    const int qs_packed = get_int_b2(b->qs, sub8);
    const uint8_t* qs = reinterpret_cast<const uint8_t*>(&qs_packed);
    const int qh = b->qh[sub8];
    const int signs32 = get_int_b2(b->qs, QK_K / 32 + sub8);
    const uint8_t* signs8 = reinterpret_cast<const uint8_t*>(&signs32);
    const float ls0 = (0.5f + (float)(b->scales[sub8] & 0x0F)) * 0.25f;
    const float ls1 = (0.5f + (float)(b->scales[sub8] >> 4))   * 0.25f;
    const float db  = __half2float(b->d);

    int gl[4], gh[4];
    #pragma unroll
    for (int l = 0; l < 4; ++l) {
        const int* gp = reinterpret_cast<const int*>(iq2s_grid + (qs[l] | ((qh << (8 - 2*l)) & 0x300)));
        const int s0 = __vcmpne4(((signs8[l] & 0x03) << 7) | ((signs8[l] & 0x0C) << 21), 0);
        const int s1 = __vcmpne4(((signs8[l] & 0x30) << 3) | ((signs8[l] & 0xC0) << 17), 0);
        gl[l] = __vsub4(gp[0] ^ s0, s0);
        gh[l] = __vsub4(gp[1] ^ s1, s1);
    }
    #pragma unroll
    for (int t = 0; t < B_TOK; ++t) {
        const block_q8_1* bx = x_q8 + t * x_stride_blk + kbx * 8 + sub8;
        int sumi0 = 0, sumi1 = 0;
        #pragma unroll
        for (int l = 0; l < 2; ++l) {
            sumi0 = __dp4a(gl[l], get_int_b4(bx->qs, 2*l + 0), sumi0);
            sumi0 = __dp4a(gh[l], get_int_b4(bx->qs, 2*l + 1), sumi0);
        }
        #pragma unroll
        for (int l = 2; l < 4; ++l) {
            sumi1 = __dp4a(gl[l], get_int_b4(bx->qs, 2*l + 0), sumi1);
            sumi1 = __dp4a(gh[l], get_int_b4(bx->qs, 2*l + 1), sumi1);
        }
        acc[t] += db * __low2float(bx->ds) * ((float)sumi0 * ls0 + (float)sumi1 * ls1);
    }
}

// 11. IQ2_XS (1 super-block of 256 = 8 groups of 32)
template<int B_TOK>
__device__ __forceinline__ void dot256_sub8_iq2_xs(
    const void* __restrict__ row_ptr, int kbx, int sub8,
    const block_q8_1* __restrict__ x_q8, int x_stride_blk,
    float acc[B_TOK]
) {
    const block_iq2_xs* b = reinterpret_cast<const block_iq2_xs*>(row_ptr) + kbx;
    const int iqs = sub8 * 2;
    const int2 q2_packed = make_int2(get_int_b2(b->qs, iqs), get_int_b2(b->qs, iqs + 1));
    const uint16_t* q2 = reinterpret_cast<const uint16_t*>(&q2_packed);
    const float ls0 = (0.5f + (float)(b->scales[sub8] & 0x0F)) * 0.25f;
    const float ls1 = (0.5f + (float)(b->scales[sub8] >> 4))   * 0.25f;
    const float db  = __half2float(b->d);

    int gl[4], gh[4];
    #pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint2 gp = reinterpret_cast<const uint2*>(iq2xs_grid)[q2[l] & 0x1FF];
        const uint32_t signs = unpack_ksigns((uint8_t)(q2[l] >> 9));
        const int s0 = __vcmpne4((int)(signs & 0x08040201u), 0);
        const int s1 = __vcmpne4((int)(signs & 0x80402010u), 0);
        gl[l] = __vsub4((int)gp.x ^ s0, s0);
        gh[l] = __vsub4((int)gp.y ^ s1, s1);
    }
    #pragma unroll
    for (int t = 0; t < B_TOK; ++t) {
        const block_q8_1* bx = x_q8 + t * x_stride_blk + kbx * 8 + sub8;
        int sumi0 = 0, sumi1 = 0;
        #pragma unroll
        for (int l = 0; l < 2; ++l) {
            sumi0 = __dp4a(gl[l], get_int_b4(bx->qs, 2*l + 0), sumi0);
            sumi0 = __dp4a(gh[l], get_int_b4(bx->qs, 2*l + 1), sumi0);
        }
        #pragma unroll
        for (int l = 2; l < 4; ++l) {
            sumi1 = __dp4a(gl[l], get_int_b4(bx->qs, 2*l + 0), sumi1);
            sumi1 = __dp4a(gh[l], get_int_b4(bx->qs, 2*l + 1), sumi1);
        }
        acc[t] += db * __low2float(bx->ds) * ((float)sumi0 * ls0 + (float)sumi1 * ls1);
    }
}

// 12. IQ2_XXS (1 super-block of 256 = 8 groups of 32)
template<int B_TOK>
__device__ __forceinline__ void dot256_sub8_iq2_xxs(
    const void* __restrict__ row_ptr, int kbx, int sub8,
    const block_q8_1* __restrict__ x_q8, int x_stride_blk,
    float acc[B_TOK]
) {
    const block_iq2_xxs* b = reinterpret_cast<const block_iq2_xxs*>(row_ptr) + kbx;
    const int iqs = sub8 * 2;
    const int q2 = get_int_b2(b->qs, iqs);
    const uint8_t* aux8 = reinterpret_cast<const uint8_t*>(&q2);
    const uint32_t aux32 = (uint32_t)get_int_b2(b->qs, iqs + 1);

    int gl[4], gh[4];
    #pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint2 gp = reinterpret_cast<const uint2*>(iq2xxs_grid)[aux8[l]];
        const uint32_t signs = unpack_ksigns((uint8_t)(aux32 >> (7 * l)));
        const int s0 = __vcmpne4((int)(signs & 0x08040201u), 0);
        const int s1 = __vcmpne4((int)(signs & 0x80402010u), 0);
        gl[l] = __vsub4((int)gp.x ^ s0, s0);
        gh[l] = __vsub4((int)gp.y ^ s1, s1);
    }
    const float dw = __half2float(b->d) * (0.5f + (float)(aux32 >> 28)) * 0.25f;
    #pragma unroll
    for (int t = 0; t < B_TOK; ++t) {
        const block_q8_1* bx = x_q8 + t * x_stride_blk + kbx * 8 + sub8;
        int sumi = 0;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            sumi = __dp4a(gl[l], get_int_b4(bx->qs, 2*l + 0), sumi);
            sumi = __dp4a(gh[l], get_int_b4(bx->qs, 2*l + 1), sumi);
        }
        acc[t] += dw * __low2float(bx->ds) * (float)sumi;
    }
}

// 13. IQ1_M (1 super-block of 256 = 8 groups of 32)
template<int B_TOK>
__device__ __forceinline__ void dot256_sub8_iq1_m(
    const void* __restrict__ row_ptr, int kbx, int sub8,
    const block_q8_1* __restrict__ x_q8, int x_stride_blk,
    float acc[B_TOK]
) {
    const block_iq1_m* b = reinterpret_cast<const block_iq1_m*>(row_ptr) + kbx;
    const int qs_packed = get_int_b4(b->qs, sub8);
    const uint8_t* qs = reinterpret_cast<const uint8_t*>(&qs_packed);

    int g0[4], g1[4];
    float delta[4];
    #pragma unroll
    for (int l = 0; l < 4; ++l) {
        const int qhl = b->qh[2 * sub8 + (l >> 1)] >> (4 * (l & 1));
        const int grid = (int)iq1s_grid_gpu[qs[l] | ((qhl & 0x07) << 8)];
        g0[l] = (grid >> 0) & 0x0F0F0F0F;
        g1[l] = (grid >> 4) & 0x0F0F0F0F;
        delta[l] = (qhl & 0x08) ? (-1.0f - IQ1M_DELTA) : (-1.0f + IQ1M_DELTA);
    }

    const uint16_t* sc = reinterpret_cast<const uint16_t*>(b->scales);
    iq1m_scale_t scale;
    scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0u) | ((sc[2] >> 4) & 0x0F00u) | (sc[3] & 0xF000u);
    const float db = __half2float(scale.f16);
    const int tmp = sc[sub8 >> 1] >> (6 * (sub8 & 1));
    const float sc0 = db * (float)(2 * ((tmp >> 0) & 0x07) + 1);
    const float sc1 = db * (float)(2 * ((tmp >> 3) & 0x07) + 1);

    #pragma unroll
    for (int t = 0; t < B_TOK; ++t) {
        const block_q8_1* bx = x_q8 + t * x_stride_blk + kbx * 8 + sub8;
        int sumi0 = 0, sumi1 = 0;
        float sumy_f[4];
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const int u0 = get_int_b4(bx->qs, 2*l + 0);
            const int u1 = get_int_b4(bx->qs, 2*l + 1);
            int sumy = __dp4a(u0, 0x01010101, 0);
            sumy     = __dp4a(u1, 0x01010101, sumy);
            sumy_f[l] = (float)sumy;
            if (l < 2) {
                sumi0  = __dp4a(g0[l], u0, sumi0);
                sumi0  = __dp4a(g1[l], u1, sumi0);
            } else {
                sumi1  = __dp4a(g0[l], u0, sumi1);
                sumi1  = __dp4a(g1[l], u1, sumi1);
            }
        }
        float d8 = __low2float(bx->ds);
        float sf0 = fmaf(delta[1], sumy_f[1], delta[0] * sumy_f[0]);
        float sf1 = fmaf(delta[3], sumy_f[3], delta[2] * sumy_f[2]);
        float inner = fmaf((float)sumi1 + sf1, sc1, ((float)sumi0 + sf0) * sc0);
        acc[t] = fmaf(d8, inner, acc[t]);
    }
}

// ============================================================================
// Runtime-dispatched single-row 256-elem dot helper (all 13 quant types!)
// Also supports compile-time template dispatch for zero branch overhead in hot loops.
// ============================================================================
template<int GTYPE, int B_TOK>
__device__ __forceinline__ void dot256_sub8_typed(
    const void* __restrict__ row_ptr, int kbx, int sub8,
    const block_q8_1* __restrict__ x_q8, int x_stride_blk,
    float acc[B_TOK]
) {
    if constexpr      (GTYPE == GGML_TYPE_Q8_0)    dot256_sub8_q8_0<B_TOK>(row_ptr, kbx, sub8, x_q8, x_stride_blk, acc);
    else if constexpr (GTYPE == GGML_TYPE_Q4_0)    dot256_sub8_q4_0<B_TOK>(row_ptr, kbx, sub8, x_q8, x_stride_blk, acc);
    else if constexpr (GTYPE == GGML_TYPE_IQ4_NL)  dot256_sub8_iq4_nl<B_TOK>(row_ptr, kbx, sub8, x_q8, x_stride_blk, acc);
    else if constexpr (GTYPE == GGML_TYPE_IQ4_XS)  dot256_sub8_iq4_xs<B_TOK>(row_ptr, kbx, sub8, x_q8, x_stride_blk, acc);
    else if constexpr (GTYPE == GGML_TYPE_Q4_K)    dot256_sub8_q4_K<B_TOK>(row_ptr, kbx, sub8, x_q8, x_stride_blk, acc);
    else if constexpr (GTYPE == GGML_TYPE_Q5_K)    dot256_sub8_q5_K<B_TOK>(row_ptr, kbx, sub8, x_q8, x_stride_blk, acc);
    else if constexpr (GTYPE == GGML_TYPE_Q6_K)    dot256_sub8_q6_K<B_TOK>(row_ptr, kbx, sub8, x_q8, x_stride_blk, acc);
    else if constexpr (GTYPE == GGML_TYPE_IQ3_S)   dot256_sub8_iq3_s<B_TOK>(row_ptr, kbx, sub8, x_q8, x_stride_blk, acc);
    else if constexpr (GTYPE == GGML_TYPE_IQ3_XXS) dot256_sub8_iq3_xxs<B_TOK>(row_ptr, kbx, sub8, x_q8, x_stride_blk, acc);
    else if constexpr (GTYPE == GGML_TYPE_IQ2_S)   dot256_sub8_iq2_s<B_TOK>(row_ptr, kbx, sub8, x_q8, x_stride_blk, acc);
    else if constexpr (GTYPE == GGML_TYPE_IQ2_XS)  dot256_sub8_iq2_xs<B_TOK>(row_ptr, kbx, sub8, x_q8, x_stride_blk, acc);
    else if constexpr (GTYPE == GGML_TYPE_IQ2_XXS) dot256_sub8_iq2_xxs<B_TOK>(row_ptr, kbx, sub8, x_q8, x_stride_blk, acc);
    else if constexpr (GTYPE == GGML_TYPE_IQ1_M)   dot256_sub8_iq1_m<B_TOK>(row_ptr, kbx, sub8, x_q8, x_stride_blk, acc);
}

// ============================================================================
// Exact FP16 Dequantizers (1 warp = 32 threads per 256-elem super-block)
// Used for fast prefill (T >= 16) via Ampere/Ada/Blackwell FP16 Tensor Cores!
// ============================================================================
template<int GTYPE>
__device__ __forceinline__ void dequant256_warp32_to_half(
    const void* __restrict__ row_ptr, int kbx, half* __restrict__ dst256, int lane
) {
    if constexpr (GTYPE == GGML_TYPE_BF16) {
        const __nv_bfloat16* src = reinterpret_cast<const __nv_bfloat16*>(row_ptr) + kbx * 256;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int idx = lane + i * 32;
            dst256[idx] = __float2half(__bfloat162float(src[idx]));
        }
    } else if constexpr (GTYPE == GGML_TYPE_F32) {
        const float* src = reinterpret_cast<const float*>(row_ptr) + kbx * 256;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int idx = lane + i * 32;
            dst256[idx] = __float2half(src[idx]);
        }
    } else if constexpr (GTYPE == GGML_TYPE_Q8_0) {
        const block_q8_0* b = reinterpret_cast<const block_q8_0*>(row_ptr) + kbx * 8;
        int ib = lane >> 2;         // 0..7
        int ir = (lane & 3) * 8;    // 0, 8, 16, 24
        float d = __half2float(b[ib].d);
        #pragma unroll
        for (int j = 0; j < 8; ++j) dst256[ib * 32 + ir + j] = __float2half(d * (float)b[ib].qs[ir + j]);
    } else if constexpr (GTYPE == GGML_TYPE_Q4_0) {
        const block_q4_0* b = reinterpret_cast<const block_q4_0*>(row_ptr) + kbx * 8;
        int ib = lane >> 2;
        int ir = (lane & 3) * 4;
        float d = __half2float(b[ib].d);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint8_t q = b[ib].qs[ir + j];
            dst256[ib * 32 + ir + j +  0] = __float2half(((float)(q & 0xF) - 8.0f) * d);
            dst256[ib * 32 + ir + j + 16] = __float2half(((float)(q >>  4) - 8.0f) * d);
        }
    } else if constexpr (GTYPE == GGML_TYPE_IQ4_NL) {
        const block_iq4_nl* b = reinterpret_cast<const block_iq4_nl*>(row_ptr) + kbx * 8;
        int ib = lane & 7;
        int il = (lane >> 3) * 4;
        float d = __half2float(b[ib].d);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint8_t q = b[ib].qs[il + j];
            dst256[ib * 32 + il + j +  0] = __float2half(d * (float)kvalues_iq4nl[q & 0xF]);
            dst256[ib * 32 + il + j + 16] = __float2half(d * (float)kvalues_iq4nl[q >>  4]);
        }
    } else if constexpr (GTYPE == GGML_TYPE_IQ4_XS) {
        const block_iq4_xs* x = reinterpret_cast<const block_iq4_xs*>(row_ptr) + kbx;
        int il = lane >> 3;
        int ib = lane & 7;
        const uint8_t* q4 = x->qs + 16 * ib + 4 * il;
        int ls = ((x->scales_l[ib >> 1] >> (4 * (ib & 1))) & 0xF) | (((x->scales_h >> (2 * ib)) & 3) << 4);
        float d = __half2float(x->d) * (float)(ls - 32);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            dst256[32 * ib + 4 * il + j +  0] = __float2half(d * (float)kvalues_iq4nl[q4[j] & 0xF]);
            dst256[32 * ib + 4 * il + j + 16] = __float2half(d * (float)kvalues_iq4nl[q4[j] >>  4]);
        }
    } else if constexpr (GTYPE == GGML_TYPE_Q4_K) {
        const block_q4_K* x = reinterpret_cast<const block_q4_K*>(row_ptr) + kbx;
        int il = lane >> 3;
        int ir = lane & 7;
        float2 dm = __half22float2(x->dm);
        uint8_t sc, m;
        get_scale_min_k4(2 * il + 0, x->scales, sc, m);
        float d1 = dm.x * sc, m1 = dm.y * m;
        get_scale_min_k4(2 * il + 1, x->scales, sc, m);
        float d2 = dm.x * sc, m2 = dm.y * m;
        const uint8_t* q = x->qs + 32 * il + 4 * ir;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            dst256[64 * il + 4 * ir + l +  0] = __float2half(d1 * (float)(q[l] & 0xF) - m1);
            dst256[64 * il + 4 * ir + l + 32] = __float2half(d2 * (float)(q[l] >>  4) - m2);
        }
    } else if constexpr (GTYPE == GGML_TYPE_Q5_K) {
        const block_q5_K* x = reinterpret_cast<const block_q5_K*>(row_ptr) + kbx;
        float2 dm = __half22float2(x->dm);
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            int tid = lane + p * 32;
            int il = tid >> 4;
            int ir = tid & 15;
            uint8_t sc, m;
            get_scale_min_k4(2 * il + 0, x->scales, sc, m);
            float d1 = dm.x * sc, m1 = dm.y * m;
            get_scale_min_k4(2 * il + 1, x->scales, sc, m);
            float d2 = dm.x * sc, m2 = dm.y * m;
            const uint8_t* ql = x->qs + 32 * il + 2 * ir;
            const uint8_t* qh = x->qh + 2 * ir;
            uint8_t hm = 1u << (2 * il);
            dst256[64 * il + 2 * ir +  0] = __float2half(d1 * (float)((ql[0] & 0xF) + ((qh[0] & hm) ? 16 : 0)) - m1);
            dst256[64 * il + 2 * ir +  1] = __float2half(d1 * (float)((ql[1] & 0xF) + ((qh[1] & hm) ? 16 : 0)) - m1);
            hm <<= 1;
            dst256[64 * il + 2 * ir + 32] = __float2half(d2 * (float)((ql[0] >>  4) + ((qh[0] & hm) ? 16 : 0)) - m2);
            dst256[64 * il + 2 * ir + 33] = __float2half(d2 * (float)((ql[1] >>  4) + ((qh[1] & hm) ? 16 : 0)) - m2);
        }
    } else if constexpr (GTYPE == GGML_TYPE_Q6_K) {
        const block_q6_K* x = reinterpret_cast<const block_q6_K*>(row_ptr) + kbx;
        float d = __half2float(x->d);
        #pragma unroll
        for (int ip = 0; ip < 2; ++ip) {
            int il = lane;
            int is = 8 * ip + (il >> 4);
            const uint8_t* ql = x->ql + 64 * ip + il;
            uint8_t qh = x->qh[32 * ip + il];
            const int8_t* sc = x->scales + is;
            dst256[128 * ip + il +  0] = __float2half(d * (float)sc[0] * (float)((int)((ql[ 0] & 0xF) | (((qh >> 0) & 3) << 4)) - 32));
            dst256[128 * ip + il + 32] = __float2half(d * (float)sc[2] * (float)((int)((ql[32] & 0xF) | (((qh >> 2) & 3) << 4)) - 32));
            dst256[128 * ip + il + 64] = __float2half(d * (float)sc[4] * (float)((int)((ql[ 0] >>  4) | (((qh >> 4) & 3) << 4)) - 32));
            dst256[128 * ip + il + 96] = __float2half(d * (float)sc[6] * (float)((int)((ql[32] >>  4) | (((qh >> 6) & 3) << 4)) - 32));
        }
    } else if constexpr (GTYPE == GGML_TYPE_IQ3_S) {
        const block_iq3_s* x = reinterpret_cast<const block_iq3_s*>(row_ptr) + kbx;
        int il = lane >> 3, ib = lane & 7;
        const uint8_t* qs = x->qs + 8 * ib;
        const uint8_t* g1 = reinterpret_cast<const uint8_t*>(iq3s_grid + (qs[2*il+0] | ((x->qh[ib] << (8 - 2*il)) & 256)));
        const uint8_t* g2 = reinterpret_cast<const uint8_t*>(iq3s_grid + (qs[2*il+1] | ((x->qh[ib] << (7 - 2*il)) & 256)));
        float d = __half2float(x->d) * (float)(1 + 2 * ((x->scales[ib >> 1] >> (4 * (ib & 1))) & 0xF));
        uint8_t signs = x->signs[4 * ib + il];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            dst256[32 * ib + 8 * il + j + 0] = __float2half(d * (float)g1[j] * ((signs & kmask_iq2xs[j + 0]) ? -1.0f : 1.0f));
            dst256[32 * ib + 8 * il + j + 4] = __float2half(d * (float)g2[j] * ((signs & kmask_iq2xs[j + 4]) ? -1.0f : 1.0f));
        }
    } else if constexpr (GTYPE == GGML_TYPE_IQ3_XXS) {
        const block_iq3_xxs* x = reinterpret_cast<const block_iq3_xxs*>(row_ptr) + kbx;
        int il = lane >> 3, ib = lane & 7;
        const uint8_t* q3 = x->qs + 8 * ib;
        const uint16_t* gas = reinterpret_cast<const uint16_t*>(x->qs + QK_K / 4) + 2 * ib;
        uint32_t aux32 = (uint32_t)gas[0] | ((uint32_t)gas[1] << 16);
        const uint8_t* g1 = reinterpret_cast<const uint8_t*>(iq3xxs_grid + q3[2*il + 0]);
        const uint8_t* g2 = reinterpret_cast<const uint8_t*>(iq3xxs_grid + q3[2*il + 1]);
        float d = __half2float(x->d) * (0.5f + (float)(aux32 >> 28)) * 0.5f;
        uint8_t signs = ksigns_iq2xs[(aux32 >> (7 * il)) & 127];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            dst256[32 * ib + 8 * il + j + 0] = __float2half(d * (float)g1[j] * ((signs & kmask_iq2xs[j + 0]) ? -1.0f : 1.0f));
            dst256[32 * ib + 8 * il + j + 4] = __float2half(d * (float)g2[j] * ((signs & kmask_iq2xs[j + 4]) ? -1.0f : 1.0f));
        }
    } else if constexpr (GTYPE == GGML_TYPE_IQ2_S) {
        const block_iq2_s* x = reinterpret_cast<const block_iq2_s*>(row_ptr) + kbx;
        int il = lane >> 3, ib = lane & 7;
        const uint8_t* g = reinterpret_cast<const uint8_t*>(iq2s_grid + (x->qs[4*ib+il] | ((x->qh[ib] << (8 - 2*il)) & 0x300)));
        float d = __half2float(x->d) * (0.5f + (float)((x->scales[ib] >> (4 * (il >> 1))) & 0xF)) * 0.25f;
        uint8_t signs = x->qs[QK_K / 8 + 4 * ib + il];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            dst256[32 * ib + 8 * il + j] = __float2half(d * (float)g[j] * ((signs & kmask_iq2xs[j]) ? -1.0f : 1.0f));
        }
    } else if constexpr (GTYPE == GGML_TYPE_IQ2_XS) {
        const block_iq2_xs* x = reinterpret_cast<const block_iq2_xs*>(row_ptr) + kbx;
        int il = lane >> 3, ib = lane & 7;
        const uint16_t* q2 = x->qs + 4 * ib;
        const uint8_t* g = reinterpret_cast<const uint8_t*>(iq2xs_grid + (q2[il] & 511));
        float d = __half2float(x->d) * (0.5f + (float)((x->scales[ib] >> (4 * (il >> 1))) & 0xF)) * 0.25f;
        uint8_t signs = ksigns_iq2xs[q2[il] >> 9];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            dst256[32 * ib + 8 * il + j] = __float2half(d * (float)g[j] * ((signs & kmask_iq2xs[j]) ? -1.0f : 1.0f));
        }
    } else if constexpr (GTYPE == GGML_TYPE_IQ2_XXS) {
        const block_iq2_xxs* x = reinterpret_cast<const block_iq2_xxs*>(row_ptr) + kbx;
        int il = lane >> 3, ib = lane & 7;
        const uint16_t* q2 = x->qs + 4 * ib;
        const uint8_t* aux8 = reinterpret_cast<const uint8_t*>(q2);
        const uint8_t* g = reinterpret_cast<const uint8_t*>(iq2xxs_grid + aux8[il]);
        uint32_t aux32 = (uint32_t)q2[2] | ((uint32_t)q2[3] << 16);
        float d = __half2float(x->d) * (0.5f + (float)(aux32 >> 28)) * 0.25f;
        uint8_t signs = ksigns_iq2xs[(aux32 >> (7 * il)) & 127];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            dst256[32 * ib + 8 * il + j] = __float2half(d * (float)g[j] * ((signs & kmask_iq2xs[j]) ? -1.0f : 1.0f));
        }
    } else if constexpr (GTYPE == GGML_TYPE_IQ1_M) {
        const block_iq1_m* x = reinterpret_cast<const block_iq1_m*>(row_ptr) + kbx;
        int il = lane >> 3, ib = lane & 7;
        const uint16_t* sc = reinterpret_cast<const uint16_t*>(x->scales);
        iq1m_scale_t scale;
        scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0u) | ((sc[2] >> 4) & 0x0F00u) | (sc[3] & 0xF000u);
        int ib16 = 2 * ib + (il >> 1);
        float d = __half2float(scale.f16) * (float)(2 * ((sc[ib16 >> 2] >> (3 * (ib16 & 3))) & 7) + 1);
        float delta = (x->qh[2 * ib + (il >> 1)] & (0x08 << (4 * (il & 1)))) ? (-1.0f - IQ1M_DELTA) : (-1.0f + IQ1M_DELTA);
        uint32_t grid32[2];
        grid32[0] = iq1s_grid_gpu[x->qs[4 * ib + il] | (((x->qh[2 * ib + (il >> 1)] >> (4 * (il & 1))) & 7) << 8)];
        grid32[1] = (grid32[0] >> 4) & 0x0F0F0F0Fu;
        grid32[0] &= 0x0F0F0F0Fu;
        const int8_t* q = reinterpret_cast<const int8_t*>(grid32);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            dst256[32 * ib + 8 * il + j] = __float2half(d * ((float)q[j] + delta));
        }
    }
}

} // namespace q4iq
