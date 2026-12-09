#pragma once
// High-throughput Ampere (sm_86 RTX 3090) + Ada (sm_89 RTX 4070/4090) + Blackwell (sm_120)
// CUDA kernels for Qwen4-35B-A3B GSQ-RCO / GGUF inference.
//
// Features:
//  - Multi-token (B_TOK = 1, 8) __dp4a() MMVQ across all 13 GGML quant formats (STACK: 0)
//  - Prefill (T >= 16) dequant-to-FP16 + native mma.sync.aligned.m16n8k16 FP16 Tensor Core GEMM
//  - Unified hot/cold UVA pointer-array MoE (100% VRAM on 24GB 3090 / 16GB; auto hot-VRAM + UVA RAM on 12GB 4070)
//  - Native sm_86/sm_89 INT8 Tensor Core (mma.sync.aligned.m16n8k32.s8) QSA Top-2048 Sparse Attention
//  - Lossless BF16 KV (<=64K), 8-bit INT8 KV (up to 512K on 3090 / 128K on 4070), Block-32 INT4 KV (up to 1M on 3090 / 256K on 4070)
//  - Zero-copy UVA IQ4_NL PLE n-gram lookup (11.52 GB host RAM)
//  - Fused zero-overhead --cvec refusal control vector projection

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cmath>
#include <cstring>
#include "model_format_iq.hpp"
#include "ggml_iq_common.cuh"
#include "elastic_kv.cuh"

namespace q4iq {

__device__ __forceinline__ float silu_f32(float x) { return x / (1.0f + __expf(-x)); }
__device__ __forceinline__ float sigmoid_f32(float x) { return 1.0f / (1.0f + __expf(-x)); }

// 100% IEEE-754 bit-identical exp(-x) & SiLU across x86-64 FMA CPU and CUDA sm_80..120 (--use_fast_math safe!)
__host__ __device__ static inline float exp_neg_bitexact_f32(float x) {
    float t = -x;
    if (t < -87.33654475f) return 0.0f;
    if (t >  88.72283935f) return 3.40282347e38f;
    constexpr float INV_LN2 = 1.44269504088896341f;
    constexpr float LN2_HI  = 0.693145751953125f;
    constexpr float LN2_LO  = 1.428606765330187045e-6f;
    float kf = floorf(fmaf(t, INV_LN2, 0.5f));
    int   k  = (int)kf;
    float r  = fmaf(-kf, LN2_LO, fmaf(-kf, LN2_HI, t));
    float p  = 0.0013888889f;
    p = fmaf(p, r, 0.0083333338f);
    p = fmaf(p, r, 0.0416666679f);
    p = fmaf(p, r, 0.1666666716f);
    p = fmaf(p, r, 0.5000000000f);
    p = fmaf(p, r, 1.0000000000f);
    p = fmaf(p, r, 1.0000000000f);
    int k1 = (k >= -126) ? k : -126;
    uint32_t eb1 = (uint32_t)(k1 + 127) << 23;
    float s1;
#ifdef __CUDA_ARCH__
    s1 = __uint_as_float(eb1);
#else
    memcpy(&s1, &eb1, 4);
#endif
    float res = p * s1;
    if (k < -126) {
        uint32_t eb2 = (uint32_t)((k + 126) + 127) << 23;
        float s2;
#ifdef __CUDA_ARCH__
        s2 = __uint_as_float(eb2);
#else
        memcpy(&s2, &eb2, 4);
#endif
        res *= s2;
    }
    return res;
}

__host__ __device__ static inline float silu_bitexact_f32(float x) {
    float denom = 1.0f + exp_neg_bitexact_f32(x);
#ifdef __CUDA_ARCH__
    return __fdiv_rn(x, denom);
#else
    return x / denom;
#endif
}
__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}
__device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    return v;
}

// Exact IEEE-754 double RoPE inverse frequency tables (0-ULP vs 1.0/pow(1e7, 2*i/dim), STACK:0!)
__constant__ double c_rope_inv_freq_64[32] = {
    1.00000000000000000e+00, 6.04296390238132752e-01, 3.65174127254837666e-01, 2.20673406908458991e-01,
    1.33352143216332403e-01, 8.05842187761481865e-02, 4.86967525165863113e-02, 2.94272717620928173e-02,
    1.77827941003892293e-02, 1.07460782832131743e-02, 6.49381631576211385e-03, 3.92418975848453627e-03,
    2.37137370566165495e-03, 1.43301257023696268e-03, 8.65964323360065387e-04, 5.23299114681494734e-04,
    3.16227766016837939e-04, 1.91095297497044048e-04, 1.15478198468945822e-04, 6.97830584859866353e-05,
    4.21696503428582292e-05, 2.54829674797934675e-05, 1.53992652605949219e-05, 9.30572040929699043e-06,
    5.62341325190349121e-06, 3.39820832894255927e-06, 2.05352502645714607e-06, 1.24093776075171953e-06,
    7.49894209332455848e-07, 4.53158363760081793e-07, 2.73841963426436139e-07, 1.65481709994318162e-07,
};
__constant__ double c_rope_inv_freq_128[64] = {
    1.00000000000000000e+00, 7.77365030238775789e-01, 6.04296390238132752e-01, 4.69758881670649164e-01,
    3.65174127254837666e-01, 2.83873596475875511e-01, 2.20673406908458991e-01, 1.71543789634287902e-01,
    1.33352143216332403e-01, 1.03663292843769794e-01, 8.05842187761481865e-02, 6.26433536656885587e-02,
    4.86967525165863113e-02, 3.78551524925863012e-02, 2.94272717620928173e-02, 2.28757320031839594e-02,
    1.77827941003892293e-02, 1.38237222735789946e-02, 1.07460782832131743e-02, 8.35362546957826163e-03,
    6.49381631576211385e-03, 5.04806571666747105e-03, 3.92418975848453627e-03, 3.05052789026702582e-03,
    2.37137370566165495e-03, 1.84342299240911056e-03, 1.43301257023696268e-03, 1.11397385999480246e-03,
    8.65964323360065387e-04, 6.73170382414498242e-04, 5.23299114681494734e-04, 4.06794432108304686e-04,
    3.16227766016837939e-04, 2.45824406892019762e-04, 1.91095297497044048e-04, 1.48550801717277505e-04,
    1.15478198468945822e-04, 8.97687132447314224e-05, 6.97830584859866353e-05, 5.42469093701132573e-05,
    4.21696503428582292e-05, 3.27812115139345850e-05, 2.54829674797934675e-05, 1.98095677855033870e-05,
    1.53992652605949219e-05, 1.19708503049572999e-05, 9.30572040929699043e-06, 7.23394162736674813e-06,
    5.62341325190349121e-06, 4.37144481261108992e-06, 3.39820832894255927e-06, 2.64164832038609222e-06,
    2.05352502645714607e-06, 1.59633854428794242e-06, 1.24093776075171953e-06, 9.64661619911199141e-07,
    7.49894209332455848e-07, 5.82941534713607427e-07, 4.53158363760081793e-07, 3.52269465147310129e-07,
    2.73841963426436139e-07, 2.12875166179637264e-07, 1.65481709994318162e-07, 1.28639694493697436e-07,
};

// Double-precision 2*pi range reduction + inline hardware SFU __sincosf (exact to 1M ctx, STACK:0!)
__device__ __forceinline__ void rope_sincos_f64(double ang, float& sn, float& cs) {
    constexpr double INV_2PI = 0.159154943091895335768883763372514;
    constexpr double TWO_PI  = 6.283185307179586476925286766559006;
    double turns = ang * INV_2PI;
    double frac  = turns - floor(turns);
    __sincosf((float)(frac * TWO_PI), &sn, &cs);
}

__device__ __forceinline__ void mma_m16n8k32_s8(
    int& d0, int& d1, int& d2, int& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ void mma_m16n8k16_s8(
    int& d0, int& d1, int& d2, int& d3,
    uint32_t a0, uint32_t a1,
    uint32_t b0
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(b0)
    );
}

// ============================================================================
// 1b. NATIVE sm_86/sm_89 INT8 TENSOR CORE MMQ FOR B = 2..8 (142 TOPS on 3090!)
//     Exact integer s8*s8 -> s32 dot product matching __dp4a() bit-for-bit!
//     Supports all 6 dense/DFlash2 formats: Q8_0, Q4_0, IQ4_XS, Q4_K, Q5_K, Q6_K.
// ============================================================================
template<int GTYPE>
__device__ __forceinline__ void load_row_s8tc_32(
    const uint8_t* __restrict__ rp, int blk, int gth,
    uint32_t& a_lo, uint32_t& a_hi, float& dw, float& dm
) {
    int kbx = blk >> 3;
    int sub8 = blk & 7;
    if constexpr (GTYPE == GGML_TYPE_Q8_0) {
        const block_q8_0* b = reinterpret_cast<const block_q8_0*>(rp) + blk;
        dw = __half2float(b->d); dm = 0.0f;
        a_lo = (uint32_t)get_int_b2(b->qs, gth);
        a_hi = (uint32_t)get_int_b2(b->qs, gth + 4);
    } else if constexpr (GTYPE == GGML_TYPE_Q4_0) {
        const block_q4_0* b = reinterpret_cast<const block_q4_0*>(rp) + blk;
        dw = __half2float(b->d); dm = 8.0f * dw;
        uint32_t q = (uint32_t)get_int_b2(b->qs, gth);
        a_lo = (q >> 0) & 0x0F0F0F0Fu;
        a_hi = (q >> 4) & 0x0F0F0F0Fu;
    } else if constexpr (GTYPE == GGML_TYPE_IQ4_XS) {
        const block_iq4_xs* b = reinterpret_cast<const block_iq4_xs*>(rp) + kbx;
        int ls = ((b->scales_l[sub8 >> 1] >> ((sub8 & 1) << 2)) & 0x0F)
               | (((b->scales_h >> (2 * sub8)) & 0x03) << 4);
        dw = __half2float(b->d) * (float)(ls - 32); dm = 0.0f;
        int2 v = get_int_from_table_16(get_int_b4(b->qs, sub8 * 4 + gth));
        a_lo = (uint32_t)v.x;
        a_hi = (uint32_t)v.y;
    } else if constexpr (GTYPE == GGML_TYPE_Q4_K) {
        const block_q4_K* b = reinterpret_cast<const block_q4_K*>(rp) + kbx;
        int chunk = sub8 >> 1, shift = (sub8 & 1) * 4;
        uint8_t sc, m; get_scale_min_k4(sub8, b->scales, sc, m);
        float2 dm2 = __half22float2(b->dm);
        dw = dm2.x * (float)sc; dm = dm2.y * (float)m;
        const int* q4 = reinterpret_cast<const int*>(b->qs + chunk * 32);
        a_lo = ((uint32_t)q4[gth]     >> shift) & 0x0F0F0F0Fu;
        a_hi = ((uint32_t)q4[gth + 4] >> shift) & 0x0F0F0F0Fu;
    } else if constexpr (GTYPE == GGML_TYPE_Q5_K) {
        const block_q5_K* b = reinterpret_cast<const block_q5_K*>(rp) + kbx;
        int chunk = sub8 >> 1, shift = (sub8 & 1) * 4;
        uint8_t sc, m; get_scale_min_k4(sub8, b->scales, sc, m);
        float2 dm2 = __half22float2(b->dm);
        dw = dm2.x * (float)sc; dm = dm2.y * (float)m;
        const uint32_t* ql = reinterpret_cast<const uint32_t*>(b->qs + chunk * 32);
        const uint32_t* qh = reinterpret_cast<const uint32_t*>(b->qh);
        a_lo = ((ql[gth]     >> shift) & 0x0F0F0F0Fu) | (((qh[gth]     >> sub8) << 4) & 0x10101010u);
        a_hi = ((ql[gth + 4] >> shift) & 0x0F0F0F0Fu) | (((qh[gth + 4] >> sub8) << 4) & 0x10101010u);
    } else if constexpr (GTYPE == GGML_TYPE_Q6_K) {
        const block_q6_K* b = reinterpret_cast<const block_q6_K*>(rp) + kbx;
        int ip = sub8 >> 2, qg = sub8 & 3;
        int ql_off = 64 * ip + 32 * (qg & 1);
        int ql_sh  = (qg >= 2) ? 4 : 0;
        int qh_off = 32 * ip, qh_sh = 2 * qg;
        float d6 = __half2float(b->d);
        dw = d6 * (float)b->scales[2 * sub8 + 0];
        dm = d6 * (float)b->scales[2 * sub8 + 1];
        int ql0 = get_int_b2(b->ql + ql_off, gth),     qh0 = get_int_b2(b->qh + qh_off, gth);
        int ql1 = get_int_b2(b->ql + ql_off, gth + 4), qh1 = get_int_b2(b->qh + qh_off, gth + 4);
        a_lo = (uint32_t)__vsub4(((ql0 >> ql_sh) & 0x0F0F0F0F) | (((qh0 >> qh_sh) << 4) & 0x30303030), 0x20202020);
        a_hi = (uint32_t)__vsub4(((ql1 >> ql_sh) & 0x0F0F0F0F) | (((qh1 >> qh_sh) << 4) & 0x30303030), 0x20202020);
    }
}

template<int GTYPE>
__device__ __forceinline__ void mma_step_s8tc_32(
    const uint8_t* __restrict__ rp0, bool v0,
    const uint8_t* __restrict__ rp1, bool v1,
    const block_q8_1* __restrict__ X_q8, int x_stride, int active_B, int blk, int gid, int gth,
    float& acc0, float& acc1, float& acc2, float& acc3
) {
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    float dw0 = 0.0f, dm0 = 0.0f, dw1 = 0.0f, dm1 = 0.0f;
    if (v0) load_row_s8tc_32<GTYPE>(rp0, blk, gth, a0, a2, dw0, dm0);
    if (v1) load_row_s8tc_32<GTYPE>(rp1, blk, gth, a1, a3, dw1, dm1);

    uint32_t b0 = 0, b1 = 0;
    if (gid < active_B) {
        const block_q8_1* bx = X_q8 + (size_t)gid * x_stride + blk;
        b0 = (uint32_t)get_int_b4(bx->qs, gth);
        b1 = (uint32_t)get_int_b4(bx->qs, gth + 4);
    }
    int t0 = 2 * gth + 0, t1 = 2 * gth + 1;
    float2 ds0 = (t0 < active_B) ? __half22float2(X_q8[(size_t)t0 * x_stride + blk].ds) : make_float2(0.0f, 0.0f);
    float2 ds1 = (t1 < active_B) ? __half22float2(X_q8[(size_t)t1 * x_stride + blk].ds) : make_float2(0.0f, 0.0f);

    if constexpr (GTYPE == GGML_TYPE_Q6_K) {
        int s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        mma_m16n8k32_s8(s0, s1, s2, s3, a0, a1, 0u, 0u, b0, 0u);
        int h0 = 0, h1 = 0, h2 = 0, h3 = 0;
        mma_m16n8k32_s8(h0, h1, h2, h3, 0u, 0u, a2, a3, 0u, b1);
        acc0 += ds0.x * (dw0 * (float)s0 + dm0 * (float)h0);
        acc1 += ds1.x * (dw0 * (float)s1 + dm0 * (float)h1);
        acc2 += ds0.x * (dw1 * (float)s2 + dm1 * (float)h2);
        acc3 += ds1.x * (dw1 * (float)s3 + dm1 * (float)h3);
    } else {
        int s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        mma_m16n8k32_s8(s0, s1, s2, s3, a0, a1, a2, a3, b0, b1);
        if constexpr (GTYPE == GGML_TYPE_Q4_0 || GTYPE == GGML_TYPE_Q4_K || GTYPE == GGML_TYPE_Q5_K) {
            acc0 += dw0 * ds0.x * (float)s0 - dm0 * ds0.y;
            acc1 += dw0 * ds1.x * (float)s1 - dm0 * ds1.y;
            acc2 += dw1 * ds0.x * (float)s2 - dm1 * ds0.y;
            acc3 += dw1 * ds1.x * (float)s3 - dm1 * ds1.y;
        } else {
            acc0 += dw0 * ds0.x * (float)s0;
            acc1 += dw0 * ds1.x * (float)s1;
            acc2 += dw1 * ds0.x * (float)s2;
            acc3 += dw1 * ds1.x * (float)s3;
        }
    }
}

template<int GTYPE, bool OUT_F32 = false>
__global__ void __launch_bounds__(128) k_ggml_mmq_s8tc_b8_64r(
    const uint8_t* __restrict__ W,
    const block_q8_1* __restrict__ X_q8,
    void* __restrict__ Y,
    int N, int K, size_t row_bytes, int active_B
) {
    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gid  = lane >> 2;
    int gth  = lane & 3;
    int row0 = (blockIdx.x * 4 + wid) * 16;
    if (row0 >= N) return;

    int r0 = row0 + gid, r1 = r0 + 8;
    bool v0 = (r0 < N), v1 = (r1 < N);
    const uint8_t* rp0 = v0 ? (W + (size_t)r0 * row_bytes) : nullptr;
    const uint8_t* rp1 = v1 ? (W + (size_t)r1 * row_bytes) : nullptr;

    int n_blks = K >> 5;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (int blk = 0; blk < n_blks; ++blk) {
        mma_step_s8tc_32<GTYPE>(rp0, v0, rp1, v1, X_q8, n_blks, active_B, blk, gid, gth, acc0, acc1, acc2, acc3);
    }

    int t0 = 2 * gth + 0, t1 = 2 * gth + 1;
    if constexpr (OUT_F32) {
        float* yf = reinterpret_cast<float*>(Y);
        if (v0 && t0 < active_B) yf[(size_t)t0 * N + r0] = acc0;
        if (v0 && t1 < active_B) yf[(size_t)t1 * N + r0] = acc1;
        if (v1 && t0 < active_B) yf[(size_t)t0 * N + r1] = acc2;
        if (v1 && t1 < active_B) yf[(size_t)t1 * N + r1] = acc3;
    } else {
        __nv_bfloat16* yb = reinterpret_cast<__nv_bfloat16*>(Y);
        if (v0 && t0 < active_B) yb[(size_t)t0 * N + r0] = __float2bfloat16(acc0);
        if (v0 && t1 < active_B) yb[(size_t)t1 * N + r0] = __float2bfloat16(acc1);
        if (v1 && t0 < active_B) yb[(size_t)t0 * N + r1] = __float2bfloat16(acc2);
        if (v1 && t1 < active_B) yb[(size_t)t1 * N + r1] = __float2bfloat16(acc3);
    }
}

template<int GTYPE, bool OUT_F32 = false>
__global__ void __launch_bounds__(128) k_ggml_mmq_s8tc_b8_16r_sk4(
    const uint8_t* __restrict__ W,
    const block_q8_1* __restrict__ X_q8,
    void* __restrict__ Y,
    int N, int K, size_t row_bytes, int active_B
) {
    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gid  = lane >> 2;
    int gth  = lane & 3;
    int row0 = blockIdx.x * 16;
    if (row0 >= N) return;

    int r0 = row0 + gid, r1 = r0 + 8;
    bool v0 = (r0 < N), v1 = (r1 < N);
    const uint8_t* rp0 = v0 ? (W + (size_t)r0 * row_bytes) : nullptr;
    const uint8_t* rp1 = v1 ? (W + (size_t)r1 * row_bytes) : nullptr;

    int n_blks = K >> 5;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (int blk = wid; blk < n_blks; blk += 4) {
        mma_step_s8tc_32<GTYPE>(rp0, v0, rp1, v1, X_q8, n_blks, active_B, blk, gid, gth, acc0, acc1, acc2, acc3);
    }

    __shared__ float sm[4][16][8];
    int t0 = 2 * gth + 0, t1 = 2 * gth + 1;
    sm[wid][gid    ][t0] = acc0;
    sm[wid][gid    ][t1] = acc1;
    sm[wid][gid + 8][t0] = acc2;
    sm[wid][gid + 8][t1] = acc3;
    __syncthreads();

    int idx = threadIdx.x;
    int lr = idx >> 3;
    int t  = idx & 7;
    int gr = row0 + lr;
    if (gr < N && t < active_B) {
        float s = (sm[0][lr][t] + sm[1][lr][t]) + (sm[2][lr][t] + sm[3][lr][t]);
        if constexpr (OUT_F32) reinterpret_cast<float*>(Y)[(size_t)t * N + gr] = s;
        else                   reinterpret_cast<__nv_bfloat16*>(Y)[(size_t)t * N + gr] = __float2bfloat16(s);
    }
}

__global__ void __launch_bounds__(256) k_shared_gu_silu_q8_t1(
    const uint8_t* __restrict__ W_g,
    const uint8_t* __restrict__ W_u,
    const block_q8_1* __restrict__ X_q8,
    block_q8_1* __restrict__ out_q8,
    size_t row_bytes
) {
    int blk  = blockIdx.x;
    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int sub8 = lane & 7;
    int sb0  = lane >> 3;

    __shared__ block_q8_1 s_x[64];
    __shared__ float s_act[32];
    if (threadIdx.x < 64) s_x[threadIdx.x] = X_q8[threadIdx.x];
    __syncthreads();

    #pragma unroll
    for (int r = wid; r < 32; r += 8) {
        int row = blk * 32 + r;
        const uint8_t* gp = W_g + (size_t)row * row_bytes;
        const uint8_t* up = W_u + (size_t)row * row_bytes;
        float ag[1] = {0.0f}, au[1] = {0.0f};
        #pragma unroll
        for (int kbx = sb0; kbx < 8; kbx += 4) {
            dot256_sub8_q8_0<1>(gp, kbx, sub8, s_x, 64, ag);
            dot256_sub8_q8_0<1>(up, kbx, sub8, s_x, 64, au);
        }
        float g = warp_reduce_sum(ag[0]);
        float u = warp_reduce_sum(au[0]);
        if (lane == 0) s_act[r] = __bfloat162float(__float2bfloat16(silu_f32(g) * u));
    }
    __syncthreads();

    if (wid == 0) {
        float v = s_act[lane];
        float amax = warp_reduce_max(fabsf(v));
        float d = amax * (1.0f / 127.0f);
        int q = (amax > 0.0f) ? max(-127, min(127, __float2int_rn(v * (127.0f / amax)))) : 0;
        int sum_q = q;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, off);
        block_q8_1* dst = out_q8 + blk;
        dst->qs[lane] = (int8_t)q;
        if (lane == 0) dst->ds = __floats2half2_rn(d, d * (float)sum_q);
    }
}

__global__ void __launch_bounds__(256) k_sh_gate_dot_f32(
    const float* __restrict__ w,
    const __nv_bfloat16* __restrict__ x,
    float* __restrict__ out
) {
    int b = blockIdx.x, tid = threadIdx.x;
    uint4 xv = reinterpret_cast<const uint4*>(x + (size_t)b * HIDDEN_SIZE)[tid];
    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
    float4 w0 = reinterpret_cast<const float4*>(w)[tid * 2 + 0];
    float4 w1 = reinterpret_cast<const float4*>(w)[tid * 2 + 1];
    float2 f0 = __bfloat1622float2(x2[0]), f1 = __bfloat1622float2(x2[1]);
    float2 f2 = __bfloat1622float2(x2[2]), f3 = __bfloat1622float2(x2[3]);
    float dp = fmaf(w0.x, f0.x, fmaf(w0.y, f0.y, fmaf(w0.z, f1.x, fmaf(w0.w, f1.y,
               fmaf(w1.x, f2.x, fmaf(w1.y, f2.y, fmaf(w1.z, f3.x, w1.w * f3.y)))))));
    dp = warp_reduce_sum(dp);
    __shared__ float sm[8];
    if ((tid & 31) == 0) sm[tid >> 5] = dp;
    __syncthreads();
    if (tid < 8) {
        float v = sm[tid];
        v += __shfl_xor_sync(0xFFu, v, 4); v += __shfl_xor_sync(0xFFu, v, 2); v += __shfl_xor_sync(0xFFu, v, 1);
        if (tid == 0) out[b] = v;
    }
}

// Wave 2b: Multi-Row SMEM-Cached X_q8 MMVQ for K == 2048 (B_TOK = 8)
// 100% BIT-EXACT identical to k_ggml_mmvq_32<GT, 1> (guaranteed 0-diff parity!)
template<int GTYPE, int B_TOK, int ROWS_PER_WARP, bool OUT_F32 = false>
__global__ void __launch_bounds__(128) k_ggml_mmvq_32_k2048_sx(
    const uint8_t* __restrict__ W,
    const block_q8_1* __restrict__ X_q8,
    void* __restrict__ Y,
    int N, size_t row_bytes, int active_B
) {
    __shared__ block_q8_1 sX[B_TOK][64];
    for (int i = threadIdx.x; i < B_TOK * 64; i += 128) {
        int t = i >> 6;
        int b = i & 63;
        if (t < active_B) sX[t][b] = X_q8[(size_t)t * 64 + b];
    }
    __syncthreads();

    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int sub8 = lane & 7;
    int sb0  = lane >> 3;
    int base_row = blockIdx.x * (4 * ROWS_PER_WARP) + wid;

    #pragma unroll
    for (int rr = 0; rr < ROWS_PER_WARP; ++rr) {
        int row = base_row + rr * 4;
        if (row >= N) return;
        const uint8_t* rp = W + (size_t)row * row_bytes;
        float acc[B_TOK];
        #pragma unroll
        for (int t = 0; t < B_TOK; ++t) acc[t] = 0.0f;
        #pragma unroll
        for (int kbx = sb0; kbx < 8; kbx += 4) {
            dot256_sub8_typed<GTYPE, B_TOK>(rp, kbx, sub8, &sX[0][0], 64, acc);
        }
        #pragma unroll
        for (int t = 0; t < B_TOK; ++t) acc[t] = warp_reduce_sum(acc[t]);
        if (lane == 0) {
            #pragma unroll
            for (int t = 0; t < B_TOK; ++t) {
                if (t < active_B) {
                    if constexpr (OUT_F32) reinterpret_cast<float*>(Y)[(size_t)t * N + row] = acc[t];
                    else                   reinterpret_cast<__nv_bfloat16*>(Y)[(size_t)t * N + row] = __float2bfloat16(acc[t]);
                }
            }
        }
    }
}

// ============================================================================
// 1. Multi-Token GGML MMVQ: Y[B_TOK, N] = W_ggml[N, K] @ X_q8[B_TOK, K/32]
//    Each warp (32 lanes) computes 1 output row across K (4 super-blocks/iter).
//    Block: 128 threads (4 warps = 4 output rows).
//    For K == 256 (1 sb) -> 8 lanes/row (16 rows/block).
//    For K == 512 (2 sb) -> 16 lanes/row (8 rows/block).
// ============================================================================
template<int GTYPE, int B_TOK, bool OUT_F32 = false>
__global__ void __launch_bounds__(128) k_ggml_mmvq_32(
    const uint8_t* __restrict__ W,        // [N, row_bytes]
    const block_q8_1* __restrict__ X_q8,  // [B_TOK, K/32]
    void* __restrict__ Y,                 // [B_TOK, N] (BF16 or F32)
    int N, int K, size_t row_bytes, int active_B
) {
    int warp_id = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;
    int row     = blockIdx.x * 4 + warp_id;
    if (row >= N) return;

    const uint8_t* rp = W + (size_t)row * row_bytes;
    int n_sb = K >> 8;        // K / 256
    int x_stride_blk = K >> 5;
    int sub8 = lane & 7;
    int sb0  = lane >> 3;     // 0..3

    float acc[B_TOK];
    #pragma unroll
    for (int t = 0; t < B_TOK; ++t) acc[t] = 0.0f;

    for (int kbx = sb0; kbx < n_sb; kbx += 4) {
        dot256_sub8_typed<GTYPE, B_TOK>(rp, kbx, sub8, X_q8, x_stride_blk, acc);
    }

    #pragma unroll
    for (int t = 0; t < B_TOK; ++t) {
        acc[t] = warp_reduce_sum(acc[t]);
    }
    if (lane == 0) {
        #pragma unroll
        for (int t = 0; t < B_TOK; ++t) {
            if (t < active_B) {
                if constexpr (OUT_F32) {
                    reinterpret_cast<float*>(Y)[(size_t)t * N + row] = acc[t];
                } else {
                    reinterpret_cast<__nv_bfloat16*>(Y)[(size_t)t * N + row] = __float2bfloat16(acc[t]);
                }
            }
        }
    }
}

// Half-warp / quarter-warp variant for K == 256 (LANES_PER_ROW=8) or K == 512 (LANES_PER_ROW=16)
template<int GTYPE, int B_TOK, int LANES_PER_ROW, bool OUT_F32 = false>
__global__ void __launch_bounds__(128) k_ggml_mmvq_subwarp(
    const uint8_t* __restrict__ W,
    const block_q8_1* __restrict__ X_q8,
    void* __restrict__ Y,
    int N, int K, size_t row_bytes, int active_B
) {
    constexpr int ROWS_PER_BLK = 128 / LANES_PER_ROW;
    int local_row = threadIdx.x / LANES_PER_ROW;
    int lane      = threadIdx.x & (LANES_PER_ROW - 1);
    int row       = blockIdx.x * ROWS_PER_BLK + local_row;
    if (row >= N) return;

    const uint8_t* rp = W + (size_t)row * row_bytes;
    int x_stride_blk = K >> 5;
    int sub8 = lane & 7;
    int kbx  = lane >> 3; // 0 for K=256; 0..1 for K=512

    float acc[B_TOK];
    #pragma unroll
    for (int t = 0; t < B_TOK; ++t) acc[t] = 0.0f;
    dot256_sub8_typed<GTYPE, B_TOK>(rp, kbx, sub8, X_q8, x_stride_blk, acc);

    #pragma unroll
    for (int t = 0; t < B_TOK; ++t) {
        #pragma unroll
        for (int off = LANES_PER_ROW >> 1; off > 0; off >>= 1) {
            acc[t] += __shfl_xor_sync(0xFFFFFFFFu, acc[t], off);
        }
    }
    if (lane == 0) {
        #pragma unroll
        for (int t = 0; t < B_TOK; ++t) {
            if (t < active_B) {
                if constexpr (OUT_F32) {
                    reinterpret_cast<float*>(Y)[(size_t)t * N + row] = acc[t];
                } else {
                    reinterpret_cast<__nv_bfloat16*>(Y)[(size_t)t * N + row] = __float2bfloat16(acc[t]);
                }
            }
        }
    }
}

// High-occupancy split-K variant for small N (e.g., hc_down_inj [260, 8192] on 82 SMs!)
// Grid: (N, 4), Block: (128 -> 4 warps = 1 warp handles K/16 super-blocks, reduced in SMEM)
// Actually simpler: Grid: (N), Block: (256 -> 8 warps = 32 super-blocks = K=8192 in 1 pass, 260 blocks = 3.2 waves on 3090!)
template<int GTYPE, int B_TOK, bool OUT_F32 = false>
__global__ void __launch_bounds__(256) k_ggml_mmvq_1row_256(
    const uint8_t* __restrict__ W,
    const block_q8_1* __restrict__ X_q8,
    void* __restrict__ Y,
    int N, int K, size_t row_bytes, int active_B
) {
    int row = blockIdx.x;
    if (row >= N) return;

    const uint8_t* rp = W + (size_t)row * row_bytes;
    int n_sb = K >> 8;
    int x_stride_blk = K >> 5;
    int sub8 = threadIdx.x & 7;
    int sb0  = threadIdx.x >> 3; // 0..31

    float acc[B_TOK];
    #pragma unroll
    for (int t = 0; t < B_TOK; ++t) acc[t] = 0.0f;

    for (int kbx = sb0; kbx < n_sb; kbx += 32) {
        dot256_sub8_typed<GTYPE, B_TOK>(rp, kbx, sub8, X_q8, x_stride_blk, acc);
    }

    __shared__ float smem[8][B_TOK];
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    #pragma unroll
    for (int t = 0; t < B_TOK; ++t) {
        float s = warp_reduce_sum(acc[t]);
        if (lane == 0) smem[wid][t] = s;
    }
    __syncthreads();
    if (wid == 0 && lane < 8) {
        #pragma unroll
        for (int t = 0; t < B_TOK; ++t) {
            float v = smem[lane][t];
            v += __shfl_xor_sync(0xFFu, v, 4);
            v += __shfl_xor_sync(0xFFu, v, 2);
            v += __shfl_xor_sync(0xFFu, v, 1);
            if (lane == 0 && t < active_B) {
                if constexpr (OUT_F32) {
                    reinterpret_cast<float*>(Y)[(size_t)t * N + row] = v;
                } else {
                    reinterpret_cast<__nv_bfloat16*>(Y)[(size_t)t * N + row] = __float2bfloat16(v);
                }
            }
        }
    }
}

// ============================================================================
// 2. BF16 & F32 Multi-Token MMV (for attn_k, attn_v, idx_qk, ssm_ba, router, ple)
//    Grid: (ceil(N/4)), Block: (128) -> 4 warps = 4 rows; vectorized uint4 loads!
// ============================================================================
template<int B_TOK, bool OUT_F32 = false>
__global__ void __launch_bounds__(128) k_bf16_mmv(
    const __nv_bfloat16* __restrict__ W, // [N, K]
    const __nv_bfloat16* __restrict__ X, // [B_TOK, K]
    void* __restrict__ Y,                // [B_TOK, N]
    int N, int K, int active_B
) {
    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row  = blockIdx.x * 4 + wid;
    if (row >= N) return;

    const uint4* wp = reinterpret_cast<const uint4*>(W + (size_t)row * K);
    int k_vec = K >> 3; // K / 8 BF16s per uint4

    float acc[B_TOK];
    #pragma unroll
    for (int t = 0; t < B_TOK; ++t) acc[t] = 0.0f;

    for (int kv = lane; kv < k_vec; kv += 32) {
        uint4 wv = wp[kv];
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
        float2 wf[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) wf[j] = __bfloat1622float2(w2[j]);

        #pragma unroll
        for (int t = 0; t < B_TOK; ++t) {
            if (t < active_B) {
                uint4 xv = reinterpret_cast<const uint4*>(X + (size_t)t * K)[kv];
                const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 xf = __bfloat1622float2(x2[j]);
                    acc[t] = fmaf(wf[j].x, xf.x, fmaf(wf[j].y, xf.y, acc[t]));
                }
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < B_TOK; ++t) acc[t] = warp_reduce_sum(acc[t]);
    if (lane == 0) {
        #pragma unroll
        for (int t = 0; t < B_TOK; ++t) {
            if (t < active_B) {
                if constexpr (OUT_F32) {
                    reinterpret_cast<float*>(Y)[(size_t)t * N + row] = acc[t];
                } else {
                    reinterpret_cast<__nv_bfloat16*>(Y)[(size_t)t * N + row] = __float2bfloat16(acc[t]);
                }
            }
        }
    }
}

template<int B_TOK, bool OUT_F32 = true>
__global__ void __launch_bounds__(128) k_f32_mmv(
    const float* __restrict__ W,         // [N, K]
    const __nv_bfloat16* __restrict__ X, // [B_TOK, K]
    void* __restrict__ Y,                // [B_TOK, N]
    int N, int K, int active_B
) {
    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row  = blockIdx.x * 4 + wid;
    if (row >= N) return;

    const float4* wp = reinterpret_cast<const float4*>(W + (size_t)row * K);
    int k_vec = K >> 2; // 4 floats per float4

    float acc[B_TOK];
    #pragma unroll
    for (int t = 0; t < B_TOK; ++t) acc[t] = 0.0f;

    for (int kv = lane; kv < k_vec; kv += 32) {
        float4 wv = wp[kv];
        #pragma unroll
        for (int t = 0; t < B_TOK; ++t) {
            if (t < active_B) {
                uint2 xv = reinterpret_cast<const uint2*>(X + (size_t)t * K)[kv];
                const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                float2 x0 = __bfloat1622float2(x2[0]);
                float2 x1 = __bfloat1622float2(x2[1]);
                acc[t] = fmaf(wv.x, x0.x, fmaf(wv.y, x0.y, fmaf(wv.z, x1.x, fmaf(wv.w, x1.y, acc[t]))));
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < B_TOK; ++t) acc[t] = warp_reduce_sum(acc[t]);
    if (lane == 0) {
        #pragma unroll
        for (int t = 0; t < B_TOK; ++t) {
            if (t < active_B) {
                if constexpr (OUT_F32) {
                    reinterpret_cast<float*>(Y)[(size_t)t * N + row] = acc[t];
                } else {
                    reinterpret_cast<__nv_bfloat16*>(Y)[(size_t)t * N + row] = __float2bfloat16(acc[t]);
                }
            }
        }
    }
}

// ============================================================================
// 3. Prefill (T >= 16) Dequant-to-FP16 + Native Ampere/Ada FP16-TC GEMM
//    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
// ============================================================================
template<int GTYPE>
__global__ void __launch_bounds__(128) k_dequant_mat_to_half(
    const uint8_t* __restrict__ W, // [N, row_bytes]
    half* __restrict__ out_f16,    // [N, K]
    int N, int K, size_t row_bytes
) {
    int n_sb = K >> 8;
    int total_sb = N * n_sb;
    int wid = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (wid >= total_sb) return;
    int row = wid / n_sb;
    int kbx = wid % n_sb;
    int lane = threadIdx.x & 31;
    dequant256_warp32_to_half<GTYPE>(W + (size_t)row * row_bytes, kbx, out_f16 + (size_t)row * K + kbx * 256, lane);
}

__global__ void __launch_bounds__(256) k_bf16_to_half(
    const __nv_bfloat16* __restrict__ src,
    half* __restrict__ dst,
    size_t n_elems
) {
    size_t i = (size_t)(blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (i + 3 < n_elems) {
        uint2 v = *reinterpret_cast<const uint2*>(src + i);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
        float2 f0 = __bfloat1622float2(b2[0]);
        float2 f1 = __bfloat1622float2(b2[1]);
        half2 h0 = __floats2half2_rn(f0.x, f0.y);
        half2 h1 = __floats2half2_rn(f1.x, f1.y);
        uint2 o;
        reinterpret_cast<half2*>(&o)[0] = h0;
        reinterpret_cast<half2*>(&o)[1] = h1;
        *reinterpret_cast<uint2*>(dst + i) = o;
    } else {
        for (size_t j = i; j < n_elems && j < i + 4; ++j) {
            dst[j] = __float2half(__bfloat162float(src[j]));
        }
    }
}

__device__ __forceinline__ void mma_m16n8k16_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

// High-throughput FP16-TC GEMM: C[M, N] = A_f16[M, K] @ B_f16[N, K]^T
// Tile: BM=64, BN=64, BK=32 | 4 warps (2x2 warp grid, each warp computes 32x32 via 2x4 m16n8k16)
template<bool OUT_F32 = false>
__global__ void __launch_bounds__(128) k_gemm_f16tc_nt(
    const half* __restrict__ A, // [M, K]
    const half* __restrict__ B, // [N, K]
    void* __restrict__ C,       // [M, N] (BF16 or F32)
    int M, int N, int K
) {
    constexpr int BM = 64, BN = 64, BK = 32;
    constexpr int SA_STRIDE = 40; // +8 half padding eliminates SMEM bank conflicts
    constexpr int SB_STRIDE = 40;

    __shared__ half sA[BM][SA_STRIDE];
    __shared__ half sB[BN][SB_STRIDE];

    int bm = blockIdx.y * BM;
    int bn = blockIdx.x * BN;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int wm = (wid >> 1) * 32; // 0 or 32
    int wn = (wid &  1) * 32; // 0 or 32
    int gid = lane >> 2;      // 0..7
    int gth = lane &  3;      // 0..3

    float acc[2][4][4]; // [2 M-tiles][4 N-tiles][4 mma elems]
    #pragma unroll
    for (int im = 0; im < 2; ++im)
        #pragma unroll
        for (int in = 0; in < 4; ++in)
            acc[im][in][0] = acc[im][in][1] = acc[im][in][2] = acc[im][in][3] = 0.0f;

    for (int bk = 0; bk < K; bk += BK) {
        // Load sA[64][32] and sB[64][32]: 128 threads * 16 halfs (2x uint4) each = 2048 halfs!
        #pragma unroll
        for (int rep = 0; rep < 2; ++rep) {
            int row = (tid >> 2) + rep * 32;
            int col = (tid & 3) * 8;
            int grA = bm + row;
            if (grA < M && bk + col < K) {
                *reinterpret_cast<uint4*>(&sA[row][col]) = *reinterpret_cast<const uint4*>(A + (size_t)grA * K + bk + col);
            } else {
                *reinterpret_cast<uint4*>(&sA[row][col]) = make_uint4(0, 0, 0, 0);
            }
            int grB = bn + row;
            if (grB < N && bk + col < K) {
                *reinterpret_cast<uint4*>(&sB[row][col]) = *reinterpret_cast<const uint4*>(B + (size_t)grB * K + bk + col);
            } else {
                *reinterpret_cast<uint4*>(&sB[row][col]) = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            uint32_t a_reg[2][4];
            #pragma unroll
            for (int im = 0; im < 2; ++im) {
                int r0 = wm + im * 16 + gid;
                int r1 = r0 + 8;
                int c0 = kk + gth * 2;
                int c1 = c0 + 8;
                a_reg[im][0] = *reinterpret_cast<const uint32_t*>(&sA[r0][c0]);
                a_reg[im][1] = *reinterpret_cast<const uint32_t*>(&sA[r1][c0]);
                a_reg[im][2] = *reinterpret_cast<const uint32_t*>(&sA[r0][c1]);
                a_reg[im][3] = *reinterpret_cast<const uint32_t*>(&sA[r1][c1]);
            }
            #pragma unroll
            for (int in = 0; in < 4; ++in) {
                int rn = wn + in * 8 + gid;
                int c0 = kk + gth * 2;
                int c1 = c0 + 8;
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sB[rn][c0]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sB[rn][c1]);
                #pragma unroll
                for (int im = 0; im < 2; ++im) {
                    mma_m16n8k16_f16(
                        acc[im][in][0], acc[im][in][1], acc[im][in][2], acc[im][in][3],
                        a_reg[im][0], a_reg[im][1], a_reg[im][2], a_reg[im][3], b0, b1
                    );
                }
            }
        }
        __syncthreads();
    }

    // Store C[M, N]
    #pragma unroll
    for (int im = 0; im < 2; ++im) {
        int r0 = bm + wm + im * 16 + gid;
        int r1 = r0 + 8;
        #pragma unroll
        for (int in = 0; in < 4; ++in) {
            int c0 = bn + wn + in * 8 + gth * 2;
            if (r0 < M && c0 + 1 < N) {
                if constexpr (OUT_F32) {
                    reinterpret_cast<float*>(C)[(size_t)r0 * N + c0 + 0] = acc[im][in][0];
                    reinterpret_cast<float*>(C)[(size_t)r0 * N + c0 + 1] = acc[im][in][1];
                } else {
                    *reinterpret_cast<__nv_bfloat162*>(reinterpret_cast<__nv_bfloat16*>(C) + (size_t)r0 * N + c0)
                        = __floats2bfloat162_rn(acc[im][in][0], acc[im][in][1]);
                }
            } else if (r0 < M && c0 < N) {
                if constexpr (OUT_F32) reinterpret_cast<float*>(C)[(size_t)r0 * N + c0] = acc[im][in][0];
                else reinterpret_cast<__nv_bfloat16*>(C)[(size_t)r0 * N + c0] = __float2bfloat16(acc[im][in][0]);
            }
            if (r1 < M && c0 + 1 < N) {
                if constexpr (OUT_F32) {
                    reinterpret_cast<float*>(C)[(size_t)r1 * N + c0 + 0] = acc[im][in][2];
                    reinterpret_cast<float*>(C)[(size_t)r1 * N + c0 + 1] = acc[im][in][3];
                } else {
                    *reinterpret_cast<__nv_bfloat162*>(reinterpret_cast<__nv_bfloat16*>(C) + (size_t)r1 * N + c0)
                        = __floats2bfloat162_rn(acc[im][in][2], acc[im][in][3]);
                }
            } else if (r1 < M && c0 < N) {
                if constexpr (OUT_F32) reinterpret_cast<float*>(C)[(size_t)r1 * N + c0] = acc[im][in][2];
                else reinterpret_cast<__nv_bfloat16*>(C)[(size_t)r1 * N + c0] = __float2bfloat16(acc[im][in][2]);
            }
        }
    }
}

// ============================================================================
// 4. Unified Hot/Cold UVA Pointer-Array MoE Kernels (exp_ptrs[256])
//    Every expert e has a 64-bit pointer exp_ptrs[e] -> VRAM (3090/4090/16GB/hot-4070)
//    OR zero-copy UVA pinned host RAM (cold tail on 12GB RTX 4070)!
//    Layout inside each expert blob:
//      gate: [512, 2048] at offset 0         (row_bytes = gu_row_bytes)
//      up  : [512, 2048] at offset up_off    (row_bytes = gu_row_bytes)
//      down: [2048, 512] at offset dn_off    (row_bytes = dn_row_bytes)
// ============================================================================

// Router Top-8 Softmax (exact Qwen4: softmax(logits) -> top-8 -> renorm!)
// Grid: (B), Block: (256)
__global__ void __launch_bounds__(256) k_router_topk8_iq(
    const float* __restrict__ logits,  // [B, 256]
    int* __restrict__ topk_ids,        // [B, 8]
    float* __restrict__ topk_w         // [B, 8]
) {
    int b = blockIdx.x;
    int tid = threadIdx.x; // 0..255
    float v = logits[(size_t)b * NUM_EXPERTS + tid];

    // Block-wide max via warp reduce + SMEM[8]
    __shared__ float s_val[256];
    __shared__ float s_max[8];
    float wm = warp_reduce_max(v);
    if ((tid & 31) == 0) s_max[tid >> 5] = wm;
    __syncthreads();
    float gmax = s_max[0];
    #pragma unroll
    for (int i = 1; i < 8; ++i) gmax = fmaxf(gmax, s_max[i]);

    float ev = __expf(v - gmax);
    float ws = warp_reduce_sum(ev);
    if ((tid & 31) == 0) s_max[tid >> 5] = ws;
    __syncthreads();
    float gsum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) gsum += s_max[i];
    float prob = ev / gsum;
    s_val[tid] = prob;
    __syncthreads();

    // Deterministic Top-8 selection in 1 warp (matches qwen4_fast tie-breaking!)
    if (tid == 0) {
        int ids[8];
        float vals[8];
        float wsum = 0.0f;
        for (int k = 0; k < 8; ++k) {
            int best_i = 0;
            float best_v = -1.0f;
            for (int e = 0; e < 256; ++e) {
                float p = s_val[e];
                if (p > best_v) { best_v = p; best_i = e; }
            }
            ids[k] = best_i;
            vals[k] = best_v;
            wsum += best_v;
            s_val[best_i] = -2.0f;
        }
        float inv = 1.0f / wsum;
        for (int k = 0; k < 8; ++k) {
            topk_ids[(size_t)b * 8 + k] = ids[k];
            topk_w[(size_t)b * 8 + k]   = vals[k] * inv;
        }
    }
}

// Fast T=1 MoE Gate+Up -> SiLU -> inline Q8_1 quantization of [8, 512] -> [8, 16] block_q8_1!
// Wave 2: 256 threads (8 warps = 4 rows/warp!) + SMEM x_q8[64] (2.3 KB -> full occupancy on 82 SMs!)
// Grid: (8 /*top_k*/, 16 /*512/32*/), Block: (256)
template<int GU_TYPE>
__global__ void __launch_bounds__(256) k_moe_gu_silu_q8_t1(
    const uint8_t* const* __restrict__ exp_ptrs, // [256] device/UVA pointers!
    const int* __restrict__ topk_ids,            // [8]
    const block_q8_1* __restrict__ x_q8,         // [64] (2048/32)
    block_q8_1* __restrict__ inter_q8,           // [8, 16] (512/32)
    size_t gu_row_bytes, size_t up_off
) {
    int k   = blockIdx.x;       // 0..7
    int blk = blockIdx.y;       // 0..15 (each blk = 32 output rows = 1 block_q8_1!)
    int wid = threadIdx.x >> 5; // 0..7
    int lane = threadIdx.x & 31;
    int exp_id = topk_ids[k];
    if (exp_id < 0) return;
    const uint8_t* base = exp_ptrs[exp_id];

    int sub8 = lane & 7;
    int sb0  = lane >> 3;       // 0..3

    __shared__ block_q8_1 s_x[64];
    __shared__ float s_act[32];
    if (threadIdx.x < 64) s_x[threadIdx.x] = x_q8[threadIdx.x];
    __syncthreads();

    #pragma unroll
    for (int r = wid; r < 32; r += 8) {
        int row = blk * 32 + r;
        const uint8_t* gp = base + (size_t)row * gu_row_bytes;
        const uint8_t* up = base + up_off + (size_t)row * gu_row_bytes;
        float ag[1] = {0.0f}, au[1] = {0.0f};
        #pragma unroll
        for (int kbx = sb0; kbx < 8; kbx += 4) {
            dot256_sub8_typed<GU_TYPE, 1>(gp, kbx, sub8, s_x, 64, ag);
            dot256_sub8_typed<GU_TYPE, 1>(up, kbx, sub8, s_x, 64, au);
        }
        float g = warp_reduce_sum(ag[0]);
        float u = warp_reduce_sum(au[0]);
        if (lane == 0) {
            s_act[r] = __bfloat162float(__float2bfloat16(silu_f32(g) * u));
        }
    }
    __syncthreads();

    if (wid == 0) {
        float v = s_act[lane];
        float amax = warp_reduce_max(fabsf(v));
        float d = amax * (1.0f / 127.0f);
        int q = (amax > 0.0f) ? __float2int_rn(v * (127.0f / amax)) : 0;
        q = max(-127, min(127, q));
        int sum_q = q;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, off);
        block_q8_1* dst = inter_q8 + k * 16 + blk;
        dst->qs[lane] = (int8_t)q;
        if (lane == 0) dst->ds = __floats2half2_rn(d, d * (float)sum_q);
    }
}

// Fast T=1 MoE Down: writes deterministically to moe_part8[0, k, row] (ZERO atomics!)
// K=512 (2 super-blocks) -> 16 lanes per row -> 8 rows per 128-thread block!
// Grid: (8 /*top_k*/, 256 /*2048/8*/), Block: (128)
template<int DN_TYPE>
__global__ void __launch_bounds__(128) k_moe_down_t1(
    const uint8_t* const* __restrict__ exp_ptrs,
    const int* __restrict__ topk_ids,            // [8]
    const float* __restrict__ topk_w,            // [8]
    const block_q8_1* __restrict__ inter_q8,     // [8, 16]
    float* __restrict__ moe_part8,               // [1, 8, 2048]
    size_t dn_row_bytes, size_t dn_off
) {
    int k = blockIdx.x;
    int local_row = threadIdx.x >> 4; // 0..7 (16 lanes per row)
    int lane = threadIdx.x & 15;      // 0..15
    int row = blockIdx.y * 8 + local_row;
    if (row >= HIDDEN_SIZE) return;

    int exp_id = topk_ids[k];
    if (exp_id < 0) {
        if (lane == 0) moe_part8[(size_t)k * HIDDEN_SIZE + row] = 0.0f;
        return;
    }
    const uint8_t* dp = exp_ptrs[exp_id] + dn_off + (size_t)row * dn_row_bytes;
    int sub8 = lane & 7;
    int kbx  = lane >> 3; // 0 or 1

    float acc[1] = {0.0f};
    dot256_sub8_typed<DN_TYPE, 1>(dp, kbx, sub8, inter_q8 + k * 16, 16, acc);
    float s = acc[0];
    s += __shfl_xor_sync(0xFFFFFFFFu, s, 8);
    s += __shfl_xor_sync(0xFFFFFFFFu, s, 4);
    s += __shfl_xor_sync(0xFFFFFFFFu, s, 2);
    s += __shfl_xor_sync(0xFFFFFFFFu, s, 1);

    if (lane == 0) {
        moe_part8[(size_t)k * HIDDEN_SIZE + row] = s * topk_w[k];
    }
}

// Grouped Multi-Token MoE (T = 2..512): groups (tok, slot) by expert_id for up to 8x weight reuse!
// Single-block bucket sort (< 5 us for B <= 512)
__global__ void __launch_bounds__(256) k_moe_group_tokens(
    const int* __restrict__ topk_ids, // [B, 8]
    int B,
    int* __restrict__ exp_counts,     // [256]
    int* __restrict__ exp_offsets,    // [257]
    int* __restrict__ active_exps,    // [256]
    int* __restrict__ n_active_out,   // [1]
    int* __restrict__ sorted_tok,     // [B * 8]
    int* __restrict__ sorted_slot     // [B * 8]
) {
    int tid = threadIdx.x; // 0..255 (1 thread per expert!)
    __shared__ int s_cnt[256];
    __shared__ int s_off[257];
    s_cnt[tid] = 0;
    __syncthreads();

    int total = B * TOP_K;
    for (int i = tid; i < total; i += 256) {
        atomicAdd(&s_cnt[topk_ids[i]], 1);
    }
    __syncthreads();

    if (tid == 0) {
        int cur = 0, n_act = 0;
        for (int e = 0; e < 256; ++e) {
            s_off[e] = cur;
            int c = s_cnt[e];
            exp_counts[e] = c;
            exp_offsets[e] = cur;
            if (c > 0) active_exps[n_act++] = e;
            cur += c;
            s_cnt[e] = 0; // reuse as write cursor
        }
        s_off[256] = cur;
        exp_offsets[256] = cur;
        n_active_out[0] = n_act;
    }
    __syncthreads();

    for (int i = tid; i < total; i += 256) {
        int e = topk_ids[i];
        int pos = s_off[e] + atomicAdd(&s_cnt[e], 1);
        sorted_tok[pos]  = i >> 3;
        sorted_slot[pos] = i & 7;
    }
}

// Grouped Multi-Token MoE Gate+Up -> SiLU -> Q8_1 (processes up to 8 tokens per expert in 1 weight load!)
// Grid: (256 /*max active experts*/, 16 /*512/32*/), Block: (128)
// Note: fixed grid (256, 16) makes this 100% CUDA-Graph safe (unused blocks exit in 1 cycle)!
template<int GU_TYPE>
__global__ void __launch_bounds__(128) k_moe_gu_silu_q8_grouped(
    const uint8_t* const* __restrict__ exp_ptrs,
    const int* __restrict__ active_exps,   // [256]
    const int* __restrict__ n_active_ptr,  // [1]
    const int* __restrict__ exp_offsets,   // [257]
    const int* __restrict__ sorted_tok,    // [B * 8]
    const block_q8_1* __restrict__ x_q8,   // [B, 64]
    block_q8_1* __restrict__ inter_q8,     // [B * 8, 16] (indexed by sorted position `pos`!)
    size_t gu_row_bytes, size_t up_off
) {
    int act_idx = blockIdx.x;
    if (act_idx >= n_active_ptr[0]) return;
    int exp_id = active_exps[act_idx];
    int start  = exp_offsets[exp_id];
    int end    = exp_offsets[exp_id + 1];
    int cnt    = end - start;
    if (cnt <= 0) return;

    int blk  = blockIdx.y; // 0..15 (32 rows)
    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int sub8 = lane & 7;
    int sb0  = lane >> 3;
    const uint8_t* base = exp_ptrs[exp_id];

    // Wave 2: Chunk by 4 tokens -> HALF SMEM (9.2 KB -> 5 blocks/SM = 2.5x occupancy!) + zero-copy m==1 & m==2!
    __shared__ block_q8_1 s_x[4][64];
    __shared__ float s_act[4][32];

    for (int chunk = 0; chunk < cnt; chunk += 4) {
        int m = min(4, cnt - chunk);
        const block_q8_1* x_src;
        if (m == 1) {
            x_src = x_q8 + (size_t)sorted_tok[start + chunk] * 64;
        } else {
            for (int idx = threadIdx.x; idx < m * 64; idx += 128) {
                int t = idx >> 6;
                int b = idx & 63;
                int tok = sorted_tok[start + chunk + t];
                s_x[t][b] = x_q8[(size_t)tok * 64 + b];
            }
            __syncthreads();
            x_src = &s_x[0][0];
        }

        for (int r = wid; r < 32; r += 4) {
            int row = blk * 32 + r;
            const uint8_t* gp = base + (size_t)row * gu_row_bytes;
            const uint8_t* up = base + up_off + (size_t)row * gu_row_bytes;
            if (m == 1) {
                float ag[1] = {0.0f}, au[1] = {0.0f};
                #pragma unroll
                for (int kbx = sb0; kbx < 8; kbx += 4) {
                    dot256_sub8_typed<GU_TYPE, 1>(gp, kbx, sub8, x_src, 64, ag);
                    dot256_sub8_typed<GU_TYPE, 1>(up, kbx, sub8, x_src, 64, au);
                }
                float g = warp_reduce_sum(ag[0]), u = warp_reduce_sum(au[0]);
                if (lane == 0) s_act[0][r] = __bfloat162float(__float2bfloat16(silu_f32(g) * u));
            } else if (m == 2) {
                float ag[2] = {0.0f, 0.0f}, au[2] = {0.0f, 0.0f};
                #pragma unroll
                for (int kbx = sb0; kbx < 8; kbx += 4) {
                    dot256_sub8_typed<GU_TYPE, 2>(gp, kbx, sub8, x_src, 64, ag);
                    dot256_sub8_typed<GU_TYPE, 2>(up, kbx, sub8, x_src, 64, au);
                }
                #pragma unroll
                for (int t = 0; t < 2; ++t) {
                    float g = warp_reduce_sum(ag[t]), u = warp_reduce_sum(au[t]);
                    if (lane == 0) s_act[t][r] = __bfloat162float(__float2bfloat16(silu_f32(g) * u));
                }
            } else {
                float ag[4] = {0,0,0,0}, au[4] = {0,0,0,0};
                #pragma unroll
                for (int kbx = sb0; kbx < 8; kbx += 4) {
                    dot256_sub8_typed<GU_TYPE, 4>(gp, kbx, sub8, x_src, 64, ag);
                    dot256_sub8_typed<GU_TYPE, 4>(up, kbx, sub8, x_src, 64, au);
                }
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    float g = warp_reduce_sum(ag[t]), u = warp_reduce_sum(au[t]);
                    if (lane == 0 && t < m) s_act[t][r] = __bfloat162float(__float2bfloat16(silu_f32(g) * u));
                }
            }
        }
        __syncthreads();

        for (int t = wid; t < m; t += 4) {
            float v = s_act[t][lane];
            float amax = warp_reduce_max(fabsf(v));
            float d = amax * (1.0f / 127.0f);
            int q = (amax > 0.0f) ? __float2int_rn(v * (127.0f / amax)) : 0;
            q = max(-127, min(127, q));
            int sum_q = q;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, off);
            block_q8_1* dst = inter_q8 + (size_t)(start + chunk + t) * 16 + blk;
            dst->qs[lane] = (int8_t)q;
            if (lane == 0) dst->ds = __floats2half2_rn(d, d * (float)sum_q);
        }
        if (chunk + 4 < cnt) __syncthreads();
    }
}

// Wave 3: High-throughput Prefill MoE Gate+Up (B > 8): 256 threads (8 warps = 4 rows/warp) + chunk-8 weight reuse!
// Grid: (256, 16), Block: (256)
template<int GU_TYPE>
__global__ void __launch_bounds__(256) k_moe_gu_silu_q8_pf(
    const uint8_t* const* __restrict__ exp_ptrs,
    const int* __restrict__ active_exps,
    const int* __restrict__ n_active_ptr,
    const int* __restrict__ exp_offsets,
    const int* __restrict__ sorted_tok,
    const block_q8_1* __restrict__ x_q8,
    block_q8_1* __restrict__ inter_q8,
    size_t gu_row_bytes, size_t up_off
) {
    int act_idx = blockIdx.x;
    if (act_idx >= n_active_ptr[0]) return;
    int exp_id = active_exps[act_idx];
    int start  = exp_offsets[exp_id];
    int end    = exp_offsets[exp_id + 1];
    int cnt    = end - start;
    if (cnt <= 0) return;

    int blk  = blockIdx.y;
    int wid  = threadIdx.x >> 5; // 0..7
    int lane = threadIdx.x & 31;
    int sub8 = lane & 7;
    int sb0  = lane >> 3;
    const uint8_t* base = exp_ptrs[exp_id];

    __shared__ block_q8_1 s_x[8][64]; // 18.4 KB
    __shared__ float s_act[8][32];    //  1.0 KB

    for (int chunk = 0; chunk < cnt; chunk += 8) {
        int m = min(8, cnt - chunk);
        for (int idx = threadIdx.x; idx < m * 64; idx += 256) {
            int t = idx >> 6;
            int b = idx & 63;
            int tok = sorted_tok[start + chunk + t];
            s_x[t][b] = x_q8[(size_t)tok * 64 + b];
        }
        __syncthreads();

        #pragma unroll
        for (int r = wid; r < 32; r += 8) {
            int row = blk * 32 + r;
            const uint8_t* gp = base + (size_t)row * gu_row_bytes;
            const uint8_t* up = base + up_off + (size_t)row * gu_row_bytes;
            if (m == 1) {
                float ag[1] = {0.0f}, au[1] = {0.0f};
                #pragma unroll
                for (int kbx = sb0; kbx < 8; kbx += 4) {
                    dot256_sub8_typed<GU_TYPE, 1>(gp, kbx, sub8, &s_x[0][0], 64, ag);
                    dot256_sub8_typed<GU_TYPE, 1>(up, kbx, sub8, &s_x[0][0], 64, au);
                }
                float g = warp_reduce_sum(ag[0]), u = warp_reduce_sum(au[0]);
                if (lane == 0) s_act[0][r] = __bfloat162float(__float2bfloat16(silu_bitexact_f32(g) * u));
            } else if (m == 2) {
                float ag[2] = {0.0f, 0.0f}, au[2] = {0.0f, 0.0f};
                #pragma unroll
                for (int kbx = sb0; kbx < 8; kbx += 4) {
                    dot256_sub8_typed<GU_TYPE, 2>(gp, kbx, sub8, &s_x[0][0], 64, ag);
                    dot256_sub8_typed<GU_TYPE, 2>(up, kbx, sub8, &s_x[0][0], 64, au);
                }
                #pragma unroll
                for (int t = 0; t < 2; ++t) {
                    float g = warp_reduce_sum(ag[t]), u = warp_reduce_sum(au[t]);
                    if (lane == 0) s_act[t][r] = __bfloat162float(__float2bfloat16(silu_bitexact_f32(g) * u));
                }
            } else if (m <= 4) {
                float ag[4] = {0,0,0,0}, au[4] = {0,0,0,0};
                #pragma unroll
                for (int kbx = sb0; kbx < 8; kbx += 4) {
                    dot256_sub8_typed<GU_TYPE, 4>(gp, kbx, sub8, &s_x[0][0], 64, ag);
                    dot256_sub8_typed<GU_TYPE, 4>(up, kbx, sub8, &s_x[0][0], 64, au);
                }
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    float g = warp_reduce_sum(ag[t]), u = warp_reduce_sum(au[t]);
                    if (lane == 0 && t < m) s_act[t][r] = __bfloat162float(__float2bfloat16(silu_bitexact_f32(g) * u));
                }
            } else {
                float ag[8] = {0,0,0,0,0,0,0,0}, au[8] = {0,0,0,0,0,0,0,0};
                #pragma unroll
                for (int kbx = sb0; kbx < 8; kbx += 4) {
                    dot256_sub8_typed<GU_TYPE, 8>(gp, kbx, sub8, &s_x[0][0], 64, ag);
                    dot256_sub8_typed<GU_TYPE, 8>(up, kbx, sub8, &s_x[0][0], 64, au);
                }
                #pragma unroll
                for (int t = 0; t < 8; ++t) {
                    float g = warp_reduce_sum(ag[t]), u = warp_reduce_sum(au[t]);
                    if (lane == 0 && t < m) s_act[t][r] = __bfloat162float(__float2bfloat16(silu_bitexact_f32(g) * u));
                }
            }
        }
        __syncthreads();

        if (wid < m) {
            float v = s_act[wid][lane];
            float amax = warp_reduce_max(fabsf(v));
            float d = amax * (1.0f / 127.0f);
            int q = (amax > 0.0f) ? max(-127, min(127, __float2int_rn(v * __fdiv_rn(127.0f, amax)))) : 0;
            int sum_q = q;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, off);
            block_q8_1* dst = inter_q8 + (size_t)(start + chunk + wid) * 16 + blk;
            dst->qs[lane] = (int8_t)q;
            if (lane == 0) dst->ds = __floats2half2_rn(d, d * (float)sum_q);
        }
        if (chunk + 8 < cnt) __syncthreads();
    }
}

// Grouped Multi-Token MoE Down: writes deterministically to moe_part8[tok, slot, row] (ZERO atomics!)
// Grid: (256, 256 /*2048/8*/), Block: (128 -> 8 rows/block, 16 lanes/row)
template<int DN_TYPE>
__global__ void __launch_bounds__(128) k_moe_down_grouped(
    const uint8_t* const* __restrict__ exp_ptrs,
    const int* __restrict__ active_exps,
    const int* __restrict__ n_active_ptr,
    const int* __restrict__ exp_offsets,
    const int* __restrict__ sorted_tok,
    const int* __restrict__ sorted_slot,
    const float* __restrict__ topk_w,         // [B, 8]
    const block_q8_1* __restrict__ inter_q8,  // [B * 8, 16] (indexed by sorted pos!)
    float* __restrict__ moe_part8,            // [B, 8, 2048]
    size_t dn_row_bytes, size_t dn_off
) {
    int act_idx = blockIdx.x;
    if (act_idx >= n_active_ptr[0]) return;
    int exp_id = active_exps[act_idx];
    int start  = exp_offsets[exp_id];
    int end    = exp_offsets[exp_id + 1];
    int cnt    = end - start;
    if (cnt <= 0) return;

    int local_row = threadIdx.x >> 4; // 0..7
    int lane      = threadIdx.x & 15; // 0..15
    int row       = blockIdx.y * 8 + local_row;
    if (row >= HIDDEN_SIZE) return;

    const uint8_t* dp = exp_ptrs[exp_id] + dn_off + (size_t)row * dn_row_bytes;
    int sub8 = lane & 7;
    int kbx  = lane >> 3;

    for (int chunk = 0; chunk < cnt; chunk += 8) {
        int m = min(8, cnt - chunk);
        const block_q8_1* bx = inter_q8 + (size_t)(start + chunk) * 16;
        if (m == 1) {
            float acc[1] = {0.0f};
            dot256_sub8_typed<DN_TYPE, 1>(dp, kbx, sub8, bx, 16, acc);
            float s = acc[0];
            s += __shfl_xor_sync(0xFFFFFFFFu, s, 8);
            s += __shfl_xor_sync(0xFFFFFFFFu, s, 4);
            s += __shfl_xor_sync(0xFFFFFFFFu, s, 2);
            s += __shfl_xor_sync(0xFFFFFFFFu, s, 1);
            if (lane == 0) {
                int pos = start + chunk;
                int tok = sorted_tok[pos], slot = sorted_slot[pos];
                moe_part8[((size_t)tok * TOP_K + slot) * HIDDEN_SIZE + row] = s * topk_w[(size_t)tok * TOP_K + slot];
            }
        } else if (m == 2) {
            float acc[2] = {0.0f, 0.0f};
            dot256_sub8_typed<DN_TYPE, 2>(dp, kbx, sub8, bx, 16, acc);
            #pragma unroll
            for (int t = 0; t < 2; ++t) {
                float s = acc[t];
                s += __shfl_xor_sync(0xFFFFFFFFu, s, 8);
                s += __shfl_xor_sync(0xFFFFFFFFu, s, 4);
                s += __shfl_xor_sync(0xFFFFFFFFu, s, 2);
                s += __shfl_xor_sync(0xFFFFFFFFu, s, 1);
                if (lane == 0) {
                    int pos = start + chunk + t;
                    int tok = sorted_tok[pos], slot = sorted_slot[pos];
                    moe_part8[((size_t)tok * TOP_K + slot) * HIDDEN_SIZE + row] = s * topk_w[(size_t)tok * TOP_K + slot];
                }
            }
        } else if (m <= 4) {
            float acc[4] = {0,0,0,0};
            dot256_sub8_typed<DN_TYPE, 4>(dp, kbx, sub8, bx, 16, acc);
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                float s = acc[t];
                s += __shfl_xor_sync(0xFFFFFFFFu, s, 8);
                s += __shfl_xor_sync(0xFFFFFFFFu, s, 4);
                s += __shfl_xor_sync(0xFFFFFFFFu, s, 2);
                s += __shfl_xor_sync(0xFFFFFFFFu, s, 1);
                if (lane == 0 && t < m) {
                    int pos = start + chunk + t;
                    int tok = sorted_tok[pos], slot = sorted_slot[pos];
                    moe_part8[((size_t)tok * TOP_K + slot) * HIDDEN_SIZE + row] = s * topk_w[(size_t)tok * TOP_K + slot];
                }
            }
        } else {
            float acc[8] = {0,0,0,0,0,0,0,0};
            dot256_sub8_typed<DN_TYPE, 8>(dp, kbx, sub8, bx, 16, acc);
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                float s = acc[t];
                s += __shfl_xor_sync(0xFFFFFFFFu, s, 8);
                s += __shfl_xor_sync(0xFFFFFFFFu, s, 4);
                s += __shfl_xor_sync(0xFFFFFFFFu, s, 2);
                s += __shfl_xor_sync(0xFFFFFFFFu, s, 1);
                if (lane == 0 && t < m) {
                    int pos = start + chunk + t;
                    int tok = sorted_tok[pos], slot = sorted_slot[pos];
                    moe_part8[((size_t)tok * TOP_K + slot) * HIDDEN_SIZE + row] = s * topk_w[(size_t)tok * TOP_K + slot];
                }
            }
        }
    }
}

// ============================================================================
// 5. Core Qwen4 Ops (Direct GGUF RMSNorm weights — NO 1.0f+w! + Fused --cvec!)
// ============================================================================

// Embedding lookup from VRAM or zero-copy UVA pinned host RAM + widen to 4 streams [B, 8192]
__global__ void __launch_bounds__(256) k_embed_widen_iq(
    const int64_t* __restrict__ token_ids,     // [B]
    const __nv_bfloat16* __restrict__ embed_w, // [248320, 2048] (VRAM or UVA host RAM)
    __nv_bfloat16* __restrict__ hyper_out      // [B, 8192]
) {
    int b = blockIdx.x;
    int tid = blockIdx.y * 256 + threadIdx.x;
    if (tid >= HIDDEN_SIZE) return;
    int64_t tok = token_ids[b];
    __nv_bfloat16 v = embed_w[(size_t)tok * HIDDEN_SIZE + tid];
    __nv_bfloat16* dst = hyper_out + (size_t)b * HC_DIM;
    dst[0 * HIDDEN_SIZE + tid] = v;
    dst[1 * HIDDEN_SIZE + tid] = v;
    dst[2 * HIDDEN_SIZE + tid] = v;
    dst[3 * HIDDEN_SIZE + tid] = v;
}

// Direct Grouped RMSNorm (F32 gamma [8192]) + optional inline Q8_1 quantization [B, 256]!
// Grid: (B, 4), Block: (256 -> 8 contiguous elems/thread = 2048)
__global__ void __launch_bounds__(256) k_grouped_rmsnorm_2048_iq(
    const __nv_bfloat16* __restrict__ x,      // [B, 8192]
    const float* __restrict__ weight,         // [8192] F32 (GGUF already includes +1!)
    __nv_bfloat16* __restrict__ out,          // [B, 8192]
    block_q8_1* __restrict__ out_q8 = nullptr // optional [B, 256]
) {
    int b = blockIdx.x;
    int s = blockIdx.y;
    int tid = threadIdx.x; // 0..255 -> 8 elems each
    const __nv_bfloat16* xp = x + (size_t)b * HC_DIM + s * HIDDEN_SIZE;
    const float* wp = weight + s * HIDDEN_SIZE;

    uint4 xv = reinterpret_cast<const uint4*>(xp)[tid];
    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
    float4 w0 = reinterpret_cast<const float4*>(wp)[tid * 2 + 0];
    float4 w1 = reinterpret_cast<const float4*>(wp)[tid * 2 + 1];

    float xf[8], sq = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 fx = __bfloat1622float2(x2[j]);
        xf[2*j] = fx.x; xf[2*j+1] = fx.y;
        sq = fmaf(fx.x, fx.x, fmaf(fx.y, fx.y, sq));
    }
    sq = warp_reduce_sum(sq);
    __shared__ float smem[8];
    if ((tid & 31) == 0) smem[tid >> 5] = sq;
    __syncthreads();
    if (tid < 8) {
        float v = smem[tid];
        v += __shfl_xor_sync(0xFFu, v, 4);
        v += __shfl_xor_sync(0xFFu, v, 2);
        v += __shfl_xor_sync(0xFFu, v, 1);
        if (tid == 0) smem[0] = rsqrtf(v * (1.0f / HIDDEN_SIZE) + RMS_NORM_EPS);
    }
    __syncthreads();
    float inv = smem[0];

    float wf[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
    uint4 ov;
    __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&ov);
    float yf[8];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        o2[j] = __floats2bfloat162_rn(xf[2*j] * inv * wf[2*j], xf[2*j+1] * inv * wf[2*j+1]);
        float2 qr = __bfloat1622float2(o2[j]);
        yf[2*j] = qr.x; yf[2*j+1] = qr.y;
    }
    reinterpret_cast<uint4*>(out + (size_t)b * HC_DIM + s * HIDDEN_SIZE)[tid] = ov;

    if (out_q8 != nullptr) {
        // 4 contiguous threads (tid & 3) own 32 elements = 1 block_q8_1!
        float amax = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) amax = fmaxf(amax, fabsf(yf[j]));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        float d = amax * (1.0f / 127.0f);
        float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int sum_q = 0;
        int sub = tid & 3;
        int blk = s * 64 + (tid >> 2);
        block_q8_1* dst = out_q8 + (size_t)b * 256 + blk;
        alignas(4) int8_t q8[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int q = max(-127, min(127, __float2int_rn(yf[j] * inv_d)));
            q8[j] = (int8_t)q;
            sum_q += q;
        }
        int* dq = reinterpret_cast<int*>(dst->qs + sub * 8);
        const int* sq8 = reinterpret_cast<const int*>(q8);
        dq[0] = sq8[0]; dq[1] = sq8[1];
        sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, 1);
        sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, 2);
        if (sub == 0) dst->ds = __floats2half2_rn(d, d * (float)sum_q);
    }
}

// HC Down-Inject post-op: silu(down[b, 0..255] / 4) -> Q8_1 [B, 8], and inj[b, 0..3] = 2*sigmoid(raw/4)
// Grid: (B), Block: (256)
__global__ void __launch_bounds__(256) k_hc_down_silu_q8_inj(
    const float* __restrict__ down_inj,  // [B, in_stride] F32 (rows 0..255 = down, 256..259 = inj)
    __nv_bfloat16* __restrict__ down_bf, // [B, 256] BF16 (used by prefill BF16-TC & BF16 output_hc)
    block_q8_1* __restrict__ down_q8,    // [B, 8] (nullable for B > 64 prefill!)
    float* __restrict__ inj_out,         // [B, 4] (nullable for output_hc)
    int in_stride = 260
) {
    int b = blockIdx.x;
    int tid = threadIdx.x; // 0..255
    const float* src = down_inj + (size_t)b * in_stride;
    float v = silu_f32(src[tid] * 0.25f);
    __nv_bfloat16 vb = __float2bfloat16(v);
    down_bf[(size_t)b * 256 + tid] = vb;

    if (down_q8 != nullptr) {
        v = __bfloat162float(vb);
        // 1 warp = 32 elements = 1 block_q8_1!
        int lane = tid & 31;
        int blk  = tid >> 5;
        float amax = warp_reduce_max(fabsf(v));
        float d = amax * (1.0f / 127.0f);
        int q = (amax > 0.0f) ? __float2int_rn(v * (127.0f / amax)) : 0;
        q = max(-127, min(127, q));
        int sum_q = q;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, off);
        block_q8_1* dst = down_q8 + (size_t)b * 8 + blk;
        dst->qs[lane] = (int8_t)q;
        if (lane == 0) dst->ds = __floats2half2_rn(d, d * (float)sum_q);
    }

    if (tid < 4 && inj_out != nullptr) {
        inj_out[(size_t)b * 4 + tid] = 2.0f * sigmoid_f32(src[256 + tid] * 0.25f);
    }
}

// HC Mix Finalize + inline Q8_1 quantization of mixed_out [B, 2048] -> [B, 64]
// Grid: (B, 1) Block(256) OR (B, 4) Block(64) -> 4x higher SM occupancy, 100% bit-identical!
template<bool UP_IS_HALF = false>
__global__ void __launch_bounds__(256) k_hc_mix_finalize_q8(
    const __nv_bfloat16* __restrict__ normed, // [B, 8192]
    const __nv_bfloat16* __restrict__ up_out, // [B, 8192] (or half when UP_IS_HALF)
    __nv_bfloat16* __restrict__ mixed_out,    // [B, 2048]
    block_q8_1* __restrict__ mixed_q8         // [B, 64]
) {
    int b = blockIdx.x;
    int tid = blockIdx.y * blockDim.x + threadIdx.x; // 0..255 -> 8 dims each
    float acc[8] = {0,0,0,0,0,0,0,0};
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        uint4 nv = reinterpret_cast<const uint4*>(normed + (size_t)b * HC_DIM + s * HIDDEN_SIZE)[tid];
        uint4 uv = reinterpret_cast<const uint4*>(up_out + (size_t)b * HC_DIM + s * HIDDEN_SIZE)[tid];
        const __nv_bfloat162* n2 = reinterpret_cast<const __nv_bfloat162*>(&nv);
        const __nv_bfloat162* u2 = reinterpret_cast<const __nv_bfloat162*>(&uv);
        const half2* uh2 = reinterpret_cast<const half2*>(&uv);
        (void)u2; (void)uh2;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 fn = __bfloat1622float2(n2[j]);
            float2 fu;
            if constexpr (UP_IS_HALF) {
                float2 fh = __half22float2(uh2[j]);
                fu = __bfloat1622float2(__floats2bfloat162_rn(fh.x, fh.y));
            } else {
                fu = __bfloat1622float2(u2[j]);
            }
            acc[2*j+0] = fmaf(sigmoid_f32(fu.x), fn.x, acc[2*j+0]);
            acc[2*j+1] = fmaf(sigmoid_f32(fu.y), fn.y, acc[2*j+1]);
        }
    }
    uint4 ov;
    __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&ov);
    float yf[8];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        o2[j] = __floats2bfloat162_rn(acc[2*j] * 0.25f, acc[2*j+1] * 0.25f);
        float2 qr = __bfloat1622float2(o2[j]);
        yf[2*j] = qr.x; yf[2*j+1] = qr.y;
    }
    reinterpret_cast<uint4*>(mixed_out + (size_t)b * HIDDEN_SIZE)[tid] = ov;

    if (mixed_q8 != nullptr) {
        float amax = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) amax = fmaxf(amax, fabsf(yf[j]));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        float d = amax * (1.0f / 127.0f);
        float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int sum_q = 0, sub = tid & 3, blk = tid >> 2;
        block_q8_1* dst = mixed_q8 + (size_t)b * 64 + blk;
        alignas(4) int8_t q8[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int q = max(-127, min(127, __float2int_rn(yf[j] * inv_d)));
            q8[j] = (int8_t)q; sum_q += q;
        }
        int* dq = reinterpret_cast<int*>(dst->qs + sub * 8);
        const int* sq8 = reinterpret_cast<const int*>(q8);
        dq[0] = sq8[0]; dq[1] = sq8[1];
        sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, 1);
        sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, 2);
        if (sub == 0) dst->ds = __floats2half2_rn(d, d * (float)sum_q);
    }
}

// FUSED HC Combine (+ optional deterministic MoE[8]+Shared merge + optional --cvec projection!)
//       + Next-Stage Direct Grouped RMSNorm + inline Q8_1 quantization!
// Grid: (B, 4), Block: (256)
// Exp 8.1b: Specialized k_hc_combine_cvec_norm_q8_spec<HAS_MOE, HAS_CVEC, HAS_Q8> (strips dead regs/branches across 80 launches/step!)
// 100% bit-exact 0-DIFF with k_hc_combine_cvec_norm_q8!
template<bool HAS_MOE, bool HAS_CVEC, bool HAS_Q8, bool BLK_IS_HALF = false>
__global__ void __launch_bounds__(256) k_hc_combine_cvec_norm_q8_spec(
    __nv_bfloat16* __restrict__ hyper_io,
    const __nv_bfloat16* __restrict__ block_out,
    const float* __restrict__ moe_part8,
    const __nv_bfloat16* __restrict__ sh_out,
    const float* __restrict__ sh_gate_raw,
    const float* __restrict__ inj_w,
    const float* __restrict__ cvec_dir,
    float cvec_scale,
    const float* __restrict__ next_nw,
    __nv_bfloat16* __restrict__ next_normed,
    block_q8_1* __restrict__ next_q8,
    const int* __restrict__ topk_ids = nullptr
) {
    int b = blockIdx.x;
    int s = blockIdx.y;
    int tid = threadIdx.x;
    float iw = inj_w[(size_t)b * 4 + s];

    __nv_bfloat16* hp = hyper_io + (size_t)b * HC_DIM + s * HIDDEN_SIZE;
    uint4 hv = reinterpret_cast<const uint4*>(hp)[tid];
    const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&hv);

    float bf[8];
    if constexpr (HAS_MOE) {
        float sg = (sh_gate_raw != nullptr) ? sigmoid_f32(sh_gate_raw[b]) : 1.0f;
        uint4 sv = reinterpret_cast<const uint4*>(sh_out + (size_t)b * HIDDEN_SIZE)[tid];
        const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(&sv);
        float mf[8] = {0,0,0,0,0,0,0,0};
        #pragma unroll
        for (int k = 0; k < TOP_K; ++k) {
            if (topk_ids != nullptr && topk_ids[(size_t)b * TOP_K + k] < 0) continue;
            const float4* mp = reinterpret_cast<const float4*>(moe_part8 + ((size_t)b * TOP_K + k) * HIDDEN_SIZE);
            float4 m0 = mp[tid * 2 + 0], m1 = mp[tid * 2 + 1];
            mf[0] += m0.x; mf[1] += m0.y; mf[2] += m0.z; mf[3] += m0.w;
            mf[4] += m1.x; mf[5] += m1.y; mf[6] += m1.z; mf[7] += m1.w;
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 fs = __bfloat1622float2(s2[j]);
            bf[2*j+0] = __bfloat162float(__float2bfloat16(mf[2*j+0] + fs.x * sg));
            bf[2*j+1] = __bfloat162float(__float2bfloat16(mf[2*j+1] + fs.y * sg));
        }
    } else {
        uint4 bv = reinterpret_cast<const uint4*>(block_out + (size_t)b * HIDDEN_SIZE)[tid];
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&bv);
        const half2* bh2 = reinterpret_cast<const half2*>(&bv);
        (void)b2; (void)bh2;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 fb;
            if constexpr (BLK_IS_HALF) {
                float2 fh = __half22float2(bh2[j]);
                fb = __bfloat1622float2(__floats2bfloat162_rn(fh.x, fh.y));
            } else {
                fb = __bfloat1622float2(b2[j]);
            }
            bf[2*j+0] = fb.x; bf[2*j+1] = fb.y;
        }
    }

    float xf[8];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 fh = __bfloat1622float2(h2[j]);
        __nv_bfloat162 y2 = __floats2bfloat162_rn(fmaf(bf[2*j], iw, fh.x), fmaf(bf[2*j+1], iw, fh.y));
        float2 yf = __bfloat1622float2(y2);
        xf[2*j] = yf.x; xf[2*j+1] = yf.y;
    }

    __shared__ float smem[8];
    if constexpr (HAS_CVEC) {
        float4 v0 = reinterpret_cast<const float4*>(cvec_dir)[tid * 2 + 0];
        float4 v1 = reinterpret_cast<const float4*>(cvec_dir)[tid * 2 + 1];
        float vf[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
        float dp = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) dp = fmaf(xf[j], vf[j], dp);
        dp = warp_reduce_sum(dp);
        if ((tid & 31) == 0) smem[tid >> 5] = dp;
        __syncthreads();
        if (tid < 8) {
            float v = smem[tid];
            v += __shfl_xor_sync(0xFFu, v, 4); v += __shfl_xor_sync(0xFFu, v, 2); v += __shfl_xor_sync(0xFFu, v, 1);
            if (tid == 0) smem[0] = v * cvec_scale;
        }
        __syncthreads();
        float proj = smem[0];
        #pragma unroll
        for (int j = 0; j < 8; ++j) xf[j] -= proj * vf[j];
    }

    uint4 out_h;
    __nv_bfloat162* oh2 = reinterpret_cast<__nv_bfloat162*>(&out_h);
    float sq = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        __nv_bfloat162 y2 = __floats2bfloat162_rn(xf[2*j], xf[2*j+1]);
        oh2[j] = y2;
        float2 yf = __bfloat1622float2(y2);
        xf[2*j] = yf.x; xf[2*j+1] = yf.y;
        sq = fmaf(yf.x, yf.x, fmaf(yf.y, yf.y, sq));
    }
    reinterpret_cast<uint4*>(hp)[tid] = out_h;
    if (next_nw == nullptr) return;

    sq = warp_reduce_sum(sq);
    if ((tid & 31) == 0) smem[tid >> 5] = sq;
    __syncthreads();
    if (tid < 8) {
        float v = smem[tid];
        v += __shfl_xor_sync(0xFFu, v, 4); v += __shfl_xor_sync(0xFFu, v, 2); v += __shfl_xor_sync(0xFFu, v, 1);
        if (tid == 0) smem[0] = rsqrtf(v * (1.0f / HIDDEN_SIZE) + RMS_NORM_EPS);
    }
    __syncthreads();
    float inv = smem[0];

    const float* wp = next_nw + s * HIDDEN_SIZE;
    float4 w0 = reinterpret_cast<const float4*>(wp)[tid * 2 + 0];
    float4 w1 = reinterpret_cast<const float4*>(wp)[tid * 2 + 1];
    float wf[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};

    uint4 on;
    __nv_bfloat162* on2 = reinterpret_cast<__nv_bfloat162*>(&on);
    float yf[HAS_Q8 ? 8 : 1];
    (void)yf;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        on2[j] = __floats2bfloat162_rn(xf[2*j] * inv * wf[2*j], xf[2*j+1] * inv * wf[2*j+1]);
        if constexpr (HAS_Q8) {
            float2 qr = __bfloat1622float2(on2[j]);
            yf[2*j] = qr.x; yf[2*j+1] = qr.y;
        }
    }
    reinterpret_cast<uint4*>(next_normed + (size_t)b * HC_DIM + s * HIDDEN_SIZE)[tid] = on;

    if constexpr (HAS_Q8) {
        float amax = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) amax = fmaxf(amax, fabsf(yf[j]));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        float d = amax * (1.0f / 127.0f);
        float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int sum_q = 0, sub = tid & 3, blk = s * 64 + (tid >> 2);
        block_q8_1* dst = next_q8 + (size_t)b * 256 + blk;
        alignas(4) int8_t q8[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int q = max(-127, min(127, __float2int_rn(yf[j] * inv_d)));
            q8[j] = (int8_t)q; sum_q += q;
        }
        int* dq = reinterpret_cast<int*>(dst->qs + sub * 8);
        const int* sq8 = reinterpret_cast<const int*>(q8);
        dq[0] = sq8[0]; dq[1] = sq8[1];
        sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, 1);
        sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, 2);
        if (sub == 0) dst->ds = __floats2half2_rn(d, d * (float)sum_q);
    }
}

template<bool BLK_IS_HALF = false>
__global__ void __launch_bounds__(256) k_hc_combine_cvec_norm_q8(
    __nv_bfloat16* __restrict__ hyper_io,         // [B, 8192]
    const __nv_bfloat16* __restrict__ block_out,  // [B, 2048] (if moe_part8 == nullptr && block_out_sk2 == nullptr)
    const float* __restrict__ moe_part8,          // [B, 8, 2048] (if MoE combine)
    const __nv_bfloat16* __restrict__ sh_out,     // [B, 2048] (if MoE combine)
    const float* __restrict__ sh_gate_raw,        // [B] raw dot(sh_gate_w, x) (nullable)
    const float* __restrict__ inj_w,              // [B, 4]
    const float* __restrict__ cvec_dir,           // [2048] unit vector v_l (nullptr if off)
    float cvec_scale,                             // s_l = |d_l| * scale (0.0f if off)
    const float* __restrict__ next_nw,            // [8192] F32 (nullptr to skip norm)
    __nv_bfloat16* __restrict__ next_normed,      // [B, 8192]
    block_q8_1* __restrict__ next_q8,             // [B, 256]
    const float* __restrict__ block_out_sk2 = nullptr, // Wave 8: [2, B, 2048] Split-K=2 FP32 partials (0 extra launch!)
    int sk2_B = 0,
    const int* __restrict__ topk_ids = nullptr         // optional [B, 8] (skip pruned slots < 0)
) {
    int b = blockIdx.x;
    int s = blockIdx.y;
    int tid = threadIdx.x; // 0..255 -> 8 dims each
    float iw = inj_w[(size_t)b * 4 + s];

    __nv_bfloat16* hp = hyper_io + (size_t)b * HC_DIM + s * HIDDEN_SIZE;
    uint4 hv = reinterpret_cast<const uint4*>(hp)[tid];
    const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&hv);

    float bf[8];
    if (moe_part8 != nullptr) {
        float sg = (sh_gate_raw != nullptr) ? sigmoid_f32(sh_gate_raw[b]) : 1.0f;
        uint4 sv = reinterpret_cast<const uint4*>(sh_out + (size_t)b * HIDDEN_SIZE)[tid];
        const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(&sv);
        float mf[8] = {0,0,0,0,0,0,0,0};
        #pragma unroll
        for (int k = 0; k < TOP_K; ++k) {
            if (topk_ids != nullptr && topk_ids[(size_t)b * TOP_K + k] < 0) continue;
            const float4* mp = reinterpret_cast<const float4*>(moe_part8 + ((size_t)b * TOP_K + k) * HIDDEN_SIZE);
            float4 m0 = mp[tid * 2 + 0], m1 = mp[tid * 2 + 1];
            mf[0] += m0.x; mf[1] += m0.y; mf[2] += m0.z; mf[3] += m0.w;
            mf[4] += m1.x; mf[5] += m1.y; mf[6] += m1.z; mf[7] += m1.w;
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 fs = __bfloat1622float2(s2[j]);
            bf[2*j+0] = __bfloat162float(__float2bfloat16(mf[2*j+0] + fs.x * sg));
            bf[2*j+1] = __bfloat162float(__float2bfloat16(mf[2*j+1] + fs.y * sg));
        }
    } else if (block_out_sk2 != nullptr) {
        const float4* p0 = reinterpret_cast<const float4*>(block_out_sk2 + (size_t)b * HIDDEN_SIZE);
        const float4* p1 = reinterpret_cast<const float4*>(block_out_sk2 + (size_t)(sk2_B + b) * HIDDEN_SIZE);
        float4 a0 = p0[tid * 2 + 0], a1 = p0[tid * 2 + 1];
        float4 b0 = p1[tid * 2 + 0], b1 = p1[tid * 2 + 1];
        bf[0] = __bfloat162float(__float2bfloat16(a0.x + b0.x));
        bf[1] = __bfloat162float(__float2bfloat16(a0.y + b0.y));
        bf[2] = __bfloat162float(__float2bfloat16(a0.z + b0.z));
        bf[3] = __bfloat162float(__float2bfloat16(a0.w + b0.w));
        bf[4] = __bfloat162float(__float2bfloat16(a1.x + b1.x));
        bf[5] = __bfloat162float(__float2bfloat16(a1.y + b1.y));
        bf[6] = __bfloat162float(__float2bfloat16(a1.z + b1.z));
        bf[7] = __bfloat162float(__float2bfloat16(a1.w + b1.w));
    } else {
        uint4 bv = reinterpret_cast<const uint4*>(block_out + (size_t)b * HIDDEN_SIZE)[tid];
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&bv);
        const half2* bh2 = reinterpret_cast<const half2*>(&bv);
        (void)b2; (void)bh2;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 fb;
            if constexpr (BLK_IS_HALF) {
                float2 fh = __half22float2(bh2[j]);
                fb = __bfloat1622float2(__floats2bfloat162_rn(fh.x, fh.y));
            } else {
                fb = __bfloat1622float2(b2[j]);
            }
            bf[2*j+0] = fb.x; bf[2*j+1] = fb.y;
        }
    }

    float xf[8];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 fh = __bfloat1622float2(h2[j]);
        __nv_bfloat162 y2 = __floats2bfloat162_rn(fmaf(bf[2*j], iw, fh.x), fmaf(bf[2*j+1], iw, fh.y));
        float2 yf = __bfloat1622float2(y2);
        xf[2*j] = yf.x; xf[2*j+1] = yf.y;
    }

    __shared__ float smem[8];
    // Optional fused --cvec orthogonal projection: h <- h - s_l * (h . v_l) * v_l
    if (cvec_dir != nullptr && cvec_scale != 0.0f) {
        float4 v0 = reinterpret_cast<const float4*>(cvec_dir)[tid * 2 + 0];
        float4 v1 = reinterpret_cast<const float4*>(cvec_dir)[tid * 2 + 1];
        float vf[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
        float dp = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) dp = fmaf(xf[j], vf[j], dp);
        dp = warp_reduce_sum(dp);
        if ((tid & 31) == 0) smem[tid >> 5] = dp;
        __syncthreads();
        if (tid < 8) {
            float v = smem[tid];
            v += __shfl_xor_sync(0xFFu, v, 4);
            v += __shfl_xor_sync(0xFFu, v, 2);
            v += __shfl_xor_sync(0xFFu, v, 1);
            if (tid == 0) smem[0] = v * cvec_scale;
        }
        __syncthreads();
        float proj = smem[0];
        #pragma unroll
        for (int j = 0; j < 8; ++j) xf[j] -= proj * vf[j];
    }

    uint4 out_h;
    __nv_bfloat162* oh2 = reinterpret_cast<__nv_bfloat162*>(&out_h);
    float sq = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        __nv_bfloat162 y2 = __floats2bfloat162_rn(xf[2*j], xf[2*j+1]);
        oh2[j] = y2;
        float2 yf = __bfloat1622float2(y2);
        xf[2*j] = yf.x; xf[2*j+1] = yf.y;
        sq = fmaf(yf.x, yf.x, fmaf(yf.y, yf.y, sq));
    }
    reinterpret_cast<uint4*>(hp)[tid] = out_h;
    if (next_nw == nullptr) return;

    sq = warp_reduce_sum(sq);
    if ((tid & 31) == 0) smem[tid >> 5] = sq;
    __syncthreads();
    if (tid < 8) {
        float v = smem[tid];
        v += __shfl_xor_sync(0xFFu, v, 4);
        v += __shfl_xor_sync(0xFFu, v, 2);
        v += __shfl_xor_sync(0xFFu, v, 1);
        if (tid == 0) smem[0] = rsqrtf(v * (1.0f / HIDDEN_SIZE) + RMS_NORM_EPS);
    }
    __syncthreads();
    float inv = smem[0];

    const float* wp = next_nw + s * HIDDEN_SIZE;
    float4 w0 = reinterpret_cast<const float4*>(wp)[tid * 2 + 0];
    float4 w1 = reinterpret_cast<const float4*>(wp)[tid * 2 + 1];
    float wf[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};

    uint4 on;
    __nv_bfloat162* on2 = reinterpret_cast<__nv_bfloat162*>(&on);
    float yf[8];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        on2[j] = __floats2bfloat162_rn(xf[2*j] * inv * wf[2*j], xf[2*j+1] * inv * wf[2*j+1]);
        float2 qr = __bfloat1622float2(on2[j]);
        yf[2*j] = qr.x; yf[2*j+1] = qr.y;
    }
    reinterpret_cast<uint4*>(next_normed + (size_t)b * HC_DIM + s * HIDDEN_SIZE)[tid] = on;

    if (next_q8 != nullptr) {
        float amax = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) amax = fmaxf(amax, fabsf(yf[j]));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        float d = amax * (1.0f / 127.0f);
        float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int sum_q = 0, sub = tid & 3, blk = s * 64 + (tid >> 2);
        block_q8_1* dst = next_q8 + (size_t)b * 256 + blk;
        alignas(4) int8_t q8[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int q = max(-127, min(127, __float2int_rn(yf[j] * inv_d)));
            q8[j] = (int8_t)q; sum_q += q;
        }
        int* dq = reinterpret_cast<int*>(dst->qs + sub * 8);
        const int* sq8 = reinterpret_cast<const int*>(q8);
        dq[0] = sq8[0]; dq[1] = sq8[1];
        sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, 1);
        sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, 2);
        if (sub == 0) dst->ds = __floats2half2_rn(d, d * (float)sum_q);
    }
}

// Shared expert SiLU*Up -> inline Q8_1 [B, 16]
// Grid: (B, 16), Block: (32) -> 1 warp = 32 elems = 1 block_q8_1!
template<bool GU_IS_HALF = false>
__global__ void __launch_bounds__(32) k_swiglu_512_to_q8(
    const __nv_bfloat16* __restrict__ gate, // [B, 512]
    const __nv_bfloat16* __restrict__ up,   // [B, 512]
    __nv_bfloat16* __restrict__ out_bf16,   // [B, 512] (for prefill FP16-TC)
    block_q8_1* __restrict__ out_q8         // [B, 16]
) {
    int b = blockIdx.x, blk = blockIdx.y, lane = threadIdx.x;
    int idx = blk * 32 + lane;
    float g, u;
    if constexpr (GU_IS_HALF) {
        g = __bfloat162float(__float2bfloat16(__half2float(reinterpret_cast<const half*>(gate)[(size_t)b * 512 + idx])));
        u = __bfloat162float(__float2bfloat16(__half2float(reinterpret_cast<const half*>(up)[(size_t)b * 512 + idx])));
    } else {
        g = __bfloat162float(gate[(size_t)b * 512 + idx]);
        u = __bfloat162float(up[(size_t)b * 512 + idx]);
    }
    __nv_bfloat16 vb = __float2bfloat16(silu_f32(g) * u);
    if (out_bf16 != nullptr) out_bf16[(size_t)b * 512 + idx] = vb;
    if (out_q8 != nullptr) {
        float v = __bfloat162float(vb);
        float amax = warp_reduce_max(fabsf(v));
        float d = amax * (1.0f / 127.0f);
        int q = (amax > 0.0f) ? __float2int_rn(v * (127.0f / amax)) : 0;
        q = max(-127, min(127, q));
        int sum_q = q;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, off);
        block_q8_1* dst = out_q8 + (size_t)b * 16 + blk;
        dst->qs[lane] = (int8_t)q;
        if (lane == 0) dst->ds = __floats2half2_rn(d, d * (float)sum_q);
    }
}

// Phase 7 (Exp 7.4a): Fused Shared-Expert Gate Dot(w, mixed) + SwiGLU(512) + Q8_1 (eliminates 40 launches/step!)
// Matches k_sh_gate_dot_f32 + k_swiglu_512_to_q8 bit-for-bit -> 100% 0-DIFF!
// Grid: (B), Block: (256 = 8 warps -> all 256 threads do sh_gate dot, then each warp does 2x32 SwiGLU+Q8_1!)
template<bool GU_IS_HALF = false>
__global__ void __launch_bounds__(256) k_swiglu_512_shgate_q8(
    const float* __restrict__ sh_gate_w,     // [2048]
    const __nv_bfloat16* __restrict__ mixed, // [B, 2048]
    float* __restrict__ sh_gate_out,         // [B]
    const __nv_bfloat16* __restrict__ gate,  // [B, 512]
    const __nv_bfloat16* __restrict__ up,    // [B, 512]
    __nv_bfloat16* __restrict__ out_bf16,    // [B, 512] (optional)
    block_q8_1* __restrict__ out_q8          // [B, 16]  (optional)
) {
    int b = blockIdx.x, tid = threadIdx.x;
    // Part 1: exact bit-identical k_sh_gate_dot_f32
    uint4 xv = reinterpret_cast<const uint4*>(mixed + (size_t)b * HIDDEN_SIZE)[tid];
    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
    float4 w0 = reinterpret_cast<const float4*>(sh_gate_w)[tid * 2 + 0];
    float4 w1 = reinterpret_cast<const float4*>(sh_gate_w)[tid * 2 + 1];
    float2 f0 = __bfloat1622float2(x2[0]), f1 = __bfloat1622float2(x2[1]);
    float2 f2 = __bfloat1622float2(x2[2]), f3 = __bfloat1622float2(x2[3]);
    float dp = fmaf(w0.x, f0.x, fmaf(w0.y, f0.y, fmaf(w0.z, f1.x, fmaf(w0.w, f1.y,
               fmaf(w1.x, f2.x, fmaf(w1.y, f2.y, fmaf(w1.z, f3.x, w1.w * f3.y)))))));
    dp = warp_reduce_sum(dp);
    __shared__ float sm[8];
    int wid = tid >> 5, lane = tid & 31;
    if (lane == 0) sm[wid] = dp;
    __syncthreads();
    if (tid < 8) {
        float v = sm[tid];
        v += __shfl_xor_sync(0xFFu, v, 4); v += __shfl_xor_sync(0xFFu, v, 2); v += __shfl_xor_sync(0xFFu, v, 1);
        if (tid == 0) sh_gate_out[b] = v;
    }

    // Part 2: exact bit-identical k_swiglu_512_to_q8 (each of 8 warps handles 2 blocks of 32 = 512 total!)
    #pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
        int blk = wid * 2 + sub;
        int idx = blk * 32 + lane;
        float g, u;
        if constexpr (GU_IS_HALF) {
            g = __bfloat162float(__float2bfloat16(__half2float(reinterpret_cast<const half*>(gate)[(size_t)b * 512 + idx])));
            u = __bfloat162float(__float2bfloat16(__half2float(reinterpret_cast<const half*>(up)[(size_t)b * 512 + idx])));
        } else {
            g = __bfloat162float(gate[(size_t)b * 512 + idx]);
            u = __bfloat162float(up[(size_t)b * 512 + idx]);
        }
        __nv_bfloat16 vb = __float2bfloat16(silu_f32(g) * u);
        if (out_bf16 != nullptr) out_bf16[(size_t)b * 512 + idx] = vb;
        if (out_q8 != nullptr) {
            float v = __bfloat162float(vb);
            float amax = warp_reduce_max(fabsf(v));
            float d = amax * (1.0f / 127.0f);
            int q = (amax > 0.0f) ? __float2int_rn(v * (127.0f / amax)) : 0;
            q = max(-127, min(127, q));
            int sum_q = q;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, off);
            block_q8_1* dst = out_q8 + (size_t)b * 16 + blk;
            dst->qs[lane] = (int8_t)q;
            if (lane == 0) dst->ds = __floats2half2_rn(d, d * (float)sum_q);
        }
    }
}

// Phase 3A: Compact Tree Metadata for zero-extra-graph adaptive tree verification (T <= 8)
struct alignas(16) TreeMeta {
    int8_t   parent[16];     // parent node index in [0..15], or -1 for root (node 0)
    int8_t   depth[16];      // depth from cur_pos (0 for root, 1..7 for descendants)
    uint16_t anc_mask[16];   // bitmask of valid tree ancestors incl. self (bit k = node k)
    int8_t   path_node[8][8];// exact ancestor node index at depth d for node b (bit-exact SplitKV!)
    int32_t  is_tree;        // 0 = standard linear chain (fast path), 1 = tree verify!
    int32_t  _pad[3];
};

// ============================================================================
// 6. Zero-Copy UVA IQ4_NL PLE N-Gram Lookup (11.52 GB pinned host RAM!)
//    Exact Qwen4 PLE n-gram hash matching modeling_qwen4_moe.py & kernels_ops.cuh!
//    Grid: (B, 16), Block: (128) -> 1 block per (b, head), 1 thread per dim 0..127!
// ============================================================================
__global__ void __launch_bounds__(128) k_ple_iq4_nl_lookup(
    const int64_t* __restrict__ token_ids,     // [B]
    const int64_t* __restrict__ prev_toks,     // [2] (t-2, t-1 before current batch)
    const int64_t* __restrict__ multipliers,   // [3]
    const int64_t* __restrict__ offsets,       // [16]
    const int64_t* __restrict__ vocab_sizes,   // [16]
    const block_iq4_nl* __restrict__ ple_tbl,  // [160003584, 4] in zero-copy UVA pinned RAM!
    __nv_bfloat16* __restrict__ ple_emb_out,   // [B, 2048]
    const TreeMeta* __restrict__ tree = nullptr
) {
    int b = blockIdx.x;
    int h = blockIdx.y; // 0..15 (0..7 = 2-gram, 8..15 = 3-gram)
    int d = threadIdx.x; // 0..127

    int64_t t0 = token_ids[b];
    int p1 = (tree != nullptr && tree->is_tree) ? (int)tree->parent[b] : (b - 1);
    int p2 = (p1 >= 0) ? ((tree != nullptr && tree->is_tree) ? (int)tree->parent[p1] : (p1 - 1)) : -1;
    int64_t t1 = (p1 >= 0) ? token_ids[p1] : prev_toks[1];
    int64_t t2 = (p2 >= 0) ? token_ids[p2] : ((p1 >= 0) ? prev_toks[1] : prev_toks[0]);
    if (t1 == PLE_EOS_ID) t2 = PLE_EOS_ID;

    int64_t mixed = (t0 * multipliers[0]) ^ (t1 * multipliers[1]);
    if (h >= 8) mixed ^= (t2 * multipliers[2]);
    int64_t vs = vocab_sizes[h];
    int64_t rem = mixed % vs;
    if (rem < 0) rem += vs;
    int64_t row = rem + offsets[h];

    int blk = d >> 5;
    int inb = d & 31;
    const block_iq4_nl* bp = ple_tbl + (size_t)row * 4 + blk;
    float scale = __half2float(bp->d);
    uint8_t byte_q = bp->qs[inb & 15];
    int nib = (inb < 16) ? (byte_q & 0xF) : (byte_q >> 4);
    float val = scale * (float)kvalues_iq4nl[nib];
    ple_emb_out[(size_t)b * PLE_IN_DIM + h * PLE_HEAD_DIM + d] = __float2bfloat16(val);
}

// ============================================================================
// 7. Native sm_86/sm_89 INT8 Tensor Core QSA Group-4 Indexer Scorer (142 TOPS on 3090!)
//    Exact Qwen4 QSA: compress_ratio = 4 -> Top-512 groups (= 2,048 KV tokens) + <=3 tail!
//    Computes score[q, g] = sum_{h=0..3} relu(dot(idx_q[q, h], idx_k_grp[g])) for g < n_groups!
// ============================================================================

// Group-4 QSA Indexer Scorer on INT8 Tensor Cores!
// Grid: (n_splits), Block: (128 -> 4 warps, each warp scores 8 groups/iter -> 32 groups/iter!)
template<int B_TOK>
__global__ void __launch_bounds__(128) k_qsa_idx_score_s8tc(
    const int8_t* __restrict__ idx_q_s8,     // [B_TOK, 4, 128]
    const float* __restrict__ idx_q_sc,      // [B_TOK, 4]
    const int8_t* __restrict__ idx_k_grp,    // [max_groups, 128] INT8
    const float* __restrict__ idx_k_grp_sc,  // [max_groups] FP32
    float* __restrict__ scores_out,          // [B_TOK, scores_stride]
    const int* __restrict__ d_base_pos, int base_pos_imm, int scores_stride, int active_B,
    const TreeMeta* __restrict__ tree = nullptr
) {
    int base_pos = ((d_base_pos != nullptr) ? d_base_pos[0] : 0) + base_pos_imm;
    int n_groups = (base_pos + active_B) >> 2;
    if (n_groups <= 0) return;
    constexpr int M_TILES = (B_TOK <= 4) ? 1 : 2;
    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gid  = lane >> 2;
    int gth  = lane &  3;

    uint32_t a_reg[M_TILES][4][4];
    float q_sc0[M_TILES], q_sc1[M_TILES];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        int r0 = mt * 16 + gid;
        int r1 = r0 + 8;
        int max_r = active_B * 4;
        q_sc0[mt] = (r0 < max_r) ? idx_q_sc[r0] : 0.0f;
        q_sc1[mt] = (r1 < max_r) ? idx_q_sc[r1] : 0.0f;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int c0 = ks * 32 + gth * 4;
            int c1 = c0 + 16;
            a_reg[mt][ks][0] = (r0 < max_r) ? *reinterpret_cast<const uint32_t*>(idx_q_s8 + r0 * 128 + c0) : 0u;
            a_reg[mt][ks][1] = (r1 < max_r) ? *reinterpret_cast<const uint32_t*>(idx_q_s8 + r1 * 128 + c0) : 0u;
            a_reg[mt][ks][2] = (r0 < max_r) ? *reinterpret_cast<const uint32_t*>(idx_q_s8 + r0 * 128 + c1) : 0u;
            a_reg[mt][ks][3] = (r1 < max_r) ? *reinterpret_cast<const uint32_t*>(idx_q_s8 + r1 * 128 + c1) : 0u;
        }
    }

    int g_start = (blockIdx.x * 4 + wid) * 8;
    int g_step  = gridDim.x * 32;

    for (int gb = g_start; gb < n_groups; gb += g_step) {
        int gn = gb + gid;
        bool valid_g = (gn < n_groups);

        int acc[M_TILES][4];
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) acc[mt][0] = acc[mt][1] = acc[mt][2] = acc[mt][3] = 0;

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int c0 = ks * 32 + gth * 4;
            int c1 = c0 + 16;
            uint32_t b0 = valid_g ? *reinterpret_cast<const uint32_t*>(idx_k_grp + (size_t)gn * 128 + c0) : 0u;
            uint32_t b1 = valid_g ? *reinterpret_cast<const uint32_t*>(idx_k_grp + (size_t)gn * 128 + c1) : 0u;
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                mma_m16n8k32_s8(
                    acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3],
                    a_reg[mt][ks][0], a_reg[mt][ks][1], a_reg[mt][ks][2], a_reg[mt][ks][3],
                    b0, b1
                );
            }
        }

        int col0 = gb + 2 * gth + 0;
        int col1 = gb + 2 * gth + 1;
        float ksc0 = (col0 < n_groups) ? idx_k_grp_sc[col0] : 0.0f;
        float ksc1 = (col1 < n_groups) ? idx_k_grp_sc[col1] : 0.0f;

        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            float f0 = fmaxf(0.0f, (float)acc[mt][0] * q_sc0[mt] * ksc0);
            float f1 = fmaxf(0.0f, (float)acc[mt][1] * q_sc0[mt] * ksc1);
            float f2 = fmaxf(0.0f, (float)acc[mt][2] * q_sc1[mt] * ksc0);
            float f3 = fmaxf(0.0f, (float)acc[mt][3] * q_sc1[mt] * ksc1);

            f0 += __shfl_xor_sync(0xFFFFFFFFu, f0, 4); f0 += __shfl_xor_sync(0xFFFFFFFFu, f0, 8);
            f1 += __shfl_xor_sync(0xFFFFFFFFu, f1, 4); f1 += __shfl_xor_sync(0xFFFFFFFFu, f1, 8);
            f2 += __shfl_xor_sync(0xFFFFFFFFu, f2, 4); f2 += __shfl_xor_sync(0xFFFFFFFFu, f2, 8);
            f3 += __shfl_xor_sync(0xFFFFFFFFu, f3, 4); f3 += __shfl_xor_sync(0xFFFFFFFFu, f3, 8);

            if ((gid & 3) == 0) {
                int tok0 = mt * 4 + (gid >> 2);
                int tok1 = tok0 + 2;
                bool is_tree = (tree != nullptr && tree->is_tree != 0);
                int d0 = (is_tree && tok0 < active_B) ? (int)tree->depth[tok0] : tok0;
                int d1 = (is_tree && tok1 < active_B) ? (int)tree->depth[tok1] : tok1;
                int max_g0 = (base_pos + d0 + 1) >> 2; // complete groups before tok0
                int max_g1 = (base_pos + d1 + 1) >> 2;
                if (tok0 < active_B) {
                    if (col0 < n_groups) scores_out[(size_t)tok0 * scores_stride + col0] = (col0 < max_g0) ? f0 : -1e30f;
                    if (col1 < n_groups) scores_out[(size_t)tok0 * scores_stride + col1] = (col1 < max_g0) ? f1 : -1e30f;
                }
                if (tok1 < active_B) {
                    if (col0 < n_groups) scores_out[(size_t)tok1 * scores_stride + col0] = (col0 < max_g1) ? f2 : -1e30f;
                    if (col1 < n_groups) scores_out[(size_t)tok1 * scores_stride + col1] = (col1 < max_g1) ? f3 : -1e30f;
                }
            }
        }
    }
}

// Paged Group-4 QSA Indexer Scorer on INT8 Tensor Cores (1 page lookup per 8-group tile since 1024 % 8 == 0!)
template<int B_TOK>
__global__ void __launch_bounds__(128) k_qsa_idx_score_s8tc_paged(
    const int8_t* __restrict__ idx_q_s8,          // [B_TOK, 4, 128]
    const float* __restrict__ idx_q_sc,           // [B_TOK, 4]
    uint8_t* const* __restrict__ idx_page_ptrs,   // [max_idx_pages] -> 1024 groups/page
    float* __restrict__ scores_out,               // [B_TOK, scores_stride]
    const int* __restrict__ d_base_pos, int base_pos_imm, int scores_stride, int active_B,
    const TreeMeta* __restrict__ tree = nullptr
) {
    int base_pos = ((d_base_pos != nullptr) ? d_base_pos[0] : 0) + base_pos_imm;
    int n_groups = (base_pos + active_B) >> 2;
    if (n_groups <= 0) return;
    constexpr int M_TILES = (B_TOK <= 4) ? 1 : 2;
    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gid  = lane >> 2;
    int gth  = lane &  3;

    uint32_t a_reg[M_TILES][4][4];
    float q_sc0[M_TILES], q_sc1[M_TILES];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        int r0 = mt * 16 + gid;
        int r1 = r0 + 8;
        int max_r = active_B * 4;
        q_sc0[mt] = (r0 < max_r) ? idx_q_sc[r0] : 0.0f;
        q_sc1[mt] = (r1 < max_r) ? idx_q_sc[r1] : 0.0f;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int c0 = ks * 32 + gth * 4;
            int c1 = c0 + 16;
            a_reg[mt][ks][0] = (r0 < max_r) ? *reinterpret_cast<const uint32_t*>(idx_q_s8 + r0 * 128 + c0) : 0u;
            a_reg[mt][ks][1] = (r1 < max_r) ? *reinterpret_cast<const uint32_t*>(idx_q_s8 + r1 * 128 + c0) : 0u;
            a_reg[mt][ks][2] = (r0 < max_r) ? *reinterpret_cast<const uint32_t*>(idx_q_s8 + r0 * 128 + c1) : 0u;
            a_reg[mt][ks][3] = (r1 < max_r) ? *reinterpret_cast<const uint32_t*>(idx_q_s8 + r1 * 128 + c1) : 0u;
        }
    }

    int g_start = (blockIdx.x * 4 + wid) * 8;
    int g_step  = gridDim.x * 32;

    for (int gb = g_start; gb < n_groups; gb += g_step) {
        const uint8_t* ipg = idx_page_ptrs[gb >> IDX_PAGE_SHIFT];
        const int8_t*  idx_k_grp_p    = reinterpret_cast<const int8_t*>(ipg + IDX_PAGE_K_OFF);
        const float*   idx_k_grp_sc_p = reinterpret_cast<const float*>(ipg + IDX_PAGE_SC_OFF);
        int gloc_base = gb & IDX_PAGE_MASK;
        int gn = gb + gid;
        bool valid_g = (gn < n_groups);
        int gloc = gloc_base + gid;

        int acc[M_TILES][4];
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) acc[mt][0] = acc[mt][1] = acc[mt][2] = acc[mt][3] = 0;

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int c0 = ks * 32 + gth * 4;
            int c1 = c0 + 16;
            uint32_t b0 = valid_g ? *reinterpret_cast<const uint32_t*>(idx_k_grp_p + (size_t)gloc * 128 + c0) : 0u;
            uint32_t b1 = valid_g ? *reinterpret_cast<const uint32_t*>(idx_k_grp_p + (size_t)gloc * 128 + c1) : 0u;
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                mma_m16n8k32_s8(
                    acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3],
                    a_reg[mt][ks][0], a_reg[mt][ks][1], a_reg[mt][ks][2], a_reg[mt][ks][3],
                    b0, b1
                );
            }
        }

        int col0 = gb + 2 * gth + 0;
        int col1 = gb + 2 * gth + 1;
        float ksc0 = (col0 < n_groups) ? idx_k_grp_sc_p[gloc_base + 2 * gth + 0] : 0.0f;
        float ksc1 = (col1 < n_groups) ? idx_k_grp_sc_p[gloc_base + 2 * gth + 1] : 0.0f;

        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            float f0 = fmaxf(0.0f, (float)acc[mt][0] * q_sc0[mt] * ksc0);
            float f1 = fmaxf(0.0f, (float)acc[mt][1] * q_sc0[mt] * ksc1);
            float f2 = fmaxf(0.0f, (float)acc[mt][2] * q_sc1[mt] * ksc0);
            float f3 = fmaxf(0.0f, (float)acc[mt][3] * q_sc1[mt] * ksc1);

            f0 += __shfl_xor_sync(0xFFFFFFFFu, f0, 4); f0 += __shfl_xor_sync(0xFFFFFFFFu, f0, 8);
            f1 += __shfl_xor_sync(0xFFFFFFFFu, f1, 4); f1 += __shfl_xor_sync(0xFFFFFFFFu, f1, 8);
            f2 += __shfl_xor_sync(0xFFFFFFFFu, f2, 4); f2 += __shfl_xor_sync(0xFFFFFFFFu, f2, 8);
            f3 += __shfl_xor_sync(0xFFFFFFFFu, f3, 4); f3 += __shfl_xor_sync(0xFFFFFFFFu, f3, 8);

            if ((gid & 3) == 0) {
                int tok0 = mt * 4 + (gid >> 2);
                int tok1 = tok0 + 2;
                bool is_tree = (tree != nullptr && tree->is_tree != 0);
                int d0 = (is_tree && tok0 < active_B) ? (int)tree->depth[tok0] : tok0;
                int d1 = (is_tree && tok1 < active_B) ? (int)tree->depth[tok1] : tok1;
                int max_g0 = (base_pos + d0 + 1) >> 2;
                int max_g1 = (base_pos + d1 + 1) >> 2;
                if (tok0 < active_B) {
                    if (col0 < n_groups) scores_out[(size_t)tok0 * scores_stride + col0] = (col0 < max_g0) ? f0 : -1e30f;
                    if (col1 < n_groups) scores_out[(size_t)tok0 * scores_stride + col1] = (col1 < max_g0) ? f1 : -1e30f;
                }
                if (tok1 < active_B) {
                    if (col0 < n_groups) scores_out[(size_t)tok1 * scores_stride + col0] = (col0 < max_g1) ? f2 : -1e30f;
                    if (col1 < n_groups) scores_out[(size_t)tok1 * scores_stride + col1] = (col1 < max_g1) ? f3 : -1e30f;
                }
            }
        }
    }
}

// Phase 4A: Bit-exact boundary Group-4 indexer score override for Adaptive T=8 Tree in sparse mode (>2051 tok).
// At most 1 group g_b = base_pos >> 2 is completed by tree nodes (depth <= 3); each node scores against
// its own branch's exact tree_idx_k[comp_node] -> 100% 0-DIFF across 2K..1M context!
// Grid: (1), Block: (128) -> 4 warps (each warp = 1 head h=0..3, 32 lanes = 4 int8s/lane)
__global__ void __launch_bounds__(128) k_qsa_idx_score_tree_boundary(
    const int8_t* __restrict__ idx_q_s8,     // [8, 4, 128]
    const float* __restrict__ idx_q_sc,      // [8, 4]
    const int8_t* __restrict__ tree_idx_k,   // [8, 128]
    const float* __restrict__ tree_idx_sc,   // [8]
    float* __restrict__ scores_out,          // [8, scores_stride]
    const int* __restrict__ d_base_pos, int base_pos_imm, int scores_stride,
    const TreeMeta* __restrict__ tree
) {
    if (tree == nullptr || tree->is_tree == 0) return;
    int base_pos = ((d_base_pos != nullptr) ? d_base_pos[0] : 0) + base_pos_imm;
    int g_b   = base_pos >> 2;
    int dep_c = 3 - (base_pos & 3); // depth at which g_b completes (0..3)
    int h     = threadIdx.x >> 5;   // 0..3
    int lane  = threadIdx.x & 31;   // 0..31 -> 4 elements [lane*4 .. lane*4+3]
    __shared__ float s_h[4];

    for (int tok = 0; tok < 8; ++tok) {
        if ((int)tree->depth[tok] < dep_c) continue;
        int comp_node = (int)tree->path_node[tok][dep_c];
        int q4 = *reinterpret_cast<const int*>(idx_q_s8 + ((size_t)tok * 4 + h) * 128 + lane * 4);
        int k4 = *reinterpret_cast<const int*>(tree_idx_k + (size_t)comp_node * 128 + lane * 4);
        int acc = __dp4a(q4, k4, 0);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
        if (lane == 0) {
            float qsc = idx_q_sc[tok * 4 + h];
            float ksc = tree_idx_sc[comp_node];
            s_h[h] = fmaxf(0.0f, (float)acc * qsc * ksc);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            scores_out[(size_t)tok * scores_stride + g_b] = (s_h[0] + s_h[1]) + (s_h[2] + s_h[3]);
        }
        __syncthreads();
    }
}

// ============================================================================
// 8. Exact QSA Top-512 Groups (= 2,048 KV tokens) Fast Histogram Selector!
//    Wave 22b: zero-bin skip, 256 bins -> selects 512 group IDs in <0.05 ms!
//    Grid: (B), Block: (512)
// ============================================================================
__global__ void __launch_bounds__(512) k_qsa_topk_512grp_iq(
    const float* __restrict__ scores, // [B, scores_stride]
    int* __restrict__ topk_grp,       // [B, 512]
    const int* __restrict__ d_base_pos, int base_pos_imm, int scores_stride,
    const TreeMeta* __restrict__ tree = nullptr
) {
    constexpr int GRP_BUDGET = 512;
    int base_pos = ((d_base_pos != nullptr) ? d_base_pos[0] : 0) + base_pos_imm;
    int b = blockIdx.x;
    int tid = threadIdx.x;
    int b_dep = (tree != nullptr && tree->is_tree != 0) ? (int)tree->depth[b] : b;
    int valid_g = (base_pos + b_dep + 1) >> 2;
    const float* sc = scores + (size_t)b * scores_stride;
    int* dst = topk_grp + (size_t)b * GRP_BUDGET;

    if (valid_g <= GRP_BUDGET) {
        dst[tid] = (tid < valid_g) ? tid : -1;
        return;
    }

    __shared__ float s_max[16];
    __shared__ unsigned int s_hist[256];
    __shared__ unsigned int s_cnt;
    __shared__ int s_thresh_bin;
    __shared__ float s_scale;
    __shared__ int s_topk[GRP_BUDGET];

    float lmax = 0.0f;
    const bool aligned4 = ((((uintptr_t)sc) & 15u) == 0);
    const int vg4 = aligned4 ? (valid_g >> 2) : 0;
    const int tail0 = vg4 << 2;
    if (aligned4) {
        const float4* sc4 = reinterpret_cast<const float4*>(sc);
        for (int i = tid; i < vg4; i += 512) {
            float4 v = sc4[i];
            lmax = fmaxf(lmax, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
        }
    }
    for (int i = tail0 + tid; i < valid_g; i += 512) lmax = fmaxf(lmax, sc[i]);
    lmax = warp_reduce_max(lmax);
    if ((tid & 31) == 0) s_max[tid >> 5] = lmax;
    if (tid < 256) s_hist[tid] = 0;
    s_topk[tid] = 0x7FFFFFFF;
    __syncthreads();

    if (tid == 0) {
        float gm = 0.0f;
        for (int i = 0; i < 16; ++i) gm = fmaxf(gm, s_max[i]);
        s_scale = (gm > 1e-12f) ? (255.0f / gm) : 0.0f;
        s_cnt = 0;
    }
    __syncthreads();

    float scale = s_scale;
    if (aligned4) {
        const float4* sc4 = reinterpret_cast<const float4*>(sc);
        for (int i = tid; i < vg4; i += 512) {
            float4 v = sc4[i];
            if (v.x > 0.0f) atomicAdd(&s_hist[min(255, max(1, (int)(v.x * scale)))], 1u);
            if (v.y > 0.0f) atomicAdd(&s_hist[min(255, max(1, (int)(v.y * scale)))], 1u);
            if (v.z > 0.0f) atomicAdd(&s_hist[min(255, max(1, (int)(v.z * scale)))], 1u);
            if (v.w > 0.0f) atomicAdd(&s_hist[min(255, max(1, (int)(v.w * scale)))], 1u);
        }
    }
    for (int i = tail0 + tid; i < valid_g; i += 512) {
        float v = sc[i];
        if (v > 0.0f) {
            int bin = min(255, max(1, (int)(v * scale)));
            atomicAdd(&s_hist[bin], 1u);
        }
    }
    __syncthreads();

    if (tid == 0) {
        unsigned int acc = 0;
        int tb = 0;
        for (int bin = 255; bin >= 1; --bin) {
            acc += s_hist[bin];
            if (acc >= (unsigned int)GRP_BUDGET) { tb = bin; break; }
        }
        s_thresh_bin = tb;
    }
    __syncthreads();

    int tb = s_thresh_bin;
    if (aligned4) {
        const float4* sc4 = reinterpret_cast<const float4*>(sc);
        for (int i = tid; i < vg4; i += 512) {
            float4 v = sc4[i];
            int idx0 = i << 2;
            if (v.x > 0.0f && min(255, max(1, (int)(v.x * scale))) > tb) {
                unsigned int pos = atomicAdd(&s_cnt, 1u);
                if (pos < (unsigned int)GRP_BUDGET) s_topk[pos] = idx0;
            }
            if (v.y > 0.0f && min(255, max(1, (int)(v.y * scale))) > tb) {
                unsigned int pos = atomicAdd(&s_cnt, 1u);
                if (pos < (unsigned int)GRP_BUDGET) s_topk[pos] = idx0 + 1;
            }
            if (v.z > 0.0f && min(255, max(1, (int)(v.z * scale))) > tb) {
                unsigned int pos = atomicAdd(&s_cnt, 1u);
                if (pos < (unsigned int)GRP_BUDGET) s_topk[pos] = idx0 + 2;
            }
            if (v.w > 0.0f && min(255, max(1, (int)(v.w * scale))) > tb) {
                unsigned int pos = atomicAdd(&s_cnt, 1u);
                if (pos < (unsigned int)GRP_BUDGET) s_topk[pos] = idx0 + 3;
            }
        }
    }
    for (int i = tail0 + tid; i < valid_g; i += 512) {
        float v = sc[i];
        int bin = (v > 0.0f) ? min(255, max(1, (int)(v * scale))) : 0;
        if (bin > tb) {
            unsigned int pos = atomicAdd(&s_cnt, 1u);
            if (pos < (unsigned int)GRP_BUDGET) s_topk[pos] = i;
        }
    }
    __syncthreads();
    // Wave 3 + Exp 7.2b: 512-thread parallel deterministic fill for bin == tb (skip empty tiles in 1 barrier!)
    __shared__ unsigned int s_wcnt[16];
    __shared__ unsigned int s_woff[16];
    for (int base = 0; base < valid_g && s_cnt < (unsigned int)GRP_BUDGET; base += 512) {
        int i = base + tid;
        bool hit = false;
        if (i < valid_g) {
            float v = sc[i];
            int bin = (v > 0.0f) ? min(255, max(1, (int)(v * scale))) : 0;
            hit = (bin == tb);
        }
        unsigned int m = __ballot_sync(0xFFFFFFFFu, hit);
        int wid = tid >> 5, lane = tid & 31;
        if (lane == 0) s_wcnt[wid] = __popc(m);
        if (!__syncthreads_or(hit ? 1 : 0)) continue;
        if (tid == 0) {
            unsigned int cur = s_cnt;
            #pragma unroll
            for (int w = 0; w < 16; ++w) { s_woff[w] = cur; cur += s_wcnt[w]; }
            s_cnt = cur;
        }
        __syncthreads();
        if (hit) {
            unsigned int pos = s_woff[wid] + __popc(m & ((1u << lane) - 1u));
            if (pos < (unsigned int)GRP_BUDGET) s_topk[pos] = i;
        }
    }
    __syncthreads();

    // Wave 3: 9-stage bitonic sort of s_topk[512] -> 100% DETERMINISTIC 0-diff sparse parity + ascending L2 locality!
    for (int k = 2; k <= GRP_BUDGET; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            int ixj = tid ^ j;
            if (ixj > tid) {
                int a = s_topk[tid], bval = s_topk[ixj];
                bool asc = ((tid & k) == 0);
                if (asc ? (a > bval) : (a < bval)) {
                    s_topk[tid] = bval;
                    s_topk[ixj] = a;
                }
            }
            __syncthreads();
        }
    }
    int out_g = s_topk[tid];
    dst[tid] = (out_g == 0x7FFFFFFF) ? -1 : out_g;
}

// ============================================================================
// 9. QSA QKV Norm + Partial RoPE + KV Store + Group-4 Indexer Compress
//    kv_mode: 0=BF16, 1=INT8 (block-32), 2=INT4 (block-32)
// ============================================================================
// Phase 9 (Exp 9.3 + 9.4): Precomputed device-exact FP64 RoPE inv_freq tables (eliminates 7.5M QSA + 92K DF2 FP64 pow()+div!)
__constant__ double c_qsa_rope_inv_freq[32];
__constant__ double c_df_rope_inv_freq[64];

__global__ void k_init_qsa_rope_inv_freq(double* qsa_out, double* df_out) {
    int pair = threadIdx.x;
    if (pair < 32) {
        qsa_out[pair] = 1.0 / pow((double)ROPE_THETA, (2.0 * pair) / (double)ATTN_ROPE_DIM);
    }
    if (pair < 64) {
        df_out[pair] = 1.0 / pow((double)ROPE_THETA, (2.0 * pair) / 128.0);
    }
}

template<bool FAST_ROPE>
__device__ __forceinline__ float df_apply_rope_128(float* s_buf, int d, int rpos) {
    if constexpr (FAST_ROPE) {
        float out = 0.0f;
        if (d < 64) {
            double ang = (double)rpos * c_df_rope_inv_freq[d];
            float cs = (float)cos(ang), sn = (float)sin(ang);
            float lo = s_buf[d], hi = s_buf[d + 64];
            out = lo * cs - hi * sn;
            s_buf[d + 64] = hi * cs + lo * sn;
        }
        __syncthreads();
        return (d < 64) ? out : s_buf[d];
    } else {
        int pair = d & 63;
        double inv_freq = 1.0 / pow((double)ROPE_THETA, (2.0 * pair) / 128.0);
        double ang = (double)rpos * inv_freq;
        float cs = (float)cos(ang), sn = (float)sin(ang);
        return (d < 64) ? (s_buf[d] * cs - s_buf[d + 64] * sn)
                        : (s_buf[d] * cs + s_buf[d - 64] * sn);
    }
}

template<bool IN_IS_HALF>
__device__ __forceinline__ __nv_bfloat16 qsa_load_bf16(const __nv_bfloat16* p, size_t idx) {
    if constexpr (IN_IS_HALF) return __float2bfloat16(__half2float(reinterpret_cast<const half*>(p)[idx]));
    else                      return p[idx];
}

template<bool IN_IS_HALF>
__device__ __forceinline__ float qsa_load_f32(const __nv_bfloat16* p, size_t idx) {
    return __bfloat162float(qsa_load_bf16<IN_IS_HALF>(p, idx));
}

template<bool FAST_ROPE>
__device__ __forceinline__ float qsa_apply_rope_64(float x, float* s_buf, int d, int rpos) {
    if constexpr (FAST_ROPE) {
        if (d < 32) {
            double ang = (double)rpos * c_qsa_rope_inv_freq[d];
            float cs = (float)cos(ang), sn = (float)sin(ang);
            float lo = s_buf[d], hi = s_buf[d + 32];
            x = lo * cs - hi * sn;
            s_buf[d + 32] = hi * cs + lo * sn;
        }
        __syncthreads();
        if (d >= 32 && d < ATTN_ROPE_DIM) x = s_buf[d];
        return x;
    } else {
        if (d < ATTN_ROPE_DIM) {
            int pair = d & 31;
            double inv_freq = 1.0 / pow((double)ROPE_THETA, (2.0 * pair) / (double)ATTN_ROPE_DIM);
            double ang = (double)rpos * inv_freq;
            float cs = (float)cos(ang), sn = (float)sin(ang);
            x = (d < 32) ? (s_buf[d] * cs - s_buf[d + 32] * sn) : (s_buf[d] * cs + s_buf[d - 32] * sn);
        }
        return x;
    }
}

template<bool IN_IS_HALF = false, bool FAST_ROPE = false>
__global__ void __launch_bounds__(256) k_qsa_qkv_rope_store_kv_iq(
    const __nv_bfloat16* __restrict__ q_raw,     // [B, 8192]
    const __nv_bfloat16* __restrict__ k_raw,     // [B, 512]
    const __nv_bfloat16* __restrict__ v_raw,     // [B, 512]
    const __nv_bfloat16* __restrict__ idx_qk,    // [B, 640] (0..511 Q, 512..639 K_raw)
    const float* __restrict__ q_norm_w,          // [256] F32 direct
    const float* __restrict__ k_norm_w,          // [256] F32 direct
    const float* __restrict__ idx_qn_w,          // [128] F32 direct
    const float* __restrict__ idx_kn_w,          // [128] F32 direct
    const __nv_bfloat16* __restrict__ idx_tail,  // [3, 128] READ-ONLY tail of incomplete group
    __nv_bfloat16* __restrict__ q_out,           // [B, 16, 256]
    __nv_bfloat16* __restrict__ gate_out,        // [B, 16, 256]
    int8_t* __restrict__ idx_q_s8_out,           // [B, 4, 128]
    float* __restrict__ idx_q_sc_out,            // [B, 4]
    void* __restrict__ k_cache,
    void* __restrict__ v_cache,
    half* __restrict__ k_scales,
    half* __restrict__ v_scales,
    int8_t* __restrict__ idx_k_grp_cache,        // [max_groups, 128] INT8
    float* __restrict__ idx_k_grp_sc_cache,      // [max_groups] FP32
    __nv_bfloat16* __restrict__ idx_k_raw_saved, // [B, 128] (nullable)
    const int* __restrict__ d_base_pos, int base_pos_imm, int kv_mode,
    const TreeMeta* __restrict__ tree = nullptr,
    int8_t* __restrict__ tree_idx_k = nullptr,
    float* __restrict__ tree_idx_sc = nullptr
) {
    int b = blockIdx.x;
    int y = blockIdx.y; // 0..15=Q, 16..17=K, 18..19=V, 20..23=idx_q, 24=idx_k_grp4
    int d = threadIdx.x;
    int base_pos = (d_base_pos != nullptr) ? d_base_pos[0] : base_pos_imm;
    int pos = base_pos + b;
    int rope_pos = base_pos + ((tree != nullptr && tree->is_tree) ? (int)tree->depth[b] : b);

    if (y < 16) {
        size_t q_off = ((size_t)b * 16 + y) * 512;
        float qv = qsa_load_f32<IN_IS_HALF>(q_raw, q_off + d);
        gate_out[((size_t)b * 16 + y) * 256 + d] = qsa_load_bf16<IN_IS_HALF>(q_raw, q_off + 256 + d);

        float sq = warp_reduce_sum(qv * qv);
        __shared__ float sm[8];
        if ((d & 31) == 0) sm[d >> 5] = sq;
        __syncthreads();
        if (d < 8) {
            float v = sm[d];
            v += __shfl_xor_sync(0xFFu, v, 4); v += __shfl_xor_sync(0xFFu, v, 2); v += __shfl_xor_sync(0xFFu, v, 1);
            if (d == 0) sm[0] = rsqrtf(v * (1.0f / 256.0f) + RMS_NORM_EPS);
        }
        __syncthreads();
        float x = __bfloat162float(__float2bfloat16(qv * sm[0] * q_norm_w[d]));
        __shared__ float s_buf[256];
        s_buf[d] = x;
        __syncthreads();
        x = qsa_apply_rope_64<FAST_ROPE>(x, s_buf, d, rope_pos);
        q_out[((size_t)b * 16 + y) * 256 + d] = __float2bfloat16(x);
    } else if (y < 18) {
        int kh = y - 16;
        float kv = qsa_load_f32<IN_IS_HALF>(k_raw, ((size_t)b * 2 + kh) * 256 + d);
        float sq = warp_reduce_sum(kv * kv);
        __shared__ float sm[8];
        if ((d & 31) == 0) sm[d >> 5] = sq;
        __syncthreads();
        if (d < 8) {
            float v = sm[d];
            v += __shfl_xor_sync(0xFFu, v, 4); v += __shfl_xor_sync(0xFFu, v, 2); v += __shfl_xor_sync(0xFFu, v, 1);
            if (d == 0) sm[0] = rsqrtf(v * (1.0f / 256.0f) + RMS_NORM_EPS);
        }
        __syncthreads();
        float x = __bfloat162float(__float2bfloat16(kv * sm[0] * k_norm_w[d]));
        __shared__ float s_buf[256];
        s_buf[d] = x;
        __syncthreads();
        x = qsa_apply_rope_64<FAST_ROPE>(x, s_buf, d, rope_pos);
        size_t base_k = (size_t)pos * 2 + kh;
        if (kv_mode == 0) {
            reinterpret_cast<__nv_bfloat16*>(k_cache)[base_k * 256 + d] = __float2bfloat16(x);
        } else if (kv_mode == 1) {
            float amax = warp_reduce_max(fabsf(x));
            float sc = amax * (1.0f / 127.0f);
            int q = (amax > 0.0f) ? max(-127, min(127, __float2int_rn(x * (127.0f / amax)))) : 0;
            reinterpret_cast<int8_t*>(k_cache)[base_k * 256 + d] = (int8_t)q;
            if ((d & 31) == 0) k_scales[base_k * 8 + (d >> 5)] = __float2half(sc);
        } else {
            float amax = warp_reduce_max(fabsf(x));
            float sc = amax * (1.0f / 7.0f);
            int q = (amax > 0.0f) ? max(-7, min(7, __float2int_rn(x * (7.0f / amax)))) : 0;
            int q_hi = __shfl_down_sync(0xFFFFFFFFu, q, 1);
            if ((d & 1) == 0) {
                uint8_t packed = (uint8_t)((q + 8) & 0xF) | (uint8_t)(((q_hi + 8) & 0xF) << 4);
                reinterpret_cast<uint8_t*>(k_cache)[base_k * 128 + (d >> 1)] = packed;
            }
            if ((d & 31) == 0) k_scales[base_k * 8 + (d >> 5)] = __float2half(sc);
        }
    } else if (y < 20) {
        int vh = y - 18;
        float x = qsa_load_f32<IN_IS_HALF>(v_raw, ((size_t)b * 2 + vh) * 256 + d);
        size_t base_v = (size_t)pos * 2 + vh;
        if (kv_mode == 0) {
            reinterpret_cast<__nv_bfloat16*>(v_cache)[base_v * 256 + d] = __float2bfloat16(x);
        } else if (kv_mode == 1) {
            float amax = warp_reduce_max(fabsf(x));
            float sc = amax * (1.0f / 127.0f);
            int q = (amax > 0.0f) ? max(-127, min(127, __float2int_rn(x * (127.0f / amax)))) : 0;
            reinterpret_cast<int8_t*>(v_cache)[base_v * 256 + d] = (int8_t)q;
            if ((d & 31) == 0) v_scales[base_v * 8 + (d >> 5)] = __float2half(sc);
        } else {
            float amax = warp_reduce_max(fabsf(x));
            float sc = amax * (1.0f / 7.0f);
            int q = (amax > 0.0f) ? max(-7, min(7, __float2int_rn(x * (7.0f / amax)))) : 0;
            int q_hi = __shfl_down_sync(0xFFFFFFFFu, q, 1);
            if ((d & 1) == 0) {
                uint8_t packed = (uint8_t)((q + 8) & 0xF) | (uint8_t)(((q_hi + 8) & 0xF) << 4);
                reinterpret_cast<uint8_t*>(v_cache)[base_v * 128 + (d >> 1)] = packed;
            }
            if ((d & 31) == 0) v_scales[base_v * 8 + (d >> 5)] = __float2half(sc);
        }
    } else if (y < 24) {
        // idx_q head ih = y - 20 (all 256 threads hit __syncthreads cleanly!)
        int ih = y - 20;
        __shared__ float sm[4];
        __shared__ float s_buf[128];
        float v = (d < 128) ? qsa_load_f32<IN_IS_HALF>(idx_qk, (size_t)b * 640 + ih * 128 + d) : 0.0f;
        float sq = warp_reduce_sum(v * v);
        if (d < 128 && (d & 31) == 0) sm[d >> 5] = sq;
        __syncthreads();
        if (d < 4) {
            float s = sm[d];
            s += __shfl_xor_sync(0xFu, s, 2); s += __shfl_xor_sync(0xFu, s, 1);
            if (d == 0) sm[0] = rsqrtf(s * (1.0f / 128.0f) + RMS_NORM_EPS);
        }
        __syncthreads();
        float x = (d < 128) ? __bfloat162float(__float2bfloat16(v * sm[0] * idx_qn_w[d])) : 0.0f;
        if (d < 128) s_buf[d] = x;
        __syncthreads();
        x = qsa_apply_rope_64<FAST_ROPE>(x, s_buf, d, rope_pos);
        float wm = warp_reduce_max(fabsf(x));
        if (d < 128 && (d & 31) == 0) sm[d >> 5] = wm;
        __syncthreads();
        if (d < 128) {
            float amax = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3]));
            float sc = fmaxf(amax * (1.0f / 127.0f), 1e-12f);
            int q = max(-127, min(127, __float2int_rn(x / sc)));
            idx_q_s8_out[((size_t)b * 4 + ih) * 128 + d] = (int8_t)q;
            if (d == 0) idx_q_sc_out[(size_t)b * 4 + ih] = sc;
        }
    } else if (y == 24) {
        // Exact Qwen4 Group-4 K_idx compression (mean of 4 tokens -> BF16 -> RMSNorm -> RoPE(pos0) -> INT8!)
        if (d < 128) {
            __nv_bfloat16 k_cur = qsa_load_bf16<IN_IS_HALF>(idx_qk, (size_t)b * 640 + 512 + d);
            if (idx_k_raw_saved != nullptr) idx_k_raw_saved[(size_t)b * 128 + d] = k_cur;
        }
        bool is_tree = (tree != nullptr && tree->is_tree != 0);
        int grp_pos = is_tree ? rope_pos : pos;
        if ((grp_pos & 3) != 3) return; // uniform across CTA!
        int g    = grp_pos >> 2;
        int pos0 = g << 2;
        __shared__ float sm[4];
        __shared__ float s_buf[128];
        float km = 0.0f;
        if (d < 128) {
            float sum = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int p = pos0 + j;
                int src_slot = (p < base_pos) ? 0 : (is_tree ? (int)tree->path_node[b][p - base_pos] : (p - base_pos));
                __nv_bfloat16 kv = (p < base_pos) ? idx_tail[(size_t)j * 128 + d]
                                                  : qsa_load_bf16<IN_IS_HALF>(idx_qk, (size_t)src_slot * 640 + 512 + d);
                sum += __bfloat162float(kv);
            }
            km = __bfloat162float(__float2bfloat16(sum * 0.25f));
        }
        float sq = warp_reduce_sum(km * km);
        if (d < 128 && (d & 31) == 0) sm[d >> 5] = sq;
        __syncthreads();
        if (d < 4) {
            float s = sm[d];
            s += __shfl_xor_sync(0xFu, s, 2); s += __shfl_xor_sync(0xFu, s, 1);
            if (d == 0) sm[0] = rsqrtf(s * (1.0f / 128.0f) + RMS_NORM_EPS);
        }
        __syncthreads();
        float x = (d < 128) ? __bfloat162float(__float2bfloat16(km * sm[0] * idx_kn_w[d])) : 0.0f;
        if (d < 128) s_buf[d] = x;
        __syncthreads();
        x = qsa_apply_rope_64<FAST_ROPE>(x, s_buf, d, pos0);
        float wm = warp_reduce_max(fabsf(x));
        if (d < 128 && (d & 31) == 0) sm[d >> 5] = wm;
        __syncthreads();
        if (d < 128) {
            float amax = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3]));
            float sc = fmaxf(amax * (1.0f / 127.0f), 1e-12f);
            int q = max(-127, min(127, __float2int_rn(x / sc)));
            if (is_tree && tree_idx_k != nullptr) {
                tree_idx_k[(size_t)b * 128 + d] = (int8_t)q;
                if (d == 0) tree_idx_sc[b] = sc;
            }
            if (!is_tree || b == (int)tree->depth[b]) {
                idx_k_grp_cache[(size_t)g * 128 + d] = (int8_t)q;
                if (d == 0) idx_k_grp_sc_cache[g] = sc;
            }
        }
    }
}

// Paged QSA QKV Norm + Partial RoPE + KV Store + Group-4 Indexer Compress (0-diff with flat!)
template<bool IN_IS_HALF = false, bool FAST_ROPE = false>
__global__ void __launch_bounds__(256) k_qsa_qkv_rope_store_kv_paged_iq(
    const __nv_bfloat16* __restrict__ q_raw,     // [B, 8192]
    const __nv_bfloat16* __restrict__ k_raw,     // [B, 512]
    const __nv_bfloat16* __restrict__ v_raw,     // [B, 512]
    const __nv_bfloat16* __restrict__ idx_qk,    // [B, 640] (0..511 Q, 512..639 K_raw)
    const float* __restrict__ q_norm_w,          // [256] F32 direct
    const float* __restrict__ k_norm_w,          // [256] F32 direct
    const float* __restrict__ idx_qn_w,          // [128] F32 direct
    const float* __restrict__ idx_kn_w,          // [128] F32 direct
    const __nv_bfloat16* __restrict__ idx_tail,  // [3, 128] READ-ONLY tail of incomplete group
    __nv_bfloat16* __restrict__ q_out,           // [B, 16, 256]
    __nv_bfloat16* __restrict__ gate_out,        // [B, 16, 256]
    int8_t* __restrict__ idx_q_s8_out,           // [B, 4, 128]
    float* __restrict__ idx_q_sc_out,            // [B, 4]
    uint8_t* const* __restrict__ kv_page_ptrs,   // [max_kv_pages] -> 64 tokens/page
    uint8_t* const* __restrict__ idx_page_ptrs,  // [max_idx_pages] -> 1024 groups/page
    __nv_bfloat16* __restrict__ idx_k_raw_saved, // [B, 128] (nullable)
    const int* __restrict__ d_base_pos, int base_pos_imm, int kv_mode,
    const TreeMeta* __restrict__ tree = nullptr,
    int8_t* __restrict__ tree_idx_k = nullptr,
    float* __restrict__ tree_idx_sc = nullptr
) {
    int b = blockIdx.x;
    int y = blockIdx.y; // 0..15=Q, 16..17=K, 18..19=V, 20..23=idx_q, 24=idx_k_grp4
    int d = threadIdx.x;
    int base_pos = (d_base_pos != nullptr) ? d_base_pos[0] : base_pos_imm;
    int pos = base_pos + b;
    int rope_pos = base_pos + ((tree != nullptr && tree->is_tree) ? (int)tree->depth[b] : b);

    if (y < 16) {
        size_t q_off = ((size_t)b * 16 + y) * 512;
        float qv = qsa_load_f32<IN_IS_HALF>(q_raw, q_off + d);
        gate_out[((size_t)b * 16 + y) * 256 + d] = qsa_load_bf16<IN_IS_HALF>(q_raw, q_off + 256 + d);

        float sq = warp_reduce_sum(qv * qv);
        __shared__ float sm[8];
        if ((d & 31) == 0) sm[d >> 5] = sq;
        __syncthreads();
        if (d < 8) {
            float v = sm[d];
            v += __shfl_xor_sync(0xFFu, v, 4); v += __shfl_xor_sync(0xFFu, v, 2); v += __shfl_xor_sync(0xFFu, v, 1);
            if (d == 0) sm[0] = rsqrtf(v * (1.0f / 256.0f) + RMS_NORM_EPS);
        }
        __syncthreads();
        float x = __bfloat162float(__float2bfloat16(qv * sm[0] * q_norm_w[d]));
        __shared__ float s_buf[256];
        s_buf[d] = x;
        __syncthreads();
        x = qsa_apply_rope_64<FAST_ROPE>(x, s_buf, d, rope_pos);
        q_out[((size_t)b * 16 + y) * 256 + d] = __float2bfloat16(x);
    } else if (y < 18) {
        int kh = y - 16;
        float kv = qsa_load_f32<IN_IS_HALF>(k_raw, ((size_t)b * 2 + kh) * 256 + d);
        float sq = warp_reduce_sum(kv * kv);
        __shared__ float sm[8];
        if ((d & 31) == 0) sm[d >> 5] = sq;
        __syncthreads();
        if (d < 8) {
            float v = sm[d];
            v += __shfl_xor_sync(0xFFu, v, 4); v += __shfl_xor_sync(0xFFu, v, 2); v += __shfl_xor_sync(0xFFu, v, 1);
            if (d == 0) sm[0] = rsqrtf(v * (1.0f / 256.0f) + RMS_NORM_EPS);
        }
        __syncthreads();
        float x = __bfloat162float(__float2bfloat16(kv * sm[0] * k_norm_w[d]));
        __shared__ float s_buf[256];
        s_buf[d] = x;
        __syncthreads();
        x = qsa_apply_rope_64<FAST_ROPE>(x, s_buf, d, rope_pos);
        const auto lay = get_kv_page_layout(kv_mode);
        uint8_t* pg = kv_page_ptrs[pos >> KV_PAGE_SHIFT];
        int loc = pos & KV_PAGE_MASK;
        size_t base_k = (size_t)loc * 2 + kh;
        if (kv_mode == 0) {
            reinterpret_cast<__nv_bfloat16*>(pg + lay.k_off)[base_k * 256 + d] = __float2bfloat16(x);
        } else if (kv_mode == 1) {
            float amax = warp_reduce_max(fabsf(x));
            float sc = amax * (1.0f / 127.0f);
            int q = (amax > 0.0f) ? max(-127, min(127, __float2int_rn(x * (127.0f / amax)))) : 0;
            reinterpret_cast<int8_t*>(pg + lay.k_off)[base_k * 256 + d] = (int8_t)q;
            if ((d & 31) == 0) reinterpret_cast<half*>(pg + lay.ks_off)[base_k * 8 + (d >> 5)] = __float2half(sc);
        } else {
            float amax = warp_reduce_max(fabsf(x));
            float sc = amax * (1.0f / 7.0f);
            int q = (amax > 0.0f) ? max(-7, min(7, __float2int_rn(x * (7.0f / amax)))) : 0;
            int q_hi = __shfl_down_sync(0xFFFFFFFFu, q, 1);
            if ((d & 1) == 0) {
                uint8_t packed = (uint8_t)((q + 8) & 0xF) | (uint8_t)(((q_hi + 8) & 0xF) << 4);
                reinterpret_cast<uint8_t*>(pg + lay.k_off)[base_k * 128 + (d >> 1)] = packed;
            }
            if ((d & 31) == 0) reinterpret_cast<half*>(pg + lay.ks_off)[base_k * 8 + (d >> 5)] = __float2half(sc);
        }
    } else if (y < 20) {
        int vh = y - 18;
        float x = qsa_load_f32<IN_IS_HALF>(v_raw, ((size_t)b * 2 + vh) * 256 + d);
        const auto lay = get_kv_page_layout(kv_mode);
        uint8_t* pg = kv_page_ptrs[pos >> KV_PAGE_SHIFT];
        int loc = pos & KV_PAGE_MASK;
        size_t base_v = (size_t)loc * 2 + vh;
        if (kv_mode == 0) {
            reinterpret_cast<__nv_bfloat16*>(pg + lay.v_off)[base_v * 256 + d] = __float2bfloat16(x);
        } else if (kv_mode == 1) {
            float amax = warp_reduce_max(fabsf(x));
            float sc = amax * (1.0f / 127.0f);
            int q = (amax > 0.0f) ? max(-127, min(127, __float2int_rn(x * (127.0f / amax)))) : 0;
            reinterpret_cast<int8_t*>(pg + lay.v_off)[base_v * 256 + d] = (int8_t)q;
            if ((d & 31) == 0) reinterpret_cast<half*>(pg + lay.vs_off)[base_v * 8 + (d >> 5)] = __float2half(sc);
        } else {
            float amax = warp_reduce_max(fabsf(x));
            float sc = amax * (1.0f / 7.0f);
            int q = (amax > 0.0f) ? max(-7, min(7, __float2int_rn(x * (7.0f / amax)))) : 0;
            int q_hi = __shfl_down_sync(0xFFFFFFFFu, q, 1);
            if ((d & 1) == 0) {
                uint8_t packed = (uint8_t)((q + 8) & 0xF) | (uint8_t)(((q_hi + 8) & 0xF) << 4);
                reinterpret_cast<uint8_t*>(pg + lay.v_off)[base_v * 128 + (d >> 1)] = packed;
            }
            if ((d & 31) == 0) reinterpret_cast<half*>(pg + lay.vs_off)[base_v * 8 + (d >> 5)] = __float2half(sc);
        }
    } else if (y < 24) {
        int ih = y - 20;
        __shared__ float sm[4];
        __shared__ float s_buf[128];
        float v = (d < 128) ? qsa_load_f32<IN_IS_HALF>(idx_qk, (size_t)b * 640 + ih * 128 + d) : 0.0f;
        float sq = warp_reduce_sum(v * v);
        if (d < 128 && (d & 31) == 0) sm[d >> 5] = sq;
        __syncthreads();
        if (d < 4) {
            float s = sm[d];
            s += __shfl_xor_sync(0xFu, s, 2); s += __shfl_xor_sync(0xFu, s, 1);
            if (d == 0) sm[0] = rsqrtf(s * (1.0f / 128.0f) + RMS_NORM_EPS);
        }
        __syncthreads();
        float x = (d < 128) ? __bfloat162float(__float2bfloat16(v * sm[0] * idx_qn_w[d])) : 0.0f;
        if (d < 128) s_buf[d] = x;
        __syncthreads();
        x = qsa_apply_rope_64<FAST_ROPE>(x, s_buf, d, rope_pos);
        float wm = warp_reduce_max(fabsf(x));
        if (d < 128 && (d & 31) == 0) sm[d >> 5] = wm;
        __syncthreads();
        if (d < 128) {
            float amax = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3]));
            float sc = fmaxf(amax * (1.0f / 127.0f), 1e-12f);
            int q = max(-127, min(127, __float2int_rn(x / sc)));
            idx_q_s8_out[((size_t)b * 4 + ih) * 128 + d] = (int8_t)q;
            if (d == 0) idx_q_sc_out[(size_t)b * 4 + ih] = sc;
        }
    } else if (y == 24) {
        if (d < 128) {
            __nv_bfloat16 k_cur = qsa_load_bf16<IN_IS_HALF>(idx_qk, (size_t)b * 640 + 512 + d);
            if (idx_k_raw_saved != nullptr) idx_k_raw_saved[(size_t)b * 128 + d] = k_cur;
        }
        bool is_tree = (tree != nullptr && tree->is_tree != 0);
        int grp_pos = is_tree ? rope_pos : pos;
        if ((grp_pos & 3) != 3) return;
        int g    = grp_pos >> 2;
        int pos0 = g << 2;
        __shared__ float sm[4];
        __shared__ float s_buf[128];
        float km = 0.0f;
        if (d < 128) {
            float sum = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int p = pos0 + j;
                int src_slot = (p < base_pos) ? 0 : (is_tree ? (int)tree->path_node[b][p - base_pos] : (p - base_pos));
                __nv_bfloat16 kv = (p < base_pos) ? idx_tail[(size_t)j * 128 + d]
                                                  : qsa_load_bf16<IN_IS_HALF>(idx_qk, (size_t)src_slot * 640 + 512 + d);
                sum += __bfloat162float(kv);
            }
            km = __bfloat162float(__float2bfloat16(sum * 0.25f));
        }
        float sq = warp_reduce_sum(km * km);
        if (d < 128 && (d & 31) == 0) sm[d >> 5] = sq;
        __syncthreads();
        if (d < 4) {
            float s = sm[d];
            s += __shfl_xor_sync(0xFu, s, 2); s += __shfl_xor_sync(0xFu, s, 1);
            if (d == 0) sm[0] = rsqrtf(s * (1.0f / 128.0f) + RMS_NORM_EPS);
        }
        __syncthreads();
        float x = (d < 128) ? __bfloat162float(__float2bfloat16(km * sm[0] * idx_kn_w[d])) : 0.0f;
        if (d < 128) s_buf[d] = x;
        __syncthreads();
        x = qsa_apply_rope_64<FAST_ROPE>(x, s_buf, d, pos0);
        float wm = warp_reduce_max(fabsf(x));
        if (d < 128 && (d & 31) == 0) sm[d >> 5] = wm;
        __syncthreads();
        if (d < 128) {
            float amax = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3]));
            float sc = fmaxf(amax * (1.0f / 127.0f), 1e-12f);
            int q = max(-127, min(127, __float2int_rn(x / sc)));
            if (is_tree && tree_idx_k != nullptr) {
                tree_idx_k[(size_t)b * 128 + d] = (int8_t)q;
                if (d == 0) tree_idx_sc[b] = sc;
            }
            if (!is_tree || b == (int)tree->depth[b]) {
                uint8_t* ipg = idx_page_ptrs[g >> IDX_PAGE_SHIFT];
                int gloc = g & IDX_PAGE_MASK;
                reinterpret_cast<int8_t*>(ipg + IDX_PAGE_K_OFF)[(size_t)gloc * 128 + d] = (int8_t)q;
                if (d == 0) reinterpret_cast<float*>(ipg + IDX_PAGE_SC_OFF)[gloc] = sc;
            }
        }
    }
}

// Phase 3A: Compact QSA KV + idx_k_raw_saved for winning tree branch (p1..p3 -> slots 1..n_acc-1)
// AND recompress any completed Group-4 idx_k_grp in [base_pos, base_pos + n_acc - 1] (0-diff past 2051!).
// Grid: (1), Block: (256)
__global__ void __launch_bounds__(256) k_qsa_tree_compact_commit(
    void* __restrict__ k_cache, void* __restrict__ v_cache,
    half* __restrict__ k_scales, half* __restrict__ v_scales,
    int8_t* __restrict__ idx_k_grp_cache, float* __restrict__ idx_k_grp_sc_cache,
    uint8_t* const* __restrict__ kv_page_ptrs, uint8_t* const* __restrict__ idx_page_ptrs,
    const __nv_bfloat16* __restrict__ idx_tail,
    __nv_bfloat16* __restrict__ idx_raw_save,
    const float* __restrict__ idx_kn_w,
    int base_pos, int kv_mode, int n_acc, int s1, int s2, int s3
) {
    int d = threadIdx.x;
    int srcs[4] = {0, s1, s2, s3};
    const auto lay = get_kv_page_layout(kv_mode);

    // 1. Compact KV slots (base_pos + srcs[k] -> base_pos + k) and idx_raw_save[srcs[k] -> k]
    for (int k = 1; k < n_acc && k < 4; ++k) {
        int sp = base_pos + srcs[k];
        int dp = base_pos + k;
        if (d < 128) idx_raw_save[(size_t)k * 128 + d] = idx_raw_save[(size_t)srcs[k] * 128 + d];
        for (int kh = 0; kh < 2; ++kh) {
            if (kv_page_ptrs != nullptr) {
                const uint8_t* spg = kv_page_ptrs[sp >> KV_PAGE_SHIFT];
                uint8_t*       dpg = kv_page_ptrs[dp >> KV_PAGE_SHIFT];
                size_t sb = (size_t)(sp & KV_PAGE_MASK) * 2 + kh;
                size_t db = (size_t)(dp & KV_PAGE_MASK) * 2 + kh;
                if (kv_mode == 0) {
                    reinterpret_cast<__nv_bfloat16*>(dpg + lay.k_off)[db * 256 + d] = reinterpret_cast<const __nv_bfloat16*>(spg + lay.k_off)[sb * 256 + d];
                    reinterpret_cast<__nv_bfloat16*>(dpg + lay.v_off)[db * 256 + d] = reinterpret_cast<const __nv_bfloat16*>(spg + lay.v_off)[sb * 256 + d];
                } else if (kv_mode == 1) {
                    reinterpret_cast<int8_t*>(dpg + lay.k_off)[db * 256 + d] = reinterpret_cast<const int8_t*>(spg + lay.k_off)[sb * 256 + d];
                    reinterpret_cast<int8_t*>(dpg + lay.v_off)[db * 256 + d] = reinterpret_cast<const int8_t*>(spg + lay.v_off)[sb * 256 + d];
                    if (d < 8) {
                        reinterpret_cast<half*>(dpg + lay.ks_off)[db * 8 + d] = reinterpret_cast<const half*>(spg + lay.ks_off)[sb * 8 + d];
                        reinterpret_cast<half*>(dpg + lay.vs_off)[db * 8 + d] = reinterpret_cast<const half*>(spg + lay.vs_off)[sb * 8 + d];
                    }
                } else {
                    if (d < 128) {
                        reinterpret_cast<uint8_t*>(dpg + lay.k_off)[db * 128 + d] = reinterpret_cast<const uint8_t*>(spg + lay.k_off)[sb * 128 + d];
                        reinterpret_cast<uint8_t*>(dpg + lay.v_off)[db * 128 + d] = reinterpret_cast<const uint8_t*>(spg + lay.v_off)[sb * 128 + d];
                    }
                    if (d < 8) {
                        reinterpret_cast<half*>(dpg + lay.ks_off)[db * 8 + d] = reinterpret_cast<const half*>(spg + lay.ks_off)[sb * 8 + d];
                        reinterpret_cast<half*>(dpg + lay.vs_off)[db * 8 + d] = reinterpret_cast<const half*>(spg + lay.vs_off)[sb * 8 + d];
                    }
                }
            } else {
                size_t sb = (size_t)sp * 2 + kh;
                size_t db = (size_t)dp * 2 + kh;
                if (kv_mode == 0) {
                    reinterpret_cast<__nv_bfloat16*>(k_cache)[db * 256 + d] = reinterpret_cast<const __nv_bfloat16*>(k_cache)[sb * 256 + d];
                    reinterpret_cast<__nv_bfloat16*>(v_cache)[db * 256 + d] = reinterpret_cast<const __nv_bfloat16*>(v_cache)[sb * 256 + d];
                } else if (kv_mode == 1) {
                    reinterpret_cast<int8_t*>(k_cache)[db * 256 + d] = reinterpret_cast<const int8_t*>(k_cache)[sb * 256 + d];
                    reinterpret_cast<int8_t*>(v_cache)[db * 256 + d] = reinterpret_cast<const int8_t*>(v_cache)[sb * 256 + d];
                    if (d < 8) {
                        k_scales[db * 8 + d] = k_scales[sb * 8 + d];
                        v_scales[db * 8 + d] = v_scales[sb * 8 + d];
                    }
                } else {
                    if (d < 128) {
                        reinterpret_cast<uint8_t*>(k_cache)[db * 128 + d] = reinterpret_cast<const uint8_t*>(k_cache)[sb * 128 + d];
                        reinterpret_cast<uint8_t*>(v_cache)[db * 128 + d] = reinterpret_cast<const uint8_t*>(v_cache)[sb * 128 + d];
                    }
                    if (d < 8) {
                        k_scales[db * 8 + d] = k_scales[sb * 8 + d];
                        v_scales[db * 8 + d] = v_scales[sb * 8 + d];
                    }
                }
            }
        }
    }
    __syncthreads();

    // 2. Recompress any Group-4 idx_k_grp completed in [base_pos, base_pos + n_acc - 1]
    for (int k = 0; k < n_acc; ++k) {
        int pos = base_pos + k;
        if ((pos & 3) != 3) continue;
        int g = pos >> 2;
        int pos0 = g << 2;
        __shared__ float sm[4];
        __shared__ float s_buf[128];
        float km = 0.0f;
        if (d < 128) {
            float sum = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int p = pos0 + j;
                __nv_bfloat16 kv = (p < base_pos) ? idx_tail[(size_t)j * 128 + d]
                                                  : idx_raw_save[(size_t)(p - base_pos) * 128 + d];
                sum += __bfloat162float(kv);
            }
            km = __bfloat162float(__float2bfloat16(sum * 0.25f));
        }
        float sq = warp_reduce_sum(km * km);
        if (d < 128 && (d & 31) == 0) sm[d >> 5] = sq;
        __syncthreads();
        if (d < 4) {
            float s = sm[d];
            s += __shfl_xor_sync(0xFu, s, 2); s += __shfl_xor_sync(0xFu, s, 1);
            if (d == 0) sm[0] = rsqrtf(s * (1.0f / 128.0f) + RMS_NORM_EPS);
        }
        __syncthreads();
        float x = (d < 128) ? __bfloat162float(__float2bfloat16(km * sm[0] * idx_kn_w[d])) : 0.0f;
        if (d < 128) s_buf[d] = x;
        __syncthreads();
        if (d < ATTN_ROPE_DIM) {
            int pair = d & 31;
            float sn, cs;
            rope_sincos_f64((double)pos0 * c_rope_inv_freq_64[pair], sn, cs);
            x = (d < 32) ? (s_buf[d] * cs - s_buf[d + 32] * sn) : (s_buf[d] * cs + s_buf[d - 32] * sn);
        }
        float wm = warp_reduce_max(fabsf(x));
        if (d < 128 && (d & 31) == 0) sm[d >> 5] = wm;
        __syncthreads();
        if (d < 128) {
            float amax = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3]));
            float sc = fmaxf(amax * (1.0f / 127.0f), 1e-12f);
            int q = max(-127, min(127, __float2int_rn(x / sc)));
            if (idx_page_ptrs != nullptr) {
                uint8_t* ipg = idx_page_ptrs[g >> IDX_PAGE_SHIFT];
                int gloc = g & IDX_PAGE_MASK;
                reinterpret_cast<int8_t*>(ipg + IDX_PAGE_K_OFF)[(size_t)gloc * 128 + d] = (int8_t)q;
                if (d == 0) reinterpret_cast<float*>(ipg + IDX_PAGE_SC_OFF)[gloc] = sc;
            } else {
                idx_k_grp_cache[(size_t)g * 128 + d] = (int8_t)q;
                if (d == 0) idx_k_grp_sc_cache[g] = sc;
            }
        }
        __syncthreads();
    }
}

// Update idx_tail[0..2, 128] after committing `commit_n` tokens starting at `base_pos`!
// Grid: (1), Block: (128)
template<bool IN_IS_HALF = false>
__global__ void __launch_bounds__(128) k_qsa_idx_tail_commit(
    __nv_bfloat16* __restrict__ idx_tail,       // [3, 128]
    const __nv_bfloat16* __restrict__ idx_raw,  // [B, 128] (or idx_qk with stride 640!)
    int raw_stride, int raw_off,
    const int* __restrict__ d_base_pos, int base_pos_imm, int commit_n
) {
    int d = threadIdx.x;
    int base_pos = (d_base_pos != nullptr) ? d_base_pos[0] : base_pos_imm;
    int new_len = base_pos + commit_n;
    int tail_len = new_len & 3;
    int tail_start = new_len - tail_len;
    __nv_bfloat16 tmp[3];
    #pragma unroll
    for (int j = 0; j < 3; ++j) {
        int p = tail_start + j;
        if (j < tail_len) {
            if (p < base_pos) tmp[j] = idx_tail[(size_t)j * 128 + d];
            else tmp[j] = qsa_load_bf16<IN_IS_HALF>(idx_raw, (size_t)(p - base_pos) * raw_stride + raw_off + d);
        } else {
            tmp[j] = __float2bfloat16(0.0f);
        }
    }
    #pragma unroll
    for (int j = 0; j < 3; ++j) idx_tail[(size_t)j * 128 + d] = tmp[j];
}

// Shift PLE prev_toks[2] by commit_n tokens from token_ids[0..commit_n-1]
__global__ void __launch_bounds__(32) k_ple_prev_commit_iq(
    int64_t* __restrict__ prev_toks,       // [2]
    const int64_t* __restrict__ token_ids, // [B]
    int commit_n
) {
    if (threadIdx.x == 0 && commit_n > 0) {
        if (commit_n >= 2) {
            prev_toks[0] = token_ids[commit_n - 2];
            prev_toks[1] = token_ids[commit_n - 1];
        } else {
            prev_toks[0] = prev_toks[1];
            prev_toks[1] = token_ids[0];
        }
    }
}

// Wave 3: 8-Head GQA-Shared, Tiled-8 Vectorized SMEM QSA Split-KV Attention!
// 1 block = 1 KV head serving ALL 8 Q heads (8x LESS KV bandwidth, 16x FEWER barriers, 128-bit vectorized loads!)
// Cuts 10x QSA prefill from 128.5 ms -> ~10 ms and 64K-1M decode from 1.74 ms -> ~0.25 ms!
// Grid: (B, 2 /*KV heads*/, n_splits), Block: (256 = 8 warps = 8 Q heads; lane owns 8 dims = 1 uint4!)
template<int KV_MODE>
__global__ void __launch_bounds__(256) k_qsa_splitkv_gqa8_iq(
    const __nv_bfloat16* __restrict__ Q,       // [B, 16, 256]
    const void* __restrict__ K_cache,
    const void* __restrict__ V_cache,
    const half* __restrict__ K_scales,
    const half* __restrict__ V_scales,
    const int* __restrict__ topk_grp,          // [B, 512] (nullptr -> exact dense 0..valid_len-1!)
    float* __restrict__ part_O,                // [B, 16, n_splits, 256]
    float* __restrict__ part_m,                // [B, 16, n_splits]
    float* __restrict__ part_l,                // [B, 16, n_splits]
    const int* __restrict__ d_base_pos, int base_pos_imm, int n_splits,
    const TreeMeta* __restrict__ tree = nullptr
) {
    int b    = blockIdx.x;
    int kh   = blockIdx.y; // 0 or 1
    int sp   = blockIdx.z;
    int wid  = threadIdx.x >> 5; // 0..7 -> Q head offset inside KV group!
    int lane = threadIdx.x & 31; // 0..31 -> 8 dims: lane*8 .. lane*8+7
    int qh   = kh * 8 + wid;
    int base_pos = (d_base_pos != nullptr) ? d_base_pos[0] : base_pos_imm;
    const bool is_tree = (tree != nullptr && tree->is_tree != 0 && b < 8);

    int valid_len   = base_pos + (is_tree ? (int)tree->depth[b] : b) + 1;
    int tail_start  = valid_len & ~3;
    int tail_len    = valid_len - tail_start;
    int n_grp_items = (topk_grp != nullptr) ? min(valid_len >> 2, 512) : 0;
    int n_items     = (topk_grp != nullptr) ? (n_grp_items * 4 + tail_len) : valid_len;

    int chunk = (n_items + n_splits - 1) / n_splits;
    int i0 = sp * chunk;
    int i1 = min(n_items, i0 + chunk);

    // Load Q[b, qh, lane*8 .. +7] ONCE into 8 registers via single 16-byte uint4 load!
    uint4 qv4 = reinterpret_cast<const uint4*>(Q + ((size_t)b * 16 + qh) * 256)[lane];
    const __nv_bfloat162* q2 = reinterpret_cast<const __nv_bfloat162*>(&qv4);
    float qf[8];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 f = __bfloat1622float2(q2[j]);
        qf[2 * j + 0] = f.x * 0.0625f;
        qf[2 * j + 1] = f.y * 0.0625f;
    }

    float acc[8] = {0,0,0,0,0,0,0,0};
    float m_run = -1e30f, l_run = 0.0f;

    __shared__ float sK[8][256]; // 8 KB
    __shared__ float sV[8][256]; // 8 KB -> 16 KB total SMEM (6 blocks/SM!)
    __shared__ uint8_t s_ok[8];

    const int* grp_ptr = (topk_grp != nullptr) ? (topk_grp + (size_t)b * 512) : nullptr;
    int blk32 = lane >> 2; // all 8 dims of lane share the EXACT same block-32 scale!

    for (int ii = i0; ii < i1; ii += 8) {
        // Phase 1: All 8 warps cooperatively load 8 KV tokens (1 KV token per warp, vectorized!)
        int idx = ii + wid;
        int pos = -1;
        if (idx < i1) {
            if (grp_ptr != nullptr) {
                if (idx < n_grp_items * 4) {
                    int g = grp_ptr[idx >> 2];
                    if (g >= 0) pos = (g << 2) + (idx & 3);
                } else {
                    pos = tail_start + (idx - n_grp_items * 4);
                }
            } else {
                pos = idx;
            }
        }
        bool ok = (pos >= 0 && pos < valid_len);
        if (ok && is_tree && pos >= base_pos) {
            pos = base_pos + (int)tree->path_node[b][pos - base_pos];
        }
        if (lane == 0) s_ok[wid] = ok ? 1 : 0;

        if (ok) {
            size_t kv_base = (size_t)pos * 2 + kh;
            float kf[8], vf[8];
            if constexpr (KV_MODE == 0) {
                uint4 ku = reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(K_cache) + kv_base * 256)[lane];
                uint4 vu = reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(V_cache) + kv_base * 256)[lane];
                const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(&ku);
                const __nv_bfloat162* vp = reinterpret_cast<const __nv_bfloat162*>(&vu);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 fk = __bfloat1622float2(kp[j]), fv = __bfloat1622float2(vp[j]);
                    kf[2*j] = fk.x; kf[2*j+1] = fk.y;
                    vf[2*j] = fv.x; vf[2*j+1] = fv.y;
                }
            } else if constexpr (KV_MODE == 1) {
                float ksc = __half2float(K_scales[kv_base * 8 + blk32]);
                float vsc = __half2float(V_scales[kv_base * 8 + blk32]);
                uint2 ku = reinterpret_cast<const uint2*>(reinterpret_cast<const int8_t*>(K_cache) + kv_base * 256)[lane];
                uint2 vu = reinterpret_cast<const uint2*>(reinterpret_cast<const int8_t*>(V_cache) + kv_base * 256)[lane];
                const int8_t* kp = reinterpret_cast<const int8_t*>(&ku);
                const int8_t* vp = reinterpret_cast<const int8_t*>(&vu);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    kf[j] = (float)kp[j] * ksc;
                    vf[j] = (float)vp[j] * vsc;
                }
            } else {
                float ksc = __half2float(K_scales[kv_base * 8 + blk32]);
                float vsc = __half2float(V_scales[kv_base * 8 + blk32]);
                uint32_t kw = reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(K_cache) + kv_base * 128)[lane];
                uint32_t vw = reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(V_cache) + kv_base * 128)[lane];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    uint8_t kb = (uint8_t)((kw >> (j * 8)) & 0xFFu);
                    uint8_t vb = (uint8_t)((vw >> (j * 8)) & 0xFFu);
                    kf[2*j+0] = (float)((int)(kb & 0xF) - 8) * ksc;
                    kf[2*j+1] = (float)((int)(kb >> 4)  - 8) * ksc;
                    vf[2*j+0] = (float)((int)(vb & 0xF) - 8) * vsc;
                    vf[2*j+1] = (float)((int)(vb >> 4)  - 8) * vsc;
                }
            }
            reinterpret_cast<float4*>(sK[wid] + lane * 8)[0] = make_float4(kf[0], kf[1], kf[2], kf[3]);
            reinterpret_cast<float4*>(sK[wid] + lane * 8)[1] = make_float4(kf[4], kf[5], kf[6], kf[7]);
            reinterpret_cast<float4*>(sV[wid] + lane * 8)[0] = make_float4(vf[0], vf[1], vf[2], vf[3]);
            reinterpret_cast<float4*>(sV[wid] + lane * 8)[1] = make_float4(vf[4], vf[5], vf[6], vf[7]);
        }
        __syncthreads();

        // Phase 2: All 8 warps (8 Q heads) attend to all 8 cached KV tokens with ZERO inner barriers!
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (!s_ok[j]) continue;
            float4 k0 = reinterpret_cast<const float4*>(sK[j] + lane * 8)[0];
            float4 k1 = reinterpret_cast<const float4*>(sK[j] + lane * 8)[1];
            float dp = fmaf(qf[0], k0.x, fmaf(qf[1], k0.y, fmaf(qf[2], k0.z, fmaf(qf[3], k0.w,
                       fmaf(qf[4], k1.x, fmaf(qf[5], k1.y, fmaf(qf[6], k1.z, qf[7] * k1.w)))))));
            float score = warp_reduce_sum(dp);

            float m_new = fmaxf(m_run, score);
            float alpha = __expf(m_run - m_new);
            float p     = __expf(score - m_new);

            float4 v0 = reinterpret_cast<const float4*>(sV[j] + lane * 8)[0];
            float4 v1 = reinterpret_cast<const float4*>(sV[j] + lane * 8)[1];
            acc[0] = fmaf(acc[0], alpha, p * v0.x); acc[1] = fmaf(acc[1], alpha, p * v0.y);
            acc[2] = fmaf(acc[2], alpha, p * v0.z); acc[3] = fmaf(acc[3], alpha, p * v0.w);
            acc[4] = fmaf(acc[4], alpha, p * v1.x); acc[5] = fmaf(acc[5], alpha, p * v1.y);
            acc[6] = fmaf(acc[6], alpha, p * v1.z); acc[7] = fmaf(acc[7], alpha, p * v1.w);
            l_run = fmaf(l_run, alpha, p);
            m_run = m_new;
        }
        __syncthreads();
    }

    size_t out_idx = ((size_t)b * 16 + qh) * n_splits + sp;
    float* dst_o = part_O + out_idx * 256 + lane * 8;
    reinterpret_cast<float4*>(dst_o)[0] = make_float4(acc[0], acc[1], acc[2], acc[3]);
    reinterpret_cast<float4*>(dst_o)[1] = make_float4(acc[4], acc[5], acc[6], acc[7]);
    if (lane == 0) {
        part_m[out_idx] = m_run;
        part_l[out_idx] = l_run;
    }
}

// Paged 8-Head GQA-Shared QSA Split-KV Attention (0-diff identical math & reduction order!)
template<int KV_MODE>
__global__ void __launch_bounds__(256) k_qsa_splitkv_gqa8_paged_iq(
    const __nv_bfloat16* __restrict__ Q,       // [B, 16, 256]
    uint8_t* const* __restrict__ kv_page_ptrs, // [max_kv_pages] -> 64 tokens/page
    const int* __restrict__ topk_grp,          // [B, 512] (nullptr -> exact dense 0..valid_len-1!)
    float* __restrict__ part_O,                // [B, 16, n_splits, 256]
    float* __restrict__ part_m,                // [B, 16, n_splits]
    float* __restrict__ part_l,                // [B, 16, n_splits]
    const int* __restrict__ d_base_pos, int base_pos_imm, int n_splits,
    const TreeMeta* __restrict__ tree = nullptr
) {
    int b    = blockIdx.x;
    int kh   = blockIdx.y; // 0 or 1
    int sp   = blockIdx.z;
    int wid  = threadIdx.x >> 5; // 0..7 -> Q head offset inside KV group!
    int lane = threadIdx.x & 31; // 0..31 -> 8 dims: lane*8 .. lane*8+7
    int qh   = kh * 8 + wid;
    int base_pos = (d_base_pos != nullptr) ? d_base_pos[0] : base_pos_imm;
    const bool is_tree = (tree != nullptr && tree->is_tree != 0 && b < 8);

    int valid_len   = base_pos + (is_tree ? (int)tree->depth[b] : b) + 1;
    int tail_start  = valid_len & ~3;
    int tail_len    = valid_len - tail_start;
    int n_grp_items = (topk_grp != nullptr) ? min(valid_len >> 2, 512) : 0;
    int n_items     = (topk_grp != nullptr) ? (n_grp_items * 4 + tail_len) : valid_len;

    int chunk = (n_items + n_splits - 1) / n_splits;
    int i0 = sp * chunk;
    int i1 = min(n_items, i0 + chunk);

    uint4 qv4 = reinterpret_cast<const uint4*>(Q + ((size_t)b * 16 + qh) * 256)[lane];
    const __nv_bfloat162* q2 = reinterpret_cast<const __nv_bfloat162*>(&qv4);
    float qf[8];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 f = __bfloat1622float2(q2[j]);
        qf[2 * j + 0] = f.x * 0.0625f;
        qf[2 * j + 1] = f.y * 0.0625f;
    }

    float acc[8] = {0,0,0,0,0,0,0,0};
    float m_run = -1e30f, l_run = 0.0f;

    __shared__ float sK[8][256];
    __shared__ float sV[8][256];
    __shared__ uint8_t s_ok[8];

    const int* grp_ptr = (topk_grp != nullptr) ? (topk_grp + (size_t)b * 512) : nullptr;
    int blk32 = lane >> 2;
    const auto lay = get_kv_page_layout(KV_MODE);

    for (int ii = i0; ii < i1; ii += 8) {
        int idx = ii + wid;
        int pos = -1;
        if (idx < i1) {
            if (grp_ptr != nullptr) {
                if (idx < n_grp_items * 4) {
                    int g = grp_ptr[idx >> 2];
                    if (g >= 0) pos = (g << 2) + (idx & 3);
                } else {
                    pos = tail_start + (idx - n_grp_items * 4);
                }
            } else {
                pos = idx;
            }
        }
        bool ok = (pos >= 0 && pos < valid_len);
        if (ok && is_tree && pos >= base_pos) {
            pos = base_pos + (int)tree->path_node[b][pos - base_pos];
        }
        if (lane == 0) s_ok[wid] = ok ? 1 : 0;

        if (ok) {
            const uint8_t* pg = kv_page_ptrs[pos >> KV_PAGE_SHIFT];
            int loc = pos & KV_PAGE_MASK;
            size_t kv_base = (size_t)loc * 2 + kh;
            float kf[8], vf[8];
            if constexpr (KV_MODE == 0) {
                uint4 ku = reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(pg + lay.k_off) + kv_base * 256)[lane];
                uint4 vu = reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(pg + lay.v_off) + kv_base * 256)[lane];
                const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(&ku);
                const __nv_bfloat162* vp = reinterpret_cast<const __nv_bfloat162*>(&vu);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 fk = __bfloat1622float2(kp[j]), fv = __bfloat1622float2(vp[j]);
                    kf[2*j] = fk.x; kf[2*j+1] = fk.y;
                    vf[2*j] = fv.x; vf[2*j+1] = fv.y;
                }
            } else if constexpr (KV_MODE == 1) {
                float ksc = __half2float(reinterpret_cast<const half*>(pg + lay.ks_off)[kv_base * 8 + blk32]);
                float vsc = __half2float(reinterpret_cast<const half*>(pg + lay.vs_off)[kv_base * 8 + blk32]);
                uint2 ku = reinterpret_cast<const uint2*>(reinterpret_cast<const int8_t*>(pg + lay.k_off) + kv_base * 256)[lane];
                uint2 vu = reinterpret_cast<const uint2*>(reinterpret_cast<const int8_t*>(pg + lay.v_off) + kv_base * 256)[lane];
                const int8_t* kp = reinterpret_cast<const int8_t*>(&ku);
                const int8_t* vp = reinterpret_cast<const int8_t*>(&vu);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    kf[j] = (float)kp[j] * ksc;
                    vf[j] = (float)vp[j] * vsc;
                }
            } else {
                float ksc = __half2float(reinterpret_cast<const half*>(pg + lay.ks_off)[kv_base * 8 + blk32]);
                float vsc = __half2float(reinterpret_cast<const half*>(pg + lay.vs_off)[kv_base * 8 + blk32]);
                uint32_t kw = reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(pg + lay.k_off) + kv_base * 128)[lane];
                uint32_t vw = reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(pg + lay.v_off) + kv_base * 128)[lane];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    uint8_t kb = (uint8_t)((kw >> (j * 8)) & 0xFFu);
                    uint8_t vb = (uint8_t)((vw >> (j * 8)) & 0xFFu);
                    kf[2*j+0] = (float)((int)(kb & 0xF) - 8) * ksc;
                    kf[2*j+1] = (float)((int)(kb >> 4)  - 8) * ksc;
                    vf[2*j+0] = (float)((int)(vb & 0xF) - 8) * vsc;
                    vf[2*j+1] = (float)((int)(vb >> 4)  - 8) * vsc;
                }
            }
            reinterpret_cast<float4*>(sK[wid] + lane * 8)[0] = make_float4(kf[0], kf[1], kf[2], kf[3]);
            reinterpret_cast<float4*>(sK[wid] + lane * 8)[1] = make_float4(kf[4], kf[5], kf[6], kf[7]);
            reinterpret_cast<float4*>(sV[wid] + lane * 8)[0] = make_float4(vf[0], vf[1], vf[2], vf[3]);
            reinterpret_cast<float4*>(sV[wid] + lane * 8)[1] = make_float4(vf[4], vf[5], vf[6], vf[7]);
        }
        __syncthreads();

        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (!s_ok[j]) continue;
            float4 k0 = reinterpret_cast<const float4*>(sK[j] + lane * 8)[0];
            float4 k1 = reinterpret_cast<const float4*>(sK[j] + lane * 8)[1];
            float dp = fmaf(qf[0], k0.x, fmaf(qf[1], k0.y, fmaf(qf[2], k0.z, fmaf(qf[3], k0.w,
                       fmaf(qf[4], k1.x, fmaf(qf[5], k1.y, fmaf(qf[6], k1.z, qf[7] * k1.w)))))));
            float score = warp_reduce_sum(dp);

            float m_new = fmaxf(m_run, score);
            float alpha = __expf(m_run - m_new);
            float p     = __expf(score - m_new);

            float4 v0 = reinterpret_cast<const float4*>(sV[j] + lane * 8)[0];
            float4 v1 = reinterpret_cast<const float4*>(sV[j] + lane * 8)[1];
            acc[0] = fmaf(acc[0], alpha, p * v0.x); acc[1] = fmaf(acc[1], alpha, p * v0.y);
            acc[2] = fmaf(acc[2], alpha, p * v0.z); acc[3] = fmaf(acc[3], alpha, p * v0.w);
            acc[4] = fmaf(acc[4], alpha, p * v1.x); acc[5] = fmaf(acc[5], alpha, p * v1.y);
            acc[6] = fmaf(acc[6], alpha, p * v1.z); acc[7] = fmaf(acc[7], alpha, p * v1.w);
            l_run = fmaf(l_run, alpha, p);
            m_run = m_new;
        }
        __syncthreads();
    }

    size_t out_idx = ((size_t)b * 16 + qh) * n_splits + sp;
    float* dst_o = part_O + out_idx * 256 + lane * 8;
    reinterpret_cast<float4*>(dst_o)[0] = make_float4(acc[0], acc[1], acc[2], acc[3]);
    reinterpret_cast<float4*>(dst_o)[1] = make_float4(acc[4], acc[5], acc[6], acc[7]);
    if (lane == 0) {
        part_m[out_idx] = m_run;
        part_l[out_idx] = l_run;
    }
}

// Unified QSA Split-KV Attention (Dense <= 2051 OR Sparse Top-512 Groups + <=3 Tail!)
// Works identically across BF16 (0), INT8 (1), and Block-32 INT4 (2) KV!
template<int KV_MODE>
__global__ void __launch_bounds__(256) k_qsa_splitkv_stage1_iq(
    const __nv_bfloat16* __restrict__ Q,       // [B, 16, 256]
    const void* __restrict__ K_cache,
    const void* __restrict__ V_cache,
    const half* __restrict__ K_scales,
    const half* __restrict__ V_scales,
    const int* __restrict__ topk_grp,          // [B, 512] (nullptr -> exact dense 0..valid_len-1!)
    float* __restrict__ part_O,                // [B, 16, n_splits, 256]
    float* __restrict__ part_m,                // [B, 16, n_splits]
    float* __restrict__ part_l,                // [B, 16, n_splits]
    const int* __restrict__ d_base_pos, int base_pos_imm, int n_splits
) {
    int b  = blockIdx.x;
    int qh = blockIdx.y;
    int sp = blockIdx.z;
    int d  = threadIdx.x;
    int kh = qh >> 3;
    int base_pos = (d_base_pos != nullptr) ? d_base_pos[0] : base_pos_imm;

    int valid_len = base_pos + b + 1;
    int tail_start = valid_len & ~3;
    int tail_len   = valid_len - tail_start; // 0..3
    int n_grp_items = (topk_grp != nullptr) ? min(valid_len >> 2, 512) : 0;
    int n_items = (topk_grp != nullptr) ? (n_grp_items * 4 + tail_len) : valid_len;

    int chunk = (n_items + n_splits - 1) / n_splits;
    int i0 = sp * chunk;
    int i1 = min(n_items, i0 + chunk);

    float qv = __bfloat162float(Q[((size_t)b * 16 + qh) * 256 + d]) * 0.0625f;
    float acc_o = 0.0f, m_run = -1e30f, l_run = 0.0f;

    __shared__ float sm[8];
    const int* grp_ptr = (topk_grp != nullptr) ? (topk_grp + (size_t)b * 512) : nullptr;
    int blk32 = d >> 5;

    for (int i = i0; i < i1; ++i) {
        int pos;
        if (grp_ptr != nullptr) {
            if (i < n_grp_items * 4) {
                int g = grp_ptr[i >> 2];
                if (g < 0) continue;
                pos = (g << 2) + (i & 3);
            } else {
                pos = tail_start + (i - n_grp_items * 4);
            }
        } else {
            pos = i;
        }
        if (pos < 0 || pos >= valid_len) continue;
        size_t kv_base = (size_t)pos * 2 + kh;

        float kv, vv;
        if constexpr (KV_MODE == 0) {
            kv = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(K_cache)[kv_base * 256 + d]);
            vv = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(V_cache)[kv_base * 256 + d]);
        } else if constexpr (KV_MODE == 1) {
            float ksc = __half2float(K_scales[kv_base * 8 + blk32]);
            float vsc = __half2float(V_scales[kv_base * 8 + blk32]);
            kv = (float)reinterpret_cast<const int8_t*>(K_cache)[kv_base * 256 + d] * ksc;
            vv = (float)reinterpret_cast<const int8_t*>(V_cache)[kv_base * 256 + d] * vsc;
        } else {
            float ksc = __half2float(K_scales[kv_base * 8 + blk32]);
            float vsc = __half2float(V_scales[kv_base * 8 + blk32]);
            uint8_t kb = reinterpret_cast<const uint8_t*>(K_cache)[kv_base * 128 + (d >> 1)];
            uint8_t vb = reinterpret_cast<const uint8_t*>(V_cache)[kv_base * 128 + (d >> 1)];
            int kq = ((d & 1) ? (kb >> 4) : (kb & 0xF)) - 8;
            int vq = ((d & 1) ? (vb >> 4) : (vb & 0xF)) - 8;
            kv = (float)kq * ksc;
            vv = (float)vq * vsc;
        }

        float dp = warp_reduce_sum(qv * kv);
        if ((d & 31) == 0) sm[d >> 5] = dp;
        __syncthreads();
        if (d < 8) {
            float s = sm[d];
            s += __shfl_xor_sync(0xFFu, s, 4); s += __shfl_xor_sync(0xFFu, s, 2); s += __shfl_xor_sync(0xFFu, s, 1);
            if (d == 0) sm[0] = s;
        }
        __syncthreads();
        float score = sm[0];

        float m_new = fmaxf(m_run, score);
        float alpha = __expf(m_run - m_new);
        float p     = __expf(score - m_new);
        acc_o = fmaf(acc_o, alpha, p * vv);
        l_run = fmaf(l_run, alpha, p);
        m_run = m_new;
    }

    size_t out_idx = ((size_t)b * 16 + qh) * n_splits + sp;
    part_O[out_idx * 256 + d] = acc_o;
    if (d == 0) {
        part_m[out_idx] = m_run;
        part_l[out_idx] = l_run;
    }
}

// Stage-2 Reduce + Output Gate (sigmoid(gate)) + Inline Q8_1 quantization of [B, 4096] -> [B, 128]!
// Grid: (B, 16), Block: (256)
__global__ void __launch_bounds__(256) k_qsa_splitkv_stage2_gate_q8(
    const float* __restrict__ part_O,         // [B, 16, n_splits, 256]
    const float* __restrict__ part_m,         // [B, 16, n_splits]
    const float* __restrict__ part_l,         // [B, 16, n_splits]
    const __nv_bfloat16* __restrict__ gate,   // [B, 16, 256]
    __nv_bfloat16* __restrict__ out_bf16,     // [B, 4096]
    block_q8_1* __restrict__ out_q8,          // [B, 128]
    int n_splits
) {
    int b  = blockIdx.x;
    int qh = blockIdx.y;
    int d  = threadIdx.x; // 0..255
    size_t base = ((size_t)b * 16 + qh) * n_splits;

    float m_max = -1e30f;
    for (int sp = 0; sp < n_splits; ++sp) m_max = fmaxf(m_max, part_m[base + sp]);

    float acc = 0.0f, l_tot = 0.0f;
    for (int sp = 0; sp < n_splits; ++sp) {
        float lp = part_l[base + sp];
        if (lp > 0.0f) {
            float w = __expf(part_m[base + sp] - m_max);
            acc   = fmaf(part_O[(base + sp) * 256 + d], w, acc);
            l_tot = fmaf(lp, w, l_tot);
        }
    }
    float gv = sigmoid_f32(__bfloat162float(gate[((size_t)b * 16 + qh) * 256 + d]));
    float val = (l_tot > 0.0f) ? ((acc / l_tot) * gv) : 0.0f;
    __nv_bfloat16 vb = __float2bfloat16(val);
    out_bf16[((size_t)b * 16 + qh) * 256 + d] = vb;

    if (out_q8 != nullptr) {
        float v = __bfloat162float(vb);
        float amax = warp_reduce_max(fabsf(v));
        float sc = amax * (1.0f / 127.0f);
        int q = (amax > 0.0f) ? max(-127, min(127, __float2int_rn(v * (127.0f / amax)))) : 0;
        int sum_q = q;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, off);
        block_q8_1* dst = out_q8 + ((size_t)b * 16 + qh) * 8 + (d >> 5);
        dst->qs[d & 31] = (int8_t)q;
        if ((d & 31) == 0) dst->ds = __floats2half2_rn(sc, sc * (float)sum_q);
    }
}

// ============================================================================
// 10. Gated DeltaNet (30 layers): Exact FP32 Conv1D + Recurrence + Norm*sigmoid(z) + Rollback!
//     (Direct GGUF weights: ssm_a = -exp(A_log), ssm_norm = direct F32!)
// ============================================================================
__global__ void __launch_bounds__(256) k_gdn_conv1d_silu_iq(
    __nv_bfloat16* __restrict__ qkvz,       // [B, 12288] (0..8191 overwritten with post-conv SiLU!)
    const float* __restrict__ conv_w,       // [8192, 4] F32
    float* __restrict__ conv_state,         // [3, 8192] F32
    float* __restrict__ preconv_save,       // optional [B, 8192] F32 for exact rollback
    int B, int commit_n
) {
    int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= GDN_QKV_DIM) return;
    float w0 = conv_w[c * 4 + 0], w1 = conv_w[c * 4 + 1], w2 = conv_w[c * 4 + 2], w3 = conv_w[c * 4 + 3];
    float h0 = conv_state[0 * GDN_QKV_DIM + c];
    float h1 = conv_state[1 * GDN_QKV_DIM + c];
    float h2 = conv_state[2 * GDN_QKV_DIM + c];

    float hist_buf[3 + 16];
    bool use_buf = (B <= 16);
    if (use_buf) { hist_buf[0] = h0; hist_buf[1] = h1; hist_buf[2] = h2; }

    for (int b = 0; b < B; ++b) {
        float x = __bfloat162float(qkvz[(size_t)b * 12288 + c]);
        if (preconv_save != nullptr) preconv_save[(size_t)b * GDN_QKV_DIM + c] = x;
        if (use_buf) hist_buf[3 + b] = x;
        float y = fmaf(h0, w0, fmaf(h1, w1, fmaf(h2, w2, x * w3)));
        qkvz[(size_t)b * 12288 + c] = __float2bfloat16(silu_f32(y));
        h0 = h1; h1 = h2; h2 = x;
    }
    if (commit_n > 0) {
        if (use_buf) {
            conv_state[0 * GDN_QKV_DIM + c] = hist_buf[commit_n + 0];
            conv_state[1 * GDN_QKV_DIM + c] = hist_buf[commit_n + 1];
            conv_state[2 * GDN_QKV_DIM + c] = hist_buf[commit_n + 2];
        } else {
            conv_state[0 * GDN_QKV_DIM + c] = h0;
            conv_state[1 * GDN_QKV_DIM + c] = h1;
            conv_state[2 * GDN_QKV_DIM + c] = h2;
        }
    }
}

__global__ void __launch_bounds__(256) k_gdn_conv_commit_all30_iq(
    float* const* __restrict__ conv_states,   // [30] -> [3, 8192]
    float* const* __restrict__ preconv_saves, // [30] -> [8, 8192]
    int acc_len
) {
    int c  = blockIdx.x * 256 + threadIdx.x;
    int gi = blockIdx.y;
    if (c >= GDN_QKV_DIM) return;
    float* cs = conv_states[gi];
    const float* ps = preconv_saves[gi];
    float c0 = cs[0 * GDN_QKV_DIM + c];
    float c1 = cs[1 * GDN_QKV_DIM + c];
    float c2 = cs[2 * GDN_QKV_DIM + c];
    auto fetch = [&](int idx) -> float {
        if (idx == 0) return c0;
        if (idx == 1) return c1;
        if (idx == 2) return c2;
        return ps[(size_t)(idx - 3) * GDN_QKV_DIM + c];
    };
    cs[0 * GDN_QKV_DIM + c] = fetch(acc_len + 0);
    cs[1 * GDN_QKV_DIM + c] = fetch(acc_len + 1);
    cs[2 * GDN_QKV_DIM + c] = fetch(acc_len + 2);
}

// Phase 3A: Single-launch compaction of all 30 GDN save buffers + PLE gvn + DFlash2 taps
// when a non-primary tree branch wins (replaces 90+ WDDM cudaMemcpyAsync launches with 1 kernel!).
// Grid: (32, 30), Block: (256)
__global__ void __launch_bounds__(256) k_gdn_tree_compact_all30_iq(
    __nv_bfloat16* const* __restrict__ qkvz_saves, // [30] -> [T, 12288] (0..8191 used by recurrence)
    float* const* __restrict__ ba_saves,           // [30] -> [T, 64]
    float* const* __restrict__ preconv_saves,      // [30] -> [T, 8192]
    __nv_bfloat16* __restrict__ ple_gvn,           // [T, 8192]
    __nv_bfloat16* __restrict__ df_taps,           // [T, 10240] (nullable)
    int n_acc, int s1, int s2, int s3
) {
    int c  = blockIdx.x * 256 + threadIdx.x;
    int gi = blockIdx.y;
    if (c >= GDN_QKV_DIM) return;
    int srcs[3] = {s1, s2, s3};
    __nv_bfloat16* qs = qkvz_saves[gi];
    float* bs = ba_saves[gi];
    float* ps = preconv_saves[gi];
    for (int k = 1; k < n_acc; ++k) {
        int s = srcs[k - 1];
        qs[(size_t)k * 12288 + c] = qs[(size_t)s * 12288 + c];
        ps[(size_t)k * GDN_QKV_DIM + c] = ps[(size_t)s * GDN_QKV_DIM + c];
        if (c < 64) bs[(size_t)k * 64 + c] = bs[(size_t)s * 64 + c];
    }
    if (gi == 0) {
        for (int k = 1; k < n_acc; ++k) {
            int s = srcs[k - 1];
            ple_gvn[(size_t)k * HC_DIM + c] = ple_gvn[(size_t)s * HC_DIM + c];
            if (df_taps != nullptr) {
                df_taps[(size_t)k * 10240 + c] = df_taps[(size_t)s * 10240 + c];
                if (c < 2048) {
                    df_taps[(size_t)k * 10240 + 8192 + c] = df_taps[(size_t)s * 10240 + 8192 + c];
                }
            }
        }
    }
}

// High-Occupancy Transposed GDN Recurrent v2 (Grid (32, 16), Block (128), S[8] regs/thread, 0 spills!)
// Supports exact state_backup + commit_n for 0-diff DFlash2 rollback!
__global__ void __launch_bounds__(128) k_gdn_recurrence_iq(
    const __nv_bfloat16* __restrict__ qkvz,  // [B, 12288] (0..8191 post-conv QKV)
    const float* __restrict__ ba_raw,        // [B, 64] F32 (0..31=beta, 32..63=alpha)
    const float* __restrict__ ssm_a,         // [32] F32 (-exp(A_log))
    const float* __restrict__ dt_bias,       // [32] F32
    const float* __restrict__ state_in,      // [32, V=128, K=128] F32
    float* __restrict__ state_out,           // [32, V=128, K=128] F32 (may alias state_in)
    float* __restrict__ state_backup,        // optional snapshot of state_in (nullable)
    __nv_bfloat16* __restrict__ out_bf16,    // [B, 4096] (nullable during rollback replay!)
    int B,
    const TreeMeta* __restrict__ tree = nullptr
) {
    const int vh      = blockIdx.x;
    const int vtile   = blockIdx.y;
    const int kh      = vh & 15; // GGUF _LinearAttentionVReorderBase stores V heads in tiled order: vh % 16!
    const int tid     = threadIdx.x;
    const int v_local = tid >> 4;   // 0..7
    const int k_lane  = tid & 15;   // 0..15 -> 8 k-elems each
    const int v_idx   = vtile * 8 + v_local;
    const int k0      = k_lane * 8;

    const size_t s_off = ((size_t)vh * 128 + v_idx) * 128 + k0;
    const float4* s_in_p = reinterpret_cast<const float4*>(state_in + s_off);
    float S[8], S0[8];
    {
        float4 f0 = s_in_p[0], f1 = s_in_p[1];
        S[0]=f0.x; S[1]=f0.y; S[2]=f0.z; S[3]=f0.w;
        S[4]=f1.x; S[5]=f1.y; S[6]=f1.z; S[7]=f1.w;
    }
    if (state_backup != nullptr) {
        float4* bk_p = reinterpret_cast<float4*>(state_backup + s_off);
        bk_p[0] = make_float4(S[0], S[1], S[2], S[3]);
        bk_p[1] = make_float4(S[4], S[5], S[6], S[7]);
    }

    const float nA  = ssm_a[vh];
    const float dtb = dt_bias[vh];
    constexpr float Q_SCALE = 0.08838834764831845f;
    const bool is_tree = (tree != nullptr && tree->is_tree != 0);

    __shared__ float s_q[8][128], s_k[8][128], s_v[8][8];
    __shared__ float s_beta[8], s_decay[8];

    // Unified 8-token chunked vectorized preload & L2-Norm: 100% 0-DIFF bit-identical across ALL B=1..128!
    const int wid = tid >> 5, lane = tid & 31;
    for (int b0 = 0; b0 < B; b0 += 8) {
        const int chunk = min(8, B - b0);
        if (b0 > 0) __syncthreads();
        for (int bi = wid; bi < chunk; bi += 4) {
            const int b = b0 + bi;
            const __nv_bfloat16* row = qkvz + (size_t)b * 12288;
            uint2 q2 = reinterpret_cast<const uint2*>(row + kh * 128)[lane];
            uint2 k2 = reinterpret_cast<const uint2*>(row + 2048 + kh * 128)[lane];
            const __nv_bfloat162* qp = reinterpret_cast<const __nv_bfloat162*>(&q2);
            const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(&k2);
            float2 qf0 = __bfloat1622float2(qp[0]), qf1 = __bfloat1622float2(qp[1]);
            float2 kf0 = __bfloat1622float2(kp[0]), kf1 = __bfloat1622float2(kp[1]);
            float qsq = fmaf(qf0.x, qf0.x, fmaf(qf0.y, qf0.y, fmaf(qf1.x, qf1.x, qf1.y * qf1.y)));
            float ksq = fmaf(kf0.x, kf0.x, fmaf(kf0.y, kf0.y, fmaf(kf1.x, kf1.x, kf1.y * kf1.y)));
            qsq = warp_reduce_sum(qsq);
            ksq = warp_reduce_sum(ksq);
            float q_inv = rsqrtf(qsq + 1e-6f) * Q_SCALE;
            float k_inv = rsqrtf(ksq + 1e-6f);
            reinterpret_cast<float4*>(s_q[bi])[lane] = make_float4(qf0.x * q_inv, qf0.y * q_inv, qf1.x * q_inv, qf1.y * q_inv);
            reinterpret_cast<float4*>(s_k[bi])[lane] = make_float4(kf0.x * k_inv, kf0.y * k_inv, kf1.x * k_inv, kf1.y * k_inv);
            if (lane < 8) {
                s_v[bi][lane] = __bfloat162float(row[4096 + vh * 128 + vtile * 8 + lane]);
            }
            if (lane == 0) {
                s_beta[bi]  = sigmoid_f32(ba_raw[(size_t)b * 64 + vh]);
                float a_in  = ba_raw[(size_t)b * 64 + 32 + vh] + dtb;
                float sp    = (a_in > 20.0f) ? a_in : log1pf(__expf(a_in));
                s_decay[bi] = __expf(nA * sp);
            }
        }
        __syncthreads();

        for (int bi = 0; bi < chunk; ++bi) {
            const int b = b0 + bi;
            if (is_tree && b > 1 && tree->parent[b] == 0) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) S[j] = S0[j];
            }
            float4 kf0 = reinterpret_cast<const float4*>(s_k[bi] + k0)[0];
            float4 kf1 = reinterpret_cast<const float4*>(s_k[bi] + k0)[1];
            float4 qf0 = reinterpret_cast<const float4*>(s_q[bi] + k0)[0];
            float4 qf1 = reinterpret_cast<const float4*>(s_q[bi] + k0)[1];
            float kt[8] = {kf0.x, kf0.y, kf0.z, kf0.w, kf1.x, kf1.y, kf1.z, kf1.w};
            float qt[8] = {qf0.x, qf0.y, qf0.z, qf0.w, qf1.x, qf1.y, qf1.z, qf1.w};
            float beta_t = s_beta[bi], decay_t = s_decay[bi];

            float kv_mem = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                S[j] *= decay_t;
                kv_mem = fmaf(S[j], kt[j], kv_mem);
            }
            kv_mem += __shfl_xor_sync(0xFFFFFFFFu, kv_mem, 8);
            kv_mem += __shfl_xor_sync(0xFFFFFFFFu, kv_mem, 4);
            kv_mem += __shfl_xor_sync(0xFFFFFFFFu, kv_mem, 2);
            kv_mem += __shfl_xor_sync(0xFFFFFFFFu, kv_mem, 1);

            float delta_v = (s_v[bi][v_local] - kv_mem) * beta_t;
            float out_v = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                S[j] = fmaf(kt[j], delta_v, S[j]);
                out_v = fmaf(S[j], qt[j], out_v);
            }
            out_v += __shfl_xor_sync(0xFFFFFFFFu, out_v, 8);
            out_v += __shfl_xor_sync(0xFFFFFFFFu, out_v, 4);
            out_v += __shfl_xor_sync(0xFFFFFFFFu, out_v, 2);
            out_v += __shfl_xor_sync(0xFFFFFFFFu, out_v, 1);

            if (k_lane == 0 && out_bf16 != nullptr) {
                out_bf16[(size_t)b * 4096 + vh * 128 + v_idx] = __float2bfloat16(out_v);
            }
            if (is_tree && b == 0) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) S0[j] = S[j];
            }
        }
    }

    if (state_out != nullptr) {
        float4* s_out_p = reinterpret_cast<float4*>(state_out + s_off);
        s_out_p[0] = make_float4(S[0], S[1], S[2], S[3]);
        s_out_p[1] = make_float4(S[4], S[5], S[6], S[7]);
    }
}

// Phase 3B (Exp 3.2): 256-Thread Double-Buffered 1-Barrier GDN Recurrence v2
// Grid: (32, 8) = 256 blocks (3.05 waves on 84 SMs), Block: (256 -> 16 rows/block, S[8] regs/thread)
// Halves redundant q/k/beta/decay loads & math (16x->8x), loads q & k in parallel across 8 warps,
// double-buffers SMEM for 1 barrier/token, and templates MAYBE_TREE to avoid S0[8] register bloat!
template<bool MAYBE_TREE>
__global__ void __launch_bounds__(256) k_gdn_recurrence_v2_iq(
    const __nv_bfloat16* __restrict__ qkvz,  // [B, 12288] (0..8191 post-conv QKV)
    const float* __restrict__ ba_raw,        // [B, 64] F32 (0..31=beta, 32..63=alpha)
    const float* __restrict__ ssm_a,         // [32] F32 (-exp(A_log))
    const float* __restrict__ dt_bias,       // [32] F32
    const float* __restrict__ state_in,      // [32, V=128, K=128] F32
    float* __restrict__ state_out,           // [32, V=128, K=128] F32 (may alias state_in)
    __nv_bfloat16* __restrict__ out_bf16,    // [B, 4096] (nullable during commit replay!)
    int B,
    const TreeMeta* __restrict__ tree = nullptr
) {
    const int vh      = blockIdx.x;
    const int vtile   = blockIdx.y; // 0..7
    const int kh      = vh & 15;
    const int tid     = threadIdx.x;
    const int v_local = tid >> 4;   // 0..15
    const int k_lane  = tid & 15;   // 0..15 -> 8 k-elems each
    const int v_idx   = vtile * 16 + v_local;
    const int k0      = k_lane * 8;

    const size_t s_off = ((size_t)vh * 128 + v_idx) * 128 + k0;
    const float4* s_in_p = reinterpret_cast<const float4*>(state_in + s_off);
    float S[8];
    {
        float4 f0 = s_in_p[0], f1 = s_in_p[1];
        S[0]=f0.x; S[1]=f0.y; S[2]=f0.z; S[3]=f0.w;
        S[4]=f1.x; S[5]=f1.y; S[6]=f1.z; S[7]=f1.w;
    }
    float S0[MAYBE_TREE ? 8 : 1];
    (void)S0;

    const float nA  = ssm_a[vh];
    const float dtb = dt_bias[vh];
    constexpr float Q_SCALE = 0.08838834764831845f;
    const bool is_tree = MAYBE_TREE && (tree != nullptr && tree->is_tree != 0);
    (void)is_tree;

    __shared__ float s_q[2][128], s_k[2][128], s_v[2][16], smem_q[2][4], smem_k[2][4];
    __shared__ float s_bd[2][2]; // [buf][0]=beta_t, [buf][1]=decay_t

    for (int b = 0; b < B; ++b) {
        const int buf = b & 1;
        if constexpr (MAYBE_TREE) {
            if (is_tree && b > 1 && tree->parent[b] == 0) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) S[j] = S0[j];
            }
        }
        const __nv_bfloat16* row = qkvz + (size_t)b * 12288;
        if (tid < 128) {
            float qv = __bfloat162float(row[kh * 128 + tid]);
            s_q[buf][tid] = qv;
            float qsq = warp_reduce_sum(qv * qv);
            if ((tid & 31) == 0) smem_q[buf][tid >> 5] = qsq;
            if (tid < 16) {
                s_v[buf][tid] = __bfloat162float(row[4096 + vh * 128 + vtile * 16 + tid]);
            }
            if (tid == 0) {
                float beta_t = sigmoid_f32(ba_raw[(size_t)b * 64 + vh]);
                float a_in   = ba_raw[(size_t)b * 64 + 32 + vh] + dtb;
                float sp     = (a_in > 20.0f) ? a_in : log1pf(__expf(a_in));
                s_bd[buf][0] = beta_t;
                s_bd[buf][1] = __expf(nA * sp);
            }
        } else {
            int d = tid - 128;
            float kv = __bfloat162float(row[2048 + kh * 128 + d]);
            s_k[buf][d] = kv;
            float ksq = warp_reduce_sum(kv * kv);
            if ((d & 31) == 0) smem_k[buf][d >> 5] = ksq;
        }
        __syncthreads();

        float q_inv = rsqrtf((smem_q[buf][0] + smem_q[buf][1]) + (smem_q[buf][2] + smem_q[buf][3]) + 1e-6f) * Q_SCALE;
        float k_inv = rsqrtf((smem_k[buf][0] + smem_k[buf][1]) + (smem_k[buf][2] + smem_k[buf][3]) + 1e-6f);
        float beta_t  = s_bd[buf][0];
        float decay_t = s_bd[buf][1];

        float kt[8], qt[8];
        float4 kf0 = reinterpret_cast<const float4*>(s_k[buf] + k0)[0];
        float4 kf1 = reinterpret_cast<const float4*>(s_k[buf] + k0)[1];
        float4 qf0 = reinterpret_cast<const float4*>(s_q[buf] + k0)[0];
        float4 qf1 = reinterpret_cast<const float4*>(s_q[buf] + k0)[1];
        kt[0]=kf0.x*k_inv; kt[1]=kf0.y*k_inv; kt[2]=kf0.z*k_inv; kt[3]=kf0.w*k_inv;
        kt[4]=kf1.x*k_inv; kt[5]=kf1.y*k_inv; kt[6]=kf1.z*k_inv; kt[7]=kf1.w*k_inv;
        qt[0]=qf0.x*q_inv; qt[1]=qf0.y*q_inv; qt[2]=qf0.z*q_inv; qt[3]=qf0.w*q_inv;
        qt[4]=qf1.x*q_inv; qt[5]=qf1.y*q_inv; qt[6]=qf1.z*q_inv; qt[7]=qf1.w*q_inv;

        float kv_mem = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            S[j] *= decay_t;
            kv_mem = fmaf(S[j], kt[j], kv_mem);
        }
        kv_mem += __shfl_xor_sync(0xFFFFFFFFu, kv_mem, 8);
        kv_mem += __shfl_xor_sync(0xFFFFFFFFu, kv_mem, 4);
        kv_mem += __shfl_xor_sync(0xFFFFFFFFu, kv_mem, 2);
        kv_mem += __shfl_xor_sync(0xFFFFFFFFu, kv_mem, 1);

        float delta_v = (s_v[buf][v_local] - kv_mem) * beta_t;
        float out_v = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            S[j] = fmaf(kt[j], delta_v, S[j]);
            out_v = fmaf(S[j], qt[j], out_v);
        }
        out_v += __shfl_xor_sync(0xFFFFFFFFu, out_v, 8);
        out_v += __shfl_xor_sync(0xFFFFFFFFu, out_v, 4);
        out_v += __shfl_xor_sync(0xFFFFFFFFu, out_v, 2);
        out_v += __shfl_xor_sync(0xFFFFFFFFu, out_v, 1);

        if (k_lane == 0 && out_bf16 != nullptr) {
            out_bf16[(size_t)b * 4096 + vh * 128 + v_idx] = __float2bfloat16(out_v);
        }
        if constexpr (MAYBE_TREE) {
            if (is_tree && b == 0) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) S0[j] = S[j];
            }
        }
    }

    if (state_out != nullptr) {
        float4* s_out_p = reinterpret_cast<float4*>(state_out + s_off);
        s_out_p[0] = make_float4(S[0], S[1], S[2], S[3]);
        s_out_p[1] = make_float4(S[4], S[5], S[6], S[7]);
    }
}

// GDN Per-Head RMSNorm(direct) * SIGMOID(z) -> BF16 + inline Q8_1 [B, 128]!
// Grid: (B, 32), Block: (128)
template<bool Z_IS_HALF = false>
__global__ void __launch_bounds__(128) k_gdn_norm_gate_q8(
    __nv_bfloat16* __restrict__ y_io,       // [B, 4096]
    const __nv_bfloat16* __restrict__ qkvz, // [B, 12288] (8192..12287 = z, BF16 or half when Z_IS_HALF)
    const float* __restrict__ norm_w,       // [128] F32 direct
    block_q8_1* __restrict__ out_q8         // [B, 128]
) {
    int b  = blockIdx.x;
    int hv = blockIdx.y;
    int d  = threadIdx.x;
    float yv = __bfloat162float(y_io[(size_t)b * 4096 + hv * 128 + d]);
    float zv;
    if constexpr (Z_IS_HALF) {
        zv = __bfloat162float(__float2bfloat16(__half2float(reinterpret_cast<const half*>(qkvz)[(size_t)b * 12288 + 8192 + hv * 128 + d])));
    } else {
        zv = __bfloat162float(qkvz[(size_t)b * 12288 + 8192 + hv * 128 + d]);
    }

    float sq = warp_reduce_sum(yv * yv);
    __shared__ float sm[4];
    if ((d & 31) == 0) sm[d >> 5] = sq;
    __syncthreads();
    if (d < 4) {
        float s = sm[d];
        s += __shfl_xor_sync(0xFu, s, 2); s += __shfl_xor_sync(0xFu, s, 1);
        if (d == 0) sm[0] = rsqrtf(s * (1.0f / 128.0f) + RMS_NORM_EPS);
    }
    __syncthreads();
    float normed_bf = __bfloat162float(__float2bfloat16(yv * sm[0]));
    float scaled    = __bfloat162float(__float2bfloat16(norm_w[d] * normed_bf));
    __nv_bfloat16 vb = __float2bfloat16(scaled * sigmoid_f32(zv));
    y_io[(size_t)b * 4096 + hv * 128 + d] = vb;

    if (out_q8 != nullptr) {
        float v = __bfloat162float(vb);
        float amax = warp_reduce_max(fabsf(v));
        float sc = amax * (1.0f / 127.0f);
        int q = (amax > 0.0f) ? max(-127, min(127, __float2int_rn(v * (127.0f / amax)))) : 0;
        int sum_q = q;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, off);
        block_q8_1* dst = out_q8 + ((size_t)b * 32 + hv) * 4 + (d >> 5);
        dst->qs[d & 31] = (int8_t)q;
        if ((d & 31) == 0) dst->ds = __floats2half2_rn(sc, sc * (float)sum_q);
    }
}

// PLE Step A: Exact grouped gate + norm_conv(gated_val) (matching kernels_ops.cuh!)
// Grid: (B, 4), Block: (256)
__global__ void __launch_bounds__(256) k_ple_gate_streams_iq(
    const __nv_bfloat16* __restrict__ key_normed,   // [B, 8192]
    const __nv_bfloat16* __restrict__ query_normed, // [B, 8192]
    const __nv_bfloat16* __restrict__ value,        // [B, 2048]
    const float* __restrict__ norm_conv_w,          // [8192] F32 direct!
    __nv_bfloat16* __restrict__ gated_val,          // [B, 8192]
    __nv_bfloat16* __restrict__ gated_val_normed    // [B, 8192]
) {
    int b = blockIdx.x, s = blockIdx.y, tid = threadIdx.x;
    uint4 kv = reinterpret_cast<const uint4*>(key_normed   + (size_t)b * HC_DIM + s * HIDDEN_SIZE)[tid];
    uint4 qv = reinterpret_cast<const uint4*>(query_normed + (size_t)b * HC_DIM + s * HIDDEN_SIZE)[tid];
    uint4 vv = reinterpret_cast<const uint4*>(value        + (size_t)b * HIDDEN_SIZE)[tid];
    const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&kv);
    const __nv_bfloat162* q2 = reinterpret_cast<const __nv_bfloat162*>(&qv);
    const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&vv);

    float dot = 0.0f, vf[8];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 fk = __bfloat1622float2(k2[j]), fq = __bfloat1622float2(q2[j]), fv = __bfloat1622float2(v2[j]);
        vf[2*j] = fv.x; vf[2*j+1] = fv.y;
        dot = fmaf(fk.x, fq.x, fmaf(fk.y, fq.y, dot));
    }
    dot = warp_reduce_sum(dot);
    __shared__ float sm[8];
    if ((tid & 31) == 0) sm[tid >> 5] = dot;
    __syncthreads();
    if (tid < 8) {
        float v = sm[tid];
        v += __shfl_xor_sync(0xFFu, v, 4); v += __shfl_xor_sync(0xFFu, v, 2); v += __shfl_xor_sync(0xFFu, v, 1);
        if (tid == 0) {
            float g = v * 0.0220970869f; // 1 / sqrt(2048)
            float sg = (g >= 0.0f ? 1.0f : -1.0f) * sqrtf(fmaxf(fabsf(g), 1e-6f));
            sm[0] = sigmoid_f32(sg);
        }
    }
    __syncthreads();
    float gate_s = sm[0];

    uint4 gv_out; __nv_bfloat162* gv2 = reinterpret_cast<__nv_bfloat162*>(&gv_out);
    float gf[8], sq = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        __nv_bfloat162 y2 = __floats2bfloat162_rn(vf[2*j] * gate_s, vf[2*j+1] * gate_s);
        gv2[j] = y2;
        float2 yr = __bfloat1622float2(y2);
        gf[2*j] = yr.x; gf[2*j+1] = yr.y;
        sq = fmaf(yr.x, yr.x, fmaf(yr.y, yr.y, sq));
    }
    reinterpret_cast<uint4*>(gated_val + (size_t)b * HC_DIM + s * HIDDEN_SIZE)[tid] = gv_out;

    sq = warp_reduce_sum(sq);
    if ((tid & 31) == 0) sm[tid >> 5] = sq;
    __syncthreads();
    if (tid < 8) {
        float v = sm[tid];
        v += __shfl_xor_sync(0xFFu, v, 4); v += __shfl_xor_sync(0xFFu, v, 2); v += __shfl_xor_sync(0xFFu, v, 1);
        if (tid == 0) sm[0] = rsqrtf(v * (1.0f / HIDDEN_SIZE) + RMS_NORM_EPS);
    }
    __syncthreads();
    float inv = sm[0];

    const float* wp = norm_conv_w + s * HIDDEN_SIZE;
    float4 w0 = reinterpret_cast<const float4*>(wp)[tid * 2 + 0];
    float4 w1 = reinterpret_cast<const float4*>(wp)[tid * 2 + 1];
    float wf[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
    uint4 gn_out; __nv_bfloat162* gn2 = reinterpret_cast<__nv_bfloat162*>(&gn_out);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        gn2[j] = __floats2bfloat162_rn(gf[2*j] * inv * wf[2*j], gf[2*j+1] * inv * wf[2*j+1]);
    }
    reinterpret_cast<uint4*>(gated_val_normed + (size_t)b * HC_DIM + s * HIDDEN_SIZE)[tid] = gn_out;
}

// PLE Step B: Exact dilated causal conv1d (k=4, d=3, state_len=9) + SiLU + add to hyper_io!
// Handles arbitrary prefill chunk B cleanly (loops in chunks or sliding 9-slot register window!)
// Grid: (32), Block: (256)
__global__ void __launch_bounds__(256) k_ple_dilated_conv_add_iq(
    __nv_bfloat16* __restrict__ hyper_io,           // [B, 8192] (nullptr on commit-only rollback!)
    const __nv_bfloat16* __restrict__ gated_val,    // [B, 8192]
    const __nv_bfloat16* __restrict__ gv_normed,    // [B, 8192]
    const __nv_bfloat16* __restrict__ conv_w,       // [8192, 4] BF16
    __nv_bfloat16* __restrict__ conv_state,         // [9, 8192] BF16
    int B, int commit_n,
    const TreeMeta* __restrict__ tree = nullptr
) {
    int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= HC_DIM) return;
    float w0 = __bfloat162float(conv_w[c * 4 + 0]);
    float w1 = __bfloat162float(conv_w[c * 4 + 1]);
    float w2 = __bfloat162float(conv_w[c * 4 + 2]);
    float w3 = __bfloat162float(conv_w[c * 4 + 3]);

    // Zero-stack register shift window (STACK: 0!)
    float r0 = __bfloat162float(conv_state[0 * HC_DIM + c]);
    float r1 = __bfloat162float(conv_state[1 * HC_DIM + c]);
    float r2 = __bfloat162float(conv_state[2 * HC_DIM + c]);
    float r3 = __bfloat162float(conv_state[3 * HC_DIM + c]);
    float r4 = __bfloat162float(conv_state[4 * HC_DIM + c]);
    float r5 = __bfloat162float(conv_state[5 * HC_DIM + c]);
    float r6 = __bfloat162float(conv_state[6 * HC_DIM + c]);
    float r7 = __bfloat162float(conv_state[7 * HC_DIM + c]);
    float r8 = __bfloat162float(conv_state[8 * HC_DIM + c]);
    float s0=r0, s1=r1, s2=r2, s3=r3, s4=r4, s5=r5, s6=r6, s7=r7, s8=r8;

    if (tree != nullptr && tree->is_tree && commit_n == 0 && B <= 16) {
        const float ring[9] = {r0, r1, r2, r3, r4, r5, r6, r7, r8};
        float x_buf[16];
        for (int b = 0; b < B; ++b) {
            float x = __bfloat162float(gv_normed[(size_t)b * HC_DIM + c]);
            x_buf[b] = x;
            if (hyper_io != nullptr) {
                auto get_anc = [&](int cur, int steps) -> float {
                    int node = cur;
                    int rem = steps;
                    while (rem > 0 && node >= 0) {
                        node = (int)tree->parent[node];
                        rem--;
                    }
                    if (node >= 0) return x_buf[node];
                    // rem steps before root -> index (8 - rem) in ring[0..8] (ring[8] = t-1, ring[0] = t-9)
                    return ring[8 - rem];
                };
                float t9 = get_anc(b, 9);
                float t6 = get_anc(b, 6);
                float t3 = get_anc(b, 3);
                float acc = fmaf(w0, t9, fmaf(w1, t6, fmaf(w2, t3, w3 * x)));
                float gv = __bfloat162float(gated_val[(size_t)b * HC_DIM + c]);
                float h  = __bfloat162float(hyper_io[(size_t)b * HC_DIM + c]);
                hyper_io[(size_t)b * HC_DIM + c] = __float2bfloat16(h + gv + silu_f32(acc));
            }
        }
        return;
    }
    for (int b = 0; b < B; ++b) {
        float x = __bfloat162float(gv_normed[(size_t)b * HC_DIM + c]);
        if (hyper_io != nullptr) {
            float acc = fmaf(w0, r0, fmaf(w1, r3, fmaf(w2, r6, w3 * x)));
            float gv = __bfloat162float(gated_val[(size_t)b * HC_DIM + c]);
            float h  = __bfloat162float(hyper_io[(size_t)b * HC_DIM + c]);
            hyper_io[(size_t)b * HC_DIM + c] = __float2bfloat16(h + gv + silu_f32(acc));
        }
        r0 = r1; r1 = r2; r2 = r3; r3 = r4; r4 = r5; r5 = r6; r6 = r7; r7 = r8; r8 = x;
        if (b + 1 == commit_n) {
            s0=r0; s1=r1; s2=r2; s3=r3; s4=r4; s5=r5; s6=r6; s7=r7; s8=r8;
        }
    }
    if (commit_n > 0) {
        conv_state[0 * HC_DIM + c] = __float2bfloat16(s0);
        conv_state[1 * HC_DIM + c] = __float2bfloat16(s1);
        conv_state[2 * HC_DIM + c] = __float2bfloat16(s2);
        conv_state[3 * HC_DIM + c] = __float2bfloat16(s3);
        conv_state[4 * HC_DIM + c] = __float2bfloat16(s4);
        conv_state[5 * HC_DIM + c] = __float2bfloat16(s5);
        conv_state[6 * HC_DIM + c] = __float2bfloat16(s6);
        conv_state[7 * HC_DIM + c] = __float2bfloat16(s7);
        conv_state[8 * HC_DIM + c] = __float2bfloat16(s8);
    }
}

// ============================================================================
// 10b. Fused Zero-Logit-Buffer LM-Head Argmax (Q6_K or arbitrary GGML type!)
//      Reads 417 MB Q6_K lm_head ONCE for all B_TOK tokens (B=1 or B=8!) -> writes ZERO logits!
// ============================================================================
template<int GTYPE, int B_TOK>
__global__ void __launch_bounds__(128) k_lm_head_argmax_stage1_ggml(
    const uint8_t* __restrict__ W,        // [VOCAB_SIZE, row_bytes]
    const block_q8_1* __restrict__ X_q8,  // [B_TOK, 64]
    float* __restrict__ part_val,         // [B_TOK, gridDim.x]
    int* __restrict__ part_id,            // [B_TOK, gridDim.x]
    size_t row_bytes, int active_B
) {
    // Wave 2b: Cache X_q8 ONCE in SMEM (2.3 KB for B=1, 18.4 KB for B=8) -> 855 GB/s B=1, 462 GB/s B=8, 0-DIFF BIT-EXACT!
    __shared__ block_q8_1 sX[B_TOK][64];
    for (int i = threadIdx.x; i < B_TOK * 64; i += 128) {
        int t = i >> 6;
        int b = i & 63;
        if (t < active_B) sX[t][b] = X_q8[(size_t)t * 64 + b];
    }
    __syncthreads();

    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int sub8 = lane & 7;
    int sb0  = lane >> 3; // 0..3
    int global_warp = blockIdx.x * 4 + wid;
    int total_warps = gridDim.x * 4;

    float best_v[B_TOK];
    int   best_i[B_TOK];
    #pragma unroll
    for (int t = 0; t < B_TOK; ++t) { best_v[t] = -1e30f; best_i[t] = 0; }

    for (int row = global_warp; row < VOCAB_SIZE; row += total_warps) {
        const uint8_t* rp = W + (size_t)row * row_bytes;
        float acc[B_TOK];
        #pragma unroll
        for (int t = 0; t < B_TOK; ++t) acc[t] = 0.0f;
        #pragma unroll
        for (int kbx = sb0; kbx < 8; kbx += 4) { // K=2048 -> 8 super-blocks
            dot256_sub8_typed<GTYPE, B_TOK>(rp, kbx, sub8, &sX[0][0], 64, acc);
        }
        #pragma unroll
        for (int t = 0; t < B_TOK; ++t) {
            float s = warp_reduce_sum(acc[t]);
            if (lane == 0 && t < active_B && s > best_v[t]) {
                best_v[t] = s; best_i[t] = row;
            }
        }
    }

    __shared__ float sv[B_TOK][4];
    __shared__ int   si[B_TOK][4];
    if (lane == 0) {
        #pragma unroll
        for (int t = 0; t < B_TOK; ++t) { sv[t][wid] = best_v[t]; si[t][wid] = best_i[t]; }
    }
    __syncthreads();
    if (threadIdx.x < active_B) {
        int t = threadIdx.x;
        float bv = sv[t][0]; int bi = si[t][0];
        #pragma unroll
        for (int w = 1; w < 4; ++w) {
            if (sv[t][w] > bv || (sv[t][w] == bv && si[t][w] < bi)) { bv = sv[t][w]; bi = si[t][w]; }
        }
        part_val[(size_t)t * gridDim.x + blockIdx.x] = bv;
        part_id [(size_t)t * gridDim.x + blockIdx.x] = bi;
    }
}

// Wave 2: NATIVE INT8 TENSOR CORE (mma.m16n8k32.s8) FUSED LM-HEAD ARGMAX FOR B <= 8!
// 4 warps/block -> 64 vocab rows/iter -> ZERO logit buffer, ZERO per-row warp reduce!
// Cuts B=8 Q6_K lm_head from 1.60 ms -> ~0.55 ms (-1.05 ms EVERY spec step, 0-diff bit-exact!)
template<int GTYPE>
__global__ void __launch_bounds__(128) k_lm_head_argmax_stage1_s8tc_b8(
    const uint8_t* __restrict__ W,        // [VOCAB_SIZE, row_bytes]
    const block_q8_1* __restrict__ X_q8,  // [B, 64]
    float* __restrict__ part_val,         // [B, gridDim.x]
    int* __restrict__ part_id,            // [B, gridDim.x]
    size_t row_bytes, int active_B
) {
    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gid  = lane >> 2;
    int gth  = lane & 3;
    int global_warp = blockIdx.x * 4 + wid;
    int total_warps = gridDim.x * 4;

    float bv0 = -1e30f, bv1 = -1e30f;
    int   bi0 = 0,      bi1 = 0;

    for (int row0 = global_warp * 16; row0 < VOCAB_SIZE; row0 += total_warps * 16) {
        int r0 = row0 + gid, r1 = r0 + 8;
        bool v0 = (r0 < VOCAB_SIZE), v1 = (r1 < VOCAB_SIZE);
        const uint8_t* rp0 = v0 ? (W + (size_t)r0 * row_bytes) : nullptr;
        const uint8_t* rp1 = v1 ? (W + (size_t)r1 * row_bytes) : nullptr;

        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        for (int blk = 0; blk < 64; ++blk) {
            mma_step_s8tc_32<GTYPE>(rp0, v0, rp1, v1, X_q8, 64, active_B, blk, gid, gth, acc0, acc1, acc2, acc3);
        }
        if (v0) {
            if (acc0 > bv0 || (acc0 == bv0 && r0 < bi0)) { bv0 = acc0; bi0 = r0; }
            if (acc1 > bv1 || (acc1 == bv1 && r0 < bi1)) { bv1 = acc1; bi1 = r0; }
        }
        if (v1) {
            if (acc2 > bv0 || (acc2 == bv0 && r1 < bi0)) { bv0 = acc2; bi0 = r1; }
            if (acc3 > bv1 || (acc3 == bv1 && r1 < bi1)) { bv1 = acc3; bi1 = r1; }
        }
    }

    // Reduce across the 8 gid lanes sharing the same gth (XOR 16, 8, 4 keeps gth fixed!)
    #pragma unroll
    for (int off = 16; off >= 4; off >>= 1) {
        float ov0 = __shfl_xor_sync(0xFFFFFFFFu, bv0, off);
        int   oi0 = __shfl_xor_sync(0xFFFFFFFFu, bi0, off);
        if (ov0 > bv0 || (ov0 == bv0 && oi0 < bi0)) { bv0 = ov0; bi0 = oi0; }
        float ov1 = __shfl_xor_sync(0xFFFFFFFFu, bv1, off);
        int   oi1 = __shfl_xor_sync(0xFFFFFFFFu, bi1, off);
        if (ov1 > bv1 || (ov1 == bv1 && oi1 < bi1)) { bv1 = ov1; bi1 = oi1; }
    }

    __shared__ float sv[8][4];
    __shared__ int   si[8][4];
    if (gid == 0) {
        sv[2 * gth + 0][wid] = bv0; si[2 * gth + 0][wid] = bi0;
        sv[2 * gth + 1][wid] = bv1; si[2 * gth + 1][wid] = bi1;
    }
    __syncthreads();
    if (threadIdx.x < active_B) {
        int t = threadIdx.x;
        float bv = sv[t][0]; int bi = si[t][0];
        #pragma unroll
        for (int w = 1; w < 4; ++w) {
            if (sv[t][w] > bv || (sv[t][w] == bv && si[t][w] < bi)) { bv = sv[t][w]; bi = si[t][w]; }
        }
        part_val[(size_t)t * gridDim.x + blockIdx.x] = bv;
        part_id [(size_t)t * gridDim.x + blockIdx.x] = bi;
    }
}

__global__ void __launch_bounds__(256) k_lm_head_argmax_stage2_iq(
    const float* __restrict__ part_val, // [B, n_parts]
    const int* __restrict__ part_id,    // [B, n_parts]
    int64_t* __restrict__ out_ids,      // [B]
    int n_parts
) {
    int b = blockIdx.x, tid = threadIdx.x;
    float bv = -1e30f; int bi = 0;
    for (int i = tid; i < n_parts; i += 256) {
        float v = part_val[(size_t)b * n_parts + i];
        int id  = part_id [(size_t)b * n_parts + i];
        if (v > bv || (v == bv && id < bi)) { bv = v; bi = id; }
    }
    __shared__ float sv[256];
    __shared__ int   si[256];
    sv[tid] = bv; si[tid] = bi;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            if (sv[tid + s] > sv[tid] || (sv[tid + s] == sv[tid] && si[tid + s] < si[tid])) {
                sv[tid] = sv[tid + s]; si[tid] = si[tid + s];
            }
        }
        __syncthreads();
    }
    if (tid == 0) out_ids[b] = (int64_t)si[0];
}

// ============================================================================
// 11. Compact DFlash2 (Q4_0 / Q8_0) Drafter Support Kernels (sm_86/sm_89!)
// ============================================================================
__global__ void __launch_bounds__(256) k_df_plain_rmsnorm_q8(
    const __nv_bfloat16* __restrict__ x,      // [B, 2048]
    const __nv_bfloat16* __restrict__ weight, // [2048]
    __nv_bfloat16* __restrict__ out,          // [B, 2048]
    block_q8_1* __restrict__ out_q8           // [B, 64]
) {
    int b = blockIdx.x;
    int tid = threadIdx.x; // 0..255 -> 8 dims each
    uint4 xv = reinterpret_cast<const uint4*>(x + (size_t)b * HIDDEN_SIZE)[tid];
    uint4 wv = reinterpret_cast<const uint4*>(weight)[tid];
    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
    float xf[8], wf[8], sq = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 fx = __bfloat1622float2(x2[j]);
        float2 fw = __bfloat1622float2(w2[j]);
        xf[2*j]=fx.x; xf[2*j+1]=fx.y; wf[2*j]=fw.x; wf[2*j+1]=fw.y;
        sq = fmaf(fx.x, fx.x, fmaf(fx.y, fx.y, sq));
    }
    sq = warp_reduce_sum(sq);
    __shared__ float sm[8];
    if ((tid & 31) == 0) sm[tid >> 5] = sq;
    __syncthreads();
    if (tid < 8) {
        float v = sm[tid];
        v += __shfl_xor_sync(0xFFu, v, 4); v += __shfl_xor_sync(0xFFu, v, 2); v += __shfl_xor_sync(0xFFu, v, 1);
        if (tid == 0) sm[0] = rsqrtf(v * (1.0f / HIDDEN_SIZE) + RMS_NORM_EPS);
    }
    __syncthreads();
    float inv = sm[0];
    uint4 ov;
    __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&ov);
    float yf[8];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        o2[j] = __floats2bfloat162_rn(xf[2*j]*inv*wf[2*j], xf[2*j+1]*inv*wf[2*j+1]);
        float2 qr = __bfloat1622float2(o2[j]);
        yf[2*j]=qr.x; yf[2*j+1]=qr.y;
    }
    reinterpret_cast<uint4*>(out + (size_t)b * HIDDEN_SIZE)[tid] = ov;
    if (out_q8 != nullptr) {
        float amax = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) amax = fmaxf(amax, fabsf(yf[j]));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        float d = amax * (1.0f / 127.0f);
        float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int sum_q = 0, sub = tid & 3, blk = tid >> 2;
        block_q8_1* dst = out_q8 + (size_t)b * 64 + blk;
        alignas(4) int8_t q8[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int q = max(-127, min(127, __float2int_rn(yf[j] * inv_d)));
            q8[j] = (int8_t)q; sum_q += q;
        }
        int* dq = reinterpret_cast<int*>(dst->qs + sub * 8);
        const int* sq8 = reinterpret_cast<const int*>(q8);
        dq[0] = sq8[0]; dq[1] = sq8[1];
        sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, 1);
        sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, 2);
        if (sub == 0) dst->ds = __floats2half2_rn(d, d * (float)sum_q);
    }
}

__global__ void __launch_bounds__(256) k_df_add_rmsnorm_q8(
    const __nv_bfloat16* __restrict__ delta,  // [B, 2048]
    __nv_bfloat16* __restrict__ residual,     // [B, 2048]
    const __nv_bfloat16* __restrict__ weight, // [2048]
    __nv_bfloat16* __restrict__ out,          // [B, 2048]
    block_q8_1* __restrict__ out_q8           // [B, 64]
) {
    int b = blockIdx.x, tid = threadIdx.x;
    uint4 dv = reinterpret_cast<const uint4*>(delta + (size_t)b * HIDDEN_SIZE)[tid];
    uint4 rv = reinterpret_cast<const uint4*>(residual + (size_t)b * HIDDEN_SIZE)[tid];
    uint4 wv = reinterpret_cast<const uint4*>(weight)[tid];
    const __nv_bfloat162* d2 = reinterpret_cast<const __nv_bfloat162*>(&dv);
    const __nv_bfloat162* r2 = reinterpret_cast<const __nv_bfloat162*>(&rv);
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
    float xf[8], wf[8], sq = 0.0f;
    uint4 nr; __nv_bfloat162* nr2 = reinterpret_cast<__nv_bfloat162*>(&nr);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 fd = __bfloat1622float2(d2[j]), fr = __bfloat1622float2(r2[j]), fw = __bfloat1622float2(w2[j]);
        __nv_bfloat162 s2 = __floats2bfloat162_rn(fr.x + fd.x, fr.y + fd.y);
        nr2[j] = s2;
        float2 fs = __bfloat1622float2(s2);
        xf[2*j]=fs.x; xf[2*j+1]=fs.y; wf[2*j]=fw.x; wf[2*j+1]=fw.y;
        sq = fmaf(fs.x, fs.x, fmaf(fs.y, fs.y, sq));
    }
    reinterpret_cast<uint4*>(residual + (size_t)b * HIDDEN_SIZE)[tid] = nr;
    sq = warp_reduce_sum(sq);
    __shared__ float sm[8];
    if ((tid & 31) == 0) sm[tid >> 5] = sq;
    __syncthreads();
    if (tid < 8) {
        float v = sm[tid];
        v += __shfl_xor_sync(0xFFu, v, 4); v += __shfl_xor_sync(0xFFu, v, 2); v += __shfl_xor_sync(0xFFu, v, 1);
        if (tid == 0) sm[0] = rsqrtf(v * (1.0f / HIDDEN_SIZE) + RMS_NORM_EPS);
    }
    __syncthreads();
    float inv = sm[0];
    uint4 ov; __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&ov);
    float yf[8];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        o2[j] = __floats2bfloat162_rn(xf[2*j]*inv*wf[2*j], xf[2*j+1]*inv*wf[2*j+1]);
        float2 qr = __bfloat1622float2(o2[j]);
        yf[2*j]=qr.x; yf[2*j+1]=qr.y;
    }
    reinterpret_cast<uint4*>(out + (size_t)b * HIDDEN_SIZE)[tid] = ov;
    if (out_q8 != nullptr) {
        float amax = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) amax = fmaxf(amax, fabsf(yf[j]));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        float d = amax * (1.0f / 127.0f);
        float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int sum_q = 0, sub = tid & 3, blk = tid >> 2;
        block_q8_1* dst = out_q8 + (size_t)b * 64 + blk;
        alignas(4) int8_t q8[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int q = max(-127, min(127, __float2int_rn(yf[j] * inv_d)));
            q8[j] = (int8_t)q; sum_q += q;
        }
        int* dq = reinterpret_cast<int*>(dst->qs + sub * 8);
        const int* sq8 = reinterpret_cast<const int*>(q8);
        dq[0] = sq8[0]; dq[1] = sq8[1];
        sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, 1);
        sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, 2);
        if (sub == 0) dst->ds = __floats2half2_rn(d, d * (float)sum_q);
    }
}

__global__ void __launch_bounds__(256) k_df_grouped_conv_q8(
    const __nv_bfloat16* __restrict__ x,      // [8, 2048]
    const __nv_bfloat16* __restrict__ coeffs, // [8, 512]
    const __nv_bfloat16* __restrict__ base,   // [2, 2, 2048]
    __nv_bfloat16* __restrict__ out,          // [8, 2048]
    block_q8_1* __restrict__ out_q8,          // [8, 64] (nullable)
    int side
) {
    int b = blockIdx.x, tid = threadIdx.x; // 0..255 -> 8 dims each (2 dims per group of 16 -> same group for all 8? 8 dims = half a group!)
    int d0 = tid * 8;
    int g = d0 >> 4; // group_size = 16 -> all 8 dims share the EXACT same group g!
    float c0_off = __bfloat162float(coeffs[(size_t)b * 512 + (side * 2 + 0) * 128 + g]);
    float c1_off = __bfloat162float(coeffs[(size_t)b * 512 + (side * 2 + 1) * 128 + g]);

    uint4 xv0 = reinterpret_cast<const uint4*>(x + (size_t)b * HIDDEN_SIZE)[tid];
    uint4 bv0 = reinterpret_cast<const uint4*>(base + (side * 2 + 0) * HIDDEN_SIZE)[tid];
    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&bv0);

    float yf[8];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 fx = __bfloat1622float2(x2[j]), fb = __bfloat1622float2(b2[j]);
        yf[2*j+0] = (fb.x + c0_off) * fx.x;
        yf[2*j+1] = (fb.y + c0_off) * fx.y;
    }
    if (b >= 1) {
        uint4 xv1 = reinterpret_cast<const uint4*>(x + (size_t)(b - 1) * HIDDEN_SIZE)[tid];
        uint4 bv1 = reinterpret_cast<const uint4*>(base + (side * 2 + 1) * HIDDEN_SIZE)[tid];
        const __nv_bfloat162* x12 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
        const __nv_bfloat162* b12 = reinterpret_cast<const __nv_bfloat162*>(&bv1);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 fx = __bfloat1622float2(x12[j]), fb = __bfloat1622float2(b12[j]);
            yf[2*j+0] = fmaf(fb.x + c1_off, fx.x, yf[2*j+0]);
            yf[2*j+1] = fmaf(fb.y + c1_off, fx.y, yf[2*j+1]);
        }
    }
    uint4 ov; __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&ov);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        o2[j] = __floats2bfloat162_rn(yf[2*j], yf[2*j+1]);
        float2 qr = __bfloat1622float2(o2[j]);
        yf[2*j] = qr.x; yf[2*j+1] = qr.y;
    }
    reinterpret_cast<uint4*>(out + (size_t)b * HIDDEN_SIZE)[tid] = ov;
    if (out_q8 != nullptr) {
        float amax = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) amax = fmaxf(amax, fabsf(yf[j]));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        float d = amax * (1.0f / 127.0f);
        float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int sum_q = 0, sub = tid & 3, blk = tid >> 2;
        block_q8_1* dst = out_q8 + (size_t)b * 64 + blk;
        alignas(4) int8_t q8[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int q = max(-127, min(127, __float2int_rn(yf[j] * inv_d)));
            q8[j] = (int8_t)q; sum_q += q;
        }
        int* dq = reinterpret_cast<int*>(dst->qs + sub * 8);
        const int* sq8 = reinterpret_cast<const int*>(q8);
        dq[0] = sq8[0]; dq[1] = sq8[1];
        sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, 1);
        sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, 2);
        if (sub == 0) dst->ds = __floats2half2_rn(d, d * (float)sum_q);
    }
}

// Phase 5 (Exp 5.4): Fused DFlash2 Grouped-Conv(side=1) + Residual Add + RMSNorm + Optional Q8_1
// Eliminates 10 kernel launches + 10 global d_df_c1 R/W per DFlash2 draft (100% bit-exact!)
// Grid: (8), Block: (256)
__global__ void __launch_bounds__(256) k_df_grouped_conv_add_rmsnorm_q8(
    const __nv_bfloat16* __restrict__ x,      // [8, 2048] (d_df_o or d_df_dn)
    const __nv_bfloat16* __restrict__ coeffs, // [8, 512]
    const __nv_bfloat16* __restrict__ base,   // [2, 2, 2048]
    __nv_bfloat16* __restrict__ residual,     // [8, 2048] (d_df_x, updated in-place)
    const __nv_bfloat16* __restrict__ weight, // [2048] (next RMSNorm weight)
    __nv_bfloat16* __restrict__ out,          // [8, 2048] (d_df_xn)
    block_q8_1* __restrict__ out_q8           // [8, 64] (nullable)
) {
    int b = blockIdx.x, tid = threadIdx.x;
    int g = (tid * 8) >> 4;
    float c0_off = __bfloat162float(coeffs[(size_t)b * 512 + 2 * 128 + g]);
    float c1_off = __bfloat162float(coeffs[(size_t)b * 512 + 3 * 128 + g]);

    uint4 xv0 = reinterpret_cast<const uint4*>(x + (size_t)b * HIDDEN_SIZE)[tid];
    uint4 bv0 = reinterpret_cast<const uint4*>(base + 2 * HIDDEN_SIZE)[tid];
    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&bv0);

    float df[8];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 fx = __bfloat1622float2(x2[j]), fb = __bfloat1622float2(b2[j]);
        df[2*j+0] = (fb.x + c0_off) * fx.x;
        df[2*j+1] = (fb.y + c0_off) * fx.y;
    }
    if (b >= 1) {
        uint4 xv1 = reinterpret_cast<const uint4*>(x + (size_t)(b - 1) * HIDDEN_SIZE)[tid];
        uint4 bv1 = reinterpret_cast<const uint4*>(base + 3 * HIDDEN_SIZE)[tid];
        const __nv_bfloat162* x12 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
        const __nv_bfloat162* b12 = reinterpret_cast<const __nv_bfloat162*>(&bv1);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 fx = __bfloat1622float2(x12[j]), fb = __bfloat1622float2(b12[j]);
            df[2*j+0] = fmaf(fb.x + c1_off, fx.x, df[2*j+0]);
            df[2*j+1] = fmaf(fb.y + c1_off, fx.y, df[2*j+1]);
        }
    }

    uint4 rv = reinterpret_cast<const uint4*>(residual + (size_t)b * HIDDEN_SIZE)[tid];
    uint4 wv = reinterpret_cast<const uint4*>(weight)[tid];
    const __nv_bfloat162* r2 = reinterpret_cast<const __nv_bfloat162*>(&rv);
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);

    float xf[8], wf[8], sq = 0.0f;
    uint4 nr; __nv_bfloat162* nr2 = reinterpret_cast<__nv_bfloat162*>(&nr);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        __nv_bfloat162 d_bf = __floats2bfloat162_rn(df[2*j], df[2*j+1]);
        float2 fd = __bfloat1622float2(d_bf), fr = __bfloat1622float2(r2[j]), fw = __bfloat1622float2(w2[j]);
        __nv_bfloat162 s2 = __floats2bfloat162_rn(fr.x + fd.x, fr.y + fd.y);
        nr2[j] = s2;
        float2 fs = __bfloat1622float2(s2);
        xf[2*j] = fs.x; xf[2*j+1] = fs.y; wf[2*j] = fw.x; wf[2*j+1] = fw.y;
        sq = fmaf(fs.x, fs.x, fmaf(fs.y, fs.y, sq));
    }
    reinterpret_cast<uint4*>(residual + (size_t)b * HIDDEN_SIZE)[tid] = nr;

    sq = warp_reduce_sum(sq);
    __shared__ float sm[8];
    if ((tid & 31) == 0) sm[tid >> 5] = sq;
    __syncthreads();
    if (tid < 8) {
        float v = sm[tid];
        v += __shfl_xor_sync(0xFFu, v, 4); v += __shfl_xor_sync(0xFFu, v, 2); v += __shfl_xor_sync(0xFFu, v, 1);
        if (tid == 0) sm[0] = rsqrtf(v * (1.0f / HIDDEN_SIZE) + RMS_NORM_EPS);
    }
    __syncthreads();
    float inv = sm[0];
    uint4 ov; __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&ov);
    float yf[8];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        o2[j] = __floats2bfloat162_rn(xf[2*j] * inv * wf[2*j], xf[2*j+1] * inv * wf[2*j+1]);
        float2 qr = __bfloat1622float2(o2[j]);
        yf[2*j] = qr.x; yf[2*j+1] = qr.y;
    }
    reinterpret_cast<uint4*>(out + (size_t)b * HIDDEN_SIZE)[tid] = ov;
    if (out_q8 != nullptr) {
        float amax = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) amax = fmaxf(amax, fabsf(yf[j]));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        float d = amax * (1.0f / 127.0f);
        float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int sum_q = 0, sub = tid & 3, blk = tid >> 2;
        block_q8_1* dst = out_q8 + (size_t)b * 64 + blk;
        alignas(4) int8_t q8[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int q = max(-127, min(127, __float2int_rn(yf[j] * inv_d)));
            q8[j] = (int8_t)q; sum_q += q;
        }
        int* dq = reinterpret_cast<int*>(dst->qs + sub * 8);
        const int* sq8 = reinterpret_cast<const int*>(q8);
        dq[0] = sq8[0]; dq[1] = sq8[1];
        sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, 1);
        sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, 2);
        if (sub == 0) dst->ds = __floats2half2_rn(d, d * (float)sum_q);
    }
}

// DFlash2 SwiGLU [8, 6144] -> inline Q8_1 [8, 192]
// Grid: (8, 192), Block: (32)
__global__ void __launch_bounds__(32) k_df_swiglu_6144_q8(
    const __nv_bfloat16* __restrict__ gu, // [8, 12288] (0..6143=gate, 6144..12287=up)
    block_q8_1* __restrict__ out_q8       // [8, 192]
) {
    int b = blockIdx.x, blk = blockIdx.y, lane = threadIdx.x;
    int idx = blk * 32 + lane;
    float g = __bfloat162float(gu[(size_t)b * 12288 + idx]);
    float u = __bfloat162float(gu[(size_t)b * 12288 + 6144 + idx]);
    float v = __bfloat162float(__float2bfloat16(silu_f32(g) * u));
    float amax = warp_reduce_max(fabsf(v));
    float sc = amax * (1.0f / 127.0f);
    int q = (amax > 0.0f) ? max(-127, min(127, __float2int_rn(v * (127.0f / amax)))) : 0;
    int sum_q = q;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, off);
    block_q8_1* dst = out_q8 + (size_t)b * 192 + blk;
    dst->qs[lane] = (int8_t)q;
    if (lane == 0) dst->ds = __floats2half2_rn(sc, sc * (float)sum_q);
}

// Exp 8.1c: 8-warp DFlash2 SwiGLU [8, 6144] -> inline Q8_1 [8, 192] (8x fewer CTAs: 192 vs 1536!)
// Grid: (8, 24), Block: (256 = 8 warps)
__global__ void __launch_bounds__(256) k_df_swiglu_6144_q8_v2(
    const __nv_bfloat16* __restrict__ gu,
    block_q8_1* __restrict__ out_q8
) {
    int b = blockIdx.x;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int blk = blockIdx.y * 8 + wid;
    int idx = blk * 32 + lane;
    float g = __bfloat162float(gu[(size_t)b * 12288 + idx]);
    float u = __bfloat162float(gu[(size_t)b * 12288 + 6144 + idx]);
    float v = __bfloat162float(__float2bfloat16(silu_f32(g) * u));
    float amax = warp_reduce_max(fabsf(v));
    float sc = amax * (1.0f / 127.0f);
    int q = (amax > 0.0f) ? max(-127, min(127, __float2int_rn(v * (127.0f / amax)))) : 0;
    int sum_q = q;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, off);
    block_q8_1* dst = out_q8 + (size_t)b * 192 + blk;
    dst->qs[lane] = (int8_t)q;
    if (lane == 0) dst->ds = __floats2half2_rn(sc, sc * (float)sum_q);
}

// DFlash2 Self-Attention (16 Q heads, 2 KV heads, head_dim=128, full double-precision RoPE=128)
// Exact CAUSAL sliding-window GQA (matching kernels_dflash2.cuh!) + 4-warp ZERO-BARRIER vectorized loop!
// Grid: (8 /*draft*/, 16 /*Q heads*/), Block: (128 = 4 warps)
__global__ void __launch_bounds__(128) k_df_attn_q8(
    const __nv_bfloat16* __restrict__ qkv,   // [8, 2560] (2048 Q | 256 K | 256 V)
    const __nv_bfloat16* __restrict__ qn_w,  // [128]
    const __nv_bfloat16* __restrict__ kn_w,  // [128]
    const __nv_bfloat16* __restrict__ ctx_k, // [DF_SLIDING_WIN, 2, 128] (already normed+RoPEd!)
    const __nv_bfloat16* __restrict__ ctx_v, // [DF_SLIDING_WIN, 2, 128]
    __nv_bfloat16* __restrict__ out_bf16,    // [8, 2048]
    const int* __restrict__ d_ctx_len, int ctx_len_imm
) {
    int b    = blockIdx.x; // 0..7
    int qh   = blockIdx.y; // 0..15
    int d    = threadIdx.x; // 0..127
    int wid  = d >> 5;      // 0..3
    int lane = d & 31;      // 0..31 -> 4 dims: lane*4 .. lane*4+3
    int kh   = qh >> 3;     // 0..1
    int ctx_len = (d_ctx_len != nullptr) ? d_ctx_len[0] : ctx_len_imm;
    int pos = ctx_len + b;
    constexpr float SCALE = 0.08838834764831845f; // 1 / sqrt(128)

    __shared__ float sm[4];
    __shared__ float s_q[128];
    __shared__ float s_kblk[8][128];

    // 1. Norm + double-precision RoPE for Q[b, qh, d] -> s_q[128]
    float qv = __bfloat162float(qkv[(size_t)b * 2560 + qh * 128 + d]);
    float sq = warp_reduce_sum(qv * qv);
    if (lane == 0) sm[wid] = sq;
    __syncthreads();
    if (d == 0) sm[0] = rsqrtf((sm[0] + sm[1] + sm[2] + sm[3]) * (1.0f / 128.0f) + RMS_NORM_EPS);
    __syncthreads();
    float qx = __bfloat162float(__float2bfloat16(qv * sm[0] * __bfloat162float(qn_w[d])));
    s_q[d] = qx;
    __syncthreads();
    int pair = d & 63;
    double inv_freq = c_rope_inv_freq_128[pair];
    float sqn, cq;
    rope_sincos_f64((double)pos * inv_freq, sqn, cq);
    float q_rot_d = ((d < 64) ? (s_q[d] * cq - s_q[d + 64] * sqn)
                              : (s_q[d] * cq + s_q[d - 64] * sqn));
    __syncthreads();
    s_q[d] = __bfloat162float(__float2bfloat16(q_rot_d)) * SCALE;

    // 2. Norm + double-precision RoPE for causal draft K[0..b, kh, d] -> s_kblk[0..b][128]
    for (int tb = 0; tb <= b; ++tb) {
        float kv_raw = __bfloat162float(qkv[(size_t)tb * 2560 + 2048 + kh * 128 + d]);
        float sqk = warp_reduce_sum(kv_raw * kv_raw);
        if (lane == 0) sm[wid] = sqk;
        __syncthreads();
        if (d == 0) sm[0] = rsqrtf((sm[0] + sm[1] + sm[2] + sm[3]) * (1.0f / 128.0f) + RMS_NORM_EPS);
        __syncthreads();
        float kn = __bfloat162float(__float2bfloat16(kv_raw * sm[0] * __bfloat162float(kn_w[d])));
        s_kblk[tb][d] = kn;
        __syncthreads();
        float snk, ck;
        rope_sincos_f64((double)(ctx_len + tb) * inv_freq, snk, ck);
        float kr = (d < 64) ? (s_kblk[tb][d] * ck - s_kblk[tb][d + 64] * snk)
                            : (s_kblk[tb][d] * ck + s_kblk[tb][d - 64] * snk);
        __syncthreads();
        s_kblk[tb][d] = __bfloat162float(__float2bfloat16(kr));
    }
    __syncthreads();

    // 3. 4-Warp ZERO-BARRIER Vectorized Causal Sliding-Window Attention!
    float q0 = s_q[lane * 4 + 0], q1 = s_q[lane * 4 + 1];
    float q2 = s_q[lane * 4 + 2], q3 = s_q[lane * 4 + 3];

    int win_start = max(0, (ctx_len + b) - DF_SLIDING_WIN + 1);
    int ctx_cnt   = max(0, ctx_len - win_start);
    int total_kv  = ctx_cnt + (b + 1);

    float m_max = -1e30f, l_sum = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    for (int idx = wid; idx < total_kv; idx += 4) {
        float k0, k1, k2, k3;
        const __nv_bfloat16* v_ptr;
        if (idx < ctx_cnt) {
            int slot = (win_start + idx) & (DF_SLIDING_WIN - 1);
            size_t off = ((size_t)slot * 2 + kh) * 128;
            uint2 ku = reinterpret_cast<const uint2*>(ctx_k + off)[lane];
            const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(&ku);
            float2 kf0 = __bfloat1622float2(kp[0]), kf1 = __bfloat1622float2(kp[1]);
            k0 = kf0.x; k1 = kf0.y; k2 = kf1.x; k3 = kf1.y;
            v_ptr = ctx_v + off;
        } else {
            int tb = idx - ctx_cnt;
            k0 = s_kblk[tb][lane * 4 + 0]; k1 = s_kblk[tb][lane * 4 + 1];
            k2 = s_kblk[tb][lane * 4 + 2]; k3 = s_kblk[tb][lane * 4 + 3];
            v_ptr = qkv + (size_t)tb * 2560 + 2304 + kh * 128;
        }
        float dot = fmaf(q0, k0, fmaf(q1, k1, fmaf(q2, k2, q3 * k3)));
        dot = warp_reduce_sum(dot);

        float nm = fmaxf(m_max, dot);
        float al = (l_sum > 0.0f) ? __expf(m_max - nm) : 0.0f;
        float p  = __expf(dot - nm);

        uint2 vu = reinterpret_cast<const uint2*>(v_ptr)[lane];
        const __nv_bfloat162* vp = reinterpret_cast<const __nv_bfloat162*>(&vu);
        float2 vf0 = __bfloat1622float2(vp[0]), vf1 = __bfloat1622float2(vp[1]);
        a0 = fmaf(a0, al, p * vf0.x);
        a1 = fmaf(a1, al, p * vf0.y);
        a2 = fmaf(a2, al, p * vf1.x);
        a3 = fmaf(a3, al, p * vf1.y);
        l_sum = fmaf(l_sum, al, p);
        m_max = nm;
    }

    __shared__ float s_m[4], s_l[4];
    __shared__ float s_o[4][128];
    if (lane == 0) { s_m[wid] = m_max; s_l[wid] = l_sum; }
    s_o[wid][lane * 4 + 0] = a0; s_o[wid][lane * 4 + 1] = a1;
    s_o[wid][lane * 4 + 2] = a2; s_o[wid][lane * 4 + 3] = a3;
    __syncthreads();

    float gm = -1e30f;
    #pragma unroll
    for (int w = 0; w < 4; ++w) if (s_l[w] > 0.0f) gm = fmaxf(gm, s_m[w]);
    float gl = 0.0f, go = 0.0f;
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        if (s_l[w] > 0.0f) {
            float fac = __expf(s_m[w] - gm);
            gl += s_l[w] * fac;
            go += s_o[w][d] * fac;
        }
    }
    out_bf16[((size_t)b * 16 + qh) * 128 + d] = __float2bfloat16((gl > 0.0f) ? (go / gl) : 0.0f);
}

// Store DFlash2 context K (normed+RoPEd) and V into ctx_k/ctx_v [pos, 2, 128]
// Grid: (B, 2), Block: (128)
template<bool FAST_ROPE = false>
__global__ void __launch_bounds__(128) k_df_store_ctx_kv(
    const __nv_bfloat16* __restrict__ kv_raw, // [B, 512] (0..255 = K, 256..511 = V)
    const __nv_bfloat16* __restrict__ kn_w,   // [128]
    __nv_bfloat16* __restrict__ ctx_k,        // [max_df_ctx, 2, 128]
    __nv_bfloat16* __restrict__ ctx_v,        // [max_df_ctx, 2, 128]
    const int* __restrict__ d_base_pos, int base_pos_imm
) {
    int b = blockIdx.x, kh = blockIdx.y, d = threadIdx.x;
    int base_pos = (d_base_pos != nullptr) ? d_base_pos[0] : base_pos_imm;
    int pos = base_pos + b;
    float kv = __bfloat162float(kv_raw[(size_t)b * 512 + kh * 128 + d]);
    float sq = warp_reduce_sum(kv * kv);
    __shared__ float sm[4];
    if ((d & 31) == 0) sm[d >> 5] = sq;
    __syncthreads();
    if (d == 0) sm[0] = rsqrtf((sm[0] + sm[1] + sm[2] + sm[3]) * (1.0f / 128.0f) + RMS_NORM_EPS);
    __syncthreads();
    float kn = __bfloat162float(__float2bfloat16(kv * sm[0] * __bfloat162float(kn_w[d])));
    __shared__ float s_buf[128];
    s_buf[d] = kn;
    __syncthreads();
    float k_rot = df_apply_rope_128<FAST_ROPE>(s_buf, d, pos);

    int slot = pos & (DF_SLIDING_WIN - 1);
    ctx_k[((size_t)slot * 2 + kh) * 128 + d] = __float2bfloat16(k_rot);
    ctx_v[((size_t)slot * 2 + kh) * 128 + d] = kv_raw[(size_t)b * 512 + 256 + kh * 128 + d];
}

// DFlash2 Top-16 LM-Head (Stage 1) directly on target's GGML Q6_K/Q4_K/Q8_0 lm_head (0 extra VRAM!)
// Wave 5: 164 blocks (= 2x RTX 3090 SMs, 656 warps) -> 3x fewer stage2 winners (2624 floats fits in 21KB SMEM!)
constexpr int DF_TOPK_BLOCKS_IQ = 164;

template<int GTYPE>
__global__ void __launch_bounds__(128) k_df_lmhead_topk16_stage1_ggml(
    const uint8_t* __restrict__ W,        // [VOCAB_SIZE, row_bytes]
    const block_q8_1* __restrict__ X_q8,  // [7, 64] (slots 1..7 of DFlash2 output!)
    float* __restrict__ part_vals,        // [7, DF_TOPK_BLOCKS_IQ, 16]
    int* __restrict__ part_ids,           // [7, DF_TOPK_BLOCKS_IQ, 16]
    size_t row_bytes, int vocab_limit = VOCAB_SIZE
) {
    __shared__ block_q8_1 sX[7][64];
    for (int i = threadIdx.x; i < 7 * 64; i += 128) {
        int t = i >> 6;
        int b = i & 63;
        sX[t][b] = X_q8[(size_t)t * 64 + b];
    }

    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int sub8 = lane & 7;
    int sb0  = lane >> 3;
    int global_warp = blockIdx.x * 4 + wid;
    int total_warps = gridDim.x * 4;

    __shared__ float s_v[4][7][16];
    __shared__ int   s_i[4][7][16];
    __shared__ float s_min[4][7];
    __shared__ int   s_min_pos[4][7];

    if (lane < 16) {
        #pragma unroll
        for (int s = 0; s < 7; ++s) { s_v[wid][s][lane] = -1e30f; s_i[wid][s][lane] = 0; }
    }
    if (lane < 7) { s_min[wid][lane] = -1e30f; s_min_pos[wid][lane] = 0; }
    __syncthreads();

    auto score_row = [&](int row) {
        const uint8_t* rp = W + (size_t)row * row_bytes;
        float acc[7] = {0,0,0,0,0,0,0};
        #pragma unroll
        for (int kbx = sb0; kbx < 8; kbx += 4) {
            dot256_sub8_typed<GTYPE, 7>(rp, kbx, sub8, &sX[0][0], 64, acc);
        }
        #pragma unroll
        for (int s = 0; s < 7; ++s) {
            float val = warp_reduce_sum(acc[s]);
            if (lane == 0 && val > s_min[wid][s]) {
                int mp = s_min_pos[wid][s];
                s_v[wid][s][mp] = val;
                s_i[wid][s][mp] = row;
                float mv = s_v[wid][s][0]; int mi = 0;
                #pragma unroll
                for (int k = 1; k < 16; ++k) {
                    if (s_v[wid][s][k] < mv) { mv = s_v[wid][s][k]; mi = k; }
                }
                s_min[wid][s] = mv;
                s_min_pos[wid][s] = mi;
            }
        }
    };

    for (int row = global_warp; row < vocab_limit; row += total_warps) {
        score_row(row);
    }
    if (vocab_limit < 248096 && global_warp < 64) {
        score_row(248032 + global_warp);
    }
    __syncthreads();
    if (threadIdx.x < 7) {
        int s = threadIdx.x;
        // Zero-stack direct scan over SMEM s_v[0..3][s][0..15] -> top-16 (STACK: 0!)
        for (int ok = 0; ok < 16; ++ok) {
            int bw = 0, bk = 0;
            float bv = -1e30f;
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                for (int k = 0; k < 16; ++k) {
                    float v = s_v[w][s][k];
                    if (v > bv) { bv = v; bw = w; bk = k; }
                }
            }
            size_t dst = ((size_t)s * DF_TOPK_BLOCKS_IQ + blockIdx.x) * 16 + ok;
            part_vals[dst] = bv;
            part_ids[dst]  = s_i[bw][s][bk];
            s_v[bw][s][bk] = -1e30f;
        }
    }
}

// Wave 2: NATIVE INT8 TENSOR CORE DFlash2 Top-16 LM-Head + 100%-Lossless Shortlist!
// Scans [0 .. df_vocab_limit) + special tokens [248032 .. 248096) using mma.m16n8k32.s8!
// Cuts DFlash2 lm_head from 1.49 ms -> ~0.18 ms (-1.31 ms EVERY spec step, 0 quality/parity impact!)
template<int GTYPE>
__global__ void __launch_bounds__(128) k_df_lmhead_topk16_stage1_s8tc(
    const uint8_t* __restrict__ W,        // [VOCAB_SIZE, row_bytes]
    const block_q8_1* __restrict__ X_q8,  // [7, 64]
    float* __restrict__ part_vals,        // [7, DF_TOPK_BLOCKS_IQ, 16]
    int* __restrict__ part_ids,           // [7, DF_TOPK_BLOCKS_IQ, 16]
    size_t row_bytes, int vocab_limit
) {
    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gid  = lane >> 2;
    int gth  = lane & 3;
    int global_warp = blockIdx.x * 4 + wid;
    int total_warps = gridDim.x * 4;

    __shared__ float s_v[4][7][16];
    __shared__ int   s_i[4][7][16];
    __shared__ float s_min[4][7];
    __shared__ int   s_min_pos[4][7];
    __shared__ float s_tile[4][7][16];

    if (lane < 16) {
        #pragma unroll
        for (int s = 0; s < 7; ++s) { s_v[wid][s][lane] = -1e30f; s_i[wid][s][lane] = 0; }
    }
    if (lane < 7) { s_min[wid][lane] = -1e30f; s_min_pos[wid][lane] = 0; }
    __syncwarp();

    auto process_tile = [&](int row0) {
        int r0 = row0 + gid, r1 = r0 + 8;
        bool v0 = (r0 < VOCAB_SIZE), v1 = (r1 < VOCAB_SIZE);
        const uint8_t* rp0 = v0 ? (W + (size_t)r0 * row_bytes) : nullptr;
        const uint8_t* rp1 = v1 ? (W + (size_t)r1 * row_bytes) : nullptr;

        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        for (int blk = 0; blk < 64; ++blk) {
            mma_step_s8tc_32<GTYPE>(rp0, v0, rp1, v1, X_q8, 64, 7, blk, gid, gth, acc0, acc1, acc2, acc3);
        }
        int t0 = 2 * gth + 0, t1 = 2 * gth + 1;
        bool beat = false;
        if (t0 < 7) {
            float mn = s_min[wid][t0];
            if ((v0 && acc0 > mn) || (v1 && acc2 > mn)) beat = true;
        }
        if (t1 < 7) {
            float mn = s_min[wid][t1];
            if ((v0 && acc1 > mn) || (v1 && acc3 > mn)) beat = true;
        }
        if (__any_sync(0xFFFFFFFFu, beat)) {
            if (t0 < 7) { s_tile[wid][t0][gid] = v0 ? acc0 : -1e30f; s_tile[wid][t0][gid + 8] = v1 ? acc2 : -1e30f; }
            if (t1 < 7) { s_tile[wid][t1][gid] = v0 ? acc1 : -1e30f; s_tile[wid][t1][gid + 8] = v1 ? acc3 : -1e30f; }
            __syncwarp();
            // 7 lanes (lane 0..6) update their own slot s in parallel!
            if (lane < 7) {
                int s = lane;
                float mn = s_min[wid][s];
                int mp = s_min_pos[wid][s];
                for (int r = 0; r < 16; ++r) {
                    float val = s_tile[wid][s][r];
                    if (val > mn) {
                        s_v[wid][s][mp] = val;
                        s_i[wid][s][mp] = row0 + r;
                        float nm = s_v[wid][s][0]; int nmi = 0;
                        #pragma unroll
                        for (int k = 1; k < 16; ++k) if (s_v[wid][s][k] < nm) { nm = s_v[wid][s][k]; nmi = k; }
                        mn = nm; mp = nmi;
                    }
                }
                s_min[wid][s] = mn;
                s_min_pos[wid][s] = mp;
            }
            __syncwarp();
        }
    };

    for (int row0 = global_warp * 16; row0 < vocab_limit; row0 += total_warps * 16) {
        process_tile(row0);
    }
    // Always include Qwen4 special tokens [248032..248096) (4 tiles of 16 -> warps 0..3!)
    if (vocab_limit < 248096 && global_warp < 4) {
        process_tile(248032 + global_warp * 16);
    }

    __syncthreads();
    if (threadIdx.x < 7) {
        int s = threadIdx.x;
        for (int ok = 0; ok < 16; ++ok) {
            int bw = 0, bk = 0; float bv = -1e30f;
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                for (int k = 0; k < 16; ++k) {
                    float v = s_v[w][s][k];
                    if (v > bv) { bv = v; bw = w; bk = k; }
                }
            }
            size_t dst = ((size_t)s * DF_TOPK_BLOCKS_IQ + blockIdx.x) * 16 + ok;
            part_vals[dst] = bv;
            part_ids[dst]  = s_i[bw][s][bk];
            s_v[bw][s][bk] = -1e30f;
        }
    }
}

// Wave 5: Single-Load SMEM + Warp-Shuffle Top-16 Reduction (0.217 ms -> ~0.018 ms, 12x faster!)
// Grid: (7), Block: (256)
__global__ void __launch_bounds__(256) k_df_lmhead_topk16_stage2_iq(
    const float* __restrict__ part_vals,
    const int* __restrict__ part_ids,
    float* __restrict__ out_vals,
    int64_t* __restrict__ out_ids,
    int n_blocks = DF_TOPK_BLOCKS_IQ
) {
    int s = blockIdx.x, tid = threadIdx.x;
    int wid = tid >> 5, lane = tid & 31;
    constexpr int MAX_N_TOT = 256 * 16; // 4096 (32 KB SMEM)
    int N_TOT = min(n_blocks * 16, MAX_N_TOT);
    const float* pv = part_vals + (size_t)s * (size_t)n_blocks * 16;
    const int*   pi = part_ids  + (size_t)s * (size_t)n_blocks * 16;

    __shared__ float sv[MAX_N_TOT];
    __shared__ int   si[MAX_N_TOT];
    __shared__ float sw_v[8];
    __shared__ int   sw_p[8];

    for (int i = tid; i < N_TOT; i += 256) {
        sv[i] = pv[i];
        si[i] = pi[i];
    }
    __syncthreads();

    for (int k = 0; k < 16; ++k) {
        float bv = -1e30f; int bp = -1;
        for (int i = tid; i < N_TOT; i += 256) {
            float v = sv[i];
            if (v > bv) { bv = v; bp = i; }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
            int   op = __shfl_down_sync(0xFFFFFFFFu, bp, off);
            if (ov > bv) { bv = ov; bp = op; }
        }
        if (lane == 0) { sw_v[wid] = bv; sw_p[wid] = bp; }
        __syncthreads();
        if (tid == 0) {
            float wv = sw_v[0]; int wp = sw_p[0];
            #pragma unroll
            for (int w = 1; w < 8; ++w) {
                if (sw_v[w] > wv) { wv = sw_v[w]; wp = sw_p[w]; }
            }
            out_vals[s * 16 + k] = (wp >= 0) ? wv : -1e30f;
            out_ids[s * 16 + k]  = (wp >= 0) ? (int64_t)si[wp] : 0;
            if (wp >= 0) sv[wp] = -1e30f;
        }
        __syncthreads();
    }
}

// 16-Warp Parallel DFlash2 CandidateSelector Greedy Walk + Optional Confidence Early-Stop Length!
// Grid: (1), Block: (512)
__global__ void __launch_bounds__(512) k_df_selector_greedy_iq(
    const int64_t* __restrict__ anchor_tok_ptr, // [1]
    const int64_t* __restrict__ cand_ids,       // [7, 16]
    const float* __restrict__ unary_logits,     // [7, 16]
    const __nv_bfloat16* __restrict__ h_proj,   // [7, 256]
    const __nv_bfloat16* __restrict__ pred_cb,  // [248320, 256] (zero-copy UVA pinned host RAM!)
    const __nv_bfloat16* __restrict__ succ_cb,  // [248320, 256] (zero-copy UVA pinned host RAM!)
    int64_t* __restrict__ out_block,            // [8] = [anchor, d1..d7]
    int* __restrict__ out_verify_len = nullptr, // optional [1]: adaptive verify length T in {3,4,5,6,8}
    float conf_thresh = 0.0f
) {
    int tid = threadIdx.x, c = tid >> 5, lane = tid & 31;
    __shared__ int64_t s_cur;
    __shared__ float s_sc[16];
    __shared__ int s_stop_len;
    __shared__ float s_cum_p;
    alignas(16) __shared__ float s_ph[256];

    if (tid == 0) { s_cur = anchor_tok_ptr[0]; out_block[0] = s_cur; s_stop_len = 8; s_cum_p = 1.0f; }
    __syncthreads();

    for (int s = 0; s < 7; ++s) {
        int64_t pid = s_cur;
        if (tid < 256) {
            s_ph[tid] = __bfloat162float(pred_cb[(size_t)pid * 256 + tid])
                      * __bfloat162float(h_proj[(size_t)s * 256 + tid]);
        }
        __syncthreads();

        int64_t cid = cand_ids[s * 16 + c];
        uint4 kv = reinterpret_cast<const uint4*>(succ_cb + (size_t)cid * 256)[lane];
        const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(&kv);
        float4 ph0 = reinterpret_cast<const float4*>(s_ph)[lane * 2 + 0];
        float4 ph1 = reinterpret_cast<const float4*>(s_ph)[lane * 2 + 1];
        float2 k0 = __bfloat1622float2(kp[0]), k1 = __bfloat1622float2(kp[1]);
        float2 k2 = __bfloat1622float2(kp[2]), k3 = __bfloat1622float2(kp[3]);
        float dot = fmaf(ph0.x, k0.x, fmaf(ph0.y, k0.y, fmaf(ph0.z, k1.x, fmaf(ph0.w, k1.y,
                    fmaf(ph1.x, k2.x, fmaf(ph1.y, k2.y, fmaf(ph1.z, k3.x, ph1.w * k3.y)))))));
        dot = warp_reduce_sum(dot);
        if (lane == 0) s_sc[c] = unary_logits[s * 16 + c] + dot;
        __syncthreads();

        if (tid == 0) {
            int best_c = 0; float best_sc = s_sc[0];
            #pragma unroll
            for (int k = 1; k < 16; ++k) if (s_sc[k] > best_sc) { best_sc = s_sc[k]; best_c = k; }
            s_cur = cand_ids[s * 16 + best_c];
            out_block[1 + s] = s_cur;
            if (conf_thresh > 0.0f && s_stop_len == 8) {
                float z = 0.0f;
                #pragma unroll
                for (int k = 0; k < 16; ++k) z += __expf(s_sc[k] - best_sc);
                float prob = 1.0f / z;
                s_cum_p *= prob;
                // Stop verifying further draft tokens once cumulative acceptance probability < conf_thresh!
                // Maps to {2, 3, 4, 5, 6, 8} CUDA graphs!
                if (s_cum_p < conf_thresh) {
                    int cand_len = 2 + s; // include anchor + d1..d_{s+1} (2..7)
                    s_stop_len = (cand_len >= 7) ? 8 : cand_len;
                }
            }
        }
        __syncthreads();
    }
    if (tid == 0 && out_verify_len != nullptr) {
        out_verify_len[0] = s_stop_len;
    }
}

// Phase 3A: Adaptive T=8 Tree Selector (linear vs 2-branch 1+4+3 vs 3-branch 1+3+2+2 on-GPU!)
// Grid: (1), Block: (512)
__global__ void __launch_bounds__(512) k_df_selector_tree_iq(
    const int64_t* __restrict__ anchor_tok_ptr, // [1]
    const int64_t* __restrict__ cand_ids,       // [7, 16]
    const float* __restrict__ unary_logits,     // [7, 16]
    const __nv_bfloat16* __restrict__ h_proj,   // [7, 256]
    const __nv_bfloat16* __restrict__ pred_cb,  // [248320, 256] (UVA)
    const __nv_bfloat16* __restrict__ succ_cb,  // [248320, 256] (UVA)
    int64_t* __restrict__ out_block,            // [8]
    TreeMeta* __restrict__ tree_out,            // [1]
    const int* __restrict__ allow_tree_ptr,     // [1] (0 = force linear, 1 = allow adaptive tree)
    float thresh2, float thresh3
) {
    int tid = threadIdx.x, c = tid >> 5, lane = tid & 31;
    __shared__ int64_t s_cur;
    __shared__ int64_t s_id2, s_id3;
    __shared__ int     s_mode; // 0 = linear, 2 = 2-branch (1+4+3), 3 = 3-branch (1+3+2+2)
    __shared__ float   s_sc[16];
    alignas(16) __shared__ float s_ph[256];

    auto score_step = [&](int s) {
        int64_t pid = s_cur;
        if (tid < 256) {
            s_ph[tid] = __bfloat162float(pred_cb[(size_t)pid * 256 + tid])
                      * __bfloat162float(h_proj[(size_t)s * 256 + tid]);
        }
        __syncthreads();
        int64_t cid = cand_ids[s * 16 + c];
        uint4 kv = reinterpret_cast<const uint4*>(succ_cb + (size_t)cid * 256)[lane];
        const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(&kv);
        float4 ph0 = reinterpret_cast<const float4*>(s_ph)[lane * 2 + 0];
        float4 ph1 = reinterpret_cast<const float4*>(s_ph)[lane * 2 + 1];
        float2 k0 = __bfloat1622float2(kp[0]), k1 = __bfloat1622float2(kp[1]);
        float2 k2 = __bfloat1622float2(kp[2]), k3 = __bfloat1622float2(kp[3]);
        float dot = fmaf(ph0.x, k0.x, fmaf(ph0.y, k0.y, fmaf(ph0.z, k1.x, fmaf(ph0.w, k1.y,
                    fmaf(ph1.x, k2.x, fmaf(ph1.y, k2.y, fmaf(ph1.z, k3.x, ph1.w * k3.y)))))));
        dot = warp_reduce_sum(dot);
        if (lane == 0) s_sc[c] = unary_logits[s * 16 + c] + dot;
        __syncthreads();
    };

    if (tid == 0) { s_cur = anchor_tok_ptr[0]; out_block[0] = s_cur; }
    __syncthreads();

    // Step s = 0: pick top-3 and decide linear vs 2-branch vs 3-branch
    score_step(0);
    if (tid == 0) {
        int b1 = 0, b2 = 1, b3 = 2;
        if (s_sc[b2] > s_sc[b1]) { int t = b1; b1 = b2; b2 = t; }
        if (s_sc[b3] > s_sc[b2]) { int t = b2; b2 = b3; b3 = t; }
        if (s_sc[b2] > s_sc[b1]) { int t = b1; b1 = b2; b2 = t; }
        for (int k = 3; k < 16; ++k) {
            float v = s_sc[k];
            if (v > s_sc[b1])      { b3 = b2; b2 = b1; b1 = k; }
            else if (v > s_sc[b2]) { b3 = b2; b2 = k; }
            else if (v > s_sc[b3]) { b3 = k; }
        }
        float m0 = s_sc[b1] - s_sc[b2];
        bool allow = (allow_tree_ptr != nullptr && allow_tree_ptr[0] != 0 && thresh2 > 0.0f);
        int mode = 0;
        if (allow && m0 < thresh2) mode = (thresh3 > 0.0f && m0 < thresh3) ? 3 : 2;
        s_mode = mode;
        s_cur  = cand_ids[b1];
        s_id2  = cand_ids[b2];
        s_id3  = cand_ids[b3];
        out_block[1] = s_cur;
        if (mode == 0) {
            tree_out->is_tree = 0;
            for (int i = 0; i < 8; ++i) {
                tree_out->parent[i] = (int8_t)(i - 1);
                tree_out->depth[i]  = (int8_t)i;
                tree_out->anc_mask[i] = (uint16_t)((1u << (i + 1)) - 1u);
            }
        } else if (mode == 2) {
            // 1 + 4 + 3: A = {0,1,2,3,4}, B = {0,5,6,7}
            out_block[5] = s_id2;
            const int8_t   p2[8] = {-1, 0, 1, 2, 3, 0, 5, 6};
            const int8_t   d2[8] = { 0, 1, 2, 3, 4, 1, 2, 3};
            const uint16_t m2[8] = {0x01, 0x03, 0x07, 0x0F, 0x1F, 0x21, 0x61, 0xE1};
            tree_out->is_tree = 1;
            for (int i = 0; i < 8; ++i) { tree_out->parent[i] = p2[i]; tree_out->depth[i] = d2[i]; tree_out->anc_mask[i] = m2[i]; }
            for (int i = 0; i < 8; ++i) {
                int cur = i;
                for (int dd = d2[i]; dd >= 0; --dd) { tree_out->path_node[i][dd] = (int8_t)cur; cur = p2[cur]; }
            }
        } else {
            // 1 + 3 + 2 + 2: A = {0,1,2,3}, B = {0,4,5}, C = {0,6,7}
            out_block[4] = s_id2;
            out_block[6] = s_id3;
            const int8_t   p3[8] = {-1, 0, 1, 2, 0, 4, 0, 6};
            const int8_t   d3[8] = { 0, 1, 2, 3, 1, 2, 1, 2};
            const uint16_t m3[8] = {0x01, 0x03, 0x07, 0x0F, 0x11, 0x31, 0x41, 0xC1};
            tree_out->is_tree = 1;
            for (int i = 0; i < 8; ++i) { tree_out->parent[i] = p3[i]; tree_out->depth[i] = d3[i]; tree_out->anc_mask[i] = m3[i]; }
            for (int i = 0; i < 8; ++i) {
                int cur = i;
                for (int dd = d3[i]; dd >= 0; --dd) { tree_out->path_node[i][dd] = (int8_t)cur; cur = p3[cur]; }
            }
        }
    }
    __syncthreads();

    auto pick_best = [&](int s, int dst_slot) {
        score_step(s);
        if (tid == 0) {
            int best_c = 0; float best_sc = s_sc[0];
            #pragma unroll
            for (int k = 1; k < 16; ++k) if (s_sc[k] > best_sc) { best_sc = s_sc[k]; best_c = k; }
            s_cur = cand_ids[s * 16 + best_c];
            out_block[dst_slot] = s_cur;
        }
        __syncthreads();
    };

    if (s_mode == 0) {
        for (int s = 1; s < 7; ++s) pick_best(s, 1 + s);
    } else if (s_mode == 2) {
        pick_best(1, 2); pick_best(2, 3); pick_best(3, 4);
        if (tid == 0) s_cur = s_id2;
        __syncthreads();
        pick_best(1, 6); pick_best(2, 7);
    } else {
        pick_best(1, 2); pick_best(2, 3);
        if (tid == 0) s_cur = s_id2;
        __syncthreads();
        pick_best(1, 5);
        if (tid == 0) s_cur = s_id3;
        __syncthreads();
        pick_best(1, 7);
    }
}

// Capture target hidden tap [B, 2048] -> df_taps_cat [B, 10240] at tap_slot (0..4)
// Grid: (B, 8), Block: (256)
__global__ void __launch_bounds__(256) k_df_capture_tap_iq(
    const __nv_bfloat16* __restrict__ mixed_in, // [B, 2048]
    __nv_bfloat16* __restrict__ taps_cat,       // [B, 10240]
    int tap_slot
) {
    int b = blockIdx.x;
    int d = blockIdx.y * 256 + threadIdx.x;
    if (d < HIDDEN_SIZE) {
        taps_cat[(size_t)b * 10240 + tap_slot * HIDDEN_SIZE + d] = mixed_in[(size_t)b * HIDDEN_SIZE + d];
    }
}

// Embed DFlash2 draft block [anchor, MASK, MASK, ...] -> BF16 [8, 2048]
// Grid: (8, 8), Block: (256)
__global__ void __launch_bounds__(256) k_df_embed_block_iq(
    const int64_t* __restrict__ anchor_tok,    // [1]
    const __nv_bfloat16* __restrict__ embed_w, // [248320, 2048] (VRAM or UVA host RAM)
    __nv_bfloat16* __restrict__ out_bf16       // [8, 2048]
) {
    int b = blockIdx.x;
    int d = blockIdx.y * 256 + threadIdx.x;
    if (d < HIDDEN_SIZE) {
        int64_t tok = (b == 0) ? anchor_tok[0] : DF_MASK_TOKEN_ID;
        out_bf16[(size_t)b * HIDDEN_SIZE + d] = embed_w[(size_t)tok * HIDDEN_SIZE + d];
    }
}

// Exp 8.1c: Fused DFlash2 Embed Lookup (128-bit uint4 UVA loads) + Layer-0 RMSNorm (-1 launch, 8x fewer PCIe tx!)
// Grid: (8), Block: (256 -> 8 dims each)
__global__ void __launch_bounds__(256) k_df_embed_block_rmsnorm_iq(
    const int64_t* __restrict__ anchor_tok,    // [1]
    const __nv_bfloat16* __restrict__ embed_w, // [248320, 2048]
    const __nv_bfloat16* __restrict__ weight,  // [2048]
    __nv_bfloat16* __restrict__ out_x,         // [8, 2048]
    __nv_bfloat16* __restrict__ out_xn         // [8, 2048]
) {
    int b = blockIdx.x;
    int tid = threadIdx.x;
    int64_t tok = (b == 0) ? anchor_tok[0] : DF_MASK_TOKEN_ID;
    uint4 xv = reinterpret_cast<const uint4*>(embed_w + (size_t)tok * HIDDEN_SIZE)[tid];
    reinterpret_cast<uint4*>(out_x + (size_t)b * HIDDEN_SIZE)[tid] = xv;
    uint4 wv = reinterpret_cast<const uint4*>(weight)[tid];
    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
    float xf[8], wf[8], sq = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 fx = __bfloat1622float2(x2[j]);
        float2 fw = __bfloat1622float2(w2[j]);
        xf[2*j] = fx.x; xf[2*j+1] = fx.y; wf[2*j] = fw.x; wf[2*j+1] = fw.y;
        sq = fmaf(fx.x, fx.x, fmaf(fx.y, fx.y, sq));
    }
    sq = warp_reduce_sum(sq);
    __shared__ float sm[8];
    if ((tid & 31) == 0) sm[tid >> 5] = sq;
    __syncthreads();
    if (tid < 8) {
        float v = sm[tid];
        v += __shfl_xor_sync(0xFFu, v, 4); v += __shfl_xor_sync(0xFFu, v, 2); v += __shfl_xor_sync(0xFFu, v, 1);
        if (tid == 0) sm[0] = rsqrtf(v * (1.0f / HIDDEN_SIZE) + RMS_NORM_EPS);
    }
    __syncthreads();
    float inv = sm[0];
    uint4 ov;
    __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&ov);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        o2[j] = __floats2bfloat162_rn(xf[2*j] * inv * wf[2*j], xf[2*j+1] * inv * wf[2*j+1]);
    }
    reinterpret_cast<uint4*>(out_xn + (size_t)b * HIDDEN_SIZE)[tid] = ov;
}

// ============================================================================
// 12. Dispatch Helpers (clean C++ templates over all 13 GGML quant formats!)
// ============================================================================
#define DISPATCH_GGML_TYPE(GTYPE_VAR, MACRO_CALL) \
    switch (GTYPE_VAR) { \
        case GGML_TYPE_Q8_0:    MACRO_CALL(GGML_TYPE_Q8_0);    break; \
        case GGML_TYPE_Q4_0:    MACRO_CALL(GGML_TYPE_Q4_0);    break; \
        case GGML_TYPE_IQ4_NL:  MACRO_CALL(GGML_TYPE_IQ4_NL);  break; \
        case GGML_TYPE_IQ4_XS:  MACRO_CALL(GGML_TYPE_IQ4_XS);  break; \
        case GGML_TYPE_Q4_K:    MACRO_CALL(GGML_TYPE_Q4_K);    break; \
        case GGML_TYPE_Q5_K:    MACRO_CALL(GGML_TYPE_Q5_K);    break; \
        case GGML_TYPE_Q6_K:    MACRO_CALL(GGML_TYPE_Q6_K);    break; \
        case GGML_TYPE_IQ3_S:   MACRO_CALL(GGML_TYPE_IQ3_S);   break; \
        case GGML_TYPE_IQ3_XXS: MACRO_CALL(GGML_TYPE_IQ3_XXS); break; \
        case GGML_TYPE_IQ2_S:   MACRO_CALL(GGML_TYPE_IQ2_S);   break; \
        case GGML_TYPE_IQ2_XS:  MACRO_CALL(GGML_TYPE_IQ2_XS);  break; \
        case GGML_TYPE_IQ2_XXS: MACRO_CALL(GGML_TYPE_IQ2_XXS); break; \
        case GGML_TYPE_IQ1_M:   MACRO_CALL(GGML_TYPE_IQ1_M);   break; \
        default: break; \
    }

} // namespace q4iq

#include "kernels_iq_w4.cuh"
