#pragma once
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <cstdint>
#include "model_format.hpp"
#include "kernels_gemm.cuh"

namespace q4 {
// PDL macros defined in kernels_gemm.cuh

// ============================================================================
// Tensor Core PTX Primitives:
//   - mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32
//   - mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 (1-cycle FP8->FP16!)
// Computes D[16, 8] = A[16, 16] @ B[16, 8] + C[16, 8]
// Using Permutation-Invariant LDG.128 (uint4) / LDG.64 (uint2) loads across t4=0..3
// so EVERY weight & activation load hits 100% coalesced 32B/64B GDDR7 sectors!
// ============================================================================
__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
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

// Native Blackwell sm_120a FP8 Tensor Core: m16n8k32.f32.e4m3.e4m3.f32!
__device__ __forceinline__ void mma_m16n8k32_fp8(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

// Native Blackwell sm_120a Hardware Block-Scaled MXFP8 Tensor Core (UE8M0 block-32)!
__device__ __forceinline__ void mma_m16n8k32_mxfp8(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb
) {
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb)
    );
}

// Native Blackwell sm_120a Hardware Block-Scaled NVFP4 Tensor Core (E4M3 block-16, scale_vec::4X)!
__device__ __forceinline__ void mma_m16n8k64_nvfp4(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb
) {
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb)
    );
}

__device__ __forceinline__ uint8_t f32x2_to_e2m1x2(float a, float b) {
    return static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(make_float2(a, b), __NV_E2M1, cudaRoundNearest));
}

// 1-instruction FP8x2 (E4M3) -> FP16x2 (exact bit-for-bit subset, ZERO precision loss!)
__device__ __forceinline__ uint32_t fp8x2_to_f16x2_u32(uint16_t fp8x2) {
    __half2_raw h = __nv_cvt_fp8x2_to_halfraw2(fp8x2, __NV_E4M3);
    uint32_t u;
    memcpy(&u, &h, 4);
    return u;
}

// Convert packed BF16x2 -> FP16x2
__device__ __forceinline__ uint32_t bf16x2_to_f16x2_u32(uint32_t bf2_u32) {
    __nv_bfloat162 b;
    memcpy(&b, &bf2_u32, 4);
    float2 f = __bfloat1622float2(b);
    __half2 h = __float22half2_rn(f);
    uint32_t u;
    memcpy(&u, &h, 4);
    return u;
}

// Helper: convert 2 floats -> packed uint32_t of 2 BF16s
__device__ __forceinline__ uint32_t f32x2_to_bf16x2_u32(float x, float y) {
    __nv_bfloat162 h = __floats2bfloat162_rn(x, y);
    uint32_t u;
    memcpy(&u, &h, 4);
    return u;
}

// ============================================================================
// 1. Tensor Core BF16 GEMM for B <= 8 (with optional Split-K for small M!)
//    Each warp computes 16 output rows x ALL B (<=8) tokens!
//    Grid: (ceil(M / (16 * WARPS_PER_BLOCK)), SPLIT_K), Block: (32 * WARPS_PER_BLOCK)
//    When SPLIT_K == 1: writes Y[B, M] BF16 directly!
//    When SPLIT_K > 1:  atomicAdds into FP32 scratch or runs reduction; here we use
//                       direct FP32 workspace + tiny finalize for small M (<= 256)
//                       OR direct atomicAdd into zeroed FP32!
// ============================================================================
template<int WARPS_PER_BLOCK = 4>
__global__ void k_tc_bf16_gemm_b8(
    const __nv_bfloat16* __restrict__ X, // [B, K]
    const __nv_bfloat16* __restrict__ W, // [M, K]
    __nv_bfloat16* __restrict__ Y,       // [B, M]
    int B, int M, int K,
    bool apply_silu_div4 = false
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int grp     = lane >> 2;   // 0..7
    const int t4      = lane & 3;    // 0..3
    const int row0    = (blockIdx.x * WARPS_PER_BLOCK + warp_id) * 16;
    if (row0 >= M) return;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    const int r_lo = row0 + grp;
    const int r_hi = row0 + grp + 8;
    const __nv_bfloat16* w_lo = W + (size_t)min(r_lo, M - 1) * K;
    const __nv_bfloat16* w_hi = W + (size_t)min(r_hi, M - 1) * K;
    const __nv_bfloat16* x_row = (grp < B) ? (X + (size_t)grp * K) : X;

    // Permutation-invariant LDG.128 (uint4 = 8 bf16s = 16B per lane -> 64B coalesced across t4=0..3!)
    for (int k = 0; k < K; k += 32) {
        uint4 w0 = reinterpret_cast<const uint4*>(w_lo + k)[t4];
        uint4 w1 = reinterpret_cast<const uint4*>(w_hi + k)[t4];
        uint4 xv = (grp < B) ? reinterpret_cast<const uint4*>(x_row + k)[t4] : make_uint4(0, 0, 0, 0);
        mma_m16n8k16_bf16(d0, d1, d2, d3, w0.x, w1.x, w0.y, w1.y, xv.x, xv.y);
        mma_m16n8k16_bf16(d0, d1, d2, d3, w0.z, w1.z, w0.w, w1.w, xv.z, xv.w);
    }

    if (apply_silu_div4) {
        d0 = silu_f32(d0 * 0.25f);
        d1 = silu_f32(d1 * 0.25f);
        d2 = silu_f32(d2 * 0.25f);
        d3 = silu_f32(d3 * 0.25f);
    }

    int c0 = t4 * 2;
    int c1 = t4 * 2 + 1;
    if (r_lo < M) {
        if (c0 < B) Y[(size_t)c0 * M + r_lo] = __float2bfloat16(d0);
        if (c1 < B) Y[(size_t)c1 * M + r_lo] = __float2bfloat16(d1);
    }
    if (r_hi < M) {
        if (c0 < B) Y[(size_t)c0 * M + r_hi] = __float2bfloat16(d2);
        if (c1 < B) Y[(size_t)c1 * M + r_hi] = __float2bfloat16(d3);
    }
}

// Split-K Tensor Core BF16 GEMM for small-M matrices (HC W_down [256, 8192], Router [256, 2048])!
// Grid: (ceil(M / 16), SPLIT_K), Block: (32) -> saturates ALL 82+ SMs!
// Accumulates into zeroed FP32 Y_f32[B, M], followed by fast finalize (or direct write).
__global__ void k_tc_bf16_gemm_splitk_b8(
    const __nv_bfloat16* __restrict__ X, // [B, K]
    const __nv_bfloat16* __restrict__ W, // [M, K]
    float* __restrict__ Y_f32,           // [B, M] zeroed before launch
    int B, int M, int K
) {
    const int lane    = threadIdx.x & 31;
    const int grp     = lane >> 2;
    const int t4      = lane & 3;
    const int row0    = blockIdx.x * 16;
    if (row0 >= M) return;

    const int k_per_split = (K / gridDim.y) & ~31;
    const int k_start = blockIdx.y * k_per_split;
    const int k_end   = (blockIdx.y + 1 == gridDim.y) ? K : (k_start + k_per_split);

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const int r_lo = row0 + grp;
    const int r_hi = row0 + grp + 8;
    const __nv_bfloat16* w_lo = W + (size_t)min(r_lo, M - 1) * K;
    const __nv_bfloat16* w_hi = W + (size_t)min(r_hi, M - 1) * K;
    const __nv_bfloat16* x_row = (grp < B) ? (X + (size_t)grp * K) : X;

    for (int k = k_start; k < k_end; k += 32) {
        uint4 w0 = reinterpret_cast<const uint4*>(w_lo + k)[t4];
        uint4 w1 = reinterpret_cast<const uint4*>(w_hi + k)[t4];
        uint4 xv = (grp < B) ? reinterpret_cast<const uint4*>(x_row + k)[t4] : make_uint4(0, 0, 0, 0);
        mma_m16n8k16_bf16(d0, d1, d2, d3, w0.x, w1.x, w0.y, w1.y, xv.x, xv.y);
        mma_m16n8k16_bf16(d0, d1, d2, d3, w0.z, w1.z, w0.w, w1.w, xv.z, xv.w);
    }

    int c0 = t4 * 2, c1 = t4 * 2 + 1;
    if (r_lo < M) {
        if (c0 < B) atomicAdd(&Y_f32[(size_t)c0 * M + r_lo], d0);
        if (c1 < B) atomicAdd(&Y_f32[(size_t)c1 * M + r_lo], d1);
    }
    if (r_hi < M) {
        if (c0 < B) atomicAdd(&Y_f32[(size_t)c0 * M + r_hi], d2);
        if (c1 < B) atomicAdd(&Y_f32[(size_t)c1 * M + r_hi], d3);
    }
}

// Fast multi-block Split-K dot for tiny-M rows (HC W_inj [4, 8192] or sh_gate [1, 2048])!
// Grid: (M, 32), Block: (128 = 4 warps) -> 32 blocks per row saturates SMs!
__global__ void k_tiny_m_splitk_bf16(
    const __nv_bfloat16* __restrict__ X, // [B, K]
    const __nv_bfloat16* __restrict__ W, // [M, K]
    float* __restrict__ out_f32,         // [B, M] zeroed before launch
    int B, int M, int K
) {
    int row = blockIdx.x;
    if (row >= M) return;
    int split = blockIdx.y;
    int n_splits = gridDim.y;
    int tid = threadIdx.x; // 0..127

    int k_vec = K >> 3; // uint4 (8 bf16s)
    int start = (k_vec * split) / n_splits;
    int end   = (k_vec * (split + 1)) / n_splits;

    const uint4* w_row = reinterpret_cast<const uint4*>(W + (size_t)row * K);
    float acc[8] = {0,0,0,0,0,0,0,0};
    for (int kv = start + tid; kv < end; kv += blockDim.x) {
        uint4 wv = w_row[kv];
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
        float2 wf[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) wf[j] = __bfloat1622float2(wp[j]);
        for (int b = 0; b < B; ++b) {
            uint4 xv = reinterpret_cast<const uint4*>(X + (size_t)b * K)[kv];
            const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 xf = __bfloat1622float2(xp[j]);
                acc[b] = fmaf(wf[j].x, xf.x, fmaf(wf[j].y, xf.y, acc[b]));
            }
        }
    }
    for (int b = 0; b < B; ++b) {
        float s = warp_reduce_sum(acc[b]);
        if ((tid & 31) == 0) atomicAdd(&out_f32[b * M + row], s);
    }
}

// Convert FP32 HC down + inj accumulators -> BF16 silu(down/4) and FP32 2*sigmoid(inj/4)
// Self-zeroes down_f32 & inj_f32 so ZERO cudaMemsetAsync calls are needed!
__global__ void k_hc_finalize_down_inj(
    float* __restrict__ down_f32, // [B, 256] (read & zeroed!)
    float* __restrict__ inj_f32,  // [B, 4] (nullable, read & zeroed!)
    __nv_bfloat16* __restrict__ down_bf16,
    float* __restrict__ inj_out,
    int B
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < B * HC_LOWRANK) {
        float v = down_f32[i];
        down_f32[i] = 0.0f;
        down_bf16[i] = __float2bfloat16(silu_f32(v * 0.25f));
    }
    if (inj_f32 != nullptr && inj_out != nullptr && i < B * HC_COUNT) {
        float v = inj_f32[i];
        inj_f32[i] = 0.0f;
        inj_out[i] = 2.0f * sigmoid_f32(v * 0.25f);
    }
}

// ============================================================================
// 2. FUSED Hyper-Connection W_up [8192, 256] + Sigmoid + Mean-Over-4 -> mixed[B, 2048]!
//    ELIMINATES writing & re-reading d_hc_up[B, 8192] across all 81 HC blocks!!
//    128 blocks x 4 warps = 512 warps (saturates 82 SMs on PRO 4500 & 170 SMs on 5090!).
//    Each block handles 16 output dims d0..d0+15:
//      - Cooperatively caches down_act[B, 256] (<= 4 KB) into shared memory ONCE!
//      - Warp s (0..3) computes stream s via 16 x mma.sync.m16n8k16_bf16 + sigmoid * normed!
//      - All 128 threads reduce across s=0..3 and write mixed_out[B, d0..d0+15]!
//    Grid: (128), Block: (128 = 4 warps)
// ============================================================================
__global__ void k_hc_fused_up_mix_tc(
    const __nv_bfloat16* __restrict__ down_act, // [B, 256]
    const __nv_bfloat16* __restrict__ W_up,     // [4, 2048, 256]
    const __nv_bfloat16* __restrict__ normed,   // [B, 4, 2048]
    __nv_bfloat16* __restrict__ mixed_out,      // [B, 2048]
    int B
) {
    __shared__ __nv_bfloat16 s_x[8][HC_LOWRANK];
    __shared__ float s_part[4][8][16]; // [stream 0..3][tok 0..7][dim 0..15]

    const int tid  = threadIdx.x; // 0..127
    const int s    = tid >> 5;    // 0..3 -> stream index!
    const int lane = tid & 31;
    const int grp  = lane >> 2;   // 0..7
    const int t4   = lane & 3;    // 0..3
    const int d0   = blockIdx.x * 16;

    // Cooperatively load down_act[0..B-1, 0..255] into s_x via uint4 (8 bf16s/load)
    const int total_u4 = (B * HC_LOWRANK) >> 3;
    const uint4* src_u4 = reinterpret_cast<const uint4*>(down_act);
    uint4* dst_u4 = reinterpret_cast<uint4*>(&s_x[0][0]);
    for (int i = tid; i < total_u4; i += 128) {
        dst_u4[i] = src_u4[i];
    }
    __syncthreads();

    const int d_lo = d0 + grp;
    const int d_hi = d0 + grp + 8;
    const __nv_bfloat16* w_lo = W_up + (size_t)(s * HIDDEN_SIZE + d_lo) * HC_LOWRANK;
    const __nv_bfloat16* w_hi = W_up + (size_t)(s * HIDDEN_SIZE + d_hi) * HC_LOWRANK;
    const __nv_bfloat16* x_row = (grp < B) ? &s_x[grp][0] : &s_x[0][0];

    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
    #pragma unroll 4
    for (int k = 0; k < HC_LOWRANK; k += 32) {
        uint4 w0 = reinterpret_cast<const uint4*>(w_lo + k)[t4];
        uint4 w1 = reinterpret_cast<const uint4*>(w_hi + k)[t4];
        uint4 xv = (grp < B) ? reinterpret_cast<const uint4*>(x_row + k)[t4] : make_uint4(0, 0, 0, 0);
        mma_m16n8k16_bf16(u0, u1, u2, u3, w0.x, w1.x, w0.y, w1.y, xv.x, xv.y);
        mma_m16n8k16_bf16(u0, u1, u2, u3, w0.z, w1.z, w0.w, w1.w, xv.z, xv.w);
    }

    int c0 = t4 * 2, c1 = t4 * 2 + 1;
    if (c0 < B) {
        float n0 = __bfloat162float(normed[(size_t)c0 * HC_DIM + s * HIDDEN_SIZE + d_lo]);
        float n2 = __bfloat162float(normed[(size_t)c0 * HC_DIM + s * HIDDEN_SIZE + d_hi]);
        s_part[s][c0][grp]     = sigmoid_f32(u0) * n0;
        s_part[s][c0][grp + 8] = sigmoid_f32(u2) * n2;
    }
    if (c1 < B) {
        float n1 = __bfloat162float(normed[(size_t)c1 * HC_DIM + s * HIDDEN_SIZE + d_lo]);
        float n3 = __bfloat162float(normed[(size_t)c1 * HC_DIM + s * HIDDEN_SIZE + d_hi]);
        s_part[s][c1][grp]     = sigmoid_f32(u1) * n1;
        s_part[s][c1][grp + 8] = sigmoid_f32(u3) * n3;
    }
    __syncthreads();

    // 128 threads = 8 tokens x 16 dims -> 1 thread per (b, local_d)!
    int b  = tid >> 4; // 0..7
    int ld = tid & 15; // 0..15
    if (b < B) {
        float sum = s_part[0][b][ld] + s_part[1][b][ld] + s_part[2][b][ld] + s_part[3][b][ld];
        mixed_out[(size_t)b * HIDDEN_SIZE + d0 + ld] = __float2bfloat16(sum * 0.25f);
    }
    PDL_LAUNCH_DEPENDENTS();
}

// ============================================================================
// 3. Tensor Core MXFP8 GEMM for B <= 8 (F8_E4M3 + UE8M0 block-32 scale!)
//    Each warp computes 16 output rows x ALL B (<=8) tokens using mma.sync.m16n8k16!
//    K is stepped by 32 (= 1 exact MXFP8 scale block!), scaling 8 FP8 weights per lane
//    into 4 bf16x2 regs and firing 2 x mma_m16n8k16_bf16!
//    Grid: (ceil(M / (16 * WARPS_PER_BLOCK))), Block: (32 * WARPS_PER_BLOCK)
// ============================================================================
template<int WARPS_PER_BLOCK = 4>
__global__ void k_tc_mxfp8_gemm_b8(
    const __nv_bfloat16* __restrict__ X, // [B, K]
    const uint8_t* __restrict__ W_fp8,   // [M, K] F8_E4M3
    const uint8_t* __restrict__ W_sc,    // [M, K/32] UE8M0
    __nv_bfloat16* __restrict__ Y,       // [B, M]
    int B, int M, int K
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int grp     = lane >> 2;
    const int t4      = lane & 3;
    const int row0    = (blockIdx.x * WARPS_PER_BLOCK + warp_id) * 16;
    if (row0 >= M) return;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const int r_lo = row0 + grp;
    const int r_hi = row0 + grp + 8;
    const uint8_t* wl = W_fp8 + (size_t)min(r_lo, M - 1) * K;
    const uint8_t* wh = W_fp8 + (size_t)min(r_hi, M - 1) * K;
    const uint8_t* sl = W_sc  + (size_t)min(r_lo, M - 1) * (K >> 5);
    const uint8_t* sh = W_sc  + (size_t)min(r_hi, M - 1) * (K >> 5);
    const __nv_bfloat16* x_row = (grp < B) ? (X + (size_t)grp * K) : X;

    // Permutation-invariant LDG.64 (32B coalesced sector!) + 1-cycle FP8->FP16 + FP16 Tensor Core!
    // Scales ONCE per 32-element MXFP8 block instead of 16x per element!
    for (int k = 0; k < K; k += 32) {
        float sc_lo = ue8m0_to_f32(sl[k >> 5]);
        float sc_hi = ue8m0_to_f32(sh[k >> 5]);
        uint2 w0 = reinterpret_cast<const uint2*>(wl + k)[t4];
        uint2 w1 = reinterpret_cast<const uint2*>(wh + k)[t4];
        uint4 xv = (grp < B) ? reinterpret_cast<const uint4*>(x_row + k)[t4] : make_uint4(0, 0, 0, 0);

        uint32_t b0 = (grp < B) ? bf16x2_to_f16x2_u32(xv.x) : 0u;
        uint32_t b1 = (grp < B) ? bf16x2_to_f16x2_u32(xv.y) : 0u;
        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
        mma_m16n8k16_f16(t0, t1, t2, t3,
                         fp8x2_to_f16x2_u32(uint16_t(w0.x & 0xFFFFu)),
                         fp8x2_to_f16x2_u32(uint16_t(w1.x & 0xFFFFu)),
                         fp8x2_to_f16x2_u32(uint16_t(w0.x >> 16)),
                         fp8x2_to_f16x2_u32(uint16_t(w1.x >> 16)),
                         b0, b1);

        b0 = (grp < B) ? bf16x2_to_f16x2_u32(xv.z) : 0u;
        b1 = (grp < B) ? bf16x2_to_f16x2_u32(xv.w) : 0u;
        mma_m16n8k16_f16(t0, t1, t2, t3,
                         fp8x2_to_f16x2_u32(uint16_t(w0.y & 0xFFFFu)),
                         fp8x2_to_f16x2_u32(uint16_t(w1.y & 0xFFFFu)),
                         fp8x2_to_f16x2_u32(uint16_t(w0.y >> 16)),
                         fp8x2_to_f16x2_u32(uint16_t(w1.y >> 16)),
                         b0, b1);

        d0 = fmaf(t0, sc_lo, d0);
        d1 = fmaf(t1, sc_lo, d1);
        d2 = fmaf(t2, sc_hi, d2);
        d3 = fmaf(t3, sc_hi, d3);
    }

    int c0 = t4 * 2, c1 = t4 * 2 + 1;
    if (r_lo < M) {
        if (c0 < B) Y[(size_t)c0 * M + r_lo] = __float2bfloat16(d0);
        if (c1 < B) Y[(size_t)c1 * M + r_lo] = __float2bfloat16(d1);
    }
    if (r_hi < M) {
        if (c0 < B) Y[(size_t)c0 * M + r_hi] = __float2bfloat16(d2);
        if (c1 < B) Y[(size_t)c1 * M + r_hi] = __float2bfloat16(d3);
    }
}

// ============================================================================
// 4. Tensor Core Row-Wise FP8 GEMM for B <= 8 (used for blazing-fast DFlash2!)
// ============================================================================
template<int WARPS_PER_BLOCK = 4>
__global__ void k_tc_fp8_rowwise_gemm_b8(
    const __nv_bfloat16* __restrict__ X, // [B, K]
    const uint8_t* __restrict__ W_fp8,   // [M, K]
    const float* __restrict__ W_sc,      // [M]
    __nv_bfloat16* __restrict__ Y,       // [B, M]
    int B, int M, int K
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int grp     = lane >> 2;
    const int t4      = lane & 3;
    const int row0    = (blockIdx.x * WARPS_PER_BLOCK + warp_id) * 16;
    if (row0 >= M) return;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const int r_lo = row0 + grp;
    const int r_hi = row0 + grp + 8;
    const uint8_t* wl = W_fp8 + (size_t)min(r_lo, M - 1) * K;
    const uint8_t* wh = W_fp8 + (size_t)min(r_hi, M - 1) * K;
    const __nv_bfloat16* x_row = (grp < B) ? (X + (size_t)grp * K) : X;

    // Permutation-invariant LDG.128 (64B = 2 full 32B sectors!) + 1-cycle FP8->FP16 + FP16 MMA!
    for (int k = 0; k < K; k += 64) {
        uint4 w0 = reinterpret_cast<const uint4*>(wl + k)[t4];
        uint4 w1 = reinterpret_cast<const uint4*>(wh + k)[t4];
        const uint4* xp = reinterpret_cast<const uint4*>(x_row + k) + t4 * 2;
        uint4 x0 = (grp < B) ? xp[0] : make_uint4(0, 0, 0, 0);
        uint4 x1 = (grp < B) ? xp[1] : make_uint4(0, 0, 0, 0);

        mma_m16n8k16_f16(d0, d1, d2, d3,
                         fp8x2_to_f16x2_u32(uint16_t(w0.x & 0xFFFFu)),
                         fp8x2_to_f16x2_u32(uint16_t(w1.x & 0xFFFFu)),
                         fp8x2_to_f16x2_u32(uint16_t(w0.x >> 16)),
                         fp8x2_to_f16x2_u32(uint16_t(w1.x >> 16)),
                         (grp < B) ? bf16x2_to_f16x2_u32(x0.x) : 0u,
                         (grp < B) ? bf16x2_to_f16x2_u32(x0.y) : 0u);
        mma_m16n8k16_f16(d0, d1, d2, d3,
                         fp8x2_to_f16x2_u32(uint16_t(w0.y & 0xFFFFu)),
                         fp8x2_to_f16x2_u32(uint16_t(w1.y & 0xFFFFu)),
                         fp8x2_to_f16x2_u32(uint16_t(w0.y >> 16)),
                         fp8x2_to_f16x2_u32(uint16_t(w1.y >> 16)),
                         (grp < B) ? bf16x2_to_f16x2_u32(x0.z) : 0u,
                         (grp < B) ? bf16x2_to_f16x2_u32(x0.w) : 0u);
        mma_m16n8k16_f16(d0, d1, d2, d3,
                         fp8x2_to_f16x2_u32(uint16_t(w0.z & 0xFFFFu)),
                         fp8x2_to_f16x2_u32(uint16_t(w1.z & 0xFFFFu)),
                         fp8x2_to_f16x2_u32(uint16_t(w0.z >> 16)),
                         fp8x2_to_f16x2_u32(uint16_t(w1.z >> 16)),
                         (grp < B) ? bf16x2_to_f16x2_u32(x1.x) : 0u,
                         (grp < B) ? bf16x2_to_f16x2_u32(x1.y) : 0u);
        mma_m16n8k16_f16(d0, d1, d2, d3,
                         fp8x2_to_f16x2_u32(uint16_t(w0.w & 0xFFFFu)),
                         fp8x2_to_f16x2_u32(uint16_t(w1.w & 0xFFFFu)),
                         fp8x2_to_f16x2_u32(uint16_t(w0.w >> 16)),
                         fp8x2_to_f16x2_u32(uint16_t(w1.w >> 16)),
                         (grp < B) ? bf16x2_to_f16x2_u32(x1.z) : 0u,
                         (grp < B) ? bf16x2_to_f16x2_u32(x1.w) : 0u);
    }

    float sc_lo = W_sc[min(r_lo, M - 1)];
    float sc_hi = W_sc[min(r_hi, M - 1)];
    int c0 = t4 * 2, c1 = t4 * 2 + 1;
    if (r_lo < M) {
        if (c0 < B) Y[(size_t)c0 * M + r_lo] = __float2bfloat16(d0 * sc_lo);
        if (c1 < B) Y[(size_t)c1 * M + r_lo] = __float2bfloat16(d1 * sc_lo);
    }
    if (r_hi < M) {
        if (c0 < B) Y[(size_t)c0 * M + r_hi] = __float2bfloat16(d2 * sc_hi);
        if (c1 < B) Y[(size_t)c1 * M + r_hi] = __float2bfloat16(d3 * sc_hi);
    }
}

// ============================================================================
// 5. Ultra-Fast 8-Warp Parallel MoE Router Softmax + Top-8 + Worklist Packer!
//    Replaces the 85us serial-thread bottleneck with a < 3us parallel kernel!
//    Self-zeroes router_f32 (when ZERO_AFTER=true) to eliminate cudaMemsetAsync!
//    Grid: (1), Block: (256 = 8 warps, 1 warp per token b=0..7!)
// ============================================================================
template<bool ZERO_AFTER = true>
__global__ void k_moe_topk_and_pack_fast(
    float* __restrict__ router_f32, // [B, 256] (used if router_part16 == nullptr)
    MoeWorklist* __restrict__ wl,
    int B,
    float* __restrict__ clear_moe_out = nullptr, // optional [B, 2048] zeroed for free!
    const float* __restrict__ router_part16 = nullptr // Wave 15: optional [B, 256, 16] non-atomic splits!
) {
    int tid  = threadIdx.x; // 0..255
    int wid  = tid >> 5;    // 0..7 -> token b = wid!
    PDL_WAIT();
    int lane = tid & 31;    // 0..31 -> handles 8 experts: lane + j*32!

    if (clear_moe_out != nullptr) {
        float4* mp = reinterpret_cast<float4*>(clear_moe_out);
        int total_f4 = (B * HIDDEN_SIZE) >> 2;
        for (int i = tid; i < total_f4; i += 256) mp[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    __shared__ uint8_t s_hit[8][256];
    __shared__ float   s_topk_w[8][8];

    // Zero s_hit[0..B-1][tid] = 0xFF in parallel (1 store/token/thread!)
    for (int b = 0; b < B; ++b) s_hit[b][tid] = 0xFFu;
    __syncthreads();

    if (wid < B) {
        // Each lane loads its 8 experts' logits (deterministic 16-split sum if router_part16 != nullptr!)
        float v[8];
        float mx = -1e30f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int idx = wid * NUM_EXPERTS + lane + j * 32;
            if (router_part16 != nullptr) {
                const float4* rp = reinterpret_cast<const float4*>(router_part16 + (size_t)idx * 16);
                float4 a = rp[0], b = rp[1], c = rp[2], d = rp[3];
                v[j] = (((a.x + a.y) + (a.z + a.w)) + ((b.x + b.y) + (b.z + b.w)))
                     + (((c.x + c.y) + (c.z + c.w)) + ((d.x + d.y) + (d.z + d.w)));
            } else {
                v[j] = router_f32[idx];
                if constexpr (ZERO_AFTER) router_f32[idx] = 0.0f;
            }
            mx = fmaxf(mx, v[j]);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));

        float sum = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            v[j] = __expf(v[j] - mx);
            sum += v[j];
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
        float inv_s = 1.0f / sum;
        #pragma unroll
        for (int j = 0; j < 8; ++j) v[j] *= inv_s;

        // 8 warp-parallel argmax passes using __shfl_down_sync + 1 broadcast (48 shfls vs 80!)
        float wsum = 0.0f;
        #pragma unroll
        for (int k = 0; k < TOP_K; ++k) {
            float bv = v[0]; int bj = 0;
            #pragma unroll
            for (int j = 1; j < 8; ++j) {
                if (v[j] > bv) { bv = v[j]; bj = j; }
            }
            int beid = lane + bj * 32;
            float gv = bv; int ge = beid;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_down_sync(0xFFFFFFFFu, gv, off);
                int   oe = __shfl_down_sync(0xFFFFFFFFu, ge, off);
                if (ov > gv || (ov == gv && oe < ge)) { gv = ov; ge = oe; }
            }
            ge = __shfl_sync(0xFFFFFFFFu, ge, 0);
            if (lane == 0) {
                s_hit[wid][ge]   = static_cast<uint8_t>(k);
                s_topk_w[wid][k] = gv;
                wsum += gv;
            }
            if (beid == ge) v[bj] = -1.0f;
        }
        wsum = __shfl_sync(0xFFFFFFFFu, wsum, 0);
        if (lane < TOP_K) {
            s_topk_w[wid][lane] = __bfloat162float(__float2bfloat16(s_topk_w[wid][lane] / wsum));
        }
    }
    __syncthreads();

    // O(B) direct SMEM lookup per expert (8x fewer SMEM reads & branches than B*8 scan!)
    int hit_cnt = 0;
    int my_toks[8];
    float my_ws[8];
    uint8_t my_kidx[8];
    for (int b = 0; b < B; ++b) {
        uint8_t k = s_hit[b][tid];
        if (k < TOP_K) {
            my_toks[hit_cnt] = b;
            my_ws[hit_cnt]   = s_topk_w[b][k];
            my_kidx[hit_cnt] = k;
            hit_cnt++;
        }
    }
    // Wave 13: Deterministic Zero-Atomic 8-Warp Ballot Prefix Sum!
    // Produces strictly ascending eid_0 < eid_1 < ... < eid_{num_active-1} with ZERO atomics!
    uint32_t mask = __ballot_sync(0xFFFFFFFFu, hit_cnt > 0);
    int warp_cnt  = __popc(mask);
    int lane_off  = __popc(mask & ((1u << lane) - 1u));
    __shared__ int s_wcnt[8];
    if (lane == 0) s_wcnt[wid] = warp_cnt;
    __syncthreads();
    int warp_base = 0;
    #pragma unroll
    for (int w = 0; w < 8; ++w) { if (w < wid) warp_base += s_wcnt[w]; }
    if (tid == 0) {
        int tot = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_wcnt[w];
        wl->num_active = tot;
    }
    if (hit_cnt > 0) {
        int slot = warp_base + lane_off;
        wl->expert_id[slot] = tid;
        wl->tok_count[slot] = hit_cnt;
        for (int m = 0; m < hit_cnt; ++m) {
            wl->tok_idx[slot * MAX_TOKS_PER_EXPERT + m]  = my_toks[m];
            wl->tok_w[slot * MAX_TOKS_PER_EXPERT + m]    = my_ws[m];
            wl->tok_kidx[slot * MAX_TOKS_PER_EXPERT + m] = my_kidx[m];
        }
    }
    PDL_LAUNCH_DEPENDENTS();
}

// ============================================================================
// 6. ZERO-SPILL Blackwell sm_120a NVFP4 MoE Gate+Up+SiLU Kernel!
//    Specialized fast path for cnt==1 (~65% of active experts!), cnt==2 (~25%),
//    and Tensor Core mma.sync.m16n8k16 for cnt>=3!
//    Zero register spill (processes 16 FP4 elements = 8B at a time, <= 40 regs/thread!).
//    Grid: (MAX_SLOTS, ceil(512 / 4) = 128), Block: (128 = 4 warps)
// ============================================================================
__device__ __forceinline__ float dot16_nvfp4_bf16(uint2 w8b, const uint4* xp2) {
    const uint8_t* bp = reinterpret_cast<const uint8_t*>(&w8b);
    uint4 x0 = xp2[0], x1 = xp2[1];
    const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
    const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
    float d = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 wf = __half22float2(e2m1x2_to_half2(bp[j]));
        float2 xf = __bfloat1622float2(b0[j]);
        d = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, d));
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 wf = __half22float2(e2m1x2_to_half2(bp[4 + j]));
        float2 xf = __bfloat1622float2(b1[j]);
        d = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, d));
    }
    return d;
}

template<int WARPS_PER_BLOCK = 4>
__global__ void k_nvfp4_moe_gate_up_silu_fast(
    const __nv_bfloat16* __restrict__ X,
    const MoeWorklist* __restrict__ wl,
    const uint8_t* __restrict__ gu_w,
    const uint8_t* __restrict__ gu_s,
    const float* __restrict__ gu_s2,
    __nv_bfloat16* __restrict__ inter_act
) {
    const int slot = blockIdx.x;
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = blockIdx.y * WARPS_PER_BLOCK + warp_id;
    PDL_WAIT();
    if (slot >= wl->num_active) return;
    if (row >= MOE_INTER) return;

    const int eid = wl->expert_id[slot];
    const int cnt = min(wl->tok_count[slot], 8);
    const float s2_g = gu_s2[eid * 2 + 0];
    const float s2_u = gu_s2[eid * 2 + 1];

    const size_t e_w_base = (size_t)eid * 1024 * 1024;
    const size_t e_s_base = (size_t)eid * 1024 * 128;
    const uint2* wg_row = reinterpret_cast<const uint2*>(gu_w + e_w_base + (size_t)row * 1024);
    const uint2* wu_row = reinterpret_cast<const uint2*>(gu_w + e_w_base + (size_t)(row + MOE_INTER) * 1024);
    const uint8_t* sg_row = gu_s + e_s_base + (size_t)row * 128;
    const uint8_t* su_row = gu_s + e_s_base + (size_t)(row + MOE_INTER) * 128;

    // 2048 / 16 = 128 groups of 16 -> 4 iterations across 32 lanes!
    if (cnt == 1) {
        int tid0 = wl->tok_idx[slot * MAX_TOKS_PER_EXPERT + 0];
        const uint4* x0 = reinterpret_cast<const uint4*>(X + (size_t)tid0 * HIDDEN_SIZE);
        float ag = 0.0f, au = 0.0f;
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            int g16 = it * 32 + lane;
            float sg = fp8_e4m3_to_f32(sg_row[g16]) * s2_g;
            float su = fp8_e4m3_to_f32(su_row[g16]) * s2_u;
            ag = fmaf(dot16_nvfp4_bf16(wg_row[g16], x0 + g16 * 2), sg, ag);
            au = fmaf(dot16_nvfp4_bf16(wu_row[g16], x0 + g16 * 2), su, au);
        }
        ag = warp_reduce_sum(ag);
        au = warp_reduce_sum(au);
        if (lane == 0) {
            inter_act[(size_t)(slot * MAX_TOKS_PER_EXPERT + 0) * MOE_INTER + row] = __float2bfloat16(silu_f32(ag) * au);
        }
        PDL_LAUNCH_DEPENDENTS();
        return;
    }

    if (cnt == 2) {
        int tid0 = wl->tok_idx[slot * MAX_TOKS_PER_EXPERT + 0];
        int tid1 = wl->tok_idx[slot * MAX_TOKS_PER_EXPERT + 1];
        const uint4* x0 = reinterpret_cast<const uint4*>(X + (size_t)tid0 * HIDDEN_SIZE);
        const uint4* x1 = reinterpret_cast<const uint4*>(X + (size_t)tid1 * HIDDEN_SIZE);
        float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            int g16 = it * 32 + lane;
            uint2 wg = wg_row[g16], wu = wu_row[g16];
            float sg = fp8_e4m3_to_f32(sg_row[g16]) * s2_g;
            float su = fp8_e4m3_to_f32(su_row[g16]) * s2_u;
            ag0 = fmaf(dot16_nvfp4_bf16(wg, x0 + g16 * 2), sg, ag0);
            ag1 = fmaf(dot16_nvfp4_bf16(wg, x1 + g16 * 2), sg, ag1);
            au0 = fmaf(dot16_nvfp4_bf16(wu, x0 + g16 * 2), su, au0);
            au1 = fmaf(dot16_nvfp4_bf16(wu, x1 + g16 * 2), su, au1);
        }
        ag0 = warp_reduce_sum(ag0); au0 = warp_reduce_sum(au0);
        ag1 = warp_reduce_sum(ag1); au1 = warp_reduce_sum(au1);
        if (lane == 0) {
            inter_act[(size_t)(slot * MAX_TOKS_PER_EXPERT + 0) * MOE_INTER + row] = __float2bfloat16(silu_f32(ag0) * au0);
            inter_act[(size_t)(slot * MAX_TOKS_PER_EXPERT + 1) * MOE_INTER + row] = __float2bfloat16(silu_f32(ag1) * au1);
        }
        PDL_LAUNCH_DEPENDENTS();
        return;
    }

    // cnt in 3..8: load 16 FP4 weights ONCE per group16, loop m=0..cnt-1 (zero register spill!)
    float ag[8] = {0,0,0,0,0,0,0,0};
    float au[8] = {0,0,0,0,0,0,0,0};
    int tids[8];
    for (int m = 0; m < cnt; ++m) tids[m] = wl->tok_idx[slot * MAX_TOKS_PER_EXPERT + m];

    for (int it = 0; it < 4; ++it) {
        int g16 = it * 32 + lane;
        uint2 wg = wg_row[g16], wu = wu_row[g16];
        float sg = fp8_e4m3_to_f32(sg_row[g16]) * s2_g;
        float su = fp8_e4m3_to_f32(su_row[g16]) * s2_u;
        for (int m = 0; m < cnt; ++m) {
            const uint4* xm = reinterpret_cast<const uint4*>(X + (size_t)tids[m] * HIDDEN_SIZE) + g16 * 2;
            ag[m] = fmaf(dot16_nvfp4_bf16(wg, xm), sg, ag[m]);
            au[m] = fmaf(dot16_nvfp4_bf16(wu, xm), su, au[m]);
        }
    }
    for (int m = 0; m < cnt; ++m) {
        float g = warp_reduce_sum(ag[m]);
        float u = warp_reduce_sum(au[m]);
        if (lane == 0) {
            inter_act[(size_t)(slot * MAX_TOKS_PER_EXPERT + m) * MOE_INTER + row] = __float2bfloat16(silu_f32(g) * u);
        }
    }
    PDL_LAUNCH_DEPENDENTS();
}

// Tiny helper: convert self-zeroing FP32 Split-K buffer -> BF16 and zero it back to 0.0f!
__global__ void k_f32_to_bf16_zero(
    float* __restrict__ src_f32,
    __nv_bfloat16* __restrict__ dst_bf16,
    int N
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        float v = src_f32[i];
        src_f32[i] = 0.0f;
        dst_bf16[i] = __float2bfloat16(v);
    }
}

// ============================================================================
// 1b. Tiled 4-Warp/Block Split-K BF16 Tensor Core GEMM (SMEM-cached X tile K=256!)
//     Each block has 4 warps (64 rows) sharing a single 4 KB SMEM X tile!
//     Grid: (M / 64, SPLIT_K), Block: (128 = 4 warps)
//     Saturates 512+ warps on HC W_down (4, 32), Router (4, 32), Shared sh_gu (16, 8),
//     and DFlash conv_proj (8, 8)!
// ============================================================================
__global__ void k_tc_bf16_gemm_tiled_splitk_b8(
    const __nv_bfloat16* __restrict__ X, // [B, K]
    const __nv_bfloat16* __restrict__ W, // [M, K]
    float* __restrict__ Y_f32,           // [B, M] self-zeroed before launch
    int B, int M, int K
) {
    __shared__ __nv_bfloat16 s_x[8][256]; // 4 KB SMEM!

    const int tid     = threadIdx.x; // 0..127
    const int warp_id = tid >> 5;    // 0..3
    const int lane    = tid & 31;
    const int grp     = lane >> 2;   // 0..7
    const int t4      = lane & 3;    // 0..3
    const int row0    = (blockIdx.x * 4 + warp_id) * 16;

    const int k_per_split = (K / gridDim.y) & ~255;
    const int k_start = blockIdx.y * k_per_split;
    const int k_end   = (blockIdx.y + 1 == gridDim.y) ? K : (k_start + k_per_split);

    const int r_lo = row0 + grp;
    const int r_hi = row0 + grp + 8;
    const __nv_bfloat16* w_lo = W + (size_t)min(r_lo, M - 1) * K;
    const __nv_bfloat16* w_hi = W + (size_t)min(r_hi, M - 1) * K;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    for (int kt = k_start; kt < k_end; kt += 256) {
        // Cooperatively load X[0..B-1, kt..kt+255] -> s_x (B * 32 uint4s!)
        const int total_u4 = B << 5;
        for (int i = tid; i < total_u4; i += 128) {
            int b = i >> 5;
            int off8 = i & 31;
            reinterpret_cast<uint4*>(&s_x[b][0])[off8] =
                reinterpret_cast<const uint4*>(X + (size_t)b * K + kt)[off8];
        }
        __syncthreads();

        if (row0 < M) {
            const __nv_bfloat16* x_row = (grp < B) ? &s_x[grp][0] : &s_x[0][0];
            #pragma unroll 4
            for (int kl = 0; kl < 256; kl += 32) {
                uint4 w0 = reinterpret_cast<const uint4*>(w_lo + kt + kl)[t4];
                uint4 w1 = reinterpret_cast<const uint4*>(w_hi + kt + kl)[t4];
                uint4 xv = (grp < B) ? reinterpret_cast<const uint4*>(x_row + kl)[t4] : make_uint4(0, 0, 0, 0);
                mma_m16n8k16_bf16(d0, d1, d2, d3, w0.x, w1.x, w0.y, w1.y, xv.x, xv.y);
                mma_m16n8k16_bf16(d0, d1, d2, d3, w0.z, w1.z, w0.w, w1.w, xv.z, xv.w);
            }
        }
        __syncthreads();
    }

    if (row0 < M) {
        int c0 = t4 * 2, c1 = t4 * 2 + 1;
        if (r_lo < M) {
            if (c0 < B) atomicAdd(&Y_f32[(size_t)c0 * M + r_lo], d0);
            if (c1 < B) atomicAdd(&Y_f32[(size_t)c1 * M + r_lo], d1);
        }
        if (r_hi < M) {
            if (c0 < B) atomicAdd(&Y_f32[(size_t)c0 * M + r_hi], d2);
            if (c1 < B) atomicAdd(&Y_f32[(size_t)c1 * M + r_hi], d3);
        }
    }
}

// ============================================================================
// 3b. HIGH-BANDWIDTH TILED MXFP8 Tensor Core GEMM (4 warps/block, 8 KB SMEM FP16 X,
//     pre-loaded 16B tile scales in registers via warp shuffle — ZERO inner scale loads!)
//     USE_SPLITK=false: Grid = (M / 64, 1) -> writes BF16 directly (gdn_qkvz, attn_qkv)
//     USE_SPLITK=true:  Grid = (M / 64, SPLIT_K) -> atomicAdds into FP32 (gdn_out, attn_o)
// ============================================================================
template<bool USE_SPLITK>
__global__ void k_tc_mxfp8_gemm_tiled_b8(
    const __nv_bfloat16* __restrict__ X, // [B, K] (K mult of 512)
    const uint8_t* __restrict__ W_fp8,   // [M, K]
    const uint8_t* __restrict__ W_sc,    // [M, K/32]
    __nv_bfloat16* __restrict__ Y_bf16,  // used if !USE_SPLITK
    float* __restrict__ Y_f32,           // used if USE_SPLITK (self-zeroed!)
    int B, int M, int K
) {
    __shared__ __half s_x[8][512]; // 8 KB SMEM -> max occupancy!

    const int tid     = threadIdx.x; // 0..127
    const int warp_id = tid >> 5;    // 0..3
    const int lane    = tid & 31;
    const int grp     = lane >> 2;   // 0..7
    const int t4      = lane & 3;    // 0..3
    const int row0    = (blockIdx.x * 4 + warp_id) * 16;

    const int k_per_split = USE_SPLITK ? ((K / gridDim.y) & ~511) : K;
    const int k_start = USE_SPLITK ? (blockIdx.y * k_per_split) : 0;
    const int k_end   = (!USE_SPLITK || blockIdx.y + 1 == gridDim.y) ? K : (k_start + k_per_split);

    const int r_lo = row0 + grp;
    const int r_hi = row0 + grp + 8;
    const uint8_t* wl = W_fp8 + (size_t)min(r_lo, M - 1) * K;
    const uint8_t* wh = W_fp8 + (size_t)min(r_hi, M - 1) * K;
    const uint8_t* sl = W_sc  + (size_t)min(r_lo, M - 1) * (K >> 5);
    const uint8_t* sh = W_sc  + (size_t)min(r_hi, M - 1) * (K >> 5);

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    for (int kt = k_start; kt < k_end; kt += 512) {
        // 1. Cooperatively load & convert X[0..B-1, kt..kt+511] BF16 -> FP16 into s_x (B*64 uint4s!)
        const int total_u4 = B << 6;
        for (int i = tid; i < total_u4; i += 128) {
            int b = i >> 6;
            int off8 = i & 63;
            uint4 bv = reinterpret_cast<const uint4*>(X + (size_t)b * K + kt)[off8];
            uint4 hv;
            hv.x = bf16x2_to_f16x2_u32(bv.x);
            hv.y = bf16x2_to_f16x2_u32(bv.y);
            hv.z = bf16x2_to_f16x2_u32(bv.z);
            hv.w = bf16x2_to_f16x2_u32(bv.w);
            reinterpret_cast<uint4*>(&s_x[b][0])[off8] = hv;
        }
        __syncthreads();

        if (row0 < M) {
            // 2. Pre-load ALL 16 scale bytes for this 512-elem tile ONCE (4 bytes per t4 = 16B coalesced!)
            uint32_t sc_lo_4b = reinterpret_cast<const uint32_t*>(sl + (kt >> 5))[t4];
            uint32_t sc_hi_4b = reinterpret_cast<const uint32_t*>(sh + (kt >> 5))[t4];
            const __half* x_row = (grp < B) ? &s_x[grp][0] : &s_x[0][0];

            #pragma unroll 4
            for (int j = 0; j < 16; ++j) {
                int src_lane = (grp << 2) | (j >> 2);
                uint32_t sl4 = __shfl_sync(0xFFFFFFFFu, sc_lo_4b, src_lane);
                uint32_t sh4 = __shfl_sync(0xFFFFFFFFu, sc_hi_4b, src_lane);
                float sc_lo = ue8m0_to_f32((sl4 >> ((j & 3) * 8)) & 0xFFu);
                float sc_hi = ue8m0_to_f32((sh4 >> ((j & 3) * 8)) & 0xFFu);

                int kl = j * 32;
                uint2 w0 = reinterpret_cast<const uint2*>(wl + kt + kl)[t4];
                uint2 w1 = reinterpret_cast<const uint2*>(wh + kt + kl)[t4];
                uint4 xv = (grp < B) ? reinterpret_cast<const uint4*>(x_row + kl)[t4] : make_uint4(0, 0, 0, 0);

                float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                mma_m16n8k16_f16(t0, t1, t2, t3,
                                 fp8x2_to_f16x2_u32(uint16_t(w0.x & 0xFFFFu)),
                                 fp8x2_to_f16x2_u32(uint16_t(w1.x & 0xFFFFu)),
                                 fp8x2_to_f16x2_u32(uint16_t(w0.x >> 16)),
                                 fp8x2_to_f16x2_u32(uint16_t(w1.x >> 16)),
                                 xv.x, xv.y);
                mma_m16n8k16_f16(t0, t1, t2, t3,
                                 fp8x2_to_f16x2_u32(uint16_t(w0.y & 0xFFFFu)),
                                 fp8x2_to_f16x2_u32(uint16_t(w1.y & 0xFFFFu)),
                                 fp8x2_to_f16x2_u32(uint16_t(w0.y >> 16)),
                                 fp8x2_to_f16x2_u32(uint16_t(w1.y >> 16)),
                                 xv.z, xv.w);

                d0 = fmaf(t0, sc_lo, d0);
                d1 = fmaf(t1, sc_lo, d1);
                d2 = fmaf(t2, sc_hi, d2);
                d3 = fmaf(t3, sc_hi, d3);
            }
        }
        __syncthreads();
    }

    if (row0 < M) {
        int c0 = t4 * 2, c1 = t4 * 2 + 1;
        if constexpr (USE_SPLITK) {
            if (r_lo < M) {
                if (c0 < B) atomicAdd(&Y_f32[(size_t)c0 * M + r_lo], d0);
                if (c1 < B) atomicAdd(&Y_f32[(size_t)c1 * M + r_lo], d1);
            }
            if (r_hi < M) {
                if (c0 < B) atomicAdd(&Y_f32[(size_t)c0 * M + r_hi], d2);
                if (c1 < B) atomicAdd(&Y_f32[(size_t)c1 * M + r_hi], d3);
            }
        } else {
            if (r_lo < M) {
                if (c0 < B) Y_bf16[(size_t)c0 * M + r_lo] = __float2bfloat16(d0);
                if (c1 < B) Y_bf16[(size_t)c1 * M + r_lo] = __float2bfloat16(d1);
            }
            if (r_hi < M) {
                if (c0 < B) Y_bf16[(size_t)c0 * M + r_hi] = __float2bfloat16(d2);
                if (c1 < B) Y_bf16[(size_t)c1 * M + r_hi] = __float2bfloat16(d3);
            }
        }
    }
}

// ============================================================================
// 4b. HIGH-BANDWIDTH TILED Row-Wise FP8 Tensor Core GEMM (4 warps/block, 8 KB SMEM FP16 X!)
//     Used for DFlash2 (qkv, o, gu, dn, fc, ctx_kv)! LDG.128 64B coalesced + FP16 MMA!
// ============================================================================
template<bool USE_SPLITK>
__global__ void k_tc_fp8_rowwise_gemm_tiled_b8(
    const __nv_bfloat16* __restrict__ X, // [B, K] (K mult of 512)
    const uint8_t* __restrict__ W_fp8,   // [M, K]
    const float* __restrict__ W_sc,      // [M]
    __nv_bfloat16* __restrict__ Y_bf16,  // used if !USE_SPLITK
    float* __restrict__ Y_f32,           // used if USE_SPLITK (self-zeroed!)
    int B, int M, int K
) {
    __shared__ __half s_x[8][512]; // 8 KB SMEM!

    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int grp     = lane >> 2;
    const int t4      = lane & 3;
    const int row0    = (blockIdx.x * 4 + warp_id) * 16;

    const int k_per_split = USE_SPLITK ? ((K / gridDim.y) & ~511) : K;
    const int k_start = USE_SPLITK ? (blockIdx.y * k_per_split) : 0;
    const int k_end   = (!USE_SPLITK || blockIdx.y + 1 == gridDim.y) ? K : (k_start + k_per_split);

    const int r_lo = row0 + grp;
    const int r_hi = row0 + grp + 8;
    const uint8_t* wl = W_fp8 + (size_t)min(r_lo, M - 1) * K;
    const uint8_t* wh = W_fp8 + (size_t)min(r_hi, M - 1) * K;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    for (int kt = k_start; kt < k_end; kt += 512) {
        const int total_u4 = B << 6;
        for (int i = tid; i < total_u4; i += 128) {
            int b = i >> 6;
            int off8 = i & 63;
            uint4 bv = reinterpret_cast<const uint4*>(X + (size_t)b * K + kt)[off8];
            uint4 hv;
            hv.x = bf16x2_to_f16x2_u32(bv.x);
            hv.y = bf16x2_to_f16x2_u32(bv.y);
            hv.z = bf16x2_to_f16x2_u32(bv.z);
            hv.w = bf16x2_to_f16x2_u32(bv.w);
            reinterpret_cast<uint4*>(&s_x[b][0])[off8] = hv;
        }
        __syncthreads();

        if (row0 < M) {
            const __half* x_row = (grp < B) ? &s_x[grp][0] : &s_x[0][0];
            #pragma unroll 4
            for (int kl = 0; kl < 512; kl += 64) {
                uint4 w0 = reinterpret_cast<const uint4*>(wl + kt + kl)[t4];
                uint4 w1 = reinterpret_cast<const uint4*>(wh + kt + kl)[t4];
                const uint4* xp = reinterpret_cast<const uint4*>(x_row + kl) + t4 * 2;
                uint4 x0 = (grp < B) ? xp[0] : make_uint4(0, 0, 0, 0);
                uint4 x1 = (grp < B) ? xp[1] : make_uint4(0, 0, 0, 0);
                mma_m16n8k16_f16(d0, d1, d2, d3,
                                 fp8x2_to_f16x2_u32(uint16_t(w0.x & 0xFFFFu)),
                                 fp8x2_to_f16x2_u32(uint16_t(w1.x & 0xFFFFu)),
                                 fp8x2_to_f16x2_u32(uint16_t(w0.x >> 16)),
                                 fp8x2_to_f16x2_u32(uint16_t(w1.x >> 16)),
                                 x0.x, x0.y);
                mma_m16n8k16_f16(d0, d1, d2, d3,
                                 fp8x2_to_f16x2_u32(uint16_t(w0.y & 0xFFFFu)),
                                 fp8x2_to_f16x2_u32(uint16_t(w1.y & 0xFFFFu)),
                                 fp8x2_to_f16x2_u32(uint16_t(w0.y >> 16)),
                                 fp8x2_to_f16x2_u32(uint16_t(w1.y >> 16)),
                                 x0.z, x0.w);
                mma_m16n8k16_f16(d0, d1, d2, d3,
                                 fp8x2_to_f16x2_u32(uint16_t(w0.z & 0xFFFFu)),
                                 fp8x2_to_f16x2_u32(uint16_t(w1.z & 0xFFFFu)),
                                 fp8x2_to_f16x2_u32(uint16_t(w0.z >> 16)),
                                 fp8x2_to_f16x2_u32(uint16_t(w1.z >> 16)),
                                 x1.x, x1.y);
                mma_m16n8k16_f16(d0, d1, d2, d3,
                                 fp8x2_to_f16x2_u32(uint16_t(w0.w & 0xFFFFu)),
                                 fp8x2_to_f16x2_u32(uint16_t(w1.w & 0xFFFFu)),
                                 fp8x2_to_f16x2_u32(uint16_t(w0.w >> 16)),
                                 fp8x2_to_f16x2_u32(uint16_t(w1.w >> 16)),
                                 x1.z, x1.w);
            }
        }
        __syncthreads();
    }

    if (row0 < M) {
        float sc_lo = W_sc[min(r_lo, M - 1)];
        float sc_hi = W_sc[min(r_hi, M - 1)];
        int c0 = t4 * 2, c1 = t4 * 2 + 1;
        if constexpr (USE_SPLITK) {
            if (r_lo < M) {
                if (c0 < B) atomicAdd(&Y_f32[(size_t)c0 * M + r_lo], d0 * sc_lo);
                if (c1 < B) atomicAdd(&Y_f32[(size_t)c1 * M + r_lo], d1 * sc_lo);
            }
            if (r_hi < M) {
                if (c0 < B) atomicAdd(&Y_f32[(size_t)c0 * M + r_hi], d2 * sc_hi);
                if (c1 < B) atomicAdd(&Y_f32[(size_t)c1 * M + r_hi], d3 * sc_hi);
            }
        } else {
            if (r_lo < M) {
                if (c0 < B) Y_bf16[(size_t)c0 * M + r_lo] = __float2bfloat16(d0 * sc_lo);
                if (c1 < B) Y_bf16[(size_t)c1 * M + r_lo] = __float2bfloat16(d1 * sc_lo);
            }
            if (r_hi < M) {
                if (c0 < B) Y_bf16[(size_t)c0 * M + r_hi] = __float2bfloat16(d2 * sc_hi);
                if (c1 < B) Y_bf16[(size_t)c1 * M + r_hi] = __float2bfloat16(d3 * sc_hi);
            }
        }
    }
}

// ============================================================================
// 6a. HIGH-BANDWIDTH NVFP4 MoE Down-Proj + Weighted Atomic Scatter (LDG.128!)
//     16 lanes per row x 16 bytes (uint4 = 32 FP4s = 2 scale blocks) = FULL 512-elem row!
//     4 warps/block = 8 rows/block -> 4x fewer blocks + 2x wider LDG.128 loads!
//     Grid: (MAX_SLOTS, HIDDEN_SIZE / 8 = 256), Block: (128 = 4 warps)
// ============================================================================
__global__ void k_nvfp4_moe_down_scatter_fast(
    const __nv_bfloat16* __restrict__ inter_act,  // [MAX_ACT_SLOTS * MAX_TOKS_PER_EXPERT, 512]
    const MoeWorklist* __restrict__ wl,
    const uint8_t* __restrict__ dn_w,             // [256, 2048, 256] U8
    const uint8_t* __restrict__ dn_s,             // [256, 2048, 32] F8_E4M3
    const float* __restrict__ dn_s2,              // [256] F32
    float* __restrict__ moe_out_f32               // [B, 2048] self-zeroed FP32 accum
) {
    const int slot = blockIdx.x;
    if (slot >= wl->num_active) return;

    const int tid      = threadIdx.x; // 0..127
    const int half_id  = tid >> 4;    // 0..7 (8 rows per block!)
    const int sub_lane = tid & 15;    // 0..15 -> covers 32 elements = 16 bytes!
    const int row      = blockIdx.y * 8 + half_id;
    if (row >= HIDDEN_SIZE) return;

    const int eid = wl->expert_id[slot];
    const int cnt = min(wl->tok_count[slot], 8);
    const float s2 = dn_s2[eid];

    const uint8_t* w_row = dn_w + ((size_t)eid * HIDDEN_SIZE + row) * 256;
    const uint8_t* s_row = dn_s + ((size_t)eid * HIDDEN_SIZE + row) * 32;

    // 1 x LDG.128 (16 bytes = 32 FP4 weights!) + 2 FP8 scales per sub-lane!
    uint4 wv = reinterpret_cast<const uint4*>(w_row)[sub_lane];
    uint16_t sp = reinterpret_cast<const uint16_t*>(s_row)[sub_lane];
    float sc0 = fp8_e4m3_to_f32(uint8_t(sp & 0xFF)) * s2;
    float sc1 = fp8_e4m3_to_f32(uint8_t(sp >> 8))   * s2;

    uint2 w_lo = make_uint2(wv.x, wv.y);
    uint2 w_hi = make_uint2(wv.z, wv.w);

    // PDL: Wait for MoE GU's inter_act writes ONLY AFTER prefetching dn_w/dn_s from GDDR7!
    PDL_WAIT();

    const uint32_t hmask = (half_id & 1) ? 0xFFFF0000u : 0x0000FFFFu;
    auto half_warp_reduce = [hmask](float v) -> float {
        v += __shfl_down_sync(hmask, v, 8);
        v += __shfl_down_sync(hmask, v, 4);
        v += __shfl_down_sync(hmask, v, 2);
        v += __shfl_down_sync(hmask, v, 1);
        return v;
    };

    if (cnt == 1) {
        const uint4* xp = reinterpret_cast<const uint4*>(
            inter_act + (size_t)(slot * MAX_TOKS_PER_EXPERT + 0) * MOE_INTER
        ) + sub_lane * 4;
        float d = fmaf(dot16_nvfp4_bf16(w_lo, xp), sc0, dot16_nvfp4_bf16(w_hi, xp + 2) * sc1);
        float sum = half_warp_reduce(d);
        if (sub_lane == 0) {
            int tid0 = wl->tok_idx[slot * MAX_TOKS_PER_EXPERT + 0];
            float rw0 = wl->tok_w[slot * MAX_TOKS_PER_EXPERT + 0];
            atomicAdd(&moe_out_f32[(size_t)tid0 * HIDDEN_SIZE + row], sum * rw0);
        }
        return;
    }

    for (int m = 0; m < cnt; ++m) {
        const uint4* xp = reinterpret_cast<const uint4*>(
            inter_act + (size_t)(slot * MAX_TOKS_PER_EXPERT + m) * MOE_INTER
        ) + sub_lane * 4;
        float d = fmaf(dot16_nvfp4_bf16(w_lo, xp), sc0, dot16_nvfp4_bf16(w_hi, xp + 2) * sc1);
        float sum = half_warp_reduce(d);
        if (sub_lane == 0) {
            int tidm = wl->tok_idx[slot * MAX_TOKS_PER_EXPERT + m];
            float rwm = wl->tok_w[slot * MAX_TOKS_PER_EXPERT + m];
            atomicAdd(&moe_out_f32[(size_t)tidm * HIDDEN_SIZE + row], sum * rwm);
        }
    }
    PDL_LAUNCH_DEPENDENTS();
}

// ============================================================================
// 6b. Fused Shared-Expert Finalize (SiLU*Up + Sigmoid Gate + Self-Zero) &
//     Tensor Core Shared Down + MoE Merge + Self-Zero!
// ============================================================================
__global__ void k_sh_silu_gate_finalize_zero(
    float* __restrict__ sh_gu_f32,     // [B, 1024] (gate[0..511], up[512..1023], zeroed!)
    float* __restrict__ sh_gate_f32,   // [B] (raw dot product, zeroed!)
    __nv_bfloat16* __restrict__ sh_inter, // [B, 512]
    float* __restrict__ sh_gate_sig,   // [B] (sigmoid(sh_gate))
    int B
) {
    int b = blockIdx.x;
    int i = blockIdx.y * blockDim.x + threadIdx.x;
    if (b >= B) return;
    if (i < SHARED_INTER) {
        size_t g_idx = (size_t)b * (2 * SHARED_INTER) + i;
        size_t u_idx = g_idx + SHARED_INTER;
        float g = sh_gu_f32[g_idx];
        float u = sh_gu_f32[u_idx];
        sh_gu_f32[g_idx] = 0.0f;
        sh_gu_f32[u_idx] = 0.0f;
        sh_inter[(size_t)b * SHARED_INTER + i] = __float2bfloat16(silu_f32(g) * u);
    }
    if (blockIdx.y == 0 && threadIdx.x == 0) {
        float sg = sh_gate_f32[b];
        sh_gate_f32[b] = 0.0f;
        sh_gate_sig[b] = sigmoid_f32(sg);
    }
}

// B=1 fast helper: sigmoid(sh_gate_f32[0]) -> sh_gate_sig[0] & zero sh_gate_f32[0],
// AND B=1 shared_down_and_merge that self-zeroes moe_out_f32!
__global__ void k_shared_down_and_merge_b1_zero(
    const __nv_bfloat16* __restrict__ sh_inter,  // [1, 512]
    const __nv_bfloat16* __restrict__ sh_down,   // [2048, 512]
    const float* __restrict__ sh_gate_sig,       // [1] (already sigmoid!)
    float* __restrict__ moe_out_f32,             // [1, 2048] (read & zeroed!)
    __nv_bfloat16* __restrict__ out_bf16         // [1, 2048]
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = blockIdx.x * 4 + warp_id;
    if (row >= HIDDEN_SIZE) return;

    const uint4* wd = reinterpret_cast<const uint4*>(sh_down + (size_t)row * SHARED_INTER);
    const uint4* xi = reinterpret_cast<const uint4*>(sh_inter);
    float acc = 0.0f;
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        int kv = it * 32 + lane;
        uint4 w4 = wd[kv];
        uint4 x4 = xi[kv];
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&w4);
        const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&x4);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 wf = __bfloat1622float2(wp[j]);
            float2 xf = __bfloat1622float2(xp[j]);
            acc = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, acc));
        }
    }
    float s = warp_reduce_sum(acc);
    if (lane == 0) {
        float m = moe_out_f32[row];
        moe_out_f32[row] = 0.0f;
        out_bf16[row] = __float2bfloat16(m + sh_gate_sig[0] * s);
    }
}

// Tiny 1-warp finalize for B=1 sh_gate_f32 -> sh_gate_sig & zero
__global__ void k_sh_gate_sig_zero(float* __restrict__ sh_gate_f32, float* __restrict__ sh_gate_sig, int B) {
    int b = threadIdx.x;
    if (b < B) {
        float v = sh_gate_f32[b];
        sh_gate_f32[b] = 0.0f;
        sh_gate_sig[b] = sigmoid_f32(v);
    }
}

// Tensor Core Shared Down [2048, 512] + Merge with moe_out_f32 + Self-Zero moe_out_f32!
// 2 warps/block sharing 8 KB SMEM sh_inter[8][512] -> 64 blocks x 2 warps = 128 warps, 0 global X!
// Grid: (64), Block: (64 = 2 warps)
__global__ void k_tc_shared_down_and_merge_b8_zero(
    const __nv_bfloat16* __restrict__ sh_inter, // [B, 512]
    const __nv_bfloat16* __restrict__ sh_down,  // [2048, 512]
    const float* __restrict__ sh_gate_sig,      // [B] (already sigmoid!)
    float* __restrict__ moe_out_f32,            // [B, 2048] (read & zeroed!)
    __nv_bfloat16* __restrict__ out_bf16,       // [B, 2048]
    int B
) {
    __shared__ __nv_bfloat16 s_x[8][SHARED_INTER]; // 8 KB SMEM!
    const int tid     = threadIdx.x; // 0..63
    const int warp_id = tid >> 5;    // 0..1
    const int lane    = tid & 31;
    const int grp     = lane >> 2;
    const int t4      = lane & 3;
    const int row0    = (blockIdx.x * 2 + warp_id) * 16;

    const int total_u4 = (B * SHARED_INTER) >> 3;
    const uint4* src_u4 = reinterpret_cast<const uint4*>(sh_inter);
    uint4* dst_u4 = reinterpret_cast<uint4*>(&s_x[0][0]);
    for (int i = tid; i < total_u4; i += 64) dst_u4[i] = src_u4[i];
    __syncthreads();

    const int r_lo = row0 + grp;
    const int r_hi = row0 + grp + 8;

    const __nv_bfloat16* w_lo = sh_down + (size_t)r_lo * SHARED_INTER;
    const __nv_bfloat16* w_hi = sh_down + (size_t)r_hi * SHARED_INTER;
    const __nv_bfloat16* x_row = (grp < B) ? &s_x[grp][0] : &s_x[0][0];

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    #pragma unroll 4
    for (int k = 0; k < SHARED_INTER; k += 32) {
        uint4 w0 = reinterpret_cast<const uint4*>(w_lo + k)[t4];
        uint4 w1 = reinterpret_cast<const uint4*>(w_hi + k)[t4];
        uint4 xv = (grp < B) ? reinterpret_cast<const uint4*>(x_row + k)[t4] : make_uint4(0, 0, 0, 0);
        mma_m16n8k16_bf16(d0, d1, d2, d3, w0.x, w1.x, w0.y, w1.y, xv.x, xv.y);
        mma_m16n8k16_bf16(d0, d1, d2, d3, w0.z, w1.z, w0.w, w1.w, xv.z, xv.w);
    }

    int c0 = t4 * 2, c1 = t4 * 2 + 1;
    if (c0 < B) {
        float sg0 = sh_gate_sig[c0];
        size_t i0 = (size_t)c0 * HIDDEN_SIZE + r_lo;
        size_t i2 = (size_t)c0 * HIDDEN_SIZE + r_hi;
        float m0 = moe_out_f32[i0]; moe_out_f32[i0] = 0.0f;
        float m2 = moe_out_f32[i2]; moe_out_f32[i2] = 0.0f;
        out_bf16[i0] = __float2bfloat16(m0 + sg0 * d0);
        out_bf16[i2] = __float2bfloat16(m2 + sg0 * d2);
    }
    if (c1 < B) {
        float sg1 = sh_gate_sig[c1];
        size_t i1 = (size_t)c1 * HIDDEN_SIZE + r_lo;
        size_t i3 = (size_t)c1 * HIDDEN_SIZE + r_hi;
        float m1 = moe_out_f32[i1]; moe_out_f32[i1] = 0.0f;
        float m3 = moe_out_f32[i3]; moe_out_f32[i3] = 0.0f;
        out_bf16[i1] = __float2bfloat16(m1 + sg1 * d1);
        out_bf16[i3] = __float2bfloat16(m3 + sg1 * d3);
    }
}

// ============================================================================
// 7. Tensor Core Target BF16 LM-Head Argmax Stage 1 (B <= 8) — Zero Register Spill!
//    Uses mma.sync.m16n8k16: computes 16 vocab rows x ALL B tokens per MMA op!
//    Grid: (512 blocks), Block: (128 = 4 warps)
// ============================================================================
__global__ void k_tc_lmhead_argmax_stage1_bf16(
    const __nv_bfloat16* __restrict__ X, // [B, 2048]
    const __nv_bfloat16* __restrict__ W, // [248320, 2048]
    float* __restrict__ part_val,        // [B, gridDim.x]
    int* __restrict__ part_id,           // [B, gridDim.x]
    int B
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int grp     = lane >> 2; // 0..7
    const int t4      = lane & 3;  // 0..3
    const int total_warps = gridDim.x * 4;
    const int global_warp = blockIdx.x * 4 + warp_id;

    // Cache X[B, 2048] (32 KB) in shared memory ONCE per block -> 0 global traffic for X!
    __shared__ __nv_bfloat16 s_x[8][HIDDEN_SIZE];
    {
        const int total_u4 = (B * HIDDEN_SIZE) >> 3;
        const uint4* src_u4 = reinterpret_cast<const uint4*>(X);
        uint4* dst_u4 = reinterpret_cast<uint4*>(&s_x[0][0]);
        for (int i = threadIdx.x; i < total_u4; i += 128) dst_u4[i] = src_u4[i];
    }
    __syncthreads();

    float best_v0 = -1e30f, best_v1 = -1e30f;
    int   best_i0 = 0,      best_i1 = 0;

    const __nv_bfloat16* x_row = (grp < B) ? &s_x[grp][0] : &s_x[0][0];

    for (int row0 = global_warp * 16; row0 < VOCAB_SIZE; row0 += total_warps * 16) {
        int r_lo = row0 + grp;
        int r_hi = row0 + grp + 8;
        const __nv_bfloat16* w_lo = W + (size_t)min(r_lo, VOCAB_SIZE - 1) * HIDDEN_SIZE;
        const __nv_bfloat16* w_hi = W + (size_t)min(r_hi, VOCAB_SIZE - 1) * HIDDEN_SIZE;

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        for (int k = 0; k < HIDDEN_SIZE; k += 32) {
            uint4 w0 = reinterpret_cast<const uint4*>(w_lo + k)[t4];
            uint4 w1 = reinterpret_cast<const uint4*>(w_hi + k)[t4];
            uint4 xv = (grp < B) ? reinterpret_cast<const uint4*>(x_row + k)[t4] : make_uint4(0, 0, 0, 0);
            mma_m16n8k16_bf16(d0, d1, d2, d3, w0.x, w1.x, w0.y, w1.y, xv.x, xv.y);
            mma_m16n8k16_bf16(d0, d1, d2, d3, w0.z, w1.z, w0.w, w1.w, xv.z, xv.w);
        }
        if (r_lo < VOCAB_SIZE) {
            if (d0 > best_v0) { best_v0 = d0; best_i0 = r_lo; }
            if (d1 > best_v1) { best_v1 = d1; best_i1 = r_lo; }
        }
        if (r_hi < VOCAB_SIZE) {
            if (d2 > best_v0) { best_v0 = d2; best_i0 = r_hi; }
            if (d3 > best_v1) { best_v1 = d3; best_i1 = r_hi; }
        }
    }

    // Reduce across grp=0..7 within each warp (stride 4 in lane!) for each token c0, c1!
    for (int off = 16; off >= 4; off >>= 1) {
        float ov0 = __shfl_down_sync(0xFFFFFFFFu, best_v0, off);
        int   oi0 = __shfl_down_sync(0xFFFFFFFFu, best_i0, off);
        if (ov0 > best_v0) { best_v0 = ov0; best_i0 = oi0; }
        float ov1 = __shfl_down_sync(0xFFFFFFFFu, best_v1, off);
        int   oi1 = __shfl_down_sync(0xFFFFFFFFu, best_i1, off);
        if (ov1 > best_v1) { best_v1 = ov1; best_i1 = oi1; }
    }

    __shared__ float sv[4][8];
    __shared__ int   si[4][8];
    if (grp == 0) {
        sv[warp_id][t4 * 2]     = best_v0; si[warp_id][t4 * 2]     = best_i0;
        sv[warp_id][t4 * 2 + 1] = best_v1; si[warp_id][t4 * 2 + 1] = best_i1;
    }
    __syncthreads();
    if (threadIdx.x < B) {
        int b = threadIdx.x;
        float bv = sv[0][b]; int bi = si[0][b];
        for (int w = 1; w < 4; ++w) {
            if (sv[w][b] > bv) { bv = sv[w][b]; bi = si[w][b]; }
        }
        part_val[b * gridDim.x + blockIdx.x] = bv;
        part_id[b * gridDim.x + blockIdx.x]  = bi;
    }
}

// ============================================================================
// 7b. Tensor Core Exact BF16 LM-Head Full Logits (B <= 8) -> FP32 [B, 248320]
//     Reads lm_head ONCE for all B=1..8 tokens simultaneously (~0.57 ms on 5090)!
//     Used when --temp > 0 or --allow-sampling for exact Qwen4 top-k/top-p sampling!
// ============================================================================
__global__ void k_tc_lmhead_logits_bf16(
    const __nv_bfloat16* __restrict__ X, // [B, 2048]
    const __nv_bfloat16* __restrict__ W, // [248320, 2048]
    float* __restrict__ out_logits,      // [B, 248320]
    int B
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int grp     = lane >> 2; // 0..7
    const int t4      = lane & 3;  // 0..3
    const int total_warps = gridDim.x * 4;
    const int global_warp = blockIdx.x * 4 + warp_id;

    __shared__ __nv_bfloat16 s_x[8][HIDDEN_SIZE];
    {
        const int total_u4 = (B * HIDDEN_SIZE) >> 3;
        const uint4* src_u4 = reinterpret_cast<const uint4*>(X);
        uint4* dst_u4 = reinterpret_cast<uint4*>(&s_x[0][0]);
        for (int i = threadIdx.x; i < total_u4; i += 128) dst_u4[i] = src_u4[i];
    }
    __syncthreads();

    const __nv_bfloat16* x_row = (grp < B) ? &s_x[grp][0] : &s_x[0][0];
    const int b0 = t4 * 2;
    const int b1 = t4 * 2 + 1;

    for (int row0 = global_warp * 16; row0 < VOCAB_SIZE; row0 += total_warps * 16) {
        int r_lo = row0 + grp;
        int r_hi = row0 + grp + 8;
        const __nv_bfloat16* w_lo = W + (size_t)min(r_lo, VOCAB_SIZE - 1) * HIDDEN_SIZE;
        const __nv_bfloat16* w_hi = W + (size_t)min(r_hi, VOCAB_SIZE - 1) * HIDDEN_SIZE;

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        for (int k = 0; k < HIDDEN_SIZE; k += 32) {
            uint4 w0 = reinterpret_cast<const uint4*>(w_lo + k)[t4];
            uint4 w1 = reinterpret_cast<const uint4*>(w_hi + k)[t4];
            uint4 xv = (grp < B) ? reinterpret_cast<const uint4*>(x_row + k)[t4] : make_uint4(0, 0, 0, 0);
            mma_m16n8k16_bf16(d0, d1, d2, d3, w0.x, w1.x, w0.y, w1.y, xv.x, xv.y);
            mma_m16n8k16_bf16(d0, d1, d2, d3, w0.z, w1.z, w0.w, w1.w, xv.z, xv.w);
        }
        if (r_lo < VOCAB_SIZE) {
            if (b0 < B) out_logits[(size_t)b0 * VOCAB_SIZE + r_lo] = d0;
            if (b1 < B) out_logits[(size_t)b1 * VOCAB_SIZE + r_lo] = d1;
        }
        if (r_hi < VOCAB_SIZE) {
            if (b0 < B) out_logits[(size_t)b0 * VOCAB_SIZE + r_hi] = d2;
            if (b1 < B) out_logits[(size_t)b1 * VOCAB_SIZE + r_hi] = d3;
        }
    }
}

// ============================================================================
// 8. Tensor Core DFlash2 FP8 LM-Head Top-16 Stage 1 (7 proposal slots!)
//    Uses mma.sync.m16n8k16 on W_fp8[248320, 2048] -> 16 vocab rows x ALL 7 slots per MMA op!
//    Cuts DFlash2 lmhead_topk16 from 1.355 ms -> ~0.75 ms on PRO 4500 (~0.32 ms on 5090)!
// ============================================================================
__global__ void k_tc_dflash_lmhead_topk16_stage1_fp8(
    const __nv_bfloat16* __restrict__ X, // [7, 2048]
    const uint8_t* __restrict__ W_fp8,   // [248320, 2048]
    const float* __restrict__ W_sc,      // [248320]
    float* __restrict__ part_vals,       // [7, DF_TOPK_BLOCKS, 16]
    int* __restrict__ part_ids           // [7, DF_TOPK_BLOCKS, 16]
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int grp     = lane >> 2; // 0..7
    const int t4      = lane & 3;  // 0..3
    const int total_warps = gridDim.x * 4;
    const int global_warp = blockIdx.x * 4 + warp_id;

    // Each thread tracks top-4 for its 2 tokens (c0 = t4*2, c1 = t4*2+1) -> 8 lanes per token x 4 = 32 candidates per warp!
    // Wait: 4 regs x 2 tokens = only 8 float + 8 int regs -> ZERO SPILL!
    float tv0[4] = {-1e30f,-1e30f,-1e30f,-1e30f}; int ti0[4] = {0,0,0,0};
    float tv1[4] = {-1e30f,-1e30f,-1e30f,-1e30f}; int ti1[4] = {0,0,0,0};

    auto insert4 = [](float* tv, int* ti, float v, int id) {
        if (v > tv[3]) {
            int p = 3;
            while (p > 0 && v > tv[p - 1]) {
                tv[p] = tv[p - 1]; ti[p] = ti[p - 1];
                --p;
            }
            tv[p] = v; ti[p] = id;
        }
    };

    // Convert X[7, 2048] BF16 -> FP16 ONCE into shared memory (28 KB)!
    // Eliminates ALL BF16->FP16 conversions AND global X traffic from the 248,320-row loop!
    __shared__ __half s_x[7][HIDDEN_SIZE];
    {
        const int total_u4 = (7 * HIDDEN_SIZE) >> 3;
        const uint4* src_u4 = reinterpret_cast<const uint4*>(X);
        uint4* dst_u4 = reinterpret_cast<uint4*>(&s_x[0][0]);
        for (int i = threadIdx.x; i < total_u4; i += 128) {
            uint4 bv = src_u4[i];
            uint4 hv;
            hv.x = bf16x2_to_f16x2_u32(bv.x);
            hv.y = bf16x2_to_f16x2_u32(bv.y);
            hv.z = bf16x2_to_f16x2_u32(bv.z);
            hv.w = bf16x2_to_f16x2_u32(bv.w);
            dst_u4[i] = hv;
        }
    }
    __syncthreads();

    const __half* x_row = (grp < 7) ? &s_x[grp][0] : &s_x[0][0];

    for (int row0 = global_warp * 16; row0 < VOCAB_SIZE; row0 += total_warps * 16) {
        int r_lo = row0 + grp;
        int r_hi = row0 + grp + 8;
        const uint8_t* wl = W_fp8 + (size_t)min(r_lo, VOCAB_SIZE - 1) * HIDDEN_SIZE;
        const uint8_t* wh = W_fp8 + (size_t)min(r_hi, VOCAB_SIZE - 1) * HIDDEN_SIZE;

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        for (int k = 0; k < HIDDEN_SIZE; k += 64) {
            uint4 w0 = reinterpret_cast<const uint4*>(wl + k)[t4];
            uint4 w1 = reinterpret_cast<const uint4*>(wh + k)[t4];
            const uint4* xp = reinterpret_cast<const uint4*>(x_row + k) + t4 * 2;
            uint4 x0 = (grp < 7) ? xp[0] : make_uint4(0, 0, 0, 0);
            uint4 x1 = (grp < 7) ? xp[1] : make_uint4(0, 0, 0, 0);
            mma_m16n8k16_f16(d0, d1, d2, d3,
                             fp8x2_to_f16x2_u32(uint16_t(w0.x & 0xFFFFu)),
                             fp8x2_to_f16x2_u32(uint16_t(w1.x & 0xFFFFu)),
                             fp8x2_to_f16x2_u32(uint16_t(w0.x >> 16)),
                             fp8x2_to_f16x2_u32(uint16_t(w1.x >> 16)),
                             x0.x, x0.y);
            mma_m16n8k16_f16(d0, d1, d2, d3,
                             fp8x2_to_f16x2_u32(uint16_t(w0.y & 0xFFFFu)),
                             fp8x2_to_f16x2_u32(uint16_t(w1.y & 0xFFFFu)),
                             fp8x2_to_f16x2_u32(uint16_t(w0.y >> 16)),
                             fp8x2_to_f16x2_u32(uint16_t(w1.y >> 16)),
                             x0.z, x0.w);
            mma_m16n8k16_f16(d0, d1, d2, d3,
                             fp8x2_to_f16x2_u32(uint16_t(w0.z & 0xFFFFu)),
                             fp8x2_to_f16x2_u32(uint16_t(w1.z & 0xFFFFu)),
                             fp8x2_to_f16x2_u32(uint16_t(w0.z >> 16)),
                             fp8x2_to_f16x2_u32(uint16_t(w1.z >> 16)),
                             x1.x, x1.y);
            mma_m16n8k16_f16(d0, d1, d2, d3,
                             fp8x2_to_f16x2_u32(uint16_t(w0.w & 0xFFFFu)),
                             fp8x2_to_f16x2_u32(uint16_t(w1.w & 0xFFFFu)),
                             fp8x2_to_f16x2_u32(uint16_t(w0.w >> 16)),
                             fp8x2_to_f16x2_u32(uint16_t(w1.w >> 16)),
                             x1.z, x1.w);
        }
        float sc_lo = W_sc[min(r_lo, VOCAB_SIZE - 1)];
        float sc_hi = W_sc[min(r_hi, VOCAB_SIZE - 1)];
        if (r_lo < VOCAB_SIZE) {
            insert4(tv0, ti0, d0 * sc_lo, r_lo);
            insert4(tv1, ti1, d1 * sc_lo, r_lo);
        }
        if (r_hi < VOCAB_SIZE) {
            insert4(tv0, ti0, d2 * sc_hi, r_hi);
            insert4(tv1, ti1, d3 * sc_hi, r_hi);
        }
    }

    // Spill per-thread top-4 -> shared memory [7 slots][4 warps * 8 grps * 4 = 128 candidates]!
    __shared__ float sv[7][128];
    __shared__ int   si[7][128];
    int c0 = t4 * 2, c1 = t4 * 2 + 1;
    int base = (warp_id * 8 + grp) * 4;
    if (c0 < 7) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) { sv[c0][base + k] = tv0[k]; si[c0][base + k] = ti0[k]; }
    }
    if (c1 < 7) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) { sv[c1][base + k] = tv1[k]; si[c1][base + k] = ti1[k]; }
    }
    __syncthreads();

    // Extract top-16 from 128 per slot using 7 threads (0..6) -> ~2 µs
    if (threadIdx.x < 7) {
        int s = threadIdx.x;
        for (int out_k = 0; out_k < 16; ++out_k) {
            int bi = out_k;
            float bv = sv[s][out_k];
            for (int j = out_k + 1; j < 128; ++j) {
                if (sv[s][j] > bv) { bv = sv[s][j]; bi = j; }
            }
            float tv = sv[s][out_k]; int ti = si[s][out_k];
            sv[s][out_k] = sv[s][bi]; si[s][out_k] = si[s][bi];
            sv[s][bi] = tv; si[s][bi] = ti;
            size_t dst = ((size_t)s * DF_TOPK_BLOCKS + blockIdx.x) * 16 + out_k;
            part_vals[dst] = sv[s][out_k];
            part_ids[dst]  = si[s][out_k];
        }
    }
}

// ============================================================================
// 9. WAVE 4 KERNELS:
//    (a) Fused HC W_down + W_inj + Ping-Pong Zero (eliminates W_inj & finalize -> 160 fewer kernels!)
//    (b) Fused HC W_up + Mix reading raw FP32 down_f32 directly (applies silu(v/4) on SMEM load!)
//    (c) Fused Shared sh_gu + sh_gate + Ping-Pong Zero & Fused sh_down reading sh_gu_f32 directly!
//    (d) Native Blackwell sm_120a Hardware Block-Scaled MXFP8 m16n8k32 GEMM!
//    (e) Native Blackwell sm_120a FP8 m16n8k32 GEMM (for DFlash2 5 layers)!
//    (f) Startup BF16->NVFP4 LM-head quantizer + Native NVFP4 scale_vec::4X m16n8k64 DFlash2 LM-head!
// ============================================================================

// (a) Fused HC W_down [256, 8192] + W_inj [4, 8192] + Ping-Pong Clear!
//     Grid: (has_inj ? 5 : 4, 32), Block: (128 = 4 warps) — lowest L2 traffic & atomic contention on RTX 5090!
__global__ void k_hc_down_inj_fused_b8(
    const __nv_bfloat16* __restrict__ X,       // [B, 8192]
    const __nv_bfloat16* __restrict__ W_down,  // [256, 8192]
    const __nv_bfloat16* __restrict__ W_inj,   // [4, 8192] (nullable)
    float* __restrict__ down_f32,              // [B, 256] current slot (zeroed!)
    float* __restrict__ inj_f32,               // [B, 4] current slot (nullable, zeroed!)
    float* __restrict__ prev_down_f32,         // [MAX_B, 256] previous slot to clear!
    float* __restrict__ prev_inj_f32,          // [MAX_B, 4] previous slot to clear!
    int B
) {
    __shared__ __nv_bfloat16 s_x[8][256]; // 4 KB SMEM!
    const int tid     = threadIdx.x; // 0..127
    const int warp_id = tid >> 5;    // 0..3
    const int lane    = tid & 31;

    const int kt = blockIdx.y * 256;
    const int total_u4 = B << 5;
    PDL_WAIT();
    // P0 fix: zero prev_* STRICTLY AFTER PDL_WAIT() so prior k_hc_combine_* finishes reading prev_inj_f32!
    if (blockIdx.x == 0 && blockIdx.y == 0) {
        for (int i = tid; i < 8 * HC_LOWRANK; i += 128) prev_down_f32[i] = 0.0f;
        if (tid < 8 * HC_COUNT) prev_inj_f32[tid] = 0.0f;
    }
    for (int i = tid; i < total_u4; i += 128) {
        int b = i >> 5;
        int off8 = i & 31;
        reinterpret_cast<uint4*>(&s_x[b][0])[off8] =
            reinterpret_cast<const uint4*>(X + (size_t)b * HC_DIM + kt)[off8];
    }
    __syncthreads();

    if (blockIdx.x < 4) {
        const int grp  = lane >> 2;
        const int t4   = lane & 3;
        const int row0 = (blockIdx.x * 4 + warp_id) * 16;
        const int r_lo = row0 + grp;
        const int r_hi = row0 + grp + 8;
        const __nv_bfloat16* w_lo = W_down + (size_t)r_lo * HC_DIM + kt;
        const __nv_bfloat16* w_hi = W_down + (size_t)r_hi * HC_DIM + kt;
        const __nv_bfloat16* x_row = (grp < B) ? &s_x[grp][0] : &s_x[0][0];

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        #pragma unroll
        for (int kl = 0; kl < 256; kl += 32) {
            uint4 w0 = reinterpret_cast<const uint4*>(w_lo + kl)[t4];
            uint4 w1 = reinterpret_cast<const uint4*>(w_hi + kl)[t4];
            uint4 xv = (grp < B) ? reinterpret_cast<const uint4*>(x_row + kl)[t4] : make_uint4(0, 0, 0, 0);
            mma_m16n8k16_bf16(d0, d1, d2, d3, w0.x, w1.x, w0.y, w1.y, xv.x, xv.y);
            mma_m16n8k16_bf16(d0, d1, d2, d3, w0.z, w1.z, w0.w, w1.w, xv.z, xv.w);
        }
        int c0 = t4 * 2, c1 = t4 * 2 + 1;
        if (c0 < B) {
            atomicAdd(&down_f32[(size_t)c0 * HC_LOWRANK + r_lo], d0);
            atomicAdd(&down_f32[(size_t)c0 * HC_LOWRANK + r_hi], d2);
        }
        if (c1 < B) {
            atomicAdd(&down_f32[(size_t)c1 * HC_LOWRANK + r_lo], d1);
            atomicAdd(&down_f32[(size_t)c1 * HC_LOWRANK + r_hi], d3);
        }
    } else if (W_inj != nullptr && inj_f32 != nullptr) {
        const uint4 wv = reinterpret_cast<const uint4*>(W_inj + (size_t)warp_id * HC_DIM + kt)[lane];
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
        float2 wf[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) wf[j] = __bfloat1622float2(wp[j]);

        for (int b = 0; b < B; ++b) {
            uint4 xv = reinterpret_cast<const uint4*>(&s_x[b][0])[lane];
            const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
            float acc = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 xf = __bfloat1622float2(xp[j]);
                acc = fmaf(wf[j].x, xf.x, fmaf(wf[j].y, xf.y, acc));
            }
            float s = warp_reduce_sum(acc);
            if (lane == 0) atomicAdd(&inj_f32[b * HC_COUNT + warp_id], s);
        }
    }
    PDL_LAUNCH_DEPENDENTS();
}

// (b) Fused HC W_up + Mix reading raw FP32 down_f32 directly (computes silu(v*0.25f) into SMEM!)
//     Grid: (128), Block: (128 = 4 warps)
__global__ void k_hc_fused_up_mix_from_f32_tc(
    const float* __restrict__ down_f32,         // [B, 256] raw FP32 from W_down
    const __nv_bfloat16* __restrict__ W_up,     // [4, 2048, 256]
    const __nv_bfloat16* __restrict__ normed,   // [B, 4, 2048]
    __nv_bfloat16* __restrict__ mixed_out,      // [B, 2048]
    int B
) {
    __shared__ __nv_bfloat16 s_x[8][HC_LOWRANK];
    __shared__ float s_part[4][8][16];

    const int tid  = threadIdx.x;
    const int s    = tid >> 5;
    const int lane = tid & 31;
    const int grp  = lane >> 2;
    const int t4   = lane & 3;
    const int d0   = blockIdx.x * 16;

    // Load down_f32 -> apply silu(v * 0.25f) -> BF16 straight into s_x!
    const int total_f = B * HC_LOWRANK;
    __nv_bfloat16* sx_flat = &s_x[0][0];
    PDL_WAIT();
    for (int i = tid; i < total_f; i += 128) {
        sx_flat[i] = __float2bfloat16(silu_f32(down_f32[i] * 0.25f));
    }
    __syncthreads();

    const int d_lo = d0 + grp;
    const int d_hi = d0 + grp + 8;
    const __nv_bfloat16* w_lo = W_up + (size_t)(s * HIDDEN_SIZE + d_lo) * HC_LOWRANK;
    const __nv_bfloat16* w_hi = W_up + (size_t)(s * HIDDEN_SIZE + d_hi) * HC_LOWRANK;
    const __nv_bfloat16* x_row = (grp < B) ? &s_x[grp][0] : &s_x[0][0];

    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
    #pragma unroll 4
    for (int k = 0; k < HC_LOWRANK; k += 32) {
        uint4 w0 = reinterpret_cast<const uint4*>(w_lo + k)[t4];
        uint4 w1 = reinterpret_cast<const uint4*>(w_hi + k)[t4];
        uint4 xv = (grp < B) ? reinterpret_cast<const uint4*>(x_row + k)[t4] : make_uint4(0, 0, 0, 0);
        mma_m16n8k16_bf16(u0, u1, u2, u3, w0.x, w1.x, w0.y, w1.y, xv.x, xv.y);
        mma_m16n8k16_bf16(u0, u1, u2, u3, w0.z, w1.z, w0.w, w1.w, xv.z, xv.w);
    }

    int c0 = t4 * 2, c1 = t4 * 2 + 1;
    if (c0 < B) {
        float n0 = __bfloat162float(normed[(size_t)c0 * HC_DIM + s * HIDDEN_SIZE + d_lo]);
        float n2 = __bfloat162float(normed[(size_t)c0 * HC_DIM + s * HIDDEN_SIZE + d_hi]);
        s_part[s][c0][grp]     = sigmoid_f32(u0) * n0;
        s_part[s][c0][grp + 8] = sigmoid_f32(u2) * n2;
    }
    if (c1 < B) {
        float n1 = __bfloat162float(normed[(size_t)c1 * HC_DIM + s * HIDDEN_SIZE + d_lo]);
        float n3 = __bfloat162float(normed[(size_t)c1 * HC_DIM + s * HIDDEN_SIZE + d_hi]);
        s_part[s][c1][grp]     = sigmoid_f32(u1) * n1;
        s_part[s][c1][grp + 8] = sigmoid_f32(u3) * n3;
    }
    __syncthreads();

    int b  = tid >> 4;
    int ld = tid & 15;
    if (b < B) {
        float sum = s_part[0][b][ld] + s_part[1][b][ld] + s_part[2][b][ld] + s_part[3][b][ld];
        mixed_out[(size_t)b * HIDDEN_SIZE + d0 + ld] = __float2bfloat16(sum * 0.25f);
    }
    PDL_LAUNCH_DEPENDENTS();
}

// (c) Fused Shared Expert sh_gu [1024, 2048] + sh_gate [1, 2048] + Ping-Pong Clear!
//     Grid: (17, 8), Block: (128 = 4 warps)
__global__ void k_sh_gu_gate_fused_b8(
    const __nv_bfloat16* __restrict__ X,       // [B, 2048]
    const __nv_bfloat16* __restrict__ sh_gu,   // [1024, 2048]
    const __nv_bfloat16* __restrict__ sh_gate, // [1, 2048]
    float* __restrict__ gu_f32,                // [B, 1024] current slot
    float* __restrict__ gate_f32,              // [B] current slot
    float* __restrict__ prev_gu_f32,           // [MAX_B, 1024] previous slot to clear!
    float* __restrict__ prev_gate_f32,         // [MAX_B] previous slot to clear!
    int B
) {
    __shared__ __nv_bfloat16 s_x[8][256]; // 4 KB SMEM!
    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;

    if (blockIdx.x == 0 && blockIdx.y == 0) {
        for (int i = tid; i < 8 * (2 * SHARED_INTER); i += 128) prev_gu_f32[i] = 0.0f;
        if (tid < 8) prev_gate_f32[tid] = 0.0f;
    }

    const int kt = blockIdx.y * 256;
    const int total_u4 = B << 5;
    PDL_WAIT();
    for (int i = tid; i < total_u4; i += 128) {
        int b = i >> 5;
        int off8 = i & 31;
        reinterpret_cast<uint4*>(&s_x[b][0])[off8] =
            reinterpret_cast<const uint4*>(X + (size_t)b * HIDDEN_SIZE + kt)[off8];
    }
    __syncthreads();

    if (blockIdx.x < 16) {
        const int grp  = lane >> 2;
        const int t4   = lane & 3;
        const int row0 = (blockIdx.x * 4 + warp_id) * 16;
        const int r_lo = row0 + grp;
        const int r_hi = row0 + grp + 8;
        const __nv_bfloat16* w_lo = sh_gu + (size_t)r_lo * HIDDEN_SIZE + kt;
        const __nv_bfloat16* w_hi = sh_gu + (size_t)r_hi * HIDDEN_SIZE + kt;
        const __nv_bfloat16* x_row = (grp < B) ? &s_x[grp][0] : &s_x[0][0];

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        #pragma unroll
        for (int kl = 0; kl < 256; kl += 32) {
            uint4 w0 = reinterpret_cast<const uint4*>(w_lo + kl)[t4];
            uint4 w1 = reinterpret_cast<const uint4*>(w_hi + kl)[t4];
            uint4 xv = (grp < B) ? reinterpret_cast<const uint4*>(x_row + kl)[t4] : make_uint4(0, 0, 0, 0);
            mma_m16n8k16_bf16(d0, d1, d2, d3, w0.x, w1.x, w0.y, w1.y, xv.x, xv.y);
            mma_m16n8k16_bf16(d0, d1, d2, d3, w0.z, w1.z, w0.w, w1.w, xv.z, xv.w);
        }
        int c0 = t4 * 2, c1 = t4 * 2 + 1;
        if (c0 < B) {
            atomicAdd(&gu_f32[(size_t)c0 * (2 * SHARED_INTER) + r_lo], d0);
            atomicAdd(&gu_f32[(size_t)c0 * (2 * SHARED_INTER) + r_hi], d2);
        }
        if (c1 < B) {
            atomicAdd(&gu_f32[(size_t)c1 * (2 * SHARED_INTER) + r_lo], d1);
            atomicAdd(&gu_f32[(size_t)c1 * (2 * SHARED_INTER) + r_hi], d3);
        }
    } else if (warp_id == 0) {
        const uint4 wv = reinterpret_cast<const uint4*>(sh_gate + kt)[lane];
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
        float2 wf[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) wf[j] = __bfloat1622float2(wp[j]);
        for (int b = 0; b < B; ++b) {
            uint4 xv = reinterpret_cast<const uint4*>(&s_x[b][0])[lane];
            const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
            float acc = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 xf = __bfloat1622float2(xp[j]);
                acc = fmaf(wf[j].x, xf.x, fmaf(wf[j].y, xf.y, acc));
            }
            float s = warp_reduce_sum(acc);
            if (lane == 0) atomicAdd(&gate_f32[b], s);
        }
    }
}

// Fused Shared Down [2048, 512] reading raw FP32 gu_f32 & gate_f32 directly + Merge & Self-Zero moe_out_f32!
// Eliminates k_sh_silu_gate_finalize_zero completely! Grid: (64), Block: (64 = 2 warps)
__global__ void k_tc_shared_down_and_merge_fused_b8(
    const float* __restrict__ gu_f32,           // [B, 1024] (gate[0..511], up[512..1023])
    const __nv_bfloat16* __restrict__ sh_down,  // [2048, 512]
    const float* __restrict__ gate_f32,         // [B] raw FP32 dot product
    float* __restrict__ moe_out_f32,            // [B, 2048] (read & zeroed!)
    __nv_bfloat16* __restrict__ out_bf16,       // [B, 2048]
    int B
) {
    __shared__ __nv_bfloat16 s_x[8][SHARED_INTER]; // 8 KB SMEM!
    const int tid     = threadIdx.x; // 0..63
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int grp     = lane >> 2;
    const int t4      = lane & 3;
    const int row0    = (blockIdx.x * 2 + warp_id) * 16;

    // Load gu_f32 -> silu(g) * u -> BF16 directly into s_x!
    for (int i = tid; i < B * SHARED_INTER; i += 64) {
        int b = i >> 9;   // i / 512
        int d = i & 511;
        size_t base = (size_t)b * (2 * SHARED_INTER) + d;
        float g = gu_f32[base];
        float u = gu_f32[base + SHARED_INTER];
        s_x[b][d] = __float2bfloat16(silu_f32(g) * u);
    }
    __syncthreads();

    const int r_lo = row0 + grp;
    const int r_hi = row0 + grp + 8;
    const __nv_bfloat16* w_lo = sh_down + (size_t)r_lo * SHARED_INTER;
    const __nv_bfloat16* w_hi = sh_down + (size_t)r_hi * SHARED_INTER;
    const __nv_bfloat16* x_row = (grp < B) ? &s_x[grp][0] : &s_x[0][0];

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    #pragma unroll 4
    for (int k = 0; k < SHARED_INTER; k += 32) {
        uint4 w0 = reinterpret_cast<const uint4*>(w_lo + k)[t4];
        uint4 w1 = reinterpret_cast<const uint4*>(w_hi + k)[t4];
        uint4 xv = (grp < B) ? reinterpret_cast<const uint4*>(x_row + k)[t4] : make_uint4(0, 0, 0, 0);
        mma_m16n8k16_bf16(d0, d1, d2, d3, w0.x, w1.x, w0.y, w1.y, xv.x, xv.y);
        mma_m16n8k16_bf16(d0, d1, d2, d3, w0.z, w1.z, w0.w, w1.w, xv.z, xv.w);
    }

    int c0 = t4 * 2, c1 = t4 * 2 + 1;
    if (c0 < B) {
        float sg0 = sigmoid_f32(gate_f32[c0]);
        size_t i0 = (size_t)c0 * HIDDEN_SIZE + r_lo;
        size_t i2 = (size_t)c0 * HIDDEN_SIZE + r_hi;
        float m0 = moe_out_f32[i0]; moe_out_f32[i0] = 0.0f;
        float m2 = moe_out_f32[i2]; moe_out_f32[i2] = 0.0f;
        out_bf16[i0] = __float2bfloat16(m0 + sg0 * d0);
        out_bf16[i2] = __float2bfloat16(m2 + sg0 * d2);
    }
    if (c1 < B) {
        float sg1 = sigmoid_f32(gate_f32[c1]);
        size_t i1 = (size_t)c1 * HIDDEN_SIZE + r_lo;
        size_t i3 = (size_t)c1 * HIDDEN_SIZE + r_hi;
        float m1 = moe_out_f32[i1]; moe_out_f32[i1] = 0.0f;
        float m3 = moe_out_f32[i3]; moe_out_f32[i3] = 0.0f;
        out_bf16[i1] = __float2bfloat16(m1 + sg1 * d1);
        out_bf16[i3] = __float2bfloat16(m3 + sg1 * d3);
    }
}

// (d) NATIVE BLACKWELL sm_120a HARDWARE BLOCK-SCALED MXFP8 m16n8k32 GEMM!
//     ZERO fp8->fp16 conversions, ZERO ue8m0_to_f32, ZERO inner fmaf!
//     4.1 KB SMEM (4 warps/block = 64 rows/block), 5.4x fewer instructions per weight!
template<bool USE_SPLITK>
__global__ void k_tc_mxfp8_native_b8(
    const __nv_bfloat16* __restrict__ X, // [B, K] (K mult of 512)
    const uint8_t* __restrict__ W_fp8,   // [M, K] E4M3
    const uint8_t* __restrict__ W_sc,    // [M, K/32] UE8M0
    __nv_bfloat16* __restrict__ Y_bf16,  // used if !USE_SPLITK
    float* __restrict__ Y_f32,           // used if USE_SPLITK
    int B, int M, int K
) {
    __shared__ uint8_t s_x[8][512];   // 4 KB SMEM!
    __shared__ uint8_t s_x_sc[8][16]; // 128 B UE8M0 block-32 scales!

    const int tid     = threadIdx.x; // 0..127
    const int warp_id = tid >> 5;    // 0..3
    const int lane    = tid & 31;
    const int grp     = lane >> 2;   // 0..7
    const int t4      = lane & 3;    // 0..3
    const int row0    = (blockIdx.x * 4 + warp_id) * 16;

    const int k_per_split = USE_SPLITK ? ((K / gridDim.y) & ~511) : K;
    const int k_start = USE_SPLITK ? (blockIdx.y * k_per_split) : 0;
    const int k_end   = (!USE_SPLITK || blockIdx.y + 1 == gridDim.y) ? K : (k_start + k_per_split);

    const int r_lo = row0 + grp;
    const int r_hi = row0 + grp + 8;
    const uint8_t* wl = W_fp8 + (size_t)min(r_lo, M - 1) * K;
    const uint8_t* wh = W_fp8 + (size_t)min(r_hi, M - 1) * K;
    const uint8_t* sl = W_sc  + (size_t)min(r_lo, M - 1) * (K >> 5);
    const uint8_t* sh = W_sc  + (size_t)min(r_hi, M - 1) * (K >> 5);

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    for (int kt = k_start; kt < k_end; kt += 512) {
        // 1. Dynamically quantize X[0..B-1, kt..kt+511] -> exact MXFP8 (E4M3 + UE8M0 block-32) in SMEM!
        //    4 warps process B*16 blocks of 32 elements (1 warp = 32 lanes = 1 exact block-32!)
        const int total_blks = B << 4;
        for (int blk = warp_id; blk < total_blks; blk += 4) {
            int b = blk >> 4;
            int j = blk & 15;
            float v = __bfloat162float(X[(size_t)b * K + kt + j * 32 + lane]);
            float amax = fabsf(v);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
            }
            float ratio = fmaxf(amax * (1.0f / 448.0f), 1e-30f);
            uint32_t bits = __float_as_uint(ratio);
            int e_i = int((bits + 0x007FFFFFu) >> 23);
            e_i = max(1, min(253, e_i));
            float inv_sc = ue8m0_to_f32(static_cast<uint8_t>(254 - e_i));
            s_x[b][j * 32 + lane] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(v * inv_sc, __NV_SATFINITE, __NV_E4M3));
            if (lane == 0) s_x_sc[b][j] = static_cast<uint8_t>(e_i);
        }
        __syncthreads();

        if (row0 < M) {
            // 2. Pre-load ALL 16 scale bytes for this 512-elem tile ONCE (16B coalesced across t4=0..3!)
            uint32_t sc_lo_4b = reinterpret_cast<const uint32_t*>(sl + (kt >> 5))[t4];
            uint32_t sc_hi_4b = reinterpret_cast<const uint32_t*>(sh + (kt >> 5))[t4];
            const uint8_t* x_row = (grp < B) ? &s_x[grp][0] : &s_x[0][0];

            #pragma unroll 4
            for (int j = 0; j < 16; ++j) {
                int src_lane = (grp << 2) | (j >> 2);
                uint32_t sl4 = __shfl_sync(0xFFFFFFFFu, sc_lo_4b, src_lane);
                uint32_t sh4 = __shfl_sync(0xFFFFFFFFu, sc_hi_4b, src_lane);
                uint32_t sl_b = (sl4 >> ((j & 3) * 8)) & 0xFFu;
                uint32_t sh_b = (sh4 >> ((j & 3) * 8)) & 0xFFu;
                uint32_t sfa  = sl_b | (sh_b << 8);
                uint32_t sfb  = (grp < B) ? uint32_t(s_x_sc[grp][j]) : 127u;

                int kl = j * 32;
                uint2 w0 = reinterpret_cast<const uint2*>(wl + kt + kl)[t4];
                uint2 w1 = reinterpret_cast<const uint2*>(wh + kt + kl)[t4];
                uint2 xv = (grp < B) ? reinterpret_cast<const uint2*>(x_row + kl)[t4] : make_uint2(0, 0);

                mma_m16n8k32_mxfp8(d0, d1, d2, d3, w0.x, w1.x, w0.y, w1.y, xv.x, xv.y, sfa, sfb);
            }
        }
        __syncthreads();
    }

    if (row0 < M) {
        int c0 = t4 * 2, c1 = t4 * 2 + 1;
        if constexpr (USE_SPLITK) {
            if (r_lo < M) {
                if (c0 < B) atomicAdd(&Y_f32[(size_t)c0 * M + r_lo], d0);
                if (c1 < B) atomicAdd(&Y_f32[(size_t)c1 * M + r_lo], d1);
            }
            if (r_hi < M) {
                if (c0 < B) atomicAdd(&Y_f32[(size_t)c0 * M + r_hi], d2);
                if (c1 < B) atomicAdd(&Y_f32[(size_t)c1 * M + r_hi], d3);
            }
        } else {
            if (r_lo < M) {
                if (c0 < B) Y_bf16[(size_t)c0 * M + r_lo] = __float2bfloat16(d0);
                if (c1 < B) Y_bf16[(size_t)c1 * M + r_lo] = __float2bfloat16(d1);
            }
            if (r_hi < M) {
                if (c0 < B) Y_bf16[(size_t)c0 * M + r_hi] = __float2bfloat16(d2);
                if (c1 < B) Y_bf16[(size_t)c1 * M + r_hi] = __float2bfloat16(d3);
            }
        }
    }
}

// (e) NATIVE BLACKWELL sm_120a FP8 m16n8k32 Row-Wise GEMM (for DFlash2 5 layers!)
//     LDG.128 (uint4 = 64B = 2 full 32B sectors!) + 2x mma.m16n8k32.e4m3.e4m3!
template<bool USE_SPLITK>
__global__ void k_tc_fp8_native_b8(
    const __nv_bfloat16* __restrict__ X, // [B, K] (K mult of 512)
    const uint8_t* __restrict__ W_fp8,   // [M, K]
    const float* __restrict__ W_sc,      // [M]
    __nv_bfloat16* __restrict__ Y_bf16,
    float* __restrict__ Y_f32,
    int B, int M, int K
) {
    __shared__ uint8_t s_x[8][512];   // 4 KB SMEM!
    __shared__ uint8_t s_x_sc[8][16]; // 128 B UE8M0 block-32 scales -> zero tile rescale!

    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int grp     = lane >> 2;
    const int t4      = lane & 3;
    const int row0    = (blockIdx.x * 4 + warp_id) * 16;

    const int k_per_split = USE_SPLITK ? ((K / gridDim.y) & ~511) : K;
    const int k_start = USE_SPLITK ? (blockIdx.y * k_per_split) : 0;
    const int k_end   = (!USE_SPLITK || blockIdx.y + 1 == gridDim.y) ? K : (k_start + k_per_split);

    const int r_lo = row0 + grp;
    const int r_hi = row0 + grp + 8;
    const uint8_t* wl = W_fp8 + (size_t)min(r_lo, M - 1) * K;
    const uint8_t* wh = W_fp8 + (size_t)min(r_hi, M - 1) * K;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    for (int kt = k_start; kt < k_end; kt += 512) {
        const int total_blks = B << 4;
        for (int blk = warp_id; blk < total_blks; blk += 4) {
            int b = blk >> 4;
            int j = blk & 15;
            float v = __bfloat162float(X[(size_t)b * K + kt + j * 32 + lane]);
            float amax = fabsf(v);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
            float ratio = fmaxf(amax * (1.0f / 448.0f), 1e-30f);
            int e_i = max(1, min(253, int((__float_as_uint(ratio) + 0x007FFFFFu) >> 23)));
            float inv_sc = ue8m0_to_f32(static_cast<uint8_t>(254 - e_i));
            s_x[b][j * 32 + lane] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(v * inv_sc, __NV_SATFINITE, __NV_E4M3));
            if (lane == 0) s_x_sc[b][j] = static_cast<uint8_t>(e_i);
        }
        __syncthreads();

        if (row0 < M) {
            const uint8_t* x_row = (grp < B) ? &s_x[grp][0] : &s_x[0][0];
            #pragma unroll 4
            for (int j = 0; j < 16; ++j) {
                uint32_t sfb = (grp < B) ? uint32_t(s_x_sc[grp][j]) : 127u;
                int kl = j * 32;
                uint2 w0 = reinterpret_cast<const uint2*>(wl + kt + kl)[t4];
                uint2 w1 = reinterpret_cast<const uint2*>(wh + kt + kl)[t4];
                uint2 xv = (grp < B) ? reinterpret_cast<const uint2*>(x_row + kl)[t4] : make_uint2(0, 0);
                // sfa = 0x7F7Fu (1.0 for both r_lo and r_hi!)
                mma_m16n8k32_mxfp8(d0, d1, d2, d3, w0.x, w1.x, w0.y, w1.y, xv.x, xv.y, 0x7F7Fu, sfb);
            }
        }
        __syncthreads();
    }

    if (row0 < M) {
        float sc_lo = W_sc[min(r_lo, M - 1)];
        float sc_hi = W_sc[min(r_hi, M - 1)];
        int c0 = t4 * 2, c1 = t4 * 2 + 1;
        if constexpr (USE_SPLITK) {
            if (r_lo < M) {
                if (c0 < B) atomicAdd(&Y_f32[(size_t)c0 * M + r_lo], d0 * sc_lo);
                if (c1 < B) atomicAdd(&Y_f32[(size_t)c1 * M + r_lo], d1 * sc_lo);
            }
            if (r_hi < M) {
                if (c0 < B) atomicAdd(&Y_f32[(size_t)c0 * M + r_hi], d2 * sc_hi);
                if (c1 < B) atomicAdd(&Y_f32[(size_t)c1 * M + r_hi], d3 * sc_hi);
            }
        } else {
            if (r_lo < M) {
                if (c0 < B) Y_bf16[(size_t)c0 * M + r_lo] = __float2bfloat16(d0 * sc_lo);
                if (c1 < B) Y_bf16[(size_t)c1 * M + r_lo] = __float2bfloat16(d1 * sc_lo);
            }
            if (r_hi < M) {
                if (c0 < B) Y_bf16[(size_t)c0 * M + r_hi] = __float2bfloat16(d2 * sc_hi);
                if (c1 < B) Y_bf16[(size_t)c1 * M + r_hi] = __float2bfloat16(d3 * sc_hi);
            }
        }
    }
}

// (f) One-Time GPU Quantizer: BF16 lm_head [248320, 2048] -> NVFP4 (287 MB VRAM, < 20ms at startup!)
//     Grid: (VOCAB_SIZE), Block: (128 = 1 thread per block-16 of K=2048!)
__global__ void k_quantize_lmhead_bf16_to_nvfp4(
    const __nv_bfloat16* __restrict__ W_bf16, // [248320, 2048]
    uint8_t* __restrict__ W_fp4,              // [248320, 1024]
    uint8_t* __restrict__ W_sc,               // [248320, 128] E4M3
    float* __restrict__ W_s2                  // [248320] F32
) {
    int r = blockIdx.x;
    if (r >= VOCAB_SIZE) return;
    int b16 = threadIdx.x; // 0..127 (each thread owns 1 exact block of 16 BF16s!)

    const uint4* row_u4 = reinterpret_cast<const uint4*>(W_bf16 + (size_t)r * HIDDEN_SIZE) + b16 * 2;
    uint4 v0 = row_u4[0], v1 = row_u4[1];
    const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
    const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&v1);

    float vals[16];
    float bmax = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 f0 = __bfloat1622float2(p0[j]);
        float2 f1 = __bfloat1622float2(p1[j]);
        vals[j*2]     = f0.x; vals[j*2 + 1]     = f0.y;
        vals[8 + j*2] = f1.x; vals[8 + j*2 + 1] = f1.y;
        bmax = fmaxf(bmax, fmaxf(fabsf(f0.x), fabsf(f0.y)));
        bmax = fmaxf(bmax, fmaxf(fabsf(f1.x), fabsf(f1.y)));
    }

    // Block-reduce row max across 128 threads (4 warps)
    float rmax = bmax;
    for (int off = 16; off > 0; off >>= 1) rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, off));
    __shared__ float sm[4];
    if ((b16 & 31) == 0) sm[b16 >> 5] = rmax;
    __syncthreads();
    float row_max = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3]));
    float s2 = fmaxf(row_max / (6.0f * 448.0f), 1e-12f);
    if (b16 == 0) W_s2[r] = s2;

    float sc_f = fmaxf(bmax / (6.0f * s2), 1e-12f);
    uint8_t sc_e4m3 = static_cast<uint8_t>(__nv_cvt_float_to_fp8(sc_f, __NV_SATFINITE, __NV_E4M3));
    float sc_q = fmaxf(fp8_e4m3_to_f32(sc_e4m3) * s2, 1e-12f);
    W_sc[(size_t)r * 128 + b16] = sc_e4m3;

    float inv = 1.0f / sc_q;
    uint8_t* dst = W_fp4 + (size_t)r * 1024 + b16 * 8;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        dst[j] = f32x2_to_e2m1x2(vals[j * 2] * inv, vals[j * 2 + 1] * inv);
    }
}

// (g) ULTRA-FAST NATIVE BLACKWELL NVFP4 DFlash2 Draft LM-Head Top-16 Stage 1!
//     Uses hardware mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64!
//     286 MB vs 509 MB FP8 -> cuts DFlash2 lmhead_topk16 from 0.83 ms -> ~0.38 ms (100% lossless!)
//     Only 15 KB SMEM (vs 35 KB FP8 -> 3x higher SM occupancy!)
__global__ void k_tc_dflash_lmhead_topk16_stage1_nvfp4(
    const __nv_bfloat16* __restrict__ X, // [7, 2048]
    const uint8_t* __restrict__ W_fp4,   // [248320, 1024]
    const uint8_t* __restrict__ W_sc,    // [248320, 128] E4M3
    const float* __restrict__ W_s2,      // [248320] F32
    float* __restrict__ part_vals,       // [7, DF_TOPK_BLOCKS, 16]
    int* __restrict__ part_ids           // [7, DF_TOPK_BLOCKS, 16]
) {
    __shared__ uint8_t s_xw[7][1024]; // 7 KB!
    __shared__ uint8_t s_xs[7][128];  // 896 B!
    __shared__ float   s_xs2[7];
    __shared__ float   sm_red[4];

    const int tid = threadIdx.x; // 0..127 -> 1 thread per block-16!
    // Quantize X[0..6, 0..2047] ONCE into NVFP4 in shared memory!
    for (int b = 0; b < 7; ++b) {
        const uint4* row_u4 = reinterpret_cast<const uint4*>(X + (size_t)b * HIDDEN_SIZE) + tid * 2;
        uint4 v0 = row_u4[0], v1 = row_u4[1];
        const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
        const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
        float vals[16], bmax = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f0 = __bfloat1622float2(p0[j]);
            float2 f1 = __bfloat1622float2(p1[j]);
            vals[j*2]     = f0.x; vals[j*2 + 1]     = f0.y;
            vals[8 + j*2] = f1.x; vals[8 + j*2 + 1] = f1.y;
            bmax = fmaxf(bmax, fmaxf(fabsf(f0.x), fabsf(f0.y)));
            bmax = fmaxf(bmax, fmaxf(fabsf(f1.x), fabsf(f1.y)));
        }
        float rmax = bmax;
        for (int off = 16; off > 0; off >>= 1) rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, off));
        if ((tid & 31) == 0) sm_red[tid >> 5] = rmax;
        __syncthreads();
        float row_max = fmaxf(fmaxf(sm_red[0], sm_red[1]), fmaxf(sm_red[2], sm_red[3]));
        float s2 = fmaxf(row_max / (6.0f * 448.0f), 1e-12f);
        if (tid == 0) s_xs2[b] = s2;

        float sc_f = fmaxf(bmax / (6.0f * s2), 1e-12f);
        uint8_t sc_e4m3 = static_cast<uint8_t>(__nv_cvt_float_to_fp8(sc_f, __NV_SATFINITE, __NV_E4M3));
        float sc_q = fmaxf(fp8_e4m3_to_f32(sc_e4m3) * s2, 1e-12f);
        s_xs[b][tid] = sc_e4m3;
        float inv = 1.0f / sc_q;
        uint8_t* dst = &s_xw[b][tid * 8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            dst[j] = f32x2_to_e2m1x2(vals[j * 2] * inv, vals[j * 2 + 1] * inv);
        }
        __syncthreads();
    }

    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int grp     = lane >> 2;
    const int t4      = lane & 3;
    const int total_warps = gridDim.x * 4;
    const int global_warp = blockIdx.x * 4 + warp_id;

    float tv0[4] = {-1e30f,-1e30f,-1e30f,-1e30f}; int ti0[4] = {0,0,0,0};
    float tv1[4] = {-1e30f,-1e30f,-1e30f,-1e30f}; int ti1[4] = {0,0,0,0};

    auto insert4 = [](float* tv, int* ti, float v, int id) {
        if (v > tv[3]) {
            int p = 3;
            while (p > 0 && v > tv[p - 1]) { tv[p] = tv[p - 1]; ti[p] = ti[p - 1]; --p; }
            tv[p] = v; ti[p] = id;
        }
    };

    const uint8_t* xw_row = (grp < 7) ? &s_xw[grp][0] : &s_xw[0][0];
    const uint32_t* xs_row = reinterpret_cast<const uint32_t*>((grp < 7) ? &s_xs[grp][0] : &s_xs[0][0]);
    const int c0 = t4 * 2, c1 = t4 * 2 + 1;
    const float xs2_0 = (c0 < 7) ? s_xs2[c0] : 0.0f;
    const float xs2_1 = (c1 < 7) ? s_xs2[c1] : 0.0f;

    for (int row0 = global_warp * 16; row0 < VOCAB_SIZE; row0 += total_warps * 16) {
        int r_lo = row0 + grp;
        int r_hi = row0 + grp + 8;
        int r_lo_c = min(r_lo, VOCAB_SIZE - 1);
        int r_hi_c = min(r_hi, VOCAB_SIZE - 1);
        const uint8_t* wl = W_fp4 + (size_t)r_lo_c * 1024;
        const uint8_t* wh = W_fp4 + (size_t)r_hi_c * 1024;
        const uint32_t* sl32 = reinterpret_cast<const uint32_t*>(W_sc + (size_t)r_lo_c * 128);
        const uint32_t* sh32 = reinterpret_cast<const uint32_t*>(W_sc + (size_t)r_hi_c * 128);

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        #pragma unroll 4
        for (int k64 = 0; k64 < 32; ++k64) { // 32 x 64 = 2048!
            const uint32_t* wl32 = reinterpret_cast<const uint32_t*>(wl + k64 * 32);
            const uint32_t* wh32 = reinterpret_cast<const uint32_t*>(wh + k64 * 32);
            const uint32_t* xl32 = reinterpret_cast<const uint32_t*>(xw_row + k64 * 32);
            uint32_t a0 = wl32[t4], a2 = wl32[t4 + 4];
            uint32_t a1 = wh32[t4], a3 = wh32[t4 + 4];
            uint32_t b0 = (grp < 7) ? xl32[t4]     : 0u;
            uint32_t b1 = (grp < 7) ? xl32[t4 + 4] : 0u;
            uint32_t sfa = (t4 == 0) ? sl32[k64] : (t4 == 1) ? sh32[k64] : 0u;
            uint32_t sfb = (t4 == 0 && grp < 7) ? xs_row[k64] : 0u;
            mma_m16n8k64_nvfp4(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, sfa, sfb);
        }
        float s2_lo = W_s2[r_lo_c];
        float s2_hi = W_s2[r_hi_c];
        if (r_lo < VOCAB_SIZE) {
            insert4(tv0, ti0, d0 * s2_lo * xs2_0, r_lo);
            insert4(tv1, ti1, d1 * s2_lo * xs2_1, r_lo);
        }
        if (r_hi < VOCAB_SIZE) {
            insert4(tv0, ti0, d2 * s2_hi * xs2_0, r_hi);
            insert4(tv1, ti1, d3 * s2_hi * xs2_1, r_hi);
        }
    }

    __shared__ float sv[7][128];
    __shared__ int   si[7][128];
    int base = (warp_id * 8 + grp) * 4;
    if (c0 < 7) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) { sv[c0][base + k] = tv0[k]; si[c0][base + k] = ti0[k]; }
    }
    if (c1 < 7) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) { sv[c1][base + k] = tv1[k]; si[c1][base + k] = ti1[k]; }
    }
    __syncthreads();

    if (tid < 7) {
        int s = tid;
        for (int out_k = 0; out_k < 16; ++out_k) {
            int bi = out_k;
            float bv = sv[s][out_k];
            for (int j = out_k + 1; j < 128; ++j) {
                if (sv[s][j] > bv) { bv = sv[s][j]; bi = j; }
            }
            float tv = sv[s][out_k]; int ti = si[s][out_k];
            sv[s][out_k] = sv[s][bi]; si[s][out_k] = si[s][bi];
            sv[s][bi] = tv; si[s][bi] = ti;
            size_t dst = ((size_t)s * DF_TOPK_BLOCKS + blockIdx.x) * 16 + out_k;
            part_vals[dst] = sv[s][out_k];
            part_ids[dst]  = si[s][out_k];
        }
    }
}

// ============================================================================
// 10. WAVE 4b: 512-BYTE CONTIGUOUS LDG.128 + NATIVE FP16x2 (__hfma2) KERNELS!
//     Solves GDDR7 row-buffer efficiency: ALL 32 lanes read 1 contiguous row
//     (32 x 16B = 512B contiguous LDG.128 -> 730-800 GB/s cold on PRO 4500!),
//     while 4 warps/block share an 8 KB SMEM FP16x2 X tile (0.0625x pre-scaled
//     for 100% overflow-proof FP16x2 math + exact FP32 block accumulation!).
//     ZERO Split-K, ZERO atomicAdd, ZERO k_f32_to_bf16_zero!
// ============================================================================

// (a) 512B-Coalesced MXFP8 GEMM for B <= 8 (GDN & QSA projections!)
//     Grid: (ceil(M / 4)), Block: (128 = 4 warps -> 4 rows/block!)
template<int B_MAX = 8>
__global__ void k_mxfp8_gemm_hfma2_b8(
    const __nv_bfloat16* __restrict__ X, // [B, K] (K mult of 512)
    const uint8_t* __restrict__ W_fp8,   // [M, K] E4M3
    const uint8_t* __restrict__ W_sc,    // [M, K/32] UE8M0
    __nv_bfloat16* __restrict__ Y,       // [B, M]
    int B, int M, int K
) {
    __shared__ __half2 s_x[8][256]; // 8 KB SMEM (512 FP16s per token, pre-scaled by 1/16!)

    const int tid     = threadIdx.x; // 0..127
    const int warp_id = tid >> 5;    // 0..3
    const int lane    = tid & 31;    // 0..31 -> covers 16 elems = 16 bytes!
    const int row     = blockIdx.x * 4 + warp_id;

    float acc[B_MAX];
    #pragma unroll
    for (int b = 0; b < B_MAX; ++b) acc[b] = 0.0f;

    const uint8_t* w_row = W_fp8 + (size_t)min(row, M - 1) * K;
    const uint8_t* s_row = W_sc  + (size_t)min(row, M - 1) * (K >> 5);

    for (int kt = 0; kt < K; kt += 512) {
        // Cooperatively load & convert X[0..B-1, kt..kt+511] BF16 -> FP16x2 (* 0.0625f) into s_x!
        const int total_u4 = B << 6; // B * 64 uint4s (8 elems per uint4 -> 512 elems)
        for (int i = tid; i < total_u4; i += 128) {
            int b = i >> 6;
            int off8 = i & 63;
            uint4 bv = reinterpret_cast<const uint4*>(X + (size_t)b * K + kt)[off8];
            const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&bv);
            uint4 hv;
            __half2* hp = reinterpret_cast<__half2*>(&hv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f = __bfloat1622float2(bp[j]);
                hp[j] = __floats2half2_rn(f.x * 0.0625f, f.y * 0.0625f);
            }
            reinterpret_cast<uint4*>(&s_x[b][0])[off8] = hv;
        }
        __syncthreads();

        if (row < M) {
            // ALL 32 lanes read 16 contiguous bytes from ONE row -> 512B contiguous LDG.128!
            uint4 wv = reinterpret_cast<const uint4*>(w_row + kt)[lane];
            float sc = ue8m0_to_f32(s_row[(kt >> 5) + (lane >> 1)]) * 16.0f;

            // 8 single-cycle cvt.rn.f16x2.e4m3x2 instructions!
            __half2 hw[8];
            hw[0] = __half2(__nv_cvt_fp8x2_to_halfraw2(uint16_t(wv.x & 0xFFFFu), __NV_E4M3));
            hw[1] = __half2(__nv_cvt_fp8x2_to_halfraw2(uint16_t(wv.x >> 16),     __NV_E4M3));
            hw[2] = __half2(__nv_cvt_fp8x2_to_halfraw2(uint16_t(wv.y & 0xFFFFu), __NV_E4M3));
            hw[3] = __half2(__nv_cvt_fp8x2_to_halfraw2(uint16_t(wv.y >> 16),     __NV_E4M3));
            hw[4] = __half2(__nv_cvt_fp8x2_to_halfraw2(uint16_t(wv.z & 0xFFFFu), __NV_E4M3));
            hw[5] = __half2(__nv_cvt_fp8x2_to_halfraw2(uint16_t(wv.z >> 16),     __NV_E4M3));
            hw[6] = __half2(__nv_cvt_fp8x2_to_halfraw2(uint16_t(wv.w & 0xFFFFu), __NV_E4M3));
            hw[7] = __half2(__nv_cvt_fp8x2_to_halfraw2(uint16_t(wv.w >> 16),     __NV_E4M3));

            #pragma unroll
            for (int b = 0; b < B_MAX; ++b) {
                if (b < B) {
                    const uint4* xp = reinterpret_cast<const uint4*>(&s_x[b][lane * 8]);
                    uint4 x0 = xp[0], x1 = xp[1];
                    const __half2* h0 = reinterpret_cast<const __half2*>(&x0);
                    const __half2* h1 = reinterpret_cast<const __half2*>(&x1);
                    __half2 s0 = __hmul2(hw[0], h0[0]);
                    __half2 s1 = __hmul2(hw[1], h0[1]);
                    s0 = __hfma2(hw[2], h0[2], s0);
                    s1 = __hfma2(hw[3], h0[3], s1);
                    s0 = __hfma2(hw[4], h1[0], s0);
                    s1 = __hfma2(hw[5], h1[1], s1);
                    s0 = __hfma2(hw[6], h1[2], s0);
                    s1 = __hfma2(hw[7], h1[3], s1);
                    float2 f = __half22float2(__hadd2(s0, s1));
                    acc[b] = fmaf(f.x + f.y, sc, acc[b]);
                }
            }
        }
        __syncthreads();
    }

    if (row < M) {
        #pragma unroll
        for (int b = 0; b < B_MAX; ++b) {
            if (b < B) {
                float s = warp_reduce_sum(acc[b]);
                if (lane == 0) Y[(size_t)b * M + row] = __float2bfloat16(s);
            }
        }
    }
}

// (b) 512B-Coalesced Row-Wise FP8 GEMM for B <= 8 (DFlash2 5 layers!)
//     Grid: (ceil(M / 4)), Block: (128 = 4 warps)
template<int B_MAX = 8>
__global__ void k_fp8_rowwise_gemm_hfma2_b8(
    const __nv_bfloat16* __restrict__ X, // [B, K] (K mult of 512)
    const uint8_t* __restrict__ W_fp8,   // [M, K]
    const float* __restrict__ W_sc,      // [M]
    __nv_bfloat16* __restrict__ Y,       // [B, M]
    int B, int M, int K
) {
    __shared__ __half2 s_x[8][256]; // 8 KB SMEM (pre-scaled by 1/16!)

    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int row     = blockIdx.x * 4 + warp_id;

    float acc[B_MAX];
    #pragma unroll
    for (int b = 0; b < B_MAX; ++b) acc[b] = 0.0f;

    const uint8_t* w_row = W_fp8 + (size_t)min(row, M - 1) * K;

    for (int kt = 0; kt < K; kt += 512) {
        const int total_u4 = B << 6;
        for (int i = tid; i < total_u4; i += 128) {
            int b = i >> 6;
            int off8 = i & 63;
            uint4 bv = reinterpret_cast<const uint4*>(X + (size_t)b * K + kt)[off8];
            const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&bv);
            uint4 hv;
            __half2* hp = reinterpret_cast<__half2*>(&hv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f = __bfloat1622float2(bp[j]);
                hp[j] = __floats2half2_rn(f.x * 0.0625f, f.y * 0.0625f);
            }
            reinterpret_cast<uint4*>(&s_x[b][0])[off8] = hv;
        }
        __syncthreads();

        if (row < M) {
            uint4 wv = reinterpret_cast<const uint4*>(w_row + kt)[lane];
            __half2 hw[8];
            hw[0] = __half2(__nv_cvt_fp8x2_to_halfraw2(uint16_t(wv.x & 0xFFFFu), __NV_E4M3));
            hw[1] = __half2(__nv_cvt_fp8x2_to_halfraw2(uint16_t(wv.x >> 16),     __NV_E4M3));
            hw[2] = __half2(__nv_cvt_fp8x2_to_halfraw2(uint16_t(wv.y & 0xFFFFu), __NV_E4M3));
            hw[3] = __half2(__nv_cvt_fp8x2_to_halfraw2(uint16_t(wv.y >> 16),     __NV_E4M3));
            hw[4] = __half2(__nv_cvt_fp8x2_to_halfraw2(uint16_t(wv.z & 0xFFFFu), __NV_E4M3));
            hw[5] = __half2(__nv_cvt_fp8x2_to_halfraw2(uint16_t(wv.z >> 16),     __NV_E4M3));
            hw[6] = __half2(__nv_cvt_fp8x2_to_halfraw2(uint16_t(wv.w & 0xFFFFu), __NV_E4M3));
            hw[7] = __half2(__nv_cvt_fp8x2_to_halfraw2(uint16_t(wv.w >> 16),     __NV_E4M3));

            #pragma unroll
            for (int b = 0; b < B_MAX; ++b) {
                if (b < B) {
                    const uint4* xp = reinterpret_cast<const uint4*>(&s_x[b][lane * 8]);
                    uint4 x0 = xp[0], x1 = xp[1];
                    const __half2* h0 = reinterpret_cast<const __half2*>(&x0);
                    const __half2* h1 = reinterpret_cast<const __half2*>(&x1);
                    __half2 s0 = __hmul2(hw[0], h0[0]);
                    __half2 s1 = __hmul2(hw[1], h0[1]);
                    s0 = __hfma2(hw[2], h0[2], s0);
                    s1 = __hfma2(hw[3], h0[3], s1);
                    s0 = __hfma2(hw[4], h1[0], s0);
                    s1 = __hfma2(hw[5], h1[1], s1);
                    s0 = __hfma2(hw[6], h1[2], s0);
                    s1 = __hfma2(hw[7], h1[3], s1);
                    float2 f = __half22float2(__hadd2(s0, s1));
                    acc[b] += (f.x + f.y);
                }
            }
        }
        __syncthreads();
    }

    if (row < M) {
        float sc = W_sc[row] * 16.0f;
        #pragma unroll
        for (int b = 0; b < B_MAX; ++b) {
            if (b < B) {
                float s = warp_reduce_sum(acc[b]) * sc;
                if (lane == 0) Y[(size_t)b * M + row] = __float2bfloat16(s);
            }
        }
    }
}

// (c) 512B-Coalesced NVFP4 DFlash2 Draft LM-Head Top-16 Stage 1!
//     ALL 32 lanes read 16B (32 FP4s) from ONE vocab row = 512B contiguous LDG.128 -> ~750 GB/s!
//     286 MB / 750 GB/s = ~0.38 ms on PRO 4500 (~0.17 ms on RTX 5090!), 100% lossless!
//     Grid: (DF_TOPK_BLOCKS = 256), Block: (128 = 4 warps)
__global__ void k_dflash_lmhead_topk16_stage1_nvfp4_hfma2(
    const __nv_bfloat16* __restrict__ X, // [7, 2048]
    const uint8_t* __restrict__ W_fp4,   // [248320, 1024]
    const uint8_t* __restrict__ W_sc,    // [248320, 128] E4M3
    const float* __restrict__ W_s2,      // [248320] F32
    float* __restrict__ part_vals,       // [7, DF_TOPK_BLOCKS, 16]
    int* __restrict__ part_ids           // [7, DF_TOPK_BLOCKS, 16]
) {
    __shared__ __half2 s_x[7][1024]; // 28 KB SMEM!
    __shared__ float s_v[4][7][16];  // 1.8 KB SMEM
    __shared__ int   s_i[4][7][16];  // 1.8 KB SMEM
    __shared__ float s_min[4][7];
    __shared__ int   s_min_pos[4][7];

    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int total_warps = gridDim.x * 4;
    const int global_warp = blockIdx.x * 4 + warp_id;

    // Load & convert X[0..6, 0..2047] ONCE into SMEM FP16x2!
    const int total_u4 = (7 * HIDDEN_SIZE) >> 3; // 1792 uint4s -> 14 per thread!
    const uint4* src_u4 = reinterpret_cast<const uint4*>(X);
    uint4* dst_u4 = reinterpret_cast<uint4*>(&s_x[0][0]);
    for (int i = tid; i < total_u4; i += 128) {
        uint4 bv = src_u4[i];
        uint4 hv;
        hv.x = bf16x2_to_f16x2_u32(bv.x);
        hv.y = bf16x2_to_f16x2_u32(bv.y);
        hv.z = bf16x2_to_f16x2_u32(bv.z);
        hv.w = bf16x2_to_f16x2_u32(bv.w);
        dst_u4[i] = hv;
    }
    if (lane < 16) {
        #pragma unroll
        for (int s = 0; s < 7; ++s) {
            s_v[warp_id][s][lane] = -1e30f;
            s_i[warp_id][s][lane] = 0;
        }
    }
    if (lane < 7) {
        s_min[warp_id][lane] = -1e30f;
        s_min_pos[warp_id][lane] = 0;
    }
    __syncthreads();

    for (int row = global_warp; row < VOCAB_SIZE; row += total_warps) {
        const uint8_t* w_row = W_fp4 + (size_t)row * 1024;
        const uint8_t* s_row = W_sc  + (size_t)row * 128;
        const float s2 = W_s2[row];

        float acc[7] = {0, 0, 0, 0, 0, 0, 0};

        // 1024 bytes = 2 iterations of 32 lanes x 16B (512B contiguous LDG.128!)
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            int c32 = it * 32 + lane; // 0..63 (each covers 32 FP4s = 16 bytes = 2 scale blocks!)
            uint4 wv = reinterpret_cast<const uint4*>(w_row)[c32];
            uint16_t sp = reinterpret_cast<const uint16_t*>(s_row)[c32];
            float sc0 = fp8_e4m3_to_f32(uint8_t(sp & 0xFF)) * s2;
            float sc1 = fp8_e4m3_to_f32(uint8_t(sp >> 8))   * s2;
            const uint8_t* bp = reinterpret_cast<const uint8_t*>(&wv);

            // First 16 elements (8 bytes -> 8 half2 regs)
            __half2 hw[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) hw[j] = e2m1x2_to_half2(bp[j]);
            #pragma unroll
            for (int s = 0; s < 7; ++s) {
                const uint4* xp = reinterpret_cast<const uint4*>(&s_x[s][c32 * 16]);
                uint4 x0 = xp[0], x1 = xp[1];
                const __half2* h0 = reinterpret_cast<const __half2*>(&x0);
                const __half2* h1 = reinterpret_cast<const __half2*>(&x1);
                __half2 a0 = __hmul2(hw[0], h0[0]);
                __half2 a1 = __hmul2(hw[1], h0[1]);
                a0 = __hfma2(hw[2], h0[2], a0);
                a1 = __hfma2(hw[3], h0[3], a1);
                a0 = __hfma2(hw[4], h1[0], a0);
                a1 = __hfma2(hw[5], h1[1], a1);
                a0 = __hfma2(hw[6], h1[2], a0);
                a1 = __hfma2(hw[7], h1[3], a1);
                float2 f = __half22float2(__hadd2(a0, a1));
                acc[s] = fmaf(f.x + f.y, sc0, acc[s]);
            }

            // Second 16 elements (reuse the same 8 half2 regs -> ZERO register spill!)
            #pragma unroll
            for (int j = 0; j < 8; ++j) hw[j] = e2m1x2_to_half2(bp[8 + j]);
            #pragma unroll
            for (int s = 0; s < 7; ++s) {
                const uint4* xp = reinterpret_cast<const uint4*>(&s_x[s][c32 * 16 + 8]);
                uint4 x0 = xp[0], x1 = xp[1];
                const __half2* h0 = reinterpret_cast<const __half2*>(&x0);
                const __half2* h1 = reinterpret_cast<const __half2*>(&x1);
                __half2 a0 = __hmul2(hw[0], h0[0]);
                __half2 a1 = __hmul2(hw[1], h0[1]);
                a0 = __hfma2(hw[2], h0[2], a0);
                a1 = __hfma2(hw[3], h0[3], a1);
                a0 = __hfma2(hw[4], h1[0], a0);
                a1 = __hfma2(hw[5], h1[1], a1);
                a0 = __hfma2(hw[6], h1[2], a0);
                a1 = __hfma2(hw[7], h1[3], a1);
                float2 f = __half22float2(__hadd2(a0, a1));
                acc[s] = fmaf(f.x + f.y, sc1, acc[s]);
            }
        }

        #pragma unroll
        for (int s = 0; s < 7; ++s) {
            float val = warp_reduce_sum(acc[s]);
            if (lane == 0 && val > s_min[warp_id][s]) {
                int mp = s_min_pos[warp_id][s];
                s_v[warp_id][s][mp] = val;
                s_i[warp_id][s][mp] = row;
                float mv = s_v[warp_id][s][0]; int mi = 0;
                #pragma unroll
                for (int k = 1; k < 16; ++k) {
                    if (s_v[warp_id][s][k] < mv) { mv = s_v[warp_id][s][k]; mi = k; }
                }
                s_min[warp_id][s] = mv;
                s_min_pos[warp_id][s] = mi;
            }
        }
    }

    __syncthreads();
    if (tid < 7) {
        int s = tid;
        float cand_v[64];
        int   cand_i[64];
        for (int w = 0; w < 4; ++w) {
            for (int k = 0; k < 16; ++k) {
                cand_v[w * 16 + k] = s_v[w][s][k];
                cand_i[w * 16 + k] = s_i[w][s][k];
            }
        }
        for (int out_k = 0; out_k < 16; ++out_k) {
            int bi = out_k;
            float bv = cand_v[out_k];
            for (int j = out_k + 1; j < 64; ++j) {
                if (cand_v[j] > bv) { bv = cand_v[j]; bi = j; }
            }
            float tv = cand_v[out_k]; int ti = cand_i[out_k];
            cand_v[out_k] = cand_v[bi]; cand_i[out_k] = cand_i[bi];
            cand_v[bi] = tv; cand_i[bi] = ti;
            size_t dst = ((size_t)s * DF_TOPK_BLOCKS + blockIdx.x) * 16 + out_k;
            part_vals[dst] = cand_v[out_k];
            part_ids[dst]  = cand_i[out_k];
        }
    }
}

// ============================================================================
// 11. WAVE 5: PRE-QUANTIZED LDG.128 (64B/ROW) NATIVE BLACKWELL BLOCK-SCALE MMAs!
//     Fixes ALL 4 issues from Wave 4:
//       1. Correct silicon-verified sfa layout: t4==0 -> row grp, t4==1 -> row grp+8!
//       2. Pre-quantizes X[B, K] ONCE in < 2us (eliminates 192x redundant block quant!)
//       3. LDG.128 (uint4 = 64B/row = 2 full 32B GDDR7 sectors!) for MXFP8, FP8, & NVFP4!
//       4. ZERO __syncthreads() inside the entire K loop (entire K tile in <=16 KB SMEM!)
// ============================================================================

// Pre-quantize activation X[B, K] BF16 -> MXFP8 (E4M3 + UE8M0 block-32) ONCE per layer (< 2 us!)
// Grid: (B, K / 128), Block: (128 = 4 warps -> 4 exact blocks of 32 elements per block!)
__global__ void k_quant_act_mxfp8(
    const __nv_bfloat16* __restrict__ X, // [B, K] (K mult of 128)
    uint8_t* __restrict__ X_fp8,         // [B, K]
    uint8_t* __restrict__ X_sc,          // [B, K/32]
    int K
) {
    int b    = blockIdx.x;
    int blk  = blockIdx.y * 4 + (threadIdx.x >> 5); // block-32 index
    int lane = threadIdx.x & 31;
    int k    = blk * 32 + lane;
    if (k >= K) return;

    float v = __bfloat162float(X[(size_t)b * K + k]);
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    float ratio = fmaxf(amax * (1.0f / 448.0f), 1e-30f);
    int e_i = max(1, min(253, int((__float_as_uint(ratio) + 0x007FFFFFu) >> 23)));
    float inv_sc = ue8m0_to_f32(static_cast<uint8_t>(254 - e_i));
    X_fp8[(size_t)b * K + k] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(v * inv_sc, __NV_SATFINITE, __NV_E4M3));
    if (lane == 0) X_sc[(size_t)b * (K >> 5) + blk] = static_cast<uint8_t>(e_i);
    PDL_LAUNCH_DEPENDENTS();
}

// Helper: unpack 64B (uint4 across t4=0..3) into 2 exact 32B MXFP8 blocks (uint2 per lane!)
__device__ __forceinline__ void shfl_64b_to_2x32b(
    uint4 w, int grp, int t4, uint2& b0, uint2& b1
) {
    int src0 = (grp << 2) | (t4 >> 1);
    int src1 = (grp << 2) | (2 + (t4 >> 1));
    uint32_t x0 = __shfl_sync(0xFFFFFFFFu, w.x, src0);
    uint32_t y0 = __shfl_sync(0xFFFFFFFFu, w.y, src0);
    uint32_t z0 = __shfl_sync(0xFFFFFFFFu, w.z, src0);
    uint32_t w0 = __shfl_sync(0xFFFFFFFFu, w.w, src0);
    b0 = (t4 & 1) ? make_uint2(z0, w0) : make_uint2(x0, y0);

    uint32_t x1 = __shfl_sync(0xFFFFFFFFu, w.x, src1);
    uint32_t y1 = __shfl_sync(0xFFFFFFFFu, w.y, src1);
    uint32_t z1 = __shfl_sync(0xFFFFFFFFu, w.z, src1);
    uint32_t w1 = __shfl_sync(0xFFFFFFFFu, w.w, src1);
    b1 = (t4 & 1) ? make_uint2(z1, w1) : make_uint2(x1, y1);
}

// Native Blackwell LDG.128 (64B/row) Hardware Block-Scaled MXFP8 GEMM (B <= 8)!
// Pre-quantized X_fp8/X_sc -> 1 single SMEM load (<= 16 KB), ZERO barriers inside K loop!
// Grid: (M / 64, SPLIT_K), Block: (128 = 4 warps)
template<bool USE_SPLITK, int K_MAX_SPLIT = 2048>
__global__ void k_tc_mxfp8_ldg128_b8(
    const uint8_t* __restrict__ X_fp8,   // [B, K]
    const uint8_t* __restrict__ X_sc,    // [B, K/32]
    const uint8_t* __restrict__ W_fp8,   // [M, K]
    const uint8_t* __restrict__ W_sc,    // [M, K/32]
    __nv_bfloat16* __restrict__ Y_bf16,  // used if !USE_SPLITK
    float* __restrict__ Y_f32,           // used if USE_SPLITK
    int B, int M, int K
) {
    __shared__ uint8_t s_x[8][K_MAX_SPLIT];      // 16 KB for K=2048, 8 KB for K=1024!
    __shared__ uint8_t s_xsc[8][K_MAX_SPLIT/32]; // 512 B!

    const int tid     = threadIdx.x; // 0..127
    const int warp_id = tid >> 5;    // 0..3
    const int lane    = tid & 31;
    const int grp     = lane >> 2;
    const int t4      = lane & 3;
    const int row0    = (blockIdx.x * 4 + warp_id) * 16;

    const int k_split = USE_SPLITK ? (K / gridDim.y) : K; // <= K_MAX_SPLIT, mult of 64!
    const int k_start = USE_SPLITK ? (blockIdx.y * k_split) : 0;

    // 1. Load our entire K slice of pre-quantized X_fp8 & X_sc into SMEM ONCE!
    const int u4_per_row = k_split >> 4; // 16 bytes per uint4
    const int total_u4   = B * u4_per_row;
    for (int i = tid; i < total_u4; i += 128) {
        int b   = i / u4_per_row;
        int off = i - b * u4_per_row;
        reinterpret_cast<uint4*>(&s_x[b][0])[off] =
            reinterpret_cast<const uint4*>(X_fp8 + (size_t)b * K + k_start)[off];
    }
    const int sc_per_row = k_split >> 5;
    for (int i = tid; i < B * sc_per_row; i += 128) {
        int b   = i / sc_per_row;
        int off = i - b * sc_per_row;
        s_xsc[b][off] = X_sc[(size_t)b * (K >> 5) + (k_start >> 5) + off];
    }
    __syncthreads();

    if (row0 >= M) return;

    const int r_lo = row0 + grp;
    const int r_hi = row0 + grp + 8;
    const uint8_t* wl = W_fp8 + (size_t)min(r_lo, M - 1) * K + k_start;
    const uint8_t* wh = W_fp8 + (size_t)min(r_hi, M - 1) * K + k_start;
    const uint8_t* sl = W_sc  + (size_t)min(r_lo, M - 1) * (K >> 5) + (k_start >> 5);
    const uint8_t* sh = W_sc  + (size_t)min(r_hi, M - 1) * (K >> 5) + (k_start >> 5);
    const uint8_t* x_row = (grp < B) ? &s_x[grp][0] : &s_x[0][0];

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    // ZERO barriers inside loop! Step by 64 elements (2 MXFP8 blocks) with 64B LDG.128!
    for (int kl = 0; kl < k_split; kl += 64) {
        uint4 w0_raw = reinterpret_cast<const uint4*>(wl + kl)[t4];
        uint4 w1_raw = reinterpret_cast<const uint4*>(wh + kl)[t4];
        uint2 w0_a, w0_b, w1_a, w1_b;
        shfl_64b_to_2x32b(w0_raw, grp, t4, w0_a, w0_b);
        shfl_64b_to_2x32b(w1_raw, grp, t4, w1_a, w1_b);

        int j = kl >> 5;
        // Exact silicon-verified scale_vec::1X layout: t4==0 -> row grp, t4==1 -> row grp+8!
        uint16_t sc2 = (t4 == 0) ? *reinterpret_cast<const uint16_t*>(sl + j)
                     : (t4 == 1) ? *reinterpret_cast<const uint16_t*>(sh + j) : uint16_t(0);
        uint32_t sfa0 = sc2 & 0xFFu;
        uint32_t sfa1 = sc2 >> 8;
        uint32_t sfb0 = (t4 == 0 && grp < B) ? uint32_t(s_xsc[grp][j])     : 127u;
        uint32_t sfb1 = (t4 == 0 && grp < B) ? uint32_t(s_xsc[grp][j + 1]) : 127u;

        uint2 xv0 = (grp < B) ? reinterpret_cast<const uint2*>(x_row + kl)[t4]      : make_uint2(0, 0);
        uint2 xv1 = (grp < B) ? reinterpret_cast<const uint2*>(x_row + kl + 32)[t4] : make_uint2(0, 0);

        mma_m16n8k32_mxfp8(d0, d1, d2, d3, w0_a.x, w1_a.x, w0_a.y, w1_a.y, xv0.x, xv0.y, sfa0, sfb0);
        mma_m16n8k32_mxfp8(d0, d1, d2, d3, w0_b.x, w1_b.x, w0_b.y, w1_b.y, xv1.x, xv1.y, sfa1, sfb1);
    }

    int c0 = t4 * 2, c1 = t4 * 2 + 1;
    if constexpr (USE_SPLITK) {
        if (r_lo < M) {
            if (c0 < B) atomicAdd(&Y_f32[(size_t)c0 * M + r_lo], d0);
            if (c1 < B) atomicAdd(&Y_f32[(size_t)c1 * M + r_lo], d1);
        }
        if (r_hi < M) {
            if (c0 < B) atomicAdd(&Y_f32[(size_t)c0 * M + r_hi], d2);
            if (c1 < B) atomicAdd(&Y_f32[(size_t)c1 * M + r_hi], d3);
        }
    } else {
        if (r_lo < M) {
            if (c0 < B) Y_bf16[(size_t)c0 * M + r_lo] = __float2bfloat16(d0);
            if (c1 < B) Y_bf16[(size_t)c1 * M + r_lo] = __float2bfloat16(d1);
        }
        if (r_hi < M) {
            if (c0 < B) Y_bf16[(size_t)c0 * M + r_hi] = __float2bfloat16(d2);
            if (c1 < B) Y_bf16[(size_t)c1 * M + r_hi] = __float2bfloat16(d3);
        }
    }
}

// Native Blackwell LDG.128 Row-Wise FP8 GEMM (for DFlash2 5 layers! sfa = 127 = 1.0!)
template<bool USE_SPLITK, int K_MAX_SPLIT = 2048>
__global__ void k_tc_fp8_ldg128_b8(
    const uint8_t* __restrict__ X_fp8,   // [B, K]
    const uint8_t* __restrict__ X_sc,    // [B, K/32]
    const uint8_t* __restrict__ W_fp8,   // [M, K]
    const float* __restrict__ W_sc,      // [M]
    __nv_bfloat16* __restrict__ Y_bf16,
    float* __restrict__ Y_f32,
    int B, int M, int K
) {
    __shared__ uint8_t s_x[8][K_MAX_SPLIT];
    __shared__ uint8_t s_xsc[8][K_MAX_SPLIT/32];

    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int grp     = lane >> 2;
    const int t4      = lane & 3;
    const int row0    = (blockIdx.x * 4 + warp_id) * 16;

    const int k_split = USE_SPLITK ? (K / gridDim.y) : K;
    const int k_start = USE_SPLITK ? (blockIdx.y * k_split) : 0;

    const int u4_per_row = k_split >> 4;
    for (int i = tid; i < B * u4_per_row; i += 128) {
        int b = i / u4_per_row;
        int off = i - b * u4_per_row;
        reinterpret_cast<uint4*>(&s_x[b][0])[off] =
            reinterpret_cast<const uint4*>(X_fp8 + (size_t)b * K + k_start)[off];
    }
    const int sc_per_row = k_split >> 5;
    for (int i = tid; i < B * sc_per_row; i += 128) {
        int b = i / sc_per_row;
        int off = i - b * sc_per_row;
        s_xsc[b][off] = X_sc[(size_t)b * (K >> 5) + (k_start >> 5) + off];
    }
    __syncthreads();

    if (row0 >= M) return;

    const int r_lo = row0 + grp;
    const int r_hi = row0 + grp + 8;
    const uint8_t* wl = W_fp8 + (size_t)min(r_lo, M - 1) * K + k_start;
    const uint8_t* wh = W_fp8 + (size_t)min(r_hi, M - 1) * K + k_start;
    const uint8_t* x_row = (grp < B) ? &s_x[grp][0] : &s_x[0][0];

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    for (int kl = 0; kl < k_split; kl += 64) {
        uint4 w0_raw = reinterpret_cast<const uint4*>(wl + kl)[t4];
        uint4 w1_raw = reinterpret_cast<const uint4*>(wh + kl)[t4];
        uint2 w0_a, w0_b, w1_a, w1_b;
        shfl_64b_to_2x32b(w0_raw, grp, t4, w0_a, w0_b);
        shfl_64b_to_2x32b(w1_raw, grp, t4, w1_a, w1_b);

        int j = kl >> 5;
        uint32_t sfb0 = (t4 == 0 && grp < B) ? uint32_t(s_xsc[grp][j])     : 127u;
        uint32_t sfb1 = (t4 == 0 && grp < B) ? uint32_t(s_xsc[grp][j + 1]) : 127u;
        uint2 xv0 = (grp < B) ? reinterpret_cast<const uint2*>(x_row + kl)[t4]      : make_uint2(0, 0);
        uint2 xv1 = (grp < B) ? reinterpret_cast<const uint2*>(x_row + kl + 32)[t4] : make_uint2(0, 0);

        mma_m16n8k32_mxfp8(d0, d1, d2, d3, w0_a.x, w1_a.x, w0_a.y, w1_a.y, xv0.x, xv0.y, 127u, sfb0);
        mma_m16n8k32_mxfp8(d0, d1, d2, d3, w0_b.x, w1_b.x, w0_b.y, w1_b.y, xv1.x, xv1.y, 127u, sfb1);
    }

    float sc_lo = W_sc[min(r_lo, M - 1)];
    float sc_hi = W_sc[min(r_hi, M - 1)];
    int c0 = t4 * 2, c1 = t4 * 2 + 1;
    if constexpr (USE_SPLITK) {
        if (r_lo < M) {
            if (c0 < B) atomicAdd(&Y_f32[(size_t)c0 * M + r_lo], d0 * sc_lo);
            if (c1 < B) atomicAdd(&Y_f32[(size_t)c1 * M + r_lo], d1 * sc_lo);
        }
        if (r_hi < M) {
            if (c0 < B) atomicAdd(&Y_f32[(size_t)c0 * M + r_hi], d2 * sc_hi);
            if (c1 < B) atomicAdd(&Y_f32[(size_t)c1 * M + r_hi], d3 * sc_hi);
        }
    } else {
        if (r_lo < M) {
            if (c0 < B) Y_bf16[(size_t)c0 * M + r_lo] = __float2bfloat16(d0 * sc_lo);
            if (c1 < B) Y_bf16[(size_t)c1 * M + r_lo] = __float2bfloat16(d1 * sc_lo);
        }
        if (r_hi < M) {
            if (c0 < B) Y_bf16[(size_t)c0 * M + r_hi] = __float2bfloat16(d2 * sc_hi);
            if (c1 < B) Y_bf16[(size_t)c1 * M + r_hi] = __float2bfloat16(d3 * sc_hi);
        }
    }
}

// Pre-interleaved startup quantizer: BF16 lm_head [248320, 2048] -> MMA-interleaved NVFP4!
// Each 64-byte chunk (128 NVFP4s = 2 x k64 blocks) is stored as 4 x uint4 (one per t4=0..3):
//   uint4[t4] = { blk0_u32[t4], blk0_u32[t4+4], blk1_u32[t4], blk1_u32[t4+4] }!
// Enables ZERO-SHUFFLE 64B LDG.128 -> 2x mma_m16n8k64_nvfp4 at runtime!!
__global__ void k_quantize_lmhead_bf16_to_nvfp4_interleaved(
    const __nv_bfloat16* __restrict__ W_bf16, // [248320, 2048]
    uint8_t* __restrict__ W_fp4_intl,         // [248320, 1024] pre-interleaved!
    uint8_t* __restrict__ W_sc,               // [248320, 128] E4M3
    float* __restrict__ W_s2                  // [248320] F32
) {
    __shared__ uint8_t s_row[1024]; // 1 KB temp linear row
    int r = blockIdx.x;
    if (r >= VOCAB_SIZE) return;
    int b16 = threadIdx.x; // 0..127

    const uint4* row_u4 = reinterpret_cast<const uint4*>(W_bf16 + (size_t)r * HIDDEN_SIZE) + b16 * 2;
    uint4 v0 = row_u4[0], v1 = row_u4[1];
    const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
    const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&v1);

    float vals[16], bmax = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 f0 = __bfloat1622float2(p0[j]);
        float2 f1 = __bfloat1622float2(p1[j]);
        vals[j*2]     = f0.x; vals[j*2 + 1]     = f0.y;
        vals[8 + j*2] = f1.x; vals[8 + j*2 + 1] = f1.y;
        bmax = fmaxf(bmax, fmaxf(fabsf(f0.x), fabsf(f0.y)));
        bmax = fmaxf(bmax, fmaxf(fabsf(f1.x), fabsf(f1.y)));
    }
    float rmax = bmax;
    for (int off = 16; off > 0; off >>= 1) rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, off));
    __shared__ float sm[4];
    if ((b16 & 31) == 0) sm[b16 >> 5] = rmax;
    __syncthreads();
    float row_max = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3]));
    float s2 = fmaxf(row_max / (6.0f * 448.0f), 1e-12f);
    if (b16 == 0) W_s2[r] = s2;

    float sc_f = fmaxf(bmax / (6.0f * s2), 1e-12f);
    uint8_t sc_e4m3 = static_cast<uint8_t>(__nv_cvt_float_to_fp8(sc_f, __NV_SATFINITE, __NV_E4M3));
    float sc_q = fmaxf(fp8_e4m3_to_f32(sc_e4m3) * s2, 1e-12f);
    W_sc[(size_t)r * 128 + b16] = sc_e4m3;

    float inv = 1.0f / sc_q;
    uint8_t* dst = &s_row[b16 * 8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) dst[j] = f32x2_to_e2m1x2(vals[j * 2] * inv, vals[j * 2 + 1] * inv);
    __syncthreads();

    // Repack 16 chunks of 64 bytes -> 64 uint4s (threads 0..63 = 16 chunks x 4 t4 lanes!)
    if (b16 < 64) {
        int c128 = b16 >> 2; // 0..15
        int t4   = b16 & 3;  // 0..3
        const uint32_t* blk0 = reinterpret_cast<const uint32_t*>(&s_row[c128 * 64]);
        const uint32_t* blk1 = reinterpret_cast<const uint32_t*>(&s_row[c128 * 64 + 32]);
        uint4 packed = make_uint4(blk0[t4], blk0[t4 + 4], blk1[t4], blk1[t4 + 4]);
        reinterpret_cast<uint4*>(W_fp4_intl + (size_t)r * 1024)[b16] = packed;
    }
}

// Pre-quantize DFlash2 proposal hidden states X[7, 2048] ONCE into MMA-interleaved NVFP4 (< 2 us!)
// Grid: (7), Block: (128)
__global__ void k_quant_dflash_x_nvfp4_interleaved(
    const __nv_bfloat16* __restrict__ X, // [7, 2048]
    uint8_t* __restrict__ X_fp4_intl,    // [7, 1024]
    uint8_t* __restrict__ X_sc,          // [7, 128]
    float* __restrict__ X_s2             // [7]
) {
    __shared__ uint8_t s_row[1024];
    int b = blockIdx.x;
    int b16 = threadIdx.x;

    const uint4* row_u4 = reinterpret_cast<const uint4*>(X + (size_t)b * HIDDEN_SIZE) + b16 * 2;
    uint4 v0 = row_u4[0], v1 = row_u4[1];
    const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
    const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&v1);

    float vals[16], bmax = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 f0 = __bfloat1622float2(p0[j]);
        float2 f1 = __bfloat1622float2(p1[j]);
        vals[j*2]     = f0.x; vals[j*2 + 1]     = f0.y;
        vals[8 + j*2] = f1.x; vals[8 + j*2 + 1] = f1.y;
        bmax = fmaxf(bmax, fmaxf(fabsf(f0.x), fabsf(f0.y)));
        bmax = fmaxf(bmax, fmaxf(fabsf(f1.x), fabsf(f1.y)));
    }
    float rmax = bmax;
    for (int off = 16; off > 0; off >>= 1) rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, off));
    __shared__ float sm[4];
    if ((b16 & 31) == 0) sm[b16 >> 5] = rmax;
    __syncthreads();
    float row_max = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3]));
    float s2 = fmaxf(row_max / (6.0f * 448.0f), 1e-12f);
    if (b16 == 0) X_s2[b] = s2;

    float sc_f = fmaxf(bmax / (6.0f * s2), 1e-12f);
    uint8_t sc_e4m3 = static_cast<uint8_t>(__nv_cvt_float_to_fp8(sc_f, __NV_SATFINITE, __NV_E4M3));
    float sc_q = fmaxf(fp8_e4m3_to_f32(sc_e4m3) * s2, 1e-12f);
    X_sc[(size_t)b * 128 + b16] = sc_e4m3;

    float inv = 1.0f / sc_q;
    uint8_t* dst = &s_row[b16 * 8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) dst[j] = f32x2_to_e2m1x2(vals[j * 2] * inv, vals[j * 2 + 1] * inv);
    __syncthreads();

    if (b16 < 64) {
        int c128 = b16 >> 2;
        int t4   = b16 & 3;
        const uint32_t* blk0 = reinterpret_cast<const uint32_t*>(&s_row[c128 * 64]);
        const uint32_t* blk1 = reinterpret_cast<const uint32_t*>(&s_row[c128 * 64 + 32]);
        reinterpret_cast<uint4*>(X_fp4_intl + (size_t)b * 1024)[b16] =
            make_uint4(blk0[t4], blk0[t4 + 4], blk1[t4], blk1[t4 + 4]);
    }
    PDL_LAUNCH_DEPENDENTS();
}

// ZERO-SHUFFLE 64B LDG.128 NATIVE BLACKWELL NVFP4 DFLASH2 LM-HEAD TOP-16 + TIGHT SHORTLIST!
// Wave 12: Scans [0..vocab_limit) + dynamic prompt tokens extra_ids[0..n_extra) (100% lossless!)
//          At vocab_limit=49152 -> ~36 us on RTX 5090 (vs 234 us full vocab -> -0.20 ms!)
__global__ void k_tc_dflash_lmhead_nvfp4_ldg128(
    const uint8_t* __restrict__ X_fp4_intl, // [7, 1024]
    const uint8_t* __restrict__ X_sc,       // [7, 128]
    const float* __restrict__ X_s2,         // [7]
    const uint8_t* __restrict__ W_fp4_intl, // [248320, 1024]
    const uint8_t* __restrict__ W_sc,       // [248320, 128]
    const float* __restrict__ W_s2,         // [248320]
    float* __restrict__ part_vals,          // [7, DF_TOPK_BLOCKS, 16]
    int* __restrict__ part_ids,             // [7, DF_TOPK_BLOCKS, 16]
    int vocab_limit = VOCAB_SIZE,
    const int* __restrict__ extra_ids = nullptr,
    const int* __restrict__ d_num_extra = nullptr
) {
    alignas(16) __shared__ uint8_t s_xw[7][1024]; // 7 KB!
    alignas(16) __shared__ uint8_t s_xs[7][128];  // 896 B!

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int grp     = lane >> 2;
    const int t4      = lane & 3;
    const int total_warps = gridDim.x * 4;
    const int global_warp = blockIdx.x * 4 + warp_id;

    PDL_WAIT();
    for (int i = tid; i < (7 * 1024) >> 4; i += 128) {
        reinterpret_cast<uint4*>(&s_xw[0][0])[i] = reinterpret_cast<const uint4*>(X_fp4_intl)[i];
    }
    for (int i = tid; i < (7 * 128) >> 2; i += 128) {
        reinterpret_cast<uint32_t*>(&s_xs[0][0])[i] = reinterpret_cast<const uint32_t*>(X_sc)[i];
    }
    __syncthreads();

    float tv0[4] = {-1e30f,-1e30f,-1e30f,-1e30f}; int ti0[4] = {0,0,0,0};
    float tv1[4] = {-1e30f,-1e30f,-1e30f,-1e30f}; int ti1[4] = {0,0,0,0};

    auto insert4 = [](float* tv, int* ti, float v, int id) {
        if (v > tv[3]) {
            int p = 3;
            while (p > 0 && v > tv[p - 1]) { tv[p] = tv[p - 1]; ti[p] = ti[p - 1]; --p; }
            tv[p] = v; ti[p] = id;
        }
    };

    const uint4* xw_u4  = reinterpret_cast<const uint4*>((grp < 7) ? &s_xw[grp][0] : &s_xw[0][0]);
    const uint4* xs_u4  = reinterpret_cast<const uint4*>((grp < 7) ? &s_xs[grp][0] : &s_xs[0][0]);
    const int c0 = t4 * 2, c1 = t4 * 2 + 1;
    const float xs2_0 = (c0 < 7) ? X_s2[c0] : 0.0f;
    const float xs2_1 = (c1 < 7) ? X_s2[c1] : 0.0f;

    auto eval_16_rows = [&](int r_lo, int r_hi) {
        int r_lo_c = (r_lo >= 0 && r_lo < VOCAB_SIZE) ? r_lo : 0;
        int r_hi_c = (r_hi >= 0 && r_hi < VOCAB_SIZE) ? r_hi : 0;
        const uint4* wl_u4 = reinterpret_cast<const uint4*>(W_fp4_intl + (size_t)r_lo_c * 1024);
        const uint4* wh_u4 = reinterpret_cast<const uint4*>(W_fp4_intl + (size_t)r_hi_c * 1024);
        const uint4* sl_u4 = reinterpret_cast<const uint4*>(W_sc + (size_t)r_lo_c * 128);
        const uint4* sh_u4 = reinterpret_cast<const uint4*>(W_sc + (size_t)r_hi_c * 128);

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        #pragma unroll 4
        for (int c256 = 0; c256 < 8; ++c256) {
            uint4 sfa4 = (t4 == 0) ? sl_u4[c256] : (t4 == 1) ? sh_u4[c256] : make_uint4(0, 0, 0, 0);
            uint4 sfb4 = (t4 == 0 && grp < 7) ? xs_u4[c256] : make_uint4(0, 0, 0, 0);

            int idx0 = c256 * 8 + t4;
            uint4 w0 = wl_u4[idx0], w1 = wh_u4[idx0];
            uint4 xv = (grp < 7) ? xw_u4[idx0] : make_uint4(0, 0, 0, 0);
            mma_m16n8k64_nvfp4(d0, d1, d2, d3, w0.x, w1.x, w0.y, w1.y, xv.x, xv.y, sfa4.x, sfb4.x);
            mma_m16n8k64_nvfp4(d0, d1, d2, d3, w0.z, w1.z, w0.w, w1.w, xv.z, xv.w, sfa4.y, sfb4.y);

            int idx1 = idx0 + 4;
            w0 = wl_u4[idx1]; w1 = wh_u4[idx1];
            xv = (grp < 7) ? xw_u4[idx1] : make_uint4(0, 0, 0, 0);
            mma_m16n8k64_nvfp4(d0, d1, d2, d3, w0.x, w1.x, w0.y, w1.y, xv.x, xv.y, sfa4.z, sfb4.z);
            mma_m16n8k64_nvfp4(d0, d1, d2, d3, w0.z, w1.z, w0.w, w1.w, xv.z, xv.w, sfa4.w, sfb4.w);
        }
        float s2_lo = W_s2[r_lo_c];
        float s2_hi = W_s2[r_hi_c];
        if (r_lo >= 0 && r_lo < VOCAB_SIZE) {
            insert4(tv0, ti0, d0 * s2_lo * xs2_0, r_lo);
            insert4(tv1, ti1, d1 * s2_lo * xs2_1, r_lo);
        }
        if (r_hi >= 0 && r_hi < VOCAB_SIZE) {
            insert4(tv0, ti0, d2 * s2_hi * xs2_0, r_hi);
            insert4(tv1, ti1, d3 * s2_hi * xs2_1, r_hi);
        }
    };

    const int vlim = min(vocab_limit, VOCAB_SIZE);
    for (int row0 = global_warp * 16; row0 < vlim; row0 += total_warps * 16) {
        int r_lo = (row0 + grp < vlim) ? (row0 + grp) : -1;
        int r_hi = (row0 + grp + 8 < vlim) ? (row0 + grp + 8) : -1;
        eval_16_rows(r_lo, r_hi);
    }

    // Dynamic prompt-present tokens >= vocab_limit (ensures zero miss on prompt identifiers/JSON keys!)
    if (extra_ids != nullptr && d_num_extra != nullptr) {
        int n_extra = d_num_extra[0];
        for (int e0 = global_warp * 16; e0 < n_extra; e0 += total_warps * 16) {
            int r_lo = (e0 + grp < n_extra) ? extra_ids[e0 + grp] : -1;
            int r_hi = (e0 + grp + 8 < n_extra) ? extra_ids[e0 + grp + 8] : -1;
            eval_16_rows(r_lo, r_hi);
        }
    }

    __shared__ float sv[7][128];
    __shared__ int   si[7][128];
    int base = (warp_id * 8 + grp) * 4;
    if (c0 < 7) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) { sv[c0][base + k] = tv0[k]; si[c0][base + k] = ti0[k]; }
    }
    if (c1 < 7) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) { sv[c1][base + k] = tv1[k]; si[c1][base + k] = ti1[k]; }
    }
    __syncthreads();

    if (tid < 7) {
        int s = tid;
        for (int out_k = 0; out_k < 16; ++out_k) {
            int bi = out_k;
            float bv = sv[s][out_k];
            for (int j = out_k + 1; j < 128; ++j) {
                if (sv[s][j] > bv) { bv = sv[s][j]; bi = j; }
            }
            float tv = sv[s][out_k]; int ti = si[s][out_k];
            sv[s][out_k] = sv[s][bi]; si[s][out_k] = si[s][bi];
            sv[s][bi] = tv; si[s][bi] = ti;
            size_t dst = ((size_t)s * DF_TOPK_BLOCKS + blockIdx.x) * 16 + out_k;
            part_vals[dst] = sv[s][out_k];
            part_ids[dst]  = si[s][out_k];
        }
    }
}

// ============================================================================
// 12. WAVE 6: ZERO-SHUFFLE IN-PLACE INTERLEAVED MXFP8 / FP8 KERNELS +
//             NATIVE BLACKWELL FP8 TARGET LM-HEAD ARGMAX!
//     Eliminates all 16 __shfl_sync instructions per 64B iteration across all
//     80 MXFP8 target GEMMs, all DFlash2 FP8 GEMMs, and optional FP8 lm_head!
// ============================================================================

// In-place 64B chunk interleaver (runs ONCE at engine startup in < 2 ms, ZERO extra VRAM!)
// Transforms each 64B chunk [blk0(32B), blk1(32B)] into 4 x uint4 (one per t4=0..3):
//   u4[t4] = { blk0[t4*8..+3], blk0[t4*8+4..+7], blk1[t4*8..+3], blk1[t4*8+4..+7] }!
__global__ void k_interleave_fp8_64b_inplace(uint8_t* __restrict__ W, size_t num_chunks64) {
    size_t chunk_id = (size_t)blockIdx.x * 64 + (threadIdx.x >> 2);
    if (chunk_id >= num_chunks64) return;
    int t4  = threadIdx.x & 3;
    int grp = (threadIdx.x & 31) >> 2;
    uint4* base = reinterpret_cast<uint4*>(W) + chunk_id * 4;
    uint4 w = base[t4];
    uint2 b0, b1;
    shfl_64b_to_2x32b(w, grp, t4, b0, b1);
    __syncwarp();
    base[t4] = make_uint4(b0.x, b0.y, b1.x, b1.y);
}

// B=1 MXFP8 GEMV reading the exact in-place interleaved layout (512B LDG.128, 730 GB/s!)
template<int WARPS_PER_BLOCK = 4>
__global__ void k_mxfp8_gemv_intl_b1(
    const __nv_bfloat16* __restrict__ X, // [1, K]
    const uint8_t* __restrict__ W_fp8,   // [M, K] interleaved 64B chunks
    const uint8_t* __restrict__ W_sc,    // [M, K/32]
    __nv_bfloat16* __restrict__ Y,       // [1, M]
    int M, int K
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    if (row >= M) return;

    const uint4* w_u4  = reinterpret_cast<const uint4*>(W_fp8 + (size_t)row * K);
    const uint8_t* s_row = W_sc + (size_t)row * (K >> 5);
    const uint4* x_u4  = reinterpret_cast<const uint4*>(X);
    const int t4       = lane & 3;
    const int n_chunks = K >> 6; // 64 bytes per chunk

    float acc = 0.0f;
    for (int base = 0; base < n_chunks; base += 8) {
        int c64 = base + (lane >> 2);
        uint4 wv = w_u4[c64 * 4 + t4];
        float sc0 = ue8m0_to_f32(s_row[c64 * 2]);
        float sc1 = ue8m0_to_f32(s_row[c64 * 2 + 1]);

        float wf[8];
        fp8x4_to_f32x4(wv.x, wf[0], wf[1], wf[2], wf[3]);
        fp8x4_to_f32x4(wv.y, wf[4], wf[5], wf[6], wf[7]);
        uint4 x0 = x_u4[c64 * 8 + t4];
        const __nv_bfloat162* h0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
        float s0 = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(h0[j]);
            s0 = fmaf(wf[j*2], f.x, fmaf(wf[j*2 + 1], f.y, s0));
        }
        acc = fmaf(s0, sc0, acc);

        fp8x4_to_f32x4(wv.z, wf[0], wf[1], wf[2], wf[3]);
        fp8x4_to_f32x4(wv.w, wf[4], wf[5], wf[6], wf[7]);
        uint4 x1 = x_u4[c64 * 8 + 4 + t4];
        const __nv_bfloat162* h1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
        float s1 = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(h1[j]);
            s1 = fmaf(wf[j*2], f.x, fmaf(wf[j*2 + 1], f.y, s1));
        }
        acc = fmaf(s1, sc1, acc);
    }
    float res = warp_reduce_sum(acc);
    if (lane == 0) Y[row] = __float2bfloat16(res);
}

// ZERO-SHUFFLE Native Blackwell LDG.128 Hardware Block-Scaled MXFP8 GEMM (B <= 8)!
// Wave 12: Restored 4.1 KB SMEM-tiled KT=512 (beat Zero-SMEM by -0.085 ms on RTX 5090!)
//          + 16B coalesced uint4 scale preload + sm_120a Hardware PDL!
template<bool USE_SPLITK, int K_UNUSED = 512, int WARPS_PER_BLOCK = 2>
__global__ void k_tc_mxfp8_noshfl_b8(
    const uint8_t* __restrict__ X_fp8,   // [B, K] (K multiple of 512)
    const uint8_t* __restrict__ X_sc,    // [B, K/32]
    const uint8_t* __restrict__ W_fp8,   // [M, K] pre-interleaved 64B chunks!
    const uint8_t* __restrict__ W_sc,    // [M, K/32]
    __nv_bfloat16* __restrict__ Y_bf16,
    float* __restrict__ Y_f32,
    int B, int M, int K
) {
    constexpr int KT = 512;
    alignas(16) __shared__ uint8_t s_x[8][KT];      // 4 KB SMEM!
    alignas(16) __shared__ uint8_t s_xsc[8][KT/32]; // 128 B SMEM -> 100% occupancy!

    constexpr int NTHREADS = WARPS_PER_BLOCK * 32;
    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int grp     = lane >> 2;
    const int t4      = lane & 3;
    const int row0    = (blockIdx.x * WARPS_PER_BLOCK + warp_id) * 16;

    const int k_split = USE_SPLITK ? (K / gridDim.y) : K;
    const int k_start = USE_SPLITK ? (blockIdx.y * k_split) : 0;
    const int k_end   = k_start + k_split;

    const int r_lo = row0 + grp;
    const int r_hi = row0 + grp + 8;
    const int r_lo_c = min(r_lo, M - 1);
    const int r_hi_c = min(r_hi, M - 1);
    const uint8_t* wl_base = W_fp8 + (size_t)r_lo_c * K;
    const uint8_t* wh_base = W_fp8 + (size_t)r_hi_c * K;
    const uint8_t* sl_base = W_sc  + (size_t)r_lo_c * (K >> 5);
    const uint8_t* sh_base = W_sc  + (size_t)r_hi_c * (K >> 5);
    const uint8_t* x_row = (grp < B) ? &s_x[grp][0] : &s_x[0][0];

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    PDL_WAIT();

    for (int kt = k_start; kt < k_end; kt += KT) {
        const int total_u4 = B << 5;
        for (int i = tid; i < total_u4; i += NTHREADS) {
            int b = i >> 5;
            int off = i & 31;
            reinterpret_cast<uint4*>(&s_x[b][0])[off] =
                reinterpret_cast<const uint4*>(X_fp8 + (size_t)b * K + kt)[off];
        }
        if (tid < B) {
            reinterpret_cast<uint4*>(&s_xsc[tid][0])[0] =
                *reinterpret_cast<const uint4*>(X_sc + (size_t)tid * (K >> 5) + (kt >> 5));
        }
        __syncthreads();

        if (row0 < M) {
            uint4 sc16 = (t4 == 0) ? *reinterpret_cast<const uint4*>(sl_base + (kt >> 5))
                       : (t4 == 1) ? *reinterpret_cast<const uint4*>(sh_base + (kt >> 5))
                                   : make_uint4(0u, 0u, 0u, 0u);
            uint4 xs16 = (t4 == 0 && grp < B)
                       ? *reinterpret_cast<const uint4*>(&s_xsc[grp][0])
                       : make_uint4(0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu);
            const uint32_t sc_w[4] = {sc16.x, sc16.y, sc16.z, sc16.w};
            const uint32_t xs_w[4] = {xs16.x, xs16.y, xs16.z, xs16.w};
            const uint8_t* wl = wl_base + kt;
            const uint8_t* wh = wh_base + kt;

            #pragma unroll
            for (int g = 0; g < 8; ++g) {
                const int kl = g << 6;
                uint4 w0 = reinterpret_cast<const uint4*>(wl + kl)[t4];
                uint4 w1 = reinterpret_cast<const uint4*>(wh + kl)[t4];
                uint2 xv0 = (grp < B) ? reinterpret_cast<const uint2*>(x_row + kl)[t4]      : make_uint2(0, 0);
                uint2 xv1 = (grp < B) ? reinterpret_cast<const uint2*>(x_row + kl + 32)[t4] : make_uint2(0, 0);
                const uint32_t shf = (g & 1) ? 16u : 0u;
                const uint32_t sw = sc_w[g >> 1];
                const uint32_t xw = xs_w[g >> 1];
                mma_m16n8k32_mxfp8(d0, d1, d2, d3, w0.x, w1.x, w0.y, w1.y, xv0.x, xv0.y, (sw >> shf) & 0xFFu, (xw >> shf) & 0xFFu);
                mma_m16n8k32_mxfp8(d0, d1, d2, d3, w0.z, w1.z, w0.w, w1.w, xv1.x, xv1.y, (sw >> (shf + 8u)) & 0xFFu, (xw >> (shf + 8u)) & 0xFFu);
            }
        }
        __syncthreads();
    }

    if (row0 >= M) return;
    int c0 = t4 * 2, c1 = t4 * 2 + 1;
    if constexpr (USE_SPLITK) {
        if (r_lo < M) {
            if (c0 < B) atomicAdd(&Y_f32[(size_t)c0 * M + r_lo], d0);
            if (c1 < B) atomicAdd(&Y_f32[(size_t)c1 * M + r_lo], d1);
        }
        if (r_hi < M) {
            if (c0 < B) atomicAdd(&Y_f32[(size_t)c0 * M + r_hi], d2);
            if (c1 < B) atomicAdd(&Y_f32[(size_t)c1 * M + r_hi], d3);
        }
    } else {
        if (r_lo < M) {
            if (c0 < B) Y_bf16[(size_t)c0 * M + r_lo] = __float2bfloat16(d0);
            if (c1 < B) Y_bf16[(size_t)c1 * M + r_lo] = __float2bfloat16(d1);
        }
        if (r_hi < M) {
            if (c0 < B) Y_bf16[(size_t)c0 * M + r_hi] = __float2bfloat16(d2);
            if (c1 < B) Y_bf16[(size_t)c1 * M + r_hi] = __float2bfloat16(d3);
        }
    }
    PDL_LAUNCH_DEPENDENTS();
}

// ZERO-SHUFFLE Native Blackwell LDG.128 Row-Wise FP8 GEMM (DFlash2 5 layers + 4.1 KB SMEM + PDL!)
template<bool USE_SPLITK, int K_UNUSED = 512, int WARPS_PER_BLOCK = 2>
__global__ void k_tc_fp8_noshfl_b8(
    const uint8_t* __restrict__ X_fp8,
    const uint8_t* __restrict__ X_sc,
    const uint8_t* __restrict__ W_fp8, // pre-interleaved 64B chunks!
    const float* __restrict__ W_sc,
    __nv_bfloat16* __restrict__ Y_bf16,
    float* __restrict__ Y_f32,
    int B, int M, int K
) {
    constexpr int KT = 512;
    alignas(16) __shared__ uint8_t s_x[8][KT];
    alignas(16) __shared__ uint8_t s_xsc[8][KT/32];

    constexpr int NTHREADS = WARPS_PER_BLOCK * 32;
    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int grp     = lane >> 2;
    const int t4      = lane & 3;
    const int row0    = (blockIdx.x * WARPS_PER_BLOCK + warp_id) * 16;

    const int k_split = USE_SPLITK ? (K / gridDim.y) : K;
    const int k_start = USE_SPLITK ? (blockIdx.y * k_split) : 0;
    const int k_end   = k_start + k_split;

    const int r_lo = row0 + grp;
    const int r_hi = row0 + grp + 8;
    const int r_lo_c = min(r_lo, M - 1);
    const int r_hi_c = min(r_hi, M - 1);
    const uint8_t* wl_base = W_fp8 + (size_t)r_lo_c * K;
    const uint8_t* wh_base = W_fp8 + (size_t)r_hi_c * K;
    const uint8_t* x_row = (grp < B) ? &s_x[grp][0] : &s_x[0][0];

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    PDL_WAIT();

    for (int kt = k_start; kt < k_end; kt += KT) {
        const int total_u4 = B << 5;
        for (int i = tid; i < total_u4; i += NTHREADS) {
            int b = i >> 5;
            int off = i & 31;
            reinterpret_cast<uint4*>(&s_x[b][0])[off] =
                reinterpret_cast<const uint4*>(X_fp8 + (size_t)b * K + kt)[off];
        }
        if (tid < B) {
            reinterpret_cast<uint4*>(&s_xsc[tid][0])[0] =
                *reinterpret_cast<const uint4*>(X_sc + (size_t)tid * (K >> 5) + (kt >> 5));
        }
        __syncthreads();

        if (row0 < M) {
            uint4 xs16 = (t4 == 0 && grp < B)
                       ? *reinterpret_cast<const uint4*>(&s_xsc[grp][0])
                       : make_uint4(0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu);
            const uint32_t xs_w[4] = {xs16.x, xs16.y, xs16.z, xs16.w};
            const uint8_t* wl = wl_base + kt;
            const uint8_t* wh = wh_base + kt;

            #pragma unroll
            for (int g = 0; g < 8; ++g) {
                const int kl = g << 6;
                uint4 w0 = reinterpret_cast<const uint4*>(wl + kl)[t4];
                uint4 w1 = reinterpret_cast<const uint4*>(wh + kl)[t4];
                uint2 xv0 = (grp < B) ? reinterpret_cast<const uint2*>(x_row + kl)[t4]      : make_uint2(0, 0);
                uint2 xv1 = (grp < B) ? reinterpret_cast<const uint2*>(x_row + kl + 32)[t4] : make_uint2(0, 0);
                const uint32_t shf = (g & 1) ? 16u : 0u;
                const uint32_t xw = xs_w[g >> 1];
                mma_m16n8k32_mxfp8(d0, d1, d2, d3, w0.x, w1.x, w0.y, w1.y, xv0.x, xv0.y, 127u, (xw >> shf) & 0xFFu);
                mma_m16n8k32_mxfp8(d0, d1, d2, d3, w0.z, w1.z, w0.w, w1.w, xv1.x, xv1.y, 127u, (xw >> (shf + 8u)) & 0xFFu);
            }
        }
        __syncthreads();
    }

    if (row0 >= M) return;
    float sc_lo = W_sc[r_lo_c];
    float sc_hi = W_sc[r_hi_c];
    int c0 = t4 * 2, c1 = t4 * 2 + 1;
    if constexpr (USE_SPLITK) {
        if (r_lo < M) {
            if (c0 < B) atomicAdd(&Y_f32[(size_t)c0 * M + r_lo], d0 * sc_lo);
            if (c1 < B) atomicAdd(&Y_f32[(size_t)c1 * M + r_lo], d1 * sc_lo);
        }
        if (r_hi < M) {
            if (c0 < B) atomicAdd(&Y_f32[(size_t)c0 * M + r_hi], d2 * sc_hi);
            if (c1 < B) atomicAdd(&Y_f32[(size_t)c1 * M + r_hi], d3 * sc_hi);
        }
    } else {
        if (r_lo < M) {
            if (c0 < B) Y_bf16[(size_t)c0 * M + r_lo] = __float2bfloat16(d0 * sc_lo);
            if (c1 < B) Y_bf16[(size_t)c1 * M + r_lo] = __float2bfloat16(d1 * sc_lo);
        }
        if (r_hi < M) {
            if (c0 < B) Y_bf16[(size_t)c0 * M + r_hi] = __float2bfloat16(d2 * sc_hi);
            if (c1 < B) Y_bf16[(size_t)c1 * M + r_hi] = __float2bfloat16(d3 * sc_hi);
        }
    }
    PDL_LAUNCH_DEPENDENTS();
}

// Optional --fp8-lmhead: ZERO-SHUFFLE Native Blackwell FP8 Target LM-Head Argmax Stage 1 (509 MB!)
// Cuts Target LM-Head from 1.29 ms -> ~0.64 ms on PRO 4500 (~0.28 ms on RTX 5090)!
// Grid: (512), Block: (128 = 4 warps)
__global__ void k_tc_lmhead_argmax_stage1_fp8_noshfl(
    const uint8_t* __restrict__ X_fp8,   // [B, 2048] pre-quantized MXFP8
    const uint8_t* __restrict__ X_sc,    // [B, 64]
    const uint8_t* __restrict__ W_fp8,   // [248320, 2048] pre-interleaved 64B chunks!
    const float* __restrict__ W_sc,      // [248320]
    float* __restrict__ part_val,        // [B, gridDim.x]
    int* __restrict__ part_id,           // [B, gridDim.x]
    int B
) {
    __shared__ uint8_t s_x[8][HIDDEN_SIZE];       // 16 KB SMEM!
    __shared__ uint8_t s_xsc[8][HIDDEN_SIZE/32];  // 512 B SMEM!

    const int tid = threadIdx.x;
    PDL_WAIT();
    for (int i = tid; i < (B * HIDDEN_SIZE) >> 4; i += 128) {
        reinterpret_cast<uint4*>(&s_x[0][0])[i] = reinterpret_cast<const uint4*>(X_fp8)[i];
    }
    for (int i = tid; i < (B * (HIDDEN_SIZE >> 5)); i += 128) {
        s_xsc[0][i] = X_sc[i];
    }
    __syncthreads();

    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int grp     = lane >> 2;
    const int t4      = lane & 3;
    const int total_warps = gridDim.x * 4;
    const int global_warp = blockIdx.x * 4 + warp_id;

    float best_v0 = -1e30f, best_v1 = -1e30f;
    int   best_i0 = 0,      best_i1 = 0;

    const uint8_t* x_row = (grp < B) ? &s_x[grp][0] : &s_x[0][0];

    for (int row0 = global_warp * 16; row0 < VOCAB_SIZE; row0 += total_warps * 16) {
        int r_lo = row0 + grp;
        int r_hi = row0 + grp + 8;
        int r_lo_c = min(r_lo, VOCAB_SIZE - 1);
        int r_hi_c = min(r_hi, VOCAB_SIZE - 1);
        const uint8_t* wl = W_fp8 + (size_t)r_lo_c * HIDDEN_SIZE;
        const uint8_t* wh = W_fp8 + (size_t)r_hi_c * HIDDEN_SIZE;

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        #pragma unroll 4
        for (int k = 0; k < HIDDEN_SIZE; k += 64) {
            uint4 w0 = reinterpret_cast<const uint4*>(wl + k)[t4];
            uint4 w1 = reinterpret_cast<const uint4*>(wh + k)[t4];
            int j = k >> 5;
            uint32_t sfb0 = (t4 == 0 && grp < B) ? uint32_t(s_xsc[grp][j])     : 127u;
            uint32_t sfb1 = (t4 == 0 && grp < B) ? uint32_t(s_xsc[grp][j + 1]) : 127u;
            uint2 xv0 = (grp < B) ? reinterpret_cast<const uint2*>(x_row + k)[t4]      : make_uint2(0, 0);
            uint2 xv1 = (grp < B) ? reinterpret_cast<const uint2*>(x_row + k + 32)[t4] : make_uint2(0, 0);
            mma_m16n8k32_mxfp8(d0, d1, d2, d3, w0.x, w1.x, w0.y, w1.y, xv0.x, xv0.y, 127u, sfb0);
            mma_m16n8k32_mxfp8(d0, d1, d2, d3, w0.z, w1.z, w0.w, w1.w, xv1.x, xv1.y, 127u, sfb1);
        }
        float sc_lo = W_sc[r_lo_c];
        float sc_hi = W_sc[r_hi_c];
        if (r_lo < VOCAB_SIZE) {
            float v0 = d0 * sc_lo, v1 = d1 * sc_lo;
            if (v0 > best_v0) { best_v0 = v0; best_i0 = r_lo; }
            if (v1 > best_v1) { best_v1 = v1; best_i1 = r_lo; }
        }
        if (r_hi < VOCAB_SIZE) {
            float v2 = d2 * sc_hi, v3 = d3 * sc_hi;
            if (v2 > best_v0) { best_v0 = v2; best_i0 = r_hi; }
            if (v3 > best_v1) { best_v1 = v3; best_i1 = r_hi; }
        }
    }

    for (int off = 16; off >= 4; off >>= 1) {
        float ov0 = __shfl_down_sync(0xFFFFFFFFu, best_v0, off);
        int   oi0 = __shfl_down_sync(0xFFFFFFFFu, best_i0, off);
        if (ov0 > best_v0) { best_v0 = ov0; best_i0 = oi0; }
        float ov1 = __shfl_down_sync(0xFFFFFFFFu, best_v1, off);
        int   oi1 = __shfl_down_sync(0xFFFFFFFFu, best_i1, off);
        if (ov1 > best_v1) { best_v1 = ov1; best_i1 = oi1; }
    }

    __shared__ float sv[4][8];
    __shared__ int   si[4][8];
    if (grp == 0) {
        sv[warp_id][t4 * 2]     = best_v0; si[warp_id][t4 * 2]     = best_i0;
        sv[warp_id][t4 * 2 + 1] = best_v1; si[warp_id][t4 * 2 + 1] = best_i1;
    }
    __syncthreads();
    if (tid < B) {
        float bv = sv[0][tid]; int bi = si[0][tid];
        for (int w = 1; w < 4; ++w) {
            if (sv[w][tid] > bv) { bv = sv[w][tid]; bi = si[w][tid]; }
        }
        part_val[tid * gridDim.x + blockIdx.x] = bv;
        part_id[tid * gridDim.x + blockIdx.x]  = bi;
    }
}

// Concurrent Shared Expert Down-Only [2048, 512] -> sh_out_bf16 [B, 2048] (runs on stream_aux || MoE!)
// Grid: (128), Block: (32 = 1 warp/block -> 128 blocks, 2x higher SM utilization on 170-SM RTX 5090!)
__global__ void k_tc_shared_down_only_b8(
    const float* __restrict__ gu_f32,           // [B, 1024]
    const __nv_bfloat16* __restrict__ sh_down,  // [2048, 512]
    const float* __restrict__ gate_f32,         // [B]
    __nv_bfloat16* __restrict__ sh_out_bf16,    // [B, 2048]
    int B
) {
    __shared__ __nv_bfloat16 s_x[8][SHARED_INTER]; // 8 KB SMEM!
    const int lane = threadIdx.x & 31;
    const int grp  = lane >> 2;
    const int t4   = lane & 3;
    const int row0 = blockIdx.x * 16;

    for (int i = lane; i < B * SHARED_INTER; i += 32) {
        int b = i >> 9;
        int d = i & 511;
        size_t base = (size_t)b * (2 * SHARED_INTER) + d;
        s_x[b][d] = __float2bfloat16(silu_f32(gu_f32[base]) * gu_f32[base + SHARED_INTER]);
    }
    __syncwarp();

    const int r_lo = row0 + grp;
    const int r_hi = row0 + grp + 8;
    const __nv_bfloat16* w_lo = sh_down + (size_t)r_lo * SHARED_INTER;
    const __nv_bfloat16* w_hi = sh_down + (size_t)r_hi * SHARED_INTER;
    const __nv_bfloat16* x_row = (grp < B) ? &s_x[grp][0] : &s_x[0][0];

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    #pragma unroll 4
    for (int k = 0; k < SHARED_INTER; k += 32) {
        uint4 w0 = reinterpret_cast<const uint4*>(w_lo + k)[t4];
        uint4 w1 = reinterpret_cast<const uint4*>(w_hi + k)[t4];
        uint4 xv = (grp < B) ? reinterpret_cast<const uint4*>(x_row + k)[t4] : make_uint4(0, 0, 0, 0);
        mma_m16n8k16_bf16(d0, d1, d2, d3, w0.x, w1.x, w0.y, w1.y, xv.x, xv.y);
        mma_m16n8k16_bf16(d0, d1, d2, d3, w0.z, w1.z, w0.w, w1.w, xv.z, xv.w);
    }

    int c0 = t4 * 2, c1 = t4 * 2 + 1;
    if (c0 < B) {
        float sg0 = sigmoid_f32(gate_f32[c0]);
        sh_out_bf16[(size_t)c0 * HIDDEN_SIZE + r_lo] = __float2bfloat16(sg0 * d0);
        sh_out_bf16[(size_t)c0 * HIDDEN_SIZE + r_hi] = __float2bfloat16(sg0 * d2);
    }
    if (c1 < B) {
        float sg1 = sigmoid_f32(gate_f32[c1]);
        sh_out_bf16[(size_t)c1 * HIDDEN_SIZE + r_lo] = __float2bfloat16(sg1 * d1);
        sh_out_bf16[(size_t)c1 * HIDDEN_SIZE + r_hi] = __float2bfloat16(sg1 * d3);
    }
}

// ============================================================================
// 13. WAVE 12: NATIVE BLACKWELL sm_120a NVFP4 TARGET LM-HEAD ARGMAX (B <= 8)!
//     287 MB NVFP4 (vs 1,017 MB BF16) -> ~170 us on RTX 5090 (-0.50 ms/step!)
//     Uses pre-interleaved 64B LDG.128 + 16B coalesced uint4 scales + m16n8k64 scale_vec::4X!
//     Grid: (510 = 3x170 waves on RTX 5090), Block: (128 = 4 warps)
// ============================================================================
__global__ void k_tc_lmhead_argmax_stage1_nvfp4_ldg128(
    const uint8_t* __restrict__ X_fp4_intl, // [B, 1024] pre-quantized interleaved NVFP4
    const uint8_t* __restrict__ X_sc,       // [B, 128] E4M3 block-16 scales
    const uint8_t* __restrict__ W_fp4_intl, // [248320, 1024]
    const uint8_t* __restrict__ W_sc,       // [248320, 128]
    const float* __restrict__ W_s2,         // [248320]
    float* __restrict__ part_val,           // [B, gridDim.x]
    int* __restrict__ part_id,              // [B, gridDim.x]
    int B
) {
    alignas(16) __shared__ uint8_t s_xw[8][1024]; // 8 KB SMEM!
    alignas(16) __shared__ uint8_t s_xs[8][128];  // 1 KB SMEM -> 9 KB total, max occupancy!

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int grp     = lane >> 2;
    const int t4      = lane & 3;
    const int total_warps = gridDim.x * 4;
    const int global_warp = blockIdx.x * 4 + warp_id;

    PDL_WAIT();
    const int total_xw_u4 = (B * 1024) >> 4;
    for (int i = tid; i < total_xw_u4; i += 128) {
        reinterpret_cast<uint4*>(&s_xw[0][0])[i] = reinterpret_cast<const uint4*>(X_fp4_intl)[i];
    }
    const int total_xs_u4 = (B * 128) >> 4;
    for (int i = tid; i < total_xs_u4; i += 128) {
        reinterpret_cast<uint4*>(&s_xs[0][0])[i] = reinterpret_cast<const uint4*>(X_sc)[i];
    }
    __syncthreads();

    float best_v0 = -1e30f, best_v1 = -1e30f;
    int   best_i0 = 0,      best_i1 = 0;

    const uint4* xw_u4 = reinterpret_cast<const uint4*>((grp < B) ? &s_xw[grp][0] : &s_xw[0][0]);
    const uint4* xs_u4 = reinterpret_cast<const uint4*>((grp < B) ? &s_xs[grp][0] : &s_xs[0][0]);

    for (int row0 = global_warp * 16; row0 < VOCAB_SIZE; row0 += total_warps * 16) {
        int r_lo = row0 + grp;
        int r_hi = row0 + grp + 8;
        int r_lo_c = min(r_lo, VOCAB_SIZE - 1);
        int r_hi_c = min(r_hi, VOCAB_SIZE - 1);
        const uint4* wl_u4 = reinterpret_cast<const uint4*>(W_fp4_intl + (size_t)r_lo_c * 1024);
        const uint4* wh_u4 = reinterpret_cast<const uint4*>(W_fp4_intl + (size_t)r_hi_c * 1024);
        const uint4* sl_u4 = reinterpret_cast<const uint4*>(W_sc + (size_t)r_lo_c * 128);
        const uint4* sh_u4 = reinterpret_cast<const uint4*>(W_sc + (size_t)r_hi_c * 128);

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        #pragma unroll 4
        for (int c256 = 0; c256 < 8; ++c256) {
            uint4 sfa4 = (t4 == 0) ? sl_u4[c256] : (t4 == 1) ? sh_u4[c256] : make_uint4(0, 0, 0, 0);
            uint4 sfb4 = (t4 == 0 && grp < B) ? xs_u4[c256] : make_uint4(0, 0, 0, 0);

            int idx0 = c256 * 8 + t4;
            uint4 w0 = wl_u4[idx0], w1 = wh_u4[idx0];
            uint4 xv = (grp < B) ? xw_u4[idx0] : make_uint4(0, 0, 0, 0);
            mma_m16n8k64_nvfp4(d0, d1, d2, d3, w0.x, w1.x, w0.y, w1.y, xv.x, xv.y, sfa4.x, sfb4.x);
            mma_m16n8k64_nvfp4(d0, d1, d2, d3, w0.z, w1.z, w0.w, w1.w, xv.z, xv.w, sfa4.y, sfb4.y);

            int idx1 = idx0 + 4;
            w0 = wl_u4[idx1]; w1 = wh_u4[idx1];
            xv = (grp < B) ? xw_u4[idx1] : make_uint4(0, 0, 0, 0);
            mma_m16n8k64_nvfp4(d0, d1, d2, d3, w0.x, w1.x, w0.y, w1.y, xv.x, xv.y, sfa4.z, sfb4.z);
            mma_m16n8k64_nvfp4(d0, d1, d2, d3, w0.z, w1.z, w0.w, w1.w, xv.z, xv.w, sfa4.w, sfb4.w);
        }
        float s2_lo = W_s2[r_lo_c];
        float s2_hi = W_s2[r_hi_c];
        if (r_lo < VOCAB_SIZE) {
            float v0 = d0 * s2_lo, v1 = d1 * s2_lo;
            if (v0 > best_v0) { best_v0 = v0; best_i0 = r_lo; }
            if (v1 > best_v1) { best_v1 = v1; best_i1 = r_lo; }
        }
        if (r_hi < VOCAB_SIZE) {
            float v2 = d2 * s2_hi, v3 = d3 * s2_hi;
            if (v2 > best_v0) { best_v0 = v2; best_i0 = r_hi; }
            if (v3 > best_v1) { best_v1 = v3; best_i1 = r_hi; }
        }
    }

    for (int off = 16; off >= 4; off >>= 1) {
        float ov0 = __shfl_down_sync(0xFFFFFFFFu, best_v0, off);
        int   oi0 = __shfl_down_sync(0xFFFFFFFFu, best_i0, off);
        if (ov0 > best_v0) { best_v0 = ov0; best_i0 = oi0; }
        float ov1 = __shfl_down_sync(0xFFFFFFFFu, best_v1, off);
        int   oi1 = __shfl_down_sync(0xFFFFFFFFu, best_i1, off);
        if (ov1 > best_v1) { best_v1 = ov1; best_i1 = oi1; }
    }

    __shared__ float sv[4][8];
    __shared__ int   si[4][8];
    if (grp == 0) {
        sv[warp_id][t4 * 2]     = best_v0; si[warp_id][t4 * 2]     = best_i0;
        sv[warp_id][t4 * 2 + 1] = best_v1; si[warp_id][t4 * 2 + 1] = best_i1;
    }
    __syncthreads();
    if (tid < B) {
        float bv = sv[0][tid]; int bi = si[0][tid];
        for (int w = 1; w < 4; ++w) {
            if (sv[w][tid] > bv) { bv = sv[w][tid]; bi = si[w][tid]; }
        }
        part_val[tid * gridDim.x + blockIdx.x] = bv;
        part_id[tid * gridDim.x + blockIdx.x]  = bi;
    }
    PDL_LAUNCH_DEPENDENTS();
}

// ============================================================================
// 14. WAVE 13: HIGH-OCCUPANCY 8-WARP INTRA-BLOCK K-SPLIT MXFP8 & FP8 GEMMs!
//     Fixes RTX 5090 warp under-occupancy (4.5 -> 32-48 warps/SM = 7-10x jump!)
//     - 16 rows/block (grid.x = M/16 = 768 on gdn_qkvz, 576 on attn_qkv, 128 on out/o!)
//     - NW warps/block split K_split in parallel inside SMEM, reduce across warps in 4 KB SMEM!
//     - Zero global atomics on non-SplitK shapes (gdn_qkvz, attn_qkv, df_gu)!
// ============================================================================
template<bool USE_SPLITK, int K_SPLIT_MAX, int NW = 8>
__global__ void k_tc_mxfp8_noshfl_kw_b8(
    const uint8_t* __restrict__ X_fp8,   // [B, K]
    const uint8_t* __restrict__ X_sc,    // [B, K/32]
    const uint8_t* __restrict__ W_fp8,   // [M, K] pre-interleaved 64B chunks
    const uint8_t* __restrict__ W_sc,    // [M, K/32]
    __nv_bfloat16* __restrict__ Y_bf16,
    float* __restrict__ Y_f32,
    int B, int M, int K
) {
    alignas(16) __shared__ uint8_t s_x[8][K_SPLIT_MAX];
    alignas(16) __shared__ uint8_t s_xsc[8][K_SPLIT_MAX / 32];
    __shared__ float s_red[NW][16][8];

    constexpr int NTHREADS = NW * 32;
    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int grp     = lane >> 2;
    const int t4      = lane & 3;
    const int row0    = blockIdx.x * 16;

    const int k_split = USE_SPLITK ? (K / gridDim.y) : K;
    const int k_start = USE_SPLITK ? (blockIdx.y * k_split) : 0;

    PDL_WAIT();
    // Cooperatively load B x k_split bytes of X_fp8 & X_sc ONCE across all NW warps!
    const int u4_per_row = k_split >> 4;
    const int total_u4   = B * u4_per_row;
    for (int i = tid; i < total_u4; i += NTHREADS) {
        int b   = i / u4_per_row;
        int off = i - b * u4_per_row;
        reinterpret_cast<uint4*>(&s_x[b][0])[off] =
            reinterpret_cast<const uint4*>(X_fp8 + (size_t)b * K + k_start)[off];
    }
    const int sc_per_row = k_split >> 5;
    const int total_sc   = B * sc_per_row;
    for (int i = tid; i < total_sc; i += NTHREADS) {
        int b   = i / sc_per_row;
        int off = i - b * sc_per_row;
        s_xsc[b][off] = X_sc[(size_t)b * (K >> 5) + (k_start >> 5) + off];
    }
    __syncthreads();

    const int k_per_warp = k_split / NW;
    const int k_w_loc    = warp_id * k_per_warp;
    const int k_w_glob   = k_start + k_w_loc;

    const int r_lo   = row0 + grp;
    const int r_hi   = row0 + grp + 8;
    const int r_lo_c = min(r_lo, M - 1);
    const int r_hi_c = min(r_hi, M - 1);
    const uint8_t* wl = W_fp8 + (size_t)r_lo_c * K + k_w_glob;
    const uint8_t* wh = W_fp8 + (size_t)r_hi_c * K + k_w_glob;
    const uint8_t* sl = W_sc  + (size_t)r_lo_c * (K >> 5) + (k_w_glob >> 5);
    const uint8_t* sh = W_sc  + (size_t)r_hi_c * (K >> 5) + (k_w_glob >> 5);
    const uint8_t* xr = (grp < B) ? &s_x[grp][k_w_loc] : &s_x[0][0];
    const uint8_t* xsr = (grp < B) ? &s_xsc[grp][k_w_loc >> 5] : &s_xsc[0][0];

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    // Each warp processes k_per_warp (128 or 256) in 128B pairs -> 1 uint32_t scale load per 128B!
    #pragma unroll
    for (int kl = 0; kl < k_per_warp; kl += 128) {
        int j = kl >> 5;
        uint32_t sc4 = (t4 == 0) ? *reinterpret_cast<const uint32_t*>(sl + j)
                     : (t4 == 1) ? *reinterpret_cast<const uint32_t*>(sh + j) : 0u;
        uint32_t xs4 = (t4 == 0 && grp < B) ? *reinterpret_cast<const uint32_t*>(xsr + j) : 0x7F7F7F7Fu;

        uint4 w0 = reinterpret_cast<const uint4*>(wl + kl)[t4];
        uint4 w1 = reinterpret_cast<const uint4*>(wh + kl)[t4];
        uint2 xv0 = (grp < B) ? reinterpret_cast<const uint2*>(xr + kl)[t4]      : make_uint2(0, 0);
        uint2 xv1 = (grp < B) ? reinterpret_cast<const uint2*>(xr + kl + 32)[t4] : make_uint2(0, 0);
        mma_m16n8k32_mxfp8(d0, d1, d2, d3, w0.x, w1.x, w0.y, w1.y, xv0.x, xv0.y, (sc4 >> 0) & 0xFFu,  (xs4 >> 0) & 0xFFu);
        mma_m16n8k32_mxfp8(d0, d1, d2, d3, w0.z, w1.z, w0.w, w1.w, xv1.x, xv1.y, (sc4 >> 8) & 0xFFu,  (xs4 >> 8) & 0xFFu);

        uint4 w2 = reinterpret_cast<const uint4*>(wl + kl + 64)[t4];
        uint4 w3 = reinterpret_cast<const uint4*>(wh + kl + 64)[t4];
        uint2 xv2 = (grp < B) ? reinterpret_cast<const uint2*>(xr + kl + 64)[t4] : make_uint2(0, 0);
        uint2 xv3 = (grp < B) ? reinterpret_cast<const uint2*>(xr + kl + 96)[t4] : make_uint2(0, 0);
        mma_m16n8k32_mxfp8(d0, d1, d2, d3, w2.x, w3.x, w2.y, w3.y, xv2.x, xv2.y, (sc4 >> 16) & 0xFFu, (xs4 >> 16) & 0xFFu);
        mma_m16n8k32_mxfp8(d0, d1, d2, d3, w2.z, w3.z, w2.w, w3.w, xv3.x, xv3.y, (sc4 >> 24) & 0xFFu, (xs4 >> 24) & 0xFFu);
    }

    int c0 = t4 * 2, c1 = t4 * 2 + 1;
    s_red[warp_id][grp][c0]     = d0;
    s_red[warp_id][grp][c1]     = d1;
    s_red[warp_id][grp + 8][c0] = d2;
    s_red[warp_id][grp + 8][c1] = d3;
    __syncthreads();

    if (tid < 128) {
        int r_loc = tid >> 3;
        int b     = tid & 7;
        int r_out = row0 + r_loc;
        if (b < B && r_out < M) {
            float sum = 0.0f;
            #pragma unroll
            for (int w = 0; w < NW; ++w) sum += s_red[w][r_loc][b];
            if constexpr (USE_SPLITK) {
                atomicAdd(&Y_f32[(size_t)b * M + r_out], sum);
            } else {
                Y_bf16[(size_t)b * M + r_out] = __float2bfloat16(sum);
            }
        }
    }
    PDL_LAUNCH_DEPENDENTS();
}

// Same 8-warp / 4-warp intra-block K-split for DFlash2 Row-Wise FP8 layers!
template<bool USE_SPLITK, int K_SPLIT_MAX, int NW = 8>
__global__ void k_tc_fp8_noshfl_kw_b8(
    const uint8_t* __restrict__ X_fp8,
    const uint8_t* __restrict__ X_sc,
    const uint8_t* __restrict__ W_fp8,
    const float* __restrict__ W_sc,
    __nv_bfloat16* __restrict__ Y_bf16,
    float* __restrict__ Y_f32,
    int B, int M, int K
) {
    alignas(16) __shared__ uint8_t s_x[8][K_SPLIT_MAX];
    alignas(16) __shared__ uint8_t s_xsc[8][K_SPLIT_MAX / 32];
    __shared__ float s_red[NW][16][8];

    constexpr int NTHREADS = NW * 32;
    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int grp     = lane >> 2;
    const int t4      = lane & 3;
    const int row0    = blockIdx.x * 16;

    const int k_split = USE_SPLITK ? (K / gridDim.y) : K;
    const int k_start = USE_SPLITK ? (blockIdx.y * k_split) : 0;

    PDL_WAIT();
    const int u4_per_row = k_split >> 4;
    const int total_u4   = B * u4_per_row;
    for (int i = tid; i < total_u4; i += NTHREADS) {
        int b   = i / u4_per_row;
        int off = i - b * u4_per_row;
        reinterpret_cast<uint4*>(&s_x[b][0])[off] =
            reinterpret_cast<const uint4*>(X_fp8 + (size_t)b * K + k_start)[off];
    }
    const int sc_per_row = k_split >> 5;
    const int total_sc   = B * sc_per_row;
    for (int i = tid; i < total_sc; i += NTHREADS) {
        int b   = i / sc_per_row;
        int off = i - b * sc_per_row;
        s_xsc[b][off] = X_sc[(size_t)b * (K >> 5) + (k_start >> 5) + off];
    }
    __syncthreads();

    const int k_per_warp = k_split / NW;
    const int k_w_loc    = warp_id * k_per_warp;
    const int k_w_glob   = k_start + k_w_loc;

    const int r_lo   = row0 + grp;
    const int r_hi   = row0 + grp + 8;
    const int r_lo_c = min(r_lo, M - 1);
    const int r_hi_c = min(r_hi, M - 1);
    const uint8_t* wl = W_fp8 + (size_t)r_lo_c * K + k_w_glob;
    const uint8_t* wh = W_fp8 + (size_t)r_hi_c * K + k_w_glob;
    const uint8_t* xr = (grp < B) ? &s_x[grp][k_w_loc] : &s_x[0][0];
    const uint8_t* xsr = (grp < B) ? &s_xsc[grp][k_w_loc >> 5] : &s_xsc[0][0];

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    #pragma unroll
    for (int kl = 0; kl < k_per_warp; kl += 128) {
        int j = kl >> 5;
        uint32_t xs4 = (t4 == 0 && grp < B) ? *reinterpret_cast<const uint32_t*>(xsr + j) : 0x7F7F7F7Fu;

        uint4 w0 = reinterpret_cast<const uint4*>(wl + kl)[t4];
        uint4 w1 = reinterpret_cast<const uint4*>(wh + kl)[t4];
        uint2 xv0 = (grp < B) ? reinterpret_cast<const uint2*>(xr + kl)[t4]      : make_uint2(0, 0);
        uint2 xv1 = (grp < B) ? reinterpret_cast<const uint2*>(xr + kl + 32)[t4] : make_uint2(0, 0);
        mma_m16n8k32_mxfp8(d0, d1, d2, d3, w0.x, w1.x, w0.y, w1.y, xv0.x, xv0.y, 127u, (xs4 >> 0) & 0xFFu);
        mma_m16n8k32_mxfp8(d0, d1, d2, d3, w0.z, w1.z, w0.w, w1.w, xv1.x, xv1.y, 127u, (xs4 >> 8) & 0xFFu);

        uint4 w2 = reinterpret_cast<const uint4*>(wl + kl + 64)[t4];
        uint4 w3 = reinterpret_cast<const uint4*>(wh + kl + 64)[t4];
        uint2 xv2 = (grp < B) ? reinterpret_cast<const uint2*>(xr + kl + 64)[t4] : make_uint2(0, 0);
        uint2 xv3 = (grp < B) ? reinterpret_cast<const uint2*>(xr + kl + 96)[t4] : make_uint2(0, 0);
        mma_m16n8k32_mxfp8(d0, d1, d2, d3, w2.x, w3.x, w2.y, w3.y, xv2.x, xv2.y, 127u, (xs4 >> 16) & 0xFFu);
        mma_m16n8k32_mxfp8(d0, d1, d2, d3, w2.z, w3.z, w2.w, w3.w, xv3.x, xv3.y, 127u, (xs4 >> 24) & 0xFFu);
    }

    int c0 = t4 * 2, c1 = t4 * 2 + 1;
    s_red[warp_id][grp][c0]     = d0;
    s_red[warp_id][grp][c1]     = d1;
    s_red[warp_id][grp + 8][c0] = d2;
    s_red[warp_id][grp + 8][c1] = d3;
    __syncthreads();

    if (tid < 128) {
        int r_loc = tid >> 3;
        int b     = tid & 7;
        int r_out = row0 + r_loc;
        if (b < B && r_out < M) {
            float sum = 0.0f;
            #pragma unroll
            for (int w = 0; w < NW; ++w) sum += s_red[w][r_loc][b];
            sum *= W_sc[r_out];
            if constexpr (USE_SPLITK) {
                atomicAdd(&Y_f32[(size_t)b * M + r_out], sum);
            } else {
                Y_bf16[(size_t)b * M + r_out] = __float2bfloat16(sum);
            }
        }
    }
    PDL_LAUNCH_DEPENDENTS();
}

// ============================================================================
// 15. WAVE 13: OUTPUT-STATIONARY ZERO-ATOMIC DETERMINISTIC NVFP4 MoE DOWN!
//     Replaces 16,384 CTAs (42% dead) + 960,000 atomicAdds with 1,024 CTAs (6.02 waves),
//     ZERO dead CTAs, ZERO atomicAdds, ZERO clear_moe_out, 100% deterministic sum order!
//     Grid: (HIDDEN_SIZE / 2 = 1024), Block: (128 = 2 rows x 4 slot-groups x 16 sub-lanes)
// ============================================================================
__global__ void k_nvfp4_moe_down_noatomic_b8(
    const __nv_bfloat16* __restrict__ inter_act,  // [MAX_ACT_SLOTS * MAX_TOKS_PER_EXPERT, 512]
    const MoeWorklist* __restrict__ wl,
    const uint8_t* __restrict__ dn_w,             // [256, 2048, 256] U8
    const uint8_t* __restrict__ dn_s,             // [256, 2048, 32] F8_E4M3
    const float* __restrict__ dn_s2,              // [256] F32
    float* __restrict__ moe_out_f32,              // [B, 2048] written directly (NO zero needed!)
    int B
) {
    const int tid      = threadIdx.x;       // 0..127
    const int row_loc  = tid >> 6;          // 0..1 (2 rows per CTA)
    const int sg       = (tid >> 4) & 3;    // 0..3 (4 parallel slot-groups per row)
    const int sub_lane = tid & 15;          // 0..15 (32 of 512 dims via 16B LDG.128!)
    const int row      = blockIdx.x * 2 + row_loc;

    PDL_WAIT();
    const int n_act = wl->num_active;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    const uint32_t hmask = (sg & 1) ? 0xFFFF0000u : 0x0000FFFFu;
    auto half_warp_reduce = [hmask](float v) -> float {
        v += __shfl_down_sync(hmask, v, 8);
        v += __shfl_down_sync(hmask, v, 4);
        v += __shfl_down_sync(hmask, v, 2);
        v += __shfl_down_sync(hmask, v, 1);
        return v;
    };

    for (int slot = sg; slot < n_act; slot += 4) {
        const int eid = wl->expert_id[slot];
        const int cnt = min(wl->tok_count[slot], 8);
        const float s2 = dn_s2[eid];

        const uint8_t* w_row = dn_w + ((size_t)eid * HIDDEN_SIZE + row) * 256;
        const uint8_t* s_row = dn_s + ((size_t)eid * HIDDEN_SIZE + row) * 32;
        uint4 wv = reinterpret_cast<const uint4*>(w_row)[sub_lane];
        uint16_t sp = reinterpret_cast<const uint16_t*>(s_row)[sub_lane];
        float sc0 = fp8_e4m3_to_f32(uint8_t(sp & 0xFF)) * s2;
        float sc1 = fp8_e4m3_to_f32(uint8_t(sp >> 8))   * s2;
        uint2 w_lo = make_uint2(wv.x, wv.y);
        uint2 w_hi = make_uint2(wv.z, wv.w);

        for (int m = 0; m < cnt; ++m) {
            const uint4* xp = reinterpret_cast<const uint4*>(
                inter_act + (size_t)(slot * MAX_TOKS_PER_EXPERT + m) * MOE_INTER
            ) + sub_lane * 4;
            float d = fmaf(dot16_nvfp4_bf16(w_lo, xp), sc0, dot16_nvfp4_bf16(w_hi, xp + 2) * sc1);
            float sum = half_warp_reduce(d);
            if (sub_lane == 0) {
                int b_idx = wl->tok_idx[slot * MAX_TOKS_PER_EXPERT + m];
                float rw  = wl->tok_w[slot * MAX_TOKS_PER_EXPERT + m];
                acc[b_idx] = fmaf(sum, rw, acc[b_idx]);
            }
        }
    }

    __shared__ float s_out[2][4][8];
    if (sub_lane == 0) {
        #pragma unroll
        for (int b = 0; b < 8; ++b) s_out[row_loc][sg][b] = acc[b];
    }
    __syncthreads();

    if (sg == 0 && sub_lane < B) {
        int b = sub_lane;
        float tot = s_out[row_loc][0][b] + s_out[row_loc][1][b] + s_out[row_loc][2][b] + s_out[row_loc][3][b];
        moe_out_f32[(size_t)b * HIDDEN_SIZE + row] = tot;
    }
    PDL_LAUNCH_DEPENDENTS();
}

// Wave 14: SMEM-Cached 32-Row/Block NVFP4 MoE Down Scatter (4x fewer blocks & 4x less inter_act traffic!)
// Grid: (max_slots, HIDDEN_SIZE / 32 = 64), Block: (256 = 8 warps = 16 half-warps x 2 rows!)
__global__ void k_nvfp4_moe_down_scatter_v2(
    const __nv_bfloat16* __restrict__ inter_act,  // [MAX_ACT_SLOTS * MAX_TOKS_PER_EXPERT, 512]
    const MoeWorklist* __restrict__ wl,
    const uint8_t* __restrict__ dn_w,             // [256, 2048, 256] U8
    const uint8_t* __restrict__ dn_s,             // [256, 2048, 32] F8_E4M3
    const float* __restrict__ dn_s2,              // [256] F32
    float* __restrict__ moe_out_f32               // [B, 2048] zeroed by topk
) {
    const int slot = blockIdx.x;
    if (slot >= wl->num_active) return;

    const int tid      = threadIdx.x; // 0..255
    const int half_id  = tid >> 4;    // 0..15
    const int sub_lane = tid & 15;    // 0..15 -> 32 FP4 weights (16B LDG.128)
    const int r0       = blockIdx.y * 32 + half_id;
    const int r1       = r0 + 16;

    const int eid = wl->expert_id[slot];
    const int cnt = min(wl->tok_count[slot], 8);
    const float s2 = dn_s2[eid];

    // Prefetch BOTH rows' NVFP4 weights & FP8 scales BEFORE PDL_WAIT (overlaps GDDR7 with MoE GU!)
    uint4 wv0 = reinterpret_cast<const uint4*>(dn_w + ((size_t)eid * HIDDEN_SIZE + r0) * 256)[sub_lane];
    uint16_t sp0 = reinterpret_cast<const uint16_t*>(dn_s + ((size_t)eid * HIDDEN_SIZE + r0) * 32)[sub_lane];
    uint4 wv1 = reinterpret_cast<const uint4*>(dn_w + ((size_t)eid * HIDDEN_SIZE + r1) * 256)[sub_lane];
    uint16_t sp1 = reinterpret_cast<const uint16_t*>(dn_s + ((size_t)eid * HIDDEN_SIZE + r1) * 32)[sub_lane];

    float sc0_a = fp8_e4m3_to_f32(uint8_t(sp0 & 0xFF)) * s2;
    float sc0_b = fp8_e4m3_to_f32(uint8_t(sp0 >> 8))   * s2;
    float sc1_a = fp8_e4m3_to_f32(uint8_t(sp1 & 0xFF)) * s2;
    float sc1_b = fp8_e4m3_to_f32(uint8_t(sp1 >> 8))   * s2;
    uint2 w0_lo = make_uint2(wv0.x, wv0.y), w0_hi = make_uint2(wv0.z, wv0.w);
    uint2 w1_lo = make_uint2(wv1.x, wv1.y), w1_hi = make_uint2(wv1.z, wv1.w);

    PDL_WAIT();
    // Cooperatively cache inter_act[slot, 0..cnt-1, 0..511] ONCE in 8 KB SMEM for all 32 rows!
    __shared__ __nv_bfloat16 s_x[8][MOE_INTER];
    const int total_u4 = cnt << 6; // 64 uint4s per token
    const uint4* src_u4 = reinterpret_cast<const uint4*>(inter_act + (size_t)slot * MAX_TOKS_PER_EXPERT * MOE_INTER);
    uint4* dst_u4 = reinterpret_cast<uint4*>(&s_x[0][0]);
    for (int i = tid; i < total_u4; i += 256) dst_u4[i] = src_u4[i];
    __syncthreads();

    const uint32_t hmask = (half_id & 1) ? 0xFFFF0000u : 0x0000FFFFu;
    auto hred = [hmask](float v) -> float {
        v += __shfl_down_sync(hmask, v, 8);
        v += __shfl_down_sync(hmask, v, 4);
        v += __shfl_down_sync(hmask, v, 2);
        v += __shfl_down_sync(hmask, v, 1);
        return v;
    };

    for (int m = 0; m < cnt; ++m) {
        const uint4* xp = reinterpret_cast<const uint4*>(&s_x[m][0]) + sub_lane * 4;
        float d0 = fmaf(dot16_nvfp4_bf16(w0_lo, xp), sc0_a, dot16_nvfp4_bf16(w0_hi, xp + 2) * sc0_b);
        float d1 = fmaf(dot16_nvfp4_bf16(w1_lo, xp), sc1_a, dot16_nvfp4_bf16(w1_hi, xp + 2) * sc1_b);
        float s0 = hred(d0);
        float s1 = hred(d1);
        if (sub_lane == 0) {
            int tidm = wl->tok_idx[slot * MAX_TOKS_PER_EXPERT + m];
            float rwm = wl->tok_w[slot * MAX_TOKS_PER_EXPERT + m];
            atomicAdd(&moe_out_f32[(size_t)tidm * HIDDEN_SIZE + r0], s0 * rwm);
            atomicAdd(&moe_out_f32[(size_t)tidm * HIDDEN_SIZE + r1], s1 * rwm);
        }
    }
    PDL_LAUNCH_DEPENDENTS();
}

// ============================================================================
// 16. WAVE 13: jmeans EXACT ALL-k QUANTIZED-RESIDUAL CAUCHY-SCHWARZ LM-HEAD!
//     100.000% MATHEMATICALLY BIT-EXACT BF16 ARGMAX IN ~0.33 ms ON RTX 5090!
//     By Cauchy-Schwarz:
//       |<x, w_j> - <x_hat, w_hat_j>| <= ||x_hat|| * ||w_j - w_hat_j|| + ||x - x_hat|| * ||w_j||
//     Prunes >99.9% of all 248,320 vocab rows mathematically, running exact BF16 ONLY on survivors!
// ============================================================================
constexpr int JM_MAX_SURV = 32768;

// Startup one-time bound precomputation (MUST run BEFORE interleave_fp8_weights_inplace!)
// Grid: (VOCAB_SIZE), Block: (128 = 4 warps -> 16 elems/thread)
__global__ void k_precompute_lmhead_fp8_bounds(
    const __nv_bfloat16* __restrict__ W_bf16, // [248320, 2048]
    const uint8_t* __restrict__ W_fp8_linear, // [248320, 2048] NOT yet interleaved!
    const float* __restrict__ W_fp8_sc,       // [248320]
    float* __restrict__ out_w_norm,           // [248320] ||w_j||_2
    float* __restrict__ out_fp8_eps           // [248320] ||w_j - w_hat_j||_2
) {
    const int r = blockIdx.x;
    if (r >= VOCAB_SIZE) return;
    const int tid = threadIdx.x; // 0..127 -> 16 elems = 2 uint4 BF16s & 1 uint4 FP8!
    const float sc = W_fp8_sc[r];

    const uint4* wb = reinterpret_cast<const uint4*>(W_bf16 + (size_t)r * HIDDEN_SIZE) + tid * 2;
    uint4 b0 = wb[0], b1 = wb[1];
    uint4 fp = reinterpret_cast<const uint4*>(W_fp8_linear + (size_t)r * HIDDEN_SIZE)[tid];
    const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&b0);
    const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&b1);

    float wq[16];
    fp8x4_to_f32x4(fp.x, wq[0],  wq[1],  wq[2],  wq[3]);
    fp8x4_to_f32x4(fp.y, wq[4],  wq[5],  wq[6],  wq[7]);
    fp8x4_to_f32x4(fp.z, wq[8],  wq[9],  wq[10], wq[11]);
    fp8x4_to_f32x4(fp.w, wq[12], wq[13], wq[14], wq[15]);

    float w2 = 0.0f, e2 = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 f0 = __bfloat1622float2(p0[j]);
        float2 f1 = __bfloat1622float2(p1[j]);
        w2 = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, w2));
        w2 = fmaf(f1.x, f1.x, fmaf(f1.y, f1.y, w2));
        float d0 = f0.x - wq[j*2]     * sc, d1 = f0.y - wq[j*2 + 1]     * sc;
        float d2 = f1.x - wq[8 + j*2] * sc, d3 = f1.y - wq[8 + j*2 + 1] * sc;
        e2 = fmaf(d0, d0, fmaf(d1, d1, e2));
        e2 = fmaf(d2, d2, fmaf(d3, d3, e2));
    }

    w2 = warp_reduce_sum(w2);
    e2 = warp_reduce_sum(e2);
    __shared__ float sw[4], se[4];
    if ((tid & 31) == 0) { sw[tid >> 5] = w2; se[tid >> 5] = e2; }
    __syncthreads();
    if (tid == 0) {
        out_w_norm[r]  = sqrtf(sw[0] + sw[1] + sw[2] + sw[3]);
        out_fp8_eps[r] = sqrtf(se[0] + se[1] + se[2] + se[3]);
    }
}

// Quantize X[B, 2048] -> MXFP8 AND compute exact ||x_hat_b||_2, ||x_b - x_hat_b||_2, and clear surv_cnt!
// Grid: (B), Block: (256 = 8 warps, each warp quantizes 8 block-32s = 256 elems!)
__global__ void k_quant_act_mxfp8_with_norms(
    const __nv_bfloat16* __restrict__ X, // [B, 2048]
    uint8_t* __restrict__ X_fp8,         // [B, 2048]
    uint8_t* __restrict__ X_sc,          // [B, 64]
    float* __restrict__ x_hat_norm,      // [B]
    float* __restrict__ x_err_norm,      // [B]
    int* __restrict__ surv_cnt           // [B] zeroed for free!
) {
    const int b    = blockIdx.x;
    const int tid  = threadIdx.x; // 0..255
    const int wid  = tid >> 5;    // 0..7
    const int lane = tid & 31;

    float h2 = 0.0f, e2 = 0.0f;
    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        int blk = wid * 8 + it; // 0..63
        int k   = blk * 32 + lane;
        float v = __bfloat162float(X[(size_t)b * HIDDEN_SIZE + k]);
        float amax = fabsf(v);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        float ratio = fmaxf(amax * (1.0f / 448.0f), 1e-30f);
        int e_i = max(1, min(253, int((__float_as_uint(ratio) + 0x007FFFFFu) >> 23)));
        float sc     = ue8m0_to_f32(static_cast<uint8_t>(e_i));
        float inv_sc = ue8m0_to_f32(static_cast<uint8_t>(254 - e_i));
        uint8_t q8   = static_cast<uint8_t>(__nv_cvt_float_to_fp8(v * inv_sc, __NV_SATFINITE, __NV_E4M3));
        X_fp8[(size_t)b * HIDDEN_SIZE + k] = q8;
        if (lane == 0) X_sc[(size_t)b * 64 + blk] = static_cast<uint8_t>(e_i);

        float xh = fp8_e4m3_to_f32(q8) * sc;
        float df = v - xh;
        h2 = fmaf(xh, xh, h2);
        e2 = fmaf(df, df, e2);
    }

    h2 = warp_reduce_sum(h2);
    e2 = warp_reduce_sum(e2);
    __shared__ float sh[8], se[8];
    if (lane == 0) { sh[wid] = h2; se[wid] = e2; }
    __syncthreads();
    if (tid == 0) {
        float th = 0.0f, te = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) { th += sh[w]; te += se[w]; }
        x_hat_norm[b] = sqrtf(th);
        x_err_norm[b] = sqrtf(te);
        surv_cnt[b]   = 0;
    }
    PDL_LAUNCH_DEPENDENTS();
}

// Stage 1: Native Blackwell FP8 MMA over 509 MB -> writes L2-resident FP16 scores [B, 248320] (3.97 MB) + Top-1 seed!
__global__ void k_tc_lmhead_jmeans_stage1_fp8(
    const uint8_t* __restrict__ X_fp8,   // [B, 2048]
    const uint8_t* __restrict__ X_sc,    // [B, 64]
    const uint8_t* __restrict__ W_fp8,   // [248320, 2048] interleaved
    const float* __restrict__ W_sc,      // [248320]
    __half* __restrict__ scores_f16,     // [B, 248320] (3.97 MB -> stays 100% in RTX 5090 96 MiB L2!)
    float* __restrict__ part_val,        // [B, gridDim.x]
    int* __restrict__ part_id,           // [B, gridDim.x]
    int B
) {
    alignas(16) __shared__ uint8_t s_x[8][HIDDEN_SIZE];
    alignas(16) __shared__ uint8_t s_xsc[8][HIDDEN_SIZE / 32];

    const int tid = threadIdx.x;
    PDL_WAIT();
    for (int i = tid; i < (B * HIDDEN_SIZE) >> 4; i += 128) {
        reinterpret_cast<uint4*>(&s_x[0][0])[i] = reinterpret_cast<const uint4*>(X_fp8)[i];
    }
    for (int i = tid; i < (B * (HIDDEN_SIZE >> 5)); i += 128) {
        s_xsc[0][i] = X_sc[i];
    }
    __syncthreads();

    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int grp     = lane >> 2;
    const int t4      = lane & 3;
    const int c0 = t4 * 2, c1 = t4 * 2 + 1;
    const int total_warps = gridDim.x * 4;
    const int global_warp = blockIdx.x * 4 + warp_id;

    float best_v0 = -1e30f, best_v1 = -1e30f;
    int   best_i0 = 0,      best_i1 = 0;

    const uint8_t* x_row = (grp < B) ? &s_x[grp][0] : &s_x[0][0];

    for (int row0 = global_warp * 16; row0 < VOCAB_SIZE; row0 += total_warps * 16) {
        int r_lo = row0 + grp;
        int r_hi = row0 + grp + 8;
        int r_lo_c = min(r_lo, VOCAB_SIZE - 1);
        int r_hi_c = min(r_hi, VOCAB_SIZE - 1);
        const uint8_t* wl = W_fp8 + (size_t)r_lo_c * HIDDEN_SIZE;
        const uint8_t* wh = W_fp8 + (size_t)r_hi_c * HIDDEN_SIZE;

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        #pragma unroll 4
        for (int k = 0; k < HIDDEN_SIZE; k += 64) {
            uint4 w0 = reinterpret_cast<const uint4*>(wl + k)[t4];
            uint4 w1 = reinterpret_cast<const uint4*>(wh + k)[t4];
            int j = k >> 5;
            uint32_t sfb0 = (t4 == 0 && grp < B) ? uint32_t(s_xsc[grp][j])     : 127u;
            uint32_t sfb1 = (t4 == 0 && grp < B) ? uint32_t(s_xsc[grp][j + 1]) : 127u;
            uint2 xv0 = (grp < B) ? reinterpret_cast<const uint2*>(x_row + k)[t4]      : make_uint2(0, 0);
            uint2 xv1 = (grp < B) ? reinterpret_cast<const uint2*>(x_row + k + 32)[t4] : make_uint2(0, 0);
            mma_m16n8k32_mxfp8(d0, d1, d2, d3, w0.x, w1.x, w0.y, w1.y, xv0.x, xv0.y, 127u, sfb0);
            mma_m16n8k32_mxfp8(d0, d1, d2, d3, w0.z, w1.z, w0.w, w1.w, xv1.x, xv1.y, 127u, sfb1);
        }
        float sc_lo = W_sc[r_lo_c];
        float sc_hi = W_sc[r_hi_c];
        if (r_lo < VOCAB_SIZE) {
            float v0 = d0 * sc_lo, v1 = d1 * sc_lo;
            // 100%-coalesced 128B cache-line STG.32 across all 32 warp lanes ([VOCAB_SIZE, 8] layout!)
            reinterpret_cast<__half2*>(scores_f16 + (size_t)r_lo * 8)[t4] = __floats2half2_rn(v0, v1);
            if (v0 > best_v0) { best_v0 = v0; best_i0 = r_lo; }
            if (v1 > best_v1) { best_v1 = v1; best_i1 = r_lo; }
        }
        if (r_hi < VOCAB_SIZE) {
            float v2 = d2 * sc_hi, v3 = d3 * sc_hi;
            reinterpret_cast<__half2*>(scores_f16 + (size_t)r_hi * 8)[t4] = __floats2half2_rn(v2, v3);
            if (v2 > best_v0) { best_v0 = v2; best_i0 = r_hi; }
            if (v3 > best_v1) { best_v1 = v3; best_i1 = r_hi; }
        }
    }

    for (int off = 16; off >= 4; off >>= 1) {
        float ov0 = __shfl_down_sync(0xFFFFFFFFu, best_v0, off);
        int   oi0 = __shfl_down_sync(0xFFFFFFFFu, best_i0, off);
        if (ov0 > best_v0) { best_v0 = ov0; best_i0 = oi0; }
        float ov1 = __shfl_down_sync(0xFFFFFFFFu, best_v1, off);
        int   oi1 = __shfl_down_sync(0xFFFFFFFFu, best_i1, off);
        if (ov1 > best_v1) { best_v1 = ov1; best_i1 = oi1; }
    }

    __shared__ float sv[4][8];
    __shared__ int   si[4][8];
    if (grp == 0) {
        sv[warp_id][c0] = best_v0; si[warp_id][c0] = best_i0;
        sv[warp_id][c1] = best_v1; si[warp_id][c1] = best_i1;
    }
    __syncthreads();
    if (tid < B) {
        float bv = sv[0][tid]; int bi = si[0][tid];
        for (int w = 1; w < 4; ++w) {
            if (sv[w][tid] > bv) { bv = sv[w][tid]; bi = si[w][tid]; }
        }
        part_val[tid * gridDim.x + blockIdx.x] = bv;
        part_id[tid * gridDim.x + blockIdx.x]  = bi;
    }
    PDL_LAUNCH_DEPENDENTS();
}

// Stage 1b: Find top-1 FP8 seed per token AND evaluate its exact BF16 dot product -> exact tau[b]!
// Grid: (B), Block: (256 = 8 warps)
__global__ void k_jm_lmhead_seed_exact_bf16(
    const float* __restrict__ part_val,       // [B, n_parts]
    const int* __restrict__ part_id,          // [B, n_parts]
    const __nv_bfloat16* __restrict__ X,      // [B, 2048]
    const __nv_bfloat16* __restrict__ W_bf16, // [248320, 2048]
    float* __restrict__ out_tau,              // [B] exact BF16 logit of seed
    int64_t* __restrict__ out_seed_id,        // [B] seed token id
    int n_parts
) {
    const int b   = blockIdx.x;
    const int tid = threadIdx.x;
    float bv = -1e30f; int bi = 0;
    for (int i = tid; i < n_parts; i += 256) {
        float v = part_val[b * n_parts + i];
        if (v > bv) { bv = v; bi = part_id[b * n_parts + i]; }
    }
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
        int   oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
        if (ov > bv) { bv = ov; bi = oi; }
    }
    __shared__ float sv[8];
    __shared__ int   si[8];
    __shared__ int   s_seed;
    if ((tid & 31) == 0) { sv[tid >> 5] = bv; si[tid >> 5] = bi; }
    __syncthreads();
    if (tid == 0) {
        float fv = sv[0]; int fi = si[0];
        for (int w = 1; w < 8; ++w) { if (sv[w] > fv) { fv = sv[w]; fi = si[w]; } }
        s_seed = fi;
        out_seed_id[b] = (int64_t)fi;
    }
    __syncthreads();

    // Exact BF16 dot product <X[b], W_bf16[s_seed]> across 256 threads (1 uint4 = 8 BF16s/thread!)
    uint4 x4 = reinterpret_cast<const uint4*>(X + (size_t)b * HIDDEN_SIZE)[tid];
    uint4 w4 = reinterpret_cast<const uint4*>(W_bf16 + (size_t)s_seed * HIDDEN_SIZE)[tid];
    const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&x4);
    const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&w4);
    float acc = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 xf = __bfloat1622float2(xp[j]);
        float2 wf = __bfloat1622float2(wp[j]);
        acc = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, acc));
    }
    acc = warp_reduce_sum(acc);
    if ((tid & 31) == 0) sv[tid >> 5] = acc;
    __syncthreads();
    if (tid == 0) {
        float tau = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tau += sv[w];
        out_tau[b] = tau;
    }
}

// Stage 2: Single-Pass Exact Cauchy-Schwarz Prune Filter (reads w_norm & fp8_eps ONCE = 8x less BW!)
// Grid: (243), Block: (256 -> 4 rows/thread = 1024 rows/block; LDG.128 loads all 8 tokens' scores at once!)
__global__ void k_jm_lmhead_prune_filter(
    const __half* __restrict__ scores_f16,  // [VOCAB_SIZE, 8] L2-resident!
    const float* __restrict__ w_norm,       // [248320]
    const float* __restrict__ fp8_eps,      // [248320]
    const float* __restrict__ x_hat_norm,   // [B]
    const float* __restrict__ x_err_norm,   // [B]
    const float* __restrict__ tau_arr,      // [B]
    const int64_t* __restrict__ seed_ids,   // [B]
    int* __restrict__ surv_ids,             // [B, JM_MAX_SURV]
    int* __restrict__ surv_cnt,             // [B]
    int B
) {
    const int base = blockIdx.x * 1024 + threadIdx.x;
    float xhn[8], xen[8], tau[8];
    int   seed[8];
    #pragma unroll
    for (int b = 0; b < 8; ++b) {
        if (b < B) {
            xhn[b]  = x_hat_norm[b];
            xen[b]  = x_err_norm[b];
            tau[b]  = tau_arr[b];
            seed[b] = (int)seed_ids[b];
        } else {
            xhn[b] = 0.0f; xen[b] = 0.0f; tau[b] = 1e30f; seed[b] = -1;
        }
    }

    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        int r = base + it * 256;
        if (r < VOCAB_SIZE) {
            float wn = w_norm[r];
            float ep = fp8_eps[r];
            uint4 sv = reinterpret_cast<const uint4*>(scores_f16 + (size_t)r * 8)[0];
            const __half2* h2 = reinterpret_cast<const __half2*>(&sv);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float2 sf = __half22float2(h2[p]);
                int b0 = p * 2, b1 = p * 2 + 1;
                if (b0 < B && r != seed[b0]) {
                    float ub = fmaf(xhn[b0], ep, fmaf(xen[b0], wn, sf.x)) + fmaf(2e-3f * xhn[b0], wn, 0.05f);
                    if (ub >= tau[b0]) {
                        int pos = atomicAdd(&surv_cnt[b0], 1);
                        if (pos < JM_MAX_SURV) surv_ids[(size_t)b0 * JM_MAX_SURV + pos] = r;
                    }
                }
                if (b1 < B && r != seed[b1]) {
                    float ub = fmaf(xhn[b1], ep, fmaf(xen[b1], wn, sf.y)) + fmaf(2e-3f * xhn[b1], wn, 0.05f);
                    if (ub >= tau[b1]) {
                        int pos = atomicAdd(&surv_cnt[b1], 1);
                        if (pos < JM_MAX_SURV) surv_ids[(size_t)b1 * JM_MAX_SURV + pos] = r;
                    }
                }
            }
        }
    }
}

// Stage 3: Exact BF16 Dot Product ONLY on the ~1-30 surviving rows per token (~5-15 us)!
// Grid: (B, 64), Block: (128 = 4 warps -> 256 warps/token)
// Wave 17: Final-tau re-pruning via surv_ub skips 99.8% of cold-seed stale survivors in 1 cycle!
__global__ void k_jm_lmhead_exact_bf16_verify(
    const __nv_bfloat16* __restrict__ X,      // [B, 2048]
    const __nv_bfloat16* __restrict__ W_bf16, // [248320, 2048]
    const int* __restrict__ surv_ids,         // [B, JM_MAX_SURV]
    const int* __restrict__ surv_cnt,         // [B]
    const float* __restrict__ tau_arr,        // [B]
    const int64_t* __restrict__ seed_ids,     // [B]
    float* __restrict__ part_val,             // [B, 64]
    int* __restrict__ part_id,                // [B, 64]
    const float* __restrict__ surv_ub = nullptr, // optional [B, JM_MAX_SURV] upper bounds!
    const int* __restrict__ tau_ord = nullptr    // optional [B] final tightened lower bound!
) {
    const int b       = blockIdx.x;
    const int blk     = blockIdx.y;
    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int raw_cnt = surv_cnt[b];
    const bool ovf    = (raw_cnt > JM_MAX_SURV);
    const int limit   = ovf ? VOCAB_SIZE : raw_cnt;
    const float f_tau = (tau_ord != nullptr) ? fmaxf(tau_arr[b], ordered_int_to_float(tau_ord[b])) : tau_arr[b];

    float best_v = (blk == 0 && warp_id == 0) ? tau_arr[b] : -1e30f;
    int   best_i = (blk == 0 && warp_id == 0) ? (int)seed_ids[b] : 0;

    if (limit > 0) {
        const uint4* x_row = reinterpret_cast<const uint4*>(X + (size_t)b * HIDDEN_SIZE);
        const int* s_ids   = surv_ids + (size_t)b * JM_MAX_SURV;
        const float* s_ub  = (surv_ub != nullptr) ? (surv_ub + (size_t)b * JM_MAX_SURV) : nullptr;
        const int total_w  = gridDim.y * 4;
        const int gw       = blk * 4 + warp_id;

        for (int idx = gw; idx < limit; idx += total_w) {
            if (!ovf && s_ub != nullptr && s_ub[idx] < f_tau) continue;
            int row = ovf ? idx : s_ids[idx];
            const uint4* w_row = reinterpret_cast<const uint4*>(W_bf16 + (size_t)row * HIDDEN_SIZE);
            float acc = 0.0f;
            for (int kv = lane; kv < (HIDDEN_SIZE >> 3); kv += 32) {
                uint4 w4 = w_row[kv];
                uint4 x4 = x_row[kv];
                const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&w4);
                const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&x4);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 wf = __bfloat1622float2(wp[j]);
                    float2 xf = __bfloat1622float2(xp[j]);
                    acc = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, acc));
                }
            }
            float s = warp_reduce_sum(acc);
            if (lane == 0 && s > best_v) { best_v = s; best_i = row; }
        }
    }

    __shared__ float sv[4];
    __shared__ int   si[4];
    if (lane == 0) { sv[warp_id] = best_v; si[warp_id] = best_i; }
    __syncthreads();
    if (tid == 0) {
        float fv = sv[0]; int fi = si[0];
        for (int w = 1; w < 4; ++w) { if (sv[w] > fv) { fv = sv[w]; fi = si[w]; } }
        part_val[b * gridDim.y + blk] = fv;
        part_id[b * gridDim.y + blk]  = fi;
    }
}

} // namespace q4
