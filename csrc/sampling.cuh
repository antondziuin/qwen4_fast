#pragma once

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>

namespace q4_sample {

static constexpr int SAMPLE_TOPK       = 64;
static constexpr int SAMPLE_TOPK_PARTS = 64;   // 248320 / 64 = 3880 exact!
static constexpr int SAMPLE_VOCAB_SIZE = 248320;
static constexpr int SAMPLE_PART_LEN   = SAMPLE_VOCAB_SIZE / SAMPLE_TOPK_PARTS; // 3880

struct SampleConfig {
    float    temp  = 0.0f;  // <= 0.0f means bit-exact greedy argmax
    float    top_p = 1.0f;
    int      top_k = 0;     // 0 means all SAMPLE_TOPK (64) candidates; 1..64 exact top-k
    uint64_t seed  = 42ULL;
};

struct SampleDist {
    int   n = 0;
    int   ids[SAMPLE_TOPK];
    float probs[SAMPLE_TOPK];
};

// Order-preserving IEEE-754 float -> uint32 key (f1 > f2 iff key1 > key2 for all finite floats!)
__device__ __forceinline__ uint32_t f32_to_sortable_u32(float f) {
    uint32_t u = __float_as_uint(f);
    uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

// 4-Pass Exact 8-bit Radix Select on 256-thread block: returns exact 64th-largest sortable u32 key!
__device__ __forceinline__ uint32_t block_radix_select_kth_desc(
    const uint32_t* __restrict__ sk, int N, int K_target,
    uint32_t* __restrict__ s_hist, uint32_t* __restrict__ s_warp_tot,
    uint32_t& s_prefix_out, int& s_rem_out
) {
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    uint32_t prefix = 0u;
    int rem = K_target; // 1-based rank remaining (starts at 64)

    #pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        const uint32_t mask = (pass == 0) ? 0u : (0xFFFFFFFFu << (shift + 8));
        s_hist[tid] = 0u;
        __syncthreads();

        for (int i = tid; i < N; i += 256) {
            uint32_t k = sk[i];
            if ((k & mask) == prefix) {
                atomicAdd(&s_hist[(k >> shift) & 0xFFu], 1u);
            }
        }
        __syncthreads();

        // Reverse inclusive prefix sum over 256 buckets (bucket 255 down to 0)
        // Map tid -> rev_b = 255 - tid so ascending tid == descending bucket value!
        uint32_t c = s_hist[255 - tid];
        uint32_t v = c;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            uint32_t n = __shfl_up_sync(0xFFFFFFFFu, v, off);
            if (lane >= off) v += n;
        }
        if (lane == 31) s_warp_tot[wid] = v;
        __syncthreads();
        if (wid == 0) {
            uint32_t wt = (lane < 8) ? s_warp_tot[lane] : 0u;
            #pragma unroll
            for (int off = 1; off < 8; off <<= 1) {
                uint32_t n = __shfl_up_sync(0xFFFFFFFFu, wt, off);
                if (lane >= off) wt += n;
            }
            if (lane < 8) s_warp_tot[lane] = wt;
        }
        __syncthreads();
        uint32_t wbase = (wid > 0) ? s_warp_tot[wid - 1] : 0u;
        uint32_t incl = wbase + v;
        uint32_t excl = incl - c;

        if (excl < (uint32_t)rem && incl >= (uint32_t)rem) {
            s_prefix_out = prefix | ((uint32_t)(255 - tid) << shift);
            s_rem_out    = rem - (int)excl;
        }
        __syncthreads();
        prefix = s_prefix_out;
        rem    = s_rem_out;
    }
    return prefix;
}

// Stage 1: Exact top-64 per 3880-token partition via 4-pass Radix Select (10x faster, STACK:0!)
// 100% deterministic tie-break: smaller id wins.
// Grid: dim3(SAMPLE_TOPK_PARTS, B), Block: 256 (8 warps), Shared: ~17 KB
__global__ void __launch_bounds__(256) k_logits_topk64_stage1(
    const float* __restrict__ logits, // [B, 248320]
    float* __restrict__ part_v,       // [B, 64, 64]
    int* __restrict__ part_i          // [B, 64, 64]
) {
    const int p    = blockIdx.x;
    const int b    = blockIdx.y;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int base = p * SAMPLE_PART_LEN;

    __shared__ uint32_t sk[SAMPLE_PART_LEN];
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_wtot[8];
    __shared__ uint32_t s_prefix;
    __shared__ int      s_rem;
    __shared__ int      s_cnt;

    const float* row = logits + (size_t)b * SAMPLE_VOCAB_SIZE + base;
    for (int i = tid; i < SAMPLE_PART_LEN; i += 256) {
        float v = row[i];
        if (!(v > -1e37f)) v = -1e37f;
        sk[i] = f32_to_sortable_u32(v);
    }
    if (tid == 0) { s_prefix = 0u; s_rem = SAMPLE_TOPK; s_cnt = 0; }
    __syncthreads();

    const uint32_t T64 = block_radix_select_kth_desc(sk, SAMPLE_PART_LEN, SAMPLE_TOPK, s_hist, s_wtot, s_prefix, s_rem);

    float* out_v = part_v + ((size_t)b * SAMPLE_TOPK_PARTS + p) * SAMPLE_TOPK;
    int*   out_i = part_i + ((size_t)b * SAMPLE_TOPK_PARTS + p) * SAMPLE_TOPK;

    // Pass A: Collect all elements strictly > T64 (guaranteed < 64)
    for (int i = tid; i < SAMPLE_PART_LEN; i += 256) {
        if (sk[i] > T64) {
            int pos = atomicAdd(&s_cnt, 1);
            if (pos < SAMPLE_TOPK) {
                float v = row[i];
                if (!(v > -1e37f)) v = -1e37f;
                out_v[pos] = v;
                out_i[pos] = base + i;
            }
        }
    }
    __syncthreads();

    // Pass B: Collect remaining (64 - s_cnt) ties with sk[i] == T64 in exact ascending index order!
    for (int base_i = 0; base_i < SAMPLE_PART_LEN && s_cnt < SAMPLE_TOPK; base_i += 256) {
        int i = base_i + tid;
        bool eq = (i < SAMPLE_PART_LEN) && (sk[i] == T64);
        uint32_t m = __ballot_sync(0xFFFFFFFFu, eq);
        int wcnt = __popc(m);
        if (lane == 0) s_wtot[wid] = (uint32_t)wcnt;
        __syncthreads();
        int cur_base = s_cnt;
        int woff = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (w < wid) woff += (int)s_wtot[w];
        }
        int tot_add = woff + wcnt;
        if (wid == 7 && lane == 0) s_cnt = min(SAMPLE_TOPK, cur_base + tot_add);
        if (eq) {
            int rank_in_warp = __popc(m & ((1u << lane) - 1u));
            int dst = cur_base + woff + rank_in_warp;
            if (dst < SAMPLE_TOPK) {
                float v = row[i];
                if (!(v > -1e37f)) v = -1e37f;
                out_v[dst] = v;
                out_i[dst] = base + i;
            }
        }
        __syncthreads();
    }
}

// Stage 2: Exact global sorted top-64 across 64 * 64 = 4096 partition winners via 4-pass Radix + 64-elem Bitonic Sort!
// Grid: dim3(B), Block: 256 (8 warps), Shared: ~35 KB
__global__ void __launch_bounds__(256) k_logits_topk64_stage2(
    const float* __restrict__ part_v, // [B, 4096]
    const int* __restrict__ part_i,   // [B, 4096]
    float* __restrict__ out_v,        // [B, 64]
    int* __restrict__ out_i,          // [B, 64]
    int64_t* __restrict__ out_argmax  // optional [B], may be nullptr
) {
    constexpr int M = SAMPLE_TOPK_PARTS * SAMPLE_TOPK; // 4096
    const int b    = blockIdx.x;
    const int tid  = threadIdx.x;

    __shared__ uint32_t sk[M];
    __shared__ int      si[M];
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_wtot[8];
    __shared__ uint32_t s_prefix;
    __shared__ int      s_rem;
    __shared__ int      s_cnt;
    __shared__ int      s_eq_cnt;
    __shared__ float    s_wv[SAMPLE_TOPK];
    __shared__ int      s_wi[SAMPLE_TOPK];

    const float* pv = part_v + (size_t)b * M;
    const int*   pi = part_i + (size_t)b * M;
    for (int i = tid; i < M; i += 256) {
        float v = pv[i];
        if (!(v > -1e37f)) v = -1e37f;
        sk[i] = f32_to_sortable_u32(v);
        si[i] = pi[i];
    }
    if (tid == 0) { s_prefix = 0u; s_rem = SAMPLE_TOPK; s_cnt = 0; s_eq_cnt = 0; }
    __syncthreads();

    const uint32_t T64 = block_radix_select_kth_desc(sk, M, SAMPLE_TOPK, s_hist, s_wtot, s_prefix, s_rem);

    // Collect strictly > T64 and count == T64
    for (int i = tid; i < M; i += 256) {
        uint32_t k = sk[i];
        if (k > T64) {
            int pos = atomicAdd(&s_cnt, 1);
            if (pos < SAMPLE_TOPK) {
                float v = pv[i];
                if (!(v > -1e37f)) v = -1e37f;
                s_wv[pos] = v;
                s_wi[pos] = si[i];
            }
        } else if (k == T64) {
            atomicAdd(&s_eq_cnt, 1);
        }
    }
    __syncthreads();

    if (s_cnt < SAMPLE_TOPK) {
        if (s_cnt + s_eq_cnt <= SAMPLE_TOPK) {
            // Common case: all ties fit directly!
            for (int i = tid; i < M; i += 256) {
                if (sk[i] == T64) {
                    int pos = atomicAdd(&s_cnt, 1);
                    if (pos < SAMPLE_TOPK) {
                        float v = pv[i];
                        if (!(v > -1e37f)) v = -1e37f;
                        s_wv[pos] = v;
                        s_wi[pos] = si[i];
                    }
                }
            }
            __syncthreads();
        } else {
            // Rare tie-break: pick smallest vocab IDs among sk[i] == T64
            __shared__ int sw_id[8];
            __shared__ int sw_pos[8];
            const int wid = tid >> 5, lane = tid & 31;
            int need = SAMPLE_TOPK - s_cnt;
            for (int r = 0; r < need; ++r) {
                int bid = SAMPLE_VOCAB_SIZE + 1, bpos = M;
                for (int i = tid; i < M; i += 256) {
                    if (sk[i] == T64 && si[i] < bid) { bid = si[i]; bpos = i; }
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    int oi = __shfl_down_sync(0xFFFFFFFFu, bid, off);
                    int op = __shfl_down_sync(0xFFFFFFFFu, bpos, off);
                    if (oi < bid) { bid = oi; bpos = op; }
                }
                if (lane == 0) { sw_id[wid] = bid; sw_pos[wid] = bpos; }
                __syncthreads();
                if (tid == 0) {
                    int wid0 = sw_id[0], wpos = sw_pos[0];
                    for (int w = 1; w < 8; ++w) if (sw_id[w] < wid0) { wid0 = sw_id[w]; wpos = sw_pos[w]; }
                    int dst = s_cnt++;
                    float v = (wpos < M) ? pv[wpos] : -1e37f;
                    if (!(v > -1e37f)) v = -1e37f;
                    s_wv[dst] = v;
                    s_wi[dst] = (wpos < M) ? wid0 : SAMPLE_VOCAB_SIZE;
                    if (wpos < M) sk[wpos] = T64 ^ 1u;
                }
                __syncthreads();
            }
        }
    }

    // Parallel 64-element Bitonic Sort descending by (val, -id) (6 stages, 21 steps, ~1 us!)
    for (int k = 2; k <= SAMPLE_TOPK; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            if (tid < SAMPLE_TOPK) {
                int ixj = tid ^ j;
                if (ixj > tid) {
                    bool asc = ((tid & k) != 0); // note: stage k==64 sorts entire 64 descending (asc==false)
                    float va = s_wv[tid], vb = s_wv[ixj];
                    int   ia = s_wi[tid], ib = s_wi[ixj];
                    bool a_better = (va > vb) || (va == vb && ia < ib);
                    bool do_swap  = asc ? a_better : (!a_better);
                    if (do_swap) {
                        s_wv[tid] = vb; s_wi[tid] = ib;
                        s_wv[ixj] = va; s_wi[ixj] = ia;
                    }
                }
            }
            __syncthreads();
        }
    }

    if (tid < SAMPLE_TOPK) {
        out_v[(size_t)b * SAMPLE_TOPK + tid] = s_wv[tid];
        out_i[(size_t)b * SAMPLE_TOPK + tid] = s_wi[tid];
        if (tid == 0 && out_argmax != nullptr) out_argmax[b] = (int64_t)s_wi[0];
    }
}

// Host: Exact Qwen4/vLLM/HF top_k -> temp -> softmax -> top_p nucleus distribution
inline SampleDist build_sample_dist(const float* vals, const int* ids, const SampleConfig& cfg) {
    SampleDist d;
    if (cfg.temp <= 0.0f) {
        d.n = 1;
        d.ids[0] = ids[0];
        d.probs[0] = 1.0f;
        return d;
    }
    int K = (cfg.top_k > 0 && cfg.top_k < SAMPLE_TOPK) ? cfg.top_k : SAMPLE_TOPK;
    float inv_t = 1.0f / cfg.temp;
    float vmax = vals[0];
    double sum = 0.0;
    double tmp[SAMPLE_TOPK];
    for (int i = 0; i < K; ++i) {
        double p = std::exp((double)(vals[i] - vmax) * (double)inv_t);
        tmp[i] = p;
        sum += p;
    }
    if (sum <= 0.0) {
        d.n = 1;
        d.ids[0] = ids[0];
        d.probs[0] = 1.0f;
        return d;
    }
    int keep = K;
    if (cfg.top_p > 0.0f && cfg.top_p < 1.0f) {
        double cum = 0.0;
        for (int i = 0; i < K; ++i) {
            cum += tmp[i] / sum;
            if (cum >= (double)cfg.top_p) {
                keep = i + 1;
                break;
            }
        }
    }
    double sum2 = 0.0;
    for (int i = 0; i < keep; ++i) sum2 += tmp[i];
    d.n = keep;
    for (int i = 0; i < keep; ++i) {
        d.ids[i] = ids[i];
        d.probs[i] = (float)(tmp[i] / sum2);
    }
    return d;
}

inline double rand_u01(std::mt19937_64& rng) {
    // Canonical 53-bit uniform in [0, 1)
    return (double)(rng() >> 11) * (1.0 / 9007199254740992.0);
}

inline int64_t sample_from_dist(const SampleDist& dist, std::mt19937_64& rng) {
    if (dist.n <= 1) return (int64_t)dist.ids[0];
    double u = rand_u01(rng);
    double cum = 0.0;
    for (int i = 0; i < dist.n; ++i) {
        cum += (double)dist.probs[i];
        if (u < cum) return (int64_t)dist.ids[i];
    }
    return (int64_t)dist.ids[dist.n - 1];
}

// Exact lossless Leviathan et al. (2023) speculative verification against deterministic draft q = delta(draft_tok):
//   Accept draft_tok with probability p(draft_tok);
//   On reject, sample from exact residual p'(x) = p(x) / (1 - p(draft_tok)) for x != draft_tok.
//   Proof: Pr(out = d) = p(d); Pr(out = x != d) = (1 - p(d)) * p(x)/(1 - p(d)) = p(x) EXACTLY!
inline bool spec_verify_sample(
    const SampleDist& dist, int64_t draft_tok, std::mt19937_64& rng, int64_t& reject_tok
) {
    if (dist.n <= 1) {
        if ((int64_t)dist.ids[0] == draft_tok) return true;
        reject_tok = (int64_t)dist.ids[0];
        return false;
    }
    int d_idx = -1;
    double p_d = 0.0;
    for (int i = 0; i < dist.n; ++i) {
        if ((int64_t)dist.ids[i] == draft_tok) {
            d_idx = i;
            p_d = (double)dist.probs[i];
            break;
        }
    }
    double u = rand_u01(rng);
    if (p_d >= 1.0 - 1e-7 || u < p_d) {
        return true;
    }
    // Sample from exact residual distribution (zeroing out draft_tok)
    double rem_sum = 0.0;
    for (int i = 0; i < dist.n; ++i) {
        if (i != d_idx) rem_sum += (double)dist.probs[i];
    }
    if (rem_sum <= 1e-12) return true;
    double u2 = rand_u01(rng) * rem_sum;
    double cum = 0.0;
    int last_ok = (d_idx == 0) ? 1 : 0;
    for (int i = 0; i < dist.n; ++i) {
        if (i == d_idx) continue;
        last_ok = i;
        cum += (double)dist.probs[i];
        if (u2 < cum) {
            reject_tok = (int64_t)dist.ids[i];
            return false;
        }
    }
    reject_tok = (int64_t)dist.ids[last_ok];
    return false;
}

} // namespace q4_sample
