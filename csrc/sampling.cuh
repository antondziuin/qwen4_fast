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

// Stage 1: Exact top-64 per 3880-token partition (100% deterministic tie-break: smaller id wins)
// Grid: dim3(SAMPLE_TOPK_PARTS, B), Block: 256 (8 warps), Shared: ~15.6 KB
__global__ void __launch_bounds__(256) k_logits_topk64_stage1(
    const float* __restrict__ logits, // [B, 248320]
    float* __restrict__ part_v,       // [B, 64, 64]
    int* __restrict__ part_i          // [B, 64, 64]
) {
    const int p   = blockIdx.x;
    const int b   = blockIdx.y;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int base = p * SAMPLE_PART_LEN;

    __shared__ float sv[SAMPLE_PART_LEN];
    __shared__ float sw_v[8];
    __shared__ int   sw_i[8];

    const float* row = logits + (size_t)b * SAMPLE_VOCAB_SIZE + base;
    for (int i = tid; i < SAMPLE_PART_LEN; i += 256) {
        float v = row[i];
        if (!(v > -1e37f)) v = -1e37f; // guard NaN / -inf
        sv[i] = v;
    }
    __syncthreads();

    float* out_v = part_v + ((size_t)b * SAMPLE_TOPK_PARTS + p) * SAMPLE_TOPK;
    int*   out_i = part_i + ((size_t)b * SAMPLE_TOPK_PARTS + p) * SAMPLE_TOPK;

    for (int k = 0; k < SAMPLE_TOPK; ++k) {
        float bv = -1e38f;
        int   bi = SAMPLE_PART_LEN;
        for (int i = tid; i < SAMPLE_PART_LEN; i += 256) {
            float v = sv[i];
            if (v > bv || (v == bv && i < bi)) {
                bv = v;
                bi = i;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
            int   oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            sw_v[wid] = bv;
            sw_i[wid] = bi;
        }
        __syncthreads();
        if (tid == 0) {
            float wv = sw_v[0];
            int   wi = sw_i[0];
            for (int w = 1; w < 8; ++w) {
                if (sw_v[w] > wv || (sw_v[w] == wv && sw_i[w] < wi)) {
                    wv = sw_v[w];
                    wi = sw_i[w];
                }
            }
            out_v[k] = wv;
            out_i[k] = base + wi;
            if (wi < SAMPLE_PART_LEN) sv[wi] = -1e38f;
        }
        __syncthreads();
    }
}

// Stage 2: Exact global top-64 across all 64 * 64 = 4096 partition winners
// Grid: dim3(B), Block: 256 (8 warps), Shared: ~32.9 KB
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
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    __shared__ float sv[M];
    __shared__ int   si[M];
    __shared__ float sw_v[8];
    __shared__ int   sw_id[8];
    __shared__ int   sw_pos[8];

    const float* pv = part_v + (size_t)b * M;
    const int*   pi = part_i + (size_t)b * M;
    for (int i = tid; i < M; i += 256) {
        sv[i] = pv[i];
        si[i] = pi[i];
    }
    __syncthreads();

    float* ov = out_v + (size_t)b * SAMPLE_TOPK;
    int*   oi = out_i + (size_t)b * SAMPLE_TOPK;

    for (int k = 0; k < SAMPLE_TOPK; ++k) {
        float bv = -1e38f;
        int   bid = SAMPLE_VOCAB_SIZE;
        int   bpos = M;
        for (int i = tid; i < M; i += 256) {
            float v = sv[i];
            int id  = si[i];
            if (v > bv || (v == bv && id < bid)) {
                bv = v;
                bid = id;
                bpos = i;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float fv = __shfl_down_sync(0xFFFFFFFFu, bv, off);
            int   fi = __shfl_down_sync(0xFFFFFFFFu, bid, off);
            int   fp = __shfl_down_sync(0xFFFFFFFFu, bpos, off);
            if (fv > bv || (fv == bv && fi < bid)) {
                bv = fv;
                bid = fi;
                bpos = fp;
            }
        }
        if (lane == 0) {
            sw_v[wid]   = bv;
            sw_id[wid]  = bid;
            sw_pos[wid] = bpos;
        }
        __syncthreads();
        if (tid == 0) {
            float wv   = sw_v[0];
            int   wid0 = sw_id[0];
            int   wpos = sw_pos[0];
            for (int w = 1; w < 8; ++w) {
                if (sw_v[w] > wv || (sw_v[w] == wv && sw_id[w] < wid0)) {
                    wv   = sw_v[w];
                    wid0 = sw_id[w];
                    wpos = sw_pos[w];
                }
            }
            ov[k] = wv;
            oi[k] = wid0;
            if (k == 0 && out_argmax != nullptr) out_argmax[b] = (int64_t)wid0;
            if (wpos < M) sv[wpos] = -1e38f;
        }
        __syncthreads();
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
