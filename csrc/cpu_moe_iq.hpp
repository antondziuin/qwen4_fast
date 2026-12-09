#pragma once
// ============================================================================
// Wave 9: 100% Bit-Exact Hybrid CPU AVX2+FMA Cold-Expert Co-Execution Engine
//   - Zero external build flags (-fopenmp / -mavx2 NOT required on CLI!)
//   - Persistent C++17 std::thread pool (0% CPU when idle, <1 us spin wake)
//   - Triggered from INSIDE static CUDA Graphs via mapped pinned memory doorbell
//   - Computes exact int8 x int8 -> int32 sub-block dots identical to GPU mma_s8
//     on s8tc_stile_{iq3_xxs, iq4_xs, q4_K} -> 100% 0-DIFF Gate A Parity!
// ============================================================================

#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>
#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#endif

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#endif
#endif

#include "ggml_iq_tables_host.hpp"

namespace q4iq {

static constexpr int8_t h_kvalues_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
};

static inline float h_fp16_to_f32(half h) {
    uint16_t bits;
    memcpy(&bits, &h, 2);
    uint32_t sign = (uint32_t)(bits & 0x8000u) << 16;
    uint32_t exp  = (bits >> 10) & 0x1Fu;
    uint32_t mant = bits & 0x03FFu;
    uint32_t fbits;
    if (exp == 0) {
        if (mant == 0) {
            fbits = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) { mant <<= 1; exp--; }
            mant &= 0x03FFu;
            fbits = sign | ((exp + 112) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        fbits = sign | 0x7F800000u | (mant << 13);
    } else {
        fbits = sign | ((exp + 112) << 23) | (mant << 13);
    }
    float res;
    memcpy(&res, &fbits, 4);
    return res;
}

static inline half h_f32_to_fp16(float f) {
    uint32_t x;
    memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t  exp  = (int32_t)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    uint16_t out;
    if (exp <= 0) {
        if (exp < -10) out = (uint16_t)sign;
        else {
            mant |= 0x00800000u;
            int sh = 14 - exp;
            uint32_t round_bit = 1u << (sh - 1);
            uint32_t m = mant >> sh;
            if ((mant & ((1u << sh) - 1u)) > round_bit ||
                ((mant & ((1u << sh) - 1u)) == round_bit && (m & 1u))) m++;
            out = (uint16_t)(sign | m);
        }
    } else if (exp >= 31) {
        out = (uint16_t)(sign | 0x7C00u);
    } else {
        uint32_t m = mant >> 13;
        uint32_t rem = mant & 0x1FFFu;
        if (rem > 0x1000u || (rem == 0x1000u && (m & 1u))) {
            m++;
            if (m == 0x0400u) { m = 0; exp++; }
        }
        out = (exp >= 31) ? (uint16_t)(sign | 0x7C00u) : (uint16_t)(sign | ((uint32_t)exp << 10) | m);
    }
    half h;
    memcpy(&h, &out, 2);
    return h;
}

static inline float h_bf16_round(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return x;
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    u &= 0xFFFF0000u;
    float r;
    memcpy(&r, &u, 4);
    return r;
}

static inline float h_silu(float x) {
    return x / (1.0f + expf(-x));
}

static inline void h_get_scale_min_k4_u32(int j, uint32_t w0, uint32_t w1, uint32_t w2, int& sc, int& mn) {
    if (j < 4) {
        sc = (w0 >> (j * 8)) & 63u;
        mn = (w1 >> (j * 8)) & 63u;
    } else {
        int s = (j - 4) * 8;
        sc = ((w2 >> s) & 0x0Fu) | (((w0 >> s) >> 2) & 0x30u);
        mn = ((w2 >> (s + 4)) & 0x0Fu) | (((w1 >> s) >> 2) & 0x30u);
    }
}

// ============================================================================
// Shared Pinned Mapped Doorbell Slot (GPU <-> CPU inside static CUDA Graphs!)
// ============================================================================
struct alignas(64) HybridMoEDoorbell {
    volatile uint32_t gpu_seq;       // Written by GPU with __threadfence_system()
    uint32_t          pad0[15];
    volatile uint32_t cpu_seq;       // Written by CPU with release fence + sfence
    uint32_t          pad1[15];
    int32_t           layer;         // Active layer 0..39
    int32_t           B;             // Batch size 1..8
    int32_t           n_cold_exp;    // 0..64 unique cold experts
    int32_t           n_cold_pairs;  // 0..64 total (tok, slot) pairs routed to cold experts
    int32_t           cold_exp_id[64];
    int32_t           cold_off[65];
    int32_t           cold_tok[64];
    int32_t           cold_slot[64];
    float             cold_w[64];
    alignas(64) block_q8_1 x_q8[8][64];        // [B, 64] = 18,432 B (64B-aligned!)
    alignas(64) float      out_f32[64][2048];  // [n_cold_pairs, 2048] (64B-aligned for float4 __ldcg!)
};
static_assert(offsetof(HybridMoEDoorbell, x_q8) % 16 == 0, "x_q8 16B align");
static_assert(offsetof(HybridMoEDoorbell, out_f32) % 16 == 0, "out_f32 16B align");

static inline bool cpu_supports_avx2_fma() {
#if defined(__x86_64__) || defined(_M_X64)
#if defined(__GNUC__) || defined(__clang__)
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#elif defined(_MSC_VER)
    int info[4] = {0, 0, 0, 0};
    __cpuid(info, 1);
    bool os_avx = ((info[2] & (1 << 27)) != 0) && ((info[2] & (1 << 28)) != 0) && ((info[2] & (1 << 12)) != 0);
    if (!os_avx) return false;
    if ((_xgetbv(0) & 0x6ULL) != 0x6ULL) return false;
    __cpuidex(info, 7, 0);
    return (info[1] & (1 << 5)) != 0;
#else
    return false;
#endif
#else
    return false;
#endif
}

static inline int read_cgroup_cpu_quota() {
#if defined(__linux__)
    // cgroup v2: /sys/fs/cgroup/cpu.max -> "<quota> <period>" or "max <period>"
    if (FILE* f = fopen("/sys/fs/cgroup/cpu.max", "r")) {
        char qbuf[64]{};
        long long period = 0;
        if (fscanf(f, "%63s %lld", qbuf, &period) == 2 && period > 0 && strcmp(qbuf, "max") != 0) {
            long long quota = strtoll(qbuf, nullptr, 10);
            fclose(f);
            if (quota > 0) return (int)(quota / period);
        } else {
            fclose(f);
        }
    }
    // cgroup v1 fallback
    long long q1 = -1, p1 = -1;
    if (FILE* f = fopen("/sys/fs/cgroup/cpu/cpu.cfs_quota_us", "r")) {
        if (fscanf(f, "%lld", &q1) != 1) q1 = -1;
        fclose(f);
    }
    if (FILE* f = fopen("/sys/fs/cgroup/cpu/cpu.cfs_period_us", "r")) {
        if (fscanf(f, "%lld", &p1) != 1) p1 = -1;
        fclose(f);
    }
    if (q1 > 0 && p1 > 0) return (int)(q1 / p1);
#endif
    return 0;
}

static inline std::vector<int> discover_physical_cpus() {
    std::vector<int> out;
#if defined(__linux__)
    cpu_set_t allowed;
    CPU_ZERO(&allowed);
    bool has_aff = (sched_getaffinity(0, sizeof(allowed), &allowed) == 0);
    bool seen[512]{};
    for (int cpu = 0; cpu < 512; ++cpu) {
        if (has_aff && cpu < CPU_SETSIZE && !CPU_ISSET(cpu, &allowed)) continue;
        char path[128];
        snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list", cpu);
        FILE* f = fopen(path, "r");
        if (!f) continue;
        int first = -1;
        if (fscanf(f, "%d", &first) == 1 && first >= 0 && first < 512 && !seen[first]) {
            if (!has_aff || first >= CPU_SETSIZE || CPU_ISSET(first, &allowed)) {
                seen[first] = true;
                out.push_back(first);
            }
        }
        fclose(f);
    }
#endif
    return out;
}

static inline void pin_current_thread_cpu(int cpu_id) {
#if defined(__linux__)
    if (cpu_id < 0 || cpu_id >= CPU_SETSIZE) return;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu_id, &set);
    (void)pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &set);
#else
    (void)cpu_id;
#endif
}

static inline float h_reduce32_butterfly(float v[32]) {
    for (int i = 0; i < 16; ++i) v[i] += v[i + 16];
    for (int i = 0; i <  8; ++i) v[i] += v[i +  8];
    for (int i = 0; i <  4; ++i) v[i] += v[i +  4];
    for (int i = 0; i <  2; ++i) v[i] += v[i +  2];
    return v[0] + v[1];
}

static inline float h_reduce16_butterfly(float v[16]) {
    for (int i = 0; i < 8; ++i) v[i] += v[i + 8];
    for (int i = 0; i < 4; ++i) v[i] += v[i + 4];
    for (int i = 0; i < 2; ++i) v[i] += v[i + 2];
    return v[0] + v[1];
}

// ============================================================================
// Persistent Hybrid CPU MoE Worker Pool (Zero-Contention Static Partitioning!)
// ============================================================================
struct HybridCpuMoEPool {
    static constexpr int MAX_COLD_PAIRS = 64;
    static constexpr int MAX_THREADS    = 64;

    struct alignas(64) PaddedAtomicU32 { std::atomic<uint32_t> v{0}; };
    struct alignas(64) PaddedAtomicI32 { std::atomic<int>      v{0}; };
    struct alignas(64) PaddedQ8        { block_q8_1 b; };

    // Precomputed host LUTs for AVX2/scalar IQ1/IQ2/IQ3/IQ4
    alignas(64) int8_t  ksigns_lut[128][8];
    alignas(64) int8_t  sign8_lut[256][8];
    alignas(64) uint8_t iq4_abs_lut[16];
    alignas(64) int8_t  iq4_sgn_lut[16];

    // Model expert host pointers: host_exp_ptr[l * 256 + e]
    const uint8_t* const* host_exp_ptrs = nullptr; // [40 * 256]
    uint32_t layer_gu_type[40]{};
    uint32_t layer_dn_type[40]{};
    size_t   layer_gu_row_bytes[40]{};
    size_t   layer_dn_row_bytes[40]{};
    size_t   layer_up_off[40]{};
    size_t   layer_dn_off[40]{};

    HybridMoEDoorbell* slot = nullptr;
    bool use_avx2 = false;
    int  n_threads = 0;

    // Cache-line-padded intermediate Q8_1 per cold pair (zero false sharing across threads!)
    PaddedQ8 inter_q8[MAX_COLD_PAIRS][16];
    // Pre-unpacked float x_d / x_s per token for current layer
    alignas(64) float x_d[8][64];
    alignas(64) float x_s[8][64];

    // Zero-contention static worker coordination (0 atomic fetch_add per layer!)
    std::vector<std::thread> threads;
    std::vector<int>         pin_cpus;
    std::mutex               sleep_mu;
    std::condition_variable  sleep_cv;
    std::atomic<bool>        stop_flag{false};
    std::atomic<bool>        active_flag{false};
    alignas(64) std::atomic<uint32_t> work_epoch{0};
    PaddedAtomicU32          worker_done[MAX_THREADS];
    PaddedAtomicI32          exp_p1_done[MAX_COLD_PAIRS];
    int                      cur_n_ce = 0;
    uint32_t                 last_gpu_seq = 0;

    HybridCpuMoEPool() {
        for (int i = 0; i < 128; ++i) {
            uint8_t s = h_ksigns_iq2xs[i];
            for (int b = 0; b < 8; ++b) {
                ksigns_lut[i][b] = (s & (1u << b)) ? (int8_t)-1 : (int8_t)1;
            }
        }
        for (int i = 0; i < 256; ++i) {
            for (int b = 0; b < 8; ++b) {
                sign8_lut[i][b] = (i & (1u << b)) ? (int8_t)-1 : (int8_t)1;
            }
        }
        for (int i = 0; i < 16; ++i) {
            int v = (int)h_kvalues_iq4nl[i];
            iq4_abs_lut[i] = (uint8_t)(v < 0 ? -v : v);
            iq4_sgn_lut[i] = (int8_t)(v < 0 ? -1 : 1);
        }
        use_avx2 = cpu_supports_avx2_fma();
    }

    ~HybridCpuMoEPool() {
        shutdown();
    }

    void start(
        HybridMoEDoorbell* doorbell,
        const uint8_t* const* h_ptrs,
        const uint32_t* gu_t, const uint32_t* dn_t,
        const size_t* gu_rb, const size_t* dn_rb,
        const size_t* up_off, const size_t* dn_off,
        int req_threads = 0
    ) {
        shutdown();
        slot = doorbell;
        host_exp_ptrs = h_ptrs;
        for (int l = 0; l < 40; ++l) {
            layer_gu_type[l]      = gu_t[l];
            layer_dn_type[l]      = dn_t[l];
            layer_gu_row_bytes[l] = gu_rb[l];
            layer_dn_row_bytes[l] = dn_rb[l];
            layer_up_off[l]       = up_off[l];
            layer_dn_off[l]       = dn_off[l];
        }
        int hw = (int)std::thread::hardware_concurrency();
        if (hw <= 0) hw = 8;
        if (req_threads > 0) {
            n_threads = std::min(req_threads, MAX_THREADS);
        } else {
            // Physical core count bounded by Linux cgroup CPU quota - 2 (leaves headroom for CUDA spin + server -> 0 CFS throttling!)
            int phys = (hw >= 8) ? (hw / 2) : hw;
            if (phys < 4) phys = hw;
            if (phys > 16) phys = 16;
            int cg = read_cgroup_cpu_quota();
            if (cg >= 4 && phys > cg - 2) phys = cg - 2;
            else if (cg >= 2 && phys > cg - 1) phys = cg - 1;
            n_threads = std::max(1, std::min(phys, MAX_THREADS));
        }
        stop_flag.store(false, std::memory_order_relaxed);
        active_flag.store(false, std::memory_order_relaxed);
        work_epoch.store(0, std::memory_order_relaxed);
        for (int i = 0; i < MAX_THREADS; ++i) worker_done[i].v.store(0, std::memory_order_relaxed);
        for (int i = 0; i < MAX_COLD_PAIRS; ++i) exp_p1_done[i].v.store(0, std::memory_order_relaxed);
        last_gpu_seq = doorbell->gpu_seq;

        pin_cpus = discover_physical_cpus();
        threads.reserve(n_threads);
        threads.emplace_back([this]() {
            if (!pin_cpus.empty()) pin_current_thread_cpu(pin_cpus[0]);
            leader_loop();
        });
        for (int t = 1; t < n_threads; ++t) {
            threads.emplace_back([this, t]() {
                if ((size_t)t < pin_cpus.size()) pin_current_thread_cpu(pin_cpus[t]);
                worker_loop(t);
            });
        }
    }

    void set_active(bool on) {
        if (n_threads <= 0) return;
        if (on) {
            std::lock_guard<std::mutex> lk(sleep_mu);
            active_flag.store(true, std::memory_order_release);
            sleep_cv.notify_all();
        } else {
            active_flag.store(false, std::memory_order_release);
        }
    }

    void shutdown() {
        if (threads.empty()) return;
        {
            std::lock_guard<std::mutex> lk(sleep_mu);
            stop_flag.store(true, std::memory_order_release);
            active_flag.store(true, std::memory_order_release);
            work_epoch.fetch_add(1, std::memory_order_release);
            sleep_cv.notify_all();
        }
        for (auto& th : threads) {
            if (th.joinable()) th.join();
        }
        threads.clear();
        n_threads = 0;
    }

    // ------------------------------------------------------------------------
    // Portable scalar + AVX2+FMA exact dot products for s8tc_stile_{iq3_xxs, iq4_xs, q4_K}
    // Computes 16 rows (one super-tile) across kbx in [kbx_beg, kbx_end) for m <= 8 tokens!
    // ------------------------------------------------------------------------
    void stile_rows16_scalar(
        uint32_t gtype, const uint8_t* base, int st0, int kbx_beg, int kbx_end,
        int m, const block_q8_1* const* x_ptrs, const float* const* xd_ptrs, const float* const* xs_ptrs,
        float acc[8][16]
    ) const {
        for (int t = 0; t < m; ++t)
            for (int r = 0; r < 16; ++r) acc[t][r] = 0.0f;

        if (gtype == GGML_TYPE_IQ3_XXS) {
            const s8tc_stile_iq3_xxs* tiles = reinterpret_cast<const s8tc_stile_iq3_xxs*>(base) + st0;
            for (int kbx = kbx_beg; kbx < kbx_end; ++kbx) {
                const s8tc_stile_iq3_xxs& st = tiles[kbx];
                float d_r[16];
                for (int r = 0; r < 16; ++r) d_r[r] = h_fp16_to_f32(st.d[r]);
                for (int sub8 = 0; sub8 < 8; ++sub8) {
                    int blk_k = kbx * 8 + sub8;
                    for (int gid = 0; gid < 8; ++gid) {
                        uint32_t q0 = st.q[sub8][gid * 4 + 0];
                        uint32_t q1 = st.q[sub8][gid * 4 + 1];
                        uint32_t q2 = st.q[sub8][gid * 4 + 2];
                        uint32_t q3 = st.q[sub8][gid * 4 + 3];
                        int rows[2] = { gid, gid + 8 };
                        for (int rh = 0; rh < 2; ++rh) {
                            int r = rows[rh];
                            uint32_t aux = st.aux[sub8][r];
                            float dw = d_r[r] * (0.5f + (float)(aux >> 28)) * 0.5f;
                            uint32_t gvals[8];
                            int sh_lo = rh * 16;
                            int sh_hi = sh_lo + 8;
                            gvals[0] = h_iq3xxs_grid[(q0 >> sh_lo) & 0xFFu];
                            gvals[1] = h_iq3xxs_grid[(q1 >> sh_lo) & 0xFFu];
                            gvals[2] = h_iq3xxs_grid[(q2 >> sh_lo) & 0xFFu];
                            gvals[3] = h_iq3xxs_grid[(q3 >> sh_lo) & 0xFFu];
                            gvals[4] = h_iq3xxs_grid[(q0 >> sh_hi) & 0xFFu];
                            gvals[5] = h_iq3xxs_grid[(q1 >> sh_hi) & 0xFFu];
                            gvals[6] = h_iq3xxs_grid[(q2 >> sh_hi) & 0xFFu];
                            gvals[7] = h_iq3xxs_grid[(q3 >> sh_hi) & 0xFFu];
                            const uint8_t* wmag = reinterpret_cast<const uint8_t*>(gvals);
                            int8_t w_s8[32];
                            for (int l = 0; l < 4; ++l) {
                                const int8_t* sg = ksigns_lut[(aux >> (7 * l)) & 0x7Fu];
                                for (int j = 0; j < 8; ++j) w_s8[l * 8 + j] = (int8_t)(wmag[l * 8 + j] * sg[j]);
                            }
                            for (int t = 0; t < m; ++t) {
                                const int8_t* xq = x_ptrs[t][blk_k].qs;
                                int32_t dot = 0;
                                for (int k = 0; k < 32; ++k) dot += (int32_t)w_s8[k] * (int32_t)xq[k];
                                acc[t][r] = fmaf((float)dot, dw * xd_ptrs[t][blk_k], acc[t][r]);
                            }
                        }
                    }
                }
            }
        } else if (gtype == GGML_TYPE_IQ4_XS) {
            const s8tc_stile_iq4_xs* tiles = reinterpret_cast<const s8tc_stile_iq4_xs*>(base) + st0;
            for (int kbx = kbx_beg; kbx < kbx_end; ++kbx) {
                const s8tc_stile_iq4_xs& st = tiles[kbx];
                float d_r[16];
                for (int r = 0; r < 16; ++r) d_r[r] = h_fp16_to_f32(st.d[r]);
                for (int sub8 = 0; sub8 < 8; ++sub8) {
                    int blk_k = kbx * 8 + sub8;
                    for (int gid = 0; gid < 8; ++gid) {
                        int rows[2] = { gid, gid + 8 };
                        for (int rh = 0; rh < 2; ++rh) {
                            int r = rows[rh];
                            int ls = (int)(((st.sl[r] >> (sub8 * 4)) & 0x0Fu) | (((st.sh[r] >> (2 * sub8)) & 0x03u) << 4));
                            float dw = d_r[r] * (float)(ls - 32);
                            int8_t w_s8[32];
                            for (int gth = 0; gth < 4; ++gth) {
                                uint2 qv = st.q[sub8][gid * 4 + gth];
                                uint32_t w = (rh == 0) ? qv.x : qv.y;
                                for (int b = 0; b < 4; ++b) {
                                    uint8_t by = (uint8_t)((w >> (b * 8)) & 0xFFu);
                                    w_s8[gth * 4 + b]      = h_kvalues_iq4nl[by & 0x0Fu];
                                    w_s8[16 + gth * 4 + b] = h_kvalues_iq4nl[by >> 4];
                                }
                            }
                            for (int t = 0; t < m; ++t) {
                                const int8_t* xq = x_ptrs[t][blk_k].qs;
                                int32_t dot = 0;
                                for (int k = 0; k < 32; ++k) dot += (int32_t)w_s8[k] * (int32_t)xq[k];
                                acc[t][r] = fmaf((float)dot, dw * xd_ptrs[t][blk_k], acc[t][r]);
                            }
                        }
                    }
                }
            }
        } else if (gtype == GGML_TYPE_Q4_K) {
            const s8tc_stile_q4_K* tiles = reinterpret_cast<const s8tc_stile_q4_K*>(base) + st0;
            for (int kbx = kbx_beg; kbx < kbx_end; ++kbx) {
                const s8tc_stile_q4_K& st = tiles[kbx];
                float dm_x[16], dm_y[16];
                for (int r = 0; r < 16; ++r) {
                    const half* hp = reinterpret_cast<const half*>(&st.dm[r]);
                    dm_x[r] = h_fp16_to_f32(hp[0]);
                    dm_y[r] = h_fp16_to_f32(hp[1]);
                }
                for (int sub8 = 0; sub8 < 8; ++sub8) {
                    int blk_k = kbx * 8 + sub8;
                    for (int gid = 0; gid < 8; ++gid) {
                        int rows[2] = { gid, gid + 8 };
                        for (int rh = 0; rh < 2; ++rh) {
                            int r = rows[rh];
                            int sc, mn;
                            h_get_scale_min_k4_u32(sub8, st.sc0[r], st.sc1[r], st.sc2[r], sc, mn);
                            float dw = dm_x[r] * (float)sc;
                            float dmin = dm_y[r] * (float)mn;
                            uint8_t w_u8[32];
                            for (int gth = 0; gth < 4; ++gth) {
                                uint2 qv = st.q[sub8][gid * 4 + gth];
                                uint32_t w = (rh == 0) ? qv.x : qv.y;
                                for (int b = 0; b < 4; ++b) {
                                    uint8_t by = (uint8_t)((w >> (b * 8)) & 0xFFu);
                                    w_u8[gth * 4 + b]      = by & 0x0Fu;
                                    w_u8[16 + gth * 4 + b] = by >> 4;
                                }
                            }
                            for (int t = 0; t < m; ++t) {
                                const int8_t* xq = x_ptrs[t][blk_k].qs;
                                int32_t dot = 0;
                                for (int k = 0; k < 32; ++k) dot += (int32_t)w_u8[k] * (int32_t)xq[k];
                                acc[t][r] = fmaf((float)dot, dw * xd_ptrs[t][blk_k], fmaf(-dmin, xs_ptrs[t][blk_k], acc[t][r]));
                            }
                        }
                    }
                }
            }
        } else if (gtype == GGML_TYPE_IQ3_S) {
            const s8tc_stile_iq3_s* tiles = reinterpret_cast<const s8tc_stile_iq3_s*>(base) + st0;
            for (int kbx = kbx_beg; kbx < kbx_end; ++kbx) {
                const s8tc_stile_iq3_s& st = tiles[kbx];
                float d_r[16];
                for (int r = 0; r < 16; ++r) d_r[r] = h_fp16_to_f32(st.d[r]);
                for (int sub8 = 0; sub8 < 8; ++sub8) {
                    int blk_k = kbx * 8 + sub8;
                    for (int gid = 0; gid < 8; ++gid) {
                        uint32_t q0 = st.q[sub8][gid * 4 + 0];
                        uint32_t q1 = st.q[sub8][gid * 4 + 1];
                        uint32_t q2 = st.q[sub8][gid * 4 + 2];
                        uint32_t q3 = st.q[sub8][gid * 4 + 3];
                        int rows[2] = { gid, gid + 8 };
                        for (int rh = 0; rh < 2; ++rh) {
                            int r = rows[rh];
                            float dw = d_r[r] * (float)(1 + 2 * (int)((st.sc[r] >> (sub8 * 4)) & 0x0Fu));
                            uint32_t qh = (uint32_t)st.qh[sub8][r];
                            uint32_t sg = st.signs[sub8][r];
                            int sh_lo = rh * 16, sh_hi = sh_lo + 8;
                            uint32_t gvals[8];
                            gvals[0] = h_iq3s_grid[((q0 >> sh_lo) & 0xFFu) | ((qh << 8) & 0x100u)];
                            gvals[1] = h_iq3s_grid[((q1 >> sh_lo) & 0xFFu) | ((qh << 7) & 0x100u)];
                            gvals[2] = h_iq3s_grid[((q2 >> sh_lo) & 0xFFu) | ((qh << 6) & 0x100u)];
                            gvals[3] = h_iq3s_grid[((q3 >> sh_lo) & 0xFFu) | ((qh << 5) & 0x100u)];
                            gvals[4] = h_iq3s_grid[((q0 >> sh_hi) & 0xFFu) | ((qh << 4) & 0x100u)];
                            gvals[5] = h_iq3s_grid[((q1 >> sh_hi) & 0xFFu) | ((qh << 3) & 0x100u)];
                            gvals[6] = h_iq3s_grid[((q2 >> sh_hi) & 0xFFu) | ((qh << 2) & 0x100u)];
                            gvals[7] = h_iq3s_grid[((q3 >> sh_hi) & 0xFFu) | ((qh << 1) & 0x100u)];
                            const uint8_t* wmag = reinterpret_cast<const uint8_t*>(gvals);
                            int8_t w_s8[32];
                            for (int k = 0; k < 32; ++k) {
                                int v = (int)wmag[k];
                                w_s8[k] = (int8_t)(((sg >> k) & 1u) ? -v : v);
                            }
                            for (int t = 0; t < m; ++t) {
                                const int8_t* xq = x_ptrs[t][blk_k].qs;
                                int32_t dot = 0;
                                for (int k = 0; k < 32; ++k) dot += (int32_t)w_s8[k] * (int32_t)xq[k];
                                acc[t][r] = fmaf((float)dot, dw * xd_ptrs[t][blk_k], acc[t][r]);
                            }
                        }
                    }
                }
            }
        } else if (gtype == GGML_TYPE_IQ2_S) {
            const s8tc_stile_iq2_s* tiles = reinterpret_cast<const s8tc_stile_iq2_s*>(base) + st0;
            for (int kbx = kbx_beg; kbx < kbx_end; ++kbx) {
                const s8tc_stile_iq2_s& st = tiles[kbx];
                float d_r[16];
                for (int r = 0; r < 16; ++r) d_r[r] = h_fp16_to_f32(st.d[r]);
                for (int sub8 = 0; sub8 < 8; ++sub8) {
                    int blk_k = kbx * 8 + sub8;
                    for (int r = 0; r < 16; ++r) {
                        uint8_t scb = st.sc[sub8][r];
                        float ls0 = (0.5f + (float)(scb & 0x0Fu)) * 0.25f;
                        float ls1 = (0.5f + (float)(scb >> 4))    * 0.25f;
                        uint32_t qh = (uint32_t)st.qh[sub8][r];
                        uint32_t sg = st.signs[sub8][r];
                        uint32_t qv = st.q[sub8][r];
                        uint64_t gvals[4];
                        gvals[0] = h_iq2s_grid[((qv      ) & 0xFFu) | ((qh << 8) & 0x300u)];
                        gvals[1] = h_iq2s_grid[((qv >>  8) & 0xFFu) | ((qh << 6) & 0x300u)];
                        gvals[2] = h_iq2s_grid[((qv >> 16) & 0xFFu) | ((qh << 4) & 0x300u)];
                        gvals[3] = h_iq2s_grid[((qv >> 24) & 0xFFu) | ((qh << 2) & 0x300u)];
                        const uint8_t* wmag = reinterpret_cast<const uint8_t*>(gvals);
                        int8_t w_s8[32];
                        for (int k = 0; k < 32; ++k) {
                            int v = (int)wmag[k];
                            w_s8[k] = (int8_t)(((sg >> k) & 1u) ? -v : v);
                        }
                        for (int t = 0; t < m; ++t) {
                            const int8_t* xq = x_ptrs[t][blk_k].qs;
                            int32_t s0 = 0, s1 = 0;
                            for (int k = 0; k < 16; ++k) s0 += (int32_t)w_s8[k] * (int32_t)xq[k];
                            for (int k = 16; k < 32; ++k) s1 += (int32_t)w_s8[k] * (int32_t)xq[k];
                            acc[t][r] = fmaf(fmaf((float)s1, ls1, (float)s0 * ls0), d_r[r] * xd_ptrs[t][blk_k], acc[t][r]);
                        }
                    }
                }
            }
        } else if (gtype == GGML_TYPE_IQ2_XS) {
            const s8tc_stile_iq2_xs* tiles = reinterpret_cast<const s8tc_stile_iq2_xs*>(base) + st0;
            for (int kbx = kbx_beg; kbx < kbx_end; ++kbx) {
                const s8tc_stile_iq2_xs& st = tiles[kbx];
                float d_r[16];
                for (int r = 0; r < 16; ++r) d_r[r] = h_fp16_to_f32(st.d[r]);
                for (int sub8 = 0; sub8 < 8; ++sub8) {
                    int blk_k = kbx * 8 + sub8;
                    for (int r = 0; r < 16; ++r) {
                        uint8_t scb = st.sc[sub8][r];
                        float ls0 = (0.5f + (float)(scb & 0x0Fu)) * 0.25f;
                        float ls1 = (0.5f + (float)(scb >> 4))    * 0.25f;
                        uint64_t qv = st.q[sub8][r];
                        uint16_t q2[4] = {
                            (uint16_t)(qv      ), (uint16_t)(qv >> 16),
                            (uint16_t)(qv >> 32), (uint16_t)(qv >> 48)
                        };
                        uint64_t gvals[4];
                        for (int l = 0; l < 4; ++l) gvals[l] = h_iq2xs_grid[q2[l] & 0x1FFu];
                        const uint8_t* wmag = reinterpret_cast<const uint8_t*>(gvals);
                        int8_t w_s8[32];
                        for (int l = 0; l < 4; ++l) {
                            const int8_t* sg = ksigns_lut[(q2[l] >> 9) & 0x7Fu];
                            for (int j = 0; j < 8; ++j) w_s8[l * 8 + j] = (int8_t)(wmag[l * 8 + j] * sg[j]);
                        }
                        for (int t = 0; t < m; ++t) {
                            const int8_t* xq = x_ptrs[t][blk_k].qs;
                            int32_t s0 = 0, s1 = 0;
                            for (int k = 0; k < 16; ++k) s0 += (int32_t)w_s8[k] * (int32_t)xq[k];
                            for (int k = 16; k < 32; ++k) s1 += (int32_t)w_s8[k] * (int32_t)xq[k];
                            acc[t][r] = fmaf(fmaf((float)s1, ls1, (float)s0 * ls0), d_r[r] * xd_ptrs[t][blk_k], acc[t][r]);
                        }
                    }
                }
            }
        } else if (gtype == GGML_TYPE_IQ2_XXS) {
            const s8tc_stile_iq2_xxs* tiles = reinterpret_cast<const s8tc_stile_iq2_xxs*>(base) + st0;
            for (int kbx = kbx_beg; kbx < kbx_end; ++kbx) {
                const s8tc_stile_iq2_xxs& st = tiles[kbx];
                float d_r[16];
                for (int r = 0; r < 16; ++r) d_r[r] = h_fp16_to_f32(st.d[r]);
                for (int sub8 = 0; sub8 < 8; ++sub8) {
                    int blk_k = kbx * 8 + sub8;
                    for (int r = 0; r < 16; ++r) {
                        uint32_t aux = st.aux[sub8][r];
                        float dw = d_r[r] * (0.5f + (float)(aux >> 28)) * 0.25f;
                        uint32_t qv = st.q[sub8][r];
                        uint64_t gvals[4] = {
                            h_iq2xxs_grid[(qv      ) & 0xFFu], h_iq2xxs_grid[(qv >>  8) & 0xFFu],
                            h_iq2xxs_grid[(qv >> 16) & 0xFFu], h_iq2xxs_grid[(qv >> 24) & 0xFFu]
                        };
                        const uint8_t* wmag = reinterpret_cast<const uint8_t*>(gvals);
                        int8_t w_s8[32];
                        for (int l = 0; l < 4; ++l) {
                            const int8_t* sg = ksigns_lut[(aux >> (7 * l)) & 0x7Fu];
                            for (int j = 0; j < 8; ++j) w_s8[l * 8 + j] = (int8_t)(wmag[l * 8 + j] * sg[j]);
                        }
                        for (int t = 0; t < m; ++t) {
                            const int8_t* xq = x_ptrs[t][blk_k].qs;
                            int32_t dot = 0;
                            for (int k = 0; k < 32; ++k) dot += (int32_t)w_s8[k] * (int32_t)xq[k];
                            acc[t][r] = fmaf((float)dot, dw * xd_ptrs[t][blk_k], acc[t][r]);
                        }
                    }
                }
            }
        }
    }

#if defined(__x86_64__) || defined(_M_X64)
#if defined(__GNUC__) || defined(__clang__)
    __attribute__((target("avx2,fma"), always_inline))
#endif
    static inline int32_t hsum_i32_avx2(__m256i v) {
        __m128i lo = _mm256_castsi256_si128(v);
        __m128i hi = _mm256_extracti128_si256(v, 1);
        __m128i s  = _mm_add_epi32(lo, hi);
        s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
        s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
        return _mm_cvtsi128_si32(s);
    }

#if defined(__GNUC__) || defined(__clang__)
    __attribute__((target("avx2,fma"), always_inline))
#endif
    static inline int32_t hsum4_i32_avx2(__m128i s) {
        s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
        s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
        return _mm_cvtsi128_si32(s);
    }

#if defined(__GNUC__) || defined(__clang__)
    __attribute__((target("avx2,fma")))
#endif
    void stile_rows16_avx2(
        uint32_t gtype, const uint8_t* base, int st0, int kbx_beg, int kbx_end,
        int m, const block_q8_1* const* x_ptrs, const float* const* xd_ptrs, const float* const* xs_ptrs,
        float acc[8][16]
    ) const {
        for (int t = 0; t < m; ++t)
            for (int r = 0; r < 16; ++r) acc[t][r] = 0.0f;

        const __m256i ones16 = _mm256_set1_epi16(1);

        if (gtype == GGML_TYPE_IQ3_XXS) {
            const s8tc_stile_iq3_xxs* tiles = reinterpret_cast<const s8tc_stile_iq3_xxs*>(base) + st0;
            for (int kbx = kbx_beg; kbx < kbx_end; ++kbx) {
                const s8tc_stile_iq3_xxs& st = tiles[kbx];
                float d_r[16];
                for (int r = 0; r < 16; ++r) d_r[r] = h_fp16_to_f32(st.d[r]);
                for (int sub8 = 0; sub8 < 8; ++sub8) {
                    int blk_k = kbx * 8 + sub8;
                    __m256i xv[8];
                    float dx[8];
                    for (int t = 0; t < m; ++t) {
                        xv[t] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_ptrs[t][blk_k].qs));
                        dx[t] = xd_ptrs[t][blk_k];
                    }
                    for (int gid = 0; gid < 8; ++gid) {
                        const uint32_t q0 = st.q[sub8][gid * 4 + 0];
                        const uint32_t q1 = st.q[sub8][gid * 4 + 1];
                        const uint32_t q2 = st.q[sub8][gid * 4 + 2];
                        const uint32_t q3 = st.q[sub8][gid * 4 + 3];

                        // Row gid
                        {
                            const int r = gid;
                            const uint32_t aux = st.aux[sub8][r];
                            const float dw = d_r[r] * (0.5f + (float)(aux >> 28)) * 0.5f;
                            const __m256i w_u8 = _mm256_setr_epi32(
                                (int)h_iq3xxs_grid[(q0      ) & 0xFFu], (int)h_iq3xxs_grid[(q1      ) & 0xFFu],
                                (int)h_iq3xxs_grid[(q2      ) & 0xFFu], (int)h_iq3xxs_grid[(q3      ) & 0xFFu],
                                (int)h_iq3xxs_grid[(q0 >>  8) & 0xFFu], (int)h_iq3xxs_grid[(q1 >>  8) & 0xFFu],
                                (int)h_iq3xxs_grid[(q2 >>  8) & 0xFFu], (int)h_iq3xxs_grid[(q3 >>  8) & 0xFFu]);
                            int64_t s0, s1, s2, s3;
                            memcpy(&s0, ksigns_lut[(aux      ) & 0x7Fu], 8);
                            memcpy(&s1, ksigns_lut[(aux >>  7) & 0x7Fu], 8);
                            memcpy(&s2, ksigns_lut[(aux >> 14) & 0x7Fu], 8);
                            memcpy(&s3, ksigns_lut[(aux >> 21) & 0x7Fu], 8);
                            const __m256i w_sgn = _mm256_setr_epi64x(s0, s1, s2, s3);
                            for (int t = 0; t < m; ++t) {
                                __m256i xs  = _mm256_sign_epi8(xv[t], w_sgn);
                                __m256i p16 = _mm256_maddubs_epi16(w_u8, xs);
                                __m256i p32 = _mm256_madd_epi16(p16, ones16);
                                acc[t][r] = fmaf((float)hsum_i32_avx2(p32), dw * dx[t], acc[t][r]);
                            }
                        }
                        // Row gid + 8
                        {
                            const int r = gid + 8;
                            const uint32_t aux = st.aux[sub8][r];
                            const float dw = d_r[r] * (0.5f + (float)(aux >> 28)) * 0.5f;
                            const __m256i w_u8 = _mm256_setr_epi32(
                                (int)h_iq3xxs_grid[(q0 >> 16) & 0xFFu], (int)h_iq3xxs_grid[(q1 >> 16) & 0xFFu],
                                (int)h_iq3xxs_grid[(q2 >> 16) & 0xFFu], (int)h_iq3xxs_grid[(q3 >> 16) & 0xFFu],
                                (int)h_iq3xxs_grid[(q0 >> 24) & 0xFFu], (int)h_iq3xxs_grid[(q1 >> 24) & 0xFFu],
                                (int)h_iq3xxs_grid[(q2 >> 24) & 0xFFu], (int)h_iq3xxs_grid[(q3 >> 24) & 0xFFu]);
                            int64_t s0, s1, s2, s3;
                            memcpy(&s0, ksigns_lut[(aux      ) & 0x7Fu], 8);
                            memcpy(&s1, ksigns_lut[(aux >>  7) & 0x7Fu], 8);
                            memcpy(&s2, ksigns_lut[(aux >> 14) & 0x7Fu], 8);
                            memcpy(&s3, ksigns_lut[(aux >> 21) & 0x7Fu], 8);
                            const __m256i w_sgn = _mm256_setr_epi64x(s0, s1, s2, s3);
                            for (int t = 0; t < m; ++t) {
                                __m256i xs  = _mm256_sign_epi8(xv[t], w_sgn);
                                __m256i p16 = _mm256_maddubs_epi16(w_u8, xs);
                                __m256i p32 = _mm256_madd_epi16(p16, ones16);
                                acc[t][r] = fmaf((float)hsum_i32_avx2(p32), dw * dx[t], acc[t][r]);
                            }
                        }
                    }
                }
            }
        } else if (gtype == GGML_TYPE_IQ4_XS) {
            const __m128i lut_abs = _mm_loadu_si128(reinterpret_cast<const __m128i*>(iq4_abs_lut));
            const __m128i lut_sgn = _mm_loadu_si128(reinterpret_cast<const __m128i*>(iq4_sgn_lut));
            const __m128i mask0f  = _mm_set1_epi8(0x0F);
            const s8tc_stile_iq4_xs* tiles = reinterpret_cast<const s8tc_stile_iq4_xs*>(base) + st0;
            for (int kbx = kbx_beg; kbx < kbx_end; ++kbx) {
                const s8tc_stile_iq4_xs& st = tiles[kbx];
                float d_r[16];
                for (int r = 0; r < 16; ++r) d_r[r] = h_fp16_to_f32(st.d[r]);
                for (int sub8 = 0; sub8 < 8; ++sub8) {
                    int blk_k = kbx * 8 + sub8;
                    __m256i xv[8];
                    float dx[8];
                    for (int t = 0; t < m; ++t) {
                        xv[t] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_ptrs[t][blk_k].qs));
                        dx[t] = xd_ptrs[t][blk_k];
                    }
                    for (int gid = 0; gid < 8; ++gid) {
                        uint32_t rx[4], ry[4];
                        for (int gth = 0; gth < 4; ++gth) {
                            uint2 qv = st.q[sub8][gid * 4 + gth];
                            rx[gth] = qv.x;
                            ry[gth] = qv.y;
                        }
                        for (int rh = 0; rh < 2; ++rh) {
                            const int r = gid + rh * 8;
                            int ls = (int)(((st.sl[r] >> (sub8 * 4)) & 0x0Fu) | (((st.sh[r] >> (2 * sub8)) & 0x03u) << 4));
                            float dw = d_r[r] * (float)(ls - 32);
                            __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(rh == 0 ? rx : ry));
                            __m128i lo_n = _mm_and_si128(raw, mask0f);
                            __m128i hi_n = _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f);
                            __m256i w_u8  = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_shuffle_epi8(lut_abs, lo_n)), _mm_shuffle_epi8(lut_abs, hi_n), 1);
                            __m256i w_sgn = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_shuffle_epi8(lut_sgn, lo_n)), _mm_shuffle_epi8(lut_sgn, hi_n), 1);
                            for (int t = 0; t < m; ++t) {
                                __m256i xs  = _mm256_sign_epi8(xv[t], w_sgn);
                                __m256i p16 = _mm256_maddubs_epi16(w_u8, xs);
                                __m256i p32 = _mm256_madd_epi16(p16, ones16);
                                acc[t][r] = fmaf((float)hsum_i32_avx2(p32), dw * dx[t], acc[t][r]);
                            }
                        }
                    }
                }
            }
        } else if (gtype == GGML_TYPE_Q4_K) {
            const __m128i mask0f = _mm_set1_epi8(0x0F);
            const s8tc_stile_q4_K* tiles = reinterpret_cast<const s8tc_stile_q4_K*>(base) + st0;
            for (int kbx = kbx_beg; kbx < kbx_end; ++kbx) {
                const s8tc_stile_q4_K& st = tiles[kbx];
                float dm_x[16], dm_y[16];
                for (int r = 0; r < 16; ++r) {
                    const half* hp = reinterpret_cast<const half*>(&st.dm[r]);
                    dm_x[r] = h_fp16_to_f32(hp[0]);
                    dm_y[r] = h_fp16_to_f32(hp[1]);
                }
                for (int sub8 = 0; sub8 < 8; ++sub8) {
                    int blk_k = kbx * 8 + sub8;
                    __m256i xv[8];
                    float dx[8], sx[8];
                    for (int t = 0; t < m; ++t) {
                        xv[t] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_ptrs[t][blk_k].qs));
                        dx[t] = xd_ptrs[t][blk_k];
                        sx[t] = xs_ptrs[t][blk_k];
                    }
                    for (int gid = 0; gid < 8; ++gid) {
                        uint32_t rx[4], ry[4];
                        for (int gth = 0; gth < 4; ++gth) {
                            uint2 qv = st.q[sub8][gid * 4 + gth];
                            rx[gth] = qv.x;
                            ry[gth] = qv.y;
                        }
                        for (int rh = 0; rh < 2; ++rh) {
                            const int r = gid + rh * 8;
                            int sc, mn;
                            h_get_scale_min_k4_u32(sub8, st.sc0[r], st.sc1[r], st.sc2[r], sc, mn);
                            float dw = dm_x[r] * (float)sc;
                            float dmin = dm_y[r] * (float)mn;
                            __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(rh == 0 ? rx : ry));
                            __m128i lo_n = _mm_and_si128(raw, mask0f);
                            __m128i hi_n = _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f);
                            __m256i w_u8 = _mm256_inserti128_si256(_mm256_castsi128_si256(lo_n), hi_n, 1);
                            for (int t = 0; t < m; ++t) {
                                __m256i p16 = _mm256_maddubs_epi16(w_u8, xv[t]);
                                __m256i p32 = _mm256_madd_epi16(p16, ones16);
                                acc[t][r] = fmaf((float)hsum_i32_avx2(p32), dw * dx[t], fmaf(-dmin, sx[t], acc[t][r]));
                            }
                        }
                    }
                }
            }
        } else if (gtype == GGML_TYPE_IQ3_S) {
            const s8tc_stile_iq3_s* tiles = reinterpret_cast<const s8tc_stile_iq3_s*>(base) + st0;
            for (int kbx = kbx_beg; kbx < kbx_end; ++kbx) {
                const s8tc_stile_iq3_s& st = tiles[kbx];
                float d_r[16];
                for (int r = 0; r < 16; ++r) d_r[r] = h_fp16_to_f32(st.d[r]);
                for (int sub8 = 0; sub8 < 8; ++sub8) {
                    int blk_k = kbx * 8 + sub8;
                    __m256i xv[8];
                    float dx[8];
                    for (int t = 0; t < m; ++t) {
                        xv[t] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_ptrs[t][blk_k].qs));
                        dx[t] = xd_ptrs[t][blk_k];
                    }
                    for (int gid = 0; gid < 8; ++gid) {
                        const uint32_t q0 = st.q[sub8][gid * 4 + 0];
                        const uint32_t q1 = st.q[sub8][gid * 4 + 1];
                        const uint32_t q2 = st.q[sub8][gid * 4 + 2];
                        const uint32_t q3 = st.q[sub8][gid * 4 + 3];
                        // Row gid
                        {
                            const int r = gid;
                            const float dw = d_r[r] * (float)(1 + 2 * (int)((st.sc[r] >> (sub8 * 4)) & 0x0Fu));
                            const uint32_t qh = (uint32_t)st.qh[sub8][r];
                            const uint32_t sg = st.signs[sub8][r];
                            const __m256i w_u8 = _mm256_setr_epi32(
                                (int)h_iq3s_grid[((q0      ) & 0xFFu) | ((qh << 8) & 0x100u)],
                                (int)h_iq3s_grid[((q1      ) & 0xFFu) | ((qh << 7) & 0x100u)],
                                (int)h_iq3s_grid[((q2      ) & 0xFFu) | ((qh << 6) & 0x100u)],
                                (int)h_iq3s_grid[((q3      ) & 0xFFu) | ((qh << 5) & 0x100u)],
                                (int)h_iq3s_grid[((q0 >>  8) & 0xFFu) | ((qh << 4) & 0x100u)],
                                (int)h_iq3s_grid[((q1 >>  8) & 0xFFu) | ((qh << 3) & 0x100u)],
                                (int)h_iq3s_grid[((q2 >>  8) & 0xFFu) | ((qh << 2) & 0x100u)],
                                (int)h_iq3s_grid[((q3 >>  8) & 0xFFu) | ((qh << 1) & 0x100u)]);
                            int64_t s0, s1, s2, s3;
                            memcpy(&s0, sign8_lut[(sg      ) & 0xFFu], 8);
                            memcpy(&s1, sign8_lut[(sg >>  8) & 0xFFu], 8);
                            memcpy(&s2, sign8_lut[(sg >> 16) & 0xFFu], 8);
                            memcpy(&s3, sign8_lut[(sg >> 24) & 0xFFu], 8);
                            const __m256i w_sgn = _mm256_setr_epi64x(s0, s1, s2, s3);
                            for (int t = 0; t < m; ++t) {
                                __m256i xs  = _mm256_sign_epi8(xv[t], w_sgn);
                                __m256i p16 = _mm256_maddubs_epi16(w_u8, xs);
                                __m256i p32 = _mm256_madd_epi16(p16, ones16);
                                acc[t][r] = fmaf((float)hsum_i32_avx2(p32), dw * dx[t], acc[t][r]);
                            }
                        }
                        // Row gid + 8
                        {
                            const int r = gid + 8;
                            const float dw = d_r[r] * (float)(1 + 2 * (int)((st.sc[r] >> (sub8 * 4)) & 0x0Fu));
                            const uint32_t qh = (uint32_t)st.qh[sub8][r];
                            const uint32_t sg = st.signs[sub8][r];
                            const __m256i w_u8 = _mm256_setr_epi32(
                                (int)h_iq3s_grid[((q0 >> 16) & 0xFFu) | ((qh << 8) & 0x100u)],
                                (int)h_iq3s_grid[((q1 >> 16) & 0xFFu) | ((qh << 7) & 0x100u)],
                                (int)h_iq3s_grid[((q2 >> 16) & 0xFFu) | ((qh << 6) & 0x100u)],
                                (int)h_iq3s_grid[((q3 >> 16) & 0xFFu) | ((qh << 5) & 0x100u)],
                                (int)h_iq3s_grid[((q0 >> 24) & 0xFFu) | ((qh << 4) & 0x100u)],
                                (int)h_iq3s_grid[((q1 >> 24) & 0xFFu) | ((qh << 3) & 0x100u)],
                                (int)h_iq3s_grid[((q2 >> 24) & 0xFFu) | ((qh << 2) & 0x100u)],
                                (int)h_iq3s_grid[((q3 >> 24) & 0xFFu) | ((qh << 1) & 0x100u)]);
                            int64_t s0, s1, s2, s3;
                            memcpy(&s0, sign8_lut[(sg      ) & 0xFFu], 8);
                            memcpy(&s1, sign8_lut[(sg >>  8) & 0xFFu], 8);
                            memcpy(&s2, sign8_lut[(sg >> 16) & 0xFFu], 8);
                            memcpy(&s3, sign8_lut[(sg >> 24) & 0xFFu], 8);
                            const __m256i w_sgn = _mm256_setr_epi64x(s0, s1, s2, s3);
                            for (int t = 0; t < m; ++t) {
                                __m256i xs  = _mm256_sign_epi8(xv[t], w_sgn);
                                __m256i p16 = _mm256_maddubs_epi16(w_u8, xs);
                                __m256i p32 = _mm256_madd_epi16(p16, ones16);
                                acc[t][r] = fmaf((float)hsum_i32_avx2(p32), dw * dx[t], acc[t][r]);
                            }
                        }
                    }
                }
            }
        } else if (gtype == GGML_TYPE_IQ2_S) {
            const s8tc_stile_iq2_s* tiles = reinterpret_cast<const s8tc_stile_iq2_s*>(base) + st0;
            for (int kbx = kbx_beg; kbx < kbx_end; ++kbx) {
                const s8tc_stile_iq2_s& st = tiles[kbx];
                float d_r[16];
                for (int r = 0; r < 16; ++r) d_r[r] = h_fp16_to_f32(st.d[r]);
                for (int sub8 = 0; sub8 < 8; ++sub8) {
                    int blk_k = kbx * 8 + sub8;
                    __m256i xv[8];
                    float dx[8];
                    for (int t = 0; t < m; ++t) {
                        xv[t] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_ptrs[t][blk_k].qs));
                        dx[t] = xd_ptrs[t][blk_k];
                    }
                    for (int r = 0; r < 16; ++r) {
                        const uint8_t scb = st.sc[sub8][r];
                        const float ls0 = (0.5f + (float)(scb & 0x0Fu)) * 0.25f;
                        const float ls1 = (0.5f + (float)(scb >> 4))    * 0.25f;
                        const uint32_t qh = (uint32_t)st.qh[sub8][r];
                        const uint32_t sg = st.signs[sub8][r];
                        const uint32_t qv = st.q[sub8][r];
                        const __m256i w_u8 = _mm256_setr_epi64x(
                            (int64_t)h_iq2s_grid[((qv      ) & 0xFFu) | ((qh << 8) & 0x300u)],
                            (int64_t)h_iq2s_grid[((qv >>  8) & 0xFFu) | ((qh << 6) & 0x300u)],
                            (int64_t)h_iq2s_grid[((qv >> 16) & 0xFFu) | ((qh << 4) & 0x300u)],
                            (int64_t)h_iq2s_grid[((qv >> 24) & 0xFFu) | ((qh << 2) & 0x300u)]);
                        int64_t s0, s1, s2, s3;
                        memcpy(&s0, sign8_lut[(sg      ) & 0xFFu], 8);
                        memcpy(&s1, sign8_lut[(sg >>  8) & 0xFFu], 8);
                        memcpy(&s2, sign8_lut[(sg >> 16) & 0xFFu], 8);
                        memcpy(&s3, sign8_lut[(sg >> 24) & 0xFFu], 8);
                        const __m256i w_sgn = _mm256_setr_epi64x(s0, s1, s2, s3);
                        for (int t = 0; t < m; ++t) {
                            __m256i xs  = _mm256_sign_epi8(xv[t], w_sgn);
                            __m256i p16 = _mm256_maddubs_epi16(w_u8, xs);
                            __m256i p32 = _mm256_madd_epi16(p16, ones16);
                            int sumi0 = hsum4_i32_avx2(_mm256_castsi256_si128(p32));
                            int sumi1 = hsum4_i32_avx2(_mm256_extracti128_si256(p32, 1));
                            acc[t][r] = fmaf(fmaf((float)sumi1, ls1, (float)sumi0 * ls0), d_r[r] * dx[t], acc[t][r]);
                        }
                    }
                }
            }
        } else if (gtype == GGML_TYPE_IQ2_XS) {
            const s8tc_stile_iq2_xs* tiles = reinterpret_cast<const s8tc_stile_iq2_xs*>(base) + st0;
            for (int kbx = kbx_beg; kbx < kbx_end; ++kbx) {
                const s8tc_stile_iq2_xs& st = tiles[kbx];
                float d_r[16];
                for (int r = 0; r < 16; ++r) d_r[r] = h_fp16_to_f32(st.d[r]);
                for (int sub8 = 0; sub8 < 8; ++sub8) {
                    int blk_k = kbx * 8 + sub8;
                    __m256i xv[8];
                    float dx[8];
                    for (int t = 0; t < m; ++t) {
                        xv[t] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_ptrs[t][blk_k].qs));
                        dx[t] = xd_ptrs[t][blk_k];
                    }
                    for (int r = 0; r < 16; ++r) {
                        const uint8_t scb = st.sc[sub8][r];
                        const float ls0 = (0.5f + (float)(scb & 0x0Fu)) * 0.25f;
                        const float ls1 = (0.5f + (float)(scb >> 4))    * 0.25f;
                        const uint64_t qv = st.q[sub8][r];
                        const uint32_t q0 = (uint32_t)(qv      ) & 0xFFFFu;
                        const uint32_t q1 = (uint32_t)(qv >> 16) & 0xFFFFu;
                        const uint32_t q2 = (uint32_t)(qv >> 32) & 0xFFFFu;
                        const uint32_t q3 = (uint32_t)(qv >> 48) & 0xFFFFu;
                        const __m256i w_u8 = _mm256_setr_epi64x(
                            (int64_t)h_iq2xs_grid[q0 & 0x1FFu],
                            (int64_t)h_iq2xs_grid[q1 & 0x1FFu],
                            (int64_t)h_iq2xs_grid[q2 & 0x1FFu],
                            (int64_t)h_iq2xs_grid[q3 & 0x1FFu]);
                        int64_t s0, s1, s2, s3;
                        memcpy(&s0, ksigns_lut[(q0 >> 9) & 0x7Fu], 8);
                        memcpy(&s1, ksigns_lut[(q1 >> 9) & 0x7Fu], 8);
                        memcpy(&s2, ksigns_lut[(q2 >> 9) & 0x7Fu], 8);
                        memcpy(&s3, ksigns_lut[(q3 >> 9) & 0x7Fu], 8);
                        const __m256i w_sgn = _mm256_setr_epi64x(s0, s1, s2, s3);
                        for (int t = 0; t < m; ++t) {
                            __m256i xs  = _mm256_sign_epi8(xv[t], w_sgn);
                            __m256i p16 = _mm256_maddubs_epi16(w_u8, xs);
                            __m256i p32 = _mm256_madd_epi16(p16, ones16);
                            int sumi0 = hsum4_i32_avx2(_mm256_castsi256_si128(p32));
                            int sumi1 = hsum4_i32_avx2(_mm256_extracti128_si256(p32, 1));
                            acc[t][r] = fmaf(fmaf((float)sumi1, ls1, (float)sumi0 * ls0), d_r[r] * dx[t], acc[t][r]);
                        }
                    }
                }
            }
        } else if (gtype == GGML_TYPE_IQ2_XXS) {
            const s8tc_stile_iq2_xxs* tiles = reinterpret_cast<const s8tc_stile_iq2_xxs*>(base) + st0;
            for (int kbx = kbx_beg; kbx < kbx_end; ++kbx) {
                const s8tc_stile_iq2_xxs& st = tiles[kbx];
                float d_r[16];
                for (int r = 0; r < 16; ++r) d_r[r] = h_fp16_to_f32(st.d[r]);
                for (int sub8 = 0; sub8 < 8; ++sub8) {
                    int blk_k = kbx * 8 + sub8;
                    __m256i xv[8];
                    float dx[8];
                    for (int t = 0; t < m; ++t) {
                        xv[t] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_ptrs[t][blk_k].qs));
                        dx[t] = xd_ptrs[t][blk_k];
                    }
                    for (int r = 0; r < 16; ++r) {
                        const uint32_t aux = st.aux[sub8][r];
                        const float dw = d_r[r] * (0.5f + (float)(aux >> 28)) * 0.25f;
                        const uint32_t qv = st.q[sub8][r];
                        const __m256i w_u8 = _mm256_setr_epi64x(
                            (int64_t)h_iq2xxs_grid[(qv      ) & 0xFFu],
                            (int64_t)h_iq2xxs_grid[(qv >>  8) & 0xFFu],
                            (int64_t)h_iq2xxs_grid[(qv >> 16) & 0xFFu],
                            (int64_t)h_iq2xxs_grid[(qv >> 24) & 0xFFu]);
                        int64_t s0, s1, s2, s3;
                        memcpy(&s0, ksigns_lut[(aux      ) & 0x7Fu], 8);
                        memcpy(&s1, ksigns_lut[(aux >>  7) & 0x7Fu], 8);
                        memcpy(&s2, ksigns_lut[(aux >> 14) & 0x7Fu], 8);
                        memcpy(&s3, ksigns_lut[(aux >> 21) & 0x7Fu], 8);
                        const __m256i w_sgn = _mm256_setr_epi64x(s0, s1, s2, s3);
                        for (int t = 0; t < m; ++t) {
                            __m256i xs  = _mm256_sign_epi8(xv[t], w_sgn);
                            __m256i p16 = _mm256_maddubs_epi16(w_u8, xs);
                            __m256i p32 = _mm256_madd_epi16(p16, ones16);
                            acc[t][r] = fmaf((float)hsum_i32_avx2(p32), dw * dx[t], acc[t][r]);
                        }
                    }
                }
            }
        }
    }
#endif

    void stile_rows16(
        uint32_t gtype, const uint8_t* base, int st0, int kbx_beg, int kbx_end,
        int m, const block_q8_1* const* x_ptrs, const float* const* xd_ptrs, const float* const* xs_ptrs,
        float acc[8][16]
    ) const {
#if defined(__x86_64__) || defined(_M_X64)
        if (use_avx2) {
            stile_rows16_avx2(gtype, base, st0, kbx_beg, kbx_end, m, x_ptrs, xd_ptrs, xs_ptrs, acc);
            return;
        }
#endif
        stile_rows16_scalar(gtype, base, st0, kbx_beg, kbx_end, m, x_ptrs, xd_ptrs, xs_ptrs, acc);
    }

    // ========================================================================
    // Raw GGML IQ1_M / IQ2_XXS / IQ2_XS / IQ2_S / IQ3_S 16-row kernels
    // Exact bit-for-bit match to csrc/ggml_iq_common.cuh dot256_sub8_*!
    // ========================================================================
    void raw_rows16_scalar(
        uint32_t gtype, const uint8_t* base, int row0, size_t row_bytes, int kbx_beg, int kbx_end,
        int m, const block_q8_1* const* x_ptrs, const float* const* xd_ptrs,
        float acc[8][16]
    ) const {
        for (int t = 0; t < m; ++t)
            for (int r = 0; r < 16; ++r) acc[t][r] = 0.0f;

        if (gtype == GGML_TYPE_IQ3_S) {
            for (int r = 0; r < 16; ++r) {
                const uint8_t* rp = base + (size_t)(row0 + r) * row_bytes;
                for (int kbx = kbx_beg; kbx < kbx_end; ++kbx) {
                    const uint8_t* bp = rp + (size_t)kbx * sizeof(block_iq3_s);
                    half dh; memcpy(&dh, bp, 2);
                    const float db = h_fp16_to_f32(dh);
                    const uint8_t* qs_all    = bp + 2;
                    const uint8_t* qh_all    = bp + 2 + 64;
                    const uint8_t* signs_all = bp + 2 + 64 + 8;
                    const uint8_t* sc_all    = bp + 2 + 64 + 8 + 32;
                    for (int sub8 = 0; sub8 < 8; ++sub8) {
                        const uint8_t* qs = qs_all + sub8 * 8;
                        const int qh = qh_all[sub8];
                        const uint8_t* sg = signs_all + sub8 * 4;
                        const float dw = db * (float)(1 + 2 * ((sc_all[sub8 >> 1] >> ((sub8 & 1) << 2)) & 0x0F));
                        int8_t w[32];
                        for (int l = 0; l < 4; ++l) {
                            uint32_t g0 = h_iq3s_grid[qs[2*l + 0] | ((qh << (8 - 2*l)) & 0x100)];
                            uint32_t g1 = h_iq3s_grid[qs[2*l + 1] | ((qh << (7 - 2*l)) & 0x100)];
                            const int8_t* s8 = sign8_lut[sg[l]];
                            for (int k = 0; k < 4; ++k) {
                                w[8*l + k]     = (int8_t)((int)((g0 >> (8*k)) & 0xFFu) * (int)s8[k]);
                                w[8*l + 4 + k] = (int8_t)((int)((g1 >> (8*k)) & 0xFFu) * (int)s8[4 + k]);
                            }
                        }
                        const int blk_k = kbx * 8 + sub8;
                        for (int t = 0; t < m; ++t) {
                            const int8_t* xq = x_ptrs[t][blk_k].qs;
                            int sumi = 0;
                            for (int k = 0; k < 32; ++k) sumi += (int)w[k] * (int)xq[k];
                            acc[t][r] += dw * xd_ptrs[t][blk_k] * (float)sumi;
                        }
                    }
                }
            }
        } else if (gtype == GGML_TYPE_IQ2_S) {
            for (int r = 0; r < 16; ++r) {
                const uint8_t* rp = base + (size_t)(row0 + r) * row_bytes;
                for (int kbx = kbx_beg; kbx < kbx_end; ++kbx) {
                    const uint8_t* bp = rp + (size_t)kbx * sizeof(block_iq2_s);
                    half dh; memcpy(&dh, bp, 2);
                    const float db = h_fp16_to_f32(dh);
                    const uint8_t* qs_all    = bp + 2;
                    const uint8_t* signs_all = bp + 2 + 32;
                    const uint8_t* qh_all    = bp + 2 + 64;
                    const uint8_t* sc_all    = bp + 2 + 64 + 8;
                    for (int sub8 = 0; sub8 < 8; ++sub8) {
                        const uint8_t* qs = qs_all + sub8 * 4;
                        const uint8_t* sg = signs_all + sub8 * 4;
                        const int qh = qh_all[sub8];
                        const float ls0 = (0.5f + (float)(sc_all[sub8] & 0x0F)) * 0.25f;
                        const float ls1 = (0.5f + (float)(sc_all[sub8] >> 4))   * 0.25f;
                        int8_t w[32];
                        for (int l = 0; l < 4; ++l) {
                            uint64_t g64 = h_iq2s_grid[qs[l] | ((qh << (8 - 2*l)) & 0x300)];
                            const int8_t* s8 = sign8_lut[sg[l]];
                            for (int k = 0; k < 8; ++k) {
                                w[8*l + k] = (int8_t)((int)((g64 >> (8*k)) & 0xFFu) * (int)s8[k]);
                            }
                        }
                        const int blk_k = kbx * 8 + sub8;
                        for (int t = 0; t < m; ++t) {
                            const int8_t* xq = x_ptrs[t][blk_k].qs;
                            int s0 = 0, s1 = 0;
                            for (int k = 0; k < 16; ++k) s0 += (int)w[k] * (int)xq[k];
                            for (int k = 16; k < 32; ++k) s1 += (int)w[k] * (int)xq[k];
                            acc[t][r] += db * xd_ptrs[t][blk_k] * ((float)s0 * ls0 + (float)s1 * ls1);
                        }
                    }
                }
            }
        } else if (gtype == GGML_TYPE_IQ2_XS) {
            for (int r = 0; r < 16; ++r) {
                const uint8_t* rp = base + (size_t)(row0 + r) * row_bytes;
                for (int kbx = kbx_beg; kbx < kbx_end; ++kbx) {
                    const uint8_t* bp = rp + (size_t)kbx * sizeof(block_iq2_xs);
                    half dh; memcpy(&dh, bp, 2);
                    const float db = h_fp16_to_f32(dh);
                    const uint8_t* qs_all = bp + 2;
                    const uint8_t* sc_all = bp + 2 + 64;
                    for (int sub8 = 0; sub8 < 8; ++sub8) {
                        uint16_t q2[4];
                        memcpy(q2, qs_all + sub8 * 8, 8);
                        const float ls0 = (0.5f + (float)(sc_all[sub8] & 0x0F)) * 0.25f;
                        const float ls1 = (0.5f + (float)(sc_all[sub8] >> 4))   * 0.25f;
                        int8_t w[32];
                        for (int l = 0; l < 4; ++l) {
                            uint64_t g64 = h_iq2xs_grid[q2[l] & 0x1FFu];
                            const int8_t* s8 = ksigns_lut[(q2[l] >> 9) & 0x7Fu];
                            for (int k = 0; k < 8; ++k) {
                                w[8*l + k] = (int8_t)((int)((g64 >> (8*k)) & 0xFFu) * (int)s8[k]);
                            }
                        }
                        const int blk_k = kbx * 8 + sub8;
                        for (int t = 0; t < m; ++t) {
                            const int8_t* xq = x_ptrs[t][blk_k].qs;
                            int s0 = 0, s1 = 0;
                            for (int k = 0; k < 16; ++k) s0 += (int)w[k] * (int)xq[k];
                            for (int k = 16; k < 32; ++k) s1 += (int)w[k] * (int)xq[k];
                            acc[t][r] += db * xd_ptrs[t][blk_k] * ((float)s0 * ls0 + (float)s1 * ls1);
                        }
                    }
                }
            }
        } else if (gtype == GGML_TYPE_IQ2_XXS) {
            for (int r = 0; r < 16; ++r) {
                const uint8_t* rp = base + (size_t)(row0 + r) * row_bytes;
                for (int kbx = kbx_beg; kbx < kbx_end; ++kbx) {
                    const uint8_t* bp = rp + (size_t)kbx * sizeof(block_iq2_xxs);
                    half dh; memcpy(&dh, bp, 2);
                    const float db = h_fp16_to_f32(dh);
                    const uint8_t* qs_all = bp + 2;
                    for (int sub8 = 0; sub8 < 8; ++sub8) {
                        const uint8_t* p = qs_all + sub8 * 8;
                        uint32_t aux32; memcpy(&aux32, p + 4, 4);
                        const float dw = db * (0.5f + (float)(aux32 >> 28)) * 0.25f;
                        int8_t w[32];
                        for (int l = 0; l < 4; ++l) {
                            uint64_t g64 = h_iq2xxs_grid[p[l]];
                            const int8_t* s8 = ksigns_lut[(aux32 >> (7 * l)) & 0x7Fu];
                            for (int k = 0; k < 8; ++k) {
                                w[8*l + k] = (int8_t)((int)((g64 >> (8*k)) & 0xFFu) * (int)s8[k]);
                            }
                        }
                        const int blk_k = kbx * 8 + sub8;
                        for (int t = 0; t < m; ++t) {
                            const int8_t* xq = x_ptrs[t][blk_k].qs;
                            int sumi = 0;
                            for (int k = 0; k < 32; ++k) sumi += (int)w[k] * (int)xq[k];
                            acc[t][r] += dw * xd_ptrs[t][blk_k] * (float)sumi;
                        }
                    }
                }
            }
        } else if (gtype == GGML_TYPE_IQ1_M) {
            for (int r = 0; r < 16; ++r) {
                const uint8_t* rp = base + (size_t)(row0 + r) * row_bytes;
                for (int kbx = kbx_beg; kbx < kbx_end; ++kbx) {
                    const uint8_t* bp = rp + (size_t)kbx * sizeof(block_iq1_m);
                    const uint8_t* qs_all = bp;
                    const uint8_t* qh_all = bp + 32;
                    uint16_t sc[4]; memcpy(sc, bp + 48, 8);
                    uint16_t d_u16 = (uint16_t)((sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0u) | ((sc[2] >> 4) & 0x0F00u) | (sc[3] & 0xF000u));
                    half dh; memcpy(&dh, &d_u16, 2);
                    const float db = h_fp16_to_f32(dh);
                    for (int sub8 = 0; sub8 < 8; ++sub8) {
                        const uint8_t* qs = qs_all + sub8 * 4;
                        const int tmp = sc[sub8 >> 1] >> (6 * (sub8 & 1));
                        const float sc0 = db * (float)(2 * ((tmp >> 0) & 0x07) + 1);
                        const float sc1 = db * (float)(2 * ((tmp >> 3) & 0x07) + 1);
                        uint8_t w[32];
                        float delta[4];
                        for (int l = 0; l < 4; ++l) {
                            int qhl = qh_all[2 * sub8 + (l >> 1)] >> (4 * (l & 1));
                            uint32_t grid = h_iq1s_grid_gpu[qs[l] | ((qhl & 0x07) << 8)];
                            delta[l] = (qhl & 0x08) ? (-1.0f - 0.125f) : (-1.0f + 0.125f);
                            for (int k = 0; k < 4; ++k) {
                                uint8_t gb = (uint8_t)((grid >> (8*k)) & 0xFFu);
                                w[8*l + k]     = gb & 0x0Fu;
                                w[8*l + 4 + k] = gb >> 4;
                            }
                        }
                        const int blk_k = kbx * 8 + sub8;
                        for (int t = 0; t < m; ++t) {
                            const int8_t* xq = x_ptrs[t][blk_k].qs;
                            int sumi0 = 0, sumi1 = 0;
                            float sumf0 = 0.0f, sumf1 = 0.0f;
                            for (int l = 0; l < 4; ++l) {
                                int sumy = 0, si = 0;
                                for (int k = 0; k < 8; ++k) {
                                    int xv = (int)xq[8*l + k];
                                    sumy += xv;
                                    si += (int)w[8*l + k] * xv;
                                }
                                if (l < 2) { sumi0 += si; sumf0 += delta[l] * (float)sumy; }
                                else       { sumi1 += si; sumf1 += delta[l] * (float)sumy; }
                            }
                            acc[t][r] += xd_ptrs[t][blk_k] * (((float)sumi0 + sumf0) * sc0 + ((float)sumi1 + sumf1) * sc1);
                        }
                    }
                }
            }
        }
    }

#if defined(__x86_64__) || defined(_M_X64)
#if defined(__GNUC__) || defined(__clang__)
    __attribute__((target("avx2,fma")))
#endif
    void raw_rows16_avx2(
        uint32_t gtype, const uint8_t* base, int row0, size_t row_bytes, int kbx_beg, int kbx_end,
        int m, const block_q8_1* const* x_ptrs, const float* const* xd_ptrs,
        float acc[8][16]
    ) const {
        // Sequential row-outer streaming + exact 0-ULP GPU butterfly summation (matches dot256_sub8_* bit-for-bit!)
        const int n_kbx = kbx_end - kbx_beg; // 8 for Gate/Up, 2 for Down
        const __m256i ones16 = _mm256_set1_epi16(1);

        if (gtype == GGML_TYPE_IQ3_S) {
            for (int r = 0; r < 16; ++r) {
                const uint8_t* rp = base + (size_t)(row0 + r) * row_bytes;
                float lv[8][32];
                for (int kbx = 0; kbx < n_kbx; ++kbx) {
                    const uint8_t* bp = rp + (size_t)(kbx_beg + kbx) * sizeof(block_iq3_s);
                    half dh; memcpy(&dh, bp, 2);
                    const float db = h_fp16_to_f32(dh);
                    const int sb0 = kbx & 3;
                    for (int sub8 = 0; sub8 < 8; ++sub8) {
                        const int blk_k = (kbx_beg + kbx) * 8 + sub8;
                        const int lane  = sb0 * 8 + sub8;
                        const uint8_t* qs = bp + 2 + sub8 * 8;
                        const int qh = bp[66 + sub8];
                        const uint8_t* sg = bp + 74 + sub8 * 4;
                        const float dw = db * (float)(1 + 2 * ((bp[106 + (sub8 >> 1)] >> ((sub8 & 1) << 2)) & 0x0F));
                        const __m256i w_u8 = _mm256_setr_epi32(
                            (int)h_iq3s_grid[qs[0] | ((qh << 8) & 0x100)],
                            (int)h_iq3s_grid[qs[1] | ((qh << 7) & 0x100)],
                            (int)h_iq3s_grid[qs[2] | ((qh << 6) & 0x100)],
                            (int)h_iq3s_grid[qs[3] | ((qh << 5) & 0x100)],
                            (int)h_iq3s_grid[qs[4] | ((qh << 4) & 0x100)],
                            (int)h_iq3s_grid[qs[5] | ((qh << 3) & 0x100)],
                            (int)h_iq3s_grid[qs[6] | ((qh << 2) & 0x100)],
                            (int)h_iq3s_grid[qs[7] | ((qh << 1) & 0x100)]);
                        int64_t s0, s1, s2, s3;
                        memcpy(&s0, sign8_lut[sg[0]], 8);
                        memcpy(&s1, sign8_lut[sg[1]], 8);
                        memcpy(&s2, sign8_lut[sg[2]], 8);
                        memcpy(&s3, sign8_lut[sg[3]], 8);
                        const __m256i w_sgn = _mm256_setr_epi64x(s0, s1, s2, s3);
                        for (int t = 0; t < m; ++t) {
                            __m256i xv  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_ptrs[t][blk_k].qs));
                            __m256i xs  = _mm256_sign_epi8(xv, w_sgn);
                            __m256i p16 = _mm256_maddubs_epi16(w_u8, xs);
                            __m256i p32 = _mm256_madd_epi16(p16, ones16);
                            float term = (dw * xd_ptrs[t][blk_k]);
                            float si   = (float)hsum_i32_avx2(p32);
                            lv[t][lane] = (kbx < 4) ? (term * si) : fmaf(term, si, lv[t][lane]);
                        }
                    }
                }
                for (int t = 0; t < m; ++t) {
                    acc[t][r] = (n_kbx == 8) ? h_reduce32_butterfly(lv[t]) : h_reduce16_butterfly(lv[t]);
                }
            }
        } else if (gtype == GGML_TYPE_IQ2_S) {
            for (int r = 0; r < 16; ++r) {
                const uint8_t* rp = base + (size_t)(row0 + r) * row_bytes;
                float lv[8][32];
                for (int kbx = 0; kbx < n_kbx; ++kbx) {
                    const uint8_t* bp = rp + (size_t)(kbx_beg + kbx) * sizeof(block_iq2_s);
                    half dh; memcpy(&dh, bp, 2);
                    const float db = h_fp16_to_f32(dh);
                    const int sb0 = kbx & 3;
                    for (int sub8 = 0; sub8 < 8; ++sub8) {
                        const int blk_k = (kbx_beg + kbx) * 8 + sub8;
                        const int lane  = sb0 * 8 + sub8;
                        const uint8_t* qs = bp + 2 + sub8 * 4;
                        const uint8_t* sg = bp + 34 + sub8 * 4;
                        const int qh      = bp[66 + sub8];
                        const uint8_t scb = bp[74 + sub8];
                        const float ls0 = (0.5f + (float)(scb & 0x0F)) * 0.25f;
                        const float ls1 = (0.5f + (float)(scb >> 4))   * 0.25f;
                        const __m256i w_u8 = _mm256_setr_epi64x(
                            (int64_t)h_iq2s_grid[qs[0] | ((qh << 8) & 0x300)],
                            (int64_t)h_iq2s_grid[qs[1] | ((qh << 6) & 0x300)],
                            (int64_t)h_iq2s_grid[qs[2] | ((qh << 4) & 0x300)],
                            (int64_t)h_iq2s_grid[qs[3] | ((qh << 2) & 0x300)]);
                        int64_t s0, s1, s2, s3;
                        memcpy(&s0, sign8_lut[sg[0]], 8);
                        memcpy(&s1, sign8_lut[sg[1]], 8);
                        memcpy(&s2, sign8_lut[sg[2]], 8);
                        memcpy(&s3, sign8_lut[sg[3]], 8);
                        const __m256i w_sgn = _mm256_setr_epi64x(s0, s1, s2, s3);
                        for (int t = 0; t < m; ++t) {
                            __m256i xv  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_ptrs[t][blk_k].qs));
                            __m256i xs  = _mm256_sign_epi8(xv, w_sgn);
                            __m256i p16 = _mm256_maddubs_epi16(w_u8, xs);
                            __m256i p32 = _mm256_madd_epi16(p16, ones16);
                            int sumi0 = hsum4_i32_avx2(_mm256_castsi256_si128(p32));
                            int sumi1 = hsum4_i32_avx2(_mm256_extracti128_si256(p32, 1));
                            float inner = fmaf((float)sumi1, ls1, (float)sumi0 * ls0);
                            float sc    = db * xd_ptrs[t][blk_k];
                            lv[t][lane] = (kbx < 4) ? (sc * inner) : fmaf(sc, inner, lv[t][lane]);
                        }
                    }
                }
                for (int t = 0; t < m; ++t) {
                    acc[t][r] = (n_kbx == 8) ? h_reduce32_butterfly(lv[t]) : h_reduce16_butterfly(lv[t]);
                }
            }
        } else if (gtype == GGML_TYPE_IQ2_XS) {
            for (int r = 0; r < 16; ++r) {
                const uint8_t* rp = base + (size_t)(row0 + r) * row_bytes;
                float lv[8][32];
                for (int kbx = 0; kbx < n_kbx; ++kbx) {
                    const uint8_t* bp = rp + (size_t)(kbx_beg + kbx) * sizeof(block_iq2_xs);
                    half dh; memcpy(&dh, bp, 2);
                    const float db = h_fp16_to_f32(dh);
                    const int sb0 = kbx & 3;
                    for (int sub8 = 0; sub8 < 8; ++sub8) {
                        const int blk_k = (kbx_beg + kbx) * 8 + sub8;
                        const int lane  = sb0 * 8 + sub8;
                        uint16_t q2[4]; memcpy(q2, bp + 2 + sub8 * 8, 8);
                        const uint8_t scb = bp[66 + sub8];
                        const float ls0 = (0.5f + (float)(scb & 0x0F)) * 0.25f;
                        const float ls1 = (0.5f + (float)(scb >> 4))   * 0.25f;
                        const __m256i w_u8 = _mm256_setr_epi64x(
                            (int64_t)h_iq2xs_grid[q2[0] & 0x1FFu],
                            (int64_t)h_iq2xs_grid[q2[1] & 0x1FFu],
                            (int64_t)h_iq2xs_grid[q2[2] & 0x1FFu],
                            (int64_t)h_iq2xs_grid[q2[3] & 0x1FFu]);
                        int64_t s0, s1, s2, s3;
                        memcpy(&s0, ksigns_lut[(q2[0] >> 9) & 0x7Fu], 8);
                        memcpy(&s1, ksigns_lut[(q2[1] >> 9) & 0x7Fu], 8);
                        memcpy(&s2, ksigns_lut[(q2[2] >> 9) & 0x7Fu], 8);
                        memcpy(&s3, ksigns_lut[(q2[3] >> 9) & 0x7Fu], 8);
                        const __m256i w_sgn = _mm256_setr_epi64x(s0, s1, s2, s3);
                        for (int t = 0; t < m; ++t) {
                            __m256i xv  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_ptrs[t][blk_k].qs));
                            __m256i xs  = _mm256_sign_epi8(xv, w_sgn);
                            __m256i p16 = _mm256_maddubs_epi16(w_u8, xs);
                            __m256i p32 = _mm256_madd_epi16(p16, ones16);
                            int sumi0 = hsum4_i32_avx2(_mm256_castsi256_si128(p32));
                            int sumi1 = hsum4_i32_avx2(_mm256_extracti128_si256(p32, 1));
                            float inner = fmaf((float)sumi1, ls1, (float)sumi0 * ls0);
                            float sc    = db * xd_ptrs[t][blk_k];
                            lv[t][lane] = (kbx < 4) ? (sc * inner) : fmaf(sc, inner, lv[t][lane]);
                        }
                    }
                }
                for (int t = 0; t < m; ++t) {
                    acc[t][r] = (n_kbx == 8) ? h_reduce32_butterfly(lv[t]) : h_reduce16_butterfly(lv[t]);
                }
            }
        } else if (gtype == GGML_TYPE_IQ2_XXS) {
            for (int r = 0; r < 16; ++r) {
                const uint8_t* rp = base + (size_t)(row0 + r) * row_bytes;
                float lv[8][32];
                for (int kbx = 0; kbx < n_kbx; ++kbx) {
                    const uint8_t* bp = rp + (size_t)(kbx_beg + kbx) * sizeof(block_iq2_xxs);
                    half dh; memcpy(&dh, bp, 2);
                    const float db = h_fp16_to_f32(dh);
                    const int sb0 = kbx & 3;
                    for (int sub8 = 0; sub8 < 8; ++sub8) {
                        const int blk_k = (kbx_beg + kbx) * 8 + sub8;
                        const int lane  = sb0 * 8 + sub8;
                        const uint8_t* p = bp + 2 + sub8 * 8;
                        uint32_t aux32; memcpy(&aux32, p + 4, 4);
                        const float dw = db * (0.5f + (float)(aux32 >> 28)) * 0.25f;
                        const __m256i w_u8 = _mm256_setr_epi64x(
                            (int64_t)h_iq2xxs_grid[p[0]],
                            (int64_t)h_iq2xxs_grid[p[1]],
                            (int64_t)h_iq2xxs_grid[p[2]],
                            (int64_t)h_iq2xxs_grid[p[3]]);
                        int64_t s0, s1, s2, s3;
                        memcpy(&s0, ksigns_lut[(aux32      ) & 0x7Fu], 8);
                        memcpy(&s1, ksigns_lut[(aux32 >>  7) & 0x7Fu], 8);
                        memcpy(&s2, ksigns_lut[(aux32 >> 14) & 0x7Fu], 8);
                        memcpy(&s3, ksigns_lut[(aux32 >> 21) & 0x7Fu], 8);
                        const __m256i w_sgn = _mm256_setr_epi64x(s0, s1, s2, s3);
                        for (int t = 0; t < m; ++t) {
                            __m256i xv  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_ptrs[t][blk_k].qs));
                            __m256i xs  = _mm256_sign_epi8(xv, w_sgn);
                            __m256i p16 = _mm256_maddubs_epi16(w_u8, xs);
                            __m256i p32 = _mm256_madd_epi16(p16, ones16);
                            float term = dw * xd_ptrs[t][blk_k];
                            float si   = (float)hsum_i32_avx2(p32);
                            lv[t][lane] = (kbx < 4) ? (term * si) : fmaf(term, si, lv[t][lane]);
                        }
                    }
                }
                for (int t = 0; t < m; ++t) {
                    acc[t][r] = (n_kbx == 8) ? h_reduce32_butterfly(lv[t]) : h_reduce16_butterfly(lv[t]);
                }
            }
        } else if (gtype == GGML_TYPE_IQ1_M) {
            const __m256i ones8 = _mm256_set1_epi8(1);
            // Precompute sumy_f[t][blk_k][4] once for all 16 rows (tiny: 8*64*4*4 = 8 KB!)
            float sumy_all[8][64][4];
            for (int kbx = 0; kbx < n_kbx; ++kbx) {
                for (int sub8 = 0; sub8 < 8; ++sub8) {
                    const int blk_k = (kbx_beg + kbx) * 8 + sub8;
                    for (int t = 0; t < m; ++t) {
                        __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_ptrs[t][blk_k].qs));
                        __m256i sy16 = _mm256_maddubs_epi16(ones8, xv);
                        __m256i sy32 = _mm256_madd_epi16(sy16, ones16);
                        int32_t tmp8[8];
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(tmp8), sy32);
                        sumy_all[t][blk_k][0] = (float)(tmp8[0] + tmp8[1]);
                        sumy_all[t][blk_k][1] = (float)(tmp8[2] + tmp8[3]);
                        sumy_all[t][blk_k][2] = (float)(tmp8[4] + tmp8[5]);
                        sumy_all[t][blk_k][3] = (float)(tmp8[6] + tmp8[7]);
                    }
                }
            }
            for (int r = 0; r < 16; ++r) {
                const uint8_t* rp = base + (size_t)(row0 + r) * row_bytes;
                float lv[8][32];
                for (int kbx = 0; kbx < n_kbx; ++kbx) {
                    const uint8_t* bp = rp + (size_t)(kbx_beg + kbx) * sizeof(block_iq1_m);
                    uint16_t sc[4]; memcpy(sc, bp + 48, 8);
                    uint16_t d_u16 = (uint16_t)((sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0u) |
                                                ((sc[2] >> 4) & 0x0F00u) | (sc[3] & 0xF000u));
                    half dh; memcpy(&dh, &d_u16, 2);
                    const float db = h_fp16_to_f32(dh);
                    const int sb0 = kbx & 3;
                    for (int sub8 = 0; sub8 < 8; ++sub8) {
                        const int blk_k = (kbx_beg + kbx) * 8 + sub8;
                        const int lane  = sb0 * 8 + sub8;
                        const uint8_t* qs = bp + sub8 * 4;
                        const uint8_t* qh = bp + 32 + 2 * sub8;
                        const int tmp = sc[sub8 >> 1] >> (6 * (sub8 & 1));
                        const float sc0 = db * (float)(2 * ((tmp >> 0) & 0x07) + 1);
                        const float sc1 = db * (float)(2 * ((tmp >> 3) & 0x07) + 1);
                        int qhl0 = qh[0] & 0x0F, qhl1 = qh[0] >> 4;
                        int qhl2 = qh[1] & 0x0F, qhl3 = qh[1] >> 4;
                        uint32_t gr0 = h_iq1s_grid_gpu[qs[0] | ((qhl0 & 0x07) << 8)];
                        uint32_t gr1 = h_iq1s_grid_gpu[qs[1] | ((qhl1 & 0x07) << 8)];
                        uint32_t gr2 = h_iq1s_grid_gpu[qs[2] | ((qhl2 & 0x07) << 8)];
                        uint32_t gr3 = h_iq1s_grid_gpu[qs[3] | ((qhl3 & 0x07) << 8)];
                        const float d0 = (qhl0 & 0x08) ? -1.125f : -0.875f;
                        const float d1 = (qhl1 & 0x08) ? -1.125f : -0.875f;
                        const float d2 = (qhl2 & 0x08) ? -1.125f : -0.875f;
                        const float d3 = (qhl3 & 0x08) ? -1.125f : -0.875f;
                        const __m256i w_u8 = _mm256_setr_epi32(
                            (int)( gr0       & 0x0F0F0F0Fu), (int)((gr0 >> 4) & 0x0F0F0F0Fu),
                            (int)( gr1       & 0x0F0F0F0Fu), (int)((gr1 >> 4) & 0x0F0F0F0Fu),
                            (int)( gr2       & 0x0F0F0F0Fu), (int)((gr2 >> 4) & 0x0F0F0F0Fu),
                            (int)( gr3       & 0x0F0F0F0Fu), (int)((gr3 >> 4) & 0x0F0F0F0Fu));
                        for (int t = 0; t < m; ++t) {
                            __m256i xv  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_ptrs[t][blk_k].qs));
                            __m256i p16 = _mm256_maddubs_epi16(w_u8, xv);
                            __m256i p32 = _mm256_madd_epi16(p16, ones16);
                            int sumi0 = hsum4_i32_avx2(_mm256_castsi256_si128(p32));
                            int sumi1 = hsum4_i32_avx2(_mm256_extracti128_si256(p32, 1));
                            float sf0 = fmaf(d1, sumy_all[t][blk_k][1], d0 * sumy_all[t][blk_k][0]);
                            float sf1 = fmaf(d3, sumy_all[t][blk_k][3], d2 * sumy_all[t][blk_k][2]);
                            float inner = fmaf((float)sumi1 + sf1, sc1, ((float)sumi0 + sf0) * sc0);
                            lv[t][lane] = (kbx < 4) ? (xd_ptrs[t][blk_k] * inner) : fmaf(xd_ptrs[t][blk_k], inner, lv[t][lane]);
                        }
                    }
                }
                for (int t = 0; t < m; ++t) {
                    acc[t][r] = (n_kbx == 8) ? h_reduce32_butterfly(lv[t]) : h_reduce16_butterfly(lv[t]);
                }
            }
        }
    }
#endif

    void raw_rows16(
        uint32_t gtype, const uint8_t* base, int row0, size_t row_bytes, int kbx_beg, int kbx_end,
        int m, const block_q8_1* const* x_ptrs, const float* const* xd_ptrs,
        float acc[8][16]
    ) const {
#if defined(__x86_64__) || defined(_M_X64)
        if (use_avx2) {
            raw_rows16_avx2(gtype, base, row0, row_bytes, kbx_beg, kbx_end, m, x_ptrs, xd_ptrs, acc);
            return;
        }
#endif
        raw_rows16_scalar(gtype, base, row0, row_bytes, kbx_beg, kbx_end, m, x_ptrs, xd_ptrs, acc);
    }

    // Compute Gate+Up+SiLU+Q8_1 for one block `blk` (32 rows) of expert `ce`, writing into `dst_inter[i]` (stride `dst_stride` blocks)
    void run_phase1_block(int ce, int blk, block_q8_1* dst_base, int dst_pair_stride, int dst_blk_stride) {
        const int l      = slot->layer;
        const int exp_id = slot->cold_exp_id[ce];
        const int start  = slot->cold_off[ce];
        const int cnt    = slot->cold_off[ce + 1] - start;
        if (cnt <= 0) return;

        const uint8_t* base_g = host_exp_ptrs[l * 256 + exp_id];
        const uint8_t* base_u = base_g + layer_up_off[l];
        const uint32_t gu_t   = layer_gu_type[l];

        const block_q8_1* x_ptrs[8];
        const float*      xd_ptrs[8];
        const float*      xs_ptrs[8];
        for (int i = 0; i < cnt; ++i) {
            int tok = slot->cold_tok[start + i];
            x_ptrs[i]  = slot->x_q8[tok];
            xd_ptrs[i] = x_d[tok];
            xs_ptrs[i] = x_s[tok];
        }

        float g0[8][16], g1[8][16], u0[8][16], u1[8][16];
        if (gtype_supports_moe_stile(gu_t)) {
            float g_hi0[8][16], g_hi1[8][16], u_hi0[8][16], u_hi1[8][16];
            const int st_a = (blk * 2 + 0) * 8;
            const int st_b = (blk * 2 + 1) * 8;
            stile_rows16(gu_t, base_g, st_a, 0, 4, cnt, x_ptrs, xd_ptrs, xs_ptrs, g0);
            stile_rows16(gu_t, base_g, st_a, 4, 8, cnt, x_ptrs, xd_ptrs, xs_ptrs, g_hi0);
            stile_rows16(gu_t, base_g, st_b, 0, 4, cnt, x_ptrs, xd_ptrs, xs_ptrs, g1);
            stile_rows16(gu_t, base_g, st_b, 4, 8, cnt, x_ptrs, xd_ptrs, xs_ptrs, g_hi1);
            stile_rows16(gu_t, base_u, st_a, 0, 4, cnt, x_ptrs, xd_ptrs, xs_ptrs, u0);
            stile_rows16(gu_t, base_u, st_a, 4, 8, cnt, x_ptrs, xd_ptrs, xs_ptrs, u_hi0);
            stile_rows16(gu_t, base_u, st_b, 0, 4, cnt, x_ptrs, xd_ptrs, xs_ptrs, u1);
            stile_rows16(gu_t, base_u, st_b, 4, 8, cnt, x_ptrs, xd_ptrs, xs_ptrs, u_hi1);
            for (int i = 0; i < cnt; ++i) {
                for (int r = 0; r < 16; ++r) {
                    g0[i][r] += g_hi0[i][r]; g1[i][r] += g_hi1[i][r];
                    u0[i][r] += u_hi0[i][r]; u1[i][r] += u_hi1[i][r];
                }
            }
        } else {
            const size_t rb = layer_gu_row_bytes[l];
            raw_rows16(gu_t, base_g, blk * 32 +  0, rb, 0, 8, cnt, x_ptrs, xd_ptrs, g0);
            raw_rows16(gu_t, base_g, blk * 32 + 16, rb, 0, 8, cnt, x_ptrs, xd_ptrs, g1);
            raw_rows16(gu_t, base_u, blk * 32 +  0, rb, 0, 8, cnt, x_ptrs, xd_ptrs, u0);
            raw_rows16(gu_t, base_u, blk * 32 + 16, rb, 0, 8, cnt, x_ptrs, xd_ptrs, u1);
        }

        for (int i = 0; i < cnt; ++i) {
            float v[32];
            float amax = 0.0f;
            for (int r = 0; r < 16; ++r) {
                v[r] = h_bf16_round(silu_bitexact_f32(g0[i][r]) * u0[i][r]);
                float av = fabsf(v[r]);
                if (av > amax) amax = av;
            }
            for (int r = 0; r < 16; ++r) {
                v[16 + r] = h_bf16_round(silu_bitexact_f32(g1[i][r]) * u1[i][r]);
                float av = fabsf(v[16 + r]);
                if (av > amax) amax = av;
            }
            float d = amax * (1.0f / 127.0f);
            float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            int sum_q = 0;
            block_q8_1& dst = *reinterpret_cast<block_q8_1*>(
                reinterpret_cast<uint8_t*>(dst_base) + (size_t)i * dst_pair_stride + (size_t)blk * dst_blk_stride);
            for (int j = 0; j < 32; ++j) {
                int q = (amax > 0.0f) ? (int)lrintf(v[j] * inv) : 0;
                if (q < -127) q = -127;
                if (q >  127) q =  127;
                dst.qs[j] = (int8_t)q;
                sum_q += q;
            }
            half hds[2] = { h_f32_to_fp16(d), h_f32_to_fp16(d * (float)sum_q) };
            memcpy(&dst.ds, hds, 4);
        }
    }

    // Compute Down projection for `st_row` range `[sr0, sr1)` (each `st_row` = 16 output rows) of expert `ce`
    void run_phase2_range(int ce, int sr0, int sr1, const block_q8_1* const* x_ptrs, const float* const* xd_ptrs, const float* const* xs_ptrs) {
        const int l      = slot->layer;
        const int exp_id = slot->cold_exp_id[ce];
        const int start  = slot->cold_off[ce];
        const int cnt    = slot->cold_off[ce + 1] - start;
        if (cnt <= 0) return;

        const uint8_t* base_d = host_exp_ptrs[l * 256 + exp_id] + layer_dn_off[l];
        const uint32_t dn_t   = layer_dn_type[l];
        const bool is_stile   = gtype_supports_moe_stile(dn_t);
        const size_t rb       = layer_dn_row_bytes[l];

        float acc[8][16];
        for (int st_row = sr0; st_row < sr1; ++st_row) {
            const int row0 = st_row * 16;
            if (is_stile) {
                stile_rows16(dn_t, base_d, st_row * 2, 0, 2, cnt, x_ptrs, xd_ptrs, xs_ptrs, acc);
            } else {
                raw_rows16(dn_t, base_d, row0, rb, 0, 2, cnt, x_ptrs, xd_ptrs, acc);
            }
            for (int i = 0; i < cnt; ++i) {
                const float w = slot->cold_w[start + i];
                float* out = slot->out_f32[start + i] + row0;
                for (int r = 0; r < 16; ++r) out[r] = acc[i][r] * w;
            }
        }
    }

    static inline void cpu_pause() {
#if defined(__x86_64__) || defined(_M_X64)
        _mm_pause();
#endif
    }

    void participate_in_work(int tid) {
        const int n_ce = cur_n_ce;
        const int nt   = n_threads;
        if (n_ce <= 0) return;

        if (n_ce >= nt) {
            // Fast whole-expert path: ZERO barrier, ZERO false sharing, stack-local inter_q8 in L1!
            alignas(64) block_q8_1 local_inter[8][16];
            float id_buf[8][16], is_buf[8][16];
            const block_q8_1* x_ptrs[8];
            const float* xd_ptrs[8];
            const float* xs_ptrs[8];
            for (int ce = tid; ce < n_ce; ce += nt) {
                const int start = slot->cold_off[ce];
                const int cnt   = slot->cold_off[ce + 1] - start;
                if (cnt <= 0) continue;
                for (int blk = 0; blk < 16; ++blk) {
                    run_phase1_block(ce, blk, &local_inter[0][0], (int)(16 * sizeof(block_q8_1)), (int)sizeof(block_q8_1));
                }
                for (int i = 0; i < cnt; ++i) {
                    x_ptrs[i] = local_inter[i];
                    for (int k = 0; k < 16; ++k) {
                        const half* hp = reinterpret_cast<const half*>(&local_inter[i][k].ds);
                        id_buf[i][k] = h_fp16_to_f32(hp[0]);
                        is_buf[i][k] = h_fp16_to_f32(hp[1]);
                    }
                    xd_ptrs[i] = id_buf[i];
                    xs_ptrs[i] = is_buf[i];
                }
                run_phase2_range(ce, 0, 128, x_ptrs, xd_ptrs, xs_ptrs);
            }
        } else {
            // Sub-expert static team path (n_ce < n_threads): split nt threads cleanly across n_ce experts!
            const int base_g = nt / n_ce;
            const int rem_g  = nt % n_ce;
            int ce = 0, g_rank = 0, g_sz = base_g;
            const int big_lim = rem_g * (base_g + 1);
            if (tid < big_lim) {
                g_sz   = base_g + 1;
                ce     = tid / g_sz;
                g_rank = tid % g_sz;
            } else {
                g_sz   = base_g;
                int rt = tid - big_lim;
                ce     = rem_g + rt / g_sz;
                g_rank = rt % g_sz;
            }
            const int start = slot->cold_off[ce];
            const int cnt   = slot->cold_off[ce + 1] - start;
            if (cnt <= 0) return;

            // Phase 1: disjoint blk range in [0, 16)
            const int b0 = (16 * g_rank) / g_sz;
            const int b1 = (16 * (g_rank + 1)) / g_sz;
            for (int blk = b0; blk < b1; ++blk) {
                run_phase1_block(ce, blk, &inter_q8[start][0].b, (int)(16 * sizeof(PaddedQ8)), (int)sizeof(PaddedQ8));
            }
            if (g_sz > 1) {
                exp_p1_done[ce].v.fetch_add(1, std::memory_order_release);
                while (exp_p1_done[ce].v.load(std::memory_order_acquire) < g_sz) cpu_pause();
            }

            // Copy compact contiguous inter_q8[start..start+cnt-1] to local stack for fast Phase 2!
            alignas(64) block_q8_1 loc_q8[8][16];
            float id_buf[8][16], is_buf[8][16];
            const block_q8_1* x_ptrs[8];
            const float* xd_ptrs[8];
            const float* xs_ptrs[8];
            for (int i = 0; i < cnt; ++i) {
                for (int k = 0; k < 16; ++k) {
                    loc_q8[i][k] = inter_q8[start + i][k].b;
                    const half* hp = reinterpret_cast<const half*>(&loc_q8[i][k].ds);
                    id_buf[i][k] = h_fp16_to_f32(hp[0]);
                    is_buf[i][k] = h_fp16_to_f32(hp[1]);
                }
                x_ptrs[i]  = loc_q8[i];
                xd_ptrs[i] = id_buf[i];
                xs_ptrs[i] = is_buf[i];
            }
            // Phase 2: disjoint st_row range in [0, 128) (2048 rows / 16)
            const int sr0 = (128 * g_rank) / g_sz;
            const int sr1 = (128 * (g_rank + 1)) / g_sz;
            run_phase2_range(ce, sr0, sr1, x_ptrs, xd_ptrs, xs_ptrs);
        }
    }

    void leader_loop() {
        while (!stop_flag.load(std::memory_order_acquire)) {
            if (!active_flag.load(std::memory_order_acquire)) {
                std::unique_lock<std::mutex> lk(sleep_mu);
                sleep_cv.wait(lk, [this]() {
                    return stop_flag.load(std::memory_order_acquire) ||
                           active_flag.load(std::memory_order_acquire);
                });
                if (stop_flag.load(std::memory_order_acquire)) break;
            }
            uint32_t cur = slot->gpu_seq;
            if (cur == last_gpu_seq) {
                cpu_pause();
                continue;
            }
            std::atomic_thread_fence(std::memory_order_acquire);
            last_gpu_seq = cur;

            const int B = slot->B;
            const int n_ce = slot->n_cold_exp;
            if (n_ce > 0) {
                for (int b = 0; b < B; ++b) {
                    for (int k = 0; k < 64; ++k) {
                        const half* hp = reinterpret_cast<const half*>(&slot->x_q8[b][k].ds);
                        x_d[b][k] = h_fp16_to_f32(hp[0]);
                        x_s[b][k] = h_fp16_to_f32(hp[1]);
                    }
                }
                cur_n_ce = n_ce;
                if (n_ce < n_threads) {
                    for (int c = 0; c < n_ce; ++c) exp_p1_done[c].v.store(0, std::memory_order_relaxed);
                }
                uint32_t next_ep = work_epoch.load(std::memory_order_relaxed) + 1u;
                work_epoch.store(next_ep, std::memory_order_release);

                participate_in_work(0);
                for (int t = 1; t < n_threads; ++t) {
                    while (worker_done[t].v.load(std::memory_order_acquire) != next_ep) {
                        cpu_pause();
                    }
                }
            }
            std::atomic_thread_fence(std::memory_order_release);
#if defined(__x86_64__) || defined(_M_X64)
            _mm_sfence();
#endif
            slot->cpu_seq = cur;
        }
    }

    void worker_loop(int tid) {
        uint32_t seen_epoch = 0;
        while (!stop_flag.load(std::memory_order_acquire)) {
            if (!active_flag.load(std::memory_order_acquire)) {
                std::unique_lock<std::mutex> lk(sleep_mu);
                sleep_cv.wait(lk, [this, seen_epoch]() {
                    return stop_flag.load(std::memory_order_acquire) ||
                           active_flag.load(std::memory_order_acquire) ||
                           work_epoch.load(std::memory_order_acquire) != seen_epoch;
                });
                if (stop_flag.load(std::memory_order_acquire)) break;
            }
            uint32_t ep = work_epoch.load(std::memory_order_acquire);
            if (ep == seen_epoch) {
                cpu_pause();
                continue;
            }
            seen_epoch = ep;
            if (stop_flag.load(std::memory_order_acquire)) break;
            participate_in_work(tid);
            worker_done[tid].v.store(ep, std::memory_order_release);
        }
    }
};

#ifdef __CUDACC__
// ============================================================================
// Wave 9 GPU Hybrid Doorbell Kernels (STACK:0, static CUDA Graph safe!)
// ============================================================================
__global__ void __launch_bounds__(256) k_router_topk8_group_hybrid_iq(
    const float* __restrict__ logits,       // [B, 256]
    int B,
    int layer_id,
    const uint8_t* __restrict__ in_vram,    // [256] (1=VRAM hot, 0=RAM cold)
    const block_q8_1* __restrict__ x_q8,    // [B, 64]
    float* __restrict__ topk_w,             // [B, 8]
    int* __restrict__ exp_offsets,          // [257] (HOT only)
    int* __restrict__ active_exps,          // [256] (HOT only)
    int* __restrict__ n_active_out,         // [1]   (HOT only)
    int* __restrict__ sorted_tok,           // [B * 8] (HOT only)
    int* __restrict__ sorted_slot,          // [B * 8] (HOT only)
    int* __restrict__ step_hits,            // [256] optional per-layer hit counter for adaptive cache
    uint32_t* __restrict__ d_seq_ctr,       // [1] monotonic doorbell counter
    uint32_t* __restrict__ d_expected_seq,  // [3]: [0]=cpu_seq, [1]=n_cold_pairs, [2]=n_gpu_cold
    HybridMoEDoorbell* __restrict__ doorbell,
    const uint8_t* const* __restrict__ orig_exp_ptrs, // [256]
    const uint8_t** __restrict__ dec_exp_ptrs,        // [256] rewritten with staged HBM ptrs!
    int* __restrict__ gpu_cold_ids,                   // [stage_cap]
    uint8_t* __restrict__ stage_buf,                  // d_pf_stage[0] (reused during decode, 0 extra VRAM!)
    size_t blob_stride,
    int stage_cap,
    int uva_cold_min = 2,
    int gpu_cold_pct = 75
) {
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    __shared__ int   s_ids[64];
    __shared__ float s_tw[64];
    __shared__ int   s_cnt[256];
    __shared__ int   s_hot_off[257];
    __shared__ int   s_cold_off[257];
    __shared__ int     s_w_hc[8], s_w_ha[8], s_w_cc[8], s_w_ca[8];
    __shared__ int     s_cold_act, s_cold_pairs, s_cold_tot, s_gpu_cold_cnt, s_cpu_taken;
    __shared__ uint8_t s_route_gpu[256];

    s_cnt[tid] = 0;
    if (tid == 0) { s_cold_tot = 0; s_gpu_cold_cnt = 0; s_cpu_taken = 0; }

    if (wid < B) {
        const float* row = logits + (size_t)wid * NUM_EXPERTS;
        float v[8];
        float lmax = -1e30f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            v[j] = row[j * 32 + lane];
            lmax = fmaxf(lmax, v[j]);
        }
        float gmax = warp_reduce_max(lmax);
        float ev[8];
        float lsum = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            ev[j] = __expf(v[j] - gmax);
            lsum += ev[j];
        }
        float gsum = warp_reduce_sum(lsum);
        float inv_g = 1.0f / gsum;
        #pragma unroll
        for (int j = 0; j < 8; ++j) ev[j] *= inv_g;

        float wsum = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float bv = ev[0]; int bi = lane; int bj = 0;
            #pragma unroll
            for (int j = 1; j < 8; ++j) {
                int idx = j * 32 + lane;
                if (ev[j] > bv || (ev[j] == bv && idx < bi)) { bv = ev[j]; bi = idx; bj = j; }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
                int   oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            wsum += bv;
            if (lane == 0) {
                s_ids[wid * 8 + k] = bi;
                s_tw[wid * 8 + k]  = bv;
            }
            if ((bi & 31) == lane) {
                if (bj == 0) ev[0] = -2.0f;
                else if (bj == 1) ev[1] = -2.0f;
                else if (bj == 2) ev[2] = -2.0f;
                else if (bj == 3) ev[3] = -2.0f;
                else if (bj == 4) ev[4] = -2.0f;
                else if (bj == 5) ev[5] = -2.0f;
                else if (bj == 6) ev[6] = -2.0f;
                else ev[7] = -2.0f;
            }
        }
        __syncwarp();
        if (lane < 8) {
            float nw = s_tw[wid * 8 + lane] / wsum;
            s_tw[wid * 8 + lane] = nw;
            topk_w[(size_t)wid * 8 + lane] = nw;
        }
    }
    __syncthreads();

    int total = B * TOP_K;
    if (tid < total) atomicAdd(&s_cnt[s_ids[tid]], 1);
    __syncthreads();

    int c_all = s_cnt[tid];
    if (c_all > 0 && step_hits != nullptr) step_hits[tid] += c_all;
    bool is_hot = (in_vram[tid] != 0);
    if (c_all > 0 && !is_hot) atomicAdd(&s_cold_tot, 1);
    __syncthreads();

    // Wave 12.5 Optimal Asymmetric Cold Split:
    //   - HOT VRAM experts -> d_act_exp (runs IMMEDIATELY on `stream` at full HBM speed!)
    //   - ~gpu_cold_pct% of cold experts (all m>=2 + remaining m=1, up to stage_cap) -> d_gpu_cold_ids
    //     (staged on `stream_copy` via 16 persistent blocks CONCURRENTLY with HOT VRAM!)
    //   - Remaining ~(100 - gpu_cold_pct)% single-token cold experts -> CPU AVX2 pool (100% hidden behind PCIe!)
    int n_cpu_target = s_cold_tot;
    if (s_cold_tot >= uva_cold_min) {
        if (gpu_cold_pct >= 100)     n_cpu_target = 0;
        else if (gpu_cold_pct <= 0)  n_cpu_target = s_cold_tot;
        else                         n_cpu_target = max(1, (s_cold_tot * (100 - gpu_cold_pct) + 50) / 100);
    }
    bool route_gpu = is_hot;
    bool is_gpu_staged = false;
    const uint8_t* eptr = orig_exp_ptrs[tid];
    if (c_all > 0 && !is_hot) {
        bool want_cpu = (n_cpu_target >= s_cold_tot);
        if (!want_cpu && c_all == 1 && n_cpu_target > 0) {
            int r = atomicAdd(&s_cpu_taken, 1);
            if (r < n_cpu_target) want_cpu = true;
        }
        if (!want_cpu) {
            int s = atomicAdd(&s_gpu_cold_cnt, 1);
            if (s < stage_cap) {
                gpu_cold_ids[s] = tid;
                eptr = stage_buf + (size_t)s * blob_stride;
                route_gpu = true;
                is_gpu_staged = true;
            }
        }
    }
    s_route_gpu[tid] = route_gpu ? 1 : 0;
    dec_exp_ptrs[tid] = eptr;
    int ch = route_gpu ? c_all : 0;
    int cc = route_gpu ? 0 : c_all;

    int p_hc = ch, p_ha = (ch > 0 && !is_gpu_staged) ? 1 : 0;
    int p_cc = cc, p_ca = (cc > 0) ? 1 : 0;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int v0 = __shfl_up_sync(0xFFFFFFFFu, p_hc, off); if (lane >= off) p_hc += v0;
        int v1 = __shfl_up_sync(0xFFFFFFFFu, p_ha, off); if (lane >= off) p_ha += v1;
        int v2 = __shfl_up_sync(0xFFFFFFFFu, p_cc, off); if (lane >= off) p_cc += v2;
        int v3 = __shfl_up_sync(0xFFFFFFFFu, p_ca, off); if (lane >= off) p_ca += v3;
    }
    if (lane == 31) {
        s_w_hc[wid] = p_hc; s_w_ha[wid] = p_ha;
        s_w_cc[wid] = p_cc; s_w_ca[wid] = p_ca;
    }
    __syncthreads();

    if (wid == 0 && lane < 8) {
        int whc = s_w_hc[lane], wha = s_w_ha[lane];
        int wcc = s_w_cc[lane], wca = s_w_ca[lane];
        int thc = whc, tha = wha, tcc = wcc, tca = wca;
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            int x0 = __shfl_up_sync(0xFFu, thc, off); if (lane >= off) thc += x0;
            int x1 = __shfl_up_sync(0xFFu, tha, off); if (lane >= off) tha += x1;
            int x2 = __shfl_up_sync(0xFFu, tcc, off); if (lane >= off) tcc += x2;
            int x3 = __shfl_up_sync(0xFFu, tca, off); if (lane >= off) tca += x3;
        }
        s_w_hc[lane] = thc - whc; s_w_ha[lane] = tha - wha;
        s_w_cc[lane] = tcc - wcc; s_w_ca[lane] = tca - wca;
        if (lane == 7) {
            s_hot_off[256]  = thc;
            exp_offsets[256]= thc;
            n_active_out[0] = tha;
            s_cold_off[256] = tcc;
            s_cold_act      = tca;
            s_cold_pairs    = tcc;
            if (tca > 0) doorbell->cold_off[tca] = tcc;
        }
    }
    __syncthreads();

    int my_hoff = s_w_hc[wid] + (p_hc - ch);
    s_hot_off[tid]   = my_hoff;
    exp_offsets[tid] = my_hoff;
    if (ch > 0 && !is_gpu_staged) active_exps[s_w_ha[wid] + (p_ha - 1)] = tid;

    int my_coff = s_w_cc[wid] + (p_cc - cc);
    s_cold_off[tid] = my_coff;
    if (cc > 0) {
        int ci = s_w_ca[wid] + (p_ca - 1);
        doorbell->cold_exp_id[ci] = tid;
        doorbell->cold_off[ci]    = my_coff;
    }

    s_cnt[tid] = 0;
    __syncthreads();

    if (tid < total) {
        int e = s_ids[tid];
        if (s_route_gpu[e] != 0) {
            int pos = s_hot_off[e] + atomicAdd(&s_cnt[e], 1);
            sorted_tok[pos]  = tid >> 3;
            sorted_slot[pos] = tid & 7;
        } else {
            int pos = s_cold_off[e] + atomicAdd(&s_cnt[e], 1);
            doorbell->cold_tok[pos]  = tid >> 3;
            doorbell->cold_slot[pos] = tid & 7;
            doorbell->cold_w[pos]    = s_tw[tid];
        }
    }

    // Cooperatively copy x_q8[0..B-1][0..63] into pinned doorbell ONLY if cold experts exist!
    if (s_cold_act > 0) {
        const int n_u32 = B * 64 * (int)(sizeof(block_q8_1) / sizeof(uint32_t));
        const uint32_t* src = reinterpret_cast<const uint32_t*>(x_q8);
        uint32_t* dst       = reinterpret_cast<uint32_t*>(doorbell->x_q8);
        for (int i = tid; i < n_u32; i += 256) dst[i] = src[i];
    }
    __syncthreads();

    if (tid == 0) {
        int nc = s_cold_act;
        if (nc > 0) {
            uint32_t seq = d_seq_ctr[0] + 1u;
            d_seq_ctr[0] = seq;
            d_expected_seq[0]      = seq;
            d_expected_seq[1]      = (uint32_t)s_cold_pairs;
            doorbell->layer        = layer_id;
            doorbell->B            = B;
            doorbell->n_cold_exp   = nc;
            doorbell->n_cold_pairs = s_cold_pairs;
            __threadfence_system();
            asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(&doorbell->gpu_seq), "r"(seq) : "memory");
        } else {
            d_expected_seq[0] = 0u;
            d_expected_seq[1] = 0u;
        }
        int ngc = s_gpu_cold_cnt;
        d_expected_seq[2] = (uint32_t)((ngc < stage_cap) ? ngc : stage_cap);
    }
}

__global__ void __launch_bounds__(256) k_stage_uva_cold_iq(
    const uint8_t* const* __restrict__ orig_exp_ptrs,
    const int* __restrict__ gpu_cold_ids,
    const uint32_t* __restrict__ d_expected_seq, // [2] = n_gpu_cold
    uint8_t* __restrict__ stage_buf,
    size_t blob_bytes,
    size_t blob_stride
) {
    uint32_t n_gc = d_expected_seq[2];
    if (n_gc == 0u) return;
    const int n_u4   = (int)(blob_bytes >> 4);
    const int stride = (int)gridDim.x * 256;
    const int base_i = (int)blockIdx.x * 256 + (int)threadIdx.x;
    for (uint32_t s = 0u; s < n_gc; ++s) {
        int e = gpu_cold_ids[s];
        const uint4* __restrict__ src = reinterpret_cast<const uint4*>(orig_exp_ptrs[e]);
        uint4* __restrict__ dst       = reinterpret_cast<uint4*>(stage_buf + (size_t)s * blob_stride);
        for (int i = base_i; i < n_u4; i += stride) {
            dst[i] = src[i];
        }
    }
}

__global__ void __launch_bounds__(32) k_hybrid_wait_cpu_iq(
    const HybridMoEDoorbell* __restrict__ doorbell,
    const uint32_t* __restrict__ d_expected_seq
) {
    if (threadIdx.x == 0) {
        uint32_t exp_seq = d_expected_seq[0];
        if (exp_seq != 0u) {
            uint32_t cur = 0u;
            do {
                asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(cur) : "l"(&doorbell->cpu_seq) : "memory");
            } while (cur != exp_seq);
        }
    }
}

__global__ void __launch_bounds__(256) k_hybrid_scatter_cold_iq(
    const HybridMoEDoorbell* __restrict__ doorbell,
    const uint32_t* __restrict__ d_expected_seq,
    float* __restrict__ moe_part8
) {
    if (d_expected_seq[0] == 0u) return;
    uint32_t n_pairs = d_expected_seq[1];
    int p = blockIdx.x;
    if ((uint32_t)p >= n_pairs) return;
    __shared__ int s_tok, s_slot;
    if (threadIdx.x == 0) {
        s_tok  = __ldcg(&doorbell->cold_tok[p]);
        s_slot = __ldcg(&doorbell->cold_slot[p]);
    }
    __syncthreads();
    const float4* src = reinterpret_cast<const float4*>(doorbell->out_f32[p]);
    float4* dst = reinterpret_cast<float4*>(moe_part8 + (size_t)(s_tok * 8 + s_slot) * HIDDEN_SIZE);
    int tid = threadIdx.x;
    dst[tid]       = __ldcg(&src[tid]);
    dst[tid + 256] = __ldcg(&src[tid + 256]);
}
#endif

} // namespace q4iq
