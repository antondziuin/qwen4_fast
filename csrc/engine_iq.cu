// qwen4_fast_iq: Multi-Arch C++17 + CUDA Engine for Qwen4-35B-A3B GSQ-RCO / GGUF
// Targets Ampere (sm_86 RTX 3090 24GB), Ada (sm_89 RTX 4070 12GB / 4090 24GB), and Blackwell (sm_120 RTX 5090 32GB).
//
// Build (multi-arch fatbin):
//   nvcc -O3 -std=c++17 --use_fast_math \
//     -gencode arch=compute_86,code=sm_86 \
//     -gencode arch=compute_89,code=sm_89 \
//     -gencode arch=compute_120,code=sm_120 \
//     csrc/engine_iq.cu -lcublas -o qwen4_fast_iq

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cmath>
#include <string>
#include <vector>
#include <array>
#include <functional>
#include <unordered_map>
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
#include <sstream>
#include <thread>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#define fseeko _fseeki64
#define ftello _ftelli64
struct WinMmapUVA {
    HANDLE hFile = INVALID_HANDLE_VALUE;
    HANDLE hMap  = nullptr;
    void*  view  = nullptr;
    size_t map_len = 0;
    bool   registered = false;

    WinMmapUVA() = default;
    WinMmapUVA(const WinMmapUVA&) = delete;
    WinMmapUVA& operator=(const WinMmapUVA&) = delete;
    ~WinMmapUVA() { close(); }

    void close() {
        if (view) {
            if (registered) {
                cudaError_t rc = cudaHostUnregister(view);
                if (rc != cudaSuccess && rc != cudaErrorCudartUnloading) {
                    cudaGetLastError();
                }
                registered = false;
            }
            UnmapViewOfFile(view);
            view = nullptr;
        }
        map_len = 0;
        if (hMap) {
            CloseHandle(hMap);
            hMap = nullptr;
        }
        if (hFile != INVALID_HANDLE_VALUE) {
            CloseHandle(hFile);
            hFile = INVALID_HANDLE_VALUE;
        }
    }

    // Map [file_off, file_off + nbytes) read-only and pin for zero-copy GPU UVA access.
    // Avoids consuming ~11.5 GiB of Windows pagefile commit charge (which fails under WDDM
    // when System Commit is high even with 30+ GiB of free physical RAM).
    bool open_and_pin(const std::string& path, uint64_t file_off, uint64_t nbytes, const void** out_dev_ptr) {
        close();
        hFile = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (hFile == INVALID_HANDLE_VALUE) return false;
        hMap = CreateFileMappingA(hFile, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!hMap) { close(); return false; }
        SYSTEM_INFO si{};
        GetSystemInfo(&si);
        uint64_t gran = (si.dwAllocationGranularity > 0) ? (uint64_t)si.dwAllocationGranularity : 65536ULL;
        uint64_t aligned_off = (file_off / gran) * gran;
        uint64_t delta = file_off - aligned_off;
        map_len = (size_t)(delta + nbytes);
        view = MapViewOfFile(hMap, FILE_MAP_READ, (DWORD)(aligned_off >> 32), (DWORD)(aligned_off & 0xFFFFFFFFULL), map_len);
        if (!view) { close(); return false; }
        cudaError_t rc = cudaHostRegister(view, map_len, cudaHostRegisterMapped | cudaHostRegisterReadOnly);
        if (rc != cudaSuccess) {
            cudaGetLastError();
            close();
            return false;
        }
        registered = true;
        void* dev_base = nullptr;
        rc = cudaHostGetDevicePointer(&dev_base, view, 0);
        if (rc != cudaSuccess) {
            cudaGetLastError();
            close();
            return false;
        }
        *out_dev_ptr = reinterpret_cast<const uint8_t*>(dev_base) + delta;
        return true;
    }
};
#elif defined(__linux__)
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

#include "model_format_iq.hpp"
#include "kernels_iq_sm86.cuh"
#include "prefix_cache.cuh"
#include "cpu_moe_iq.hpp"
#include "sampling.cuh"

using namespace q4iq;

#define CUDA_CHECK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "CUDA ERROR %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        std::exit(1); \
    } \
} while(0)

#define CUBLAS_CHECK(call) do { \
    cublasStatus_t _s = (call); \
    if (_s != CUBLAS_STATUS_SUCCESS) { \
        fprintf(stderr, "CUBLAS ERROR %s:%d: status=%d\n", __FILE__, __LINE__, (int)_s); \
        std::exit(1); \
    } \
} while(0)

static inline size_t align256(size_t x) { return (x + 255ULL) & ~255ULL; }

static inline double now_sec() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double>(clk::now().time_since_epoch()).count();
}

// ============================================================================
// .q4iq Flat Binary Reader (streaming / partial load so experts split cleanly!)
// ============================================================================
struct Q4IQFile {
    std::string path;
    FILE* fp = nullptr;
    Q4IQHeader hdr{};
    std::unordered_map<std::string, Q4IQTensorEntry> map;

    void open(const std::string& p) {
        path = p;
        fp = fopen(p.c_str(), "rb");
        if (!fp) { fprintf(stderr, "Cannot open %s\n", p.c_str()); std::exit(1); }
        if (fread(&hdr, sizeof(hdr), 1, fp) != 1 || hdr.magic != Q4IQ_MAGIC) {
            fprintf(stderr, "Invalid .q4iq header in %s\n", p.c_str()); std::exit(1);
        }
        std::vector<Q4IQTensorEntry> ents(hdr.n_tensors);
        if (fread(ents.data(), sizeof(Q4IQTensorEntry), hdr.n_tensors, fp) != hdr.n_tensors) {
            fprintf(stderr, "Truncated .q4iq table in %s\n", p.c_str()); std::exit(1);
        }
        for (const auto& e : ents) map[std::string(e.name)] = e;
    }

    const Q4IQTensorEntry& entry(const std::string& name) const {
        auto it = map.find(name);
        if (it == map.end()) {
            fprintf(stderr, "Missing tensor '%s' in %s\n", name.c_str(), path.c_str());
            std::exit(1);
        }
        return it->second;
    }

    bool has(const std::string& name) const { return map.find(name) != map.end(); }

    void read_slice(uint64_t file_off, void* dst, size_t nbytes) {
        fseeko(fp, (int64_t)file_off, SEEK_SET);
        size_t done = 0;
        uint8_t* p = reinterpret_cast<uint8_t*>(dst);
        while (done < nbytes) {
            size_t chunk = std::min<size_t>(nbytes - done, 64ULL << 20);
            size_t got = fread(p + done, 1, chunk, fp);
            if (got == 0) { fprintf(stderr, "Short read in %s\n", path.c_str()); std::exit(1); }
            done += got;
        }
    }

    void read_tensor_host(const std::string& name, void* dst) {
        const auto& e = entry(name);
        read_slice(e.offset, dst, e.nbytes);
    }

    void close() { if (fp) { fclose(fp); fp = nullptr; } }
};

// Lightweight tensor descriptor (device or zero-copy UVA pointer + GGML type + shape)
struct GMat {
    const uint8_t* ptr = nullptr;
    uint32_t gtype     = 0;
    int N              = 0;
    int K              = 0;
    size_t row_bytes   = 0;
    size_t nbytes      = 0;
    bool is_s8tc       = false;

    GMat slice_rows(int row0, int new_N) const {
        GMat m = *this;
        m.N = new_N;
        if (is_s8tc) {
            size_t tb = s8tc_tile_bytes_rt(gtype);
            m.ptr += (size_t)(row0 >> 4) * (size_t)(K >> 5) * tb;
            m.nbytes = (size_t)((new_N + 15) >> 4) * (size_t)(K >> 5) * tb;
        } else {
            m.ptr += (size_t)row0 * row_bytes;
            m.nbytes = (size_t)new_N * row_bytes;
        }
        return m;
    }
};

struct LayerWeightsIQ {
    // Hyper-connections
    const float *ahc_norm = nullptr, *mhc_norm = nullptr;
    GMat ahc_down_inj, ahc_up, mhc_down_inj, mhc_up;

    // GDN (l % 4 != 3)
    GMat gdn_qkvz, gdn_ba, gdn_out;
    const float *gdn_conv = nullptr, *gdn_neg_A = nullptr, *gdn_dt_bias = nullptr, *gdn_norm = nullptr;

    // QSA (l % 4 == 3)
    GMat attn_q, attn_k, attn_v, attn_o, attn_idx_qk;
    const float *attn_q_norm = nullptr, *attn_k_norm = nullptr, *attn_idx_qn = nullptr, *attn_idx_kn = nullptr;

    // MoE Router + Shared Expert
    GMat moe_router, moe_sh_g, moe_sh_u, moe_sh_d;
    const float* moe_sh_gate = nullptr;

    // MoE Routed Experts (256 unified VRAM-or-UVA pointers!)
    uint32_t gu_type = 0, dn_type = 0;
    size_t gu_row_bytes = 0, dn_row_bytes = 0, up_off = 0, dn_off = 0, blob_bytes = 0;
    const uint8_t** d_exp_ptrs = nullptr; // device array [256] of VRAM/UVA pointers!
};

struct DFlashLayerIQ {
    const __nv_bfloat16 *in_norm, *post_norm, *q_norm, *k_norm;
    const __nv_bfloat16 *aconv_base, *aconv_proj, *mconv_base, *mconv_proj;
    GMat qkv, o, gu, dn;
};

// Parse GGUF header of ngram/Qwen4-35B-A3B-ngram-IQ4_NL.gguf to locate raw IQ4_NL tensor offset!
static uint64_t find_gguf_first_tensor_offset(const std::string& path, uint64_t& out_nbytes) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) { fprintf(stderr, "Cannot open PLE GGUF %s\n", path.c_str()); std::exit(1); }
    auto rd_u32 = [&]() { uint32_t v=0; if (fread(&v,4,1,f)!=1) exit(1); return v; };
    auto rd_u64 = [&]() { uint64_t v=0; if (fread(&v,8,1,f)!=1) exit(1); return v; };
    auto skip_str = [&]() { uint64_t l = rd_u64(); fseeko(f, (int64_t)l, SEEK_CUR); };
    std::function<void(uint32_t)> skip_val = [&](uint32_t vt) {
        if (vt==0||vt==1||vt==7) fseeko(f, 1, SEEK_CUR);
        else if (vt==2||vt==3)   fseeko(f, 2, SEEK_CUR);
        else if (vt==4||vt==5||vt==6) fseeko(f, 4, SEEK_CUR);
        else if (vt==10||vt==11||vt==12) fseeko(f, 8, SEEK_CUR);
        else if (vt==8) skip_str();
        else if (vt==9) {
            uint32_t et = rd_u32(); uint64_t n = rd_u64();
            for (uint64_t i=0; i<n; ++i) skip_val(et);
        }
    };
    char magic[4];
    if (fread(magic, 1, 4, f) != 4 || memcmp(magic, "GGUF", 4) != 0) {
        fprintf(stderr, "Not a valid GGUF: %s\n", path.c_str()); std::exit(1);
    }
    rd_u32(); // ver
    uint64_t nt = rd_u64(), nkv = rd_u64();
    uint64_t align = 32;
    for (uint64_t i = 0; i < nkv; ++i) {
        uint64_t kl = rd_u64();
        std::string k(kl, '\0');
        if (fread(&k[0], 1, kl, f) != kl) exit(1);
        uint32_t vt = rd_u32();
        if (k == "general.alignment" && vt == 4) align = rd_u32();
        else skip_val(vt);
    }
    uint64_t toff = 0, numel = 1;
    uint32_t tt = 0;
    for (uint64_t i = 0; i < nt; ++i) {
        skip_str();
        uint32_t nd = rd_u32();
        uint64_t ne = 1;
        for (uint32_t d = 0; d < nd; ++d) ne *= rd_u64();
        uint32_t t = rd_u32();
        uint64_t o = rd_u64();
        if (i == 0) { toff = o; numel = ne; tt = t; }
    }
    uint64_t cur = (uint64_t)ftello(f);
    uint64_t data_start = (cur + align - 1) & ~(align - 1);
    fclose(f);
    out_nbytes = (numel / ggml_blck_size(tt)) * ggml_type_size(tt);
    return data_start + toff;
}

static inline bool alloc_numa_interleaved_mapped(uint8_t** out_host, size_t bytes) {
#if defined(__linux__)
    void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p != MAP_FAILED) {
#if defined(SYS_mbind)
        unsigned long nodemask = ~0UL;
        (void)syscall(SYS_mbind, p, bytes, 3 /* MPOL_INTERLEAVE */, &nodemask, 64UL, 0U);
#endif
        // Fault pages in parallel across physical CPUs (interleaves across all NUMA nodes even if seccomp blocks mbind!)
        auto pcpus = discover_physical_cpus();
        int n_touch = std::min(4, std::max(1, (int)pcpus.size()));
        const size_t chunk = (bytes + (size_t)n_touch - 1) / (size_t)n_touch;
        std::vector<std::thread> ths;
        for (int ti = 0; ti < n_touch; ++ti) {
            int pin_cpu = pcpus.empty() ? -1 : pcpus[(size_t)ti * pcpus.size() / (size_t)n_touch];
            ths.emplace_back([p, bytes, ti, n_touch, pin_cpu]() {
                if (pin_cpu >= 0) pin_current_thread_cpu(pin_cpu);
                volatile uint8_t* vp = reinterpret_cast<volatile uint8_t*>(p);
                // Stride by 2 MiB stripes across threads -> 25/25/25/25 NUMA balance!
                const size_t stripe = 2ULL << 20;
                for (size_t base = (size_t)ti * stripe; base < bytes; base += (size_t)n_touch * stripe) {
                    size_t end = std::min(bytes, base + stripe);
                    for (size_t off = base; off < end; off += 4096) vp[off] = 0;
                }
            });
        }
        (void)chunk;
        for (auto& th : ths) th.join();
        if (cudaHostRegister(p, bytes, cudaHostRegisterPortable | cudaHostRegisterMapped) == cudaSuccess) {
            *out_host = reinterpret_cast<uint8_t*>(p);
            return true;
        }
        munmap(p, bytes);
    }
#endif
    return cudaHostAlloc(out_host, bytes, cudaHostAllocMapped) == cudaSuccess;
}

// ============================================================================
// Main Multi-Arch Qwen4 IQ Engine
// ============================================================================
struct Qwen4IQEngine {
    cudaStream_t stream      = nullptr;
    cudaStream_t stream_aux  = nullptr;
    cudaStream_t stream_copy = nullptr;
    cudaEvent_t  ev_ple_fork = nullptr, ev_ple_join = nullptr;
    cudaEvent_t  ev_aux_fork = nullptr, ev_aux_join = nullptr;
    cudaEvent_t  ev_fork     = nullptr;
    cudaEvent_t  ev_join     = nullptr;
    cudaEvent_t  ev_dma[2]{};
    cudaEvent_t  ev_comp[2]{};
    cudaEvent_t  ev_adapt_dma = nullptr;
    cudaEvent_t  ev_stage_fork = nullptr;
    cudaEvent_t  ev_stage_join = nullptr;
    bool         adapt_dma_pending = false;
    int          uva_cold_min = 2;
    int          gpu_cold_pct = 75;
    const uint8_t** d_dec_exp_ptrs = nullptr;
    int*         d_gpu_cold_ids    = nullptr;
    struct CapBucket { size_t cap = 0; std::vector<int> slots; };
    std::vector<CapBucket> cap_buckets;
    cublasHandle_t cublas_h  = nullptr;
    bool ple_async = true;
    int   hc_q4_mode          = 3;    // 0=off, 1=down_inj, 2=up, 3=all (Exp 2.2)
    bool  router_bf16_compact = true; // convert F32 moe.router -> BF16 (Exp 2.2)
    bool  hc_up_fuse          = true; // fuse HC Up + Mix Finalize + Q8_1 (Exp 2.3)
    bool  moe_v2              = true; // 8-warp MoE GU v2 + SMEM-cached 16-row MoE Down v2 (Exp 2.4)
    bool  shared_overlap      = true; // overlap Shared Expert (stream_aux) with MoE (stream) (Exp 2.5)
    bool  proj_overlap        = true; // overlap GDN ba & QSA k/v/idx_qk on stream_aux (Exp 2.5b)
    float df_tree_thresh2     = 2.0f; // Phase 3A: adaptive T=8 2-branch tree when margin0 < thresh2 (0=off)
    float df_tree_thresh3     = 0.8f; // Phase 3A: adaptive T=8 3-branch tree when margin0 < thresh3 (0=off)
    bool  df_tree_sparse      = true; // Phase 4A: enable adaptive T=8 tree past 2051 tokens (sparse 2K..1M!)
    bool  gdn_v2              = false; // disabled by default: v0.3.1 8-tok chunked k_gdn_recurrence_iq + commit_all30_iq is faster & 0-DIFF B=1..128!
    bool  df_attn_tc          = true; // Phase 4C (Exp 4.5): GQA-8 Batch-8 BF16-TC Split-KV DFlash2 attention + inline Q8_1
    bool  df_conv_fuse        = true; // Phase 5 (Exp 5.4): fused DFlash2 grouped_conv(side=1)+add_rmsnorm_q8 (-10 launches)
    bool  qsa_gather          = true; // Phase 5 (Exp 5.6): deduplicated QSA RAM-UVA gather for B=2..8 sparse (4x faster 64K-1M!)
    bool  s8tc_pf             = true; // Phase 6/7 (Exp 6.1+6.3a+7.1): software-pipelined prefetch in s8tc & bf16tc kernels
    bool  moe_dn4             = true; // Phase 7 (Exp 7.2a): compact MAX4 MoE Down v2 for B<=8
    bool  router_fuse         = true; // Phase 7 (Exp 7.3): fused warp-per-token router topk8+group for B=2..8
    bool  sh_gate_fuse        = true; // Phase 7 (Exp 7.4a): fuse sh_gate_dot + swiglu_512_to_q8 (-40 launches/step)
    bool  gdn_save_only       = true; // Phase 8 (Exp 8.1a): skip redundant GDN qkvz[0..8191] write during verify (-3.93 MB/step)
    bool  hc_comb_spec        = true; // Phase 8 (Exp 8.1b): specialized k_hc_combine_cvec_norm_q8_spec<HAS_MOE,HAS_CVEC,HAS_Q8> (80x/step)
    bool  df_embed_fuse       = true; // Phase 8 (Exp 8.1c): fused DFlash2 uint4 UVA embed+rmsnorm + 8-warp swiglu_6144_q8_v2
    bool  qsa_f16tc_v2        = true; // Phase 8 (Exp 8.2a): 128-th half-warp parallel softmax + 4-barrier QSA FP16-TC prefill
    bool  pf_half_fuse        = true; // Phase 8 (Exp 8.3c): bit-exact half->bf16 fusion in prefill consumers (-270 launches, -2.4 GB/chunk!)
    bool  bf16_mmv512         = true; // Phase 8 (Exp 8.4b): 512-block 1row_256 MMV for DFlash2 [512,2048] BF16 conv_proj (16x more blocks!)
    bool  idx_batch64         = true; // Phase 8 (Exp 8.5): adaptive idx_batch=64 (<=256K) / 32 (512K) / 16 (1M) in dynamic_ctx (4x fewer QSA indexer passes!)
    bool  qsa_idx_v2          = true; // Phase 9 (Exp 9.1): L2-tiled (n_q8, n_sp) QSA indexer + 256B anti-aliased scores_stride
    bool  qsa_kv_v2           = true; // Phase 9 (Exp 9.2): dim3(2, B) L2-coupled KV heads + PRMT/HMUL2 fast int8->half2 KV dequant in QSA prefill
    bool  qsa_rope_v2         = true; // Phase 9 (Exp 9.3): precomputed FP64 RoPE inv_freq + 1-warp sincos + QSA QKV half->bf16 fusion (-40 launches)
    float moe_topk_thresh = 1.0f; // 1.0 = exact Top-8; <1.0 = entropy-gated dynamic Top-K (Exp 5)
    int   moe_min_k       = 8;    // minimum active experts per token when moe_topk_thresh < 1.0
    void* d_cublas_ws = nullptr;
    uint8_t* d_scratch_arena = nullptr; // Shared arena for mutually-exclusive PLE/HC_up/GDN/QSA/MoE scratch!
    int max_seq = 65536;
    int max_groups = 16384;
    int scores_cap_groups = 16384;
    int scores_stride     = 16384; // Exp 9.1c: +64 float (256B) anti-alias pad breaks power-of-2 L2/DRAM set conflicts!
    int kv_mode = 1; // 0=BF16, 1=INT8, 2=INT4
    int pf_chunk = 256;
    int sm_count = 82;
    int max_verify_T = 8;
    int idx_batch = 64;
    int num_sms = 82;
    bool use_s8tc_packed = false;
    bool disable_wy = false;
    bool force_embed_uva = false;
    bool has_dflash = false;
    bool has_cvec   = false;
    float cvec_scale_mult = 1.0f;
    int df_vocab_limit = VOCAB_SIZE;
    float df_conf_thresh = 0.0f;

    // Opt-in ElasticKV (--dynamic-ctx: 3-tier VRAM + UVA RAM + NVMe SSD paged KV cache)
    bool dynamic_ctx  = false;
    int  kv_vram_mb   = -1;
    int  kv_ram_mb    = -1;
    std::string kv_ssd_dir = "";
    int  kv_ssd_mb    = 0;
    bool kv_trim_idle = false;
    ElasticKvManager kv_mgr;
    int* h_topk_stage = nullptr; // pinned host buffer for Tier 2 SSD demand paging
    int prefix_cache_slots = 4;
    HybridPrefixCache prefix_cache;

    ~Qwen4IQEngine() {
        if (h_topk_stage) {
            cudaFreeHost(h_topk_stage);
            h_topk_stage = nullptr;
        }
        if (h_draft_blk)  cudaFreeHost(h_draft_blk);
        if (h_verify_ids) cudaFreeHost(h_verify_ids);
        if (h_pos_io)     cudaFreeHost(h_pos_io);
        if (h_anchor_io)  cudaFreeHost(h_anchor_io);
        if (d_kv_has_ram) cudaFree(d_kv_has_ram);
        if (d_idx_has_ram) cudaFree(d_idx_has_ram);
        if (ev_ple_fork) cudaEventDestroy(ev_ple_fork);
        if (ev_ple_join) cudaEventDestroy(ev_ple_join);
        if (ev_aux_fork) cudaEventDestroy(ev_aux_fork);
        if (ev_aux_join) cudaEventDestroy(ev_aux_join);
        if (stream_aux)  cudaStreamDestroy(stream_aux);
    }

    int effective_max_seq() const {
        return dynamic_ctx ? kv_mgr.max_total_tokens() : max_seq;
    }

    int desired_idx_batch(int cap_g) const {
        if (!dynamic_ctx) return (cap_g <= 32768) ? 64 : 16;
        if (!idx_batch64) return 16;
        // Startup <=16K (4096 groups): 64 * 4096 * 4B = 1 MiB (zero VRAM cost vs baseline -> 0 experts lost!).
        // On growth (>16K): target <=16 MiB d_qsa_scores while maximizing batch reuse & TopK SM occupancy:
        //   32K (8192g) -> 512 (1 pass!), 64K (16384g) -> 256 (2 passes!), 128K (32768g) -> 128 (4 passes!),
        //   256K (65536g) -> 64 (8 passes!), 512K (131072g) -> 32 (16 passes!), 1M (262144g) -> 16.
        if (cap_g <= 4096) return 64;
        int b = 4194304 / std::max(cap_g, 1); // 16 MiB / (cap_g * 4B)
        b = (b / 16) * 16;
        if (b < 16)  b = 16;
        if (b > 512) b = 512;
        return b;
    }

    void ensure_scores_capacity(int needed_tokens) {
        int needed_groups = (needed_tokens + 3) / 4;
        if (needed_groups <= scores_cap_groups) return;
        int new_cap = (scores_cap_groups > 0) ? scores_cap_groups : (idx_batch64 ? 4096 : 16384);
        int grow_mul = idx_batch64 ? 2 : 4;
        while (new_cap < needed_groups && new_cap < max_groups) {
            new_cap = std::min(max_groups, new_cap * grow_mul);
        }
        if (new_cap < needed_groups) new_cap = needed_groups;
        CUDA_CHECK(cudaStreamSynchronize(stream));
        if (d_qsa_scores) CUDA_CHECK(cudaFree(d_qsa_scores));
        scores_cap_groups = new_cap;
        scores_stride     = qsa_idx_v2 ? (scores_cap_groups + 64) : scores_cap_groups;
        idx_batch = desired_idx_batch(scores_cap_groups);
        CUDA_CHECK(cudaMalloc(&d_qsa_scores, (size_t)idx_batch * scores_stride * sizeof(float)));
        if (graphs_captured) capture_graphs(false);
    }

    int kv_has_ram_cached = -1;
    int idx_has_ram_cached = -1;
    void sync_kv_has_ram_flag() {
        if (!dynamic_ctx || d_kv_has_ram == nullptr || h_pos_io == nullptr) return;
        int flag = (kv_mgr.get_stats().ram_pages_total > 0) ? 1 : 0;
        if (flag != kv_has_ram_cached) {
            kv_has_ram_cached = flag;
            h_pos_io[4] = flag;
            CUDA_CHECK(cudaMemcpyAsync(d_kv_has_ram, &h_pos_io[4], sizeof(int), cudaMemcpyHostToDevice, stream));
        }
        if (d_idx_has_ram != nullptr) {
            int iflag = kv_mgr.has_any_idx_ram_pages() ? 1 : 0;
            if (iflag != idx_has_ram_cached) {
                idx_has_ram_cached = iflag;
                h_pos_io[5] = iflag;
                CUDA_CHECK(cudaMemcpyAsync(d_idx_has_ram, &h_pos_io[5], sizeof(int), cudaMemcpyHostToDevice, stream));
            }
        }
    }

    bool ensure_dynamic_ctx(int needed_tokens, int current_pos) {
        if (!dynamic_ctx) return true;
        if (!kv_mgr.ensure_capacity(needed_tokens, current_pos, stream)) return false;
        ensure_scores_capacity(needed_tokens);
        sync_kv_has_ram_flag();
        return true;
    }

    void print_kv_stats_line() const {
        if (!dynamic_ctx) {
            printf("KV %d 0 0 0 0 0 0 0 0.0 0.0 0.0 %d\n", cur_pos, max_seq);
            return;
        }
        ElasticKvStats st = kv_mgr.get_stats();
        printf("KV %d %d %d %d %llu %llu %llu %llu %.1f %.1f %.1f %d\n",
               st.active_tokens,
               st.vram_pages_total,
               st.ram_pages_total,
               st.ssd_pages_total,
               (unsigned long long)st.vram_evictions,
               (unsigned long long)st.ram_evictions,
               (unsigned long long)st.ssd_reads,
               (unsigned long long)st.ssd_writes,
               (double)st.vram_alloc_bytes / (1024.0 * 1024.0),
               (double)st.ram_alloc_bytes / (1024.0 * 1024.0),
               (double)st.ssd_file_bytes / (1024.0 * 1024.0),
               kv_mgr.max_total_tokens());
    }

    // Weight storage slabs
    uint8_t* d_dense_slab   = nullptr;
    uint8_t* d_dense_s8tc   = nullptr; // Wave 4: 16x32 coalesced INT8-TC packed dense weights!
    uint8_t* d_df_lm_q4     = nullptr; // Wave 4/8: on-GPU Q4_0 s8tc_packed DFlash2 LM-head (compact ~108 MiB @ 98K vocab!)
    bool     df_lm_q4_compact = false;
    size_t   df_lm_q4_bytes   = 0;
    uint8_t* d_exp_vram     = nullptr;
    uint8_t* h_exp_uva      = nullptr; // zero-copy UVA pinned RAM (cold experts on <=12GB GPUs)
    uint8_t* d_exp_uva_dev  = nullptr;

    // Wave 9: Hybrid CPU+GPU Co-Execution, Dynamic Adaptive VRAM Expert Cache & DMA-Staged Prefill (<=12GB GPUs!)
    static constexpr int PF_STAGE_CAP = 32;
    static constexpr int PF_TILE_CAP  = 2048;
    bool     hybrid_offload = false;
    uint8_t* d_phase_union  = nullptr; // Aliased scratch slab for <=16GB GPUs (saves ~380 MiB at pf_chunk=2048!)
    uint8_t* h_exp_all      = nullptr; // Full host pinned copy of all s8tc_stile experts (0 D2H on eviction!)
    const uint8_t* h_exp_host_ptrs[NUM_LAYERS * NUM_EXPERTS]{};
    const uint8_t* h_ptrs_mirror[NUM_LAYERS][NUM_EXPERTS]{};
    uint8_t  h_exp_in_vram[NUM_LAYERS * NUM_EXPERTS]{};
    uint8_t* d_exp_in_vram  = nullptr; // [40 * 256]
    int32_t* d_step_exp_hits= nullptr; // [40 * 256]
    int32_t  h_step_exp_hits[NUM_LAYERS * NUM_EXPERTS]{};
    int32_t  h_pf_prompt_hits[NUM_LAYERS * NUM_EXPERTS]{};
    int      exp_vram_slot[NUM_LAYERS * NUM_EXPERTS]{};
    float    exp_ema[NUM_LAYERS * NUM_EXPERTS]{};
    size_t   exp_blob_size[NUM_LAYERS * NUM_EXPERTS]{};
    std::vector<int>    slot_owner;
    std::vector<size_t> slot_byte_off;
    std::vector<size_t> slot_cap;
    uint8_t*        d_pf_stage[2]{};
    const uint8_t** d_pf_stage_ptrs[2]{};
    const uint8_t** h_pf_stage_ptrs[2]{};
    int*     d_pf_tile_exp[2]{};
    int*     d_pf_tile_start[2]{};
    int*     d_pf_tile_cnt[2]{};
    int*     d_pf_n_tiles[2]{};
    int*     h_pf_exp_off   = nullptr;
    int*     h_pf_hot_buf   = nullptr; // pinned [3 * 1024 + 1] for HOT work-tiles (disjoint from cold double-buf!)
    int*     h_pf_tile_buf[2]{}; // pinned [3 * 1024 + 1] per cold staging buffer
    HybridMoEDoorbell* h_doorbell = nullptr;
    HybridMoEDoorbell* d_doorbell = nullptr;
    uint32_t* d_doorbell_seq     = nullptr;
    uint32_t* d_doorbell_exp_seq = nullptr;
    HybridCpuMoEPool cpu_pool;
    int adapt_step_ctr = 0;
    uint8_t* h_embed_uva    = nullptr; // zero-copy UVA pinned RAM for token_embd on <=16GB GPUs
    const __nv_bfloat16* d_embed = nullptr;
    uint8_t* d_df_slab      = nullptr;
    uint8_t* h_df_cb_uva    = nullptr; // zero-copy UVA for pred_cb + succ_cb (0 MiB VRAM!)
    const __nv_bfloat16 *d_df_pred_cb = nullptr, *d_df_succ_cb = nullptr;

    // Zero-copy UVA PLE IQ4_NL table (11.52 GB host pinned RAM)
    uint8_t* h_ple_uva      = nullptr;
    const block_iq4_nl* d_ple_tbl = nullptr;
#ifdef _WIN32
    WinMmapUVA win_ple_mmap;
    WinMmapUVA win_embed_mmap;
    WinMmapUVA win_df_pred_mmap;
    WinMmapUVA win_df_succ_mmap;
#endif

    // Global tensors
    GMat w_lm_head, w_out_hc_down, w_out_hc_up;
    const float* w_out_hc_norm = nullptr;
    const int64_t *d_ple_mult = nullptr, *d_ple_offs = nullptr, *d_ple_vsz = nullptr;
    GMat w_ple_key, w_ple_val;
    const float *w_ple_nk = nullptr, *w_ple_nq = nullptr, *w_ple_nc = nullptr;
    const __nv_bfloat16* w_ple_conv = nullptr;
    LayerWeightsIQ layers[NUM_LAYERS];

    // Control vector
    float* d_cvec_dirs   = nullptr; // [40, 2048]
    float  h_cvec_scales[NUM_LAYERS]{};

    // DFlash2 weights
    GMat df_fc;
    const __nv_bfloat16 *df_hnorm = nullptr, *df_norm = nullptr, *df_sel_hproj = nullptr;
    DFlashLayerIQ df_layers[DF_NUM_LAYERS];

    // Persistent States
    int64_t* d_ple_prev = nullptr;        // [2]
    __nv_bfloat16* d_ple_conv_state = nullptr; // [9, 8192]
    float* d_gdn_state[30]{};             // [32, 128, 128]
    float* d_gdn_conv_state[30]{};        // [3, 8192]
    float* d_gdn_preconv[30]{};           // [8, 8192]
    float** d_gdn_conv_ptrs = nullptr;
    float** d_gdn_preconv_ptrs = nullptr;
    __nv_bfloat16** d_gdn_qkvz_save_ptrs = nullptr;
    float** d_gdn_ba_save_ptrs = nullptr;
    const float** d_gdn_neg_A_ptrs = nullptr;
    const float** d_gdn_dt_bias_ptrs = nullptr;
    float** d_gdn_state_ptrs = nullptr;
    float* d_gdn_ba_save[30]{};           // [8, 64]
    __nv_bfloat16* d_gdn_qkvz_save[30]{}; // [8, 12288] post-conv for exact rollback replay

    // KV Cache (10 QSA layers)
    void* d_k_cache[NUM_QSA_LAYERS]{};
    void* d_v_cache[NUM_QSA_LAYERS]{};
    half* d_k_scales[NUM_QSA_LAYERS]{};
    half* d_v_scales[NUM_QSA_LAYERS]{};
    int8_t* d_idx_k_grp[NUM_QSA_LAYERS]{};
    float*  d_idx_k_sc[NUM_QSA_LAYERS]{};
    __nv_bfloat16* d_idx_tail[NUM_QSA_LAYERS]{};      // [3, 128]
    __nv_bfloat16* d_idx_raw_save[NUM_QSA_LAYERS]{};  // [8, 128]

    // DFlash2 KV Cache (circular window 2048)
    __nv_bfloat16* d_df_k_cache[DF_NUM_LAYERS]{};
    __nv_bfloat16* d_df_v_cache[DF_NUM_LAYERS]{};

    // Scratch / Activations (sized for pf_chunk = 256!)
    int64_t* d_tok_ids    = nullptr; // [pf_chunk]
    int64_t* d_out_ids    = nullptr; // [max_verify_T]
    // Exact Qwen4 top-k / top-p / temp sampling buffers (allocated only when enable_sampling==true)
    bool     enable_sampling = false;
    q4_sample::SampleConfig sample_cfg;
    float*   d_sample_logits = nullptr; // [max_verify_T, VOCAB_SIZE]
    float*   d_topk_part_v   = nullptr; // [max_verify_T, 64 * 64]
    int*     d_topk_part_i   = nullptr; // [max_verify_T, 64 * 64]
    float*   d_topk_v        = nullptr; // [max_verify_T, 64]
    int*     d_topk_i        = nullptr; // [max_verify_T, 64]
    float*   h_topk_v_pin    = nullptr; // [max_verify_T, 64]
    int*     h_topk_i_pin    = nullptr; // [max_verify_T, 64]
    int*     d_pos        = nullptr; // [1]
    int*     d_pos_commit = nullptr; // [1]
    int*     d_df_ctx_len = nullptr; // [1]
    // Pinned host staging buffers for zero-WDDM-overhead H2D/D2H transfers
    int64_t* h_draft_blk  = nullptr; // [128]
    int64_t* h_verify_ids = nullptr; // [128]
    int*     h_pos_io     = nullptr; // [4]: pos, pos_commit, df_ctx_len
    int64_t* h_anchor_io  = nullptr; // [1]
    __nv_bfloat16 *d_hyper = nullptr, *d_normed = nullptr, *d_hc_down = nullptr, *d_hc_up = nullptr, *d_mixed = nullptr;
    float *d_hc_down_inj_f32 = nullptr, *d_inj_w = nullptr;
    block_q8_1 *d_q8_8192 = nullptr, *d_q8_256 = nullptr, *d_q8_2048 = nullptr, *d_q8_4096 = nullptr, *d_q8_512 = nullptr;

    __nv_bfloat16 *d_ple_emb = nullptr, *d_ple_k = nullptr, *d_ple_kn = nullptr, *d_ple_qn = nullptr, *d_ple_v = nullptr;
    __nv_bfloat16 *d_ple_gv = nullptr, *d_ple_gvn = nullptr, *d_ple_gvn_pf = nullptr;

    __nv_bfloat16 *d_gdn_qkvz = nullptr, *d_gdn_core = nullptr, *d_block_out = nullptr;
    float* d_gdn_ba_f32 = nullptr;

    __nv_bfloat16 *d_q_raw = nullptr, *d_k_raw = nullptr, *d_v_raw = nullptr, *d_idx_qk = nullptr;
    __nv_bfloat16 *d_q_rot = nullptr, *d_q_gate = nullptr, *d_attn_out = nullptr;
    int8_t* d_idx_q_s8 = nullptr;
    float*  d_idx_q_sc = nullptr;
    float*  d_qsa_scores = nullptr; // [max_b_scores, max_groups]
    int*    d_qsa_topk   = nullptr; // [pf_chunk, 512]
    float *d_part_O = nullptr, *d_part_m = nullptr, *d_part_l = nullptr;

    float *d_router_logits = nullptr, *d_topk_w = nullptr, *d_moe_part8 = nullptr;
    int   *d_topk_ids = nullptr, *d_exp_cnt = nullptr, *d_exp_off = nullptr, *d_act_exp = nullptr, *d_n_act = nullptr;
    int   *d_sorted_tok = nullptr, *d_sorted_slot = nullptr;
    int   *d_tile_exp = nullptr, *d_tile_start = nullptr, *d_tile_cnt = nullptr, *d_n_tiles = nullptr;
    float *d_hc_part4 = nullptr;
    float *d_sk2_part = nullptr; // Wave 8: [2, max_verify_T, 2048] Split-K=2 FP32 partials for gdn_out + attn_o
    uint32_t* d_exp_hist = nullptr; // optional [40, 256] frequency profile recorder
    block_q8_1* d_moe_inter_q8 = nullptr;
    __nv_bfloat16 *d_sh_g = nullptr, *d_sh_u = nullptr, *d_sh_act = nullptr, *d_sh_out = nullptr;
    float* d_sh_gate_f32 = nullptr;

    float* d_lm_part_v = nullptr;
    int*   d_lm_part_i = nullptr;

    // Prefill cuBLAS workspace: W [12288, 2048] (48 MiB) + A_f16 [C, 4096] (8 MiB for 114-TFLOPS FP16-TC prefill!)
    __nv_bfloat16* d_pf_W_bf16 = nullptr;
    half* d_pf_A_f16 = nullptr;

    // Wave 4.5 Chunk-64 Schur-Complement WY Gated DeltaNet prefill workspace (~37.6 MiB at C=1024, 0 MiB on 12GB!)
    __nv_bfloat16 *d_wy_W = nullptr, *d_wy_U = nullptr, *d_wy_Q = nullptr, *d_wy_K = nullptr, *d_wy_Mqk = nullptr;
    float *d_wy_Glast = nullptr, *d_wy_halo = nullptr;

    // DFlash2 scratch
    __nv_bfloat16 *d_df_taps = nullptr, *d_df_ctx_h = nullptr, *d_df_ctx_kv = nullptr;
    __nv_bfloat16 *d_df_x = nullptr, *d_df_xn = nullptr, *d_df_c1 = nullptr, *d_df_coeffs = nullptr;
    __nv_bfloat16 *d_df_qkv = nullptr, *d_df_attn = nullptr, *d_df_o = nullptr, *d_df_gu = nullptr, *d_df_dn = nullptr;
    __nv_bfloat16 *d_df_hproj = nullptr;
    block_q8_1 *d_df_q8_10240 = nullptr, *d_df_q8_2048 = nullptr, *d_df_q8_6144 = nullptr;
    float *d_df_part_v = nullptr, *d_df_top16_v = nullptr;
    int   *d_df_part_i = nullptr;
    int64_t *d_df_top16_i = nullptr, *d_df_anchor = nullptr, *d_df_block = nullptr;
    TreeMeta *d_tree = nullptr, *h_tree_io = nullptr;
    int *d_df_allow_tree = nullptr;
    int *d_kv_has_ram    = nullptr;  // Phase 5 (Exp 5.6): 1 when Tier-1 RAM UVA pages exist -> enables dedup gather!
    int *d_idx_has_ram   = nullptr;  // Phase 7 (Exp 7.4b): 1 when Tier-1 RAM idx_pages exist -> enables T=16..128 idx gather!
    int8_t* d_tree_idx_k = nullptr;  // Phase 4A: [8, 128] boundary Group-4 idx_k per tree node (1 KB!)
    float*  d_tree_idx_sc = nullptr; // Phase 4A: [8] boundary Group-4 idx_k scale per tree node
    half  *d_df_q_rot = nullptr, *d_df_k_draft = nullptr;
    float *d_df_part_m = nullptr, *d_df_part_l = nullptr;
    int   *d_df_verify_len = nullptr, *h_df_verify_len_pin = nullptr;

    // CUDA Graphs (0 CPU launch overhead for T=1/2/3/4/5/6/8/16/32/64/128, DFlash2+Verify mega-graph, and commit[1..8]!)
    cudaGraphExec_t graph_t1_dense         = nullptr;
    cudaGraphExec_t graph_t1_sparse        = nullptr;
    cudaGraphExec_t graph_t2_dense         = nullptr;
    cudaGraphExec_t graph_t2_sparse        = nullptr;
    cudaGraphExec_t graph_t3_dense         = nullptr;
    cudaGraphExec_t graph_t3_sparse        = nullptr;
    cudaGraphExec_t graph_t4_dense         = nullptr;
    cudaGraphExec_t graph_t4_sparse        = nullptr;
    cudaGraphExec_t graph_t5_dense         = nullptr;
    cudaGraphExec_t graph_t5_sparse        = nullptr;
    cudaGraphExec_t graph_t6_dense         = nullptr;
    cudaGraphExec_t graph_t6_sparse        = nullptr;
    cudaGraphExec_t graph_t8_dense         = nullptr;
    cudaGraphExec_t graph_t8_sparse        = nullptr;
    cudaGraphExec_t graph_t16_dense        = nullptr;
    cudaGraphExec_t graph_t16_sparse       = nullptr;
    cudaGraphExec_t graph_t32_dense        = nullptr;
    cudaGraphExec_t graph_t32_sparse       = nullptr;
    cudaGraphExec_t graph_t64_dense        = nullptr;
    cudaGraphExec_t graph_t64_sparse       = nullptr;
    cudaGraphExec_t graph_t128_dense       = nullptr;
    cudaGraphExec_t graph_t128_sparse      = nullptr;
    cudaGraphExec_t graph_df_draft         = nullptr;
    cudaGraphExec_t graph_commit[8]{};
    cudaGraphExec_t graph_commit_draft[8]{}; // Tiny overlapped Commit(stream_aux) + DF2 Draft(stream) (0 extra 40L graphs!)
    bool graphs_captured = false;

    int cur_pos = 0;
    int df_ctx_len = 0;
    int vram_experts = 0;
    int total_experts = NUM_LAYERS * NUM_EXPERTS;

    // ========================================================================
    // Universal Matrix Multiply Dispatcher (Wave 4.5: s8tc_packed + BF16-TC + cuBLAS BF16-TC!)
    // ========================================================================
    bool matmul_iq(
        const GMat& W,
        const __nv_bfloat16* X_bf16,
        const block_q8_1* X_q8,
        void* Y,
        int B, bool out_f32, bool allow_s8tc_drafter = false, bool exact_verify = false,
        cudaStream_t exec_stream = nullptr, bool reuse_a_f16 = false, bool keep_out_half = false
    ) {
        cudaStream_t st = (exec_stream != nullptr) ? exec_stream : stream;
        bool use_exact = exact_verify || (B <= 64);
        if (W.gtype == GGML_TYPE_BF16 && use_exact) {
            if (W.N <= 256 && (W.K & 7) == 0) {
                // High-occupancy 1-row/block BF16 MMV for small-N (gdn.ba [64, 2048], moe.router [256, 2048]!)
                if (B == 1) {
                    if (out_f32) k_bf16_mmv_1row_256<1, true> <<<dim3(W.N, 1), 256, 0, st>>>((const __nv_bfloat16*)W.ptr, X_bf16, Y, W.N, W.K, 1);
                    else         k_bf16_mmv_1row_256<1, false><<<dim3(W.N, 1), 256, 0, st>>>((const __nv_bfloat16*)W.ptr, X_bf16, Y, W.N, W.K, 1);
                } else {
                    dim3 g(W.N, (B + 7) / 8);
                    if (out_f32) k_bf16_mmv_1row_256<8, true> <<<g, 256, 0, st>>>((const __nv_bfloat16*)W.ptr, X_bf16, Y, W.N, W.K, B);
                    else         k_bf16_mmv_1row_256<8, false><<<g, 256, 0, st>>>((const __nv_bfloat16*)W.ptr, X_bf16, Y, W.N, W.K, B);
                }
                return false;
            } else if ((W.K & 15) == 0) {
                // Native BF16 Tensor Core GEMV (100% 0-diff across B=1..128!)
                dim3 g((W.N + 15) / 16, (B + 7) / 8);
                if (s8tc_pf) {
                    if (out_f32) k_bf16_tc_16r_sk4<true,  true> <<<g, 128, 0, st>>>((const __nv_bfloat16*)W.ptr, X_bf16, Y, W.N, W.K, B);
                    else         k_bf16_tc_16r_sk4<false, true> <<<g, 128, 0, st>>>((const __nv_bfloat16*)W.ptr, X_bf16, Y, W.N, W.K, B);
                } else {
                    if (out_f32) k_bf16_tc_16r_sk4<true,  false><<<g, 128, 0, st>>>((const __nv_bfloat16*)W.ptr, X_bf16, Y, W.N, W.K, B);
                    else         k_bf16_tc_16r_sk4<false, false><<<g, 128, 0, st>>>((const __nv_bfloat16*)W.ptr, X_bf16, Y, W.N, W.K, B);
                }
                return false;
            } else if (B == 1) {
                dim3 g((W.N + 3) / 4, 1);
                if (out_f32) k_bf16_mmv_batched<1, true> <<<g, 128, 0, st>>>((const __nv_bfloat16*)W.ptr, X_bf16, Y, W.N, W.K, 1);
                else         k_bf16_mmv_batched<1, false><<<g, 128, 0, st>>>((const __nv_bfloat16*)W.ptr, X_bf16, Y, W.N, W.K, 1);
                return false;
            } else {
                dim3 g((W.N + 3) / 4, (B + 7) / 8);
                if (out_f32) k_bf16_mmv_batched<8, true> <<<g, 128, 0, st>>>((const __nv_bfloat16*)W.ptr, X_bf16, Y, W.N, W.K, B);
                else         k_bf16_mmv_batched<8, false><<<g, 128, 0, st>>>((const __nv_bfloat16*)W.ptr, X_bf16, Y, W.N, W.K, B);
                return false;
            }
        } else if (W.gtype == GGML_TYPE_F32 && use_exact) {
            if (W.N >= 128 && (W.K & 3) == 0) {
                // Wave 7: High-occupancy 256-block 1-row/block F32 MMV (0.855 ms -> ~0.16 ms, 100% 0-diff B=1..128!)
                dim3 g(W.N, (B + 7) / 8);
                if (out_f32) k_f32_mmv_1row_128_exact<true> <<<g, 128, 0, st>>>((const float*)W.ptr, X_bf16, Y, W.N, W.K, B);
                else         k_f32_mmv_1row_128_exact<false><<<g, 128, 0, st>>>((const float*)W.ptr, X_bf16, Y, W.N, W.K, B);
                return false;
            }
            if (B == 1) {
                dim3 g(W.N, 1);
                if (out_f32) k_f32_mmv_1row_256<1, true> <<<g, 256, 0, st>>>((const float*)W.ptr, X_bf16, Y, W.N, W.K, 1);
                else         k_f32_mmv_1row_256<1, false><<<g, 256, 0, st>>>((const float*)W.ptr, X_bf16, Y, W.N, W.K, 1);
                return false;
            } else {
                dim3 g(W.N, (B + 7) / 8);
                if (out_f32) k_f32_mmv_1row_256<8, true> <<<g, 256, 0, st>>>((const float*)W.ptr, X_bf16, Y, W.N, W.K, B);
                else         k_f32_mmv_1row_256<8, false><<<g, 256, 0, st>>>((const float*)W.ptr, X_bf16, Y, W.N, W.K, B);
                return false;
            }
        }

        // Wave 4.7: Coalesced 16x32 Tile-Major INT8-TC (guaranteed 0-diff across B=1, 8, 16, 32, 64, 128!)
        if (W.is_s8tc && X_q8 != nullptr && use_exact) {
            int n_tiles = (W.N + 15) >> 4;
            auto launch_packed = [&](auto bt_tag) {
                constexpr int BT = decltype(bt_tag)::value;
                int gy = (B + BT * 8 - 1) / (BT * 8);
                #define CALL_S8P(GT) do { \
                    if (W.K == 256) { \
                        int g = (n_tiles + 3) / 4; \
                        if (s8tc_pf && BT == 1) { \
                            if (out_f32) k_s8tc_packed_64r<GT, BT, true,  true> <<<dim3(g, gy), 128, 0, st>>>(W.ptr, X_q8, Y, W.N, W.K, B); \
                            else         k_s8tc_packed_64r<GT, BT, false, true> <<<dim3(g, gy), 128, 0, st>>>(W.ptr, X_q8, Y, W.N, W.K, B); \
                        } else { \
                            if (out_f32) k_s8tc_packed_64r<GT, BT, true,  false><<<dim3(g, gy), 128, 0, st>>>(W.ptr, X_q8, Y, W.N, W.K, B); \
                            else         k_s8tc_packed_64r<GT, BT, false, false><<<dim3(g, gy), 128, 0, st>>>(W.ptr, X_q8, Y, W.N, W.K, B); \
                        } \
                    } else if (W.N <= 512 && W.K >= 4096) { \
                        if (out_f32) k_s8tc_packed_16r_sk8<GT, BT, true> <<<dim3(n_tiles, gy), 256, 0, st>>>(W.ptr, X_q8, Y, W.N, W.K, B); \
                        else         k_s8tc_packed_16r_sk8<GT, BT, false><<<dim3(n_tiles, gy), 256, 0, st>>>(W.ptr, X_q8, Y, W.N, W.K, B); \
                    } else { \
                        if (s8tc_pf && BT == 1) { \
                            if (out_f32) k_s8tc_packed_16r_sk4<GT, BT, true,  true> <<<dim3(n_tiles, gy), 128, 0, st>>>(W.ptr, X_q8, Y, W.N, W.K, B); \
                            else         k_s8tc_packed_16r_sk4<GT, BT, false, true> <<<dim3(n_tiles, gy), 128, 0, st>>>(W.ptr, X_q8, Y, W.N, W.K, B); \
                        } else { \
                            if (out_f32) k_s8tc_packed_16r_sk4<GT, BT, true,  false><<<dim3(n_tiles, gy), 128, 0, st>>>(W.ptr, X_q8, Y, W.N, W.K, B); \
                            else         k_s8tc_packed_16r_sk4<GT, BT, false, false><<<dim3(n_tiles, gy), 128, 0, st>>>(W.ptr, X_q8, Y, W.N, W.K, B); \
                        } \
                    } \
                } while (0)
                DISPATCH_S8TC_TYPE(W.gtype, CALL_S8P);
                #undef CALL_S8P
            };
            if      (B <= 8)  launch_packed(std::integral_constant<int, 1>{});
            else if (B <= 16) launch_packed(std::integral_constant<int, 2>{});
            else              launch_packed(std::integral_constant<int, 4>{});
            return false;
        }

        if (!W.is_s8tc && X_q8 != nullptr && B <= 8 && W.gtype != GGML_TYPE_BF16 && W.gtype != GGML_TYPE_F32) {
            if (allow_s8tc_drafter && B >= 2 && W.gtype == GGML_TYPE_Q4_0 && W.N >= 512 && W.K >= 512) {
                int g = (W.N + 15) / 16;
                if (out_f32) k_ggml_mmq_s8tc_b8_16r_sk4<GGML_TYPE_Q4_0, true> <<<g, 128, 0, st>>>(W.ptr, X_q8, Y, W.N, W.K, W.row_bytes, B);
                else         k_ggml_mmq_s8tc_b8_16r_sk4<GGML_TYPE_Q4_0, false><<<g, 128, 0, st>>>(W.ptr, X_q8, Y, W.N, W.K, W.row_bytes, B);
                return false;
            }
            if (B >= 2 && W.K == 2048 && W.N >= 512) {
                #define CALL_MMVQ_SX(GT) do { \
                    int g = (W.N + 15) / 16; \
                    if (out_f32) k_ggml_mmvq_32_k2048_sx<GT, 8, 4, true> <<<g, 128, 0, st>>>(W.ptr, X_q8, Y, W.N, W.row_bytes, B); \
                    else         k_ggml_mmvq_32_k2048_sx<GT, 8, 4, false><<<g, 128, 0, st>>>(W.ptr, X_q8, Y, W.N, W.row_bytes, B); \
                } while (0)
                DISPATCH_GGML_TYPE(W.gtype, CALL_MMVQ_SX);
                #undef CALL_MMVQ_SX
                return false;
            }
            auto launch_mmvq = [&](auto b_tag) {
                constexpr int BT = decltype(b_tag)::value;
                #define CALL_MMVQ(GT) do { \
                    if (W.K == 256) { \
                        int g = (W.N + 15) / 16; \
                        if (out_f32) k_ggml_mmvq_subwarp<GT, BT, 8, true><<<g, 128, 0, st>>>(W.ptr, X_q8, Y, W.N, W.K, W.row_bytes, B); \
                        else         k_ggml_mmvq_subwarp<GT, BT, 8, false><<<g, 128, 0, st>>>(W.ptr, X_q8, Y, W.N, W.K, W.row_bytes, B); \
                    } else if (W.K == 512) { \
                        int g = (W.N + 7) / 8; \
                        if (out_f32) k_ggml_mmvq_subwarp<GT, BT, 16, true><<<g, 128, 0, st>>>(W.ptr, X_q8, Y, W.N, W.K, W.row_bytes, B); \
                        else         k_ggml_mmvq_subwarp<GT, BT, 16, false><<<g, 128, 0, st>>>(W.ptr, X_q8, Y, W.N, W.K, W.row_bytes, B); \
                    } else if (W.N <= 512 && W.K >= 4096) { \
                        if (out_f32) k_ggml_mmvq_1row_256<GT, BT, true><<<W.N, 256, 0, st>>>(W.ptr, X_q8, Y, W.N, W.K, W.row_bytes, B); \
                        else         k_ggml_mmvq_1row_256<GT, BT, false><<<W.N, 256, 0, st>>>(W.ptr, X_q8, Y, W.N, W.K, W.row_bytes, B); \
                    } else { \
                        int g = (W.N + 3) / 4; \
                        if (out_f32) k_ggml_mmvq_32<GT, BT, true><<<g, 128, 0, st>>>(W.ptr, X_q8, Y, W.N, W.K, W.row_bytes, B); \
                        else         k_ggml_mmvq_32<GT, BT, false><<<g, 128, 0, st>>>(W.ptr, X_q8, Y, W.N, W.K, W.row_bytes, B); \
                    } \
                } while (0)
                DISPATCH_GGML_TYPE(W.gtype, CALL_MMVQ);
                #undef CALL_MMVQ
            };
            if (B == 1) launch_mmvq(std::integral_constant<int, 1>{});
            else        launch_mmvq(std::integral_constant<int, 8>{});
            return false;
        }

        // Wave 4.6 Prefill (B > 64, or unpacked > 8):
        //   - out_f32==false & s8tc & K<=4096 -> 114-TFLOPS FP16-TC (CUBLAS_COMPUTE_16F, 1.8x faster on RTX 3090!)
        //   - out_f32==true (hc_down_inj, router, gdn.ba) or K>4096 -> exact FP32-accum BF16-TC (CUBLAS_COMPUTE_32F)!
        if (!out_f32 && W.is_s8tc && W.K <= 4096 && d_pf_A_f16 != nullptr) {
            if (!reuse_a_f16) {
                size_t n_a = (size_t)B * W.K;
                k_bf16_to_half<<<(n_a + 1023) / 1024, 256, 0, stream>>>(X_bf16, d_pf_A_f16, n_a);
            }
            int n_tiles = (W.N + 15) >> 4;
            int total_w = n_tiles * (W.K >> 5);
            half* W_h = reinterpret_cast<half*>(d_pf_W_bf16);
            #define CALL_DQ_S8H(GT) k_dequant_s8tc_to_half<GT><<<(total_w + 3) / 4, 128, 0, stream>>>(W.ptr, W_h, W.N, W.K)
            DISPATCH_S8TC_TYPE(W.gtype, CALL_DQ_S8H);
            #undef CALL_DQ_S8H
            half al16 = __float2half(1.0f), be16 = __float2half(0.0f);
            CUBLAS_CHECK(cublasGemmEx(
                cublas_h,
                CUBLAS_OP_T, CUBLAS_OP_N,
                W.N, B, W.K,
                &al16,
                W_h,        CUDA_R_16F, W.K,
                d_pf_A_f16, CUDA_R_16F, W.K,
                &be16,
                Y,          CUDA_R_16F, W.N,
                CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
            ));
            if (keep_out_half) return true;
            size_t n_y = (size_t)B * W.N;
            k_half_to_bf16_inplace<<<(n_y + 1023) / 1024, 256, 0, stream>>>(Y, n_y);
            return false;
        }

        const __nv_bfloat16* W_bf = nullptr;
        int N_eff = W.N;
        if (W.gtype == GGML_TYPE_BF16) {
            W_bf = reinterpret_cast<const __nv_bfloat16*>(W.ptr);
        } else if (W.gtype == GGML_TYPE_F32) {
            size_t nw = (size_t)W.N * W.K;
            k_f32_to_bf16<<<(nw + 1023) / 1024, 256, 0, stream>>>(reinterpret_cast<const float*>(W.ptr), d_pf_W_bf16, nw);
            W_bf = d_pf_W_bf16;
        } else if (W.is_s8tc) {
            // Pad hc_down_inj N=260 -> 264 (multiple of 8) so cuBLAS hits BF16 Tensor Cores (3x faster!)
            if (W.N == 260 && out_f32) N_eff = 264;
            int n_tiles = (W.N + 15) >> 4;
            int total_w = n_tiles * (W.K >> 5);
            #define CALL_DQ_S8BF(GT) k_dequant_s8tc_to_bf16<GT><<<(total_w + 3) / 4, 128, 0, stream>>>(W.ptr, d_pf_W_bf16, W.N, W.K, N_eff)
            DISPATCH_S8TC_TYPE(W.gtype, CALL_DQ_S8BF);
            #undef CALL_DQ_S8BF
            W_bf = d_pf_W_bf16;
        } else {
            int total_sb = W.N * (W.K >> 8);
            int dq_g = (total_sb + 3) / 4;
            half* W_h = reinterpret_cast<half*>(d_pf_W_bf16);
            #define CALL_DQ(GT) k_dequant_mat_to_half<GT><<<dq_g, 128, 0, stream>>>(W.ptr, W_h, W.N, W.K, W.row_bytes)
            DISPATCH_GGML_TYPE(W.gtype, CALL_DQ);
            #undef CALL_DQ
            size_t nw = (size_t)W.N * W.K;
            k_half_to_bf16_inplace<<<(nw + 1023) / 1024, 256, 0, stream>>>(d_pf_W_bf16, nw);
            W_bf = d_pf_W_bf16;
        }

        float alpha = 1.0f, beta = 0.0f;
        CUBLAS_CHECK(cublasGemmEx(
            cublas_h,
            CUBLAS_OP_T, CUBLAS_OP_N,
            N_eff, B, W.K,
            &alpha,
            W_bf,   CUDA_R_16BF, W.K,
            X_bf16, CUDA_R_16BF, W.K,
            &beta,
            Y, out_f32 ? CUDA_R_32F : CUDA_R_16BF, N_eff,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
        ));
        return false;
    }

    // ========================================================================
    // Init: Load Dense + Auto-Budget KV + Hot/Cold Expert Placement!
    // ========================================================================
    void init(
        const std::string& model_path,
        const std::string& ple_gguf_path,
        const std::string& dflash_path,
        const std::string& cvec_path,
        const std::string& exp_prof_path,
        int req_max_seq,
        int req_kv_mode,   // -1=auto, 0=bf16, 1=int8, 2=int4
        int vram_reserve_mb,
        int force_vram_mb, // >0 to simulate smaller VRAM card (e.g., 12288 for 4070!)
        float cvec_scale
    ) {
        CUDA_CHECK(cudaStreamCreate(&stream));
        CUDA_CHECK(cudaStreamCreateWithFlags(&stream_aux, cudaStreamNonBlocking));
        CUDA_CHECK(cudaStreamCreateWithFlags(&stream_copy, cudaStreamNonBlocking));
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_ple_fork, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_ple_join, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_aux_fork, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_aux_join, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_fork, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_join, cudaEventDisableTiming));
        for (int i = 0; i < 2; ++i) {
            CUDA_CHECK(cudaEventCreateWithFlags(&ev_dma[i],  cudaEventDisableTiming));
            CUDA_CHECK(cudaEventCreateWithFlags(&ev_comp[i], cudaEventDisableTiming));
        }
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_adapt_dma, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_stage_fork, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_stage_join, cudaEventDisableTiming));
        if (const char* ev = std::getenv("QWEN4_GPU_UVA_MIN")) uva_cold_min = std::atoi(ev);
        if (const char* ev = std::getenv("QWEN4_GPU_COLD_PCT")) gpu_cold_pct = std::atoi(ev);
        CUBLAS_CHECK(cublasCreate(&cublas_h));
        CUBLAS_CHECK(cublasSetStream(cublas_h, stream));
        CUDA_CHECK(cudaMalloc(&d_cublas_ws, 4ULL << 20));
        CUBLAS_CHECK(cublasSetWorkspace(cublas_h, d_cublas_ws, 4ULL << 20));
        {
            double* d_rf = nullptr;
            CUDA_CHECK(cudaMalloc(&d_rf, 96 * sizeof(double)));
            k_init_qsa_rope_inv_freq<<<1, 64, 0, stream>>>(d_rf, d_rf + 32);
            CUDA_CHECK(cudaMemcpyToSymbolAsync(c_qsa_rope_inv_freq, d_rf,      32 * sizeof(double), 0, cudaMemcpyDeviceToDevice, stream));
            CUDA_CHECK(cudaMemcpyToSymbolAsync(c_df_rope_inv_freq,  d_rf + 32, 64 * sizeof(double), 0, cudaMemcpyDeviceToDevice, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            CUDA_CHECK(cudaFree(d_rf));
        }
        cvec_scale_mult = cvec_scale;

        cudaDeviceProp prop{};
        CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
        sm_count = prop.multiProcessorCount;
        num_sms = std::max(1, prop.multiProcessorCount);
        size_t free_b = 0, total_b = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
        double total_gib = (double)total_b / (1024.0 * 1024.0 * 1024.0);
        printf("GPU: %s (sm_%d%d, %d SMs, %.2f GiB VRAM)\n",
               prop.name, prop.major, prop.minor, prop.multiProcessorCount, total_gib);

        Q4IQFile mf;
        mf.open(model_path);

        // Decide VRAM tier: 24GB+ gets full s8tc_packed + T=64 hybrid + pf_chunk=1024 + Q4_0 DF2 LM-head;
        // 16GB gets s8tc_packed + T=16 + pf_chunk=512; 12GB keeps exact 11.63 GiB footprint!
        size_t eff_total_b = (force_vram_mb > 0) ? ((size_t)force_vram_mb << 20) : total_b;
        size_t mf_total_bytes = 0;
        for (const auto& kv : mf.map) mf_total_bytes += kv.second.nbytes;
        const auto& emb_ent = mf.entry("embed_tokens");
        if (emb_ent.ggml_type != GGML_TYPE_BF16) {
            fprintf(stderr, "ERROR: embed_tokens must be BF16 (got ggml_type=%u). Re-pack with latest tools/pack_gguf_iq.py.\n",
                    emb_ent.ggml_type);
            std::exit(1);
        }
        bool embed_in_uva = force_embed_uva
                         || (eff_total_b < (20ULL << 30))
                         || (mf_total_bytes + (5120ULL << 20) > eff_total_b);
        use_s8tc_packed   = (eff_total_b >= (7ULL << 30));
        if (eff_total_b >= (20ULL << 30))      max_verify_T = (req_max_seq <= 262144) ? 128 : 64;
        else if (eff_total_b >= (14ULL << 30)) max_verify_T = 16;
        else                                   max_verify_T = 8;
        // Wave 6/8/9: Chunked d_sample_logits (max 16 tokens = 15.9 MiB) + compact DF2-Q4 LM (~108 MiB @ 98K vocab)!
        // Wave 9D: Phase-aliased scratch lets 8 GB & 12 GB GPUs run pf_chunk = 4096 (2x fewer PCIe DMA prefill passes!)
        if (eff_total_b >= (20ULL << 30))      pf_chunk = (req_max_seq <= 262144) ? 2048 : ((req_max_seq <= 524544) ? 1024 : 512);
        else if (eff_total_b >= (14ULL << 30)) pf_chunk = 512;
        else if (eff_total_b >= (10ULL << 30)) pf_chunk = 4096;
        else                                   pf_chunk = 2048; // 8 GB GPU tier: frees ~294 MiB for +250 more hot experts!
        bool make_df_lm_q4 = (!dflash_path.empty() && (eff_total_b >= (18ULL << 30) || (eff_total_b >= (7ULL << 30) && df_vocab_limit > 0 && df_vocab_limit < 248032)));

        // 1. Partition dense tensors: raw vs coalesced 16x32 s8tc_packed!
        size_t dense_slab_bytes = 0, s8tc_slab_bytes = 0, max_pack_raw = 0;
        std::vector<std::string> dense_names, pack_names;
        auto is_hc_down = [](const std::string& n) {
            return n.find(".ahc.down_inj") != std::string::npos || n.find(".mhc.down_inj") != std::string::npos;
        };
        auto is_hc_up = [](const std::string& n) {
            return n.find(".ahc.up") != std::string::npos || n.find(".mhc.up") != std::string::npos;
        };
        auto should_hc_q4 = [&](const std::string& n, uint32_t gt) {
            if (gt == GGML_TYPE_Q4_0) return false;
            if (hc_q4_mode == 3) return is_hc_down(n) || is_hc_up(n);
            if (hc_q4_mode == 1) return is_hc_down(n);
            if (hc_q4_mode == 2) return is_hc_up(n);
            return false;
        };
        auto should_router_bf16 = [&](const std::string& n, uint32_t gt) {
            return router_bf16_compact && gt == GGML_TYPE_F32 && n.find(".moe.router") != std::string::npos;
        };
        for (const auto& kv : mf.map) {
            const std::string& name = kv.first;
            if (name.find(".moe.blobs") != std::string::npos) continue;
            if (name.find(".moe.meta")  != std::string::npos) continue;
            if (embed_in_uva && name == "embed_tokens") continue;
            const auto& e = kv.second;
            bool can_pack = use_s8tc_packed && (name != "embed_tokens") && gtype_supports_s8tc(e.ggml_type)
                         && e.ndim == 2 && (e.shape[1] % 32 == 0) && e.shape[0] >= 16;
            if (can_pack) {
                pack_names.push_back(name);
                uint32_t dst_gt = should_hc_q4(name, e.ggml_type) ? GGML_TYPE_Q4_0 : e.ggml_type;
                size_t tb = s8tc_tile_bytes_rt(dst_gt);
                size_t pb = (size_t)((e.shape[0] + 15) >> 4) * (size_t)(e.shape[1] >> 5) * tb;
                s8tc_slab_bytes += align256(pb);
                if (e.nbytes > max_pack_raw) max_pack_raw = e.nbytes;
            } else {
                dense_names.push_back(name);
                if (should_router_bf16(name, e.ggml_type)) {
                    dense_slab_bytes += align256(e.nbytes / 2);
                    if (e.nbytes > max_pack_raw) max_pack_raw = e.nbytes;
                } else {
                    dense_slab_bytes += align256(e.nbytes);
                }
            }
        }
        std::sort(dense_names.begin(), dense_names.end());
        std::sort(pack_names.begin(), pack_names.end());

        double t0 = now_sec();
        CUDA_CHECK(cudaMalloc(&d_dense_slab, dense_slab_bytes));
        if (s8tc_slab_bytes > 0) CUDA_CHECK(cudaMalloc(&d_dense_s8tc, s8tc_slab_bytes));
        std::unordered_map<std::string, uint8_t*> dev_ptrs;
        std::unordered_map<std::string, bool> is_packed;
        std::unordered_map<std::string, uint32_t> dev_gtype;
        std::unordered_map<std::string, size_t> dev_nbytes;
        {
            std::vector<uint8_t> hbuf;
            uint8_t* d_tmp = nullptr;
            if (max_pack_raw > 0) CUDA_CHECK(cudaMalloc(&d_tmp, max_pack_raw));
            size_t cur = 0;
            for (const auto& name : dense_names) {
                const auto& e = mf.entry(name);
                if (hbuf.size() < e.nbytes) hbuf.resize(e.nbytes);
                mf.read_tensor_host(name, hbuf.data());
                if (should_router_bf16(name, e.ggml_type)) {
                    size_t n_elems = e.nbytes / sizeof(float);
                    size_t bf_bytes = n_elems * sizeof(__nv_bfloat16);
                    CUDA_CHECK(cudaMemcpy(d_tmp, hbuf.data(), e.nbytes, cudaMemcpyHostToDevice));
                    k_f32_to_bf16<<<(n_elems + 1023) / 1024, 256, 0, stream>>>(
                        reinterpret_cast<const float*>(d_tmp),
                        reinterpret_cast<__nv_bfloat16*>(d_dense_slab + cur), n_elems);
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    dev_ptrs[name] = d_dense_slab + cur;
                    is_packed[name] = false;
                    dev_gtype[name] = GGML_TYPE_BF16;
                    dev_nbytes[name] = bf_bytes;
                    cur += align256(bf_bytes);
                } else {
                    CUDA_CHECK(cudaMemcpy(d_dense_slab + cur, hbuf.data(), e.nbytes, cudaMemcpyHostToDevice));
                    dev_ptrs[name] = d_dense_slab + cur;
                    is_packed[name] = false;
                    dev_gtype[name] = e.ggml_type;
                    dev_nbytes[name] = e.nbytes;
                    cur += align256(e.nbytes);
                }
            }
            if (!pack_names.empty()) {
                size_t pcur = 0;
                for (const auto& name : pack_names) {
                    const auto& e = mf.entry(name);
                    if (hbuf.size() < e.nbytes) hbuf.resize(e.nbytes);
                    mf.read_tensor_host(name, hbuf.data());
                    CUDA_CHECK(cudaMemcpy(d_tmp, hbuf.data(), e.nbytes, cudaMemcpyHostToDevice));
                    int N = (int)e.shape[0], K = (int)e.shape[1];
                    size_t rb = e.nbytes / (size_t)N;
                    int total_w = ((N + 15) >> 4) * (K >> 5);
                    bool to_q4 = should_hc_q4(name, e.ggml_type);
                    uint32_t dst_gt = to_q4 ? GGML_TYPE_Q4_0 : e.ggml_type;
                    if (to_q4) {
                        #define CALL_HC_Q4(GT) k_repack_lmhead_to_df_q4_0<GT><<<(total_w + 3) / 4, 128, 0, stream>>>(d_tmp, reinterpret_cast<s8tc_tile_q4_0*>(d_dense_s8tc + pcur), N, K, rb)
                        DISPATCH_S8TC_TYPE(e.ggml_type, CALL_HC_Q4);
                        #undef CALL_HC_Q4
                    } else {
                        #define CALL_RP(GT) k_repack_to_s8tc<GT><<<(total_w + 3) / 4, 128, 0, stream>>>(d_tmp, d_dense_s8tc + pcur, N, K, rb)
                        DISPATCH_S8TC_TYPE(e.ggml_type, CALL_RP);
                        #undef CALL_RP
                    }
                    if (make_df_lm_q4 && name == "lm_head") {
                        df_lm_q4_compact = (df_vocab_limit > 0 && df_vocab_limit < 248032);
                        int q4_tiles = df_lm_q4_compact ? (((df_vocab_limit + 15) >> 4) + 4) : ((N + 15) >> 4);
                        int q4_total_w = q4_tiles * (K >> 5);
                        df_lm_q4_bytes = (size_t)q4_total_w * sizeof(s8tc_tile_q4_0);
                        CUDA_CHECK(cudaMalloc(&d_df_lm_q4, df_lm_q4_bytes));
                        #define CALL_Q4LM(GT) k_repack_lmhead_to_df_q4_0<GT><<<(q4_total_w + 3) / 4, 128, 0, stream>>>(d_tmp, reinterpret_cast<s8tc_tile_q4_0*>(d_df_lm_q4), N, K, rb, df_lm_q4_compact ? df_vocab_limit : 0)
                        DISPATCH_S8TC_TYPE(e.ggml_type, CALL_Q4LM);
                        #undef CALL_Q4LM
                    }
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    dev_ptrs[name] = d_dense_s8tc + pcur;
                    is_packed[name] = true;
                    dev_gtype[name] = dst_gt;
                    size_t pb = (size_t)((N + 15) >> 4) * (size_t)(K >> 5) * s8tc_tile_bytes_rt(dst_gt);
                    dev_nbytes[name] = to_q4 ? pb : e.nbytes;
                    pcur += align256(pb);
                }
            }
            if (d_tmp) CUDA_CHECK(cudaFree(d_tmp));
        }
        if (embed_in_uva) {
            const auto& e = mf.entry("embed_tokens");
#ifdef _WIN32
            const void* dev_mapped = nullptr;
            if (win_embed_mmap.open_and_pin(model_path, e.offset, e.nbytes, &dev_mapped)) {
                d_embed = reinterpret_cast<const __nv_bfloat16*>(dev_mapped);
                printf("  embed_tokens (%.2f GiB) -> zero-copy UVA mmap pinned RAM (0 commit, saves VRAM!)\n", e.nbytes / 1073741824.0);
            } else
#endif
            {
                CUDA_CHECK(cudaHostAlloc(&h_embed_uva, e.nbytes, cudaHostAllocMapped));
                mf.read_tensor_host("embed_tokens", h_embed_uva);
                void* dev_p = nullptr;
                CUDA_CHECK(cudaHostGetDevicePointer(&dev_p, h_embed_uva, 0));
                d_embed = reinterpret_cast<const __nv_bfloat16*>(dev_p);
                printf("  embed_tokens (%.2f GiB) -> zero-copy UVA pinned RAM (saves VRAM!)\n", e.nbytes / 1073741824.0);
            }
        } else {
            d_embed = reinterpret_cast<const __nv_bfloat16*>(dev_ptrs["embed_tokens"]);
        }

        auto is_supported_quant_dispatch = [](uint32_t t) -> bool {
            switch (t) {
                case GGML_TYPE_Q8_0: case GGML_TYPE_Q4_0: case GGML_TYPE_IQ4_NL:
                case GGML_TYPE_IQ4_XS: case GGML_TYPE_Q4_K: case GGML_TYPE_Q5_K:
                case GGML_TYPE_Q6_K: case GGML_TYPE_IQ3_S: case GGML_TYPE_IQ3_XXS:
                case GGML_TYPE_IQ2_S: case GGML_TYPE_IQ2_XS: case GGML_TYPE_IQ2_XXS:
                case GGML_TYPE_IQ1_M: return true;
                default: return false;
            }
        };
        auto get_mat = [&](const std::string& name) -> GMat {
            const auto& e = mf.entry(name);
            uint32_t gt = dev_gtype.count(name) ? dev_gtype.at(name) : e.ggml_type;
            size_t   nb = dev_nbytes.count(name) ? dev_nbytes.at(name) : e.nbytes;
            if (gt != GGML_TYPE_BF16 && gt != GGML_TYPE_F32 && !is_supported_quant_dispatch(gt)) {
                fprintf(stderr, "ERROR: unsupported dense tensor '%s' ggml_type=%u\n", name.c_str(), gt);
                std::exit(1);
            }
            GMat m;
            m.ptr = dev_ptrs.at(name);
            m.gtype = gt;
            m.N = (int)e.shape[0];
            m.K = (e.ndim >= 2) ? (int)e.shape[1] : 1;
            m.nbytes = nb;
            m.row_bytes = (m.N > 0) ? (nb / (size_t)m.N) : 0;
            m.is_s8tc = is_packed[name];
            return m;
        };
        auto get_f32 = [&](const std::string& name) -> const float* {
            const auto& e = mf.entry(name);
            if (e.ggml_type != GGML_TYPE_F32) {
                fprintf(stderr, "ERROR: tensor '%s' must be GGML_TYPE_F32 (0), got ggml_type=%u\n", name.c_str(), e.ggml_type);
                std::exit(1);
            }
            return reinterpret_cast<const float*>(dev_ptrs.at(name));
        };

        w_lm_head     = get_mat("lm_head");
        w_out_hc_norm = get_f32("output_hc.norm");
        w_out_hc_down = get_mat("output_hc.down");
        w_out_hc_up   = get_mat("output_hc.up");
        d_ple_mult    = reinterpret_cast<const int64_t*>(dev_ptrs.at("ple.multipliers"));
        d_ple_offs    = reinterpret_cast<const int64_t*>(dev_ptrs.at("ple.offsets"));
        d_ple_vsz     = reinterpret_cast<const int64_t*>(dev_ptrs.at("ple.vocab_sizes"));
        w_ple_key     = get_mat("ple.key_proj");
        w_ple_val     = get_mat("ple.value_proj");
        w_ple_nk      = get_f32("ple.norm_key");
        w_ple_nq      = get_f32("ple.norm_query");
        w_ple_nc      = get_f32("ple.norm_conv");
        {
            const auto& e_pc = mf.entry("ple.conv1d");
            if (e_pc.ggml_type != GGML_TYPE_BF16) {
                fprintf(stderr, "ERROR: ple.conv1d must be GGML_TYPE_BF16 (30), got ggml_type=%u. "
                                "Re-pack with updated tools/pack_gguf_iq.py.\n", e_pc.ggml_type);
                std::exit(1);
            }
            w_ple_conv = reinterpret_cast<const __nv_bfloat16*>(dev_ptrs.at("ple.conv1d"));
        }

        size_t total_exp_bytes = 0;
        for (int l = 0; l < NUM_LAYERS; ++l) {
            auto& lw = layers[l];
            std::string lp = "L" + std::to_string(l) + ".";
            lw.ahc_norm     = get_f32(lp + "ahc.norm");
            lw.ahc_down_inj = get_mat(lp + "ahc.down_inj");
            lw.ahc_up       = get_mat(lp + "ahc.up");
            lw.mhc_norm     = get_f32(lp + "mhc.norm");
            lw.mhc_down_inj = get_mat(lp + "mhc.down_inj");
            lw.mhc_up       = get_mat(lp + "mhc.up");
            if (l % 4 != 3) {
                lw.gdn_qkvz    = get_mat(lp + "gdn.qkvz");
                lw.gdn_ba      = get_mat(lp + "gdn.ba");
                lw.gdn_conv    = get_f32(lp + "gdn.conv");
                lw.gdn_neg_A   = get_f32(lp + "gdn.neg_A");
                lw.gdn_dt_bias = get_f32(lp + "gdn.dt_bias");
                lw.gdn_norm    = get_f32(lp + "gdn.norm");
                lw.gdn_out     = get_mat(lp + "gdn.out");
            } else {
                lw.attn_q      = get_mat(lp + "attn.q");
                lw.attn_k      = get_mat(lp + "attn.k");
                lw.attn_v      = get_mat(lp + "attn.v");
                lw.attn_q_norm = get_f32(lp + "attn.q_norm");
                lw.attn_k_norm = get_f32(lp + "attn.k_norm");
                lw.attn_o      = get_mat(lp + "attn.o");
                lw.attn_idx_qk = get_mat(lp + "attn.idx_qk");
                lw.attn_idx_qn = get_f32(lp + "attn.idx_qn");
                lw.attn_idx_kn = get_f32(lp + "attn.idx_kn");
            }
            lw.moe_router  = get_mat(lp + "moe.router");
            lw.moe_sh_gate = get_f32(lp + "moe.sh_gate");
            lw.moe_sh_g    = get_mat(lp + "moe.sh_g");
            lw.moe_sh_u    = get_mat(lp + "moe.sh_u");
            lw.moe_sh_d    = get_mat(lp + "moe.sh_d");

            int64_t meta[7];
            mf.read_tensor_host(lp + "moe.meta", meta);
            lw.gu_type      = (uint32_t)meta[0];
            lw.dn_type      = (uint32_t)meta[1];
            if (!is_supported_quant_dispatch(lw.gu_type) || !is_supported_quant_dispatch(lw.dn_type)) {
                fprintf(stderr, "ERROR: layer %d unsupported MoE quant type (gu=%u, dn=%u)\n",
                        l, lw.gu_type, lw.dn_type);
                std::exit(1);
            }
            lw.gu_row_bytes = (size_t)meta[2];
            lw.dn_row_bytes = (size_t)meta[3];
            lw.up_off       = (size_t)meta[4];
            lw.dn_off       = (size_t)meta[5];
            lw.blob_bytes   = (size_t)meta[6];
            total_exp_bytes += lw.blob_bytes * NUM_EXPERTS;
        }
        printf("Loaded dense weights (%.2f GiB raw + %.2f GiB s8tc_packed%s) in %.2fs\n",
               dense_slab_bytes / 1073741824.0, s8tc_slab_bytes / 1073741824.0,
               d_df_lm_q4 ? (df_lm_q4_compact ? " + compact DF2-Q4 LM" : " + 0.27 GiB DF2-Q4 LM") : "", now_sec() - t0);

        // 2. Load DFlash2 (compact Q4_0/Q8_0 ~165 MiB VRAM, repacked IN-PLACE to s8tc_packed + 0-VRAM UVA codebooks!)
        if (!dflash_path.empty()) {
            Q4IQFile df;
            df.open(dflash_path);
            size_t df_gpu_bytes = 0, df_max_raw = 0;
            std::vector<std::string> df_gpu_names;
            for (const auto& kv : df.map) {
                if (kv.first == "sel.pred_cb" || kv.first == "sel.succ_cb") continue;
                df_gpu_names.push_back(kv.first);
                const auto& e = kv.second;
                bool can_p = (e.ggml_type == GGML_TYPE_Q4_0 || e.ggml_type == GGML_TYPE_Q8_0)
                           && e.ndim == 2 && (e.shape[0] % 16 == 0) && (e.shape[1] % 32 == 0);
                size_t bsz = can_p ? ((size_t)(e.shape[0] >> 4) * (size_t)(e.shape[1] >> 5) * s8tc_tile_bytes_rt(e.ggml_type)) : e.nbytes;
                df_gpu_bytes += align256(bsz);
                if (can_p && e.nbytes > df_max_raw) df_max_raw = e.nbytes;
            }
            std::sort(df_gpu_names.begin(), df_gpu_names.end());
            CUDA_CHECK(cudaMalloc(&d_df_slab, df_gpu_bytes));
            uint8_t* d_df_tmp = nullptr;
            if (df_max_raw > 0) CUDA_CHECK(cudaMalloc(&d_df_tmp, df_max_raw));
            std::unordered_map<std::string, uint8_t*> df_ptrs;
            std::unordered_map<std::string, bool> df_packed;
            std::vector<uint8_t> hbuf;
            size_t cur = 0;
            for (const auto& name : df_gpu_names) {
                const auto& e = df.entry(name);
                if (hbuf.size() < e.nbytes) hbuf.resize(e.nbytes);
                df.read_tensor_host(name, hbuf.data());
                bool can_p = (e.ggml_type == GGML_TYPE_Q4_0 || e.ggml_type == GGML_TYPE_Q8_0)
                           && e.ndim == 2 && (e.shape[0] % 16 == 0) && (e.shape[1] % 32 == 0);
                if (can_p) {
                    CUDA_CHECK(cudaMemcpy(d_df_tmp, hbuf.data(), e.nbytes, cudaMemcpyHostToDevice));
                    int N = (int)e.shape[0], K = (int)e.shape[1];
                    size_t rb = e.nbytes / (size_t)N;
                    int total_w = (N >> 4) * (K >> 5);
                    if (e.ggml_type == GGML_TYPE_Q4_0) k_repack_to_s8tc<GGML_TYPE_Q4_0><<<(total_w + 3) / 4, 128, 0, stream>>>(d_df_tmp, d_df_slab + cur, N, K, rb);
                    else                               k_repack_to_s8tc<GGML_TYPE_Q8_0><<<(total_w + 3) / 4, 128, 0, stream>>>(d_df_tmp, d_df_slab + cur, N, K, rb);
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    df_ptrs[name] = d_df_slab + cur;
                    df_packed[name] = true;
                    cur += align256((size_t)(N >> 4) * (size_t)(K >> 5) * s8tc_tile_bytes_rt(e.ggml_type));
                } else {
                    CUDA_CHECK(cudaMemcpy(d_df_slab + cur, hbuf.data(), e.nbytes, cudaMemcpyHostToDevice));
                    df_ptrs[name] = d_df_slab + cur;
                    df_packed[name] = false;
                    cur += align256(e.nbytes);
                }
            }
            if (d_df_tmp) CUDA_CHECK(cudaFree(d_df_tmp));
            // pred_cb + succ_cb in zero-copy UVA pinned RAM (0 MiB VRAM!)
            const auto& ep = df.entry("sel.pred_cb");
            const auto& es = df.entry("sel.succ_cb");
#ifdef _WIN32
            const void *dev_p_cb = nullptr, *dev_s_cb = nullptr;
            if (win_df_pred_mmap.open_and_pin(dflash_path, ep.offset, ep.nbytes, &dev_p_cb) &&
                win_df_succ_mmap.open_and_pin(dflash_path, es.offset, es.nbytes, &dev_s_cb)) {
                d_df_pred_cb = reinterpret_cast<const __nv_bfloat16*>(dev_p_cb);
                d_df_succ_cb = reinterpret_cast<const __nv_bfloat16*>(dev_s_cb);
            } else {
                win_df_pred_mmap.close();
                win_df_succ_mmap.close();
#else
            {
#endif
                size_t cb_tot = align256(ep.nbytes) + align256(es.nbytes);
                CUDA_CHECK(cudaHostAlloc(&h_df_cb_uva, cb_tot, cudaHostAllocMapped));
                df.read_tensor_host("sel.pred_cb", h_df_cb_uva);
                df.read_tensor_host("sel.succ_cb", h_df_cb_uva + align256(ep.nbytes));
                void* dev_cb = nullptr;
                CUDA_CHECK(cudaHostGetDevicePointer(&dev_cb, h_df_cb_uva, 0));
                d_df_pred_cb = reinterpret_cast<const __nv_bfloat16*>(dev_cb);
                d_df_succ_cb = reinterpret_cast<const __nv_bfloat16*>(reinterpret_cast<uint8_t*>(dev_cb) + align256(ep.nbytes));
            }

            auto df_mat = [&](const std::string& name) -> GMat {
                const auto& e = df.entry(name);
                GMat m; m.ptr = df_ptrs.at(name); m.gtype = e.ggml_type;
                m.N = (int)e.shape[0]; m.K = (e.ndim >= 2) ? (int)e.shape[1] : 1;
                m.nbytes = e.nbytes; m.row_bytes = e.nbytes / (size_t)m.N;
                m.is_s8tc = df_packed[name];
                return m;
            };
            df_fc        = df_mat("fc");
            df_hnorm     = reinterpret_cast<const __nv_bfloat16*>(df_ptrs.at("hidden_norm"));
            df_norm      = reinterpret_cast<const __nv_bfloat16*>(df_ptrs.at("norm"));
            df_sel_hproj = reinterpret_cast<const __nv_bfloat16*>(df_ptrs.at("sel.hproj"));
            for (int l = 0; l < DF_NUM_LAYERS; ++l) {
                std::string dp = "D" + std::to_string(l) + ".";
                auto& dl = df_layers[l];
                dl.in_norm    = reinterpret_cast<const __nv_bfloat16*>(df_ptrs.at(dp + "in_norm"));
                dl.post_norm  = reinterpret_cast<const __nv_bfloat16*>(df_ptrs.at(dp + "post_norm"));
                dl.q_norm     = reinterpret_cast<const __nv_bfloat16*>(df_ptrs.at(dp + "q_norm"));
                dl.k_norm     = reinterpret_cast<const __nv_bfloat16*>(df_ptrs.at(dp + "k_norm"));
                dl.qkv        = df_mat(dp + "qkv");
                dl.o          = df_mat(dp + "o");
                dl.gu         = df_mat(dp + "gu");
                dl.dn         = df_mat(dp + "dn");
                dl.aconv_base = reinterpret_cast<const __nv_bfloat16*>(df_ptrs.at(dp + "aconv.base"));
                dl.aconv_proj = reinterpret_cast<const __nv_bfloat16*>(df_ptrs.at(dp + "aconv.proj"));
                dl.mconv_base = reinterpret_cast<const __nv_bfloat16*>(df_ptrs.at(dp + "mconv.base"));
                dl.mconv_proj = reinterpret_cast<const __nv_bfloat16*>(df_ptrs.at(dp + "mconv.proj"));
            }
            df.close();
            has_dflash = true;
            printf("Loaded DFlash2 drafter (%.1f MiB VRAM + 0-VRAM UVA codebooks)\n", df_gpu_bytes / 1048576.0);
        }

        // 3. Load optional Control Vector (--cvec)
        if (!cvec_path.empty()) {
            Q4IQFile cf;
            cf.open(cvec_path);
            std::vector<float> dirs(NUM_LAYERS * HIDDEN_SIZE);
            cf.read_tensor_host("cvec.dirs", dirs.data());
            cf.read_tensor_host("cvec.scales", h_cvec_scales);
            CUDA_CHECK(cudaMalloc(&d_cvec_dirs, dirs.size() * sizeof(float)));
            CUDA_CHECK(cudaMemcpy(d_cvec_dirs, dirs.data(), dirs.size() * sizeof(float), cudaMemcpyHostToDevice));
            cf.close();
            has_cvec = true;
            printf("Loaded refusal control vector (%s, scale=%.2f)\n", cvec_path.c_str(), cvec_scale_mult);
        }

        // 4. Load PLE IQ4_NL table (11.52 GB) into zero-copy UVA pinned host RAM!
        {
            double tp = now_sec();
            uint64_t ple_bytes = 0;
            uint64_t ple_off = find_gguf_first_tensor_offset(ple_gguf_path, ple_bytes);
#ifdef _WIN32
            const void* dev_mapped = nullptr;
            if (win_ple_mmap.open_and_pin(ple_gguf_path, ple_off, ple_bytes, &dev_mapped)) {
                d_ple_tbl = reinterpret_cast<const block_iq4_nl*>(dev_mapped);
                printf("Loaded PLE IQ4_NL table (%.2f GiB) via zero-copy UVA mmap in %.2fs\n",
                       ple_bytes / 1073741824.0, now_sec() - tp);
            } else
#endif
            {
                if (!alloc_numa_interleaved_mapped(&h_ple_uva, ple_bytes)) {
                    fprintf(stderr, "ERROR: Failed to allocate pinned PLE buffer (%.2f GiB)\n", ple_bytes / 1073741824.0);
                    std::exit(1);
                }
                FILE* pf = fopen(ple_gguf_path.c_str(), "rb");
                fseeko(pf, (int64_t)ple_off, SEEK_SET);
                size_t done = 0;
                while (done < ple_bytes) {
                    size_t chunk = std::min<size_t>(ple_bytes - done, 256ULL << 20);
                    size_t got = fread(h_ple_uva + done, 1, chunk, pf);
                    if (got == 0) { fprintf(stderr, "Short PLE read\n"); std::exit(1); }
                    done += got;
                }
                fclose(pf);
                void* dev_p = nullptr;
                CUDA_CHECK(cudaHostGetDevicePointer(&dev_p, h_ple_uva, 0));
                d_ple_tbl = reinterpret_cast<const block_iq4_nl*>(dev_p);
                printf("Loaded PLE IQ4_NL table (%.2f GiB) into zero-copy UVA RAM in %.2fs\n",
                       ple_bytes / 1073741824.0, now_sec() - tp);
            }
        }

        // 5. Auto-select highest-precision KV mode & allocate states + KV + scratch!
        max_seq = req_max_seq;
        max_groups = (max_seq + 3) / 4;
        if (req_kv_mode >= 0) {
            kv_mode = req_kv_mode;
        } else if (dynamic_ctx) {
            kv_mode = 1; // INT8 default in dynamic mode (near-lossless + huge VRAM/RAM/SSD capacity)
        } else {
            // Auto: pick BF16 <= 64K if >=20GB, else INT8 if fits with 100% experts (or <=128K on 12GB), else INT4!
            if (eff_total_b >= (20ULL << 30)) {
                if (max_seq <= 65536) kv_mode = 0;
                else if (max_seq <= 524544) kv_mode = 1;
                else kv_mode = 2;
            } else if (eff_total_b >= (10ULL << 30)) {
                kv_mode = (max_seq <= 131072) ? 1 : 2;
            } else {
                kv_mode = (max_seq <= 32768) ? 1 : 2; // 8 GB GPU tier: INT8 up to 32K, INT4 above 32K
            }
        }
        allocate_states_and_scratch(!disable_wy && eff_total_b >= (7ULL << 30), eff_total_b < (20ULL << 30));

        // 6. Auto-Resident Expert Placement (100% VRAM on >=16GB; Wave 9 Hybrid CPU+GPU + Adaptive Cache + DMA Prefill on <=12GB!)
        // In --dynamic-ctx mode, reserve Tier 0 KV VRAM + 32 MiB headroom BEFORE computing avail_for_exp
        // so MoE expert placement never starves Tier 0 KV!
        size_t kv_vram_budget_bytes = 0;
        size_t kv_reserve_bytes = 0;
        if (dynamic_ctx) {
            int eff_kv_vram_mb = kv_vram_mb;
            if (eff_kv_vram_mb < 0) {
                if (eff_total_b >= (20ULL << 30))      eff_kv_vram_mb = 2048;
                else if (eff_total_b >= (14ULL << 30)) eff_kv_vram_mb = 512;
                else                                   eff_kv_vram_mb = 256;
            }
            kv_vram_budget_bytes = (size_t)eff_kv_vram_mb << 20;
            kv_reserve_bytes = kv_vram_budget_bytes + (32ULL << 20);
        }
        CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
        size_t avail_for_exp = 0;
        size_t base_res_mb = (size_t)((eff_total_b < (10ULL << 30) && vram_reserve_mb == 384) ? 224 : vram_reserve_mb);
        size_t res_b = (base_res_mb << 20) + kv_reserve_bytes;
        if (force_vram_mb > 0) {
            size_t used_now = total_b - free_b;
            size_t cap_b = (size_t)force_vram_mb << 20;
            avail_for_exp = (cap_b > used_now + res_b) ? (cap_b - used_now - res_b) : 0;
        } else {
            avail_for_exp = (free_b > res_b) ? (free_b - res_b) : 0;
        }

        // Check whether all experts fit in VRAM; if not and all layers support Hybrid CPU+DMA, enable Wave 9 Hybrid Offload!
        auto gtype_supports_hybrid = [](uint32_t gt) -> bool {
            return gtype_supports_moe_stile(gt) || gtype_supports_moe_s8tc(gt);
        };
        size_t all_exp_aligned_bytes = 0, max_bsz_a = 0;
        bool all_hybrid = true;
        for (int l = 0; l < NUM_LAYERS; ++l) {
            size_t bsz_a = align256(layers[l].blob_bytes);
            all_exp_aligned_bytes += (size_t)NUM_EXPERTS * bsz_a;
            if (bsz_a > max_bsz_a) max_bsz_a = bsz_a;
            if (!gtype_supports_hybrid(layers[l].gu_type) || !gtype_supports_hybrid(layers[l].dn_type)) {
                all_hybrid = false;
            }
        }
        bool want_hybrid = (all_exp_aligned_bytes > avail_for_exp) && all_hybrid;
        size_t stage_reserve = want_hybrid ? (2ULL * PF_STAGE_CAP * max_bsz_a + (4ULL << 20)) : 0ULL;
        if (want_hybrid && avail_for_exp > stage_reserve + (256ULL << 20)) {
            avail_for_exp -= stage_reserve;
        } else {
            want_hybrid = false;
        }

        // Build priority order of (layer, expert) from Q4EP measured histogram if present!
        std::vector<std::pair<int, int>> order;
        order.reserve(NUM_LAYERS * NUM_EXPERTS);
        std::vector<uint32_t> prof_cnts(NUM_LAYERS * NUM_EXPERTS, 0);
        bool loaded_prof = false;
        if (!exp_prof_path.empty()) {
            FILE* ef = fopen(exp_prof_path.c_str(), "rb");
            if (ef) {
                uint32_t magic = 0;
                if (fread(&magic, 4, 1, ef) == 1 && magic == 0x50453451u) { // "Q4EP"
                    if (fread(prof_cnts.data(), 4, prof_cnts.size(), ef) == prof_cnts.size()) {
                        std::vector<std::pair<uint32_t, int>> ranked;
                        ranked.reserve(prof_cnts.size());
                        for (int idx = 0; idx < NUM_LAYERS * NUM_EXPERTS; ++idx) {
                            ranked.push_back({prof_cnts[idx], idx});
                        }
                        std::stable_sort(ranked.begin(), ranked.end(),
                            [](const auto& a, const auto& b){ return a.first > b.first; });
                        for (const auto& r : ranked) order.push_back({r.second / NUM_EXPERTS, r.second % NUM_EXPERTS});
                        loaded_prof = true;
                    }
                }
                fclose(ef);
            }
        }
        if (!loaded_prof) {
            order.clear();
            for (int e = 0; e < NUM_EXPERTS; ++e)
                for (int l = 0; l < NUM_LAYERS; ++l)
                    order.push_back({l, e});
        }

        // Partition experts into VRAM vs Host RAM
        std::vector<bool> in_vram(NUM_LAYERS * NUM_EXPERTS, false);
        size_t vram_exp_bytes = 0, uva_exp_bytes = 0;
        vram_experts = 0;
        for (const auto& le : order) {
            size_t bsz = align256(layers[le.first].blob_bytes);
            if (vram_exp_bytes + bsz <= avail_for_exp) {
                in_vram[le.first * 256 + le.second] = true;
                vram_exp_bytes += bsz;
                vram_experts++;
            } else {
                uva_exp_bytes += bsz;
            }
        }

        double te = now_sec();
        // Allocate host-mapped UVA/hybrid expert buffer BEFORE the large VRAM expert slab so
        // Windows WDDM does not starve GART/page-table mappings after VRAM reaches ~98%.
        if (want_hybrid) {
            // NUMA-interleaved pinned host allocation for ALL experts (4x higher RAM BW on multi-NUMA EPYC, 0 D2H on eviction!)
            if (alloc_numa_interleaved_mapped(&h_exp_all, all_exp_aligned_bytes)) {
                hybrid_offload = true;
                void* dp = nullptr;
                CUDA_CHECK(cudaHostGetDevicePointer(&dp, h_exp_all, 0));
                d_exp_uva_dev = reinterpret_cast<uint8_t*>(dp);
            } else {
                // Low host RAM fallback -> standard static UVA
                cudaGetLastError();
                want_hybrid = false;
            }
        }
        if (!hybrid_offload && uva_exp_bytes > 0) {
            CUDA_CHECK(cudaHostAlloc(&h_exp_uva, uva_exp_bytes, cudaHostAllocMapped));
            void* dp = nullptr;
            CUDA_CHECK(cudaHostGetDevicePointer(&dp, h_exp_uva, 0));
            d_exp_uva_dev = reinterpret_cast<uint8_t*>(dp);
        }
        if (vram_exp_bytes > 0) CUDA_CHECK(cudaMalloc(&d_exp_vram, vram_exp_bytes));

        // Seed initial EMA scores from profile for Adaptive VRAM Expert Cache
        uint32_t max_pc = 1;
        for (auto c : prof_cnts) if (c > max_pc) max_pc = c;
        for (int idx = 0; idx < NUM_LAYERS * NUM_EXPERTS; ++idx) {
            exp_vram_slot[idx] = -1;
            h_exp_in_vram[idx] = in_vram[idx] ? 1 : 0;
            exp_ema[idx] = loaded_prof ? (0.3f + 2.5f * ((float)prof_cnts[idx] / (float)max_pc)) : 0.5f;
        }
        if (hybrid_offload) {
            slot_owner.assign(vram_experts, -1);
            slot_byte_off.assign(vram_experts, 0);
            slot_cap.assign(vram_experts, 0);
        }

        size_t v_cur = 0, u_cur = 0, all_cur = 0;
        int slot_cur = 0;
        std::vector<uint8_t> layer_buf;
        for (int l = 0; l < NUM_LAYERS; ++l) {
            std::string bname = "L" + std::to_string(l) + ".moe.blobs";
            const auto& e_ent = mf.entry(bname);
            if (layer_buf.size() < e_ent.nbytes) layer_buf.resize(e_ent.nbytes);
            mf.read_tensor_host(bname, layer_buf.data());
            size_t bsz = layers[l].blob_bytes;
            size_t bsz_a = align256(bsz);
            uint32_t l_gu_t = layers[l].gu_type;
            uint32_t l_dn_t = layers[l].dn_type;
            bool rp_gu = gtype_supports_moe_stile(l_gu_t);
            bool rp_dn = gtype_supports_moe_stile(l_dn_t);
            if (rp_gu || rp_dn) {
                const size_t up_off_l = layers[l].up_off;
                const size_t dn_off_l = layers[l].dn_off;
                auto worker = [&](int e0, int e1) {
                    for (int e = e0; e < e1; ++e) {
                        uint8_t* ptr = layer_buf.data() + (size_t)e * bsz;
                        if (rp_gu) {
                            repack_moe_matrix_to_stile_host(l_gu_t, ptr,            MOE_INTER,   HIDDEN_SIZE);
                            repack_moe_matrix_to_stile_host(l_gu_t, ptr + up_off_l, MOE_INTER,   HIDDEN_SIZE);
                        }
                        if (rp_dn) {
                            repack_moe_matrix_to_stile_host(l_dn_t, ptr + dn_off_l, HIDDEN_SIZE, MOE_INTER);
                        }
                    }
                };
                std::thread t0(worker,   0,  64);
                std::thread t1(worker,  64, 128);
                std::thread t2(worker, 128, 192);
                worker(192, 256);
                t0.join(); t1.join(); t2.join();
            }
            const uint8_t* h_ptrs[NUM_EXPERTS];
            for (int e = 0; e < NUM_EXPERTS; ++e) {
                const int idx = l * NUM_EXPERTS + e;
                const uint8_t* src = layer_buf.data() + (size_t)e * bsz;
                exp_blob_size[idx] = bsz;
                if (hybrid_offload) {
                    memcpy(h_exp_all + all_cur, src, bsz);
                    h_exp_host_ptrs[idx] = h_exp_all + all_cur;
                    if (in_vram[idx]) {
                        CUDA_CHECK(cudaMemcpy(d_exp_vram + v_cur, src, bsz, cudaMemcpyHostToDevice));
                        h_ptrs[e] = d_exp_vram + v_cur;
                        exp_vram_slot[idx] = slot_cur;
                        slot_owner[slot_cur] = idx;
                        slot_byte_off[slot_cur] = v_cur;
                        slot_cap[slot_cur] = bsz_a;
                        slot_cur++;
                        v_cur += bsz_a;
                    } else {
                        h_ptrs[e] = d_exp_uva_dev + all_cur;
                    }
                    h_ptrs_mirror[l][e] = h_ptrs[e];
                    all_cur += bsz_a;
                } else if (in_vram[idx]) {
                    CUDA_CHECK(cudaMemcpy(d_exp_vram + v_cur, src, bsz, cudaMemcpyHostToDevice));
                    h_ptrs[e] = d_exp_vram + v_cur;
                    v_cur += bsz_a;
                } else {
                    memcpy(h_exp_uva + u_cur, src, bsz);
                    h_ptrs[e] = d_exp_uva_dev + u_cur;
                    u_cur += bsz_a;
                }
            }
            CUDA_CHECK(cudaMalloc(&layers[l].d_exp_ptrs, NUM_EXPERTS * sizeof(uint8_t*)));
            CUDA_CHECK(cudaMemcpy(layers[l].d_exp_ptrs, h_ptrs, NUM_EXPERTS * sizeof(uint8_t*), cudaMemcpyHostToDevice));
        }
        mf.close();

        if (dynamic_ctx) {
            ElasticKvConfig cfg;
            cfg.kv_mode = kv_mode;
            cfg.num_layers = NUM_QSA_LAYERS;
            cfg.max_virtual_seq = max_seq;
            cfg.vram_budget_bytes = kv_vram_budget_bytes;
            if (kv_ram_mb < 0) {
                size_t free_ram = ElasticKvManager::query_free_ram_bytes();
                size_t half_ram = free_ram / 2;
                size_t max_auto = 16384ULL << 20;
                cfg.ram_budget_bytes = std::min(half_ram, max_auto);
            } else {
                cfg.ram_budget_bytes = (size_t)kv_ram_mb << 20;
            }
            cfg.ssd_dir = kv_ssd_dir;
            if (!kv_ssd_dir.empty()) {
                int eff_ssd_mb = (kv_ssd_mb > 0) ? kv_ssd_mb : 32768;
                cfg.ssd_budget_bytes = (size_t)eff_ssd_mb << 20;
            } else {
                cfg.ssd_budget_bytes = 0;
            }
            cfg.trim_idle = kv_trim_idle;
            if (!kv_mgr.init(cfg)) {
                fprintf(stderr, "ERROR: ElasticKvManager::init() failed!\n");
                std::exit(1);
            }
            printf("ElasticKV enabled: kv=%s virtual_ceiling=%d max_capacity=%d tok | budgets: VRAM=%.0f MiB, RAM=%.0f MiB, SSD=%.0f MiB%s\n",
                   (kv_mode == 0) ? "BF16" : (kv_mode == 1 ? "INT8" : "INT4"),
                   kv_mgr.max_virtual_seq(), kv_mgr.max_total_tokens(),
                   cfg.vram_budget_bytes / 1048576.0,
                   cfg.ram_budget_bytes / 1048576.0,
                   cfg.ssd_budget_bytes / 1048576.0,
                   cfg.ssd_dir.empty() ? "" : (" (" + cfg.ssd_dir + ")").c_str());
        }
        if (hybrid_offload) {
            CUDA_CHECK(cudaMalloc(&d_exp_in_vram,   NUM_LAYERS * NUM_EXPERTS * sizeof(uint8_t)));
            CUDA_CHECK(cudaMemcpy(d_exp_in_vram, h_exp_in_vram, NUM_LAYERS * NUM_EXPERTS, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&d_step_exp_hits, NUM_LAYERS * NUM_EXPERTS * sizeof(int32_t)));
            CUDA_CHECK(cudaMemset(d_step_exp_hits, 0, NUM_LAYERS * NUM_EXPERTS * sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&d_doorbell_seq,     sizeof(uint32_t)));
            CUDA_CHECK(cudaMalloc(&d_doorbell_exp_seq, 3 * sizeof(uint32_t)));
            CUDA_CHECK(cudaMemset(d_doorbell_seq,     0, sizeof(uint32_t)));
            CUDA_CHECK(cudaMemset(d_doorbell_exp_seq, 0, 3 * sizeof(uint32_t)));
            CUDA_CHECK(cudaMalloc(&d_dec_exp_ptrs,     NUM_EXPERTS * sizeof(uint8_t*)));
            CUDA_CHECK(cudaMalloc(&d_gpu_cold_ids,     PF_STAGE_CAP * sizeof(int)));
            cap_buckets.clear();
            for (int s = 0; s < vram_experts; ++s) {
                size_t cap = slot_cap[s];
                bool found = false;
                for (auto& b : cap_buckets) {
                    if (b.cap == cap) { b.slots.push_back(s); found = true; break; }
                }
                if (!found) {
                    CapBucket nb; nb.cap = cap; nb.slots.push_back(s);
                    cap_buckets.push_back(std::move(nb));
                }
            }
            CUDA_CHECK(cudaHostAlloc(&h_doorbell, sizeof(HybridMoEDoorbell), cudaHostAllocMapped));
            memset(h_doorbell, 0, sizeof(HybridMoEDoorbell));
            void* dp_db = nullptr;
            CUDA_CHECK(cudaHostGetDevicePointer(&dp_db, h_doorbell, 0));
            d_doorbell = reinterpret_cast<HybridMoEDoorbell*>(dp_db);

            for (int b = 0; b < 2; ++b) {
                CUDA_CHECK(cudaMalloc(&d_pf_stage[b],      (size_t)PF_STAGE_CAP * max_bsz_a));
                CUDA_CHECK(cudaMalloc(&d_pf_stage_ptrs[b], NUM_EXPERTS * sizeof(uint8_t*)));
                CUDA_CHECK(cudaHostAlloc(&h_pf_stage_ptrs[b], NUM_EXPERTS * sizeof(uint8_t*), cudaHostAllocDefault));
                memset(h_pf_stage_ptrs[b], 0, NUM_EXPERTS * sizeof(uint8_t*));
                CUDA_CHECK(cudaMalloc(&d_pf_tile_exp[b],   PF_TILE_CAP * sizeof(int)));
                CUDA_CHECK(cudaMalloc(&d_pf_tile_start[b], PF_TILE_CAP * sizeof(int)));
                CUDA_CHECK(cudaMalloc(&d_pf_tile_cnt[b],   PF_TILE_CAP * sizeof(int)));
                CUDA_CHECK(cudaMalloc(&d_pf_n_tiles[b],    sizeof(int)));
                CUDA_CHECK(cudaHostAlloc(&h_pf_tile_buf[b], (3 * PF_TILE_CAP + 1) * sizeof(int), cudaHostAllocDefault));
            }
            CUDA_CHECK(cudaHostAlloc(&h_pf_exp_off, 257 * sizeof(int), cudaHostAllocDefault));
            CUDA_CHECK(cudaHostAlloc(&h_pf_hot_buf, (3 * PF_TILE_CAP + 1) * sizeof(int), cudaHostAllocDefault));

            uint32_t gu_t[NUM_LAYERS], dn_t[NUM_LAYERS];
            size_t gu_rb[NUM_LAYERS], dn_rb[NUM_LAYERS], up_o[NUM_LAYERS], dn_o[NUM_LAYERS];
            for (int l = 0; l < NUM_LAYERS; ++l) {
                gu_t[l]  = layers[l].gu_type;      dn_t[l]  = layers[l].dn_type;
                gu_rb[l] = layers[l].gu_row_bytes; dn_rb[l] = layers[l].dn_row_bytes;
                up_o[l]  = layers[l].up_off;       dn_o[l]  = layers[l].dn_off;
            }
            int req_cpu = 0;
            if (const char* ev = std::getenv("QWEN4_CPU_THREADS")) req_cpu = std::atoi(ev);
            cpu_pool.start(h_doorbell, h_exp_host_ptrs, gu_t, dn_t, gu_rb, dn_rb, up_o, dn_o, req_cpu);
        }

        CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
        const char* kv_str = (kv_mode == 0) ? "BF16" : (kv_mode == 1 ? "INT8" : "INT4");
        printf("Experts resident: %d/%d (%.1f%% VRAM = %.2f GiB, %s RAM = %.2f GiB, profile=%s%s) loaded in %.2fs\n",
               vram_experts, total_experts, 100.0 * vram_experts / total_experts,
               vram_exp_bytes / 1073741824.0,
               hybrid_offload ? "Hybrid-CPU+DMA" : "UVA",
               (hybrid_offload ? all_exp_aligned_bytes : uva_exp_bytes) / 1073741824.0,
               loaded_prof ? "yes" : "round-robin",
               hybrid_offload ? (cpu_pool.use_avx2 ? ", AVX2+AdaptCache" : ", Scalar+AdaptCache") : "",
               now_sec() - te);
        if (hybrid_offload) {
            printf("Wave 9 Hybrid Offload ON: %d CPU threads (%s) + %d-slot Adaptive VRAM Cache + 2x%d DMA Prefill Staging\n",
                   cpu_pool.n_threads, cpu_pool.use_avx2 ? "AVX2+FMA exact-INT8" : "scalar", vram_experts, PF_STAGE_CAP);
        }
        printf("Ready! max_seq=%d%s (%s KV, QSA-Top2048 INT8-TC) | VRAM used: %.2f / %.2f GiB (%.2f GiB free)\n",
               effective_max_seq(), dynamic_ctx ? " [dynamic]" : "", kv_str,
               (total_b - free_b) / 1073741824.0, total_b / 1073741824.0, free_b / 1073741824.0);

        // Warm up cuBLAS BF16-TC + FP16-TC kernels during init() so the very first cold prefill pays ZERO JIT overhead!
        {
            float al = 1.0f, be = 0.0f;
            half al16 = __float2half(1.0f), be16 = __float2half(0.0f);
            int wb = pf_chunk;
            CUBLAS_CHECK(cublasGemmEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N, 264, wb, 8192, &al,
                d_pf_W_bf16, CUDA_R_16BF, 8192, d_normed, CUDA_R_16BF, 8192, &be,
                d_hc_down_inj_f32, CUDA_R_32F, 264, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            CUBLAS_CHECK(cublasGemmEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N, 12288, wb, 2048, &al,
                d_pf_W_bf16, CUDA_R_16BF, 2048, d_mixed, CUDA_R_16BF, 2048, &be,
                d_gdn_qkvz, CUDA_R_16BF, 12288, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            if (d_pf_A_f16 != nullptr) {
                CUBLAS_CHECK(cublasGemmEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N, 12288, wb, 2048, &al16,
                    d_pf_W_bf16, CUDA_R_16F, 2048, d_pf_A_f16, CUDA_R_16F, 2048, &be16,
                    d_gdn_qkvz, CUDA_R_16F, 12288, CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            }
            CUDA_CHECK(cudaStreamSynchronize(stream));
        }

        prefix_cache.init(prefix_cache_slots, has_dflash);
        reset_state();
        capture_graphs();
#ifdef _WIN32
        {
            size_t post_free = 0, post_total = 0;
            if (cudaMemGetInfo(&post_free, &post_total) == cudaSuccess) {
                if (post_free < (192ULL << 20)) {
                    printf("  [WDDM-WARN] Only %.2f GiB VRAM free after graph capture (reserve=%d MiB); Windows WDDM may silently page VRAM!\n"
                           "              Consider increasing --vram-reserve-mb (e.g. %d) or reducing --kv-vram-mb.\n",
                           post_free / 1073741824.0, vram_reserve_mb, vram_reserve_mb + 256);
                }
            }
        }
#endif
    }

    void allocate_states_and_scratch(bool enable_wy, bool use_phase_alias = false) {
        CUDA_CHECK(cudaMalloc(&d_ple_prev, 2 * sizeof(int64_t)));
        CUDA_CHECK(cudaMalloc(&d_ple_conv_state, 9 * HC_DIM * sizeof(__nv_bfloat16)));
        for (int i = 0; i < 30; ++i) {
            CUDA_CHECK(cudaMalloc(&d_gdn_state[i],     32 * 128 * 128 * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_gdn_conv_state[i], 3 * GDN_QKV_DIM * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_gdn_preconv[i],    (size_t)max_verify_T * GDN_QKV_DIM * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_gdn_ba_save[i],    (size_t)max_verify_T * 64 * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_gdn_qkvz_save[i],  (size_t)max_verify_T * 12288 * sizeof(__nv_bfloat16)));
        }
        CUDA_CHECK(cudaMalloc(&d_gdn_conv_ptrs, 30 * sizeof(float*)));
        CUDA_CHECK(cudaMalloc(&d_gdn_preconv_ptrs, 30 * sizeof(float*)));
        CUDA_CHECK(cudaMalloc(&d_gdn_qkvz_save_ptrs, 30 * sizeof(__nv_bfloat16*)));
        CUDA_CHECK(cudaMalloc(&d_gdn_ba_save_ptrs, 30 * sizeof(float*)));
        CUDA_CHECK(cudaMemcpy(d_gdn_conv_ptrs, d_gdn_conv_state, 30 * sizeof(float*), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_gdn_preconv_ptrs, d_gdn_preconv, 30 * sizeof(float*), cudaMemcpyHostToDevice));
        const float* h_neg_A[30];
        const float* h_dt_bias[30];
        for (int gi = 0; gi < 30; ++gi) {
            int l = gi + gi / 3;
            h_neg_A[gi]   = layers[l].gdn_neg_A;
            h_dt_bias[gi] = layers[l].gdn_dt_bias;
        }
        CUDA_CHECK(cudaMalloc(&d_gdn_neg_A_ptrs,     30 * sizeof(const float*)));
        CUDA_CHECK(cudaMalloc(&d_gdn_dt_bias_ptrs,   30 * sizeof(const float*)));
        CUDA_CHECK(cudaMalloc(&d_gdn_state_ptrs,     30 * sizeof(float*)));
        CUDA_CHECK(cudaMemcpy(d_gdn_qkvz_save_ptrs, d_gdn_qkvz_save, 30 * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_gdn_ba_save_ptrs,   d_gdn_ba_save,   30 * sizeof(float*),         cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_gdn_neg_A_ptrs,     h_neg_A,         30 * sizeof(const float*),   cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_gdn_dt_bias_ptrs,   h_dt_bias,       30 * sizeof(const float*),   cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_gdn_state_ptrs,     d_gdn_state,     30 * sizeof(float*),         cudaMemcpyHostToDevice));

        // KV Cache (10 QSA layers)
        for (int q = 0; q < NUM_QSA_LAYERS; ++q) {
            if (!dynamic_ctx) {
                if (kv_mode == 0) {
                    size_t kb = (size_t)max_seq * 2 * 256 * sizeof(__nv_bfloat16);
                    CUDA_CHECK(cudaMalloc(&d_k_cache[q], kb));
                    CUDA_CHECK(cudaMalloc(&d_v_cache[q], kb));
                } else if (kv_mode == 1) {
                    size_t kb = (size_t)max_seq * 2 * 256 * sizeof(int8_t);
                    size_t sb = (size_t)max_seq * 2 * 8 * sizeof(half);
                    CUDA_CHECK(cudaMalloc(&d_k_cache[q], kb));
                    CUDA_CHECK(cudaMalloc(&d_v_cache[q], kb));
                    CUDA_CHECK(cudaMalloc(&d_k_scales[q], sb));
                    CUDA_CHECK(cudaMalloc(&d_v_scales[q], sb));
                } else {
                    size_t kb = (size_t)max_seq * 2 * 128 * sizeof(uint8_t);
                    size_t sb = (size_t)max_seq * 2 * 8 * sizeof(half);
                    CUDA_CHECK(cudaMalloc(&d_k_cache[q], kb));
                    CUDA_CHECK(cudaMalloc(&d_v_cache[q], kb));
                    CUDA_CHECK(cudaMalloc(&d_k_scales[q], sb));
                    CUDA_CHECK(cudaMalloc(&d_v_scales[q], sb));
                }
                CUDA_CHECK(cudaMalloc(&d_idx_k_grp[q], (size_t)max_groups * 128 * sizeof(int8_t)));
                CUDA_CHECK(cudaMalloc(&d_idx_k_sc[q],  (size_t)max_groups * sizeof(float)));
            }
            CUDA_CHECK(cudaMalloc(&d_idx_tail[q],  3 * 128 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_idx_raw_save[q], (size_t)max_verify_T * 128 * sizeof(__nv_bfloat16)));
        }

        if (has_dflash) {
            for (int l = 0; l < DF_NUM_LAYERS; ++l) {
                CUDA_CHECK(cudaMalloc(&d_df_k_cache[l], (size_t)DF_SLIDING_WIN * 2 * 128 * sizeof(__nv_bfloat16)));
                CUDA_CHECK(cudaMalloc(&d_df_v_cache[l], (size_t)DF_SLIDING_WIN * 2 * 128 * sizeof(__nv_bfloat16)));
            }
        }

        int C = pf_chunk;
        CUDA_CHECK(cudaMalloc(&d_tok_ids, C * sizeof(int64_t)));
        CUDA_CHECK(cudaMalloc(&d_out_ids, (size_t)max_verify_T * sizeof(int64_t)));
        CUDA_CHECK(cudaMalloc(&d_pos, sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_pos_commit, sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_df_ctx_len, sizeof(int)));
        CUDA_CHECK(cudaHostAlloc(&h_draft_blk,  128 * sizeof(int64_t), cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(&h_verify_ids, 128 * sizeof(int64_t), cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(&h_pos_io,     8 * sizeof(int),       cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(&h_anchor_io,  sizeof(int64_t),       cudaHostAllocDefault));

        int C_ex = std::max(max_verify_T, 64); // Exact-path Q8_1 buffers only used for B <= 64 (or max_verify_T)!
        CUDA_CHECK(cudaMalloc(&d_hyper,  (size_t)C * HC_DIM * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_normed, (size_t)C * HC_DIM * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_hc_down_inj_f32, (size_t)C * 264 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_hc_down, (size_t)C * 256 * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_mixed,   (size_t)C * HIDDEN_SIZE * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_inj_w,   (size_t)C * 4 * sizeof(float)));

        size_t exact_max_B = (size_t)C_ex;
        CUDA_CHECK(cudaMalloc(&d_q8_8192, exact_max_B * 256 * sizeof(block_q8_1)));
        CUDA_CHECK(cudaMalloc(&d_q8_256,  exact_max_B * 8   * sizeof(block_q8_1)));
        CUDA_CHECK(cudaMalloc(&d_q8_2048, (size_t)C * 64  * sizeof(block_q8_1)));
        CUDA_CHECK(cudaMalloc(&d_q8_4096, exact_max_B * 128 * sizeof(block_q8_1)));
        CUDA_CHECK(cudaMalloc(&d_q8_512,  exact_max_B * 16  * sizeof(block_q8_1)));
        // d_ple_emb stays dedicated so async Layer-0 PLE lookup on stream_aux never aliases Phase B/C/D/E!
        CUDA_CHECK(cudaMalloc(&d_ple_emb, (size_t)C * PLE_IN_DIM * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_block_out, (size_t)C * HIDDEN_SIZE * sizeof(__nv_bfloat16)));
        // Verify-only persistent d_ple_gvn (read by commit_verify_state_body after Layer 39); prefill aliases Phase A!
        CUDA_CHECK(cudaMalloc(&d_ple_gvn, (size_t)(use_phase_alias ? max_verify_T : C) * HC_DIM * sizeof(__nv_bfloat16)));

        // Score buffer: static allocates max_groups; dynamic starts at 1 MiB (4096g*64 when idx_batch64, else 16384g*16) and grows on demand!
        if (dynamic_ctx) {
            scores_cap_groups = std::min(max_groups, idx_batch64 ? 4096 : 16384);
            idx_batch = desired_idx_batch(scores_cap_groups);
            CUDA_CHECK(cudaHostAlloc(&h_topk_stage, (size_t)std::max(C, max_verify_T) * 512 * sizeof(int), cudaHostAllocDefault));
        } else {
            scores_cap_groups = max_groups;
            idx_batch = desired_idx_batch(scores_cap_groups);
        }
        scores_stride = qsa_idx_v2 ? (scores_cap_groups + 64) : scores_cap_groups;
        CUDA_CHECK(cudaMalloc(&d_qsa_scores, (size_t)idx_batch * scores_stride * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_topk_ids,      (size_t)C * 8 * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_topk_w,        (size_t)C * 8 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_exp_cnt,       256 * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_exp_off,       257 * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_act_exp,       256 * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_n_act,         sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_sorted_tok,    (size_t)C * 8 * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_sorted_slot,   (size_t)C * 8 * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_tile_exp,      PF_TILE_CAP * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_tile_start,    PF_TILE_CAP * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_tile_cnt,      PF_TILE_CAP * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_n_tiles,       sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_hc_part4,      (size_t)8 * exact_max_B * 260 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sk2_part,      (size_t)2 * exact_max_B * HIDDEN_SIZE * sizeof(float)));

        size_t max_part_slots = std::max<size_t>({(size_t)max_verify_T * 16 * 16, (size_t)C * 16 * 1, (size_t)8 * 16 * 32});
        int C_pad = ((C + 63) / 64) * 64;
        int n_ch_max = C_pad / 64;

        if (use_phase_alias) {
            // Wave 9/12.5: Alias 5 strictly disjoint per-phase slabs inside d_phase_union (d_ple_emb stays dedicated!)
            size_t szA = align256((size_t)C * HC_DIM * 2) * 5 + align256((size_t)C * HIDDEN_SIZE * 2);
            size_t szB = align256((size_t)C * 12288 * 2) + align256((size_t)C * 64 * 4) + align256((size_t)C * 4096 * 2);
            if (enable_wy) {
                szB += align256((size_t)32 * C_pad * 128 * 2) * 4
                     + align256((size_t)32 * n_ch_max * 64 * 64 * 2)
                     + align256((size_t)32 * n_ch_max * 4)
                     + align256((size_t)(n_ch_max + 1) * 3 * GDN_QKV_DIM * 4);
            }
            size_t szC = align256((size_t)C * 8192 * 2) + align256((size_t)C * 512 * 2) * 2
                       + align256((size_t)C * 640 * 2) + align256((size_t)C * 4096 * 2) * 3
                       + align256((size_t)C * 4 * 128) + align256((size_t)C * 4 * 4)
                       + align256((size_t)C * 512 * 4)
                       + align256(max_part_slots * 256 * 4) + align256(max_part_slots * 4) * 2;
            size_t szD = align256((size_t)C * 256 * 4) + align256((size_t)C * 8 * 16 * sizeof(block_q8_1))
                       + align256((size_t)C * 8 * HIDDEN_SIZE * 4)
                       + align256((size_t)C * 512 * 2) * 3 + align256((size_t)C * HIDDEN_SIZE * 2)
                       + align256((size_t)C * 4);
            size_t szE = align256((size_t)C * HC_DIM * 2);
            size_t union_sz = std::max({szA, szB, szC, szD, szE});
            CUDA_CHECK(cudaMalloc(&d_phase_union, union_sz));

            // Phase A (Layer 1 PLE)
            size_t o = 0;
            d_ple_k   = reinterpret_cast<__nv_bfloat16*>(d_phase_union + o); o += align256((size_t)C * HC_DIM * 2);
            d_ple_kn  = reinterpret_cast<__nv_bfloat16*>(d_phase_union + o); o += align256((size_t)C * HC_DIM * 2);
            d_ple_qn  = reinterpret_cast<__nv_bfloat16*>(d_phase_union + o); o += align256((size_t)C * HC_DIM * 2);
            d_ple_v      = reinterpret_cast<__nv_bfloat16*>(d_phase_union + o); o += align256((size_t)C * HIDDEN_SIZE * 2);
            d_ple_gv     = reinterpret_cast<__nv_bfloat16*>(d_phase_union + o); o += align256((size_t)C * HC_DIM * 2);
            d_ple_gvn_pf = reinterpret_cast<__nv_bfloat16*>(d_phase_union + o); o += align256((size_t)C * HC_DIM * 2);

            // Phase B (GDN + WY workspace)
            o = 0;
            d_gdn_qkvz   = reinterpret_cast<__nv_bfloat16*>(d_phase_union + o); o += align256((size_t)C * 12288 * 2);
            d_gdn_ba_f32 = reinterpret_cast<float*>(d_phase_union + o);         o += align256((size_t)C * 64 * 4);
            d_gdn_core   = reinterpret_cast<__nv_bfloat16*>(d_phase_union + o); o += align256((size_t)C * 4096 * 2);
            if (enable_wy) {
                d_wy_W     = reinterpret_cast<__nv_bfloat16*>(d_phase_union + o); o += align256((size_t)32 * C_pad * 128 * 2);
                d_wy_U     = reinterpret_cast<__nv_bfloat16*>(d_phase_union + o); o += align256((size_t)32 * C_pad * 128 * 2);
                d_wy_Q     = reinterpret_cast<__nv_bfloat16*>(d_phase_union + o); o += align256((size_t)32 * C_pad * 128 * 2);
                d_wy_K     = reinterpret_cast<__nv_bfloat16*>(d_phase_union + o); o += align256((size_t)32 * C_pad * 128 * 2);
                d_wy_Mqk   = reinterpret_cast<__nv_bfloat16*>(d_phase_union + o); o += align256((size_t)32 * n_ch_max * 64 * 64 * 2);
                d_wy_Glast = reinterpret_cast<float*>(d_phase_union + o);         o += align256((size_t)32 * n_ch_max * 4);
                d_wy_halo  = reinterpret_cast<float*>(d_phase_union + o);         o += align256((size_t)(n_ch_max + 1) * 3 * GDN_QKV_DIM * 4);
            }

            // Phase C (QSA Attention + DFlash2 Split-KV part_O)
            o = 0;
            d_q_raw    = reinterpret_cast<__nv_bfloat16*>(d_phase_union + o); o += align256((size_t)C * 8192 * 2);
            d_k_raw    = reinterpret_cast<__nv_bfloat16*>(d_phase_union + o); o += align256((size_t)C * 512 * 2);
            d_v_raw    = reinterpret_cast<__nv_bfloat16*>(d_phase_union + o); o += align256((size_t)C * 512 * 2);
            d_idx_qk   = reinterpret_cast<__nv_bfloat16*>(d_phase_union + o); o += align256((size_t)C * 640 * 2);
            d_q_rot    = reinterpret_cast<__nv_bfloat16*>(d_phase_union + o); o += align256((size_t)C * 4096 * 2);
            d_q_gate   = reinterpret_cast<__nv_bfloat16*>(d_phase_union + o); o += align256((size_t)C * 4096 * 2);
            d_attn_out = reinterpret_cast<__nv_bfloat16*>(d_phase_union + o); o += align256((size_t)C * 4096 * 2);
            d_idx_q_s8 = reinterpret_cast<int8_t*>(d_phase_union + o);        o += align256((size_t)C * 4 * 128);
            d_idx_q_sc = reinterpret_cast<float*>(d_phase_union + o);         o += align256((size_t)C * 4 * 4);
            d_qsa_topk = reinterpret_cast<int*>(d_phase_union + o);           o += align256((size_t)C * 512 * 4);
            d_part_O   = reinterpret_cast<float*>(d_phase_union + o);         o += align256(max_part_slots * 256 * 4);
            d_part_m   = reinterpret_cast<float*>(d_phase_union + o);         o += align256(max_part_slots * 4);
            d_part_l   = reinterpret_cast<float*>(d_phase_union + o);         o += align256(max_part_slots * 4);

            // Phase D (MoE + Shared Expert running in parallel)
            o = 0;
            d_router_logits = reinterpret_cast<float*>(d_phase_union + o);      o += align256((size_t)C * 256 * 4);
            d_moe_inter_q8  = reinterpret_cast<block_q8_1*>(d_phase_union + o); o += align256((size_t)C * 8 * 16 * sizeof(block_q8_1));
            d_moe_part8     = reinterpret_cast<float*>(d_phase_union + o);      o += align256((size_t)C * 8 * HIDDEN_SIZE * 4);
            d_sh_g          = reinterpret_cast<__nv_bfloat16*>(d_phase_union + o); o += align256((size_t)C * 512 * 2);
            d_sh_u          = reinterpret_cast<__nv_bfloat16*>(d_phase_union + o); o += align256((size_t)C * 512 * 2);
            d_sh_act        = reinterpret_cast<__nv_bfloat16*>(d_phase_union + o); o += align256((size_t)C * 512 * 2);
            d_sh_out        = reinterpret_cast<__nv_bfloat16*>(d_phase_union + o); o += align256((size_t)C * HIDDEN_SIZE * 2);
            d_sh_gate_f32   = reinterpret_cast<float*>(d_phase_union + o);      o += align256((size_t)C * 4);

            // Phase E (HC Up prefill scratch)
            d_hc_up = reinterpret_cast<__nv_bfloat16*>(d_phase_union);
        } else {
            CUDA_CHECK(cudaMalloc(&d_hc_up,   (size_t)C * HC_DIM * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_ple_k,   (size_t)C * HC_DIM * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_ple_kn,  (size_t)C * HC_DIM * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_ple_qn,  (size_t)C * HC_DIM * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_ple_v,   (size_t)C * HIDDEN_SIZE * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_ple_gv,  (size_t)C * HC_DIM * sizeof(__nv_bfloat16)));

            CUDA_CHECK(cudaMalloc(&d_gdn_qkvz,  (size_t)C * 12288 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_gdn_ba_f32,(size_t)C * 64 * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_gdn_core,  (size_t)C * 4096 * sizeof(__nv_bfloat16)));

            CUDA_CHECK(cudaMalloc(&d_q_raw,    (size_t)C * 8192 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_k_raw,    (size_t)C * 512 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_v_raw,    (size_t)C * 512 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_idx_qk,   (size_t)C * 640 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_q_rot,    (size_t)C * 4096 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_q_gate,   (size_t)C * 4096 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_attn_out, (size_t)C * 4096 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_idx_q_s8, (size_t)C * 4 * 128 * sizeof(int8_t)));
            CUDA_CHECK(cudaMalloc(&d_idx_q_sc, (size_t)C * 4 * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_qsa_topk, (size_t)C * 512 * sizeof(int)));
            CUDA_CHECK(cudaMalloc(&d_part_O, max_part_slots * 256 * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_part_m, max_part_slots * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_part_l, max_part_slots * sizeof(float)));

            CUDA_CHECK(cudaMalloc(&d_router_logits, (size_t)C * 256 * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_moe_inter_q8,  (size_t)C * 8 * 16 * sizeof(block_q8_1)));
            CUDA_CHECK(cudaMalloc(&d_moe_part8,     (size_t)C * 8 * HIDDEN_SIZE * sizeof(float)));

            CUDA_CHECK(cudaMalloc(&d_sh_g,        (size_t)C * 512 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_sh_u,        (size_t)C * 512 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_sh_act,      (size_t)C * 512 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_sh_out,      (size_t)C * HIDDEN_SIZE * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_sh_gate_f32, (size_t)C * sizeof(float)));

            if (enable_wy) {
                CUDA_CHECK(cudaMalloc(&d_wy_W,     (size_t)32 * C_pad * 128 * sizeof(__nv_bfloat16)));
                CUDA_CHECK(cudaMalloc(&d_wy_U,     (size_t)32 * C_pad * 128 * sizeof(__nv_bfloat16)));
                CUDA_CHECK(cudaMalloc(&d_wy_Q,     (size_t)32 * C_pad * 128 * sizeof(__nv_bfloat16)));
                CUDA_CHECK(cudaMalloc(&d_wy_K,     (size_t)32 * C_pad * 128 * sizeof(__nv_bfloat16)));
                CUDA_CHECK(cudaMalloc(&d_wy_Mqk,   (size_t)32 * n_ch_max * 64 * 64 * sizeof(__nv_bfloat16)));
                CUDA_CHECK(cudaMalloc(&d_wy_Glast, (size_t)32 * n_ch_max * sizeof(float)));
                CUDA_CHECK(cudaMalloc(&d_wy_halo,  (size_t)(n_ch_max + 1) * 3 * GDN_QKV_DIM * sizeof(float)));
            }
        }

        CUDA_CHECK(cudaMalloc(&d_lm_part_v, (size_t)max_verify_T * 512 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_lm_part_i, (size_t)max_verify_T * 512 * sizeof(int)));
        if (enable_sampling) {
            using namespace q4_sample;
            int sample_chunk = std::min(max_verify_T, 16); // <= 15.9 MiB even when max_verify_T=128!
            CUDA_CHECK(cudaMalloc(&d_sample_logits, (size_t)sample_chunk * VOCAB_SIZE * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_topk_part_v,   (size_t)max_verify_T * SAMPLE_TOPK_PARTS * SAMPLE_TOPK * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_topk_part_i,   (size_t)max_verify_T * SAMPLE_TOPK_PARTS * SAMPLE_TOPK * sizeof(int)));
            CUDA_CHECK(cudaMalloc(&d_topk_v,        (size_t)max_verify_T * SAMPLE_TOPK * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_topk_i,        (size_t)max_verify_T * SAMPLE_TOPK * sizeof(int)));
            CUDA_CHECK(cudaHostAlloc(&h_topk_v_pin, (size_t)max_verify_T * SAMPLE_TOPK * sizeof(float), cudaHostAllocDefault));
            CUDA_CHECK(cudaHostAlloc(&h_topk_i_pin, (size_t)max_verify_T * SAMPLE_TOPK * sizeof(int),   cudaHostAllocDefault));
        }

        // Prefill cuBLAS workspace: W [12288, 2048] = 48 MiB + A_f16 [C, 4096] = 8-16 MiB (for 114-TFLOPS FP16-TC!)
        CUDA_CHECK(cudaMalloc(&d_pf_W_bf16, (size_t)12288 * 2048 * sizeof(__nv_bfloat16)));
        if (enable_wy) CUDA_CHECK(cudaMalloc(&d_pf_A_f16, (size_t)C * 4096 * sizeof(half)));

        if (has_dflash) {
            CUDA_CHECK(cudaMalloc(&d_df_taps,     (size_t)C * 10240 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_df_ctx_h,    (size_t)C * 2048 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_df_ctx_kv,   (size_t)C * 512 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_df_x,        8 * 2048 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_df_xn,       8 * 2048 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_df_c1,       8 * 2048 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_df_coeffs,   8 * 512 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_df_qkv,      8 * 2560 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_df_attn,     8 * 2048 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_df_o,        8 * 2048 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_df_gu,       8 * 12288 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_df_dn,       8 * 2048 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_df_hproj,    8 * 256 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_df_q8_10240, (size_t)C_ex * 320 * sizeof(block_q8_1)));
            CUDA_CHECK(cudaMalloc(&d_df_q8_2048,  (size_t)C_ex * 64 * sizeof(block_q8_1)));
            CUDA_CHECK(cudaMalloc(&d_df_q8_6144,  8 * 192 * sizeof(block_q8_1)));
            int df_part_cap = std::max(DF_TOPK_BLOCKS_IQ, 512);
            CUDA_CHECK(cudaMalloc(&d_df_part_v,   7 * df_part_cap * 16 * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_df_part_i,   7 * df_part_cap * 16 * sizeof(int)));
            CUDA_CHECK(cudaMalloc(&d_df_top16_v,  7 * 16 * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_df_top16_i,  7 * 16 * sizeof(int64_t)));
            CUDA_CHECK(cudaMalloc(&d_df_anchor,   sizeof(int64_t)));
            CUDA_CHECK(cudaMalloc(&d_df_block,    8 * sizeof(int64_t)));
            CUDA_CHECK(cudaMalloc(&d_df_q_rot,    2 * 64 * 128 * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_df_k_draft,  8 * 2 * 128 * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_df_part_m,   2 * 64 * DF_ATTN_SPLITS * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_df_part_l,   2 * 64 * DF_ATTN_SPLITS * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_df_verify_len, sizeof(int)));
            CUDA_CHECK(cudaHostAlloc(&h_df_verify_len_pin, sizeof(int), cudaHostAllocDefault));
        }
        CUDA_CHECK(cudaMalloc(&d_tree, sizeof(TreeMeta)));
        CUDA_CHECK(cudaMemset(d_tree, 0, sizeof(TreeMeta)));
        CUDA_CHECK(cudaHostAlloc(&h_tree_io, sizeof(TreeMeta), cudaHostAllocDefault));
        memset(h_tree_io, 0, sizeof(TreeMeta));
        CUDA_CHECK(cudaMalloc(&d_df_allow_tree, sizeof(int)));
        CUDA_CHECK(cudaMemset(d_df_allow_tree, 0, sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_kv_has_ram, sizeof(int)));
        CUDA_CHECK(cudaMemset(d_kv_has_ram, 0, sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_idx_has_ram, sizeof(int)));
        CUDA_CHECK(cudaMemset(d_idx_has_ram, 0, sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_tree_idx_k, 8 * 128 * sizeof(int8_t)));
        CUDA_CHECK(cudaMalloc(&d_tree_idx_sc, 8 * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_tree_idx_k, 0, 8 * 128 * sizeof(int8_t)));
        CUDA_CHECK(cudaMemset(d_tree_idx_sc, 0, 8 * sizeof(float)));
    }

    struct PoolGuard {
        HybridCpuMoEPool& pool;
        bool en;
        PoolGuard(HybridCpuMoEPool& p, bool enable) : pool(p), en(enable) {
            if (en) pool.set_active(true);
        }
        ~PoolGuard() {
            if (en) pool.set_active(false);
        }
    };

    // Wave 10.5: Zero-Thrash, Async-Overlapped Adaptive Dynamic VRAM Expert Cache Swapper!
    void maybe_adapt_vram_cache(int max_swaps, float decay, bool from_prefill, bool async_copy = false) {
        if (!hybrid_offload || vram_experts <= 0) return;
        if (adapt_dma_pending) {
            CUDA_CHECK(cudaStreamSynchronize(stream_copy));
            adapt_dma_pending = false;
        }
        const int total_e = NUM_LAYERS * NUM_EXPERTS;
        const int32_t* hits = nullptr;
        cudaStream_t cstream = async_copy ? stream_copy : stream;
        if (from_prefill) {
            hits = h_pf_prompt_hits;
        } else {
            CUDA_CHECK(cudaMemcpyAsync(h_step_exp_hits, d_step_exp_hits, total_e * sizeof(int32_t), cudaMemcpyDeviceToHost, cstream));
            CUDA_CHECK(cudaMemsetAsync(d_step_exp_hits, 0, total_e * sizeof(int32_t), cstream));
            CUDA_CHECK(cudaStreamSynchronize(cstream));
            hits = h_step_exp_hits;
        }

        // Update EMA scores & collect genuinely hot cold-candidates (prevent 1-hit PCIe thrashing!)
        float h_scale = 1.0f;
        int64_t tot_lookups = 0, vram_hits = 0;
        if (from_prefill) {
            int32_t max_h = 1;
            for (int idx = 0; idx < total_e; ++idx) if (hits[idx] > max_h) max_h = hits[idx];
            h_scale = 4.0f / (float)max_h;
        }
        const float min_admit_sc = from_prefill ? 0.50f : 0.0f;
        std::vector<std::pair<float, int>> cold_cands;
        cold_cands.reserve(256);
        for (int idx = 0; idx < total_e; ++idx) {
            int32_t h = hits[idx];
            if (!from_prefill && h > 0) {
                tot_lookups += h;
                if (exp_vram_slot[idx] >= 0) vram_hits += h;
            }
            float sc = exp_ema[idx] * decay + (float)h * h_scale;
            exp_ema[idx] = sc;
            if (exp_vram_slot[idx] < 0 && h > 0 && sc >= min_admit_sc) {
                cold_cands.push_back({sc, idx});
            }
        }
        if (cold_cands.empty()) return;
        int top_c = std::min((int)cold_cands.size(), max_swaps * 2);
        std::partial_sort(cold_cands.begin(), cold_cands.begin() + top_c, cold_cands.end(),
            [](const auto& a, const auto& b){ return a.first > b.first; });

        // Fast O(N) top-K coldest victims per precomputed size bucket (no unordered_map, no full sort!)
        std::vector<std::vector<std::pair<float, int>>> b_victims(cap_buckets.size());
        std::vector<size_t> b_cur(cap_buckets.size(), 0);
        for (size_t bi = 0; bi < cap_buckets.size(); ++bi) {
            const auto& slots = cap_buckets[bi].slots;
            auto& v = b_victims[bi];
            v.reserve(slots.size());
            for (int s : slots) v.push_back({exp_ema[slot_owner[s]], s});
            int k_need = std::min((int)v.size(), max_swaps);
            if (k_need > 0 && k_need < (int)v.size()) {
                std::nth_element(v.begin(), v.begin() + k_need, v.end(),
                    [](const auto& a, const auto& b){ return a.first < b.first; });
                v.resize(k_need);
            }
            std::sort(v.begin(), v.end(), [](const auto& a, const auto& b){ return a.first < b.first; });
        }

        bool layer_dirty[NUM_LAYERS]{};
        int swaps = 0;
        const float min_margin = from_prefill ? 0.25f : 0.45f;
        for (int ci = 0; ci < top_c && swaps < max_swaps; ++ci) {
            int c_idx = cold_cands[ci].second;
            float c_sc = cold_cands[ci].first;
            size_t need_bsz = align256(exp_blob_size[c_idx]);
            size_t bi = 0;
            for (; bi < cap_buckets.size(); ++bi) if (cap_buckets[bi].cap == need_bsz) break;
            if (bi >= cap_buckets.size()) continue;
            size_t& vi = b_cur[bi];
            if (vi >= b_victims[bi].size()) continue;
            int s = b_victims[bi][vi].second;
            int h_idx = slot_owner[s];
            if (c_sc < exp_ema[h_idx] + min_margin) continue;
            vi++;

            size_t bsz = exp_blob_size[c_idx];
            uint8_t* vptr = d_exp_vram + slot_byte_off[s];
            CUDA_CHECK(cudaMemcpyAsync(vptr, h_exp_host_ptrs[c_idx], bsz, cudaMemcpyHostToDevice, cstream));

            int hl = h_idx / NUM_EXPERTS, he = h_idx % NUM_EXPERTS;
            int cl = c_idx / NUM_EXPERTS, ce = c_idx % NUM_EXPERTS;
            exp_vram_slot[h_idx] = -1;
            h_exp_in_vram[h_idx] = 0;
            h_ptrs_mirror[hl][he] = d_exp_uva_dev + (size_t)(h_exp_host_ptrs[h_idx] - h_exp_all);
            layer_dirty[hl] = true;

            exp_vram_slot[c_idx] = s;
            slot_owner[s] = c_idx;
            h_exp_in_vram[c_idx] = 1;
            h_ptrs_mirror[cl][ce] = vptr;
            layer_dirty[cl] = true;
            swaps++;
        }

        if (swaps > 0) {
            CUDA_CHECK(cudaMemcpyAsync(d_exp_in_vram, h_exp_in_vram, total_e * sizeof(uint8_t), cudaMemcpyHostToDevice, cstream));
            for (int l = 0; l < NUM_LAYERS; ++l) {
                if (layer_dirty[l]) {
                    CUDA_CHECK(cudaMemcpyAsync(layers[l].d_exp_ptrs, h_ptrs_mirror[l], NUM_EXPERTS * sizeof(uint8_t*), cudaMemcpyHostToDevice, cstream));
                }
            }
            if (async_copy) {
                CUDA_CHECK(cudaEventRecord(ev_adapt_dma, cstream));
                adapt_dma_pending = true;
            }
        }
        static const bool log_cache = (std::getenv("QWEN4_LOG_CACHE") != nullptr);
        if (log_cache) {
            if (from_prefill) fprintf(stderr, "[AdaptCache prefill] swaps=%d\n", swaps);
            else if (tot_lookups > 0) fprintf(stderr, "[AdaptCache decode] hit=%.1f%% (%lld/%lld) swaps=%d\n",
                100.0 * (double)vram_hits / (double)tot_lookups, (long long)vram_hits, (long long)tot_lookups, swaps);
        }
    }

    void reset_state() {
        if (adapt_dma_pending) {
            CUDA_CHECK(cudaStreamSynchronize(stream_copy));
            adapt_dma_pending = false;
        }
        cur_pos = 0;
        df_ctx_len = 0;
        prefix_cache.invalidate_all();
        int64_t eos2[2] = {PLE_EOS_ID, PLE_EOS_ID};
        CUDA_CHECK(cudaMemcpyAsync(d_ple_prev, eos2, sizeof(eos2), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemsetAsync(d_ple_conv_state, 0, 9 * HC_DIM * sizeof(__nv_bfloat16), stream));
        for (int i = 0; i < 30; ++i) {
            CUDA_CHECK(cudaMemsetAsync(d_gdn_state[i], 0, 32 * 128 * 128 * sizeof(float), stream));
            CUDA_CHECK(cudaMemsetAsync(d_gdn_conv_state[i], 0, 3 * GDN_QKV_DIM * sizeof(float), stream));
        }
        for (int q = 0; q < NUM_QSA_LAYERS; ++q) {
            CUDA_CHECK(cudaMemsetAsync(d_idx_tail[q], 0, 3 * 128 * sizeof(__nv_bfloat16), stream));
        }
        int z = 0;
        int64_t one = 1;
        CUDA_CHECK(cudaMemcpyAsync(d_pos, &z, sizeof(int), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_df_ctx_len, &z, sizeof(int), cudaMemcpyHostToDevice, stream));
        if (d_tree) CUDA_CHECK(cudaMemsetAsync(d_tree, 0, sizeof(TreeMeta), stream));
        if (d_df_allow_tree) CUDA_CHECK(cudaMemsetAsync(d_df_allow_tree, 0, sizeof(int), stream));
        kv_has_ram_cached = -1;
        idx_has_ram_cached = -1;
        sync_kv_has_ram_flag();
        if (has_dflash) {
            CUDA_CHECK(cudaMemcpyAsync(d_df_anchor, &one, sizeof(int64_t), cudaMemcpyHostToDevice, stream));
        }
        if (dynamic_ctx) {
            kv_mgr.reset_sequence(stream);
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    // ========================================================================
    // Core Target Forward Pass (B=1, B=8 verify, or B<=256 prefill!)
    // ========================================================================
    struct StageProfiler {
        enum Stage {
            S_EMBED = 0, S_PLE_LOOKUP, S_PLE_BODY, S_HC,
            S_GDN_PROJ, S_GDN_CORE, S_QSA_PROJ, S_QSA_ATTN,
            S_SHARED, S_MOE_ROUTE, S_MOE_GU, S_MOE_DOWN,
            S_OUT_HC, S_LM_HEAD, S_COUNT
        };
        static constexpr int MAX_REC = 640;
        double ms[S_COUNT]{};
        cudaEvent_t ev_s[MAX_REC]{};
        cudaEvent_t ev_e[MAX_REC]{};
        int rec_st[MAX_REC]{};
        int n_rec = 0;
        void init() {
            for (int i = 0; i < MAX_REC; ++i) {
                CUDA_CHECK(cudaEventCreate(&ev_s[i]));
                CUDA_CHECK(cudaEventCreate(&ev_e[i]));
            }
            reset();
        }
        void destroy() {
            for (int i = 0; i < MAX_REC; ++i) {
                if (ev_s[i]) { cudaEventDestroy(ev_s[i]); ev_s[i] = nullptr; }
                if (ev_e[i]) { cudaEventDestroy(ev_e[i]); ev_e[i] = nullptr; }
            }
        }
        void reset() { for (int i = 0; i < S_COUNT; ++i) ms[i] = 0.0; n_rec = 0; }
        void tic(cudaStream_t s) {
            if (n_rec < MAX_REC) CUDA_CHECK(cudaEventRecord(ev_s[n_rec], s));
        }
        void toc(int st, cudaStream_t s) {
            if (n_rec < MAX_REC) {
                CUDA_CHECK(cudaEventRecord(ev_e[n_rec], s));
                rec_st[n_rec] = st;
                n_rec++;
            }
        }
        void flush(cudaStream_t s) {
            CUDA_CHECK(cudaStreamSynchronize(s));
            for (int i = 0; i < n_rec; ++i) {
                float d = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&d, ev_s[i], ev_e[i]));
                ms[rec_st[i]] += d;
            }
            n_rec = 0;
        }
    };
    StageProfiler* prof_ptr = nullptr;

    template<bool DO_PROF = false>
    void forward_target_body(
        int B, bool is_verify, bool use_sparse, const int* pos_ptr, int pos_imm, bool run_lm_head,
        bool ssd_demand_paging = false, int cur_valid_len = 0
    ) {
        auto prof_tic = [&]() { if constexpr (DO_PROF) prof_ptr->tic(stream); };
        auto prof_toc = [&](int st) { if constexpr (DO_PROF) prof_ptr->toc(st, stream); };

        // Exact verify path (is_verify || B <= 64) guarantees 100% 0-DIFF across T=1, 8, 16, 32, 64, 128!
        // Prefill path (!is_verify && B > 64) uses 114-TFLOPS FP16-TC cuBLAS + Chunk-64 WY + 64-tok INT8-TC MoE!
        bool exact_path    = (is_verify || B <= 64);
        bool need_dense_q8 = exact_path;
        const TreeMeta* tree_arg = (is_verify && B == 8) ? d_tree : nullptr;

        // 1. Embed + widen to 4 streams [B, 8192]
        // Exp 2: Launch Layer-1 PLE UVA lookup asynchronously on stream_aux BEFORE Layer 0!
        // k_ple_iq4_nl_lookup depends only on d_tok_ids & d_ple_prev and writes dedicated d_ple_emb.
        bool do_ple_async = (!DO_PROF && ple_async);
        if (do_ple_async) {
            CUDA_CHECK(cudaEventRecord(ev_ple_fork, stream));
            CUDA_CHECK(cudaStreamWaitEvent(stream_aux, ev_ple_fork, 0));
            k_ple_iq4_nl_lookup<<<dim3(B, 16), 128, 0, stream_aux>>>(
                d_tok_ids, d_ple_prev, d_ple_mult, d_ple_offs, d_ple_vsz, d_ple_tbl, d_ple_emb, tree_arg);
            CUDA_CHECK(cudaEventRecord(ev_ple_join, stream_aux));
        }
        prof_tic();
        k_embed_widen_iq<<<dim3(B, 8), 256, 0, stream>>>(d_tok_ids, d_embed, d_hyper);
        // Initial grouped RMSNorm for Layer 0 attn HC
        k_grouped_rmsnorm_2048_iq<<<dim3(B, 4), 256, 0, stream>>>(d_hyper, layers[0].ahc_norm, d_normed, need_dense_q8 ? d_q8_8192 : nullptr);
        prof_toc(StageProfiler::S_EMBED);

        int gdn_idx = 0, qsa_idx = 0, tap_idx = 0;

        // Wave 7: 8-way multi-block split-K HC down_inj (17*8=136 blocks = 100% SM saturation!)
        auto run_hc_down_inj = [&](const GMat& W) {
            if (exact_path && W.is_s8tc && (W.K & 255) == 0 && d_hc_part4 != nullptr) {
                int n_tiles = (W.N + 15) >> 4;
                #define CALL_HC_SK8_1(GT) k_s8tc_packed_16r_sk8x4_part<GT, 1><<<dim3(n_tiles, 8, (B + 7) / 8),   128, 0, stream>>>(W.ptr, d_q8_8192, d_hc_part4, W.N, W.K, B)
                #define CALL_HC_SK8_2(GT) k_s8tc_packed_16r_sk8x4_part<GT, 2><<<dim3(n_tiles, 8, (B + 15) / 16), 128, 0, stream>>>(W.ptr, d_q8_8192, d_hc_part4, W.N, W.K, B)
                #define CALL_HC_SK8_4(GT) k_s8tc_packed_16r_sk8x4_part<GT, 4><<<dim3(n_tiles, 8, (B + 31) / 32), 128, 0, stream>>>(W.ptr, d_q8_8192, d_hc_part4, W.N, W.K, B)
                if      (B <= 8)  { DISPATCH_S8TC_TYPE(W.gtype, CALL_HC_SK8_1); }
                else if (B <= 16) { DISPATCH_S8TC_TYPE(W.gtype, CALL_HC_SK8_2); }
                else              { DISPATCH_S8TC_TYPE(W.gtype, CALL_HC_SK8_4); }
                #undef CALL_HC_SK8_1
                #undef CALL_HC_SK8_2
                #undef CALL_HC_SK8_4
                k_hc_down_silu_q8_inj_sk8<<<B, 256, 0, stream>>>(d_hc_part4, d_hc_down, d_q8_256, d_inj_w, B);
            } else {
                matmul_iq(W, d_normed, need_dense_q8 ? d_q8_8192 : nullptr, d_hc_down_inj_f32, B, true, false, exact_path);
                int in_stride = (!need_dense_q8 && W.is_s8tc && W.N == 260) ? 264 : W.N;
                k_hc_down_silu_q8_inj<<<B, 256, 0, stream>>>(d_hc_down_inj_f32, d_hc_down, need_dense_q8 ? d_q8_256 : nullptr, d_inj_w, in_stride);
            }
        };

        auto run_hc_up_mix = [&](const GMat& W, block_q8_1* out_q8) {
            if (hc_up_fuse && exact_path && W.is_s8tc && W.N == HC_DIM && W.K == HC_LOW_RANK) {
                auto launch_fuse = [&](auto bt_tag) {
                    constexpr int BT = decltype(bt_tag)::value;
                    int gy = (B + BT * 8 - 1) / (BT * 8);
                    if (s8tc_pf && BT == 1) {
                        #define CALL_HC_FUSE_PF(GT) k_hc_up_mix_q8_fused<GT, BT, true><<<dim3(64, gy), 256, 0, stream>>>(W.ptr, d_q8_256, d_normed, d_mixed, out_q8, B)
                        DISPATCH_S8TC_TYPE(W.gtype, CALL_HC_FUSE_PF);
                        #undef CALL_HC_FUSE_PF
                    } else {
                        #define CALL_HC_FUSE(GT) k_hc_up_mix_q8_fused<GT, BT, false><<<dim3(64, gy), 256, 0, stream>>>(W.ptr, d_q8_256, d_normed, d_mixed, out_q8, B)
                        DISPATCH_S8TC_TYPE(W.gtype, CALL_HC_FUSE);
                        #undef CALL_HC_FUSE
                    }
                };
                if      (B <= 8)  launch_fuse(std::integral_constant<int, 1>{});
                else if (B <= 16) launch_fuse(std::integral_constant<int, 2>{});
                else              launch_fuse(std::integral_constant<int, 4>{});
            } else {
                bool up_half = matmul_iq(W, d_hc_down, need_dense_q8 ? d_q8_256 : nullptr, d_hc_up, B, false, false, exact_path, nullptr, false, pf_half_fuse);
                if (up_half) k_hc_mix_finalize_q8<true> <<<B, 256, 0, stream>>>(d_normed, d_hc_up, d_mixed, out_q8);
                else         k_hc_mix_finalize_q8<false><<<B, 256, 0, stream>>>(d_normed, d_hc_up, d_mixed, out_q8);
            }
        };

        for (int l = 0; l < NUM_LAYERS; ++l) {
            const auto& lw = layers[l];

            // Layer 1 PLE (BEFORE layer 1's attn_hyper_connection!)
            if (l == 1) {
                if (do_ple_async) {
                    CUDA_CHECK(cudaStreamWaitEvent(stream, ev_ple_join, 0));
                } else {
                    prof_tic();
                    k_ple_iq4_nl_lookup<<<dim3(B, 16), 128, 0, stream>>>(
                        d_tok_ids, d_ple_prev, d_ple_mult, d_ple_offs, d_ple_vsz, d_ple_tbl, d_ple_emb, tree_arg);
                    prof_toc(StageProfiler::S_PLE_LOOKUP);
                }
                prof_tic();
                matmul_iq(w_ple_key, d_ple_emb, nullptr, d_ple_k, B, false, false, exact_path);
                matmul_iq(w_ple_val, d_ple_emb, nullptr, d_ple_v, B, false, false, exact_path);
                k_grouped_rmsnorm_2048_iq<<<dim3(B, 4), 256, 0, stream>>>(d_ple_k, w_ple_nk, d_ple_kn, nullptr);
                k_grouped_rmsnorm_2048_iq<<<dim3(B, 4), 256, 0, stream>>>(d_hyper, w_ple_nq, d_ple_qn, nullptr);
                __nv_bfloat16* ple_gvn_buf = (is_verify || d_ple_gvn_pf == nullptr) ? d_ple_gvn : d_ple_gvn_pf;
                k_ple_gate_streams_iq<<<dim3(B, 4), 256, 0, stream>>>(d_ple_kn, d_ple_qn, d_ple_v, w_ple_nc, d_ple_gv, ple_gvn_buf);
                k_ple_dilated_conv_add_iq<<<32, 256, 0, stream>>>(
                    d_hyper, d_ple_gv, ple_gvn_buf, w_ple_conv, d_ple_conv_state, B, is_verify ? 0 : B, tree_arg);
                if (!is_verify) {
                    k_ple_prev_commit_iq<<<1, 32, 0, stream>>>(d_ple_prev, d_tok_ids, B);
                }
                // Re-norm hyper after PLE residual add before Layer 1 attn HC!
                k_grouped_rmsnorm_2048_iq<<<dim3(B, 4), 256, 0, stream>>>(d_hyper, lw.ahc_norm, d_normed, need_dense_q8 ? d_q8_8192 : nullptr);
                prof_toc(StageProfiler::S_PLE_BODY);
            }

            // Attention Hyper-Connection Input Mix
            prof_tic();
            run_hc_down_inj(lw.ahc_down_inj);
            run_hc_up_mix(lw.ahc_up, need_dense_q8 ? d_q8_2048 : nullptr);
            prof_toc(StageProfiler::S_HC);

            // Capture DFlash2 target taps at layers {20, 24, 28, 32, 36}!
            if (has_dflash && tap_idx < DF_NUM_TAPS && l == DF_TAP_LAYERS[tap_idx]) {
                k_df_capture_tap_iq<<<dim3(B, 8), 256, 0, stream>>>(d_mixed, d_df_taps, tap_idx);
                tap_idx++;
            }

            // Attention / GDN Sub-Block
            bool blk_out_half = false;
            bool used_sk2_out = false;
            auto launch_out_sk2 = [&](const GMat& W_out) -> bool {
                if (exact_path && W_out.is_s8tc && W_out.N == HIDDEN_SIZE && W_out.K == 4096 && d_sk2_part != nullptr) {
                    int n_tiles = (W_out.N + 15) >> 4; // 128 * 2 = 256 blocks
                    #define CALL_OUT_SK2_1(GT) k_s8tc_packed_16r_sk2x4_part<GT, 1><<<dim3(n_tiles, 2, (B + 7) / 8),   128, 0, stream>>>(W_out.ptr, d_q8_4096, d_sk2_part, W_out.N, W_out.K, B)
                    #define CALL_OUT_SK2_2(GT) k_s8tc_packed_16r_sk2x4_part<GT, 2><<<dim3(n_tiles, 2, (B + 15) / 16), 128, 0, stream>>>(W_out.ptr, d_q8_4096, d_sk2_part, W_out.N, W_out.K, B)
                    #define CALL_OUT_SK2_4(GT) k_s8tc_packed_16r_sk2x4_part<GT, 4><<<dim3(n_tiles, 2, (B + 31) / 32), 128, 0, stream>>>(W_out.ptr, d_q8_4096, d_sk2_part, W_out.N, W_out.K, B)
                    if      (B <= 8)  { DISPATCH_S8TC_TYPE(W_out.gtype, CALL_OUT_SK2_1); }
                    else if (B <= 16) { DISPATCH_S8TC_TYPE(W_out.gtype, CALL_OUT_SK2_2); }
                    else              { DISPATCH_S8TC_TYPE(W_out.gtype, CALL_OUT_SK2_4); }
                    #undef CALL_OUT_SK2_1
                    #undef CALL_OUT_SK2_2
                    #undef CALL_OUT_SK2_4
                    return true;
                }
                return false;
            };
            if (l % 4 != 3) {
                int gi = gdn_idx++;
                bool do_gdn_ov = (!DO_PROF && proj_overlap && exact_path && !(do_ple_async && l == 0));
                bool use_wy_pf = (!is_verify && B >= 64 && d_wy_W != nullptr);
                __nv_bfloat16* qkvz_buf = is_verify ? d_gdn_qkvz_save[gi] : d_gdn_qkvz;
                float*         ba_dst   = is_verify ? d_gdn_ba_save[gi]   : d_gdn_ba_f32;
                bool qkvz_half = false;
                prof_tic();
                if (do_gdn_ov) {
                    CUDA_CHECK(cudaEventRecord(ev_aux_fork, stream));
                    CUDA_CHECK(cudaStreamWaitEvent(stream_aux, ev_aux_fork, 0));
                    matmul_iq(lw.gdn_ba, d_mixed, d_q8_2048, ba_dst, B, true, false, exact_path, stream_aux);
                    CUDA_CHECK(cudaEventRecord(ev_aux_join, stream_aux));
                    qkvz_half = matmul_iq(lw.gdn_qkvz, d_mixed, d_q8_2048, qkvz_buf, B, false, false, exact_path, nullptr, false, pf_half_fuse && use_wy_pf);
                } else {
                    qkvz_half = matmul_iq(lw.gdn_qkvz, d_mixed, d_q8_2048, qkvz_buf, B, false, false, exact_path, nullptr, false, pf_half_fuse && use_wy_pf);
                    matmul_iq(lw.gdn_ba,   d_mixed, d_q8_2048, ba_dst,   B, true, false, exact_path);
                }
                prof_toc(StageProfiler::S_GDN_PROJ);
                prof_tic();
                if (use_wy_pf) {
                    // Wave 4.5: Chunk-64 Schur-Complement WY Gated DeltaNet Prefill (53ms -> ~15ms!)
                    int n_ch  = (B + 63) / 64;
                    int C_pad = n_ch * 64;
                    if (qkvz_half) {
                        k_pf_gdn_conv1d_save_halo_iq<true><<<dim3(64, n_ch + 1), 128, 0, stream>>>(
                            qkvz_buf, d_gdn_conv_state[gi], d_wy_halo, B, n_ch);
                        k_pf_gdn_conv1d_silu_par_iq<true><<<dim3(64, n_ch), 128, 0, stream>>>(
                            qkvz_buf, lw.gdn_conv, d_wy_halo, d_gdn_conv_state[gi], B, n_ch);
                    } else {
                        k_pf_gdn_conv1d_save_halo_iq<false><<<dim3(64, n_ch + 1), 128, 0, stream>>>(
                            qkvz_buf, d_gdn_conv_state[gi], d_wy_halo, B, n_ch);
                        k_pf_gdn_conv1d_silu_par_iq<false><<<dim3(64, n_ch), 128, 0, stream>>>(
                            qkvz_buf, lw.gdn_conv, d_wy_halo, d_gdn_conv_state[gi], B, n_ch);
                    }
                    if (do_gdn_ov) CUDA_CHECK(cudaStreamWaitEvent(stream, ev_aux_join, 0));
                    k_pf_gdn_wy_prep_iq<<<dim3(32, n_ch), 128, 0, stream>>>(
                        qkvz_buf, ba_dst, lw.gdn_neg_A, lw.gdn_dt_bias,
                        d_wy_W, d_wy_U, d_wy_Q, d_wy_K, d_wy_Mqk, d_wy_Glast, B, C_pad, n_ch);
                    k_pf_gdn_wy_state_and_out_iq<<<dim3(32, 4), 256, 0, stream>>>(
                        d_wy_W, d_wy_U, d_wy_Q, d_wy_K, d_wy_Mqk, d_wy_Glast,
                        d_gdn_state[gi], d_gdn_state[gi], d_gdn_core, B, C_pad, n_ch);
                } else {
                    k_gdn_conv1d_silu_fast_iq<false><<<128, 64, 0, stream>>>(
                        qkvz_buf, lw.gdn_conv, d_gdn_conv_state[gi],
                        is_verify ? d_gdn_preconv[gi] : nullptr, B, is_verify ? 0 : B, tree_arg);
                    if (do_gdn_ov) CUDA_CHECK(cudaStreamWaitEvent(stream, ev_aux_join, 0));
                    if (gdn_v2 && B <= 16) {
                        if (tree_arg != nullptr) {
                            k_gdn_recurrence_v2_iq<true><<<dim3(32, 8), 256, 0, stream>>>(
                                qkvz_buf, ba_dst, lw.gdn_neg_A, lw.gdn_dt_bias,
                                d_gdn_state[gi], is_verify ? nullptr : d_gdn_state[gi],
                                d_gdn_core, B, tree_arg);
                        } else {
                            k_gdn_recurrence_v2_iq<false><<<dim3(32, 8), 256, 0, stream>>>(
                                qkvz_buf, ba_dst, lw.gdn_neg_A, lw.gdn_dt_bias,
                                d_gdn_state[gi], is_verify ? nullptr : d_gdn_state[gi],
                                d_gdn_core, B, nullptr);
                        }
                    } else {
                        // Unified 8-token chunked exact GDN recurrence for ALL verify B=1..128 (0-DIFF bit-identical to B=1!)
                        k_gdn_recurrence_iq<<<dim3(32, 16), 128, 0, stream>>>(
                            qkvz_buf, ba_dst, lw.gdn_neg_A, lw.gdn_dt_bias,
                            d_gdn_state[gi], is_verify ? nullptr : d_gdn_state[gi], nullptr,
                            d_gdn_core, B, tree_arg);
                    }
                }
                if (qkvz_half) k_gdn_norm_gate_q8<true> <<<dim3(B, 32), 128, 0, stream>>>(d_gdn_core, qkvz_buf, lw.gdn_norm, need_dense_q8 ? d_q8_4096 : nullptr);
                else           k_gdn_norm_gate_q8<false><<<dim3(B, 32), 128, 0, stream>>>(d_gdn_core, qkvz_buf, lw.gdn_norm, need_dense_q8 ? d_q8_4096 : nullptr);
                prof_toc(StageProfiler::S_GDN_CORE);
                prof_tic();
                used_sk2_out = launch_out_sk2(lw.gdn_out);
                if (!used_sk2_out) {
                    blk_out_half = matmul_iq(lw.gdn_out, d_gdn_core, need_dense_q8 ? d_q8_4096 : nullptr, d_block_out, B, false, false, exact_path, nullptr, false, pf_half_fuse);
                }
                prof_toc(StageProfiler::S_GDN_PROJ);
            } else {
                int qi = qsa_idx++;
                bool do_qsa_ov = (!DO_PROF && proj_overlap && exact_path);
                prof_tic();
                bool qsa_in_half = false;
                if (do_qsa_ov) {
                    CUDA_CHECK(cudaEventRecord(ev_aux_fork, stream));
                    CUDA_CHECK(cudaStreamWaitEvent(stream_aux, ev_aux_fork, 0));
                    matmul_iq(lw.attn_k,      d_mixed, d_q8_2048, d_k_raw,  B, false, false, exact_path, stream_aux);
                    matmul_iq(lw.attn_v,      d_mixed, d_q8_2048, d_v_raw,  B, false, false, exact_path, stream_aux);
                    matmul_iq(lw.attn_idx_qk, d_mixed, d_q8_2048, d_idx_qk, B, false, false, exact_path, stream_aux);
                    CUDA_CHECK(cudaEventRecord(ev_aux_join, stream_aux));
                    matmul_iq(lw.attn_q,      d_mixed, d_q8_2048, d_q_raw,  B, false, false, exact_path);
                    CUDA_CHECK(cudaStreamWaitEvent(stream, ev_aux_join, 0));
                } else {
                    bool qsa_reuse = (!exact_path && lw.attn_q.is_s8tc);
                    bool can_qsa_h = (!exact_path && qsa_rope_v2 && pf_half_fuse &&
                                      lw.attn_q.is_s8tc && lw.attn_k.is_s8tc && lw.attn_v.is_s8tc && lw.attn_idx_qk.is_s8tc);
                    bool hq = matmul_iq(lw.attn_q,      d_mixed, d_q8_2048, d_q_raw,  B, false, false, exact_path, nullptr, false,     can_qsa_h);
                    bool hk = matmul_iq(lw.attn_k,      d_mixed, d_q8_2048, d_k_raw,  B, false, false, exact_path, nullptr, qsa_reuse, can_qsa_h);
                    bool hv = matmul_iq(lw.attn_v,      d_mixed, d_q8_2048, d_v_raw,  B, false, false, exact_path, nullptr, qsa_reuse, can_qsa_h);
                    bool hi = matmul_iq(lw.attn_idx_qk, d_mixed, d_q8_2048, d_idx_qk, B, false, false, exact_path, nullptr, qsa_reuse, can_qsa_h);
                    qsa_in_half = (hq && hk && hv && hi);
                }
                prof_toc(StageProfiler::S_QSA_PROJ);
                prof_tic();

                auto launch_qsa_store = [&](auto half_tag, auto rope_tag) {
                    constexpr bool IH = decltype(half_tag)::value;
                    constexpr bool FR = decltype(rope_tag)::value;
                    if (dynamic_ctx) {
                        k_qsa_qkv_rope_store_kv_paged_iq<IH, FR><<<dim3(B, 25), 256, 0, stream>>>(
                            d_q_raw, d_k_raw, d_v_raw, d_idx_qk,
                            lw.attn_q_norm, lw.attn_k_norm, lw.attn_idx_qn, lw.attn_idx_kn,
                            d_idx_tail[qi], d_q_rot, d_q_gate, d_idx_q_s8, d_idx_q_sc,
                            kv_mgr.kv_page_ptrs(qi), kv_mgr.idx_page_ptrs(qi),
                            is_verify ? d_idx_raw_save[qi] : nullptr,
                            pos_ptr, pos_imm, kv_mode, tree_arg,
                            tree_arg ? d_tree_idx_k : nullptr, tree_arg ? d_tree_idx_sc : nullptr);
                    } else {
                        k_qsa_qkv_rope_store_kv_iq<IH, FR><<<dim3(B, 25), 256, 0, stream>>>(
                            d_q_raw, d_k_raw, d_v_raw, d_idx_qk,
                            lw.attn_q_norm, lw.attn_k_norm, lw.attn_idx_qn, lw.attn_idx_kn,
                            d_idx_tail[qi], d_q_rot, d_q_gate, d_idx_q_s8, d_idx_q_sc,
                            d_k_cache[qi], d_v_cache[qi], d_k_scales[qi], d_v_scales[qi],
                            d_idx_k_grp[qi], d_idx_k_sc[qi],
                            is_verify ? d_idx_raw_save[qi] : nullptr,
                            pos_ptr, pos_imm, kv_mode, tree_arg,
                            tree_arg ? d_tree_idx_k : nullptr, tree_arg ? d_tree_idx_sc : nullptr);
                    }
                    if (!is_verify) {
                        k_qsa_idx_tail_commit<IH><<<1, 128, 0, stream>>>(
                            d_idx_tail[qi], d_idx_qk, 640, 512, pos_ptr, pos_imm, B);
                    }
                };
                if      (qsa_in_half && qsa_rope_v2) launch_qsa_store(std::true_type{},  std::true_type{});
                else if (qsa_rope_v2)                launch_qsa_store(std::false_type{}, std::true_type{});
                else                                 launch_qsa_store(std::false_type{}, std::false_type{});

                // Native QSA Top-512 Groups Sparse Selection when use_sparse (else exact dense!)
                const int* topk_arg = nullptr;
                if (use_sparse) {
                    if (B == 1) {
                        if (dynamic_ctx) {
                            k_qsa_idx_score_s8tc_paged<1><<<256, 128, 0, stream>>>(
                                d_idx_q_s8, d_idx_q_sc, kv_mgr.idx_page_ptrs(qi),
                                d_qsa_scores, pos_ptr, pos_imm, scores_stride, 1);
                        } else {
                            k_qsa_idx_score_s8tc<1><<<256, 128, 0, stream>>>(
                                d_idx_q_s8, d_idx_q_sc, d_idx_k_grp[qi], d_idx_k_sc[qi],
                                d_qsa_scores, pos_ptr, pos_imm, scores_stride, 1);
                        }
                        k_qsa_topk_512grp_iq<<<1, 512, 0, stream>>>(d_qsa_scores, d_qsa_topk, pos_ptr, pos_imm, scores_stride);
                    } else if (B <= 8) {
                        if (dynamic_ctx) {
                            k_qsa_idx_score_s8tc_paged<8><<<256, 128, 0, stream>>>(
                                d_idx_q_s8, d_idx_q_sc, kv_mgr.idx_page_ptrs(qi),
                                d_qsa_scores, pos_ptr, pos_imm, scores_stride, B, tree_arg);
                        } else {
                            k_qsa_idx_score_s8tc<8><<<256, 128, 0, stream>>>(
                                d_idx_q_s8, d_idx_q_sc, d_idx_k_grp[qi], d_idx_k_sc[qi],
                                d_qsa_scores, pos_ptr, pos_imm, scores_stride, B, tree_arg);
                        }
                        if (tree_arg != nullptr) {
                            k_qsa_idx_score_tree_boundary<<<1, 128, 0, stream>>>(
                                d_idx_q_s8, d_idx_q_sc, d_tree_idx_k, d_tree_idx_sc,
                                d_qsa_scores, pos_ptr, pos_imm, scores_stride, tree_arg);
                        }
                        k_qsa_topk_512grp_iq<<<B, 512, 0, stream>>>(d_qsa_scores, d_qsa_topk, pos_ptr, pos_imm, scores_stride, tree_arg);
                    } else {
                        // Wave 4.5 + Exp 6.4b + Exp 7.4b: Batched 64-query concurrent QSA indexer
                        // When idx_pages spill to Tier-1 RAM (256K..1M prefill OR T=16..128 verify), gather 1 layer's
                        // idx_pages ONCE into idle 48 MiB d_pf_W_bf16 (<=33 MiB @ 1M tok) -> up to 64x less PCIe traffic!
                        int total_idx_g = (pos_ptr == nullptr) ? ((pos_imm + B) >> 2) : 0;
                        bool gather_idx_imm = (dynamic_ctx && !is_verify && pos_ptr == nullptr && qsa_gather
                            && kv_mgr.has_any_idx_ram_pages() && d_pf_W_bf16 != nullptr
                            && total_idx_g > 0 && total_idx_g <= 262144);
                        bool gather_idx_dyn = (dynamic_ctx && is_verify && qsa_gather
                            && d_pf_W_bf16 != nullptr && d_idx_has_ram != nullptr);
                        int8_t* g_idx_k  = nullptr;
                        float*  g_idx_sc = nullptr;
                        if (gather_idx_imm) {
                            g_idx_k  = reinterpret_cast<int8_t*>(d_pf_W_bf16);
                            g_idx_sc = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(d_pf_W_bf16) + 33554432ULL);
                            int n_ipg = (total_idx_g + IDX_PAGE_GROUPS - 1) >> IDX_PAGE_SHIFT;
                            k_qsa_gather_idx_pages_iq<<<std::min(256, n_ipg), 256, 0, stream>>>(
                                kv_mgr.idx_page_ptrs(qi), g_idx_k, g_idx_sc, total_idx_g);
                        } else if (gather_idx_dyn) {
                            g_idx_k  = reinterpret_cast<int8_t*>(d_pf_W_bf16);
                            g_idx_sc = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(d_pf_W_bf16) + 33554432ULL);
                            k_qsa_gather_idx_pages_iq<<<256, 256, 0, stream>>>(
                                kv_mgr.idx_page_ptrs(qi), g_idx_k, g_idx_sc, 0, pos_ptr, pos_imm + B, d_idx_has_ram);
                        }
                        for (int q0 = 0; q0 < B; q0 += idx_batch) {
                            int qb = std::min(idx_batch, B - q0);
                            int n_q8 = (qb + 7) / 8;
                            int n_sp = idx_batch64 ? std::max(8, std::min(128, 512 / std::max(n_q8, 1)))
                                                   : ((n_q8 >= 4) ? 64 : 128);
                            if (gather_idx_imm) {
                                if (qsa_idx_v2) {
                                    k_qsa_idx_score_s8tc_batched<true><<<dim3(n_q8, n_sp), 128, 0, stream>>>(
                                        d_idx_q_s8 + (size_t)q0 * 4 * 128, d_idx_q_sc + (size_t)q0 * 4,
                                        g_idx_k, g_idx_sc, d_qsa_scores,
                                        pos_ptr, pos_imm + q0, scores_stride, qb);
                                } else {
                                    k_qsa_idx_score_s8tc_batched<false><<<dim3(n_sp, n_q8), 128, 0, stream>>>(
                                        d_idx_q_s8 + (size_t)q0 * 4 * 128, d_idx_q_sc + (size_t)q0 * 4,
                                        g_idx_k, g_idx_sc, d_qsa_scores,
                                        pos_ptr, pos_imm + q0, scores_stride, qb);
                                }
                            } else if (dynamic_ctx) {
                                if (qsa_idx_v2) {
                                    k_qsa_idx_score_s8tc_batched_paged<true><<<dim3(n_q8, n_sp), 128, 0, stream>>>(
                                        d_idx_q_s8 + (size_t)q0 * 4 * 128, d_idx_q_sc + (size_t)q0 * 4,
                                        kv_mgr.idx_page_ptrs(qi), d_qsa_scores,
                                        pos_ptr, pos_imm + q0, scores_stride, qb,
                                        gather_idx_dyn ? g_idx_k : nullptr,
                                        gather_idx_dyn ? g_idx_sc : nullptr,
                                        gather_idx_dyn ? d_idx_has_ram : nullptr);
                                } else {
                                    k_qsa_idx_score_s8tc_batched_paged<false><<<dim3(n_sp, n_q8), 128, 0, stream>>>(
                                        d_idx_q_s8 + (size_t)q0 * 4 * 128, d_idx_q_sc + (size_t)q0 * 4,
                                        kv_mgr.idx_page_ptrs(qi), d_qsa_scores,
                                        pos_ptr, pos_imm + q0, scores_stride, qb,
                                        gather_idx_dyn ? g_idx_k : nullptr,
                                        gather_idx_dyn ? g_idx_sc : nullptr,
                                        gather_idx_dyn ? d_idx_has_ram : nullptr);
                                }
                            } else {
                                if (qsa_idx_v2) {
                                    k_qsa_idx_score_s8tc_batched<true><<<dim3(n_q8, n_sp), 128, 0, stream>>>(
                                        d_idx_q_s8 + (size_t)q0 * 4 * 128, d_idx_q_sc + (size_t)q0 * 4,
                                        d_idx_k_grp[qi], d_idx_k_sc[qi], d_qsa_scores,
                                        pos_ptr, pos_imm + q0, scores_stride, qb);
                                } else {
                                    k_qsa_idx_score_s8tc_batched<false><<<dim3(n_sp, n_q8), 128, 0, stream>>>(
                                        d_idx_q_s8 + (size_t)q0 * 4 * 128, d_idx_q_sc + (size_t)q0 * 4,
                                        d_idx_k_grp[qi], d_idx_k_sc[qi], d_qsa_scores,
                                        pos_ptr, pos_imm + q0, scores_stride, qb);
                                }
                            }
                            k_qsa_topk_512grp_iq<<<qb, 512, 0, stream>>>(
                                d_qsa_scores, d_qsa_topk + (size_t)q0 * 512, pos_ptr, pos_imm + q0, scores_stride);
                        }
                    }
                    topk_arg = d_qsa_topk;
                }

                // Tier 2 NVMe SSD Demand Paging (eager mode only, never inside a CUDA Graph!)
                if (dynamic_ctx && ssd_demand_paging && kv_mgr.layer_has_ssd_pages(qi)) {
                    int valid_len_host = (cur_valid_len > 0) ? cur_valid_len : (cur_pos + B);
                    if (use_sparse) {
                        CUDA_CHECK(cudaMemcpyAsync(h_topk_stage, d_qsa_topk, (size_t)B * 512 * sizeof(int), cudaMemcpyDeviceToHost, stream));
                        CUDA_CHECK(cudaStreamSynchronize(stream));
                        if (!kv_mgr.fault_in_ssd_pages(qi, h_topk_stage, B, valid_len_host, stream)) {
                            fprintf(stderr, "ERROR: ElasticKvManager::fault_in_ssd_pages(sparse, layer=%d) failed!\n", qi);
                            std::exit(1);
                        }
                    } else {
                        if (!kv_mgr.fault_in_ssd_pages(qi, nullptr, B, valid_len_host, stream)) {
                            fprintf(stderr, "ERROR: ElasticKvManager::fault_in_ssd_pages(dense, layer=%d) failed!\n", qi);
                            std::exit(1);
                        }
                    }
                }

                // Wave 4.5: Keep n_splits=16 across ALL verify sizes (T=1/8/16/32/64/128) for 100% 0-DIFF parity!
                int n_splits = (is_verify || B == 1) ? 16 : 1;
                if (dynamic_ctx) {
                    uint8_t** kv_ptrs = kv_mgr.kv_page_ptrs(qi);
                    if (!is_verify && B >= 64) {
                        if (qsa_gather && use_sparse && kv_has_ram_cached > 0 && d_pf_W_bf16 != nullptr) {
                            uint8_t* g_scr = reinterpret_cast<uint8_t*>(d_pf_W_bf16);
                            int max_u = (kv_mode == 0) ? 4096 : ((kv_mode == 1) ? 8192 : 16384);
                            for (int q0 = 0; q0 < B; q0 += 512) {
                                int qb = std::min(512, B - q0);
                                const int* tk_q = topk_arg + (size_t)q0 * 512;
                                k_qsa_union_remap_iq<<<1, 512, 0, stream>>>(tk_q, g_scr, pos_ptr, pos_imm + q0, qb, max_u, 32768, nullptr);
                                if (kv_mode == 0) {
                                    k_qsa_gather_unique_kv_iq<0><<<dim3(256, 2), 128, 0, stream>>>(kv_ptrs, g_scr, nullptr);
                                    if (qsa_f16tc_v2 && qsa_kv_v2) k_qsa_gqa8_f16tc_gathered_iq<0, true,  true> <<<dim3(2, qb, n_splits), 128, 0, stream>>>(d_q_rot + (size_t)q0 * 16 * 256, kv_ptrs, tk_q, g_scr, d_part_O + (size_t)q0 * 16 * n_splits * 256, d_part_m + (size_t)q0 * 16 * n_splits, d_part_l + (size_t)q0 * 16 * n_splits, pos_ptr, pos_imm + q0, n_splits);
                                    else if (qsa_f16tc_v2)         k_qsa_gqa8_f16tc_gathered_iq<0, true,  false><<<dim3(qb, 2, n_splits), 128, 0, stream>>>(d_q_rot + (size_t)q0 * 16 * 256, kv_ptrs, tk_q, g_scr, d_part_O + (size_t)q0 * 16 * n_splits * 256, d_part_m + (size_t)q0 * 16 * n_splits, d_part_l + (size_t)q0 * 16 * n_splits, pos_ptr, pos_imm + q0, n_splits);
                                    else                           k_qsa_gqa8_f16tc_gathered_iq<0, false, false><<<dim3(qb, 2, n_splits), 128, 0, stream>>>(d_q_rot + (size_t)q0 * 16 * 256, kv_ptrs, tk_q, g_scr, d_part_O + (size_t)q0 * 16 * n_splits * 256, d_part_m + (size_t)q0 * 16 * n_splits, d_part_l + (size_t)q0 * 16 * n_splits, pos_ptr, pos_imm + q0, n_splits);
                                } else if (kv_mode == 1) {
                                    k_qsa_gather_unique_kv_iq<1><<<dim3(256, 2), 128, 0, stream>>>(kv_ptrs, g_scr, nullptr);
                                    if (qsa_f16tc_v2 && qsa_kv_v2) k_qsa_gqa8_f16tc_gathered_iq<1, true,  true> <<<dim3(2, qb, n_splits), 128, 0, stream>>>(d_q_rot + (size_t)q0 * 16 * 256, kv_ptrs, tk_q, g_scr, d_part_O + (size_t)q0 * 16 * n_splits * 256, d_part_m + (size_t)q0 * 16 * n_splits, d_part_l + (size_t)q0 * 16 * n_splits, pos_ptr, pos_imm + q0, n_splits);
                                    else if (qsa_f16tc_v2)         k_qsa_gqa8_f16tc_gathered_iq<1, true,  false><<<dim3(qb, 2, n_splits), 128, 0, stream>>>(d_q_rot + (size_t)q0 * 16 * 256, kv_ptrs, tk_q, g_scr, d_part_O + (size_t)q0 * 16 * n_splits * 256, d_part_m + (size_t)q0 * 16 * n_splits, d_part_l + (size_t)q0 * 16 * n_splits, pos_ptr, pos_imm + q0, n_splits);
                                    else                           k_qsa_gqa8_f16tc_gathered_iq<1, false, false><<<dim3(qb, 2, n_splits), 128, 0, stream>>>(d_q_rot + (size_t)q0 * 16 * 256, kv_ptrs, tk_q, g_scr, d_part_O + (size_t)q0 * 16 * n_splits * 256, d_part_m + (size_t)q0 * 16 * n_splits, d_part_l + (size_t)q0 * 16 * n_splits, pos_ptr, pos_imm + q0, n_splits);
                                } else {
                                    k_qsa_gather_unique_kv_iq<2><<<dim3(256, 2), 128, 0, stream>>>(kv_ptrs, g_scr, nullptr);
                                    if (qsa_f16tc_v2 && qsa_kv_v2) k_qsa_gqa8_f16tc_gathered_iq<2, true,  true> <<<dim3(2, qb, n_splits), 128, 0, stream>>>(d_q_rot + (size_t)q0 * 16 * 256, kv_ptrs, tk_q, g_scr, d_part_O + (size_t)q0 * 16 * n_splits * 256, d_part_m + (size_t)q0 * 16 * n_splits, d_part_l + (size_t)q0 * 16 * n_splits, pos_ptr, pos_imm + q0, n_splits);
                                    else if (qsa_f16tc_v2)         k_qsa_gqa8_f16tc_gathered_iq<2, true,  false><<<dim3(qb, 2, n_splits), 128, 0, stream>>>(d_q_rot + (size_t)q0 * 16 * 256, kv_ptrs, tk_q, g_scr, d_part_O + (size_t)q0 * 16 * n_splits * 256, d_part_m + (size_t)q0 * 16 * n_splits, d_part_l + (size_t)q0 * 16 * n_splits, pos_ptr, pos_imm + q0, n_splits);
                                    else                           k_qsa_gqa8_f16tc_gathered_iq<2, false, false><<<dim3(qb, 2, n_splits), 128, 0, stream>>>(d_q_rot + (size_t)q0 * 16 * 256, kv_ptrs, tk_q, g_scr, d_part_O + (size_t)q0 * 16 * n_splits * 256, d_part_m + (size_t)q0 * 16 * n_splits, d_part_l + (size_t)q0 * 16 * n_splits, pos_ptr, pos_imm + q0, n_splits);
                                }
                            }
                        } else {
                            if (kv_mode == 0) {
                                if (qsa_f16tc_v2 && qsa_kv_v2) k_qsa_gqa8_f16tc_paged_iq<0, true,  true> <<<dim3(2, B, n_splits), 128, 0, stream>>>(d_q_rot, kv_ptrs, topk_arg, d_part_O, d_part_m, d_part_l, pos_ptr, pos_imm, n_splits);
                                else if (qsa_f16tc_v2)         k_qsa_gqa8_f16tc_paged_iq<0, true,  false><<<dim3(B, 2, n_splits), 128, 0, stream>>>(d_q_rot, kv_ptrs, topk_arg, d_part_O, d_part_m, d_part_l, pos_ptr, pos_imm, n_splits);
                                else                           k_qsa_gqa8_f16tc_paged_iq<0, false, false><<<dim3(B, 2, n_splits), 128, 0, stream>>>(d_q_rot, kv_ptrs, topk_arg, d_part_O, d_part_m, d_part_l, pos_ptr, pos_imm, n_splits);
                            } else if (kv_mode == 1) {
                                if (qsa_f16tc_v2 && qsa_kv_v2) k_qsa_gqa8_f16tc_paged_iq<1, true,  true> <<<dim3(2, B, n_splits), 128, 0, stream>>>(d_q_rot, kv_ptrs, topk_arg, d_part_O, d_part_m, d_part_l, pos_ptr, pos_imm, n_splits);
                                else if (qsa_f16tc_v2)         k_qsa_gqa8_f16tc_paged_iq<1, true,  false><<<dim3(B, 2, n_splits), 128, 0, stream>>>(d_q_rot, kv_ptrs, topk_arg, d_part_O, d_part_m, d_part_l, pos_ptr, pos_imm, n_splits);
                                else                           k_qsa_gqa8_f16tc_paged_iq<1, false, false><<<dim3(B, 2, n_splits), 128, 0, stream>>>(d_q_rot, kv_ptrs, topk_arg, d_part_O, d_part_m, d_part_l, pos_ptr, pos_imm, n_splits);
                            } else {
                                if (qsa_f16tc_v2 && qsa_kv_v2) k_qsa_gqa8_f16tc_paged_iq<2, true,  true> <<<dim3(2, B, n_splits), 128, 0, stream>>>(d_q_rot, kv_ptrs, topk_arg, d_part_O, d_part_m, d_part_l, pos_ptr, pos_imm, n_splits);
                                else if (qsa_f16tc_v2)         k_qsa_gqa8_f16tc_paged_iq<2, true,  false><<<dim3(B, 2, n_splits), 128, 0, stream>>>(d_q_rot, kv_ptrs, topk_arg, d_part_O, d_part_m, d_part_l, pos_ptr, pos_imm, n_splits);
                                else                           k_qsa_gqa8_f16tc_paged_iq<2, false, false><<<dim3(B, 2, n_splits), 128, 0, stream>>>(d_q_rot, kv_ptrs, topk_arg, d_part_O, d_part_m, d_part_l, pos_ptr, pos_imm, n_splits);
                            }
                        }
                    } else if (qsa_gather && use_sparse && B >= 2 && B <= 128 && d_pf_W_bf16 != nullptr) {
                        uint8_t* g_scr = reinterpret_cast<uint8_t*>(d_pf_W_bf16);
                        int max_u   = (kv_mode == 0) ? 4096 : ((kv_mode == 1) ? 8192 : 16384);
                        int ht_size = (B <= 8) ? 8192 : 32768;
                        k_qsa_union_remap_iq<<<1, 512, 0, stream>>>(topk_arg, g_scr, pos_ptr, pos_imm, B, max_u, ht_size, d_kv_has_ram);
                        if (kv_mode == 0) {
                            k_qsa_gather_unique_kv_iq<0><<<dim3(256, 2), 128, 0, stream>>>(kv_ptrs, g_scr, d_kv_has_ram);
                            k_qsa_splitkv_gqa8_gathered_iq<0><<<dim3(B, 2, n_splits), 256, 0, stream>>>(
                                d_q_rot, kv_ptrs, topk_arg, g_scr, d_part_O, d_part_m, d_part_l, pos_ptr, pos_imm, n_splits, tree_arg, d_kv_has_ram);
                        } else if (kv_mode == 1) {
                            k_qsa_gather_unique_kv_iq<1><<<dim3(256, 2), 128, 0, stream>>>(kv_ptrs, g_scr, d_kv_has_ram);
                            k_qsa_splitkv_gqa8_gathered_iq<1><<<dim3(B, 2, n_splits), 256, 0, stream>>>(
                                d_q_rot, kv_ptrs, topk_arg, g_scr, d_part_O, d_part_m, d_part_l, pos_ptr, pos_imm, n_splits, tree_arg, d_kv_has_ram);
                        } else {
                            k_qsa_gather_unique_kv_iq<2><<<dim3(256, 2), 128, 0, stream>>>(kv_ptrs, g_scr, d_kv_has_ram);
                            k_qsa_splitkv_gqa8_gathered_iq<2><<<dim3(B, 2, n_splits), 256, 0, stream>>>(
                                d_q_rot, kv_ptrs, topk_arg, g_scr, d_part_O, d_part_m, d_part_l, pos_ptr, pos_imm, n_splits, tree_arg, d_kv_has_ram);
                        }
                    } else {
                        if (kv_mode == 0) {
                            k_qsa_splitkv_gqa8_paged_iq<0><<<dim3(B, 2, n_splits), 256, 0, stream>>>(
                                d_q_rot, kv_ptrs, topk_arg,
                                d_part_O, d_part_m, d_part_l, pos_ptr, pos_imm, n_splits, tree_arg);
                        } else if (kv_mode == 1) {
                            k_qsa_splitkv_gqa8_paged_iq<1><<<dim3(B, 2, n_splits), 256, 0, stream>>>(
                                d_q_rot, kv_ptrs, topk_arg,
                                d_part_O, d_part_m, d_part_l, pos_ptr, pos_imm, n_splits, tree_arg);
                        } else {
                            k_qsa_splitkv_gqa8_paged_iq<2><<<dim3(B, 2, n_splits), 256, 0, stream>>>(
                                d_q_rot, kv_ptrs, topk_arg,
                                d_part_O, d_part_m, d_part_l, pos_ptr, pos_imm, n_splits, tree_arg);
                        }
                    }
                } else {
                    if (!is_verify && B >= 64) {
                        // Wave 4: GQA-8 FP16-TC Attention (3.23x faster prefill QSA across BF16/INT8/INT4 KV!)
                        if (kv_mode == 0) {
                            if (qsa_f16tc_v2 && qsa_kv_v2) k_qsa_gqa8_f16tc_iq<0, true,  true> <<<dim3(2, B, n_splits), 128, 0, stream>>>(d_q_rot, d_k_cache[qi], d_v_cache[qi], nullptr, nullptr, topk_arg, d_part_O, d_part_m, d_part_l, pos_ptr, pos_imm, n_splits);
                            else if (qsa_f16tc_v2)         k_qsa_gqa8_f16tc_iq<0, true,  false><<<dim3(B, 2, n_splits), 128, 0, stream>>>(d_q_rot, d_k_cache[qi], d_v_cache[qi], nullptr, nullptr, topk_arg, d_part_O, d_part_m, d_part_l, pos_ptr, pos_imm, n_splits);
                            else                           k_qsa_gqa8_f16tc_iq<0, false, false><<<dim3(B, 2, n_splits), 128, 0, stream>>>(d_q_rot, d_k_cache[qi], d_v_cache[qi], nullptr, nullptr, topk_arg, d_part_O, d_part_m, d_part_l, pos_ptr, pos_imm, n_splits);
                        } else if (kv_mode == 1) {
                            if (qsa_f16tc_v2 && qsa_kv_v2) k_qsa_gqa8_f16tc_iq<1, true,  true> <<<dim3(2, B, n_splits), 128, 0, stream>>>(d_q_rot, d_k_cache[qi], d_v_cache[qi], d_k_scales[qi], d_v_scales[qi], topk_arg, d_part_O, d_part_m, d_part_l, pos_ptr, pos_imm, n_splits);
                            else if (qsa_f16tc_v2)         k_qsa_gqa8_f16tc_iq<1, true,  false><<<dim3(B, 2, n_splits), 128, 0, stream>>>(d_q_rot, d_k_cache[qi], d_v_cache[qi], d_k_scales[qi], d_v_scales[qi], topk_arg, d_part_O, d_part_m, d_part_l, pos_ptr, pos_imm, n_splits);
                            else                           k_qsa_gqa8_f16tc_iq<1, false, false><<<dim3(B, 2, n_splits), 128, 0, stream>>>(d_q_rot, d_k_cache[qi], d_v_cache[qi], d_k_scales[qi], d_v_scales[qi], topk_arg, d_part_O, d_part_m, d_part_l, pos_ptr, pos_imm, n_splits);
                        } else {
                            if (qsa_f16tc_v2 && qsa_kv_v2) k_qsa_gqa8_f16tc_iq<2, true,  true> <<<dim3(2, B, n_splits), 128, 0, stream>>>(d_q_rot, d_k_cache[qi], d_v_cache[qi], d_k_scales[qi], d_v_scales[qi], topk_arg, d_part_O, d_part_m, d_part_l, pos_ptr, pos_imm, n_splits);
                            else if (qsa_f16tc_v2)         k_qsa_gqa8_f16tc_iq<2, true,  false><<<dim3(B, 2, n_splits), 128, 0, stream>>>(d_q_rot, d_k_cache[qi], d_v_cache[qi], d_k_scales[qi], d_v_scales[qi], topk_arg, d_part_O, d_part_m, d_part_l, pos_ptr, pos_imm, n_splits);
                            else                           k_qsa_gqa8_f16tc_iq<2, false, false><<<dim3(B, 2, n_splits), 128, 0, stream>>>(d_q_rot, d_k_cache[qi], d_v_cache[qi], d_k_scales[qi], d_v_scales[qi], topk_arg, d_part_O, d_part_m, d_part_l, pos_ptr, pos_imm, n_splits);
                        }
                    } else {
                        if (kv_mode == 0) {
                            k_qsa_splitkv_gqa8_iq<0><<<dim3(B, 2, n_splits), 256, 0, stream>>>(
                                d_q_rot, d_k_cache[qi], d_v_cache[qi], nullptr, nullptr, topk_arg,
                                d_part_O, d_part_m, d_part_l, pos_ptr, pos_imm, n_splits, tree_arg);
                        } else if (kv_mode == 1) {
                            k_qsa_splitkv_gqa8_iq<1><<<dim3(B, 2, n_splits), 256, 0, stream>>>(
                                d_q_rot, d_k_cache[qi], d_v_cache[qi], d_k_scales[qi], d_v_scales[qi], topk_arg,
                                d_part_O, d_part_m, d_part_l, pos_ptr, pos_imm, n_splits, tree_arg);
                        } else {
                            k_qsa_splitkv_gqa8_iq<2><<<dim3(B, 2, n_splits), 256, 0, stream>>>(
                                d_q_rot, d_k_cache[qi], d_v_cache[qi], d_k_scales[qi], d_v_scales[qi], topk_arg,
                                d_part_O, d_part_m, d_part_l, pos_ptr, pos_imm, n_splits, tree_arg);
                        }
                    }
                }
                k_qsa_splitkv_stage2_gate_q8<<<dim3(B, 16), 256, 0, stream>>>(
                    d_part_O, d_part_m, d_part_l, d_q_gate, d_attn_out, need_dense_q8 ? d_q8_4096 : nullptr, n_splits);
                prof_toc(StageProfiler::S_QSA_ATTN);
                prof_tic();
                used_sk2_out = launch_out_sk2(lw.attn_o);
                if (!used_sk2_out) {
                    blk_out_half = matmul_iq(lw.attn_o, d_attn_out, need_dense_q8 ? d_q8_4096 : nullptr, d_block_out, B, false, false, exact_path, nullptr, false, pf_half_fuse);
                }
                prof_toc(StageProfiler::S_QSA_PROJ);
            }

            // Attn HC Combine (fused Split-K=2 sum!) + Next FFN HC Norm + Inline Q8_1
            prof_tic();
            if (used_sk2_out) {
                k_hc_combine_cvec_norm_q8<false><<<dim3(B, 4), 256, 0, stream>>>(
                    d_hyper, d_block_out, nullptr, nullptr, nullptr, d_inj_w,
                    nullptr, 0.0f, lw.mhc_norm, d_normed, need_dense_q8 ? d_q8_8192 : nullptr,
                    d_sk2_part, B);
            } else if (hc_comb_spec) {
                if (need_dense_q8) {
                    k_hc_combine_cvec_norm_q8_spec<false, false, true, false><<<dim3(B, 4), 256, 0, stream>>>(
                        d_hyper, d_block_out, nullptr, nullptr, nullptr, d_inj_w,
                        nullptr, 0.0f, lw.mhc_norm, d_normed, d_q8_8192);
                } else if (blk_out_half) {
                    k_hc_combine_cvec_norm_q8_spec<false, false, false, true><<<dim3(B, 4), 256, 0, stream>>>(
                        d_hyper, d_block_out, nullptr, nullptr, nullptr, d_inj_w,
                        nullptr, 0.0f, lw.mhc_norm, d_normed, nullptr);
                } else {
                    k_hc_combine_cvec_norm_q8_spec<false, false, false, false><<<dim3(B, 4), 256, 0, stream>>>(
                        d_hyper, d_block_out, nullptr, nullptr, nullptr, d_inj_w,
                        nullptr, 0.0f, lw.mhc_norm, d_normed, nullptr);
                }
            } else {
                if (blk_out_half) {
                    k_hc_combine_cvec_norm_q8<true><<<dim3(B, 4), 256, 0, stream>>>(
                        d_hyper, d_block_out, nullptr, nullptr, nullptr, d_inj_w,
                        nullptr, 0.0f, lw.mhc_norm, d_normed, need_dense_q8 ? d_q8_8192 : nullptr);
                } else {
                    k_hc_combine_cvec_norm_q8<false><<<dim3(B, 4), 256, 0, stream>>>(
                        d_hyper, d_block_out, nullptr, nullptr, nullptr, d_inj_w,
                        nullptr, 0.0f, lw.mhc_norm, d_normed, need_dense_q8 ? d_q8_8192 : nullptr);
                }
            }

            // FFN Hyper-Connection Input Mix (always emit d_q8_2048 for MoE_GU!)
            run_hc_down_inj(lw.mhc_down_inj);
            run_hc_up_mix(lw.mhc_up, d_q8_2048);
            prof_toc(StageProfiler::S_HC);

            // Exp 2.5 / Wave 7: Concurrent Shared Expert (stream_aux) overlapped with MoE (stream) — 0 data dependency!
            bool do_sh_overlap = (!DO_PROF && shared_overlap && exact_path && !(do_ple_async && l == 0));
            cudaStream_t sh_st = do_sh_overlap ? stream_aux : stream;
            if (do_sh_overlap) {
                CUDA_CHECK(cudaEventRecord(ev_aux_fork, stream));
                CUDA_CHECK(cudaStreamWaitEvent(stream_aux, ev_aux_fork, 0));
            }
            prof_tic();
            if (!sh_gate_fuse) {
                k_sh_gate_dot_f32<<<B, 256, 0, sh_st>>>(lw.moe_sh_gate, d_mixed, d_sh_gate_f32);
            }
            bool sh_gu_half = false;
            if (exact_path && lw.moe_sh_g.is_s8tc && lw.moe_sh_u.is_s8tc
                && lw.moe_sh_g.gtype == lw.moe_sh_u.gtype && lw.moe_sh_g.N == lw.moe_sh_u.N && lw.moe_sh_g.K == lw.moe_sh_u.K) {
                int dual_g = 2 * ((lw.moe_sh_g.N + 15) >> 4); // 64 blocks = 78% SM in 1 launch!
                auto launch_sh_dual = [&](auto bt_tag) {
                    constexpr int BT = decltype(bt_tag)::value;
                    int gy = (B + BT * 8 - 1) / (BT * 8);
                    if (s8tc_pf && BT == 1) {
                        #define CALL_SH_DUAL_PF(GT) k_s8tc_packed_dual_16r_sk4<GT, BT, true><<<dim3(dual_g, gy), 128, 0, sh_st>>>(lw.moe_sh_g.ptr, lw.moe_sh_u.ptr, d_q8_2048, d_sh_g, d_sh_u, lw.moe_sh_g.N, lw.moe_sh_g.K, B)
                        DISPATCH_S8TC_TYPE(lw.moe_sh_g.gtype, CALL_SH_DUAL_PF);
                        #undef CALL_SH_DUAL_PF
                    } else {
                        #define CALL_SH_DUAL(GT) k_s8tc_packed_dual_16r_sk4<GT, BT, false><<<dim3(dual_g, gy), 128, 0, sh_st>>>(lw.moe_sh_g.ptr, lw.moe_sh_u.ptr, d_q8_2048, d_sh_g, d_sh_u, lw.moe_sh_g.N, lw.moe_sh_g.K, B)
                        DISPATCH_S8TC_TYPE(lw.moe_sh_g.gtype, CALL_SH_DUAL);
                        #undef CALL_SH_DUAL
                    }
                };
                if      (B <= 8)  launch_sh_dual(std::integral_constant<int, 1>{});
                else if (B <= 16) launch_sh_dual(std::integral_constant<int, 2>{});
                else              launch_sh_dual(std::integral_constant<int, 4>{});
            } else {
                bool sh_reuse = (!exact_path && lw.moe_sh_g.is_s8tc);
                bool can_gu_h = (pf_half_fuse && lw.moe_sh_g.is_s8tc && lw.moe_sh_u.is_s8tc);
                bool gh = matmul_iq(lw.moe_sh_g, d_mixed, d_q8_2048, d_sh_g, B, false, false, exact_path, sh_st, false, can_gu_h);
                bool uh = matmul_iq(lw.moe_sh_u, d_mixed, d_q8_2048, d_sh_u, B, false, false, exact_path, sh_st, sh_reuse, can_gu_h);
                sh_gu_half = (gh && uh);
            }
            if (sh_gate_fuse) {
                if (sh_gu_half) k_swiglu_512_shgate_q8<true> <<<B, 256, 0, sh_st>>>(lw.moe_sh_gate, d_mixed, d_sh_gate_f32, d_sh_g, d_sh_u, d_sh_act, need_dense_q8 ? d_q8_512 : nullptr);
                else            k_swiglu_512_shgate_q8<false><<<B, 256, 0, sh_st>>>(lw.moe_sh_gate, d_mixed, d_sh_gate_f32, d_sh_g, d_sh_u, d_sh_act, need_dense_q8 ? d_q8_512 : nullptr);
            } else {
                if (sh_gu_half) k_swiglu_512_to_q8<true> <<<dim3(B, 16), 32, 0, sh_st>>>(d_sh_g, d_sh_u, d_sh_act, need_dense_q8 ? d_q8_512 : nullptr);
                else            k_swiglu_512_to_q8<false><<<dim3(B, 16), 32, 0, sh_st>>>(d_sh_g, d_sh_u, d_sh_act, need_dense_q8 ? d_q8_512 : nullptr);
            }
            bool sh_out_half = matmul_iq(lw.moe_sh_d, d_sh_act, need_dense_q8 ? d_q8_512 : nullptr, d_sh_out, B, false, false, exact_path, sh_st, false, pf_half_fuse && !is_verify && B > 64);
            if (do_sh_overlap) {
                CUDA_CHECK(cudaEventRecord(ev_aux_join, stream_aux));
            }
            prof_toc(StageProfiler::S_SHARED);

            // MoE Router (F32) -> Wave 8/9/Phase 7 Fused Top-8 Softmax + Group Sort (or Hybrid GPU+CPU Doorbell on <=12GB!)
            prof_tic();
            matmul_iq(lw.moe_router, d_mixed, d_q8_2048, d_router_logits, B, true, false, exact_path);
            bool use_stile_gu = gtype_supports_moe_stile(lw.gu_type);
            bool use_stile_dn = gtype_supports_moe_stile(lw.dn_type);
            bool use_hyb_gu   = use_stile_gu || gtype_supports_moe_s8tc(lw.gu_type);
            bool use_hyb_dn   = use_stile_dn || gtype_supports_moe_s8tc(lw.dn_type);
            bool use_hybrid_dec = (hybrid_offload && exact_path && B <= 8 && d_exp_hist == nullptr && use_hyb_gu && use_hyb_dn);
            bool use_dyn_topk   = (moe_topk_thresh < 1.0f && moe_min_k < 8);
            bool use_fused_rg   = (exact_path && B <= 8 && d_exp_hist == nullptr && (use_stile_gu || use_stile_dn || (router_fuse && B >= 2)));
            if (use_hybrid_dec) {
                size_t bsz_a = align256(lw.blob_bytes);
                k_router_topk8_group_hybrid_iq<<<1, 256, 0, stream>>>(
                    d_router_logits, B, l, d_exp_in_vram + l * NUM_EXPERTS, d_q8_2048,
                    d_topk_w, d_exp_off, d_act_exp, d_n_act, d_sorted_tok, d_sorted_slot,
                    d_step_exp_hits + l * NUM_EXPERTS, d_doorbell_seq, d_doorbell_exp_seq, d_doorbell,
                    lw.d_exp_ptrs, d_dec_exp_ptrs, d_gpu_cold_ids, d_pf_stage[0], bsz_a, PF_STAGE_CAP, uva_cold_min, gpu_cold_pct);
                // Wave 12.5: 16 persistent blocks on stream_copy (saturates 25 GB/s PCIe with ZERO SM starvation of HOT MoE!)
                CUDA_CHECK(cudaEventRecord(ev_stage_fork, stream));
                CUDA_CHECK(cudaStreamWaitEvent(stream_copy, ev_stage_fork, 0));
                k_stage_uva_cold_iq<<<16, 256, 0, stream_copy>>>(
                    lw.d_exp_ptrs, d_gpu_cold_ids, d_doorbell_exp_seq, d_pf_stage[0], lw.blob_bytes, bsz_a);
                CUDA_CHECK(cudaEventRecord(ev_stage_join, stream_copy));
            } else if (use_fused_rg) {
                if (use_dyn_topk) {
                    k_router_topk8_group_b8_iq<<<1, 256, 0, stream>>>(
                        d_router_logits, B, d_topk_ids, d_topk_w,
                        d_exp_cnt, d_exp_off, d_act_exp, d_n_act, d_sorted_tok, d_sorted_slot,
                        moe_topk_thresh, moe_min_k);
                } else {
                    k_router_topk8_group_b8_iq<<<1, 256, 0, stream>>>(
                        d_router_logits, B, d_topk_w, d_exp_off, d_act_exp, d_n_act, d_sorted_tok, d_sorted_slot);
                }
            } else {
                k_router_topk8_1bar_iq<<<(B + 7) / 8, 256, 0, stream>>>(d_router_logits, d_topk_ids, d_topk_w, B, moe_topk_thresh, moe_min_k);
                if (d_exp_hist != nullptr && !is_verify) {
                    launch_acc_exp_hist(l, B);
                }
            }

            // MoE Routed Experts (Unified Hot-VRAM / Wave 9 Hybrid CPU+DMA / Wave 10 s8tc_stile!)
            if (exact_path && B == 1 && !use_stile_gu && !use_stile_dn && !use_hybrid_dec) {
                prof_toc(StageProfiler::S_MOE_ROUTE);
                prof_tic();
                #define CALL_MOE_GU_T1(GT) k_moe_gu_silu_q8_t1<GT><<<dim3(8, 16), 256, 0, stream>>>(lw.d_exp_ptrs, d_topk_ids, d_q8_2048, d_moe_inter_q8, lw.gu_row_bytes, lw.up_off)
                DISPATCH_GGML_TYPE(lw.gu_type, CALL_MOE_GU_T1);
                #undef CALL_MOE_GU_T1
                prof_toc(StageProfiler::S_MOE_GU);
                prof_tic();
                if (moe_v2) {
                    #define CALL_MOE_DN_T1V2(GT) k_moe_down_t1_v2<GT><<<dim3(8, 128), 256, 0, stream>>>(lw.d_exp_ptrs, d_topk_ids, d_topk_w, d_moe_inter_q8, d_moe_part8, lw.dn_row_bytes, lw.dn_off)
                    DISPATCH_GGML_TYPE(lw.dn_type, CALL_MOE_DN_T1V2);
                    #undef CALL_MOE_DN_T1V2
                } else {
                    #define CALL_MOE_DN_T1(GT) k_moe_down_t1<GT><<<dim3(8, 256), 128, 0, stream>>>(lw.d_exp_ptrs, d_topk_ids, d_topk_w, d_moe_inter_q8, d_moe_part8, lw.dn_row_bytes, lw.dn_off)
                    DISPATCH_GGML_TYPE(lw.dn_type, CALL_MOE_DN_T1);
                    #undef CALL_MOE_DN_T1
                }
                prof_toc(StageProfiler::S_MOE_DOWN);
            } else {
                bool use_wl = (!exact_path);
                if (!use_fused_rg && !use_hybrid_dec) {
                    k_moe_group_tokens_wl<64><<<1, 256, 0, stream>>>(
                        d_topk_ids, B, d_exp_cnt, d_exp_off, d_act_exp, d_n_act, d_sorted_tok, d_sorted_slot,
                        use_wl ? d_tile_exp : nullptr, use_wl ? d_tile_start : nullptr,
                        use_wl ? d_tile_cnt : nullptr, use_wl ? d_n_tiles : nullptr);
                }
                prof_toc(StageProfiler::S_MOE_ROUTE);
                int max_exp_grid = (B == 1) ? 8 : ((B <= 8) ? 64 : ((B <= 16) ? 128 : 256));
                int gu_grid = (B == 1) ? std::max(128, num_sms * 2) : (num_sms * 4);
                int dn_grid = (B == 1) ? std::max(256, num_sms * 6) : (num_sms * 8);
                if (exact_path) {
                    // 1. Run HOT VRAM experts IMMEDIATELY on `stream` (100% pure HBM, overlapped with cold PCIe staging + CPU!)
                    const uint8_t* const* hot_ptrs = lw.d_exp_ptrs;
                    prof_tic();
                    if (use_stile_gu) {
                        #define CALL_MOE_GU_ST(GT) k_moe_gu_silu_s8tc_stile<GT><<<gu_grid, 256, 0, stream>>>(hot_ptrs, d_act_exp, d_n_act, d_exp_off, d_sorted_tok, d_q8_2048, d_moe_inter_q8, lw.up_off)
                        DISPATCH_MOE_STILE_TYPE(lw.gu_type, CALL_MOE_GU_ST);
                        #undef CALL_MOE_GU_ST
                    } else if (B <= 16 && moe_v2) {
                        #define CALL_MOE_GU_GRP2(GT) k_moe_gu_silu_q8_grouped_v2<GT><<<dim3(max_exp_grid, 16), 256, 0, stream>>>(hot_ptrs, d_act_exp, d_n_act, d_exp_off, d_sorted_tok, d_q8_2048, d_moe_inter_q8, lw.gu_row_bytes, lw.up_off)
                        DISPATCH_GGML_TYPE(lw.gu_type, CALL_MOE_GU_GRP2);
                        #undef CALL_MOE_GU_GRP2
                    } else {
                        #define CALL_MOE_GU_PF8(GT) k_moe_gu_silu_q8_pf<GT><<<dim3(max_exp_grid, 16), 256, 0, stream>>>(hot_ptrs, d_act_exp, d_n_act, d_exp_off, d_sorted_tok, d_q8_2048, d_moe_inter_q8, lw.gu_row_bytes, lw.up_off)
                        DISPATCH_GGML_TYPE(lw.gu_type, CALL_MOE_GU_PF8);
                        #undef CALL_MOE_GU_PF8
                    }
                    prof_toc(StageProfiler::S_MOE_GU);
                    prof_tic();
                    if (use_stile_dn) {
                        #define CALL_MOE_DN_ST(GT) k_moe_down_s8tc_stile<GT><<<dn_grid, 128, 0, stream>>>(hot_ptrs, d_act_exp, d_n_act, d_exp_off, d_sorted_tok, d_sorted_slot, d_topk_w, d_moe_inter_q8, d_moe_part8, lw.dn_off)
                        DISPATCH_MOE_STILE_TYPE(lw.dn_type, CALL_MOE_DN_ST);
                        #undef CALL_MOE_DN_ST
                    } else if (moe_v2) {
                        if (moe_dn4 && B <= 8) {
                            #define CALL_MOE_DN_GRP2M4(GT) k_moe_down_grouped_v2<GT, true><<<dim3(max_exp_grid, 128), 256, 0, stream>>>(hot_ptrs, d_act_exp, d_n_act, d_exp_off, d_sorted_tok, d_sorted_slot, d_topk_w, d_moe_inter_q8, d_moe_part8, lw.dn_row_bytes, lw.dn_off)
                            DISPATCH_GGML_TYPE(lw.dn_type, CALL_MOE_DN_GRP2M4);
                            #undef CALL_MOE_DN_GRP2M4
                        } else {
                            #define CALL_MOE_DN_GRP2(GT) k_moe_down_grouped_v2<GT, false><<<dim3(max_exp_grid, 128), 256, 0, stream>>>(hot_ptrs, d_act_exp, d_n_act, d_exp_off, d_sorted_tok, d_sorted_slot, d_topk_w, d_moe_inter_q8, d_moe_part8, lw.dn_row_bytes, lw.dn_off)
                            DISPATCH_GGML_TYPE(lw.dn_type, CALL_MOE_DN_GRP2);
                            #undef CALL_MOE_DN_GRP2
                        }
                    } else {
                        #define CALL_MOE_DN_GRP(GT) k_moe_down_grouped<GT><<<dim3(max_exp_grid, 256), 128, 0, stream>>>(hot_ptrs, d_act_exp, d_n_act, d_exp_off, d_sorted_tok, d_sorted_slot, d_topk_w, d_moe_inter_q8, d_moe_part8, lw.dn_row_bytes, lw.dn_off)
                        DISPATCH_GGML_TYPE(lw.dn_type, CALL_MOE_DN_GRP);
                        #undef CALL_MOE_DN_GRP
                    }
                    if (use_hybrid_dec) {
                        // 2. Join overlapped PCIe staging on stream_copy -> compute STAGED cold experts from pure HBM!
                        CUDA_CHECK(cudaStreamWaitEvent(stream, ev_stage_join, 0));
                        const int* d_n_gc = reinterpret_cast<const int*>(d_doorbell_exp_seq + 2);
                        int stg_gu_grid = num_sms * 2;
                        int stg_dn_grid = num_sms * 4;
                        if (use_stile_gu) {
                            #define CALL_MOE_GU_ST2(GT) k_moe_gu_silu_s8tc_stile<GT><<<stg_gu_grid, 256, 0, stream>>>(d_dec_exp_ptrs, d_gpu_cold_ids, d_n_gc, d_exp_off, d_sorted_tok, d_q8_2048, d_moe_inter_q8, lw.up_off)
                            DISPATCH_MOE_STILE_TYPE(lw.gu_type, CALL_MOE_GU_ST2);
                            #undef CALL_MOE_GU_ST2
                        } else {
                            #define CALL_MOE_GU_PF2(GT) k_moe_gu_silu_q8_pf<GT><<<dim3(PF_STAGE_CAP, 16), 256, 0, stream>>>(d_dec_exp_ptrs, d_gpu_cold_ids, d_n_gc, d_exp_off, d_sorted_tok, d_q8_2048, d_moe_inter_q8, lw.gu_row_bytes, lw.up_off)
                            DISPATCH_GGML_TYPE(lw.gu_type, CALL_MOE_GU_PF2);
                            #undef CALL_MOE_GU_PF2
                        }
                        if (use_stile_dn) {
                            #define CALL_MOE_DN_ST2(GT) k_moe_down_s8tc_stile<GT><<<stg_dn_grid, 128, 0, stream>>>(d_dec_exp_ptrs, d_gpu_cold_ids, d_n_gc, d_exp_off, d_sorted_tok, d_sorted_slot, d_topk_w, d_moe_inter_q8, d_moe_part8, lw.dn_off)
                            DISPATCH_MOE_STILE_TYPE(lw.dn_type, CALL_MOE_DN_ST2);
                            #undef CALL_MOE_DN_ST2
                        } else {
                            #define CALL_MOE_DN_GRP2(GT) k_moe_down_grouped<GT><<<dim3(PF_STAGE_CAP, 256), 128, 0, stream>>>(d_dec_exp_ptrs, d_gpu_cold_ids, d_n_gc, d_exp_off, d_sorted_tok, d_sorted_slot, d_topk_w, d_moe_inter_q8, d_moe_part8, lw.dn_row_bytes, lw.dn_off)
                            DISPATCH_GGML_TYPE(lw.dn_type, CALL_MOE_DN_GRP2);
                            #undef CALL_MOE_DN_GRP2
                        }
                        // 3. Wait for NUMA-interleaved CPU AVX2 cold experts and scatter cold rows into d_moe_part8!
                        k_hybrid_wait_cpu_iq<<<1, 32, 0, stream>>>(d_doorbell, d_doorbell_exp_seq);
                        k_hybrid_scatter_cold_iq<<<64, 256, 0, stream>>>(d_doorbell, d_doorbell_exp_seq, d_moe_part8);
                    }
                    prof_toc(StageProfiler::S_MOE_DOWN);
                } else if (hybrid_offload && use_hyb_gu && use_hyb_dn) {
                    // Wave 9 Prefill (B > 64 on <=12GB GPUs): Overlap HOT-VRAM MoE with Double-Buffered 25 GB/s DMA Staging!
                    CUDA_CHECK(cudaMemcpyAsync(h_pf_exp_off, d_exp_off, 257 * sizeof(int), cudaMemcpyDeviceToHost, stream));
                    CUDA_CHECK(cudaStreamSynchronize(stream));

                    // Build HOT work-tiles (into dedicated h_pf_hot_buf!) & active COLD expert list
                    int n_hot_tiles = 0;
                    int* hot_exp   = h_pf_hot_buf;
                    int* hot_start = hot_exp + PF_TILE_CAP;
                    int* hot_cnt   = hot_start + PF_TILE_CAP;
                    int cold_list[NUM_EXPERTS];
                    int n_cold_act = 0;
                    for (int e = 0; e < NUM_EXPERTS; ++e) {
                        int st = h_pf_exp_off[e];
                        int cnt = h_pf_exp_off[e + 1] - st;
                        if (cnt <= 0) continue;
                        h_pf_prompt_hits[l * NUM_EXPERTS + e] += cnt;
                        if (exp_vram_slot[l * NUM_EXPERTS + e] >= 0) {
                            for (int off = 0; off < cnt; off += 64) {
                                hot_exp[n_hot_tiles]   = e;
                                hot_start[n_hot_tiles] = st + off;
                                hot_cnt[n_hot_tiles]   = std::min(64, cnt - off);
                                n_hot_tiles++;
                            }
                        } else {
                            cold_list[n_cold_act++] = e;
                        }
                    }

                    const size_t bsz = lw.blob_bytes;
                    const size_t bsz_a = align256(bsz);
                    auto stage_cold_batch = [&](int b_idx, int c0, int c1) -> int {
                        const int buf = b_idx & 1;
                        if (b_idx >= 2) {
                            CUDA_CHECK(cudaEventSynchronize(ev_dma[buf]));
                            CUDA_CHECK(cudaStreamWaitEvent(stream_copy, ev_comp[buf], 0));
                        }
                        int n_btiles = 0;
                        int* te = h_pf_tile_buf[buf];
                        int* ts = te + PF_TILE_CAP;
                        int* tc = ts + PF_TILE_CAP;
                        int slot = 0;
                        for (int ci = c0; ci < c1; ) {
                            int e_start = cold_list[ci];
                            int run = 1;
                            while (ci + run < c1 && cold_list[ci + run] == e_start + run) run++;
                            size_t copy_bytes = (size_t)(run - 1) * bsz_a + bsz;
                            CUDA_CHECK(cudaMemcpyAsync(
                                d_pf_stage[buf] + (size_t)slot * bsz_a,
                                h_exp_host_ptrs[l * NUM_EXPERTS + e_start],
                                copy_bytes, cudaMemcpyHostToDevice, stream_copy));
                            for (int r = 0; r < run; ++r) {
                                int e = e_start + r;
                                h_pf_stage_ptrs[buf][e] = d_pf_stage[buf] + (size_t)(slot + r) * bsz_a;
                                int st = h_pf_exp_off[e];
                                int cnt = h_pf_exp_off[e + 1] - st;
                                for (int off = 0; off < cnt; off += 64) {
                                    te[n_btiles] = e;
                                    ts[n_btiles] = st + off;
                                    tc[n_btiles] = std::min(64, cnt - off);
                                    n_btiles++;
                                }
                            }
                            slot += run;
                            ci += run;
                        }
                        te[3 * PF_TILE_CAP] = n_btiles;
                        CUDA_CHECK(cudaMemcpyAsync(d_pf_stage_ptrs[buf], h_pf_stage_ptrs[buf], NUM_EXPERTS * sizeof(uint8_t*), cudaMemcpyHostToDevice, stream_copy));
                        CUDA_CHECK(cudaMemcpyAsync(d_pf_tile_exp[buf],   te, n_btiles * sizeof(int), cudaMemcpyHostToDevice, stream_copy));
                        CUDA_CHECK(cudaMemcpyAsync(d_pf_tile_start[buf], ts, n_btiles * sizeof(int), cudaMemcpyHostToDevice, stream_copy));
                        CUDA_CHECK(cudaMemcpyAsync(d_pf_tile_cnt[buf],   tc, n_btiles * sizeof(int), cudaMemcpyHostToDevice, stream_copy));
                        CUDA_CHECK(cudaMemcpyAsync(d_pf_n_tiles[buf],    &te[3 * PF_TILE_CAP], sizeof(int), cudaMemcpyHostToDevice, stream_copy));
                        CUDA_CHECK(cudaEventRecord(ev_dma[buf], stream_copy));
                        return n_btiles;
                    };

                    int n_batches = (n_cold_act + PF_STAGE_CAP - 1) / PF_STAGE_CAP;
                    int next_ntiles = 0;
                    if (n_batches > 0) {
                        next_ntiles = stage_cold_batch(0, 0, std::min(PF_STAGE_CAP, n_cold_act));
                    }

                    if (n_hot_tiles > 0) {
                        hot_exp[3 * PF_TILE_CAP] = n_hot_tiles;
                        CUDA_CHECK(cudaMemcpyAsync(d_tile_exp,   hot_exp,   n_hot_tiles * sizeof(int), cudaMemcpyHostToDevice, stream));
                        CUDA_CHECK(cudaMemcpyAsync(d_tile_start, hot_start, n_hot_tiles * sizeof(int), cudaMemcpyHostToDevice, stream));
                        CUDA_CHECK(cudaMemcpyAsync(d_tile_cnt,   hot_cnt,   n_hot_tiles * sizeof(int), cudaMemcpyHostToDevice, stream));
                        CUDA_CHECK(cudaMemcpyAsync(d_n_tiles,    &hot_exp[3 * PF_TILE_CAP], sizeof(int), cudaMemcpyHostToDevice, stream));
                        int hot_grid = std::max(1, n_hot_tiles);
                        if (use_stile_gu) {
                            #define CALL_MOE_GU_HOT(GT) k_moe_gu_silu_s8tc_pf_stile<GT><<<dim3(hot_grid, 16), 256, 0, stream>>>(lw.d_exp_ptrs, d_tile_exp, d_tile_start, d_tile_cnt, d_n_tiles, d_sorted_tok, d_q8_2048, d_moe_inter_q8, lw.up_off)
                            DISPATCH_MOE_STILE_TYPE(lw.gu_type, CALL_MOE_GU_HOT);
                            #undef CALL_MOE_GU_HOT
                        } else {
                            #define CALL_MOE_GU_HOTW(GT) k_moe_gu_silu_s8tc_pf_wl<GT><<<dim3(hot_grid, 16), 256, 0, stream>>>(lw.d_exp_ptrs, d_tile_exp, d_tile_start, d_tile_cnt, d_n_tiles, d_sorted_tok, d_q8_2048, d_moe_inter_q8, lw.gu_row_bytes, lw.up_off)
                            DISPATCH_MOE_S8TC_TYPE(lw.gu_type, CALL_MOE_GU_HOTW);
                            #undef CALL_MOE_GU_HOTW
                        }
                        if (use_stile_dn) {
                            #define CALL_MOE_DN_HOT(GT) k_moe_down_s8tc_pf_stile<GT><<<dim3(hot_grid, 64), 256, 0, stream>>>(lw.d_exp_ptrs, d_tile_exp, d_tile_start, d_tile_cnt, d_n_tiles, d_sorted_tok, d_sorted_slot, d_topk_w, d_moe_inter_q8, d_moe_part8, lw.dn_off)
                            DISPATCH_MOE_STILE_TYPE(lw.dn_type, CALL_MOE_DN_HOT);
                            #undef CALL_MOE_DN_HOT
                        } else {
                            #define CALL_MOE_DN_HOTW(GT) k_moe_down_s8tc_pf_wl<GT><<<dim3(hot_grid, 64), 256, 0, stream>>>(lw.d_exp_ptrs, d_tile_exp, d_tile_start, d_tile_cnt, d_n_tiles, d_sorted_tok, d_sorted_slot, d_topk_w, d_moe_inter_q8, d_moe_part8, lw.dn_row_bytes, lw.dn_off)
                            DISPATCH_MOE_S8TC_TYPE(lw.dn_type, CALL_MOE_DN_HOTW);
                            #undef CALL_MOE_DN_HOTW
                        }
                    }

                    for (int b = 0; b < n_batches; ++b) {
                        const int buf = b & 1;
                        const int cur_ntiles = next_ntiles;
                        if (b + 1 < n_batches) {
                            int c0 = (b + 1) * PF_STAGE_CAP;
                            int c1 = std::min(c0 + PF_STAGE_CAP, n_cold_act);
                            next_ntiles = stage_cold_batch(b + 1, c0, c1);
                        }
                        CUDA_CHECK(cudaStreamWaitEvent(stream, ev_dma[buf], 0));
                        int cg = std::max(1, cur_ntiles);
                        if (use_stile_gu) {
                            #define CALL_MOE_GU_STG(GT) k_moe_gu_silu_s8tc_pf_stile<GT><<<dim3(cg, 16), 256, 0, stream>>>(d_pf_stage_ptrs[buf], d_pf_tile_exp[buf], d_pf_tile_start[buf], d_pf_tile_cnt[buf], d_pf_n_tiles[buf], d_sorted_tok, d_q8_2048, d_moe_inter_q8, lw.up_off)
                            DISPATCH_MOE_STILE_TYPE(lw.gu_type, CALL_MOE_GU_STG);
                            #undef CALL_MOE_GU_STG
                        } else {
                            #define CALL_MOE_GU_STGW(GT) k_moe_gu_silu_s8tc_pf_wl<GT><<<dim3(cg, 16), 256, 0, stream>>>(d_pf_stage_ptrs[buf], d_pf_tile_exp[buf], d_pf_tile_start[buf], d_pf_tile_cnt[buf], d_pf_n_tiles[buf], d_sorted_tok, d_q8_2048, d_moe_inter_q8, lw.gu_row_bytes, lw.up_off)
                            DISPATCH_MOE_S8TC_TYPE(lw.gu_type, CALL_MOE_GU_STGW);
                            #undef CALL_MOE_GU_STGW
                        }
                        if (use_stile_dn) {
                            #define CALL_MOE_DN_STG(GT) k_moe_down_s8tc_pf_stile<GT><<<dim3(cg, 64), 256, 0, stream>>>(d_pf_stage_ptrs[buf], d_pf_tile_exp[buf], d_pf_tile_start[buf], d_pf_tile_cnt[buf], d_pf_n_tiles[buf], d_sorted_tok, d_sorted_slot, d_topk_w, d_moe_inter_q8, d_moe_part8, lw.dn_off)
                            DISPATCH_MOE_STILE_TYPE(lw.dn_type, CALL_MOE_DN_STG);
                            #undef CALL_MOE_DN_STG
                        } else {
                            #define CALL_MOE_DN_STGW(GT) k_moe_down_s8tc_pf_wl<GT><<<dim3(cg, 64), 256, 0, stream>>>(d_pf_stage_ptrs[buf], d_pf_tile_exp[buf], d_pf_tile_start[buf], d_pf_tile_cnt[buf], d_pf_n_tiles[buf], d_sorted_tok, d_sorted_slot, d_topk_w, d_moe_inter_q8, d_moe_part8, lw.dn_row_bytes, lw.dn_off)
                            DISPATCH_MOE_S8TC_TYPE(lw.dn_type, CALL_MOE_DN_STGW);
                            #undef CALL_MOE_DN_STGW
                        }
                        CUDA_CHECK(cudaEventRecord(ev_comp[buf], stream));
                    }
                    if (n_batches > 0) {
                        CUDA_CHECK(cudaStreamSynchronize(stream_copy));
                    }
                } else {
                    // Wave 4.6/6/10 Prefill (B > 64, 100% VRAM): Coalesced Super-Tile & 64-Token Work-Tile Direct-INT8-TC!
                    int wl_grid = (B <= 1024) ? 384 : 512;
                    prof_tic();
                    if (use_stile_gu) {
                        #define CALL_MOE_GU_PFST(GT) k_moe_gu_silu_s8tc_pf_stile<GT><<<dim3(wl_grid, 16), 256, 0, stream>>>(lw.d_exp_ptrs, d_tile_exp, d_tile_start, d_tile_cnt, d_n_tiles, d_sorted_tok, d_q8_2048, d_moe_inter_q8, lw.up_off)
                        DISPATCH_MOE_STILE_TYPE(lw.gu_type, CALL_MOE_GU_PFST);
                        #undef CALL_MOE_GU_PFST
                    } else if (gtype_supports_moe_s8tc(lw.gu_type)) {
                        #define CALL_MOE_GU_WL(GT) k_moe_gu_silu_s8tc_pf_wl<GT><<<dim3(wl_grid, 16), 256, 0, stream>>>(lw.d_exp_ptrs, d_tile_exp, d_tile_start, d_tile_cnt, d_n_tiles, d_sorted_tok, d_q8_2048, d_moe_inter_q8, lw.gu_row_bytes, lw.up_off)
                        DISPATCH_MOE_S8TC_TYPE(lw.gu_type, CALL_MOE_GU_WL);
                        #undef CALL_MOE_GU_WL
                    } else {
                        #define CALL_MOE_GU_PF(GT) k_moe_gu_silu_q8_pf<GT><<<dim3(256, 16), 256, 0, stream>>>(lw.d_exp_ptrs, d_act_exp, d_n_act, d_exp_off, d_sorted_tok, d_q8_2048, d_moe_inter_q8, lw.gu_row_bytes, lw.up_off)
                        DISPATCH_GGML_TYPE(lw.gu_type, CALL_MOE_GU_PF);
                        #undef CALL_MOE_GU_PF
                    }
                    prof_toc(StageProfiler::S_MOE_GU);
                    prof_tic();
                    if (use_stile_dn) {
                        #define CALL_MOE_DN_PFST(GT) k_moe_down_s8tc_pf_stile<GT><<<dim3(wl_grid, 64), 256, 0, stream>>>(lw.d_exp_ptrs, d_tile_exp, d_tile_start, d_tile_cnt, d_n_tiles, d_sorted_tok, d_sorted_slot, d_topk_w, d_moe_inter_q8, d_moe_part8, lw.dn_off)
                        DISPATCH_MOE_STILE_TYPE(lw.dn_type, CALL_MOE_DN_PFST);
                        #undef CALL_MOE_DN_PFST
                    } else if (gtype_supports_moe_s8tc(lw.dn_type)) {
                        #define CALL_MOE_DN_WL(GT) k_moe_down_s8tc_pf_wl<GT><<<dim3(wl_grid, 64), 256, 0, stream>>>(lw.d_exp_ptrs, d_tile_exp, d_tile_start, d_tile_cnt, d_n_tiles, d_sorted_tok, d_sorted_slot, d_topk_w, d_moe_inter_q8, d_moe_part8, lw.dn_row_bytes, lw.dn_off)
                        DISPATCH_MOE_S8TC_TYPE(lw.dn_type, CALL_MOE_DN_WL);
                        #undef CALL_MOE_DN_WL
                    } else {
                        #define CALL_MOE_DN_PF(GT) k_moe_down_grouped<GT><<<dim3(256, 256), 128, 0, stream>>>(lw.d_exp_ptrs, d_act_exp, d_n_act, d_exp_off, d_sorted_tok, d_sorted_slot, d_topk_w, d_moe_inter_q8, d_moe_part8, lw.dn_row_bytes, lw.dn_off)
                        DISPATCH_GGML_TYPE(lw.dn_type, CALL_MOE_DN_PF);
                        #undef CALL_MOE_DN_PF
                    }
                    prof_toc(StageProfiler::S_MOE_DOWN);
                }
            }

            // FFN HC Combine (+ fused optional --cvec projection!) + Next Layer Attn HC Norm!
            // Keep FP32 direct combine across ALL verify sizes (B<=64) for 100% 0-DIFF; use 1-read pre-reducer on prefill!
            if (do_sh_overlap) {
                CUDA_CHECK(cudaStreamWaitEvent(stream, ev_aux_join, 0));
            }
            prof_tic();
            const float* next_nw = (l + 1 < NUM_LAYERS) ? layers[l + 1].ahc_norm : w_out_hc_norm;
            const float* cvec_v  = (has_cvec && h_cvec_scales[l] != 0.0f) ? (d_cvec_dirs + (size_t)l * HIDDEN_SIZE) : nullptr;
            float cvec_s         = (cvec_v != nullptr) ? (h_cvec_scales[l] * cvec_scale_mult) : 0.0f;
            const int* dyn_topk = (moe_topk_thresh < 1.0f && moe_min_k < 8) ? d_topk_ids : nullptr;
            if (!is_verify && B > 64) {
                if (sh_out_half) k_moe_reduce8_shared_iq<true> <<<B, 256, 0, stream>>>(d_moe_part8, d_sh_out, d_sh_gate_f32, d_block_out, dyn_topk);
                else             k_moe_reduce8_shared_iq<false><<<B, 256, 0, stream>>>(d_moe_part8, d_sh_out, d_sh_gate_f32, d_block_out, dyn_topk);
                if (hc_comb_spec && cvec_v == nullptr) {
                    k_hc_combine_cvec_norm_q8_spec<false, false, false><<<dim3(B, 4), 256, 0, stream>>>(
                        d_hyper, d_block_out, nullptr, nullptr, nullptr, d_inj_w,
                        nullptr, 0.0f, next_nw, d_normed, nullptr);
                } else {
                    k_hc_combine_cvec_norm_q8<<<dim3(B, 4), 256, 0, stream>>>(
                        d_hyper, d_block_out, nullptr, nullptr, nullptr, d_inj_w,
                        cvec_v, cvec_s, next_nw, d_normed, nullptr);
                }
            } else {
                block_q8_1* nq8 = (l + 1 < NUM_LAYERS) ? d_q8_8192 : nullptr;
                if (hc_comb_spec && cvec_v == nullptr) {
                    if (nq8 != nullptr) {
                        k_hc_combine_cvec_norm_q8_spec<true, false, true><<<dim3(B, 4), 256, 0, stream>>>(
                            d_hyper, nullptr, d_moe_part8, d_sh_out, d_sh_gate_f32, d_inj_w,
                            nullptr, 0.0f, next_nw, d_normed, nq8, dyn_topk);
                    } else {
                        k_hc_combine_cvec_norm_q8_spec<true, false, false><<<dim3(B, 4), 256, 0, stream>>>(
                            d_hyper, nullptr, d_moe_part8, d_sh_out, d_sh_gate_f32, d_inj_w,
                            nullptr, 0.0f, next_nw, d_normed, nullptr, dyn_topk);
                    }
                } else {
                    k_hc_combine_cvec_norm_q8<<<dim3(B, 4), 256, 0, stream>>>(
                        d_hyper, nullptr, d_moe_part8, d_sh_out, d_sh_gate_f32, d_inj_w,
                        cvec_v, cvec_s, next_nw, d_normed, nq8, nullptr, 0, dyn_topk);
                }
            }
            prof_toc(StageProfiler::S_HC);
        }

        // Final Output HC Collapse (all B tokens on verify, or last 1 token on prefill/T=1!)
        if (run_lm_head) {
            int lm_B = is_verify ? B : 1;
            const __nv_bfloat16* norm_src = d_normed + (size_t)(B - lm_B) * HC_DIM;
            launch_output_hc_and_lmhead(norm_src, lm_B, DO_PROF);
        }
    }

    // Defined right below in global scope (tiny 20-line kernel)
    void launch_output_hc_and_lmhead(const __nv_bfloat16* norm_src, int lm_B, bool do_prof = false);
    void dump_logits(const std::vector<std::vector<int64_t>>& prompts, const std::string& out_path);
    void launch_acc_exp_hist(int layer, int B);
    void enable_expert_profiler() {
        if (!d_exp_hist) {
            CUDA_CHECK(cudaMalloc(&d_exp_hist, NUM_LAYERS * NUM_EXPERTS * sizeof(uint32_t)));
            CUDA_CHECK(cudaMemset(d_exp_hist, 0, NUM_LAYERS * NUM_EXPERTS * sizeof(uint32_t)));
            // Re-capture T=1 graphs with profiler enabled!
            capture_graphs();
        }
    }
    void dump_expert_profile(const std::string& path) {
        if (!d_exp_hist) return;
        std::vector<uint32_t> h(NUM_LAYERS * NUM_EXPERTS);
        CUDA_CHECK(cudaMemcpy(h.data(), d_exp_hist, h.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        FILE* f = fopen(path.c_str(), "wb");
        if (!f) { fprintf(stderr, "Cannot write %s\n", path.c_str()); return; }
        uint32_t magic = 0x50453451u; // "Q4EP"
        fwrite(&magic, 4, 1, f);
        fwrite(h.data(), 4, h.size(), f);
        fclose(f);
        uint64_t tot = 0; for (auto c : h) tot += c;
        printf("Dumped measured expert profile (%s, total routing hits=%llu)\n", path.c_str(), (unsigned long long)tot);
    }
    void profile_step_latency(int p0 = 64) {
        PoolGuard _pg(cpu_pool, hybrid_offload);
        auto bench = [&](const char* name, auto fn, int iters) {
            for (int i = 0; i < 3; ++i) fn();
            CUDA_CHECK(cudaStreamSynchronize(stream));
            cudaEvent_t e0, e1;
            CUDA_CHECK(cudaEventCreate(&e0)); CUDA_CHECK(cudaEventCreate(&e1));
            CUDA_CHECK(cudaEventRecord(e0, stream));
            for (int i = 0; i < iters; ++i) fn();
            CUDA_CHECK(cudaEventRecord(e1, stream));
            CUDA_CHECK(cudaEventSynchronize(e1));
            float ms = 0.0f; CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
            CUDA_CHECK(cudaEventDestroy(e0)); CUDA_CHECK(cudaEventDestroy(e1));
            printf("  [PROFILE pos=%d] %-22s: %.3f ms\n", p0, name, ms / iters);
        };
        bool sp = (p0 + max_verify_T > 2051);
        if (dynamic_ctx) {
            for (int cur = 0; cur < p0; cur += 256) {
                ensure_dynamic_ctx(std::min(p0, cur + 256), cur);
            }
            ensure_dynamic_ctx(p0 + max_verify_T, p0);
        }
        CUDA_CHECK(cudaMemcpyAsync(d_pos, &p0, sizeof(int), cudaMemcpyHostToDevice, stream));
        int df_p = std::min(p0, DF_SLIDING_WIN - 8);
        CUDA_CHECK(cudaMemcpyAsync(d_df_ctx_len, &df_p, sizeof(int), cudaMemcpyHostToDevice, stream));
        bench(sp ? "T=1 sparse (graph)" : "T=1 dense (graph)",
              [&]() { CUDA_CHECK(cudaGraphLaunch(sp ? graph_t1_sparse : graph_t1_dense, stream)); }, 30);
        bench(sp ? "T=8 sparse (graph)" : "T=8 verify (graph)",
              [&]() { CUDA_CHECK(cudaGraphLaunch(sp ? graph_t8_sparse : graph_t8_dense, stream)); }, 20);
        if (graph_t16_dense) bench(sp ? "T=16 sparse (graph)" : "T=16 verify (graph)",
              [&]() { CUDA_CHECK(cudaGraphLaunch(sp ? graph_t16_sparse : graph_t16_dense, stream)); }, 15);
        if (graph_t32_dense && !sp) bench("T=32 verify (graph)",[&]() { CUDA_CHECK(cudaGraphLaunch(graph_t32_dense, stream)); }, 10);
        if (graph_t64_dense && !sp) bench("T=64 verify (graph)",[&]() { CUDA_CHECK(cudaGraphLaunch(graph_t64_dense, stream)); }, 10);
        if (graph_t128_dense && !sp) bench("T=128 verify (graph)",[&]() { CUDA_CHECK(cudaGraphLaunch(graph_t128_dense, stream)); }, 8);
        if (has_dflash) {
            bench("DFlash2 draft (graph)", [&]() { CUDA_CHECK(cudaGraphLaunch(graph_df_draft, stream)); }, 50);
            bench("DF+Verify (graph)",     [&]() {
                CUDA_CHECK(cudaGraphLaunch(graph_df_draft, stream));
                CUDA_CHECK(cudaGraphLaunch(sp ? graph_t8_sparse : graph_t8_dense, stream));
            }, 20);
            bench("commit(acc=5, graph)",  [&]() { CUDA_CHECK(cudaGraphLaunch(graph_commit[4], stream)); }, 30);
            int p_cm = std::max(0, p0 - 5);
            CUDA_CHECK(cudaMemcpyAsync(d_pos_commit, &p_cm, sizeof(int), cudaMemcpyHostToDevice, stream));
            bench("Commit+DF(acc=5)",      [&]() { CUDA_CHECK(cudaGraphLaunch(graph_commit_draft[4], stream)); }, 30);
        }
        reset_state();
    }

    void profile_breakdown(int p0 = 64, bool include_prefill = false) {
        StageProfiler sp;
        sp.init();
        prof_ptr = &sp;
        const char* names[StageProfiler::S_COUNT] = {
            "Embed+InitNorm", "PLE Lookup (UVA)", "PLE Body (L1)", "HC (80x)",
            "GDN Proj (30x)", "GDN Core (30x)", "QSA Proj (10x)", "QSA Attn (10x)",
            "Shared (40x)", "MoE Route (40x)", "MoE GU (40x)", "MoE Down (40x)",
            "Output HC", "LM Head (1x)"
        };
        int max_b = include_prefill ? std::max(8, pf_chunk) : 8;
        int64_t toks8[8] = {9707, 1879, 315, 279, 198, 220, 458, 1283};
        std::vector<int64_t> toks(max_b);
        for (int i = 0; i < max_b; ++i) toks[i] = toks8[i & 7];
        if (dynamic_ctx) {
            for (int cur = 0; cur < p0; cur += 256) {
                ensure_dynamic_ctx(std::min(p0, cur + 256), cur);
            }
            ensure_dynamic_ctx(p0 + max_b, p0);
        }
        CUDA_CHECK(cudaMemcpyAsync(d_pos, &p0, sizeof(int), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_tok_ids, toks.data(), (size_t)max_b * sizeof(int64_t), cudaMemcpyHostToDevice, stream));

        auto run_case = [&](const char* label, int B, bool is_verify, int iters, bool imm_pos = false) {
            bool sp_b = (p0 + B > 2051);
            const int* pp = imm_pos ? nullptr : d_pos;
            int pi = imm_pos ? p0 : 0;
            for (int w = 0; w < 2; ++w) forward_target_body<false>(B, is_verify, sp_b, pp, pi, true);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            sp.reset();
            for (int i = 0; i < iters; ++i) {
                forward_target_body<true>(B, is_verify, sp_b, pp, pi, true);
                sp.flush(stream);
            }
            double sum = 0.0;
            for (int s = 0; s < StageProfiler::S_COUNT; ++s) sum += sp.ms[s] / iters;
            printf("  [BREAKDOWN %s pos=%d%s] sum=%.3f ms (avg of %d iters)\n", label, p0, sp_b ? " SPARSE" : "", sum, iters);
            for (int s = 0; s < StageProfiler::S_COUNT; ++s) {
                double avg = sp.ms[s] / iters;
                printf("    %-18s : %7.3f ms (%5.1f%%)\n", names[s], avg, (sum > 0.0) ? (100.0 * avg / sum) : 0.0);
            }
        };
        run_case("B=1", 1, false, 10);
        run_case("B=8", 8, true,  10);
        if (include_prefill) {
            char lbl[64];
            snprintf(lbl, sizeof(lbl), "B=%d PF", pf_chunk);
            run_case(lbl, pf_chunk, false, 5, true);
        }
        prof_ptr = nullptr;
        sp.destroy();
        reset_state();
    }

    // ========================================================================
    // DFlash2 Context Commit + Draft Block (165 MiB VRAM + 0-VRAM UVA codebooks!)
    // ========================================================================
    void dflash2_commit_ctx(int n_tok, const int* pos_ptr, int base_pos_imm, cudaStream_t st_override = nullptr) {
        if (!has_dflash || n_tok <= 0) return;
        cudaStream_t st = (st_override != nullptr) ? st_override : stream;
        bool need_q8 = (n_tok <= 64);
        if (need_q8) k_quantize_bf16_to_q8_1<<<dim3(n_tok, 10240 / 128), 128, 0, st>>>(d_df_taps, d_df_q8_10240, 10240);
        matmul_iq(df_fc, d_df_taps, need_q8 ? d_df_q8_10240 : nullptr, d_df_ctx_h, n_tok, false, false, false, st);
        k_df_plain_rmsnorm_q8<<<n_tok, 256, 0, st>>>(d_df_ctx_h, df_hnorm, d_df_ctx_h, need_q8 ? d_df_q8_2048 : nullptr);
        for (int l = 0; l < DF_NUM_LAYERS; ++l) {
            // Rows 2048..2560 of df_layers[l].qkv are K[256] + V[256] = 512 rows!
            GMat kv_m = df_layers[l].qkv.slice_rows(2048, 512);
            matmul_iq(kv_m, d_df_ctx_h, need_q8 ? d_df_q8_2048 : nullptr, d_df_ctx_kv, n_tok, false, false, false, st);
            if (qsa_rope_v2) {
                k_df_store_ctx_kv<true><<<dim3(n_tok, 2), 128, 0, st>>>(
                    d_df_ctx_kv, df_layers[l].k_norm, d_df_k_cache[l], d_df_v_cache[l], pos_ptr, base_pos_imm);
            } else {
                k_df_store_ctx_kv<false><<<dim3(n_tok, 2), 128, 0, st>>>(
                    d_df_ctx_kv, df_layers[l].k_norm, d_df_k_cache[l], d_df_v_cache[l], pos_ptr, base_pos_imm);
            }
        }
        if (pos_ptr == nullptr) df_ctx_len = base_pos_imm + n_tok;
    }

    void dflash2_draft_body(const int* ctx_len_ptr, int ctx_len_imm) {
        if (df_embed_fuse) {
            k_df_embed_block_rmsnorm_iq<<<8, 256, 0, stream>>>(d_df_anchor, d_embed, df_layers[0].in_norm, d_df_x, d_df_xn);
        } else {
            k_df_embed_block_iq<<<dim3(8, 8), 256, 0, stream>>>(d_df_anchor, d_embed, d_df_x);
            k_df_plain_rmsnorm_q8<<<8, 256, 0, stream>>>(d_df_x, df_layers[0].in_norm, d_df_xn, nullptr);
        }

        for (int l = 0; l < DF_NUM_LAYERS; ++l) {
            const auto& dl = df_layers[l];
            if (bf16_mmv512) {
                k_bf16_mmv_1row_256<8, false><<<dim3(512, 1), 256, 0, stream>>>(dl.aconv_proj, d_df_xn, d_df_coeffs, 512, 2048, 8);
            } else {
                GMat ac_m{reinterpret_cast<const uint8_t*>(dl.aconv_proj), GGML_TYPE_BF16, 512, 2048, 4096, 512*4096, false};
                matmul_iq(ac_m, d_df_xn, nullptr, d_df_coeffs, 8, false);
            }
            k_df_grouped_conv_q8<<<8, 256, 0, stream>>>(d_df_xn, d_df_coeffs, dl.aconv_base, d_df_c1, d_df_q8_2048, 0);

            matmul_iq(dl.qkv, d_df_c1, d_df_q8_2048, d_df_qkv, 8, false, true);
            if (df_attn_tc) {
                // Phase 4C (Exp 4.5): BF16-TC Shared-KV Split-KV Attention + Fused Q8_1 (reuses idle Group-C scratch -> 0 VRAM!)
                if (qsa_rope_v2) {
                    k_df_qk_norm_rope_v2<true><<<dim3(8, 18), 128, 0, stream>>>(
                        d_df_qkv, dl.q_norm, dl.k_norm, d_q_rot, d_k_raw, ctx_len_ptr, ctx_len_imm);
                } else {
                    k_df_qk_norm_rope_v2<false><<<dim3(8, 18), 128, 0, stream>>>(
                        d_df_qkv, dl.q_norm, dl.k_norm, d_q_rot, d_k_raw, ctx_len_ptr, ctx_len_imm);
                }
                k_df_attn_splitkv_bf16tc_iq<<<dim3(2, 32), 128, 0, stream>>>(
                    d_q_rot, d_k_raw, d_df_qkv, d_df_k_cache[l], d_df_v_cache[l],
                    d_part_O, d_part_m, d_part_l, ctx_len_ptr, ctx_len_imm);
                k_df_attn_stage2_q8<<<dim3(8, 16), 128, 0, stream>>>(
                    d_part_O, d_part_m, d_part_l, d_df_attn, d_df_q8_2048);
            } else {
                k_df_attn_q8<<<dim3(8, 16), 128, 0, stream>>>(
                    d_df_qkv, dl.q_norm, dl.k_norm, d_df_k_cache[l], d_df_v_cache[l], d_df_attn, ctx_len_ptr, ctx_len_imm);
                k_quantize_bf16_to_q8_1<<<dim3(8, 2048 / 128), 128, 0, stream>>>(d_df_attn, d_df_q8_2048, 2048);
            }
            matmul_iq(dl.o, d_df_attn, d_df_q8_2048, d_df_o, 8, false, true);

            if (df_conv_fuse) {
                k_df_grouped_conv_add_rmsnorm_q8<<<8, 256, 0, stream>>>(d_df_o, d_df_coeffs, dl.aconv_base, d_df_x, dl.post_norm, d_df_xn, nullptr);
            } else {
                k_df_grouped_conv_q8<<<8, 256, 0, stream>>>(d_df_o, d_df_coeffs, dl.aconv_base, d_df_c1, nullptr, 1);
                k_df_add_rmsnorm_q8<<<8, 256, 0, stream>>>(d_df_c1, d_df_x, dl.post_norm, d_df_xn, nullptr);
            }

            if (bf16_mmv512) {
                k_bf16_mmv_1row_256<8, false><<<dim3(512, 1), 256, 0, stream>>>(dl.mconv_proj, d_df_xn, d_df_coeffs, 512, 2048, 8);
            } else {
                GMat mc_m{reinterpret_cast<const uint8_t*>(dl.mconv_proj), GGML_TYPE_BF16, 512, 2048, 4096, 512*4096, false};
                matmul_iq(mc_m, d_df_xn, nullptr, d_df_coeffs, 8, false);
            }
            k_df_grouped_conv_q8<<<8, 256, 0, stream>>>(d_df_xn, d_df_coeffs, dl.mconv_base, d_df_c1, d_df_q8_2048, 0);
            matmul_iq(dl.gu, d_df_c1, d_df_q8_2048, d_df_gu, 8, false, true);
            if (df_embed_fuse) {
                k_df_swiglu_6144_q8_v2<<<dim3(8, 24), 256, 0, stream>>>(d_df_gu, d_df_q8_6144);
            } else {
                k_df_swiglu_6144_q8<<<dim3(8, 192), 32, 0, stream>>>(d_df_gu, d_df_q8_6144);
            }
            matmul_iq(dl.dn, nullptr, d_df_q8_6144, d_df_dn, 8, false, true);

            const __nv_bfloat16* next_n = (l + 1 < DF_NUM_LAYERS) ? df_layers[l + 1].in_norm : df_norm;
            if (df_conv_fuse) {
                k_df_grouped_conv_add_rmsnorm_q8<<<8, 256, 0, stream>>>(d_df_dn, d_df_coeffs, dl.mconv_base, d_df_x, next_n, d_df_xn, (l + 1 == DF_NUM_LAYERS) ? d_df_q8_2048 : nullptr);
            } else {
                k_df_grouped_conv_q8<<<8, 256, 0, stream>>>(d_df_dn, d_df_coeffs, dl.mconv_base, d_df_c1, nullptr, 1);
                k_df_add_rmsnorm_q8<<<8, 256, 0, stream>>>(d_df_c1, d_df_x, next_n, d_df_xn, (l + 1 == DF_NUM_LAYERS) ? d_df_q8_2048 : nullptr);
            }
        }

        // Wave 4/8 + Exp 8.4: 8-Warp High-Occupancy Coalesced INT8-TC DFlash2 Top-16 LM-Head (2*sm_count <= 256 blocks!)
        int df_blks = std::min(256, std::max(64, 2 * sm_count));
        if (d_df_lm_q4 != nullptr) {
            if (s8tc_pf) {
                k_df_lmhead_topk16_stage1_packed<GGML_TYPE_Q4_0, true> <<<df_blks, 256, 0, stream>>>(d_df_lm_q4, d_df_q8_2048 + 64, d_df_part_v, d_df_part_i, df_vocab_limit, df_lm_q4_compact, df_blks);
            } else {
                k_df_lmhead_topk16_stage1_packed<GGML_TYPE_Q4_0, false><<<df_blks, 256, 0, stream>>>(d_df_lm_q4, d_df_q8_2048 + 64, d_df_part_v, d_df_part_i, df_vocab_limit, df_lm_q4_compact, df_blks);
            }
        } else if (w_lm_head.is_s8tc) {
            if (s8tc_pf) {
                #define CALL_DFLM_PF(GT) k_df_lmhead_topk16_stage1_packed<GT, true> <<<df_blks, 256, 0, stream>>>(w_lm_head.ptr, d_df_q8_2048 + 64, d_df_part_v, d_df_part_i, df_vocab_limit, false, df_blks)
                DISPATCH_S8TC_TYPE(w_lm_head.gtype, CALL_DFLM_PF);
                #undef CALL_DFLM_PF
            } else {
                #define CALL_DFLM_P(GT)  k_df_lmhead_topk16_stage1_packed<GT, false><<<df_blks, 256, 0, stream>>>(w_lm_head.ptr, d_df_q8_2048 + 64, d_df_part_v, d_df_part_i, df_vocab_limit, false, df_blks)
                DISPATCH_S8TC_TYPE(w_lm_head.gtype, CALL_DFLM_P);
                #undef CALL_DFLM_P
            }
        } else {
            df_blks = DF_TOPK_BLOCKS_IQ;
            switch (w_lm_head.gtype) {
                case GGML_TYPE_Q6_K:   k_df_lmhead_topk16_stage1_ggml<GGML_TYPE_Q6_K>  <<<DF_TOPK_BLOCKS_IQ, 128, 0, stream>>>(w_lm_head.ptr, d_df_q8_2048 + 64, d_df_part_v, d_df_part_i, w_lm_head.row_bytes, df_vocab_limit); break;
                case GGML_TYPE_Q8_0:   k_df_lmhead_topk16_stage1_ggml<GGML_TYPE_Q8_0>  <<<DF_TOPK_BLOCKS_IQ, 128, 0, stream>>>(w_lm_head.ptr, d_df_q8_2048 + 64, d_df_part_v, d_df_part_i, w_lm_head.row_bytes, df_vocab_limit); break;
                case GGML_TYPE_Q4_K:   k_df_lmhead_topk16_stage1_ggml<GGML_TYPE_Q4_K>  <<<DF_TOPK_BLOCKS_IQ, 128, 0, stream>>>(w_lm_head.ptr, d_df_q8_2048 + 64, d_df_part_v, d_df_part_i, w_lm_head.row_bytes, df_vocab_limit); break;
                case GGML_TYPE_Q5_K:   k_df_lmhead_topk16_stage1_ggml<GGML_TYPE_Q5_K>  <<<DF_TOPK_BLOCKS_IQ, 128, 0, stream>>>(w_lm_head.ptr, d_df_q8_2048 + 64, d_df_part_v, d_df_part_i, w_lm_head.row_bytes, df_vocab_limit); break;
                case GGML_TYPE_IQ4_XS: k_df_lmhead_topk16_stage1_ggml<GGML_TYPE_IQ4_XS><<<DF_TOPK_BLOCKS_IQ, 128, 0, stream>>>(w_lm_head.ptr, d_df_q8_2048 + 64, d_df_part_v, d_df_part_i, w_lm_head.row_bytes, df_vocab_limit); break;
                default: fprintf(stderr, "Unsupported lm_head gtype %u\n", w_lm_head.gtype); std::exit(1);
            }
        }
        k_df_lmhead_topk16_stage2_iq<<<7, 256, 0, stream>>>(d_df_part_v, d_df_part_i, d_df_top16_v, d_df_top16_i, df_blks);

        GMat hp_m{reinterpret_cast<const uint8_t*>(df_sel_hproj), GGML_TYPE_BF16, 256, 2048, 4096, 256*4096, false};
        matmul_iq(hp_m, d_df_xn + HIDDEN_SIZE, nullptr, d_df_hproj, 7, false);
        if (df_conf_thresh > 0.0f && df_tree_thresh2 <= 0.0f) {
            k_df_selector_greedy_iq<<<1, 512, 0, stream>>>(
                d_df_anchor, d_df_top16_i, d_df_top16_v, d_df_hproj, d_df_pred_cb, d_df_succ_cb, d_df_block,
                d_df_verify_len, df_conf_thresh);
            CUDA_CHECK(cudaMemcpyAsync(d_tok_ids, d_df_block, 8 * sizeof(int64_t), cudaMemcpyDeviceToDevice, stream));
        } else {
            k_df_selector_tree_iq<<<1, 512, 0, stream>>>(
                d_df_anchor, d_df_top16_i, d_df_top16_v, d_df_hproj, d_df_pred_cb, d_df_succ_cb,
                d_df_block, d_tree, d_df_allow_tree, df_tree_thresh2, df_tree_thresh3);
        }
    }

    // ========================================================================
    // Capture CUDA Graphs for Zero-Overhead T=1/8/16/32/64 and DFlash2!
    // ========================================================================
    void capture_graphs(bool do_warmup = true) {
        auto clr = [](cudaGraphExec_t& g) { if (g) { cudaGraphExecDestroy(g); g = nullptr; } };
        clr(graph_t1_dense);         clr(graph_t1_sparse);
        clr(graph_t2_dense);         clr(graph_t2_sparse);
        clr(graph_t3_dense);         clr(graph_t3_sparse);
        clr(graph_t4_dense);         clr(graph_t4_sparse);
        clr(graph_t5_dense);         clr(graph_t5_sparse);
        clr(graph_t6_dense);         clr(graph_t6_sparse);
        clr(graph_t8_dense);         clr(graph_t8_sparse);
        clr(graph_t16_dense);        clr(graph_t16_sparse);
        clr(graph_t32_dense);        clr(graph_t32_sparse);
        clr(graph_t64_dense);        clr(graph_t64_sparse);
        clr(graph_t128_dense);       clr(graph_t128_sparse);
        clr(graph_df_draft);
        for (int i = 0; i < 8; ++i) {
            clr(graph_commit[i]);
            clr(graph_commit_draft[i]);
        }

        auto cap = [&](auto fn) -> cudaGraphExec_t {
            cudaGraph_t g = nullptr;
            cudaGraphExec_t ex = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
            fn();
            CUDA_CHECK(cudaStreamEndCapture(stream, &g));
            CUDA_CHECK(cudaGraphInstantiate(&ex, g, nullptr, nullptr, 0));
            CUDA_CHECK(cudaGraphDestroy(g));
            return ex;
        };
        if (do_warmup) {
            int64_t dummy[128];
            for (int i = 0; i < 128; ++i) dummy[i] = 1;
            if (dynamic_ctx) ensure_dynamic_ctx(1, 0);
            {
                PoolGuard _pg(cpu_pool, hybrid_offload);
                CUDA_CHECK(cudaMemcpyAsync(d_tok_ids, dummy, (size_t)max_verify_T * sizeof(int64_t), cudaMemcpyHostToDevice, stream));
                forward_target_body(1, false, false, d_pos, 0, true);
                CUDA_CHECK(cudaStreamSynchronize(stream));
            }
            reset_state();
        }

        graph_t1_dense  = cap([&]() { forward_target_body(1, false, false, d_pos, 0, true); });
        graph_t1_sparse = cap([&]() { forward_target_body(1, false, true,  d_pos, 0, true); });
        if (has_dflash && df_conf_thresh > 0.0f) {
            graph_t2_dense  = cap([&]() { forward_target_body(2, true, false, d_pos, 0, true); });
            graph_t2_sparse = cap([&]() { forward_target_body(2, true, true,  d_pos, 0, true); });
            graph_t3_dense  = cap([&]() { forward_target_body(3, true, false, d_pos, 0, true); });
            graph_t3_sparse = cap([&]() { forward_target_body(3, true, true,  d_pos, 0, true); });
            graph_t4_dense  = cap([&]() { forward_target_body(4, true, false, d_pos, 0, true); });
            graph_t4_sparse = cap([&]() { forward_target_body(4, true, true,  d_pos, 0, true); });
            graph_t5_dense  = cap([&]() { forward_target_body(5, true, false, d_pos, 0, true); });
            graph_t5_sparse = cap([&]() { forward_target_body(5, true, true,  d_pos, 0, true); });
            graph_t6_dense  = cap([&]() { forward_target_body(6, true, false, d_pos, 0, true); });
            graph_t6_sparse = cap([&]() { forward_target_body(6, true, true,  d_pos, 0, true); });
        }
        graph_t8_dense  = cap([&]() { forward_target_body(8, true,  false, d_pos, 0, true); });
        graph_t8_sparse = cap([&]() { forward_target_body(8, true,  true,  d_pos, 0, true); });
        if (max_verify_T >= 16) {
            graph_t16_dense  = cap([&]() { forward_target_body(16, true, false, d_pos, 0, true); });
            graph_t16_sparse = cap([&]() { forward_target_body(16, true, true,  d_pos, 0, true); });
        }
        if (max_verify_T >= 32) {
            graph_t32_dense  = cap([&]() { forward_target_body(32, true, false, d_pos, 0, true); });
            graph_t32_sparse = cap([&]() { forward_target_body(32, true, true,  d_pos, 0, true); });
        }
        if (max_verify_T >= 64) {
            graph_t64_dense  = cap([&]() { forward_target_body(64, true, false, d_pos, 0, true); });
            graph_t64_sparse = cap([&]() { forward_target_body(64, true, true,  d_pos, 0, true); });
        }
        if (max_verify_T >= 128) {
            graph_t128_dense  = cap([&]() { forward_target_body(128, true, false, d_pos, 0, true); });
            graph_t128_sparse = cap([&]() { forward_target_body(128, true, true,  d_pos, 0, true); });
        }
        if (has_dflash) {
            graph_df_draft = cap([&]() {
                dflash2_draft_body(d_df_ctx_len, 0);
                CUDA_CHECK(cudaMemcpyAsync(d_tok_ids, d_df_block, 8 * sizeof(int64_t), cudaMemcpyDeviceToDevice, stream));
            });
        }
        for (int n_acc = 1; n_acc <= 8; ++n_acc) {
            graph_commit[n_acc - 1] = cap([&, n_acc]() { commit_verify_state_body(n_acc, d_pos_commit, 0); });
            if (has_dflash) {
                graph_commit_draft[n_acc - 1] = cap([&, n_acc]() {
                    CUDA_CHECK(cudaEventRecord(ev_aux_fork, stream));
                    CUDA_CHECK(cudaStreamWaitEvent(stream_aux, ev_aux_fork, 0));
                    commit_target_state_body(n_acc, d_pos_commit, 0, stream_aux);
                    CUDA_CHECK(cudaEventRecord(ev_aux_join, stream_aux));
                    dflash2_commit_ctx(n_acc, d_pos_commit, 0);
                    dflash2_draft_body(d_df_ctx_len, 0);
                    CUDA_CHECK(cudaStreamWaitEvent(stream, ev_aux_join, 0));
                    CUDA_CHECK(cudaMemcpyAsync(d_tok_ids, d_df_block, 8 * sizeof(int64_t), cudaMemcpyDeviceToDevice, stream));
                });
            }
        }
        graphs_captured = true;
        printf("CUDA Graphs captured (T=1..%d dense+sparse, pf_chunk=%d, commit[1..8]%s, df_vocab=%d)!\n",
               max_verify_T, pf_chunk, has_dflash ? ", Commit+DF2 overlapped" : "", df_vocab_limit);
    }

    // ========================================================================
    // High-Level Prefill & Generation Loops (nospec, dflash2, hybrid!)
    // ========================================================================
    int64_t prefill(const std::vector<int64_t>& ids, std::mt19937_64* rng = nullptr, bool* ok_out = nullptr) {
        if (ok_out) *ok_out = true;
        int N = (int)ids.size();
        int start_pos = 0;
        int slot_idx = prefix_cache.find_best_slot(ids);
        if (slot_idx >= 0) {
            start_pos = prefix_cache.restore_checkpoint(
                slot_idx, d_gdn_state, d_gdn_conv_state, d_ple_conv_state, d_ple_prev,
                d_idx_tail, d_df_k_cache, d_df_v_cache, has_dflash, stream);
            if (dynamic_ctx) {
                kv_mgr.truncate_to(start_pos, stream);
                sync_kv_has_ram_flag();
            }
            cur_pos = start_pos;
            df_ctx_len = start_pos;
            CUDA_CHECK(cudaMemcpyAsync(d_pos, &cur_pos, sizeof(int), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_df_ctx_len, &df_ctx_len, sizeof(int), cudaMemcpyHostToDevice, stream));
            prefix_cache.invalidate_after(start_pos);
            prefix_cache.live_tokens.assign(ids.begin(), ids.begin() + start_pos);
        } else {
            if (prefix_cache.enabled) prefix_cache.misses++;
            reset_state();
        }
        if (hybrid_offload) {
            memset(h_pf_prompt_hits, 0, sizeof(h_pf_prompt_hits));
        }

        int df_win_start = std::max(0, N - DF_SLIDING_WIN);
        int ckpt_target = (prefix_cache.enabled && N > 64) ? (((N - 1) / 64) * 64) : 0;
        int p = start_pos;
        while (p < N) {
            int rem = N - p;
            int B = std::min(pf_chunk, rem);
            // Land cleanly on ckpt_target (64-aligned, strictly < N) so we can save a prefix checkpoint!
            if (ckpt_target > p && p + B > ckpt_target) {
                B = ckpt_target - p;
            }
            if (!ensure_dynamic_ctx(p + B, p)) {
                fprintf(stderr, "WARNING: ElasticKV memory exhausted during prefill at pos=%d/%d\n", p, N);
                if (ok_out) *ok_out = false;
                return -1;
            }
            PoolGuard _pg_tail(cpu_pool, hybrid_offload && B <= 8);
            bool is_last = (p + B == N);
            bool sparse  = (p + B > 2051);
            bool ssd_dp  = dynamic_ctx && kv_mgr.has_any_ssd_pages();
            CUDA_CHECK(cudaMemcpyAsync(d_tok_ids, ids.data() + p, B * sizeof(int64_t), cudaMemcpyHostToDevice, stream));
            forward_target_body(B, false, sparse, nullptr, p, is_last, ssd_dp, p + B);
            if (hybrid_offload && B <= 8) CUDA_CHECK(cudaStreamSynchronize(stream));
            if (has_dflash && p + B > df_win_start) {
                int skip = std::max(0, df_win_start - p);
                if (skip == 0) {
                    dflash2_commit_ctx(B, nullptr, p);
                } else {
                    int df_rem = B - skip;
                    CUDA_CHECK(cudaMemcpyAsync(d_df_taps, d_df_taps + (size_t)skip * 10240,
                        (size_t)df_rem * 10240 * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
                    dflash2_commit_ctx(df_rem, nullptr, p + skip);
                }
            }
            cur_pos = p + B;
            p = cur_pos;
            if (prefix_cache.enabled && p == ckpt_target && p > start_pos) {
                prefix_cache.save_checkpoint(
                    p, ids.data(), d_gdn_state, d_gdn_conv_state, d_ple_conv_state, d_ple_prev,
                    d_idx_tail, d_df_k_cache, d_df_v_cache, has_dflash, stream);
            }
        }
        if (prefix_cache.enabled) {
            prefix_cache.live_tokens.assign(ids.begin(), ids.end());
        }
        int64_t next_tok = 0;
        if (enable_sampling && sample_cfg.temp > 0.0f && rng != nullptr) {
            CUDA_CHECK(cudaMemcpyAsync(h_topk_v_pin, d_topk_v, q4_sample::SAMPLE_TOPK * sizeof(float), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaMemcpyAsync(h_topk_i_pin, d_topk_i, q4_sample::SAMPLE_TOPK * sizeof(int),   cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            next_tok = q4_sample::sample_from_dist(q4_sample::build_sample_dist(h_topk_v_pin, h_topk_i_pin, sample_cfg), *rng);
        } else {
            CUDA_CHECK(cudaMemcpyAsync(&next_tok, d_out_ids, sizeof(int64_t), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
        }
        if (hybrid_offload && N >= 128) {
            // Promote this prompt's hottest cold experts into VRAM BEFORE Token 1 decode!
            maybe_adapt_vram_cache(192, 0.60f, true, false);
        }
        return next_tok;
    }

    std::vector<int64_t> generate_nospec(
        const std::vector<int64_t>& prompt_ids, int max_new,
        const std::vector<int64_t>& stop_ids, double& pf_sec, double& dec_sec,
        bool stream_tokens = false
    ) {
        const bool use_sampling = (enable_sampling && sample_cfg.temp > 0.0f);
        std::mt19937_64 rng(sample_cfg.seed);
        double t0 = now_sec();
        bool pf_ok = true;
        int64_t tok = prefill(prompt_ids, &rng, &pf_ok);
        pf_sec = now_sec() - t0;

        std::vector<int64_t> out;
        if (!pf_ok) { dec_sec = 1e-9; return out; }
        out.reserve(std::min(max_new, 16384));
        auto is_stop = [&](int64_t t) { return std::find(stop_ids.begin(), stop_ids.end(), t) != stop_ids.end(); };
        out.push_back(tok);
        if (stream_tokens) { printf("T %lld\n", (long long)tok); fflush(stdout); }
        if (is_stop(tok) || max_new <= 1) { dec_sec = 1e-9; return out; }

        double td0 = now_sec();
        PoolGuard _pg(cpu_pool, hybrid_offload);
        int ns_steps = 0;
        int seq_limit = effective_max_seq();
        while ((int)out.size() < max_new && cur_pos + 1 < seq_limit) {
            if (!ensure_dynamic_ctx(cur_pos + 1, cur_pos)) break;
            CUDA_CHECK(cudaMemcpyAsync(d_tok_ids, &tok, sizeof(int64_t), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_pos, &cur_pos, sizeof(int), cudaMemcpyHostToDevice, stream));
            bool sparse = (cur_pos + 1 > 2051);
            if (dynamic_ctx && kv_mgr.has_any_ssd_pages()) {
                forward_target_body(1, false, sparse, d_pos, 0, true, true, cur_pos + 1);
            } else {
                cudaGraphExec_t g = sparse ? graph_t1_sparse : graph_t1_dense;
                CUDA_CHECK(cudaGraphLaunch(g, stream));
            }
            int64_t fed_tok = tok;
            if (use_sampling) {
                CUDA_CHECK(cudaMemcpyAsync(h_topk_v_pin, d_topk_v, q4_sample::SAMPLE_TOPK * sizeof(float), cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaMemcpyAsync(h_topk_i_pin, d_topk_i, q4_sample::SAMPLE_TOPK * sizeof(int),   cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                tok = q4_sample::sample_from_dist(q4_sample::build_sample_dist(h_topk_v_pin, h_topk_i_pin, sample_cfg), rng);
            } else {
                CUDA_CHECK(cudaMemcpyAsync(&tok, d_out_ids, sizeof(int64_t), cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
            }
            ns_steps++;
            if (hybrid_offload && (ns_steps % 8 == 0)) {
                maybe_adapt_vram_cache(48, 0.92f, false, false);
            }
            cur_pos += 1;
            if (prefix_cache.enabled) prefix_cache.live_tokens.push_back(fed_tok);
            out.push_back(tok);
            if (stream_tokens) { printf("T %lld\n", (long long)tok); fflush(stdout); }
            if (is_stop(tok)) break;
        }
        dec_sec = now_sec() - td0;
        return out;
    }

    // Commit target-only states (30x GDN + 30x conv + PLE + 10x QSA tail) on any stream `s`
    // (runs on stream_aux 100% overlapped with DFlash2 ctx commit + draft on `stream`!)
    void commit_target_state_body(int n_acc, const int* pos_ptr, int base_pos_imm, cudaStream_t s) {
        // Wave 5/12.5: Fused all-30-layer exact 8-token chunked GDN commit for ALL n_acc=1..128 (0-DIFF bit-identical to B=1!)
        k_gdn_recurrence_commit_all30_iq<<<dim3(32, 16, 30), 128, 0, s>>>(
            d_gdn_qkvz_save_ptrs, d_gdn_ba_save_ptrs, d_gdn_neg_A_ptrs, d_gdn_dt_bias_ptrs,
            d_gdn_state_ptrs, n_acc);
        k_gdn_conv_commit_all30_any_iq<<<dim3(32, 30), 256, 0, s>>>(d_gdn_conv_ptrs, d_gdn_preconv_ptrs, n_acc);
        k_ple_dilated_conv_add_iq<<<32, 256, 0, s>>>(nullptr, nullptr, d_ple_gvn, w_ple_conv, d_ple_conv_state, n_acc, n_acc);
        k_ple_prev_commit_iq<<<1, 32, 0, s>>>(d_ple_prev, d_tok_ids, n_acc);
        for (int qi = 0; qi < NUM_QSA_LAYERS; ++qi) {
            k_qsa_idx_tail_commit<<<1, 128, 0, s>>>(d_idx_tail[qi], d_idx_raw_save[qi], 128, 0, pos_ptr, base_pos_imm, n_acc);
        }
    }

    // Commit exactly n_acc (1..128) verified tokens (read-only verify -> exact in-place GDN/PLE/QSA/DFlash2 commit!)
    void commit_verify_state_body(int n_acc, const int* pos_ptr, int base_pos_imm) {
        bool par_df = (has_dflash && n_acc <= 64 && (n_acc <= 8 || df_fc.is_s8tc));
        if (par_df) {
            CUDA_CHECK(cudaEventRecord(ev_fork, stream));
            CUDA_CHECK(cudaStreamWaitEvent(stream_aux, ev_fork, 0));
            dflash2_commit_ctx(n_acc, pos_ptr, base_pos_imm, stream_aux);
            CUDA_CHECK(cudaEventRecord(ev_join, stream_aux));
        }
        commit_target_state_body(n_acc, pos_ptr, base_pos_imm, stream);
        if (par_df) {
            CUDA_CHECK(cudaStreamWaitEvent(stream, ev_join, 0));
        } else if (has_dflash) {
            dflash2_commit_ctx(n_acc, pos_ptr, base_pos_imm);
        }
    }

    // Phase 3A: Compact winning non-primary tree branch (slots win_path[1..n_acc-1] -> 1..n_acc-1)
    // Only called when Branch 1 or 2 wins (~8-12% of steps); guarantees 100% 0-DIFF commit!
    void tree_compact_winning_branch(const int* win_path, int64_t* draft_blk, int n_acc, int base_pos) {
        for (int k = 1; k < n_acc; ++k) draft_blk[k] = draft_blk[win_path[k]];
        CUDA_CHECK(cudaMemcpyAsync(d_tok_ids, draft_blk, (size_t)n_acc * sizeof(int64_t), cudaMemcpyHostToDevice, stream));
        int s1 = (n_acc > 1) ? win_path[1] : 1;
        int s2 = (n_acc > 2) ? win_path[2] : 2;
        int s3 = (n_acc > 3) ? win_path[3] : 3;
        k_gdn_tree_compact_all30_iq<<<dim3(32, 30), 256, 0, stream>>>(
            d_gdn_qkvz_save_ptrs, d_gdn_ba_save_ptrs, d_gdn_preconv_ptrs,
            d_ple_gvn, has_dflash ? d_df_taps : nullptr, n_acc, s1, s2, s3);
        for (int qi = 0; qi < NUM_QSA_LAYERS; ++qi) {
            int l = qi * 4 + 3;
            k_qsa_tree_compact_commit<<<1, 256, 0, stream>>>(
                dynamic_ctx ? nullptr : d_k_cache[qi],
                dynamic_ctx ? nullptr : d_v_cache[qi],
                dynamic_ctx ? nullptr : d_k_scales[qi],
                dynamic_ctx ? nullptr : d_v_scales[qi],
                dynamic_ctx ? nullptr : d_idx_k_grp[qi],
                dynamic_ctx ? nullptr : d_idx_k_sc[qi],
                dynamic_ctx ? kv_mgr.kv_page_ptrs(qi) : nullptr,
                dynamic_ctx ? kv_mgr.idx_page_ptrs(qi) : nullptr,
                d_idx_tail[qi], d_idx_raw_save[qi], layers[l].attn_idx_kn,
                base_pos, kv_mode, n_acc, s1, s2, s3);
        }
    }

    std::vector<int64_t> generate_spec(
        const std::vector<int64_t>& prompt_ids, int max_new,
        const std::vector<int64_t>& stop_ids, bool use_prompt_lookup,
        double& pf_sec, double& dec_sec, double& avg_accept,
        bool stream_tokens = false
    ) {
        const bool use_sampling = (enable_sampling && sample_cfg.temp > 0.0f);
        std::mt19937_64 rng(sample_cfg.seed);
        double t0 = now_sec();
        bool pf_ok = true;
        int64_t anchor = prefill(prompt_ids, &rng, &pf_ok);
        pf_sec = now_sec() - t0;

        std::vector<int64_t> hist = prompt_ids;
        std::vector<int64_t> out;
        if (!pf_ok) { dec_sec = 1e-9; avg_accept = 1.0; return out; }
        out.reserve(std::min(max_new, 16384));
        auto is_stop = [&](int64_t t) { return std::find(stop_ids.begin(), stop_ids.end(), t) != stop_ids.end(); };
        out.push_back(anchor);
        hist.push_back(anchor);
        if (stream_tokens) { printf("T %lld\n", (long long)anchor); fflush(stdout); }
        if (is_stop(anchor) || max_new <= 1) { dec_sec = 1e-9; avg_accept = 1.0; return out; }

        // Wave 4.5: 4-gram Multi-Slot Context Match + AIMD Adaptive Window (8 -> 16 -> 32 -> 64)!
        // Zero regression on Prose/Code/JSON (starts at T=8, no 3-gram false triggers); 1,100-1,600+ tok/s on Code Edits!
        struct PosRing { int p[4] = {-1, -1, -1, -1}; int n = 0; };
        std::unordered_map<uint64_t, PosRing> ngram4_pos;
        auto hash4 = [](int64_t a, int64_t b, int64_t c, int64_t d) -> uint64_t {
            uint64_t h = (uint64_t)a * 0x9E3779B97F4A7C15ULL;
            h ^= (uint64_t)b * 0xBF58476D1CE4E5B9ULL;
            h ^= (uint64_t)c * 0x94D049BB133111EBULL;
            h ^= (uint64_t)d * 0x517CC1B727220A95ULL;
            return h;
        };
        auto insert4 = [&](int idx) {
            if (idx < 3) return;
            auto& ring = ngram4_pos[hash4(hist[idx-3], hist[idx-2], hist[idx-1], hist[idx])];
            ring.p[ring.n & 3] = idx;
            ring.n++;
        };
        if (use_prompt_lookup) {
            for (int i = 3; i < (int)hist.size() - 1; ++i) insert4(i);
        }

        double td0 = now_sec();
        PoolGuard _pg(cpu_pool, hybrid_offload);
        int steps = 0, total_acc = 0;
        int pl_win = 8; // AIMD adaptive lookup window (8 -> 16 -> 32 -> 64 -> 128 on full accept!)
        int64_t* draft_blk  = h_draft_blk;
        int64_t* verify_ids = h_verify_ids;
        int pending_commit = 0;
        int pending_commit_pos = 0;

        auto flush_pending_commit = [&]() {
            if (pending_commit <= 0) return;
            h_pos_io[1] = pending_commit_pos;
            CUDA_CHECK(cudaMemcpyAsync(d_pos_commit, &h_pos_io[1], sizeof(int), cudaMemcpyHostToDevice, stream));
            if (pending_commit <= 8) {
                CUDA_CHECK(cudaGraphLaunch(graph_commit[pending_commit - 1], stream));
            } else {
                commit_verify_state_body(pending_commit, d_pos_commit, 0);
            }
            pending_commit = 0;
        };

        int seq_limit = effective_max_seq();
        while ((int)out.size() < max_new && cur_pos + 8 < seq_limit) {
            int T = 8;
            bool got_lookup = false;
            if (use_prompt_lookup && hist.size() >= 4) {
                size_t hs = hist.size();
                int mpos = -1, best_ctx = -1, best_avail = 0;
                auto it4 = ngram4_pos.find(hash4(hist[hs-4], hist[hs-3], hist[hs-2], hist[hs-1]));
                if (it4 != ngram4_pos.end()) {
                    const auto& ring = it4->second;
                    int cnt = std::min(4, ring.n);
                    for (int r = 0; r < cnt; ++r) {
                        int cand = ring.p[(ring.n - 1 - r) & 3]; // most recent first
                        if (cand < 3 || cand >= (int)hs - 1) continue;
                        if (hist[cand-3] != hist[hs-4] || hist[cand-2] != hist[hs-3] ||
                            hist[cand-1] != hist[hs-2] || hist[cand]   != hist[hs-1]) continue;
                        int avail = (int)hs - 1 - cand;
                        if (avail < 4) continue;
                        int ctx = 4;
                        while (ctx < 16 && cand - ctx >= 0 && (int)hs - 1 - ctx >= 0 &&
                               hist[cand - ctx] == hist[hs - 1 - ctx]) ctx++;
                        if (ctx > best_ctx || (ctx == best_ctx && avail > best_avail && best_avail < pl_win)) {
                            best_ctx = ctx; best_avail = avail; mpos = cand;
                        }
                    }
                }
                int avail = (mpos >= 0) ? ((int)hs - 1 - mpos) : 0;
                if (avail >= 4) {
                    int rem_new = max_new - (int)out.size();
                    // High-confidence verbatim block match (>=8 consecutive tokens matching source file) -> fast ramp!
                    if (best_ctx >= 8 && avail >= 32) pl_win = std::max(pl_win, std::min(32, max_verify_T));
                    int cap_win = std::min(pl_win, max_verify_T);
                    if      (cap_win >= 128 && avail >= 64 && rem_new >= 64 && cur_pos + 128 < seq_limit) T = 128;
                    else if (cap_win >= 64  && avail >= 32 && rem_new >= 32 && cur_pos + 64  < seq_limit) T = 64;
                    else if (cap_win >= 32  && avail >= 16 && rem_new >= 16 && cur_pos + 32  < seq_limit) T = 32;
                    else if (cap_win >= 16  && avail >= 8  && rem_new >= 8  && cur_pos + 16  < seq_limit) T = 16;
                    else T = 8;
                    draft_blk[0] = anchor;
                    for (int k = 1; k < T; ++k) {
                        draft_blk[k] = (k <= avail) ? hist[mpos + k] : hist[mpos + avail];
                    }
                    got_lookup = true;
                }
            }

            if (!ensure_dynamic_ctx(cur_pos + T, cur_pos)) {
                if (T > 8) {
                    T = 8;
                    if (!ensure_dynamic_ctx(cur_pos + T, cur_pos)) break;
                } else {
                    break;
                }
            }

            h_pos_io[0] = cur_pos;
            CUDA_CHECK(cudaMemcpyAsync(d_pos, &h_pos_io[0], sizeof(int), cudaMemcpyHostToDevice, stream));
            bool sparse = (cur_pos + T > 2051);
            bool ssd_dp = dynamic_ctx && kv_mgr.has_any_ssd_pages();
            if (got_lookup) {
                flush_pending_commit();
                if (adapt_dma_pending) {
                    CUDA_CHECK(cudaStreamWaitEvent(stream, ev_adapt_dma, 0));
                    adapt_dma_pending = false;
                }
                if (T == 8) {
                    h_pos_io[3] = 0;
                    CUDA_CHECK(cudaMemcpyAsync(&d_tree->is_tree, &h_pos_io[3], sizeof(int32_t), cudaMemcpyHostToDevice, stream));
                }
                CUDA_CHECK(cudaMemcpyAsync(d_tok_ids, draft_blk, (size_t)T * sizeof(int64_t), cudaMemcpyHostToDevice, stream));
                if (ssd_dp) {
                    forward_target_body(T, true, sparse, d_pos, 0, true, true, cur_pos + T);
                } else {
                    cudaGraphExec_t g = nullptr;
                    if      (T == 128) g = sparse ? graph_t128_sparse : graph_t128_dense;
                    else if (T == 64)  g = sparse ? graph_t64_sparse  : graph_t64_dense;
                    else if (T == 32)  g = sparse ? graph_t32_sparse  : graph_t32_dense;
                    else if (T == 16)  g = sparse ? graph_t16_sparse  : graph_t16_dense;
                    else               g = sparse ? graph_t8_sparse   : graph_t8_dense;
                    CUDA_CHECK(cudaGraphLaunch(g, stream));
                }
                h_tree_io->is_tree = 0;
            } else if (has_dflash) {
                h_anchor_io[0] = anchor;
                h_pos_io[2]    = df_ctx_len;
                h_pos_io[3]    = (df_tree_thresh2 > 0.0f && (!sparse || df_tree_sparse)) ? 1 : 0;
                CUDA_CHECK(cudaMemcpyAsync(d_df_anchor, h_anchor_io, sizeof(int64_t), cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(d_df_ctx_len, &h_pos_io[2], sizeof(int), cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(d_df_allow_tree, &h_pos_io[3], sizeof(int), cudaMemcpyHostToDevice, stream));
                if (df_conf_thresh > 0.0f && df_tree_thresh2 <= 0.0f && !ssd_dp) {
                    flush_pending_commit();
                    CUDA_CHECK(cudaGraphLaunch(graph_df_draft, stream));
                    CUDA_CHECK(cudaMemcpyAsync(draft_blk, d_df_block, 8 * sizeof(int64_t), cudaMemcpyDeviceToHost, stream));
                    CUDA_CHECK(cudaMemcpyAsync(h_df_verify_len_pin, d_df_verify_len, sizeof(int), cudaMemcpyDeviceToHost, stream));
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    if (adapt_dma_pending) {
                        CUDA_CHECK(cudaStreamWaitEvent(stream, ev_adapt_dma, 0));
                        adapt_dma_pending = false;
                    }
                    T = h_df_verify_len_pin[0];
                    bool sp_df = (cur_pos + T > 2051);
                    cudaGraphExec_t gd = nullptr;
                    if      (T == 2) gd = sp_df ? graph_t2_sparse : graph_t2_dense;
                    else if (T == 3) gd = sp_df ? graph_t3_sparse : graph_t3_dense;
                    else if (T == 4) gd = sp_df ? graph_t4_sparse : graph_t4_dense;
                    else if (T == 5) gd = sp_df ? graph_t5_sparse : graph_t5_dense;
                    else if (T == 6) gd = sp_df ? graph_t6_sparse : graph_t6_dense;
                    else           { T = 8; gd = sp_df ? graph_t8_sparse : graph_t8_dense; }
                    CUDA_CHECK(cudaGraphLaunch(gd, stream));
                    h_tree_io->is_tree = 0;
                } else {
                    T = 8;
                    if (adapt_dma_pending) {
                        CUDA_CHECK(cudaStreamWaitEvent(stream, ev_adapt_dma, 0));
                        adapt_dma_pending = false;
                    }
                    if (ssd_dp) {
                        flush_pending_commit();
                        CUDA_CHECK(cudaGraphLaunch(graph_df_draft, stream));
                        forward_target_body(8, true, sparse, d_pos, 0, true, true, cur_pos + 8);
                    } else if (pending_commit >= 1 && pending_commit <= 8) {
                        // Exp 4b: Overlapped Commit(stream_aux) + DFlash2 Draft(stream), then existing graph_t8 (0 extra 40L graphs!)
                        h_pos_io[1] = pending_commit_pos;
                        CUDA_CHECK(cudaMemcpyAsync(d_pos_commit, &h_pos_io[1], sizeof(int), cudaMemcpyHostToDevice, stream));
                        CUDA_CHECK(cudaGraphLaunch(graph_commit_draft[pending_commit - 1], stream));
                        CUDA_CHECK(cudaGraphLaunch(sparse ? graph_t8_sparse : graph_t8_dense, stream));
                        pending_commit = 0;
                    } else {
                        flush_pending_commit();
                        CUDA_CHECK(cudaGraphLaunch(graph_df_draft, stream));
                        CUDA_CHECK(cudaGraphLaunch(sparse ? graph_t8_sparse : graph_t8_dense, stream));
                    }
                    CUDA_CHECK(cudaMemcpyAsync(draft_blk, d_df_block, 8 * sizeof(int64_t), cudaMemcpyDeviceToHost, stream));
                    CUDA_CHECK(cudaMemcpyAsync(h_tree_io, d_tree, sizeof(TreeMeta), cudaMemcpyDeviceToHost, stream));
                }
            } else {
                break;
            }
            if (use_sampling) {
                CUDA_CHECK(cudaMemcpyAsync(h_topk_v_pin, d_topk_v, (size_t)T * q4_sample::SAMPLE_TOPK * sizeof(float), cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaMemcpyAsync(h_topk_i_pin, d_topk_i, (size_t)T * q4_sample::SAMPLE_TOPK * sizeof(int),   cudaMemcpyDeviceToHost, stream));
            } else {
                CUDA_CHECK(cudaMemcpyAsync(verify_ids, d_out_ids, (size_t)T * sizeof(int64_t), cudaMemcpyDeviceToHost, stream));
            }
            CUDA_CHECK(cudaStreamSynchronize(stream));

            int n_acc = 1;
            int win_path[128];
            int64_t win_toks[128];
            win_path[0] = 0;
            if (use_sampling) {
                int cur_node = 0;
                const bool is_tree_mode = (!got_lookup && h_tree_io->is_tree != 0);
                while (true) {
                    auto dist = q4_sample::build_sample_dist(
                        h_topk_v_pin + cur_node * q4_sample::SAMPLE_TOPK,
                        h_topk_i_pin + cur_node * q4_sample::SAMPLE_TOPK,
                        sample_cfg
                    );
                    int primary_child = -1;
                    if (is_tree_mode) {
                        for (int c = cur_node + 1; c < T; ++c) {
                            if ((int)h_tree_io->parent[c] == cur_node) { primary_child = c; break; }
                        }
                    } else if (cur_node + 1 < T) {
                        primary_child = cur_node + 1;
                    }
                    int64_t drawn = 0;
                    if (primary_child >= 0) {
                        int64_t rej_tok = 0;
                        if (q4_sample::spec_verify_sample(dist, draft_blk[primary_child], rng, rej_tok)) {
                            drawn = draft_blk[primary_child];
                        } else {
                            drawn = rej_tok;
                        }
                    } else {
                        drawn = q4_sample::sample_from_dist(dist, rng);
                    }
                    win_toks[n_acc - 1] = drawn;
                    if (n_acc >= T || primary_child < 0) break;
                    int next_node = -1;
                    if (is_tree_mode) {
                        for (int c = cur_node + 1; c < T; ++c) {
                            if ((int)h_tree_io->parent[c] == cur_node && draft_blk[c] == drawn) {
                                next_node = c;
                                break;
                            }
                        }
                    } else if (draft_blk[primary_child] == drawn) {
                        next_node = primary_child;
                    }
                    if (next_node < 0) break;
                    cur_node = next_node;
                    win_path[n_acc] = cur_node;
                    n_acc++;
                }
                if (is_tree_mode && n_acc >= 2 && win_path[1] != 1) {
                    tree_compact_winning_branch(win_path, draft_blk, n_acc, cur_pos);
                }
            } else {
                win_toks[0] = verify_ids[0];
                if (!got_lookup && h_tree_io->is_tree != 0) {
                    int cur_node = 0;
                    while (n_acc < T) {
                        int64_t want = verify_ids[cur_node];
                        int next_node = -1;
                        for (int c = cur_node + 1; c < T; ++c) {
                            if ((int)h_tree_io->parent[c] == cur_node && draft_blk[c] == want) {
                                next_node = c;
                                break;
                            }
                        }
                        if (next_node < 0) break;
                        cur_node = next_node;
                        win_path[n_acc] = cur_node;
                        win_toks[n_acc] = verify_ids[cur_node];
                        n_acc++;
                    }
                    if (n_acc >= 2 && win_path[1] != 1) {
                        tree_compact_winning_branch(win_path, draft_blk, n_acc, cur_pos);
                    }
                } else {
                    for (int k = 0; k < T - 1; ++k) {
                        if (verify_ids[k] == draft_blk[k + 1]) {
                            win_path[n_acc] = k + 1;
                            win_toks[n_acc] = verify_ids[k + 1];
                            n_acc++;
                        } else {
                            break;
                        }
                    }
                }
            }
            if (got_lookup) {
                if (n_acc == T)          pl_win = std::min(max_verify_T, pl_win * 2);
                else if (n_acc * 2 < T)  pl_win = std::max(8, pl_win / 2);
            } else {
                pl_win = 8;
            }
            pending_commit = n_acc;
            pending_commit_pos = cur_pos;
            cur_pos += n_acc;
            if (has_dflash) df_ctx_len = cur_pos;
            if (prefix_cache.enabled) {
                // Note: draft_blk[0..n_acc-1] is already compacted if a non-primary tree branch won!
                for (int k = 0; k < n_acc; ++k) prefix_cache.live_tokens.push_back(draft_blk[k]);
            }
            steps++;
            total_acc += n_acc;
            if (hybrid_offload && ((steps <= 12 && (steps & 1) == 0) || (steps > 12 && (steps % 4 == 0)))) {
                maybe_adapt_vram_cache((steps <= 12) ? 128 : 64, (steps <= 12) ? 0.90f : 0.92f, false, true);
            }

            bool stopped = false;
            size_t prev_sz = out.size();
            for (int k = 0; k < n_acc && (int)out.size() < max_new; ++k) {
                int64_t tok = win_toks[k];
                out.push_back(tok);
                hist.push_back(tok);
                if (use_prompt_lookup && hist.size() >= 5) insert4((int)hist.size() - 2);
                if (is_stop(tok)) { stopped = true; break; }
            }
            if (stream_tokens && out.size() > prev_sz) {
                printf("T ");
                for (size_t k = prev_sz; k < out.size(); ++k)
                    printf("%s%lld", (k > prev_sz) ? "," : "", (long long)out[k]);
                printf("\n");
                fflush(stdout);
            }
            if (stopped) break;
            anchor = win_toks[n_acc - 1];
        }
        flush_pending_commit();
        if (adapt_dma_pending) {
            CUDA_CHECK(cudaStreamSynchronize(stream_copy));
            adapt_dma_pending = false;
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        dec_sec = now_sec() - td0;
        avg_accept = (steps > 0) ? ((double)total_acc / steps) : 1.0;
        return out;
    }
};

__global__ void __launch_bounds__(256) k_acc_exp_hist(
    const int* __restrict__ topk_ids, int n, uint32_t* __restrict__ layer_hist
) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n && topk_ids[i] >= 0) atomicAdd(&layer_hist[topk_ids[i]], 1u);
}

void Qwen4IQEngine::launch_acc_exp_hist(int layer, int B) {
    int n = B * TOP_K;
    k_acc_exp_hist<<<(n + 255) / 256, 256, 0, stream>>>(d_topk_ids, n, d_exp_hist + (size_t)layer * NUM_EXPERTS);
}

// Tiny exact stride-256 SiLU(x/4) helper for final output_hc collapse!
__global__ void __launch_bounds__(256) k_out_hc_silu_256(
    const float* __restrict__ in_f32,   // [B, 256]
    __nv_bfloat16* __restrict__ out_bf  // [B, 256]
) {
    int b = blockIdx.x, tid = threadIdx.x;
    out_bf[(size_t)b * 256 + tid] = __float2bfloat16(silu_f32(in_f32[(size_t)b * 256 + tid] * 0.25f));
}

void Qwen4IQEngine::launch_output_hc_and_lmhead(const __nv_bfloat16* norm_src, int lm_B, bool do_prof) {
    if (do_prof && prof_ptr) prof_ptr->tic(stream);
    matmul_iq(w_out_hc_down, norm_src, nullptr, d_hc_down_inj_f32, lm_B, true, false, true);
    k_out_hc_silu_256<<<lm_B, 256, 0, stream>>>(d_hc_down_inj_f32, d_hc_down);
    matmul_iq(w_out_hc_up, d_hc_down, nullptr, d_hc_up, lm_B, false, false, true);
    k_hc_mix_finalize_q8<<<lm_B, 256, 0, stream>>>(norm_src, d_hc_up, d_mixed, d_q8_2048);
    if (do_prof && prof_ptr) { prof_ptr->toc(StageProfiler::S_OUT_HC, stream); prof_ptr->tic(stream); }

    if (enable_sampling) {
        using namespace q4_sample;
        for (int b0 = 0; b0 < lm_B; b0 += 16) {
            int cb = std::min(16, lm_B - b0);
            matmul_iq(w_lm_head, d_mixed + (size_t)b0 * HIDDEN_SIZE, d_q8_2048 + (size_t)b0 * 64,
                      d_sample_logits, cb, true, false, true);
            size_t part_off = (size_t)b0 * SAMPLE_TOPK_PARTS * SAMPLE_TOPK;
            k_logits_topk64_stage1<<<dim3(SAMPLE_TOPK_PARTS, cb), 256, 0, stream>>>(
                d_sample_logits, d_topk_part_v + part_off, d_topk_part_i + part_off
            );
        }
        k_logits_topk64_stage2<<<lm_B, 256, 0, stream>>>(
            d_topk_part_v, d_topk_part_i, d_topk_v, d_topk_i, d_out_ids
        );
        return;
    }

    // Wave 4.7: 873 GB/s coalesced INT8-TC LM-Head Argmax (100% 0-DIFF across T=1, 8, 16, 32, 64, 128!)
    int lm_parts = std::min(512, std::max(64, sm_count * 6));
    if (w_lm_head.is_s8tc) {
        auto launch_lm_p = [&](auto bt_tag) {
            constexpr int BT = decltype(bt_tag)::value;
            int gy = (lm_B + BT * 8 - 1) / (BT * 8);
            if (s8tc_pf && BT == 1) {
                #define CALL_LMP_PF(GT) k_lmhead_packed_argmax<GT, BT, true><<<dim3(lm_parts, gy), 128, 0, stream>>>(w_lm_head.ptr, d_q8_2048, d_lm_part_v, d_lm_part_i, lm_B)
                DISPATCH_S8TC_TYPE(w_lm_head.gtype, CALL_LMP_PF);
                #undef CALL_LMP_PF
            } else {
                #define CALL_LMP(GT) k_lmhead_packed_argmax<GT, BT, false><<<dim3(lm_parts, gy), 128, 0, stream>>>(w_lm_head.ptr, d_q8_2048, d_lm_part_v, d_lm_part_i, lm_B)
                DISPATCH_S8TC_TYPE(w_lm_head.gtype, CALL_LMP);
                #undef CALL_LMP
            }
        };
        if      (lm_B <= 8)  launch_lm_p(std::integral_constant<int, 1>{});
        else if (lm_B <= 16) launch_lm_p(std::integral_constant<int, 2>{});
        else if (lm_B <= 32) launch_lm_p(std::integral_constant<int, 4>{});
        else                 launch_lm_p(std::integral_constant<int, 8>{});
    } else if (lm_B == 1) {
        switch (w_lm_head.gtype) {
            case GGML_TYPE_Q6_K:   k_lm_head_argmax_stage1_ggml<GGML_TYPE_Q6_K,   1><<<lm_parts, 128, 0, stream>>>(w_lm_head.ptr, d_q8_2048, d_lm_part_v, d_lm_part_i, w_lm_head.row_bytes, 1); break;
            case GGML_TYPE_Q8_0:   k_lm_head_argmax_stage1_ggml<GGML_TYPE_Q8_0,   1><<<lm_parts, 128, 0, stream>>>(w_lm_head.ptr, d_q8_2048, d_lm_part_v, d_lm_part_i, w_lm_head.row_bytes, 1); break;
            case GGML_TYPE_Q4_K:   k_lm_head_argmax_stage1_ggml<GGML_TYPE_Q4_K,   1><<<lm_parts, 128, 0, stream>>>(w_lm_head.ptr, d_q8_2048, d_lm_part_v, d_lm_part_i, w_lm_head.row_bytes, 1); break;
            case GGML_TYPE_Q5_K:   k_lm_head_argmax_stage1_ggml<GGML_TYPE_Q5_K,   1><<<lm_parts, 128, 0, stream>>>(w_lm_head.ptr, d_q8_2048, d_lm_part_v, d_lm_part_i, w_lm_head.row_bytes, 1); break;
            case GGML_TYPE_IQ4_XS: k_lm_head_argmax_stage1_ggml<GGML_TYPE_IQ4_XS, 1><<<lm_parts, 128, 0, stream>>>(w_lm_head.ptr, d_q8_2048, d_lm_part_v, d_lm_part_i, w_lm_head.row_bytes, 1); break;
            default: fprintf(stderr, "Unsupported lm_head gtype %u\n", w_lm_head.gtype); std::exit(1);
        }
    } else {
        switch (w_lm_head.gtype) {
            case GGML_TYPE_Q6_K:   k_lm_head_argmax_stage1_ggml<GGML_TYPE_Q6_K,   8><<<lm_parts, 128, 0, stream>>>(w_lm_head.ptr, d_q8_2048, d_lm_part_v, d_lm_part_i, w_lm_head.row_bytes, lm_B); break;
            case GGML_TYPE_Q8_0:   k_lm_head_argmax_stage1_ggml<GGML_TYPE_Q8_0,   8><<<lm_parts, 128, 0, stream>>>(w_lm_head.ptr, d_q8_2048, d_lm_part_v, d_lm_part_i, w_lm_head.row_bytes, lm_B); break;
            case GGML_TYPE_Q4_K:   k_lm_head_argmax_stage1_ggml<GGML_TYPE_Q4_K,   8><<<lm_parts, 128, 0, stream>>>(w_lm_head.ptr, d_q8_2048, d_lm_part_v, d_lm_part_i, w_lm_head.row_bytes, lm_B); break;
            case GGML_TYPE_Q5_K:   k_lm_head_argmax_stage1_ggml<GGML_TYPE_Q5_K,   8><<<lm_parts, 128, 0, stream>>>(w_lm_head.ptr, d_q8_2048, d_lm_part_v, d_lm_part_i, w_lm_head.row_bytes, lm_B); break;
            case GGML_TYPE_IQ4_XS: k_lm_head_argmax_stage1_ggml<GGML_TYPE_IQ4_XS, 8><<<lm_parts, 128, 0, stream>>>(w_lm_head.ptr, d_q8_2048, d_lm_part_v, d_lm_part_i, w_lm_head.row_bytes, lm_B); break;
            default: fprintf(stderr, "Unsupported lm_head gtype %u\n", w_lm_head.gtype); std::exit(1);
        }
    }
    k_lm_head_argmax_stage2_iq<<<lm_B, 256, 0, stream>>>(d_lm_part_v, d_lm_part_i, d_out_ids, lm_parts);
    if (do_prof && prof_ptr) prof_ptr->toc(StageProfiler::S_LM_HEAD, stream);
}

__global__ void __launch_bounds__(256) k_f32_to_f16_vec_iq(
    const float* __restrict__ src, __half* __restrict__ dst, size_t n
) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half_rn(src[i]);
}

void Qwen4IQEngine::dump_logits(const std::vector<std::vector<int64_t>>& prompts, const std::string& out_path) {
    constexpr int CHUNK = 8;
    uint32_t total_toks = 0;
    for (const auto& pr : prompts) total_toks += (uint32_t)pr.size();
    FILE* fout = fopen(out_path.c_str(), "wb");
    if (!fout) { fprintf(stderr, "Cannot open %s for writing\n", out_path.c_str()); std::exit(1); }
    uint32_t hdr[4] = {0x474C3451u, total_toks, (uint32_t)VOCAB_SIZE, 16u}; // "Q4LG", N, V, FP16
    fwrite(hdr, sizeof(uint32_t), 4, fout);

    float* d_logits_f32 = nullptr;
    __half* d_logits_f16 = nullptr;
    CUDA_CHECK(cudaMalloc(&d_logits_f32, (size_t)CHUNK * VOCAB_SIZE * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_logits_f16, (size_t)CHUNK * VOCAB_SIZE * sizeof(__half)));
    std::vector<uint16_t> h_f16((size_t)CHUNK * VOCAB_SIZE);

    double t0 = now_sec();
    for (const auto& pr : prompts) {
        reset_state();
        int N = (int)pr.size();
        for (int p = 0; p < N; p += CHUNK) {
            int C = std::min(CHUNK, N - p);
            CUDA_CHECK(cudaMemcpyAsync(d_tok_ids, pr.data() + p, (size_t)C * sizeof(int64_t), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_pos, &p, sizeof(int), cudaMemcpyHostToDevice, stream));
            bool sparse = (p + C > 2051);
            forward_target_body(C, false, sparse, d_pos, p, false);
            matmul_iq(w_out_hc_down, d_normed, nullptr, d_hc_down_inj_f32, C, true, false, true);
            k_out_hc_silu_256<<<C, 256, 0, stream>>>(d_hc_down_inj_f32, d_hc_down);
            matmul_iq(w_out_hc_up, d_hc_down, nullptr, d_hc_up, C, false, false, true);
            k_hc_mix_finalize_q8<<<C, 256, 0, stream>>>(d_normed, d_hc_up, d_mixed, d_q8_2048);
            matmul_iq(w_lm_head, d_mixed, d_q8_2048, d_logits_f32, C, true, false, true);
            size_t tot = (size_t)C * VOCAB_SIZE;
            k_f32_to_f16_vec_iq<<<(tot + 255) / 256, 256, 0, stream>>>(d_logits_f32, d_logits_f16, tot);
            CUDA_CHECK(cudaMemcpyAsync(h_f16.data(), d_logits_f16, tot * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            fwrite(h_f16.data(), sizeof(uint16_t), tot, fout);
        }
    }
    fclose(fout);
    CUDA_CHECK(cudaFree(d_logits_f32));
    CUDA_CHECK(cudaFree(d_logits_f16));
    printf("[KLD] Dumped %u x %d FP16 logits to %s in %.2fs\n", total_toks, VOCAB_SIZE, out_path.c_str(), now_sec() - t0);
    fflush(stdout);
}

// ============================================================================
// CLI Driver
// ============================================================================
static std::vector<int64_t> parse_i64_csv(const std::string& s) {
    std::vector<int64_t> v;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) v.push_back(std::stoll(item));
    }
    return v;
}

int main(int argc, char** argv) {
    std::string model_path   = "/root/models/qwen4_iq.q4iq";
    std::string ple_path     = "/root/models/ngram/Qwen4-35B-A3B-ngram-IQ4_NL.gguf";
    std::string dflash_path  = "";
    std::string cvec_path    = "";
    std::string exp_prof     = "";
    std::string dump_prof    = "";
    std::string dump_logits  = "";
    std::string mode         = "both";
    std::string ids_str      = "151644,872,198,9707,151645,198,151644,77091,198";
    std::string ids_list_str = "";
    std::string ids_file     = "";
    std::string stop_str     = "248046,248044";
#ifdef _WIN32
    int vram_res = 768; // Windows WDDM compositor + CUDA Graph headroom guard (override with --vram-reserve-mb)
#else
    int vram_res = 384;
#endif
    int max_seq = 65536, max_new = 128, kv_mode = -1, force_vram = 0, df_vocab = 98304;
    bool max_seq_explicit = false;
    bool dynamic_ctx = false;
    int  kv_vram_mb  = -1;
    int  kv_ram_mb   = -1;
    std::string kv_ssd_dir = "";
    int  kv_ssd_mb   = 0;
    bool kv_trim_idle = false;
    int  prefix_cache_slots = 4;
    bool ple_async = true;
    int   hc_q4_mode          = 3;    // 0=off, 1=down_inj, 2=up, 3=all (Exp 2.2)
    bool  router_bf16_compact = true; // convert F32 moe.router -> BF16 (Exp 2.2)
    bool  hc_up_fuse          = true; // fuse HC Up + Mix Finalize + Q8_1 (Exp 2.3)
    bool  moe_v2              = true; // 8-warp MoE GU v2 + SMEM-cached 16-row MoE Down v2 (Exp 2.4)
    bool  shared_overlap      = true; // overlap Shared Expert (stream_aux) with MoE (stream) (Exp 2.5)
    bool  proj_overlap        = true; // overlap GDN ba & QSA k/v/idx_qk on stream_aux (Exp 2.5b)
    float df_tree_thresh2     = 2.0f; // Phase 3A: adaptive T=8 2-branch tree when margin0 < thresh2 (0=off)
    float df_tree_thresh3     = 0.8f; // Phase 3A: adaptive T=8 3-branch tree when margin0 < thresh3 (0=off)
    bool  df_tree_sparse      = true; // Phase 4A: enable adaptive T=8 tree past 2051 tokens (sparse 2K..1M!)
    bool  gdn_v2              = false; // disabled by default: v0.3.1 8-tok chunked k_gdn_recurrence_iq + commit_all30_iq is faster & 0-DIFF B=1..128!
    bool  df_attn_tc          = true; // Phase 4C (Exp 4.5): GQA-8 Batch-8 BF16-TC Split-KV DFlash2 attention + inline Q8_1
    bool  df_conv_fuse        = true; // Phase 5 (Exp 5.4): fused DFlash2 grouped_conv(side=1)+add_rmsnorm_q8 (-10 launches)
    bool  qsa_gather          = true; // Phase 5 (Exp 5.6): deduplicated QSA RAM-UVA gather for B=2..8 sparse (4x faster 64K-1M!)
    bool  s8tc_pf             = true; // Phase 6/7 (Exp 6.1+6.3a+7.1): software-pipelined prefetch in s8tc & bf16tc kernels
    bool  moe_dn4             = true; // Phase 7 (Exp 7.2a): compact MAX4 MoE Down v2 for B<=8
    bool  router_fuse         = true; // Phase 7 (Exp 7.3): fused warp-per-token router topk8+group for B=2..8
    bool  sh_gate_fuse        = true; // Phase 7 (Exp 7.4a): fuse sh_gate_dot + swiglu_512_to_q8 (-40 launches/step)
    bool  gdn_save_only       = true; // Phase 8 (Exp 8.1a): skip redundant GDN qkvz[0..8191] write during verify (-3.93 MB/step)
    bool  hc_comb_spec        = true; // Phase 8 (Exp 8.1b): specialized k_hc_combine_cvec_norm_q8_spec<HAS_MOE,HAS_CVEC,HAS_Q8> (80x/step)
    bool  df_embed_fuse       = true; // Phase 8 (Exp 8.1c): fused DFlash2 uint4 UVA embed+rmsnorm + 8-warp swiglu_6144_q8_v2
    bool  qsa_f16tc_v2        = true; // Phase 8 (Exp 8.2a): 128-th half-warp parallel softmax + 4-barrier QSA FP16-TC prefill
    bool  pf_half_fuse        = true; // Phase 8 (Exp 8.3c): bit-exact half->bf16 fusion in prefill consumers (-270 launches, -2.4 GB/chunk!)
    bool  bf16_mmv512         = true; // Phase 8 (Exp 8.4b): 512-block 1row_256 MMV for DFlash2 [512,2048] BF16 conv_proj (16x more blocks!)
    bool  idx_batch64         = true; // Phase 8 (Exp 8.5): adaptive idx_batch=64 (<=256K) / 32 (512K) / 16 (1M) in dynamic_ctx (4x fewer QSA indexer passes!)
    bool  qsa_idx_v2          = true; // Phase 9 (Exp 9.1): L2-tiled (n_q8, n_sp) QSA indexer + 256B anti-aliased scores_stride
    bool  qsa_kv_v2           = true; // Phase 9 (Exp 9.2): dim3(2, B) L2-coupled KV heads + PRMT/HMUL2 fast int8->half2 KV dequant in QSA prefill
    bool  qsa_rope_v2         = true; // Phase 9 (Exp 9.3): precomputed FP64 RoPE inv_freq + 1-warp sincos + QSA QKV half->bf16 fusion (-40 launches)
    float moe_topk_thresh = 1.0f; // 1.0 = exact Top-8; <1.0 = entropy-gated dynamic Top-K (Exp 5)
    int   moe_min_k       = 8;    // minimum active experts per token when moe_topk_thresh < 1.0
    float cvec_scale = 1.0f, df_conf = 0.0f;
    bool profile_step = false;
    bool profile_bd   = false;
    bool profile_pf   = false;
    int  profile_pos  = 64;
    bool no_wy = false;
    bool embed_uva = false;
    bool serve_stdin = false;
    bool allow_sampling = false;
    q4_sample::SampleConfig sample_cfg;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if      (a == "--model")           model_path   = next();
        else if (a == "--ple-gguf")        ple_path     = next();
        else if (a == "--dflash")          dflash_path  = next();
        else if (a == "--df-vocab")        df_vocab     = std::stoi(next());
        else if (a == "--df-conf")         df_conf      = std::stof(next());
        else if (a == "--cvec")            cvec_path    = next();
        else if (a == "--cvec-scale")      cvec_scale   = std::stof(next());
        else if (a == "--expert-profile")  exp_prof     = next();
        else if (a == "--dump-expert-profile") dump_prof = next();
        else if (a == "--dump-logits")         dump_logits = next();
        else if (a == "--profile-step")    profile_step = true;
        else if (a == "--profile-breakdown") profile_bd = true;
        else if (a == "--profile-prefill") { profile_bd = true; profile_pf = true; }
        else if (a == "--profile-pos")     profile_pos  = std::stoi(next());
        else if (a == "--no-wy")           no_wy        = true;
        else if (a == "--embed-uva")       embed_uva    = true;
        else if (a == "--serve-stdin")     serve_stdin  = true;
        else if (a == "--allow-sampling")  allow_sampling = true;
        else if (a == "--temp")            { sample_cfg.temp = std::stof(next()); if (sample_cfg.temp > 0.0f) allow_sampling = true; }
        else if (a == "--top-p")           sample_cfg.top_p = std::stof(next());
        else if (a == "--top-k")           sample_cfg.top_k = std::stoi(next());
        else if (a == "--seed")            sample_cfg.seed  = (uint64_t)std::stoull(next());
        else if (a == "--dynamic-ctx")     dynamic_ctx  = true;
        else if (a == "--kv-vram-mb")      kv_vram_mb   = std::stoi(next());
        else if (a == "--kv-ram-mb")       kv_ram_mb    = std::stoi(next());
        else if (a == "--kv-ssd-dir")      kv_ssd_dir   = next();
        else if (a == "--kv-ssd-mb")       kv_ssd_mb    = std::stoi(next());
        else if (a == "--kv-trim-idle")    kv_trim_idle = true;
        else if (a == "--prefix-cache-slots") prefix_cache_slots = std::stoi(next());
        else if (a == "--no-prefix-cache") prefix_cache_slots = 0;
        else if (a == "--no-ple-async")    ple_async = false;
        else if (a == "--no-hc-q4")        hc_q4_mode = 0;
        else if (a == "--hc-q4-mode") {
            std::string hm = next();
            if      (hm == "none" || hm == "off") hc_q4_mode = 0;
            else if (hm == "down")                hc_q4_mode = 1;
            else if (hm == "up")                  hc_q4_mode = 2;
            else                                  hc_q4_mode = 3;
        }
        else if (a == "--no-router-bf16")  router_bf16_compact = false;
        else if (a == "--no-hc-fuse")      hc_up_fuse = false;
        else if (a == "--no-moe-v2")       moe_v2 = false;
        else if (a == "--no-shared-overlap") shared_overlap = false;
        else if (a == "--no-proj-overlap")   proj_overlap = false;
        else if (a == "--no-df-tree")        { df_tree_thresh2 = 0.0f; df_tree_thresh3 = 0.0f; }
        else if (a == "--df-tree-thresh")    df_tree_thresh2 = std::stof(next());
        else if (a == "--df-tree-thresh3")   df_tree_thresh3 = std::stof(next());
        else if (a == "--no-df-tree-sparse") df_tree_sparse = false;
        else if (a == "--no-gdn-v2")         gdn_v2 = false;
        else if (a == "--no-df-attn-tc")     df_attn_tc = false;
        else if (a == "--no-df-conv-fuse")   df_conv_fuse = false;
        else if (a == "--no-qsa-gather")     qsa_gather   = false;
        else if (a == "--no-s8tc-pf")        s8tc_pf      = false;
        else if (a == "--no-moe-dn4")        moe_dn4      = false;
        else if (a == "--no-router-fuse")    router_fuse  = false;
        else if (a == "--no-sh-gate-fuse")   sh_gate_fuse = false;
        else if (a == "--no-gdn-save-only")  gdn_save_only = false;
        else if (a == "--no-hc-comb-spec")   hc_comb_spec  = false;
        else if (a == "--no-df-embed-fuse")  df_embed_fuse = false;
        else if (a == "--no-qsa-f16tc-v2")   qsa_f16tc_v2  = false;
        else if (a == "--no-pf-half-fuse")   pf_half_fuse  = false;
        else if (a == "--no-bf16-mmv512")    bf16_mmv512   = false;
        else if (a == "--no-idx-batch64")    idx_batch64   = false;
        else if (a == "--no-qsa-idx-v2")     qsa_idx_v2    = false;
        else if (a == "--no-qsa-kv-v2")      qsa_kv_v2     = false;
        else if (a == "--no-qsa-rope-v2")    qsa_rope_v2   = false;
        else if (a == "--moe-topk-thresh") moe_topk_thresh = std::stof(next());
        else if (a == "--moe-min-k")       moe_min_k       = std::stoi(next());
        else if (a == "--mode")            mode         = next();
        else if (a == "--ids")             ids_str      = next();
        else if (a == "--ids-list")        ids_list_str = next();
        else if (a == "--ids-file" || a == "--prompts-file") ids_file = next();
        else if (a == "--quiet")           { /* accepted for eval_accuracy.py compatibility */ }
        else if (a == "--stop-ids")        stop_str     = next();
        else if (a == "--max-seq")         { max_seq = std::stoi(next()); max_seq_explicit = true; }
        else if (a == "--max-new")         max_new      = std::stoi(next());
        else if (a == "--vram-reserve-mb") vram_res     = std::stoi(next());
        else if (a == "--force-vram-mb")   force_vram   = std::stoi(next());
        else if (a == "--kv") {
            std::string km = next();
            if      (km == "bf16") kv_mode = 0;
            else if (km == "int8") kv_mode = 1;
            else if (km == "int4") kv_mode = 2;
            else                   kv_mode = -1;
        }
    }

    if (dynamic_ctx && !max_seq_explicit) {
        max_seq = 1048576;
    }

    Qwen4IQEngine eng;
    eng.df_vocab_limit = df_vocab;
    eng.df_conf_thresh  = df_conf;
    eng.disable_wy      = no_wy;
    eng.force_embed_uva = embed_uva;
    eng.enable_sampling = allow_sampling;
    eng.sample_cfg      = sample_cfg;
    eng.dynamic_ctx     = dynamic_ctx;
    eng.kv_vram_mb      = kv_vram_mb;
    eng.kv_ram_mb       = kv_ram_mb;
    eng.kv_ssd_dir      = kv_ssd_dir;
    eng.kv_ssd_mb       = kv_ssd_mb;
    eng.kv_trim_idle    = kv_trim_idle;
    eng.prefix_cache_slots = prefix_cache_slots;
    eng.ple_async       = ple_async;
    eng.hc_q4_mode      = hc_q4_mode;
    eng.router_bf16_compact = router_bf16_compact;
    eng.hc_up_fuse      = hc_up_fuse;
    eng.moe_v2          = moe_v2;
    eng.shared_overlap  = shared_overlap;
    eng.proj_overlap    = proj_overlap;
    eng.df_tree_thresh2 = df_tree_thresh2;
    eng.df_tree_thresh3 = df_tree_thresh3;
    eng.df_tree_sparse  = df_tree_sparse;
    eng.gdn_v2          = gdn_v2;
    eng.df_attn_tc      = df_attn_tc;
    eng.df_conv_fuse    = df_conv_fuse;
    eng.qsa_gather      = qsa_gather;
    eng.s8tc_pf         = s8tc_pf;
    eng.moe_dn4         = moe_dn4;
    eng.router_fuse     = router_fuse;
    eng.sh_gate_fuse    = sh_gate_fuse;
    eng.gdn_save_only   = gdn_save_only;
    eng.hc_comb_spec    = hc_comb_spec;
    eng.df_embed_fuse   = df_embed_fuse;
    eng.qsa_f16tc_v2    = qsa_f16tc_v2;
    eng.pf_half_fuse    = pf_half_fuse;
    eng.bf16_mmv512     = bf16_mmv512;
    eng.idx_batch64     = idx_batch64;
    eng.qsa_idx_v2      = qsa_idx_v2;
    eng.qsa_kv_v2       = qsa_kv_v2;
    eng.qsa_rope_v2     = qsa_rope_v2;
    eng.moe_topk_thresh = moe_topk_thresh;
    eng.moe_min_k       = moe_min_k;
    eng.init(model_path, ple_path, dflash_path, cvec_path, exp_prof, max_seq, kv_mode, vram_res, force_vram, cvec_scale);
    if (!dump_prof.empty()) eng.enable_expert_profiler();
    if (profile_step) eng.profile_step_latency(profile_pos);
    if (profile_bd)   eng.profile_breakdown(profile_pos, profile_pf);

    auto stop_ids = parse_i64_csv(stop_str);

    if (!dump_logits.empty()) {
        std::vector<std::vector<int64_t>> kprompts;
        if (!ids_file.empty()) {
            std::ifstream ifs(ids_file);
            if (!ifs) { fprintf(stderr, "Cannot open ids-file %s\n", ids_file.c_str()); return 1; }
            std::string line;
            while (std::getline(ifs, line)) {
                if (!line.empty()) kprompts.push_back(parse_i64_csv(line));
            }
        } else {
            kprompts.push_back(parse_i64_csv(ids_str));
        }
        eng.dump_logits(kprompts, dump_logits);
        return 0;
    }

    if (serve_stdin) {
        const auto default_sample = eng.sample_cfg;
        std::vector<int64_t> w_ids = {9707, 1879};
        double wp = 0.0, wd = 0.0, wa = 1.0;
        eng.generate_nospec(w_ids, 4, stop_ids, wp, wd, false);
        if (eng.has_dflash) eng.generate_spec(w_ids, 8, stop_ids, true, wp, wd, wa, false);
        printf("READY\n");
        fflush(stdout);
        std::string line;
        while (std::getline(std::cin, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty()) continue;
            if (line == "QUIT") break;
            if (line == "KVSTATS") {
                eng.print_kv_stats_line();
                fflush(stdout);
                continue;
            }
            std::istringstream iss(line);
            std::string cmd, req_mode, req_stops_str, req_ids_str;
            int req_max_new = 512;
            eng.sample_cfg = default_sample;
            if (!(iss >> cmd)) {
                printf("ERR bad_request\n");
                fflush(stdout);
                continue;
            }
            if (cmd == "GEN_S") {
                float r_temp = 0.0f, r_top_p = 1.0f;
                int r_top_k = 0;
                uint64_t r_seed = 42ULL;
                if (!(iss >> req_mode >> req_max_new >> r_temp >> r_top_p >> r_top_k >> r_seed >> req_stops_str >> req_ids_str)) {
                    printf("ERR bad_request\n");
                    fflush(stdout);
                    continue;
                }
                eng.sample_cfg.temp  = r_temp;
                eng.sample_cfg.top_p = r_top_p;
                eng.sample_cfg.top_k = r_top_k;
                eng.sample_cfg.seed  = r_seed;
            } else if (cmd == "GEN") {
                if (!(iss >> req_mode >> req_max_new >> req_stops_str >> req_ids_str)) {
                    printf("ERR bad_request\n");
                    fflush(stdout);
                    continue;
                }
            } else {
                printf("ERR bad_request\n");
                fflush(stdout);
                continue;
            }
            auto req_prompt = parse_i64_csv(req_ids_str);
            if (req_prompt.empty()) {
                printf("ERR empty_prompt\n");
                fflush(stdout);
                continue;
            }
            int eff_cap = eng.effective_max_seq();
            int avail = eff_cap - (int)req_prompt.size() - 16;
            if (avail < 1) {
                printf("ERR prompt_too_long %zu %d\n", req_prompt.size(), eff_cap);
                fflush(stdout);
                continue;
            }
            if (req_max_new == 0) {
                req_max_new = avail;
            } else {
                if (req_max_new < 1) req_max_new = 1;
                if (req_max_new > avail) req_max_new = avail;
            }
            auto req_stops = (req_stops_str == "-") ? stop_ids : parse_i64_csv(req_stops_str);
            double pf_s = 1e-9, dec_s = 1e-9, avg_acc = 1.0;
            std::vector<int64_t> out;
            if (req_mode == "nospec" || !eng.has_dflash) {
                out = eng.generate_nospec(req_prompt, req_max_new, req_stops, pf_s, dec_s, true);
            } else {
                bool use_pl = (req_mode == "hybrid");
                out = eng.generate_spec(req_prompt, req_max_new, req_stops, use_pl, pf_s, dec_s, avg_acc, true);
            }
            double pf_tps = (pf_s > 0.0) ? ((double)req_prompt.size() / pf_s) : 0.0;
            double dec_tps = (out.size() > 1 && dec_s > 0.0) ? ((double)(out.size() - 1) / dec_s) : 0.0;
            if (eng.dynamic_ctx) {
                eng.print_kv_stats_line();
            }
            printf("DONE %zu %.1f %.1f %.3f\n", out.size(), pf_tps, dec_tps, avg_acc);
            fflush(stdout);
        }
        return 0;
    }

    std::vector<std::vector<int64_t>> prompts;
    if (!ids_file.empty()) {
        std::ifstream ifs(ids_file);
        if (!ifs) { fprintf(stderr, "Cannot open ids-file %s\n", ids_file.c_str()); return 1; }
        std::string line;
        while (std::getline(ifs, line)) {
            if (!line.empty()) prompts.push_back(parse_i64_csv(line));
        }
    } else if (!ids_list_str.empty()) {
        std::stringstream ss(ids_list_str);
        std::string item;
        while (std::getline(ss, item, ';')) {
            if (!item.empty()) prompts.push_back(parse_i64_csv(item));
        }
    } else {
        prompts.push_back(parse_i64_csv(ids_str));
    }

    for (size_t pi = 0; pi < prompts.size(); ++pi) {
        const auto& pr = prompts[pi];
        int eff_max_new = (max_new <= 0) ? std::max(1, eng.effective_max_seq() - (int)pr.size() - 16) : max_new;
        printf("=== PROMPT_IDX %zu (%zu tokens) ===\n", pi, pr.size());
        std::vector<int64_t> ns_out, df_out;
        if (mode == "nospec" || mode == "both" || mode == "hybrid-both") {
            double pf_s = 0, dec_s = 0;
            ns_out = eng.generate_nospec(pr, eff_max_new, stop_ids, pf_s, dec_s);
            double dec_tps = (ns_out.size() > 1) ? ((ns_out.size() - 1) / dec_s) : 0.0;
            printf("[NOSPEC]  %zu tokens | %.1f tok/s | prefill=%.1f tok/s (ttft=%.3fs) | first 16 ids:",
                   ns_out.size(), dec_tps, pr.size() / pf_s, pf_s);
            for (size_t k = 0; k < std::min<size_t>(16, ns_out.size()); ++k) printf(" %lld", (long long)ns_out[k]);
            printf("\nALL_NOSPEC_IDS:");
            for (size_t k = 0; k < ns_out.size(); ++k) printf("%s%lld", k ? "," : "", (long long)ns_out[k]);
            printf("\n");
            if (eng.dynamic_ctx) eng.print_kv_stats_line();
        }
        if ((mode == "dflash2" || mode == "hybrid" || mode == "both" || mode == "hybrid-both") && eng.has_dflash) {
            double pf_s = 0, dec_s = 0, avg_acc = 1.0;
            bool use_pl = (mode == "hybrid" || mode == "hybrid-both");
            df_out = eng.generate_spec(pr, eff_max_new, stop_ids, use_pl, pf_s, dec_s, avg_acc);
            double dec_tps = (df_out.size() > 1) ? ((df_out.size() - 1) / dec_s) : 0.0;
            printf("[%s] %zu tokens | %.1f tok/s | avg_accept=%.3f | prefill=%.1f tok/s (ttft=%.3fs) | first 16 ids:",
                   use_pl ? "HYBRID" : "DFLASH2", df_out.size(), dec_tps, avg_acc, pr.size() / pf_s, pf_s);
            for (size_t k = 0; k < std::min<size_t>(16, df_out.size()); ++k) printf(" %lld", (long long)df_out[k]);
            printf("\nALL_DFLASH2_IDS:");
            for (size_t k = 0; k < df_out.size(); ++k) printf("%s%lld", k ? "," : "", (long long)df_out[k]);
            printf("\n");
            if (eng.dynamic_ctx) eng.print_kv_stats_line();
        }
        if ((mode == "both" || mode == "hybrid-both") && !ns_out.empty() && !df_out.empty()) {
            size_t n = std::min(ns_out.size(), df_out.size());
            size_t match = 0;
            while (match < n && ns_out[match] == df_out[match]) match++;
            printf("[PARITY]  %zu/%zu exact match (%s)\n", match, n, (match == n && ns_out.size() == df_out.size()) ? "0-DIFF PASS" : "DIFF");
        }
        fflush(stdout);
    }
    if (!dump_prof.empty()) eng.dump_expert_profile(dump_prof);
    return 0;
}
