// qwen4_fast — Zero-Python C++17 / Blackwell sm_120a CUDA Inference Engine
// for Qwen4-35B-A3B-NVFP4 + DFlash2 Parallel Block Speculative Decoding.
//
// Highlights:
// - 100% zero-Python native C++/CUDA binary, instant mmap .q4b GPU weight loader
// - Zero-copy GPU-direct PCIe UVA PLE (Per-Layer N-gram Embedding) inside CUDA Graph
// - Native Blackwell sm_120a FP4 E2M1x2 -> FP16x2 fused MoE kernels (active-worklist)
// - Warp-vectorized MXFP8 (UE8M0) attention projections & fused Gated DeltaNet
// - Fused Hyper-Connection combine + next-stage grouped RMSNorm
// - Full CUDA Graph capture for B=1 decode, B=8 target verify, and DFlash2 drafting

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cmath>
#include <string>
#include <vector>
#include <unordered_map>
#include <unordered_set>
#include <chrono>
#include <fstream>
#include <iostream>
#include <sstream>
#include <algorithm>
#ifdef _WIN32
#include <atomic>
#include <filesystem>
#include <thread>
#define Q4F_FSEEK64 _fseeki64
#else
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <dirent.h>
#include <omp.h>
#endif

#include "model_format.hpp"
#include "kernels_gemm.cuh"
#include "kernels_ops.cuh"
#include "kernels_dflash2.cuh"
#include "kernels_tc.cuh"
#include "kernels_w15.cuh"
#include "kernels_w16.cuh"
#include "kernels_w18.cuh"
#include "kernels_longctx.cuh"
#include "kernels_w20.cuh"
#include "kernels_w21.cuh"
#include "kernels_w21c.cuh"
#include "kernels_w22_qsa.cuh"
#include "sampling.cuh"

using namespace q4;

__global__ void k_set_int(int* dst, int val) { *dst = val; }
__global__ void k_set_i64(int64_t* dst, int64_t val) { *dst = val; }
__global__ void k_set_i64x2(int64_t* dst, int64_t a, int64_t b) { dst[0] = a; dst[1] = b; }
__global__ void k_set_spec_step_args(
    int* d_pos_commit, int prev_pos,
    int* d_pos, int new_pos,
    int64_t* d_df_mask_ids, int64_t anchor_tok,
    int64_t* d_ple_prev_ctx, int64_t ple_a, int64_t ple_b
) {
    *d_pos_commit    = prev_pos;
    *d_pos           = new_pos;
    d_df_mask_ids[0] = anchor_tok;
    d_ple_prev_ctx[0] = ple_a;
    d_ple_prev_ctx[1] = ple_b;
}

#define CUDA_CHECK(call) do {                                            \
    cudaError_t err = (call);                                            \
    if (err != cudaSuccess) {                                            \
        fprintf(stderr, "CUDA ERROR %s:%d: %s\n", __FILE__, __LINE__,    \
                cudaGetErrorString(err));                                \
        std::exit(1);                                                    \
    }                                                                    \
} while (0)

// Hardware Programmatic Dependent Launch (PDL) launcher for Hopper/Blackwell sm_120a!
// Safe inside CUDA Graph stream capture; only used on downstream kernels that execute PDL_WAIT().
template<typename KernelFn, typename... Args>
inline void launch_pdl(bool enable_pdl, KernelFn fn, dim3 grid, dim3 block, size_t smem, cudaStream_t st, Args... args) {
    if (enable_pdl) {
        cudaLaunchAttribute attrs[1];
        attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attrs[0].val.programmaticStreamSerializationAllowed = 1;
        cudaLaunchConfig_t cfg = {};
        cfg.gridDim = grid;
        cfg.blockDim = block;
        cfg.dynamicSmemBytes = smem;
        cfg.stream = st;
        cfg.attrs = attrs;
        cfg.numAttrs = 1;
        CUDA_CHECK(cudaLaunchKernelEx(&cfg, fn, args...));
    } else {
        fn<<<grid, block, smem, st>>>(args...);
    }
}

// ============================================================================
// Flat .q4b GPU Loader (single contiguous device allocation + mmap stream)
// ============================================================================
struct Q4BGpuBundle {
    void* d_base = nullptr;
    size_t total_data_bytes = 0;
    std::unordered_map<std::string, void*> ptrs;

    void load(const std::string& path) {
        auto t0 = std::chrono::high_resolution_clock::now();
#ifdef _WIN32
        FILE* fp = fopen(path.c_str(), "rb");
        if (!fp) { perror(("fopen " + path).c_str()); std::exit(1); }
        Q4BHeader hdr{};
        if (fread(&hdr, sizeof(Q4BHeader), 1, fp) != 1 || hdr.magic != Q4B_MAGIC || hdr.version != Q4B_VERSION) {
            fprintf(stderr, "Bad .q4b header in %s\n", path.c_str());
            std::exit(1);
        }
        const uint32_t num_tensors = hdr.num_tensors;
        std::vector<TensorEntry> entries(num_tensors);
        if (num_tensors > 0 && fread(entries.data(), sizeof(TensorEntry), num_tensors, fp) != num_tensors) {
            fprintf(stderr, "Truncated .q4b table in %s\n", path.c_str());
            std::exit(1);
        }
        total_data_bytes = hdr.total_file_bytes - hdr.data_start_offset;
        CUDA_CHECK(cudaMalloc(&d_base, total_data_bytes));
        uint8_t* dst = static_cast<uint8_t*>(d_base);
        constexpr size_t CHUNK = 64ULL * 1024 * 1024;
        std::vector<uint8_t> buf(CHUNK);
        Q4F_FSEEK64(fp, (int64_t)hdr.data_start_offset, SEEK_SET);
        for (size_t off = 0; off < total_data_bytes; off += CHUNK) {
            size_t n = std::min(CHUNK, total_data_bytes - off);
            if (fread(buf.data(), 1, n, fp) != n) {
                fprintf(stderr, "Short read in %s\n", path.c_str());
                std::exit(1);
            }
            CUDA_CHECK(cudaMemcpy(dst + off, buf.data(), n, cudaMemcpyHostToDevice));
        }
        for (uint32_t i = 0; i < num_tensors; ++i) {
            size_t rel = entries[i].offset - hdr.data_start_offset;
            ptrs[std::string(entries[i].name)] = dst + rel;
        }
        fclose(fp);
#else
        int fd = open(path.c_str(), O_RDONLY);
        if (fd < 0) { perror(("open " + path).c_str()); std::exit(1); }
        struct stat st;
        fstat(fd, &st);
        size_t fsize = st.st_size;
        void* mapped = mmap(nullptr, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
        if (mapped == MAP_FAILED) { perror("mmap"); std::exit(1); }
        madvise(mapped, fsize, MADV_SEQUENTIAL);

        const Q4BHeader* hdr = reinterpret_cast<const Q4BHeader*>(mapped);
        if (hdr->magic != Q4B_MAGIC || hdr->version != Q4B_VERSION) {
            fprintf(stderr, "Bad .q4b header in %s\n", path.c_str());
            std::exit(1);
        }
        const TensorEntry* entries = reinterpret_cast<const TensorEntry*>(
            static_cast<const uint8_t*>(mapped) + sizeof(Q4BHeader)
        );
        total_data_bytes = hdr->total_file_bytes - hdr->data_start_offset;
        CUDA_CHECK(cudaMalloc(&d_base, total_data_bytes));

        // Copy in 256 MB chunks so OS page cache streams smoothly
        const uint8_t* src = static_cast<const uint8_t*>(mapped) + hdr->data_start_offset;
        uint8_t* dst = static_cast<uint8_t*>(d_base);
        constexpr size_t CHUNK = 256ULL * 1024 * 1024;
        for (size_t off = 0; off < total_data_bytes; off += CHUNK) {
            size_t n = std::min(CHUNK, total_data_bytes - off);
            CUDA_CHECK(cudaMemcpy(dst + off, src + off, n, cudaMemcpyHostToDevice));
        }

        const uint32_t num_tensors = hdr->num_tensors;
        for (uint32_t i = 0; i < num_tensors; ++i) {
            size_t rel = entries[i].offset - hdr->data_start_offset;
            ptrs[std::string(entries[i].name)] = dst + rel;
        }
        munmap(mapped, fsize);
        close(fd);
#endif
        auto t1 = std::chrono::high_resolution_clock::now();
        double s = std::chrono::duration<double>(t1 - t0).count();
        printf("Loaded %s: %u tensors (%.2f GB) to GPU in %.2fs (%.1f GB/s)\n",
               path.c_str(), num_tensors, total_data_bytes / 1e9, s,
               (total_data_bytes / 1e9) / s);
        fflush(stdout);
    }

    template<typename T>
    const T* get(const std::string& name) const {
        auto it = ptrs.find(name);
        if (it == ptrs.end()) {
            fprintf(stderr, "Missing tensor: %s\n", name.c_str());
            std::exit(1);
        }
        return reinterpret_cast<const T*>(it->second);
    }

    ~Q4BGpuBundle() {
        if (d_base) cudaFree(d_base);
    }
};

// ============================================================================
// Direct Zero-Copy UVA Pinned Host Loader for 128 FP8 PLE Shards (20.48 GB)
// Scans the 7 safetensors headers and preads all 128 shards in parallel straight
// into cudaHostAllocMapped memory!
// ============================================================================
struct PleHostTable {
    uint8_t* h_ptr = nullptr;
    uint8_t* d_ptr = nullptr;
    size_t total_bytes = 0;

    static constexpr size_t SHARD_ROWS = 1250028ULL;
    static constexpr size_t NUM_SHARDS = 128ULL;

    void load_from_safetensors_dir(const std::string& dir) {
        auto t0 = std::chrono::high_resolution_clock::now();
        total_bytes = NUM_SHARDS * SHARD_ROWS * PLE_HEAD_DIM; // 20,480,458,752 bytes
        CUDA_CHECK(cudaHostAlloc(&h_ptr, total_bytes, cudaHostAllocMapped));
        CUDA_CHECK(cudaHostGetDevicePointer(&d_ptr, h_ptr, 0));

        struct ShardLoc {
            int shard_idx;
            std::string file_path;
            uint64_t file_offset;
            uint64_t nbytes;
        };
        std::vector<ShardLoc> locs;

        // Scan all *.safetensors files in dir (works with 5-shard, 7-shard, 11-shard, or custom layouts)
        std::vector<std::string> sf_files;
#ifdef _WIN32
        for (const auto& entry : std::filesystem::directory_iterator(dir)) {
            if (!entry.is_regular_file()) continue;
            std::string name = entry.path().filename().string();
            if (name.size() > 12 && name.compare(name.size() - 12, 12, ".safetensors") == 0) {
                sf_files.push_back(entry.path().string());
            }
        }
#else
        if (DIR* dp = opendir(dir.c_str())) {
            while (struct dirent* de = readdir(dp)) {
                std::string name = de->d_name;
                if (name.size() > 12 && name.compare(name.size() - 12, 12, ".safetensors") == 0) {
                    sf_files.push_back(dir + "/" + name);
                }
            }
            closedir(dp);
        }
#endif
        std::sort(sf_files.begin(), sf_files.end());

        for (const std::string& fpath : sf_files) {
            uint64_t hlen = 0;
            std::string hdr;
#ifdef _WIN32
            FILE* fp = fopen(fpath.c_str(), "rb");
            if (!fp) continue;
            if (fread(&hlen, 8, 1, fp) != 1) { fclose(fp); continue; }
            hdr.resize(hlen);
            if (fread(&hdr[0], 1, hlen, fp) != hlen) { fclose(fp); continue; }
            fclose(fp);
#else
            int fd = open(fpath.c_str(), O_RDONLY);
            if (fd < 0) continue;
            if (pread(fd, &hlen, 8, 0) != 8) { close(fd); continue; }
            hdr.resize(hlen);
            if (pread(fd, &hdr[0], hlen, 8) != (ssize_t)hlen) { close(fd); continue; }
            close(fd);
#endif

            // Fast targeted substring scan for "ngram_embedding.shard_"
            const std::string needle = "ngram_embedding.shard_";
            size_t pos = 0;
            while ((pos = hdr.find(needle, pos)) != std::string::npos) {
                pos += needle.size();
                int sidx = atoi(hdr.c_str() + pos);
                size_t doff = hdr.find("\"data_offsets\":[", pos);
                if (doff == std::string::npos) break;
                doff += 16;
                uint64_t start_b = strtoull(hdr.c_str() + doff, nullptr, 10);
                size_t comma = hdr.find(',', doff);
                uint64_t end_b = strtoull(hdr.c_str() + comma + 1, nullptr, 10);
                locs.push_back({sidx, fpath, 8 + hlen + start_b, end_b - start_b});
            }
        }
        if (locs.size() != NUM_SHARDS) {
            fprintf(stderr, "Expected %zu PLE shards, found %zu\n", NUM_SHARDS, locs.size());
            std::exit(1);
        }

        // Parallel read across 16 threads directly into pinned mapped RAM!
#ifdef _WIN32
        std::atomic<size_t> next_i{0};
        std::vector<std::thread> pool;
        for (int t = 0; t < 16; ++t) {
            pool.emplace_back([&]() {
                while (true) {
                    size_t i = next_i.fetch_add(1);
                    if (i >= locs.size()) break;
                    const auto& loc = locs[i];
                    FILE* fp = fopen(loc.file_path.c_str(), "rb");
                    if (!fp) { perror("fopen shard"); std::exit(1); }
                    Q4F_FSEEK64(fp, (int64_t)loc.file_offset, SEEK_SET);
                    uint8_t* dst = h_ptr + (size_t)loc.shard_idx * SHARD_ROWS * PLE_HEAD_DIM;
                    size_t done = 0;
                    while (done < loc.nbytes) {
                        size_t chunk = std::min<size_t>(16ULL * 1024 * 1024, loc.nbytes - done);
                        size_t r = fread(dst + done, 1, chunk, fp);
                        if (r == 0) { perror("fread shard"); std::exit(1); }
                        done += r;
                    }
                    fclose(fp);
                }
            });
        }
        for (auto& th : pool) th.join();
#else
        #pragma omp parallel for num_threads(16) schedule(dynamic)
        for (size_t i = 0; i < locs.size(); ++i) {
            const auto& loc = locs[i];
            int fd = open(loc.file_path.c_str(), O_RDONLY);
            if (fd < 0) { perror("open shard"); std::exit(1); }
            uint8_t* dst = h_ptr + (size_t)loc.shard_idx * SHARD_ROWS * PLE_HEAD_DIM;
            size_t done = 0;
            while (done < loc.nbytes) {
                ssize_t r = pread(fd, dst + done, loc.nbytes - done, loc.file_offset + done);
                if (r <= 0) { perror("pread shard"); std::exit(1); }
                done += (size_t)r;
            }
            close(fd);
        }
#endif
        auto t1 = std::chrono::high_resolution_clock::now();
        double s = std::chrono::duration<double>(t1 - t0).count();
        printf("Loaded 128 FP8 PLE shards (%.2f GB) into zero-copy UVA pinned RAM in %.2fs (%.1f GB/s)\n",
               total_bytes / 1e9, s, (total_bytes / 1e9) / s);
        fflush(stdout);
    }

    ~PleHostTable() {
        if (h_ptr) cudaFreeHost(h_ptr);
    }
};

// ============================================================================
// Typed Weight Structs for Zero-Lookup Runtime Dispatch
// ============================================================================
struct HCWeights {
    const __nv_bfloat16* norm;
    const __nv_bfloat16* down;
    const __nv_bfloat16* up;
    const __nv_bfloat16* inj; // nullptr for final mixer
    // Wave 15 startup-quantized row-scaled MMA-interleaved FP8 copies:
    uint8_t* down_fp8 = nullptr; float* down_sc = nullptr;
    uint8_t* up_fp8   = nullptr; float* up_sc   = nullptr;
};

struct TargetLayerWeights {
    bool is_full_attn;
    HCWeights ahc, mhc;
    // GDN
    const uint8_t* gdn_qkvz_w; const uint8_t* gdn_qkvz_s;
    const __nv_bfloat16* gdn_ba_w;
    const __nv_bfloat16* gdn_conv;
    const float* gdn_neg_A;
    const float* gdn_dt_bias;
    const __nv_bfloat16* gdn_norm;
    const uint8_t* gdn_out_w; const uint8_t* gdn_out_s;
    // QSA
    const uint8_t* attn_qkv_w; const uint8_t* attn_qkv_s;
    const __nv_bfloat16* attn_q_norm;
    const __nv_bfloat16* attn_k_norm;
    const uint8_t* attn_o_w; const uint8_t* attn_o_s;
    const __nv_bfloat16* idx_qk = nullptr; // [640, 2048] Wave 22 QSA sparse indexer
    const __nv_bfloat16* idx_qn = nullptr; // [128]
    const __nv_bfloat16* idx_kn = nullptr; // [128]
    // MoE
    const __nv_bfloat16* router;
    const __nv_bfloat16* sh_gu;
    const __nv_bfloat16* sh_down;
    const __nv_bfloat16* sh_gate;
    // Wave 15 startup-quantized FP8 Shared Expert copies:
    uint8_t* sh_gu_fp8   = nullptr; float* sh_gu_sc   = nullptr;
    uint8_t* sh_down_fp8 = nullptr; float* sh_down_sc = nullptr;
    // Wave 18 startup-quantized Block-32 MXFP8 Shared Expert copies:
    uint8_t* sh_gu_mxfp8_w   = nullptr; uint8_t* sh_gu_mxfp8_s   = nullptr;
    uint8_t* sh_down_mxfp8_w = nullptr; uint8_t* sh_down_mxfp8_s = nullptr;
    // Wave 18 startup-quantized MXFP6 (e2m3) & NVFP4 (e2m1) GDN/QSA copies:
    uint8_t* qkv_fp6_lo4 = nullptr; uint8_t* qkv_fp6_hi2 = nullptr; uint8_t* qkv_fp6_sc = nullptr;
    uint8_t* out_fp6_lo4 = nullptr; uint8_t* out_fp6_hi2 = nullptr; uint8_t* out_fp6_sc = nullptr;
    uint8_t* qkv_fp4_w   = nullptr; uint8_t* qkv_fp4_s   = nullptr; float*   qkv_fp4_s2 = nullptr;
    uint8_t* out_fp4_w   = nullptr; uint8_t* out_fp4_s   = nullptr; float*   out_fp4_s2 = nullptr;
    const uint8_t* gu_w; const uint8_t* gu_s; const float* gu_s2;
    const uint8_t* dn_w; const uint8_t* dn_s; const float* dn_s2;
};

struct DFlashLayerWeights {
    const __nv_bfloat16 *in_norm, *post_norm, *q_norm, *k_norm;
    const __nv_bfloat16 *qkv_bf16, *o_bf16, *gu_bf16, *dn_bf16;
    const uint8_t *qkv_fp8_w, *o_fp8_w, *gu_fp8_w, *dn_fp8_w;
    const float   *qkv_fp8_s, *o_fp8_s, *gu_fp8_s, *dn_fp8_s;
    const __nv_bfloat16 *aconv_base, *aconv_proj, *mconv_base, *mconv_proj;
    // Wave 15 startup-quantized FP8 conv proj copies:
    uint8_t* aconv_proj_fp8 = nullptr; float* aconv_proj_sc = nullptr;
    uint8_t* mconv_proj_fp8 = nullptr; float* mconv_proj_sc = nullptr;
    // Wave 18 startup-quantized NVFP4 copies (100% lossless to target output!):
    uint8_t* gu_fp4_w  = nullptr; uint8_t* gu_fp4_s  = nullptr; float* gu_fp4_s2  = nullptr;
    uint8_t* dn_fp4_w  = nullptr; uint8_t* dn_fp4_s  = nullptr; float* dn_fp4_s2  = nullptr;
    uint8_t* qkv_fp4_w = nullptr; uint8_t* qkv_fp4_s = nullptr; float* qkv_fp4_s2 = nullptr;
    uint8_t* o_fp4_w   = nullptr; uint8_t* o_fp4_s   = nullptr; float* o_fp4_s2   = nullptr;
};

// ============================================================================
// Main Inference Engine
// ============================================================================
struct Qwen4Engine {
    static constexpr int MAX_B   = 8;
    static constexpr int LM_PARTS = 1024;
    int  max_seq             = 262144; // Default 256K context! (Use --max-seq 1048576 --kv int4 for 1M!)
    int  kv_mode             = -1;     // -1=auto (<=64K:BF16, <=256K:FP8, >256K:INT4), 0=BF16, 1=FP8, 2=INT4
    bool use_chunked_prefill = true;   // Fast C=256..512 chunked prefill (--no-chunked-prefill to A/B test!)
    int  pf_max_c            = PF_MAX_C;
    double last_prefill_tps  = 0.0;
    double last_ttft_s       = 0.0;

    Q4BGpuBundle target_bundle;
    Q4BGpuBundle dflash_bundle;
    PleHostTable ple_host;

    // Target pointers
    const __nv_bfloat16* embed_tokens = nullptr;
    const __nv_bfloat16* lm_head = nullptr;
    const uint8_t* lm_head_fp8_w = nullptr;
    const float*   lm_head_fp8_s = nullptr;
    // On-GPU quantized NVFP4 copy of lm_head for blazing-fast 100%-lossless DFlash2 drafting (287 MB VRAM!)
    uint8_t* d_lm_nvfp4_w = nullptr;
    uint8_t* d_lm_nvfp4_s = nullptr;
    float*   d_lm_nvfp4_s2 = nullptr;
    bool dflash_nvfp4_lm  = true;
    bool target_fp8_lm    = false; // optional --fp8-lmhead (exact BF16 by default!)
    bool target_nvfp4_lm  = false; // optional --nvfp4-lmhead (~170 us on RTX 5090!)
    bool target_jmeans_lm = false; // optional --jmeans-lmhead (100% EXACT BF16 via Cauchy-Schwarz!)
    bool jmeans_use_mxfp6 = true;  // Wave 15: native sm_120a MXFP6 e2m3 (~275 us exact BF16!), toggleable via --jmeans-fp8
    bool hc_use_fp8       = true;  // Wave 15: startup FP8 HC (0.00% HumanEval & GSM8K delta! Disable via --dense-bf16 or --hc-bf16)
    int  shared_mode      = 0;     // 0 = BF16 (0.00% delta), 1 = per-row FP8 (--shared-fp8), 2 = Block-32 MXFP8 (--shared-mxfp8)
    int  attn_mode        = 0;     // 0 = MXFP8 (checkpoint), 1 = MXFP6 e2m3 (--attn-mxfp6), 2 = NVFP4 e2m1 (--attn-nvfp4)
    bool moe_w4a4         = false; // Wave 18: native Blackwell W4A4 mma_m16n8k64_nvfp4 MoE (--moe-w4a4)
    bool hc_16split       = true;  // Wave 18: 16-split 1-wave HC W_down (144 CTAs vs 288)
    bool hc_up_nosplit    = true;  // Wave 18: 128-CTA zero-split HC W_up when quant_x_out==false
    bool w21_hc_nofence   = true;  // Wave 21: Zero-fence 8-split HC W_down + PDL-prefetched zero-split W_up!
    bool w21_fused_nvfp4  = true;  // Wave 21: Zero-SMEM inline NVFP4 in HC / GDN norm / QSA reduce (kills 80+ launches!)
    bool w21_router_nofence = true;// Wave 21: Zero-fence 8-split Router + L2-reduce Top-K (kills 40 router fences!)
    bool w21_340cta       = true;  // Wave 21: Exact 340-CTA (2.00-wave!) gdn.qkvz NVFP4
    bool w21_1stream      = false; // Wave 21: Test single-stream PDL (eliminates 70 ev_fork/ev_join graph barriers!)
    bool w21_qsa_fp8tc    = true;  // Wave 21B: Native FP8/INT4 TC 170-split FlashDecoding + Head-Major KV!
    bool w21_pf_v2        = true;  // Wave 21C: 64-row MoE + Schur GDN WY + Parallel-Softmax QSA v2 Prefill!
    bool qsa_sparse       = true;  // Wave 22: Native Qwen4 Top-2048 QSA Sparse Attention (--no-qsa-sparse disables!)
    float jmeans_attn_margin = 1e9f; // Wave 21B: Optional Lazy-V decode margin (enable via --jmeans-margin 16.64!)
    float pf_lazy_margin  = 16.6355f; // Wave 21C: Exact Sink-Seeded Lazy-V prefill margin (<1 FP32 ULP; --no-pf-lazy disables!)
    int  df_vocab_limit   = 32768; // 100%-lossless DFlash2 shortlist + 512 dynamic prompt tokens!
    bool use_pdl          = true;  // Blackwell sm_120a Hardware Programmatic Dependent Launch!
    bool use_l2_pin       = false; // Opt-in --l2pin (off by default: keeps full 96 MiB L2 for GEMMs/MoE!)
    bool quiet_mode       = false;
    std::unordered_set<int64_t> stop_ids = {PLE_EOS_TOKEN_ID};
    void* d_w15_fp8_slab  = nullptr; // single contiguous VRAM slab for Wave 15 startup FP8 dense weights!
    void* d_df_nvfp4_slab = nullptr; // single contiguous VRAM slab for Wave 18 startup NVFP4 DFlash2 weights!
    void* d_sh_mxfp8_slab = nullptr; // optional Block-32 MXFP8 Shared Expert slab (124 MB)
    void* d_attn_slab     = nullptr; // optional MXFP6 (1.0 GB) or NVFP4 (724 MB) GDN/QSA slab!
    uint8_t* d_x_nvfp4_w  = nullptr; // [MAX_B, 2048] dedicated target NVFP4 activation scratch
    uint8_t* d_x_nvfp4_s  = nullptr; // [MAX_B, 256]
    float*   d_x_nvfp4_s2 = nullptr; // [MAX_B]
    bool dflash_nvfp4_mlp  = true;   // Wave 18: NVFP4 DFlash2 MLP (gu + dn) -> -51 us lossless!
    bool dflash_nvfp4_attn = false;  // Wave 18: optional NVFP4 DFlash2 Attn (qkv + o) via --df-nvfp4-attn
    // Wave 15: Native Blackwell MXFP6 (e2m3) lm_head + Cauchy-Schwarz bounds (397.3 MB VRAM!)
    uint8_t* d_lm_fp6_lo4 = nullptr;
    uint8_t* d_lm_fp6_hi2 = nullptr;
    uint8_t* d_lm_fp6_sc  = nullptr;
    float*   d_lm_fp6_eps = nullptr;
    float2*  d_lm_fp6_bounds = nullptr;
    int*     d_jm_tau_ord = nullptr;
    HCWeights hc_mixer;
    TargetLayerWeights layers[NUM_LAYERS];

    // PLE pointers
    const __nv_bfloat16 *ple_key_proj, *ple_val_proj, *ple_norm_k, *ple_norm_q, *ple_norm_c, *ple_conv1d;
    const int64_t *ple_mult, *ple_offs, *ple_vsizes;
    float ple_wscale = 0.005126953125f;

    // DFlash2 pointers
    const __nv_bfloat16 *df_fc_bf16, *df_hidden_norm, *df_norm;
    const uint8_t *df_fc_fp8_w;
    const float   *df_fc_fp8_s;
    const __nv_bfloat16 *df_sel_hproj, *df_sel_pred_cb, *df_sel_succ_cb;
    uint8_t* df_sel_hproj_fp8 = nullptr;
    float*   df_sel_hproj_sc  = nullptr;
    DFlashLayerWeights df_layers[DFLASH_NUM_LAYERS];
    bool dflash_use_fp8 = true;

    // Persistent states
    int64_t* d_ple_prev_ctx = nullptr;         // [2]
    __nv_bfloat16* d_ple_conv_state = nullptr; // [9, 8192]

    // 30 GDN layers (mapped by gdn_idx = l - l/4)
    __nv_bfloat16* d_gdn_conv_state[30];       // [3, 8192]
    float*         d_gdn_state_slab = nullptr; // Contiguous 60.0 MiB slab (pinned in RTX 5090 96 MiB L2!)
    float*         d_gdn_state[30];            // [32, 128, 128] FP32 slices into d_gdn_state_slab
    __nv_bfloat16* d_gdn_qkvz_saved[30];       // [MAX_B, 12288] saved post-conv for fast rollback!
    __nv_bfloat16* d_gdn_preconv_saved[30];    // [MAX_B, 8192] saved pre-conv for exact conv_state rollback!
    __nv_bfloat16* d_gdn_ba_saved[30];         // [MAX_B, 64]
    __nv_bfloat16** d_gdn_conv_state_ptrs = nullptr;
    __nv_bfloat16** d_gdn_preconv_saved_ptrs = nullptr;

    // 10 QSA layers (Wave 19: Multi-precision BF16/FP8/INT4 KV up to 256K-1M!)
    void*          d_k_data[10] = {nullptr};
    void*          d_k_sc[10]   = {nullptr};
    void*          d_v_data[10] = {nullptr};
    void*          d_v_sc[10]   = {nullptr};
    float*         d_qsa_split_o  = nullptr;   // [MAX_B, 16, QSA_SPLIT_KV, 256] (31.9 MiB)
    float2*        d_qsa_split_ml = nullptr;   // [MAX_B, 16, QSA_SPLIT_KV]      (255 KiB)
    float*         d_qsa_seed_m   = nullptr;   // [MAX_B, 16] jmeans-Attn Sink+Recent seed lower bounds (512 B!)

    // Wave 22: Native Qwen4 QSA Top-2048 Sparse Indexer KV Cache & Decode Scratch (85 MiB @ 256K, 338 MiB @ 1M!)
    int            max_groups          = 0;
    uint8_t*       d_idx_k_fp8[10]     = {nullptr}; // [max_groups, 128] FP8 E4M3 compressed K blocks
    float*         d_idx_k_sc[10]      = {nullptr}; // [max_groups]
    __nv_bfloat16* d_idx_tail[10]      = {nullptr}; // [3, 128] uncommitted raw K tail
    __nv_bfloat16* d_idx_k_raw_saved[10] = {nullptr}; // [MAX_B, 128] saved raw K for DFlash2 rollback!
    __nv_bfloat16* d_idx_qk_out        = nullptr;   // [MAX_B, 640]
    uint8_t*       d_idx_q_fp8         = nullptr;   // [MAX_B, 4, 128]
    float*         d_idx_q_sc          = nullptr;   // [MAX_B, 4]
    float*         d_idx_scores        = nullptr;   // [MAX_B, max_groups]
    int*           d_idx_hist          = nullptr;   // [MAX_B, QSA_IDX_BINS]
    int*           d_idx_tie_g         = nullptr;   // [MAX_B, QSA_IDX_TIE_CAP]
    float*         d_idx_tie_v         = nullptr;   // [MAX_B, QSA_IDX_TIE_CAP]
    int*           d_idx_meta          = nullptr;   // [MAX_B, 4]
    int*           d_idx_topk_g        = nullptr;   // [MAX_B, QSA_GROUP_BUDGET]

    // Wave 19: Chunked Prefill scratch buffers (C <= pf_max_c: 512 up to 512K, 256 at 1M!)
    int64_t*       d_pf_tok          = nullptr;
    __nv_bfloat16* d_pf_hyper        = nullptr;
    __nv_bfloat16* d_pf_hyper_norm   = nullptr;
    uint8_t*       d_pf_hyper_mxfp8_w = nullptr;
    uint8_t*       d_pf_hyper_mxfp8_s = nullptr;
    __nv_bfloat16* d_pf_hc_down      = nullptr;
    uint8_t*       d_pf_hc_down_fp8  = nullptr;
    uint8_t*       d_pf_hc_down_sc   = nullptr;
    __nv_bfloat16* d_pf_hc_up        = nullptr;
    float*         d_pf_hc_inj_w     = nullptr;
    __nv_bfloat16* d_pf_x_in         = nullptr;
    __half*        d_pf_x_f16        = nullptr;
    uint8_t*       d_pf_x_mxfp8_w    = nullptr;
    uint8_t*       d_pf_x_mxfp8_s    = nullptr;
    uint8_t*       d_pf_x_nvfp4_w    = nullptr;
    uint8_t*       d_pf_x_nvfp4_s    = nullptr;
    float*         d_pf_x_nvfp4_s2   = nullptr;
    __nv_bfloat16* d_pf_block_out    = nullptr;
    __nv_bfloat16* d_pf_qkvz         = nullptr;
    __nv_bfloat16* d_pf_ba           = nullptr;
    __nv_bfloat16* d_pf_core_out     = nullptr;
    __nv_bfloat16* d_pf_q_rot        = nullptr;
    __nv_bfloat16* d_pf_attn_gate    = nullptr;
    __nv_bfloat16* d_pf_router       = nullptr;
    int*           d_pf_tok_eids     = nullptr;
    float*         d_pf_tok_ws       = nullptr;
    PrefillMoeWorklist* d_pf_wl      = nullptr;
    __half*        d_pf_moe_inter    = nullptr;
    float*         d_pf_moe_part8    = nullptr;
    __nv_bfloat16* d_pf_sh_gu        = nullptr;
    __nv_bfloat16* d_pf_sh_inter     = nullptr;
    uint8_t*       d_pf_sh_inter_fp8 = nullptr;
    uint8_t*       d_pf_sh_inter_sc  = nullptr;
    float*         d_pf_sh_gate_sig  = nullptr;
    __nv_bfloat16* d_pf_sh_out       = nullptr;
    __nv_bfloat16* d_pf_aux_hidden   = nullptr;

    // DFlash2 5-layer sliding-window KV cache
    __nv_bfloat16* d_df_k_cache[DFLASH_NUM_LAYERS]; // [2048, 2, 128]
    __nv_bfloat16* d_df_v_cache[DFLASH_NUM_LAYERS]; // [2048, 2, 128]

    // Scratch buffers (reused across all layers -> tiny footprint!)
    int*           d_pos = nullptr;            // [1] device-side start_pos / ctx_len for static CUDA Graphs!
    int*           d_pos_commit = nullptr;     // [1] previous start_pos for overlapped commit+draft+verify!
    int*           d_df_extra_ids = nullptr;   // [512] dynamic prompt token IDs >= df_vocab_limit!
    int*           d_df_num_extra = nullptr;   // [1] count of dynamic extra token IDs
    int*           h_pos_pin = nullptr;        // pinned host mirror
    int64_t*       h_tok_pin = nullptr;        // [16] pinned host staging for async H2D/D2H
    int64_t*       h_pred_pin = nullptr;       // [16] pinned host staging for D2H verify results
    int64_t*       d_tok_in = nullptr;         // [MAX_B]
    int64_t*       d_tok_out = nullptr;        // [MAX_B]
    // Exact Qwen4 top-k / top-p / temp sampling buffers (allocated only when enable_sampling==true)
    bool           enable_sampling = false;
    q4_sample::SampleConfig sample_cfg;
    float*         d_sample_logits = nullptr;  // [MAX_B, VOCAB_SIZE]
    float*         d_topk_part_v   = nullptr;  // [MAX_B, 64 * 64]
    int*           d_topk_part_i   = nullptr;  // [MAX_B, 64 * 64]
    float*         d_topk_v        = nullptr;  // [MAX_B, 64]
    int*           d_topk_i        = nullptr;  // [MAX_B, 64]
    float*         h_topk_v_pin    = nullptr;  // [MAX_B, 64]
    int*           h_topk_i_pin    = nullptr;  // [MAX_B, 64]

    // Pre-captured static CUDA Graphs (ZERO CPU launch overhead!)
    cudaGraphExec_t graph_b1 = nullptr;
    cudaGraphExec_t graph_b8_verify = nullptr;
    cudaGraphExec_t graph_df_draft = nullptr;
    cudaGraphExec_t graph_draft_verify = nullptr;
    cudaGraphExec_t graph_commit_only[9] = {nullptr};
    cudaGraphExec_t graph_commit_rb[9] = {nullptr};
    cudaGraphExec_t graph_commit_draft_verify[9] = {nullptr};
    // Wave 22b: Zero-overhead short-context graphs (total_len <= 2051 -> literal 0.000 ms indexer cost!)
    cudaGraphExec_t graph_b1_short = nullptr;
    cudaGraphExec_t graph_b8_verify_short = nullptr;
    cudaGraphExec_t graph_draft_verify_short = nullptr;
    cudaGraphExec_t graph_commit_rb_short[9] = {nullptr};
    cudaGraphExec_t graph_commit_draft_verify_short[9] = {nullptr};
    __nv_bfloat16* d_hyper = nullptr;          // [MAX_B, 8192]
    __nv_bfloat16* d_hyper_norm = nullptr;     // [MAX_B, 8192]
    __nv_bfloat16* d_hc_down = nullptr;        // [MAX_B, 256]
    __nv_bfloat16* d_hc_up = nullptr;          // [MAX_B, 8192]
    __nv_bfloat16* d_hc_inj_raw = nullptr;     // [MAX_B, 4]
    float*         d_hc_down_f32[2] = {nullptr, nullptr}; // ping-pong [MAX_B, 256]
    float*         d_hc_inj_f32[2]  = {nullptr, nullptr}; // ping-pong [MAX_B, 4]
    float*         d_hc_inj_w = nullptr;       // [MAX_B, 4]
    __nv_bfloat16* d_x_in = nullptr;           // [MAX_B, 2048]
    __half*        d_x_f16 = nullptr;          // [MAX_B, 2048] pre-converted FP16 for FP16-TC MoE!
    __nv_bfloat16* d_block_out = nullptr;      // [MAX_B, 2048]

    // PLE scratch
    __nv_bfloat16* d_ple_emb = nullptr;        // [MAX_B, 2048]
    __nv_bfloat16* d_ple_k = nullptr;          // [MAX_B, 8192]
    __nv_bfloat16* d_ple_kn = nullptr;         // [MAX_B, 8192]
    __nv_bfloat16* d_ple_qn = nullptr;         // [MAX_B, 8192]
    __nv_bfloat16* d_ple_v = nullptr;          // [MAX_B, 2048]
    __nv_bfloat16* d_ple_gv = nullptr;         // [MAX_B, 8192]
    __nv_bfloat16* d_ple_gvn = nullptr;        // [MAX_B, 8192]

    // Attention / GDN scratch
    __nv_bfloat16* d_qkvz = nullptr;           // [MAX_B, 12288]
    __nv_bfloat16* d_ba = nullptr;             // [MAX_B, 64]
    __nv_bfloat16* d_core_out = nullptr;       // [MAX_B, 4096]
    __nv_bfloat16* d_q_rot = nullptr;          // [MAX_B, 4096]
    __nv_bfloat16* d_attn_gate = nullptr;      // [MAX_B, 4096]

    // MoE scratch
    __nv_bfloat16* d_router_logits = nullptr;  // [MAX_B, 256]
    float*         d_router_f32 = nullptr;     // [MAX_B, 256] self-zeroing Split-K accum
    MoeWorklist*   d_wl = nullptr;
    __nv_bfloat16* d_moe_inter = nullptr;      // [MAX_ACT_SLOTS * MAX_TOKS_PER_EXPERT, 512]
    float*         d_moe_out_f32 = nullptr;    // [MAX_B, 2048] self-zeroing MoE accum
    __nv_bfloat16* d_sh_inter = nullptr;       // [MAX_B, 512]
    __nv_bfloat16* d_sh_out_bf16 = nullptr;    // [MAX_B, 2048] concurrent Shared Expert output!
    __nv_bfloat16* d_sh_gate_val = nullptr;    // [MAX_B]
    float*         d_sh_gu_f32[2]   = {nullptr, nullptr}; // ping-pong [MAX_B, 1024]
    float*         d_sh_gate_f32[2] = {nullptr, nullptr}; // ping-pong [MAX_B]
    float*         d_sh_gate_sig = nullptr;    // [MAX_B] sigmoid(sh_gate)
    float*         d_splitk_f32 = nullptr;     // [MAX_B, 2560] self-zeroing Split-K scratch for MXFP8/FP8/BF16!
    uint8_t*       d_x_mxfp8_w = nullptr;      // [MAX_B, 10240] pre-quantized MXFP8 activation!
    uint8_t*       d_x_mxfp8_s = nullptr;      // [MAX_B, 320] pre-quantized MXFP8 UE8M0 scales!
    uint8_t*       d_hyper_mxfp8_w = nullptr;  // Wave 15: [MAX_B, 8192] inline MXFP8 normed hyper state!
    uint8_t*       d_hyper_mxfp8_s = nullptr;  // Wave 15: [MAX_B, 256]
    uint8_t*       d_hc_down_fp8   = nullptr;  // [MAX_B, 256] (2 KB pre-reduced HC down!)
    uint8_t*       d_hc_down_sc    = nullptr;  // [MAX_B, 8]
    uint8_t*       d_sh_x_mxfp8_w  = nullptr;  // [MAX_B, 2048] (16 KB pre-quantized Shared X!)
    uint8_t*       d_sh_x_mxfp8_s  = nullptr;  // [MAX_B, 64]
    uint8_t*       d_sh_inter_fp8  = nullptr;  // [MAX_B, 512] (4 KB pre-reduced Shared inter!)
    uint8_t*       d_sh_inter_sc   = nullptr;  // [MAX_B, 16]
    // Wave 15 ZERO-ATOMIC L2-resident deterministic partial buffers:
    float*         d_hc_down_part32 = nullptr; // [MAX_B, 256, 32] (256 KB)
    float*         d_hc_inj_part32  = nullptr; // [MAX_B, 4, 32]   (4 KB)
    float*         d_qkvz_part      = nullptr; // [MAX_B, 9216, 4] (1.18 MB: shared by GDN 12288x2 & QSA 9216x4)
    float*         d_ba_part16      = nullptr; // [MAX_B, 64, 16]  (32 KB)
    float*         d_out_part8      = nullptr; // [MAX_B, 2048, 8] (512 KB)
    float*         d_router_part16  = nullptr; // [MAX_B, 256, 16] (128 KB)
    float*         d_moe_part8      = nullptr; // [MAX_B, 8, 2048] (512 KB)
    float*         d_sh_gu_part4    = nullptr; // [MAX_B, 8, 1024] (256 KB)
    float*         d_sh_gate_part4  = nullptr; // [MAX_B, 8]       (256 B)
    float*         d_hc_up_part2    = nullptr; // [MAX_B, 2, 8192] coalesced 2-split HC W_up L2 scratch
    int*           d_done_hc        = nullptr; // [9] self-zeroing Last-Block counters!
    int*           d_done_hc_up     = nullptr; // [64] self-zeroing Last-Block counters!
    int*           d_done_ba        = nullptr; // [4] self-zeroing Last-Block counters!
    int*           d_done_router    = nullptr; // [16] self-zeroing Last-Block counters!
    int*           d_done_sh        = nullptr; // [17] self-zeroing Last-Block counters!
    float*         d_df_part        = nullptr; // [MAX_B, 12288, 2] (768 KB: reused across all DFlash2 split-K ops!)
    uint8_t*       d_df_x_nvfp4_w = nullptr;   // [7, 1024] pre-quantized interleaved NVFP4 DFlash X!
    uint8_t*       d_df_x_nvfp4_s = nullptr;   // [7, 128]
    float*         d_df_x_nvfp4_s2 = nullptr;  // [7]

    // LM-Head scratch
    float*         d_lm_part_v = nullptr;      // [MAX_B, LM_PARTS]
    int*           d_lm_part_i = nullptr;      // [MAX_B, LM_PARTS]
    // Wave 13: jmeans Exact BF16 Cauchy-Schwarz LM-Head buffers
    float*         d_lm_w_norm     = nullptr;  // [VOCAB_SIZE] ||w_j||_2
    float*         d_lm_fp8_eps    = nullptr;  // [VOCAB_SIZE] ||w_j - w_hat_j||_2
    __half*        d_lm_scores_f16 = nullptr;  // [MAX_B, VOCAB_SIZE] (3.97 MB L2-resident!)
    float*         d_jm_x_hat_norm = nullptr;  // [MAX_B]
    float*         d_jm_x_err_norm = nullptr;  // [MAX_B]
    float*         d_jm_tau        = nullptr;  // [MAX_B]
    int64_t*       d_jm_seed_id    = nullptr;  // [MAX_B]
    int*           d_jm_surv_ids   = nullptr;  // [MAX_B, JM_MAX_SURV]
    float*         d_jm_surv_ub    = nullptr;  // [MAX_B, JM_MAX_SURV] upper bounds for Stage 2 re-prune!
    int*           d_jm_surv_cnt   = nullptr;  // [MAX_B]

    // Aux hidden states captured at target layers {19,23,27,31,35} for DFlash2: [MAX_B, 5 * 2048]
    __nv_bfloat16* d_aux_hidden = nullptr;     // [MAX_B, 10240]
    __nv_bfloat16* d_df_ctx_h = nullptr;       // [MAX_B, 2048]
    __nv_bfloat16* d_df_ctx_kv = nullptr;      // [MAX_B, 512]
    __nv_bfloat16* d_df_h = nullptr;           // [8, 2048]
    __nv_bfloat16* d_df_res = nullptr;         // [8, 2048]
    __nv_bfloat16* d_df_tmp = nullptr;         // [8, 2048]
    __nv_bfloat16* d_df_conv_c = nullptr;      // [8, 512]
    __nv_bfloat16* d_df_qkv = nullptr;         // [8, 2560]
    __nv_bfloat16* d_df_q = nullptr;           // [8, 2048]
    __nv_bfloat16* d_df_kblk = nullptr;        // [8, 256]
    __nv_bfloat16* d_df_vblk = nullptr;        // [8, 256]
    __nv_bfloat16* d_df_gu = nullptr;          // [8, 12288]
    __nv_bfloat16* d_df_act = nullptr;         // [8, 6144]
    float*         d_df_part_v = nullptr;      // [7, DF_TOPK_BLOCKS, 16]
    int*           d_df_part_i = nullptr;      // [7, DF_TOPK_BLOCKS, 16]
    float*         d_df_cand_v = nullptr;      // [7, 16]
    int64_t*       d_df_cand_i = nullptr;      // [7, 16]
    __nv_bfloat16* d_df_hproj = nullptr;       // [7, 256]
    int64_t*       d_df_block_ids = nullptr;   // [8] (proposed draft block)
    int64_t*       d_df_mask_ids = nullptr;    // [8] = [anchor, MASK, ..., MASK]
    float*         d_df_split_o  = nullptr;    // [8, 16, DF_SPLIT_KV, 128] Wave 20 TC Split-KV
    float2*        d_df_split_ml = nullptr;    // [8, 16, DF_SPLIT_KV]

    cudaStream_t stream = nullptr;
    cudaStream_t stream_aux = nullptr;
    cudaEvent_t  ev_fork = nullptr;
    cudaEvent_t  ev_join = nullptr;
    cudaEvent_t  ev_rb_fork = nullptr;
    cudaEvent_t  ev_rb_join = nullptr;

    void setup_l2_pinning() {
        if (!use_l2_pin || !d_gdn_state_slab) return;
        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
        size_t slab_bytes = (size_t)30 * 32 * 128 * 128 * sizeof(float); // 60.0 MiB
        size_t max_persist = (size_t)prop.persistingL2CacheMaxSize;
        if (max_persist == 0) return;
        size_t pin_bytes = std::min(slab_bytes, max_persist);
        CUDA_CHECK(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, pin_bytes));
        cudaStreamAttrValue attr = {};
        attr.accessPolicyWindow.base_ptr  = d_gdn_state_slab;
        attr.accessPolicyWindow.num_bytes = std::min(slab_bytes, (size_t)prop.accessPolicyMaxWindowSize);
        attr.accessPolicyWindow.hitRatio  = std::min(1.0f, (float)pin_bytes / (float)attr.accessPolicyWindow.num_bytes);
        attr.accessPolicyWindow.hitProp   = cudaAccessPropertyPersisting;
        attr.accessPolicyWindow.missProp  = cudaAccessPropertyNormal;
        CUDA_CHECK(cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr));
        CUDA_CHECK(cudaStreamSetAttribute(stream_aux, cudaStreamAttributeAccessPolicyWindow, &attr));
        printf("L2 Cache Pinning: pinned %.1f / %.1f MiB GDN SSM state in %.1f MiB L2 (hitRatio=%.2f)\n",
               pin_bytes / (1024.0 * 1024.0), slab_bytes / (1024.0 * 1024.0),
               prop.l2CacheSize / (1024.0 * 1024.0), attr.accessPolicyWindow.hitRatio);
    }

    void init(const std::string& target_q4b, const std::string& dflash_q4b, const std::string& raw_dir) {
        CUDA_CHECK(cudaStreamCreate(&stream));
        CUDA_CHECK(cudaStreamCreate(&stream_aux));
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_fork, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_join, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_rb_fork, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_rb_join, cudaEventDisableTiming));
        target_bundle.load(target_q4b);
        dflash_bundle.load(dflash_q4b);
        ple_host.load_from_safetensors_dir(raw_dir);

        // Bind target weights
        embed_tokens  = target_bundle.get<__nv_bfloat16>("embed_tokens");
        lm_head       = target_bundle.get<__nv_bfloat16>("lm_head");
        lm_head_fp8_w = target_bundle.get<uint8_t>("lm_head_fp8.w");
        lm_head_fp8_s = target_bundle.get<float>("lm_head_fp8.s");
        hc_mixer = {
            target_bundle.get<__nv_bfloat16>("hc_mixer.norm"),
            target_bundle.get<__nv_bfloat16>("hc_mixer.down"),
            target_bundle.get<__nv_bfloat16>("hc_mixer.up"),
            nullptr
        };
        ple_key_proj = target_bundle.get<__nv_bfloat16>("ple.key_proj");
        ple_val_proj = target_bundle.get<__nv_bfloat16>("ple.value_proj");
        ple_norm_k   = target_bundle.get<__nv_bfloat16>("ple.norm_key");
        ple_norm_q   = target_bundle.get<__nv_bfloat16>("ple.norm_query");
        ple_norm_c   = target_bundle.get<__nv_bfloat16>("ple.norm_conv");
        ple_conv1d   = target_bundle.get<__nv_bfloat16>("ple.conv1d");
        ple_mult     = target_bundle.get<int64_t>("ple.multipliers");
        ple_offs     = target_bundle.get<int64_t>("ple.offsets");
        ple_vsizes   = target_bundle.get<int64_t>("ple.vocab_sizes");
        CUDA_CHECK(cudaMemcpy(&ple_wscale, target_bundle.get<float>("ple.weight_scale"),
                              sizeof(float), cudaMemcpyDeviceToHost));

        for (int l = 0; l < NUM_LAYERS; ++l) {
            auto& lw = layers[l];
            std::string lp = "L" + std::to_string(l) + ".";
            lw.is_full_attn = is_full_attn_layer(l);
            lw.ahc = {
                target_bundle.get<__nv_bfloat16>(lp + "ahc.norm"),
                target_bundle.get<__nv_bfloat16>(lp + "ahc.down"),
                target_bundle.get<__nv_bfloat16>(lp + "ahc.up"),
                target_bundle.get<__nv_bfloat16>(lp + "ahc.inj")
            };
            lw.mhc = {
                target_bundle.get<__nv_bfloat16>(lp + "mhc.norm"),
                target_bundle.get<__nv_bfloat16>(lp + "mhc.down"),
                target_bundle.get<__nv_bfloat16>(lp + "mhc.up"),
                target_bundle.get<__nv_bfloat16>(lp + "mhc.inj")
            };
            if (!lw.is_full_attn) {
                lw.gdn_qkvz_w  = target_bundle.get<uint8_t>(lp + "gdn.qkvz.w");
                lw.gdn_qkvz_s  = target_bundle.get<uint8_t>(lp + "gdn.qkvz.s");
                lw.gdn_ba_w    = target_bundle.get<__nv_bfloat16>(lp + "gdn.ba.w");
                lw.gdn_conv    = target_bundle.get<__nv_bfloat16>(lp + "gdn.conv");
                lw.gdn_neg_A   = target_bundle.get<float>(lp + "gdn.neg_A");
                lw.gdn_dt_bias = target_bundle.get<float>(lp + "gdn.dt_bias");
                lw.gdn_norm    = target_bundle.get<__nv_bfloat16>(lp + "gdn.norm");
                lw.gdn_out_w   = target_bundle.get<uint8_t>(lp + "gdn.out.w");
                lw.gdn_out_s   = target_bundle.get<uint8_t>(lp + "gdn.out.s");
            } else {
                lw.attn_qkv_w  = target_bundle.get<uint8_t>(lp + "attn.qkv.w");
                lw.attn_qkv_s  = target_bundle.get<uint8_t>(lp + "attn.qkv.s");
                lw.attn_q_norm = target_bundle.get<__nv_bfloat16>(lp + "attn.q_norm");
                lw.attn_k_norm = target_bundle.get<__nv_bfloat16>(lp + "attn.k_norm");
                lw.attn_o_w    = target_bundle.get<uint8_t>(lp + "attn.o.w");
                lw.attn_o_s    = target_bundle.get<uint8_t>(lp + "attn.o.s");
                lw.idx_qk      = target_bundle.get<__nv_bfloat16>(lp + "attn.idx_qk");
                lw.idx_qn      = target_bundle.get<__nv_bfloat16>(lp + "attn.idx_qn");
                lw.idx_kn      = target_bundle.get<__nv_bfloat16>(lp + "attn.idx_kn");
            }
            lw.router  = target_bundle.get<__nv_bfloat16>(lp + "moe.router");
            lw.sh_gu   = target_bundle.get<__nv_bfloat16>(lp + "moe.sh_gu");
            lw.sh_down = target_bundle.get<__nv_bfloat16>(lp + "moe.sh_down");
            lw.sh_gate = target_bundle.get<__nv_bfloat16>(lp + "moe.sh_gate");
            lw.gu_w    = target_bundle.get<uint8_t>(lp + "moe.gu_w");
            lw.gu_s    = target_bundle.get<uint8_t>(lp + "moe.gu_s");
            lw.gu_s2   = target_bundle.get<float>(lp + "moe.gu_s2");
            lw.dn_w    = target_bundle.get<uint8_t>(lp + "moe.dn_w");
            lw.dn_s    = target_bundle.get<uint8_t>(lp + "moe.dn_s");
            lw.dn_s2   = target_bundle.get<float>(lp + "moe.dn_s2");
        }

        // Bind DFlash2 weights
        df_fc_bf16     = dflash_bundle.get<__nv_bfloat16>("fc.bf16");
        df_fc_fp8_w    = dflash_bundle.get<uint8_t>("fc.fp8_w");
        df_fc_fp8_s    = dflash_bundle.get<float>("fc.fp8_s");
        df_hidden_norm = dflash_bundle.get<__nv_bfloat16>("hidden_norm");
        df_norm        = dflash_bundle.get<__nv_bfloat16>("norm");
        df_sel_hproj   = dflash_bundle.get<__nv_bfloat16>("sel.hproj");
        df_sel_pred_cb = dflash_bundle.get<__nv_bfloat16>("sel.pred_cb");
        df_sel_succ_cb = dflash_bundle.get<__nv_bfloat16>("sel.succ_cb");
        for (int l = 0; l < DFLASH_NUM_LAYERS; ++l) {
            auto& dl = df_layers[l];
            std::string dp = "D" + std::to_string(l) + ".";
            dl.in_norm    = dflash_bundle.get<__nv_bfloat16>(dp + "in_norm");
            dl.post_norm  = dflash_bundle.get<__nv_bfloat16>(dp + "post_norm");
            dl.q_norm     = dflash_bundle.get<__nv_bfloat16>(dp + "q_norm");
            dl.k_norm     = dflash_bundle.get<__nv_bfloat16>(dp + "k_norm");
            dl.qkv_bf16   = dflash_bundle.get<__nv_bfloat16>(dp + "qkv.bf16");
            dl.o_bf16     = dflash_bundle.get<__nv_bfloat16>(dp + "o.bf16");
            dl.gu_bf16    = dflash_bundle.get<__nv_bfloat16>(dp + "gu.bf16");
            dl.dn_bf16    = dflash_bundle.get<__nv_bfloat16>(dp + "dn.bf16");
            dl.qkv_fp8_w  = dflash_bundle.get<uint8_t>(dp + "qkv.fp8_w");
            dl.qkv_fp8_s  = dflash_bundle.get<float>(dp + "qkv.fp8_s");
            dl.o_fp8_w    = dflash_bundle.get<uint8_t>(dp + "o.fp8_w");
            dl.o_fp8_s    = dflash_bundle.get<float>(dp + "o.fp8_s");
            dl.gu_fp8_w   = dflash_bundle.get<uint8_t>(dp + "gu.fp8_w");
            dl.gu_fp8_s   = dflash_bundle.get<float>(dp + "gu.fp8_s");
            dl.dn_fp8_w   = dflash_bundle.get<uint8_t>(dp + "dn.fp8_w");
            dl.dn_fp8_s   = dflash_bundle.get<float>(dp + "dn.fp8_s");
            dl.aconv_base = dflash_bundle.get<__nv_bfloat16>(dp + "aconv.base");
            dl.aconv_proj = dflash_bundle.get<__nv_bfloat16>(dp + "aconv.proj");
            dl.mconv_base = dflash_bundle.get<__nv_bfloat16>(dp + "mconv.base");
            dl.mconv_proj = dflash_bundle.get<__nv_bfloat16>(dp + "mconv.proj");
        }

        if (kv_mode < 0) {
            kv_mode = (max_seq <= 65536) ? 0 : ((max_seq <= 524544) ? 1 : 2);
        }
        max_groups = (max_seq + QSA_COMPRESS_RATIO - 1) / QSA_COMPRESS_RATIO;
        pf_max_c = (max_seq >= 524288) ? (target_jmeans_lm ? 1024 : 2048) : PF_MAX_C;

        alloc_state_and_scratch();
        setup_l2_pinning();
        // Enable 100% SMEM carveout (99 KB/SM) on zero-spill v3 Split-KV so 2x 512-thr CTAs fit per SM (32 warps/SM!)
        cudaFuncSetAttribute(k_qsa_splitkv_stage1_fp8tc_v3<1, 8>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(k_qsa_splitkv_stage1_fp8tc_v3<2, 8>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(k_qsa_splitkv_stage1_fp8tc_v3<1, 1>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(k_qsa_splitkv_stage1_fp8tc_v3<2, 1>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(k_qsa_sparse_splitkv_fp8tc<1>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(k_qsa_sparse_splitkv_fp8tc<2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(k_pf_qsa_attn_fp8tc_sparse<1>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(k_pf_qsa_attn_fp8tc_sparse<2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(k_pf_qsa_idx_score_q32, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        // Quantize DFlash2's draft lm_head copy BF16 -> MMA-interleaved NVFP4 on GPU (< 20 ms!)
        CUDA_CHECK(cudaMalloc(&d_lm_nvfp4_w,  (size_t)VOCAB_SIZE * (HIDDEN_SIZE / 2)));
        CUDA_CHECK(cudaMalloc(&d_lm_nvfp4_s,  (size_t)VOCAB_SIZE * (HIDDEN_SIZE / 16)));
        CUDA_CHECK(cudaMalloc(&d_lm_nvfp4_s2, (size_t)VOCAB_SIZE * sizeof(float)));
        k_quantize_lmhead_bf16_to_nvfp4_interleaved<<<VOCAB_SIZE, 128, 0, stream>>>(
            lm_head, d_lm_nvfp4_w, d_lm_nvfp4_s, d_lm_nvfp4_s2
        );
        // Wave 13+16+17: Only allocate jmeans Cauchy-Schwarz lm_head tables when jmeans is enabled!
        // Saves 399 MiB VRAM in --fp4 so 1M INT4 KV fits with ~1 GiB headroom!
        if (target_jmeans_lm) {
            k_precompute_lmhead_fp8_bounds<<<VOCAB_SIZE, 128, 0, stream>>>(
                lm_head, lm_head_fp8_w, lm_head_fp8_s, d_lm_w_norm, d_lm_fp8_eps
            );
            if (jmeans_use_mxfp6) {
                CUDA_CHECK(cudaMalloc(&d_lm_fp6_lo4,    (size_t)VOCAB_SIZE * (HIDDEN_SIZE / 2)));
                CUDA_CHECK(cudaMalloc(&d_lm_fp6_hi2,    (size_t)VOCAB_SIZE * (HIDDEN_SIZE / 4)));
                CUDA_CHECK(cudaMalloc(&d_lm_fp6_sc,     (size_t)VOCAB_SIZE * (HIDDEN_SIZE / 32)));
                CUDA_CHECK(cudaMalloc(&d_lm_fp6_eps,    (size_t)VOCAB_SIZE * sizeof(float)));
                CUDA_CHECK(cudaMalloc(&d_lm_fp6_bounds, (size_t)VOCAB_SIZE * sizeof(float2)));
                k_quantize_lmhead_bf16_to_mxfp6_v2<<<VOCAB_SIZE, 128, 0, stream>>>(
                    lm_head, d_lm_fp6_lo4, d_lm_fp6_hi2, d_lm_fp6_sc, d_lm_w_norm, d_lm_fp6_eps, d_lm_fp6_bounds
                );
            }
        }
        // Wave 15: Startup BF16 -> MMA-interleaved FP8 quantization for HC, Shared Expert, and DFlash2 dense projections
        quantize_w15_dense_fp8();
        // In-place 64B chunk interleaving of ALL MXFP8 & FP8 weights for ZERO-SHUFFLE LDG.128 MMA (< 3 ms!)
        interleave_fp8_weights_inplace();
        reset_state();
        capture_graphs();
        size_t free_b, tot_b;
        cudaMemGetInfo(&free_b, &tot_b);
        const char* kv_str = (kv_mode == 0) ? "BF16" : (kv_mode == 1 ? "FP8" : "INT4");
        const char* qsa_str = (qsa_sparse && kv_mode != 0) ? "QSA-Top2048" : "QSA-Dense";
        double kv_gib = (double)max_seq * ((kv_mode == 0) ? 20480.0 : (kv_mode == 1 ? 10400.0 : 5760.0)) / (1024.0*1024.0*1024.0);
        printf("Engine initialized + CUDA Graphs captured! Context=%d (%s KV: %.2f GiB, %s, pf_C=%d) | VRAM used: %.2f / %.2f GiB (%.2f GiB free)\n",
               max_seq, kv_str, kv_gib, qsa_str, pf_max_c,
               (tot_b - free_b) / (1024.0*1024*1024), tot_b / (1024.0*1024*1024),
               free_b / (1024.0*1024*1024));
        fflush(stdout);
    }

    ~Qwen4Engine() {
        if (graph_b1) cudaGraphExecDestroy(graph_b1);
        if (graph_b8_verify) cudaGraphExecDestroy(graph_b8_verify);
        if (graph_df_draft) cudaGraphExecDestroy(graph_df_draft);
        if (graph_draft_verify) cudaGraphExecDestroy(graph_draft_verify);
        for (int i = 1; i <= 8; ++i) {
            if (graph_commit_only[i]) cudaGraphExecDestroy(graph_commit_only[i]);
            if (graph_commit_rb[i]) cudaGraphExecDestroy(graph_commit_rb[i]);
            if (graph_commit_draft_verify[i]) cudaGraphExecDestroy(graph_commit_draft_verify[i]);
        }
        if (h_pos_pin) cudaFreeHost(h_pos_pin);
        if (h_tok_pin) cudaFreeHost(h_tok_pin);
        if (h_pred_pin) cudaFreeHost(h_pred_pin);
        if (h_topk_v_pin) cudaFreeHost(h_topk_v_pin);
        if (h_topk_i_pin) cudaFreeHost(h_topk_i_pin);
        if (d_sample_logits) cudaFree(d_sample_logits);
        if (d_topk_part_v) cudaFree(d_topk_part_v);
        if (d_topk_part_i) cudaFree(d_topk_part_i);
        if (d_topk_v) cudaFree(d_topk_v);
        if (d_topk_i) cudaFree(d_topk_i);
        if (ev_fork) cudaEventDestroy(ev_fork);
        if (ev_join) cudaEventDestroy(ev_join);
        if (ev_rb_fork) cudaEventDestroy(ev_rb_fork);
        if (ev_rb_join) cudaEventDestroy(ev_rb_join);
        if (stream_aux) cudaStreamDestroy(stream_aux);
        if (d_w15_fp8_slab) cudaFree(d_w15_fp8_slab);
        if (d_df_nvfp4_slab) cudaFree(d_df_nvfp4_slab);
        if (d_sh_mxfp8_slab) cudaFree(d_sh_mxfp8_slab);
        if (d_attn_slab) cudaFree(d_attn_slab);
        for (int i = 0; i < 10; ++i) {
            if (d_k_data[i]) cudaFree(d_k_data[i]);
            if (d_k_sc[i])   cudaFree(d_k_sc[i]);
            if (d_v_data[i]) cudaFree(d_v_data[i]);
            if (d_v_sc[i])   cudaFree(d_v_sc[i]);
            if (d_idx_k_fp8[i])       cudaFree(d_idx_k_fp8[i]);
            if (d_idx_k_sc[i])        cudaFree(d_idx_k_sc[i]);
            if (d_idx_tail[i])        cudaFree(d_idx_tail[i]);
            if (d_idx_k_raw_saved[i]) cudaFree(d_idx_k_raw_saved[i]);
        }
        if (d_idx_qk_out) cudaFree(d_idx_qk_out);
        if (d_idx_q_fp8)  cudaFree(d_idx_q_fp8);
        if (d_idx_q_sc)   cudaFree(d_idx_q_sc);
        if (d_idx_scores) cudaFree(d_idx_scores);
        if (d_idx_hist)   cudaFree(d_idx_hist);
        if (d_idx_tie_g)  cudaFree(d_idx_tie_g);
        if (d_idx_tie_v)  cudaFree(d_idx_tie_v);
        if (d_idx_meta)   cudaFree(d_idx_meta);
        if (d_idx_topk_g) cudaFree(d_idx_topk_g);
        if (d_qsa_split_o)  cudaFree(d_qsa_split_o);
        if (d_qsa_split_ml) cudaFree(d_qsa_split_ml);
        if (d_df_split_o)   cudaFree(d_df_split_o);
        if (d_df_split_ml)  cudaFree(d_df_split_ml);
        if (d_pf_tok) cudaFree(d_pf_tok);
        if (d_pf_hyper) cudaFree(d_pf_hyper);
        if (d_pf_hyper_norm) cudaFree(d_pf_hyper_norm);
        if (d_pf_hyper_mxfp8_w) cudaFree(d_pf_hyper_mxfp8_w);
        if (d_pf_hyper_mxfp8_s) cudaFree(d_pf_hyper_mxfp8_s);
        if (d_pf_hc_down) cudaFree(d_pf_hc_down);
        if (d_pf_hc_down_fp8) cudaFree(d_pf_hc_down_fp8);
        if (d_pf_hc_down_sc) cudaFree(d_pf_hc_down_sc);
        if (d_pf_hc_up) cudaFree(d_pf_hc_up);
        if (d_pf_hc_inj_w) cudaFree(d_pf_hc_inj_w);
        if (d_pf_x_in) cudaFree(d_pf_x_in);
        if (d_pf_x_f16) cudaFree(d_pf_x_f16);
        if (d_pf_x_mxfp8_w) cudaFree(d_pf_x_mxfp8_w);
        if (d_pf_x_mxfp8_s) cudaFree(d_pf_x_mxfp8_s);
        if (d_pf_x_nvfp4_w) cudaFree(d_pf_x_nvfp4_w);
        if (d_pf_x_nvfp4_s) cudaFree(d_pf_x_nvfp4_s);
        if (d_pf_x_nvfp4_s2) cudaFree(d_pf_x_nvfp4_s2);
        if (d_pf_block_out) cudaFree(d_pf_block_out);
        if (d_pf_qkvz) cudaFree(d_pf_qkvz);
        if (d_pf_ba) cudaFree(d_pf_ba);
        if (d_pf_core_out) cudaFree(d_pf_core_out);
        if (d_pf_q_rot) cudaFree(d_pf_q_rot);
        if (d_pf_attn_gate) cudaFree(d_pf_attn_gate);
        if (d_pf_router) cudaFree(d_pf_router);
        if (d_pf_tok_eids) cudaFree(d_pf_tok_eids);
        if (d_pf_tok_ws) cudaFree(d_pf_tok_ws);
        if (d_pf_wl) cudaFree(d_pf_wl);
        if (d_pf_moe_inter) cudaFree(d_pf_moe_inter);
        if (d_pf_moe_part8) cudaFree(d_pf_moe_part8);
        if (d_pf_sh_gu) cudaFree(d_pf_sh_gu);
        if (d_pf_sh_inter) cudaFree(d_pf_sh_inter);
        if (d_pf_sh_inter_fp8) cudaFree(d_pf_sh_inter_fp8);
        if (d_pf_sh_inter_sc) cudaFree(d_pf_sh_inter_sc);
        if (d_pf_sh_gate_sig) cudaFree(d_pf_sh_gate_sig);
        if (d_pf_sh_out) cudaFree(d_pf_sh_out);
        if (d_pf_aux_hidden) cudaFree(d_pf_aux_hidden);
    }

    void quantize_w15_dense_fp8() {
        auto align256 = [](size_t x) -> size_t { return (x + 255ULL) & ~255ULL; };
        size_t total = 0;
        auto plan = [&](int M, int K) {
            total += align256((size_t)M * K);
            total += align256((size_t)M * sizeof(float));
        };
        // 81x HC (hc_mixer + 40 ahc + 40 mhc) + optional row-scaled FP8 Shared (only when shared_mode==1!)
        plan(HC_LOWRANK, HC_DIM); plan(HC_DIM, HC_LOWRANK);
        for (int l = 0; l < NUM_LAYERS; ++l) {
            plan(HC_LOWRANK, HC_DIM); plan(HC_DIM, HC_LOWRANK);
            plan(HC_LOWRANK, HC_DIM); plan(HC_DIM, HC_LOWRANK);
            if (shared_mode == 1) {
                plan(2 * SHARED_INTER, HIDDEN_SIZE); plan(HIDDEN_SIZE, SHARED_INTER);
            }
        }
        for (int l = 0; l < DFLASH_NUM_LAYERS; ++l) {
            plan(512, HIDDEN_SIZE);
            plan(512, HIDDEN_SIZE);
        }
        plan(DFLASH_SEL_RANK, HIDDEN_SIZE);

        CUDA_CHECK(cudaMalloc(&d_w15_fp8_slab, total));
        uint8_t* cur = static_cast<uint8_t*>(d_w15_fp8_slab);
        auto emit = [&](const __nv_bfloat16* W_bf16, uint8_t*& out_w, float*& out_s, int M, int K) {
            out_w = cur;
            cur += align256((size_t)M * K);
            out_s = reinterpret_cast<float*>(cur);
            cur += align256((size_t)M * sizeof(float));
            k_quantize_bf16_to_fp8_intl<<<M, 256, 0, stream>>>(W_bf16, out_w, out_s, M, K);
        };
        emit(hc_mixer.down, hc_mixer.down_fp8, hc_mixer.down_sc, HC_LOWRANK, HC_DIM);
        emit(hc_mixer.up,   hc_mixer.up_fp8,   hc_mixer.up_sc,   HC_DIM, HC_LOWRANK);
        for (int l = 0; l < NUM_LAYERS; ++l) {
            auto& lw = layers[l];
            emit(lw.ahc.down, lw.ahc.down_fp8, lw.ahc.down_sc, HC_LOWRANK, HC_DIM);
            emit(lw.ahc.up,   lw.ahc.up_fp8,   lw.ahc.up_sc,   HC_DIM, HC_LOWRANK);
            emit(lw.mhc.down, lw.mhc.down_fp8, lw.mhc.down_sc, HC_LOWRANK, HC_DIM);
            emit(lw.mhc.up,   lw.mhc.up_fp8,   lw.mhc.up_sc,   HC_DIM, HC_LOWRANK);
            if (shared_mode == 1) {
                emit(lw.sh_gu,    lw.sh_gu_fp8,    lw.sh_gu_sc,    2 * SHARED_INTER, HIDDEN_SIZE);
                emit(lw.sh_down,  lw.sh_down_fp8,  lw.sh_down_sc,  HIDDEN_SIZE, SHARED_INTER);
            }
        }
        for (int l = 0; l < DFLASH_NUM_LAYERS; ++l) {
            auto& dl = df_layers[l];
            emit(dl.aconv_proj, dl.aconv_proj_fp8, dl.aconv_proj_sc, 512, HIDDEN_SIZE);
            emit(dl.mconv_proj, dl.mconv_proj_fp8, dl.mconv_proj_sc, 512, HIDDEN_SIZE);
        }
        emit(df_sel_hproj, df_sel_hproj_fp8, df_sel_hproj_sc, DFLASH_SEL_RANK, HIDDEN_SIZE);

        // Wave 18: Startup BF16 -> MMA-interleaved NVFP4 for DFlash2 (gu, dn, qkv, o = 133 MB VRAM, ~0.3 ms!)
        size_t total_fp4 = 0;
        auto plan4 = [&](int M, int K) {
            total_fp4 += align256((size_t)M * (K >> 1));
            total_fp4 += align256((size_t)M * (K >> 4));
            total_fp4 += align256((size_t)M * sizeof(float));
        };
        for (int l = 0; l < DFLASH_NUM_LAYERS; ++l) {
            plan4(2 * DFLASH_INTER, HIDDEN_SIZE);
            plan4(HIDDEN_SIZE, DFLASH_INTER);
            plan4(2560, HIDDEN_SIZE);
            plan4(HIDDEN_SIZE, HIDDEN_SIZE);
        }
        CUDA_CHECK(cudaMalloc(&d_df_nvfp4_slab, total_fp4));
        uint8_t* cur4 = static_cast<uint8_t*>(d_df_nvfp4_slab);
        auto emit4 = [&](const __nv_bfloat16* W_bf16, uint8_t*& out_w, uint8_t*& out_s, float*& out_s2, int M, int K) {
            out_w = cur4; cur4 += align256((size_t)M * (K >> 1));
            out_s = cur4; cur4 += align256((size_t)M * (K >> 4));
            out_s2 = reinterpret_cast<float*>(cur4); cur4 += align256((size_t)M * sizeof(float));
            k_quantize_bf16_to_nvfp4_intl<<<M, 128, 0, stream>>>(W_bf16, out_w, out_s, out_s2, M, K);
        };
        for (int l = 0; l < DFLASH_NUM_LAYERS; ++l) {
            auto& dl = df_layers[l];
            emit4(dl.gu_bf16,  dl.gu_fp4_w,  dl.gu_fp4_s,  dl.gu_fp4_s2,  2 * DFLASH_INTER, HIDDEN_SIZE);
            emit4(dl.dn_bf16,  dl.dn_fp4_w,  dl.dn_fp4_s,  dl.dn_fp4_s2,  HIDDEN_SIZE, DFLASH_INTER);
            emit4(dl.qkv_bf16, dl.qkv_fp4_w, dl.qkv_fp4_s, dl.qkv_fp4_s2, 2560, HIDDEN_SIZE);
            emit4(dl.o_bf16,   dl.o_fp4_w,   dl.o_fp4_s,   dl.o_fp4_s2,   HIDDEN_SIZE, HIDDEN_SIZE);
        }

        // Wave 18: Optional Block-32 MXFP8 Shared Expert (~124 MB VRAM, < 1 ms startup!)
        if (shared_mode == 2) {
            size_t tot_sh = 0;
            auto plan_mx = [&](int M, int K) {
                tot_sh += align256((size_t)M * K);
                tot_sh += align256((size_t)M * (K >> 5));
            };
            for (int l = 0; l < NUM_LAYERS; ++l) {
                plan_mx(2 * SHARED_INTER, HIDDEN_SIZE);
                plan_mx(HIDDEN_SIZE, SHARED_INTER);
            }
            CUDA_CHECK(cudaMalloc(&d_sh_mxfp8_slab, tot_sh));
            uint8_t* cs = static_cast<uint8_t*>(d_sh_mxfp8_slab);
            auto emit_mx = [&](const __nv_bfloat16* W_bf16, uint8_t*& ow, uint8_t*& os, int M, int K) {
                ow = cs; cs += align256((size_t)M * K);
                os = cs; cs += align256((size_t)M * (K >> 5));
                k_quantize_bf16_to_mxfp8_intl<<<M, 256, 0, stream>>>(W_bf16, ow, os, M, K);
            };
            for (int l = 0; l < NUM_LAYERS; ++l) {
                auto& lw = layers[l];
                emit_mx(lw.sh_gu,   lw.sh_gu_mxfp8_w,   lw.sh_gu_mxfp8_s,   2 * SHARED_INTER, HIDDEN_SIZE);
                emit_mx(lw.sh_down, lw.sh_down_mxfp8_w, lw.sh_down_mxfp8_s, HIDDEN_SIZE, SHARED_INTER);
            }
        }

        // Wave 18: Optional MXFP6 (attn_mode==1, 1.0 GB) or NVFP4 (attn_mode==2, 724 MB) for GDN & QSA!
        // Runs STRICTLY BEFORE interleave_fp8_weights_inplace() while MXFP8 weights are linear!
        if (attn_mode == 1) {
            size_t tot_a = 0;
            auto plan6 = [&](int M, int K) {
                tot_a += align256((size_t)M * (K >> 1));
                tot_a += align256((size_t)M * (K >> 2));
                tot_a += align256((size_t)M * (K >> 5));
            };
            for (int l = 0; l < NUM_LAYERS; ++l) {
                if (!layers[l].is_full_attn) { plan6(12288, HIDDEN_SIZE); plan6(HIDDEN_SIZE, GDN_VAL_DIM); }
                else                         { plan6(9216,  HIDDEN_SIZE); plan6(HIDDEN_SIZE, ATTN_Q_DIM);  }
            }
            CUDA_CHECK(cudaMalloc(&d_attn_slab, tot_a));
            uint8_t* ca = static_cast<uint8_t*>(d_attn_slab);
            auto emit6 = [&](const uint8_t* wf, const uint8_t* ws, uint8_t*& lo, uint8_t*& hi, uint8_t*& sc, int M, int K) {
                lo = ca; ca += align256((size_t)M * (K >> 1));
                hi = ca; ca += align256((size_t)M * (K >> 2));
                sc = ca; ca += align256((size_t)M * (K >> 5));
                k_quantize_mxfp8_to_mxfp6_intl<<<M, 128, 0, stream>>>(wf, ws, lo, hi, sc, M, K);
            };
            for (int l = 0; l < NUM_LAYERS; ++l) {
                auto& lw = layers[l];
                if (!lw.is_full_attn) {
                    emit6(lw.gdn_qkvz_w, lw.gdn_qkvz_s, lw.qkv_fp6_lo4, lw.qkv_fp6_hi2, lw.qkv_fp6_sc, 12288, HIDDEN_SIZE);
                    emit6(lw.gdn_out_w,  lw.gdn_out_s,  lw.out_fp6_lo4, lw.out_fp6_hi2, lw.out_fp6_sc, HIDDEN_SIZE, GDN_VAL_DIM);
                } else {
                    emit6(lw.attn_qkv_w, lw.attn_qkv_s, lw.qkv_fp6_lo4, lw.qkv_fp6_hi2, lw.qkv_fp6_sc, 9216, HIDDEN_SIZE);
                    emit6(lw.attn_o_w,   lw.attn_o_s,   lw.out_fp6_lo4, lw.out_fp6_hi2, lw.out_fp6_sc, HIDDEN_SIZE, ATTN_Q_DIM);
                }
            }
        } else if (attn_mode == 2) {
            size_t tot_a = 0;
            auto plan_a4 = [&](int M, int K) {
                tot_a += align256((size_t)M * (K >> 1));
                tot_a += align256((size_t)M * (K >> 4));
                tot_a += align256((size_t)M * sizeof(float));
            };
            for (int l = 0; l < NUM_LAYERS; ++l) {
                if (!layers[l].is_full_attn) { plan_a4(12288, HIDDEN_SIZE); plan_a4(HIDDEN_SIZE, GDN_VAL_DIM); }
                else                         { plan_a4(9216,  HIDDEN_SIZE); plan_a4(HIDDEN_SIZE, ATTN_Q_DIM);  }
            }
            CUDA_CHECK(cudaMalloc(&d_attn_slab, tot_a));
            uint8_t* ca = static_cast<uint8_t*>(d_attn_slab);
            auto emit_a4 = [&](const uint8_t* wf, const uint8_t* ws, uint8_t*& ow, uint8_t*& os, float*& os2, int M, int K) {
                ow = ca; ca += align256((size_t)M * (K >> 1));
                os = ca; ca += align256((size_t)M * (K >> 4));
                os2 = reinterpret_cast<float*>(ca); ca += align256((size_t)M * sizeof(float));
                k_quantize_mxfp8_to_nvfp4_intl<<<M, 128, 0, stream>>>(wf, ws, ow, os, os2, M, K);
            };
            for (int l = 0; l < NUM_LAYERS; ++l) {
                auto& lw = layers[l];
                if (!lw.is_full_attn) {
                    emit_a4(lw.gdn_qkvz_w, lw.gdn_qkvz_s, lw.qkv_fp4_w, lw.qkv_fp4_s, lw.qkv_fp4_s2, 12288, HIDDEN_SIZE);
                    emit_a4(lw.gdn_out_w,  lw.gdn_out_s,  lw.out_fp4_w, lw.out_fp4_s, lw.out_fp4_s2, HIDDEN_SIZE, GDN_VAL_DIM);
                } else {
                    emit_a4(lw.attn_qkv_w, lw.attn_qkv_s, lw.qkv_fp4_w, lw.qkv_fp4_s, lw.qkv_fp4_s2, 9216, HIDDEN_SIZE);
                    emit_a4(lw.attn_o_w,   lw.attn_o_s,   lw.out_fp4_w, lw.out_fp4_s, lw.out_fp4_s2, HIDDEN_SIZE, ATTN_Q_DIM);
                }
            }
        }
    }

    void interleave_one(const uint8_t* ptr, size_t M, size_t K) {
        size_t chunks = (M * K) >> 6;
        uint8_t* mp = const_cast<uint8_t*>(ptr);
        k_interleave_fp8_64b_inplace<<<(chunks + 63) / 64, 256, 0, stream>>>(mp, chunks);
    }

    void interleave_fp8_weights_inplace() {
        for (int l = 0; l < NUM_LAYERS; ++l) {
            const auto& lw = layers[l];
            if (!lw.is_full_attn) {
                interleave_one(lw.gdn_qkvz_w, 12288, HIDDEN_SIZE);
                interleave_one(lw.gdn_out_w,  HIDDEN_SIZE, GDN_VAL_DIM);
            } else {
                interleave_one(lw.attn_qkv_w, 9216, HIDDEN_SIZE);
                interleave_one(lw.attn_o_w,   HIDDEN_SIZE, ATTN_Q_DIM);
            }
        }
        interleave_one(df_fc_fp8_w, HIDDEN_SIZE, 5 * HIDDEN_SIZE);
        for (int l = 0; l < DFLASH_NUM_LAYERS; ++l) {
            const auto& dl = df_layers[l];
            interleave_one(dl.qkv_fp8_w, 2560, HIDDEN_SIZE);
            interleave_one(dl.o_fp8_w,   HIDDEN_SIZE, HIDDEN_SIZE);
            interleave_one(dl.gu_fp8_w,  2 * DFLASH_INTER, HIDDEN_SIZE);
            interleave_one(dl.dn_fp8_w,  HIDDEN_SIZE, DFLASH_INTER);
        }
        interleave_one(lm_head_fp8_w, VOCAB_SIZE, HIDDEN_SIZE);
        // Wave 17/18: In-place 64B warp-transpose of ALL NVFP4 MoE weights (~12-25 ms ONCE, ZERO extra VRAM!)
        for (int l = 0; l < NUM_LAYERS; ++l) {
            const auto& lw = layers[l];
            constexpr size_t GU_CHUNKS = ((size_t)NUM_EXPERTS * (2 * MOE_INTER) * (HIDDEN_SIZE / 2)) >> 6;
            constexpr size_t DN_CHUNKS = ((size_t)NUM_EXPERTS * HIDDEN_SIZE * (MOE_INTER / 2)) >> 6;
            if (moe_w4a4) {
                k_interleave_nvfp4_mma64_inplace<<<4096, 256, 0, stream>>>(const_cast<uint8_t*>(lw.gu_w), GU_CHUNKS);
                k_interleave_nvfp4_mma64_inplace<<<4096, 256, 0, stream>>>(const_cast<uint8_t*>(lw.dn_w), DN_CHUNKS);
            } else {
                k_interleave_nvfp4_64b_inplace<<<4096, 256, 0, stream>>>(const_cast<uint8_t*>(lw.gu_w), GU_CHUNKS);
                k_interleave_nvfp4_64b_inplace<<<4096, 256, 0, stream>>>(const_cast<uint8_t*>(lw.dn_w), DN_CHUNKS);
            }
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    void alloc_state_and_scratch() {
        CUDA_CHECK(cudaMalloc(&d_ple_prev_ctx, 2 * sizeof(int64_t)));
        CUDA_CHECK(cudaMalloc(&d_ple_conv_state, 9 * HC_DIM * sizeof(__nv_bfloat16)));
        // Contiguous 60.0 MiB GDN SSM state slab (reclaimed 61.5 MiB unused *_bk slabs!)
        CUDA_CHECK(cudaMalloc(&d_gdn_state_slab, (size_t)30 * 32 * 128 * 128 * sizeof(float)));
        for (int i = 0; i < 30; ++i) {
            CUDA_CHECK(cudaMalloc(&d_gdn_conv_state[i], 3 * GDN_CONV_DIM * sizeof(__nv_bfloat16)));
            d_gdn_state[i] = d_gdn_state_slab + (size_t)i * 32 * 128 * 128;
            CUDA_CHECK(cudaMalloc(&d_gdn_qkvz_saved[i], MAX_B * 12288 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_gdn_preconv_saved[i], MAX_B * GDN_CONV_DIM * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_gdn_ba_saved[i],   MAX_B * 64 * sizeof(__nv_bfloat16)));
        }
        CUDA_CHECK(cudaMalloc(&d_gdn_conv_state_ptrs,    30 * sizeof(__nv_bfloat16*)));
        CUDA_CHECK(cudaMalloc(&d_gdn_preconv_saved_ptrs, 30 * sizeof(__nv_bfloat16*)));
        CUDA_CHECK(cudaMemcpy(d_gdn_conv_state_ptrs,    d_gdn_conv_state,    30 * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_gdn_preconv_saved_ptrs, d_gdn_preconv_saved, 30 * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice));
        // Multi-precision QSA KV cache (10 layers x 2 KV heads x 256 dims)
        for (int i = 0; i < 10; ++i) {
            if (kv_mode == 0) {
                CUDA_CHECK(cudaMalloc(&d_k_data[i], (size_t)max_seq * 2 * 256 * sizeof(__nv_bfloat16)));
                CUDA_CHECK(cudaMalloc(&d_v_data[i], (size_t)max_seq * 2 * 256 * sizeof(__nv_bfloat16)));
            } else if (kv_mode == 1) {
                CUDA_CHECK(cudaMalloc(&d_k_data[i], (size_t)max_seq * 2 * 256 * sizeof(uint8_t)));
                CUDA_CHECK(cudaMalloc(&d_v_data[i], (size_t)max_seq * 2 * 256 * sizeof(uint8_t)));
                CUDA_CHECK(cudaMalloc(&d_k_sc[i],   (size_t)max_seq * 2 * sizeof(float)));
                CUDA_CHECK(cudaMalloc(&d_v_sc[i],   (size_t)max_seq * 2 * sizeof(float)));
            } else {
                CUDA_CHECK(cudaMalloc(&d_k_data[i], (size_t)max_seq * 2 * 128 * sizeof(uint8_t)));
                CUDA_CHECK(cudaMalloc(&d_v_data[i], (size_t)max_seq * 2 * 128 * sizeof(uint8_t)));
                CUDA_CHECK(cudaMalloc(&d_k_sc[i],   (size_t)max_seq * 2 * 8 * sizeof(__half)));
                CUDA_CHECK(cudaMalloc(&d_v_sc[i],   (size_t)max_seq * 2 * 8 * sizeof(__half)));
            }
        }
        CUDA_CHECK(cudaMalloc(&d_qsa_split_o,  (size_t)MAX_B * 16 * QSA_SPLIT_KV * 256 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_qsa_split_ml, (size_t)MAX_B * 16 * QSA_SPLIT_KV * sizeof(float2)));
        CUDA_CHECK(cudaMalloc(&d_qsa_seed_m,   (size_t)MAX_B * 16 * sizeof(float)));
        if (qsa_sparse && kv_mode != 0) {
            for (int i = 0; i < 10; ++i) {
                CUDA_CHECK(cudaMalloc(&d_idx_k_fp8[i],       (size_t)max_groups * QSA_INDEX_HEAD_DIM * sizeof(uint8_t)));
                CUDA_CHECK(cudaMalloc(&d_idx_k_sc[i],        (size_t)max_groups * sizeof(float)));
                CUDA_CHECK(cudaMalloc(&d_idx_tail[i],        3 * QSA_INDEX_HEAD_DIM * sizeof(__nv_bfloat16)));
                CUDA_CHECK(cudaMalloc(&d_idx_k_raw_saved[i], MAX_B * QSA_INDEX_HEAD_DIM * sizeof(__nv_bfloat16)));
            }
            CUDA_CHECK(cudaMalloc(&d_idx_qk_out, MAX_B * 640 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_idx_q_fp8,  MAX_B * 4 * QSA_INDEX_HEAD_DIM * sizeof(uint8_t)));
            CUDA_CHECK(cudaMalloc(&d_idx_q_sc,   MAX_B * 4 * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_idx_scores, (size_t)MAX_B * max_groups * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_idx_hist,   MAX_B * QSA_IDX_BINS * sizeof(int)));
            CUDA_CHECK(cudaMalloc(&d_idx_tie_g,  MAX_B * QSA_IDX_TIE_CAP * sizeof(int)));
            CUDA_CHECK(cudaMalloc(&d_idx_tie_v,  MAX_B * QSA_IDX_TIE_CAP * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_idx_meta,   MAX_B * 4 * sizeof(int)));
            CUDA_CHECK(cudaMalloc(&d_idx_topk_g, MAX_B * QSA_GROUP_BUDGET * sizeof(int)));
        }
        CUDA_CHECK(cudaMalloc(&d_df_split_o,   (size_t)8 * 16 * DF_SPLIT_KV * 128 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_df_split_ml,  (size_t)8 * 16 * DF_SPLIT_KV * sizeof(float2)));

        // Chunked prefill scratch (pf_max_c = 512 up to 512K, 256 at 1M -> ~56-111 MiB total!)
        CUDA_CHECK(cudaMalloc(&d_pf_tok,           (size_t)pf_max_c * sizeof(int64_t)));
        CUDA_CHECK(cudaMalloc(&d_pf_hyper,         (size_t)pf_max_c * HC_DIM * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_pf_hyper_norm,    (size_t)pf_max_c * HC_DIM * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_pf_hyper_mxfp8_w, (size_t)pf_max_c * HC_DIM * sizeof(uint8_t)));
        CUDA_CHECK(cudaMalloc(&d_pf_hyper_mxfp8_s, (size_t)pf_max_c * (HC_DIM / 32) * sizeof(uint8_t)));
        CUDA_CHECK(cudaMalloc(&d_pf_hc_down,       (size_t)pf_max_c * HC_LOWRANK * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_pf_hc_down_fp8,   (size_t)pf_max_c * HC_LOWRANK * sizeof(uint8_t)));
        CUDA_CHECK(cudaMalloc(&d_pf_hc_down_sc,    (size_t)pf_max_c * (HC_LOWRANK / 32) * sizeof(uint8_t)));
        CUDA_CHECK(cudaMalloc(&d_pf_hc_up,         (size_t)pf_max_c * HC_DIM * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_pf_hc_inj_w,      (size_t)pf_max_c * HC_COUNT * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_pf_x_in,          (size_t)pf_max_c * HIDDEN_SIZE * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_pf_x_f16,         (size_t)pf_max_c * HIDDEN_SIZE * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&d_pf_x_mxfp8_w,     (size_t)pf_max_c * 4096 * sizeof(uint8_t)));
        CUDA_CHECK(cudaMalloc(&d_pf_x_mxfp8_s,     (size_t)pf_max_c * 128 * sizeof(uint8_t)));
        CUDA_CHECK(cudaMalloc(&d_pf_x_nvfp4_w,     (size_t)pf_max_c * 2048 * sizeof(uint8_t)));
        CUDA_CHECK(cudaMalloc(&d_pf_x_nvfp4_s,     (size_t)pf_max_c * 256 * sizeof(uint8_t)));
        CUDA_CHECK(cudaMalloc(&d_pf_x_nvfp4_s2,    (size_t)pf_max_c * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_pf_block_out,     (size_t)pf_max_c * HIDDEN_SIZE * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_pf_qkvz,          (size_t)pf_max_c * 12288 * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_pf_ba,            (size_t)pf_max_c * 64 * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_pf_core_out,      (size_t)pf_max_c * 4096 * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_pf_q_rot,         (size_t)pf_max_c * 4096 * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_pf_attn_gate,     (size_t)pf_max_c * 4096 * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_pf_router,        (size_t)pf_max_c * NUM_EXPERTS * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_pf_tok_eids,      (size_t)pf_max_c * TOP_K * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_pf_tok_ws,        (size_t)pf_max_c * TOP_K * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_pf_wl,            sizeof(PrefillMoeWorklist)));
        CUDA_CHECK(cudaMalloc(&d_pf_moe_inter,     (size_t)pf_max_c * TOP_K * MOE_INTER * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&d_pf_moe_part8,     (size_t)pf_max_c * TOP_K * HIDDEN_SIZE * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_pf_sh_gu,         (size_t)pf_max_c * 2 * SHARED_INTER * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_pf_sh_inter,      (size_t)pf_max_c * SHARED_INTER * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_pf_sh_inter_fp8,  (size_t)pf_max_c * SHARED_INTER * sizeof(uint8_t)));
        CUDA_CHECK(cudaMalloc(&d_pf_sh_inter_sc,   (size_t)pf_max_c * (SHARED_INTER / 32) * sizeof(uint8_t)));
        CUDA_CHECK(cudaMalloc(&d_pf_sh_gate_sig,   (size_t)pf_max_c * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_pf_sh_out,        (size_t)pf_max_c * HIDDEN_SIZE * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_pf_aux_hidden,    (size_t)pf_max_c * 5 * HIDDEN_SIZE * sizeof(__nv_bfloat16)));
        for (int i = 0; i < DFLASH_NUM_LAYERS; ++i) {
            CUDA_CHECK(cudaMalloc(&d_df_k_cache[i], (size_t)DFLASH_SLIDING_WIN * 2 * 128 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_df_v_cache[i], (size_t)DFLASH_SLIDING_WIN * 2 * 128 * sizeof(__nv_bfloat16)));
        }

        CUDA_CHECK(cudaMalloc(&d_pos,          sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_pos_commit,   sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_df_extra_ids, 512 * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_df_num_extra, sizeof(int)));
        CUDA_CHECK(cudaHostAlloc(&h_pos_pin,  sizeof(int), cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(&h_tok_pin,  16 * sizeof(int64_t), cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(&h_pred_pin, 16 * sizeof(int64_t), cudaHostAllocDefault));
        CUDA_CHECK(cudaMalloc(&d_tok_in,      MAX_B * sizeof(int64_t)));
        CUDA_CHECK(cudaMalloc(&d_tok_out,     MAX_B * sizeof(int64_t)));
        if (enable_sampling) {
            using namespace q4_sample;
            CUDA_CHECK(cudaMalloc(&d_sample_logits, (size_t)MAX_B * VOCAB_SIZE * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_topk_part_v,   (size_t)MAX_B * SAMPLE_TOPK_PARTS * SAMPLE_TOPK * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_topk_part_i,   (size_t)MAX_B * SAMPLE_TOPK_PARTS * SAMPLE_TOPK * sizeof(int)));
            CUDA_CHECK(cudaMalloc(&d_topk_v,        (size_t)MAX_B * SAMPLE_TOPK * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_topk_i,        (size_t)MAX_B * SAMPLE_TOPK * sizeof(int)));
            CUDA_CHECK(cudaHostAlloc(&h_topk_v_pin, (size_t)MAX_B * SAMPLE_TOPK * sizeof(float), cudaHostAllocDefault));
            CUDA_CHECK(cudaHostAlloc(&h_topk_i_pin, (size_t)MAX_B * SAMPLE_TOPK * sizeof(int),   cudaHostAllocDefault));
        }
        CUDA_CHECK(cudaMalloc(&d_hyper,       MAX_B * HC_DIM * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_hyper_norm,  MAX_B * HC_DIM * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_hc_down,     MAX_B * HC_LOWRANK * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_hc_up,       MAX_B * HC_DIM * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_hc_inj_raw,  MAX_B * HC_COUNT * sizeof(__nv_bfloat16)));
        for (int p = 0; p < 2; ++p) {
            CUDA_CHECK(cudaMalloc(&d_hc_down_f32[p], MAX_B * HC_LOWRANK * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_hc_inj_f32[p],  MAX_B * HC_COUNT * sizeof(float)));
        }
        CUDA_CHECK(cudaMalloc(&d_hc_inj_w,    MAX_B * HC_COUNT * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_x_in,        MAX_B * HIDDEN_SIZE * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_x_f16,       MAX_B * HIDDEN_SIZE * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&d_block_out,   MAX_B * HIDDEN_SIZE * sizeof(__nv_bfloat16)));

        CUDA_CHECK(cudaMalloc(&d_ple_emb,     MAX_B * PLE_EMBED_DIM * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_ple_k,       MAX_B * HC_DIM * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_ple_kn,      MAX_B * HC_DIM * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_ple_qn,      MAX_B * HC_DIM * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_ple_v,       MAX_B * HIDDEN_SIZE * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_ple_gv,      MAX_B * HC_DIM * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_ple_gvn,     MAX_B * HC_DIM * sizeof(__nv_bfloat16)));

        CUDA_CHECK(cudaMalloc(&d_qkvz,        MAX_B * 12288 * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_ba,          MAX_B * 64 * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_core_out,    MAX_B * 4096 * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_q_rot,       MAX_B * 4096 * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_attn_gate,   MAX_B * 4096 * sizeof(__nv_bfloat16)));

        CUDA_CHECK(cudaMalloc(&d_router_logits, MAX_B * NUM_EXPERTS * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_router_f32,    MAX_B * NUM_EXPERTS * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_wl,            sizeof(MoeWorklist)));
        CUDA_CHECK(cudaMalloc(&d_moe_inter,     (size_t)MAX_ACT_SLOTS * MAX_TOKS_PER_EXPERT * MOE_INTER * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_moe_out_f32,   MAX_B * HIDDEN_SIZE * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sh_inter,      MAX_B * SHARED_INTER * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_sh_out_bf16,   MAX_B * HIDDEN_SIZE * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_sh_gate_val,   MAX_B * sizeof(__nv_bfloat16)));
        for (int p = 0; p < 2; ++p) {
            CUDA_CHECK(cudaMalloc(&d_sh_gu_f32[p],   MAX_B * 2 * SHARED_INTER * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_sh_gate_f32[p], MAX_B * sizeof(float)));
        }
        CUDA_CHECK(cudaMalloc(&d_sh_gate_sig,   MAX_B * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_splitk_f32,    MAX_B * 2560 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_x_mxfp8_w,     MAX_B * 10240 * sizeof(uint8_t)));
        CUDA_CHECK(cudaMalloc(&d_x_mxfp8_s,     MAX_B * 320 * sizeof(uint8_t)));
        CUDA_CHECK(cudaMalloc(&d_x_nvfp4_w,     MAX_B * 2048 * sizeof(uint8_t)));
        CUDA_CHECK(cudaMalloc(&d_x_nvfp4_s,     MAX_B * 256 * sizeof(uint8_t)));
        CUDA_CHECK(cudaMalloc(&d_x_nvfp4_s2,    MAX_B * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_hyper_mxfp8_w, MAX_B * HC_DIM * sizeof(uint8_t)));
        CUDA_CHECK(cudaMalloc(&d_hyper_mxfp8_s, MAX_B * (HC_DIM / 32) * sizeof(uint8_t)));
        CUDA_CHECK(cudaMalloc(&d_hc_down_fp8,   MAX_B * HC_LOWRANK * sizeof(uint8_t)));
        CUDA_CHECK(cudaMalloc(&d_hc_down_sc,    MAX_B * (HC_LOWRANK / 32) * sizeof(uint8_t)));
        CUDA_CHECK(cudaMalloc(&d_sh_x_mxfp8_w,  MAX_B * HIDDEN_SIZE * sizeof(uint8_t)));
        CUDA_CHECK(cudaMalloc(&d_sh_x_mxfp8_s,  MAX_B * (HIDDEN_SIZE / 32) * sizeof(uint8_t)));
        CUDA_CHECK(cudaMalloc(&d_sh_inter_fp8,  MAX_B * SHARED_INTER * sizeof(uint8_t)));
        CUDA_CHECK(cudaMalloc(&d_sh_inter_sc,   MAX_B * (SHARED_INTER / 32) * sizeof(uint8_t)));
        CUDA_CHECK(cudaMalloc(&d_hc_down_part32, MAX_B * HC_LOWRANK * 32 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_hc_inj_part32,  MAX_B * HC_COUNT * 32 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_qkvz_part,      MAX_B * 9216 * 4 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_ba_part16,      MAX_B * 64 * 16 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_out_part8,      MAX_B * HIDDEN_SIZE * 8 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_router_part16,  MAX_B * NUM_EXPERTS * 16 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_moe_part8,      MAX_B * TOP_K * HIDDEN_SIZE * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sh_gu_part4,    MAX_B * 2 * SHARED_INTER * 8 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sh_gate_part4,  MAX_B * 8 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_hc_up_part2,    MAX_B * 2 * HC_DIM * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_done_hc,        9 * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_done_hc_up,     64 * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_done_ba,        4 * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_done_router,    16 * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_done_sh,        17 * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_df_part,        MAX_B * 2 * DFLASH_INTER * 2 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_jm_tau_ord,     MAX_B * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_df_x_nvfp4_w,  MAX_B * (DFLASH_INTER / 2) * sizeof(uint8_t)));
        CUDA_CHECK(cudaMalloc(&d_df_x_nvfp4_s,  MAX_B * (DFLASH_INTER / 16) * sizeof(uint8_t)));
        CUDA_CHECK(cudaMalloc(&d_df_x_nvfp4_s2, MAX_B * sizeof(float)));

        CUDA_CHECK(cudaMalloc(&d_lm_part_v,     MAX_B * LM_PARTS * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_lm_part_i,     MAX_B * LM_PARTS * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_lm_w_norm,     (size_t)VOCAB_SIZE * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_lm_fp8_eps,    (size_t)VOCAB_SIZE * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_lm_scores_f16, (size_t)MAX_B * VOCAB_SIZE * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&d_jm_x_hat_norm, MAX_B * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_jm_x_err_norm, MAX_B * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_jm_tau,        MAX_B * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_jm_seed_id,    MAX_B * sizeof(int64_t)));
        CUDA_CHECK(cudaMalloc(&d_jm_surv_ids,   (size_t)MAX_B * JM_MAX_SURV * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_jm_surv_ub,    (size_t)MAX_B * JM_MAX_SURV * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_jm_surv_cnt,   MAX_B * sizeof(int)));

        CUDA_CHECK(cudaMalloc(&d_aux_hidden,    MAX_B * 5 * HIDDEN_SIZE * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_df_ctx_h,      MAX_B * HIDDEN_SIZE * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_df_ctx_kv,     MAX_B * 512 * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_df_h,          8 * HIDDEN_SIZE * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_df_res,        8 * HIDDEN_SIZE * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_df_tmp,        8 * HIDDEN_SIZE * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_df_conv_c,     8 * 512 * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_df_qkv,        8 * 2560 * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_df_q,          8 * HIDDEN_SIZE * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_df_kblk,       8 * 256 * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_df_vblk,       8 * 256 * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_df_gu,         8 * 2 * DFLASH_INTER * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_df_act,        8 * DFLASH_INTER * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_df_part_v,     7 * DF_TOPK_BLOCKS * 16 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_df_part_i,     7 * DF_TOPK_BLOCKS * 16 * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_df_cand_v,     7 * 16 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_df_cand_i,     7 * 16 * sizeof(int64_t)));
        CUDA_CHECK(cudaMalloc(&d_df_hproj,      7 * DFLASH_SEL_RANK * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_df_block_ids,  8 * sizeof(int64_t)));
        CUDA_CHECK(cudaMalloc(&d_df_mask_ids,   8 * sizeof(int64_t)));
    }

    void reset_state() {
        int64_t eos2[2] = {PLE_EOS_TOKEN_ID, PLE_EOS_TOKEN_ID};
        CUDA_CHECK(cudaMemcpyAsync(d_ple_prev_ctx, eos2, sizeof(eos2), cudaMemcpyHostToDevice, stream));
        int64_t mask_init[8] = {
            0, DFLASH_MASK_TOKEN_ID, DFLASH_MASK_TOKEN_ID, DFLASH_MASK_TOKEN_ID,
            DFLASH_MASK_TOKEN_ID, DFLASH_MASK_TOKEN_ID, DFLASH_MASK_TOKEN_ID, DFLASH_MASK_TOKEN_ID
        };
        CUDA_CHECK(cudaMemcpyAsync(d_df_mask_ids, mask_init, sizeof(mask_init), cudaMemcpyHostToDevice, stream));
        int zero_pos = 0;
        CUDA_CHECK(cudaMemcpyAsync(d_pos, &zero_pos, sizeof(int), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_pos_commit, &zero_pos, sizeof(int), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_df_num_extra, &zero_pos, sizeof(int), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemsetAsync(d_ple_conv_state, 0, 9 * HC_DIM * sizeof(__nv_bfloat16), stream));
        for (int i = 0; i < 30; ++i) {
            CUDA_CHECK(cudaMemsetAsync(d_gdn_conv_state[i], 0, 3 * GDN_CONV_DIM * sizeof(__nv_bfloat16), stream));
            CUDA_CHECK(cudaMemsetAsync(d_gdn_state[i], 0, 32 * 128 * 128 * sizeof(float), stream));
        }
        if (qsa_sparse && kv_mode != 0) {
            for (int i = 0; i < 10; ++i) {
                CUDA_CHECK(cudaMemsetAsync(d_idx_tail[i], 0, 3 * QSA_INDEX_HEAD_DIM * sizeof(__nv_bfloat16), stream));
            }
        }
        // Zero all self-zeroing Split-K & MoE FP32 accumulators ONCE!
        for (int p = 0; p < 2; ++p) {
            CUDA_CHECK(cudaMemsetAsync(d_hc_down_f32[p], 0, MAX_B * HC_LOWRANK * sizeof(float), stream));
            CUDA_CHECK(cudaMemsetAsync(d_hc_inj_f32[p],  0, MAX_B * HC_COUNT * sizeof(float), stream));
            CUDA_CHECK(cudaMemsetAsync(d_sh_gu_f32[p],   0, MAX_B * 2 * SHARED_INTER * sizeof(float), stream));
            CUDA_CHECK(cudaMemsetAsync(d_sh_gate_f32[p], 0, MAX_B * sizeof(float), stream));
        }
        CUDA_CHECK(cudaMemsetAsync(d_router_f32,  0, MAX_B * NUM_EXPERTS * sizeof(float), stream));
        CUDA_CHECK(cudaMemsetAsync(d_moe_out_f32, 0, MAX_B * HIDDEN_SIZE * sizeof(float), stream));
        CUDA_CHECK(cudaMemsetAsync(d_splitk_f32,  0, MAX_B * 2560 * sizeof(float), stream));
        CUDA_CHECK(cudaMemsetAsync(d_df_cand_i,   0, 7 * 16 * sizeof(int64_t), stream));
        CUDA_CHECK(cudaMemsetAsync(d_done_hc,     0, 9 * sizeof(int), stream));
        CUDA_CHECK(cudaMemsetAsync(d_done_hc_up,  0, 64 * sizeof(int), stream));
        CUDA_CHECK(cudaMemsetAsync(d_done_ba,     0, 4 * sizeof(int), stream));
        CUDA_CHECK(cudaMemsetAsync(d_done_router, 0, 16 * sizeof(int), stream));
        CUDA_CHECK(cudaMemsetAsync(d_done_sh,     0, 17 * sizeof(int), stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    void set_pos_async(int pos) {
        k_set_int<<<1, 1, 0, stream>>>(d_pos, pos);
    }

    template<typename Fn>
    cudaGraphExec_t capture_one(Fn fn) {
        cudaGraph_t g = nullptr;
        cudaGraphExec_t ge = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        fn();
        CUDA_CHECK(cudaStreamEndCapture(stream, &g));
        CUDA_CHECK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
        CUDA_CHECK(cudaGraphDestroy(g));
        return ge;
    }

    void capture_graphs() {
        // 1. B=1 Target Decode Graph
        graph_b1 = capture_one([&]() {
            forward_target<1>(d_tok_in, 1, d_pos, false, false, true);
        });
        // 2. B=8 Target Verify Graph (standalone for profiling)
        graph_b8_verify = capture_one([&]() {
            forward_target<8>(d_df_block_ids, 8, d_pos, true, true, true);
        });
        // 3. DFlash2 Draft Block Graph (standalone for profiling)
        graph_df_draft = capture_one([&]() {
            dflash2_draft_block_dev(d_pos);
        });
        // 4. MEGA-GRAPH: DFlash2 Draft Block + B=8 Target Verify in ONE launch!
        graph_draft_verify = capture_one([&]() {
            dflash2_draft_block_dev(d_pos);
            forward_target<8>(d_df_block_ids, 8, d_pos, true, true, true);
        });
        // 5. Commit-only (for exact ~57us ingest profiling), Commit+StateUpdate, and
        //    WAVE 12+13 ZERO-STALL MEGA-GRAPH:
        //    Because verify is READ-ONLY on GDN/PLE states (3x less L2/GDDR7 traffic!),
        //    in-place state commit for ALL acc=1..8 runs on stream_aux 100% OVERLAPPED
        //    behind [Append Context + Draft Block] on stream -> ZERO visible state-update cost!
        for (int acc = 1; acc <= 8; ++acc) {
            graph_commit_only[acc] = capture_one([&]() {
                dflash2_append_context<8>(acc, d_pos_commit);
            });
            graph_commit_rb[acc] = capture_one([&]() {
                CUDA_CHECK(cudaEventRecord(ev_rb_fork, stream));
                CUDA_CHECK(cudaStreamWaitEvent(stream_aux, ev_rb_fork, 0));
                rollback_states_device_only(acc, stream_aux, true);
                CUDA_CHECK(cudaEventRecord(ev_rb_join, stream_aux));
                dflash2_append_context<8>(acc, d_pos_commit);
                CUDA_CHECK(cudaStreamWaitEvent(stream, ev_rb_join, 0));
            });
            graph_commit_draft_verify[acc] = capture_one([&]() {
                CUDA_CHECK(cudaEventRecord(ev_rb_fork, stream));
                CUDA_CHECK(cudaStreamWaitEvent(stream_aux, ev_rb_fork, 0));
                rollback_states_device_only(acc, stream_aux, true);
                CUDA_CHECK(cudaEventRecord(ev_rb_join, stream_aux));
                dflash2_append_context<8>(acc, d_pos_commit);
                dflash2_draft_block_dev(d_pos);
                CUDA_CHECK(cudaStreamWaitEvent(stream, ev_rb_join, 0));
                forward_target<8>(d_df_block_ids, 8, d_pos, true, true, true, true);
            });
        }
        // 6. Wave 22b: Zero-overhead short-context graphs (total_len <= 2051 -> literal 0.000 ms QSA indexer overhead!)
        if (qsa_sparse && kv_mode != 0) {
            graph_b1_short = capture_one([&]() {
                forward_target<1>(d_tok_in, 1, d_pos, false, false, true, false);
            });
            graph_b8_verify_short = capture_one([&]() {
                forward_target<8>(d_df_block_ids, 8, d_pos, true, true, true, false);
            });
            graph_draft_verify_short = capture_one([&]() {
                dflash2_draft_block_dev(d_pos);
                forward_target<8>(d_df_block_ids, 8, d_pos, true, true, true, false);
            });
            for (int acc = 1; acc <= 8; ++acc) {
                graph_commit_rb_short[acc] = capture_one([&]() {
                    CUDA_CHECK(cudaEventRecord(ev_rb_fork, stream));
                    CUDA_CHECK(cudaStreamWaitEvent(stream_aux, ev_rb_fork, 0));
                    rollback_states_device_only(acc, stream_aux, false);
                    CUDA_CHECK(cudaEventRecord(ev_rb_join, stream_aux));
                    dflash2_append_context<8>(acc, d_pos_commit);
                    CUDA_CHECK(cudaStreamWaitEvent(stream, ev_rb_join, 0));
                });
                graph_commit_draft_verify_short[acc] = capture_one([&]() {
                    CUDA_CHECK(cudaEventRecord(ev_rb_fork, stream));
                    CUDA_CHECK(cudaStreamWaitEvent(stream_aux, ev_rb_fork, 0));
                    rollback_states_device_only(acc, stream_aux, false);
                    CUDA_CHECK(cudaEventRecord(ev_rb_join, stream_aux));
                    dflash2_append_context<8>(acc, d_pos_commit);
                    dflash2_draft_block_dev(d_pos);
                    CUDA_CHECK(cudaStreamWaitEvent(stream, ev_rb_join, 0));
                    forward_target<8>(d_df_block_ids, 8, d_pos, true, true, true, false);
                });
            }
        }
    }

    // Dispatch helper for templated small-B GEMMs (B in 1..8)
    // B_T > 1 uses 4-warp/block SMEM-tiled Blackwell Tensor Cores with Split-K on small M!
    template<int B_T>
    void launch_bf16_gemm(const __nv_bfloat16* X, const __nv_bfloat16* W, __nv_bfloat16* Y, int B, int M, int K) {
        if constexpr (B_T > 1) {
            if (M <= 2560 && (M & 63) == 0 && (K & 255) == 0 && M >= 256) {
                int sk = (M <= 512 && K >= 2048) ? 8 : (K >= 2048 ? 4 : 1);
                if (sk > 1) {
                    k_tc_bf16_gemm_tiled_splitk_b8<<<dim3(M / 64, sk), 128, 0, stream>>>(X, W, d_splitk_f32, B, M, K);
                    k_f32_to_bf16_zero<<<(B * M + 255) / 256, 256, 0, stream>>>(d_splitk_f32, Y, B * M);
                    return;
                }
            }
            if (M >= 256 && (M & 15) == 0 && (K & 31) == 0) {
                k_tc_bf16_gemm_b8<4><<<(M + 63) / 64, 128, 0, stream>>>(X, W, Y, B, M, K, false);
                return;
            }
            k_bf16_gemm_smallb<B_T, 1><<<M, 32, 0, stream>>>(X, W, Y, B, M, K, 1.0f);
        } else {
            int wpb = (M >= 256) ? 4 : 1;
            if (wpb == 4) k_bf16_gemm_smallb<1, 4><<<(M + 3) / 4, 128, 0, stream>>>(X, W, Y, B, M, K, 1.0f);
            else          k_bf16_gemm_smallb<1, 1><<<M, 32, 0, stream>>>(X, W, Y, B, M, K, 1.0f);
        }
    }

    template<int B_T>
    void launch_mxfp8_gemm(const __nv_bfloat16* X, const uint8_t* W, const uint8_t* S, __nv_bfloat16* Y, int B, int M, int K, bool prequant = false) {
        if constexpr (B_T > 1) {
            // Wave 14b: 4.1 KB SMEM 2-warp ZERO-SHUFFLE LDG.128 MXFP8 (lowest L2 traffic!) + fused prequant!
            if (!prequant) {
                k_quant_act_mxfp8<<<dim3(B, K / 128), 128, 0, stream>>>(X, d_x_mxfp8_w, d_x_mxfp8_s, K);
            }
            if (M <= 2560 && K >= 4096) {
                launch_pdl(use_pdl, k_tc_mxfp8_noshfl_b8<true, 512, 2>, dim3((M + 31) / 32, 8), dim3(64), 0, stream,
                    (const uint8_t*)d_x_mxfp8_w, (const uint8_t*)d_x_mxfp8_s, W, S, (__nv_bfloat16*)nullptr, d_splitk_f32, B, M, K
                );
                k_f32_to_bf16_zero<<<(B * M + 255) / 256, 256, 0, stream>>>(d_splitk_f32, Y, B * M);
            } else {
                launch_pdl(use_pdl, k_tc_mxfp8_noshfl_b8<false, 512, 2>, dim3((M + 31) / 32), dim3(64), 0, stream,
                    (const uint8_t*)d_x_mxfp8_w, (const uint8_t*)d_x_mxfp8_s, W, S, Y, (float*)nullptr, B, M, K
                );
            }
        } else {
            int blocks = (M + 3) / 4;
            k_mxfp8_gemv_intl_b1<4><<<blocks, 128, 0, stream>>>(X, W, S, Y, M, K);
        }
    }

    template<int B_T>
    void launch_fp8_gemm(const __nv_bfloat16* X, const uint8_t* W, const float* S, __nv_bfloat16* Y, int B, int M, int K, bool prequant = false) {
        if constexpr (B_T > 1) {
            // Wave 14b: Zero-SplitK intra-block 8-warp on DFlash2 qkv/o (eliminates 10 f32_to_bf16 kernels!) + 2-warp on gu/dn/fc!
            if (!prequant) {
                k_quant_act_mxfp8<<<dim3(B, K / 128), 128, 0, stream>>>(X, d_x_mxfp8_w, d_x_mxfp8_s, K);
            }
            if (M <= 2560 && K == 10240) {
                launch_pdl(use_pdl, k_tc_fp8_noshfl_b8<true, 2048, 2>, dim3((M + 31) / 32, 5), dim3(64), 0, stream,
                    (const uint8_t*)d_x_mxfp8_w, (const uint8_t*)d_x_mxfp8_s, W, S, (__nv_bfloat16*)nullptr, d_splitk_f32, B, M, K
                );
                k_f32_to_bf16_zero<<<(B * M + 255) / 256, 256, 0, stream>>>(d_splitk_f32, Y, B * M);
            } else if (M <= 2560 && K == 6144) {
                launch_pdl(use_pdl, k_tc_fp8_noshfl_b8<true, 1024, 2>, dim3((M + 31) / 32, 6), dim3(64), 0, stream,
                    (const uint8_t*)d_x_mxfp8_w, (const uint8_t*)d_x_mxfp8_s, W, S, (__nv_bfloat16*)nullptr, d_splitk_f32, B, M, K
                );
                k_f32_to_bf16_zero<<<(B * M + 255) / 256, 256, 0, stream>>>(d_splitk_f32, Y, B * M);
            } else if (M >= 2048 && M <= 2560 && K == 2048) {
                launch_pdl(use_pdl, k_tc_fp8_noshfl_kw_b8<false, 2048, 8>, dim3(M / 16), dim3(256), 0, stream,
                    (const uint8_t*)d_x_mxfp8_w, (const uint8_t*)d_x_mxfp8_s, W, S, Y, (float*)nullptr, B, M, K
                );
            } else if (M < 2048 && K == 2048) {
                launch_pdl(use_pdl, k_tc_fp8_noshfl_b8<true, 512, 2>, dim3((M + 31) / 32, 4), dim3(64), 0, stream,
                    (const uint8_t*)d_x_mxfp8_w, (const uint8_t*)d_x_mxfp8_s, W, S, (__nv_bfloat16*)nullptr, d_splitk_f32, B, M, K
                );
                k_f32_to_bf16_zero<<<(B * M + 255) / 256, 256, 0, stream>>>(d_splitk_f32, Y, B * M);
            } else {
                launch_pdl(use_pdl, k_tc_fp8_noshfl_b8<false, 2048, 2>, dim3((M + 31) / 32), dim3(64), 0, stream,
                    (const uint8_t*)d_x_mxfp8_w, (const uint8_t*)d_x_mxfp8_s, W, S, Y, (float*)nullptr, B, M, K
                );
            }
        } else {
            int blocks = (M + 3) / 4;
            k_fp8_rowwise_gemm_smallb<1, 4><<<blocks, 128, 0, stream>>>(X, W, S, Y, B, M, K);
        }
    }

    // Wave 18/21: 16-Split 1-Wave HC W_down+W_inj (2 KB L2 hc_down_fp8!) + PDL Weight-Prefetched
    //             Zero-Split HC W_up+Mix (64-CTA or 128-CTA) with Inline BF16/FP16/MXFP8/NVFP4!
    template<int B_T>
    void run_hc_mix(const HCWeights& hc, int B, bool has_inj, bool quant_x_out = false, bool write_f16 = false, bool quant_nvfp4 = false) {
        if (hc_use_fp8) {
            if (w21_hc_nofence) {
                launch_pdl(use_pdl, k_hc_down_inj_fp8_16split_b8, dim3(has_inj ? 9 : 8, 16), dim3(128), 0, stream,
                    (const uint8_t*)d_hyper_mxfp8_w, (const uint8_t*)d_hyper_mxfp8_s, (const __nv_bfloat16*)d_hyper_norm,
                    (const uint8_t*)hc.down_fp8, (const float*)hc.down_sc,
                    has_inj ? hc.inj : (const __nv_bfloat16*)nullptr,
                    d_hc_down_part32, has_inj ? d_hc_inj_part32 : (float*)nullptr, d_done_hc,
                    d_hc_down_fp8, d_hc_down_sc, has_inj ? d_hc_inj_w : (float*)nullptr, B
                );
                if (quant_x_out) {
                    launch_pdl(use_pdl, k_hc_up_mix_fp8_nosplit_64cta_v4, dim3(HIDDEN_SIZE / 32), dim3(256), 0, stream,
                        (const uint8_t*)d_hc_down_fp8, (const uint8_t*)d_hc_down_sc,
                        (const uint8_t*)hc.up_fp8, (const float*)hc.up_sc,
                        (const __nv_bfloat16*)d_hyper_norm, d_x_in, B,
                        write_f16 ? d_x_f16 : (__half*)nullptr,
                        d_x_mxfp8_w, d_x_mxfp8_s,
                        quant_nvfp4 ? d_x_nvfp4_w : (uint8_t*)nullptr,
                        quant_nvfp4 ? d_x_nvfp4_s : (uint8_t*)nullptr,
                        quant_nvfp4 ? d_x_nvfp4_s2 : (float*)nullptr
                    );
                } else {
                    launch_pdl(use_pdl, k_hc_up_mix_fp8_nosplit_128cta_v4, dim3(HIDDEN_SIZE / 16), dim3(128), 0, stream,
                        (const uint8_t*)d_hc_down_fp8, (const uint8_t*)d_hc_down_sc,
                        (const uint8_t*)hc.up_fp8, (const float*)hc.up_sc,
                        (const __nv_bfloat16*)d_hyper_norm, d_x_in, B,
                        write_f16 ? d_x_f16 : (__half*)nullptr,
                        quant_nvfp4 ? d_x_nvfp4_w : (uint8_t*)nullptr,
                        quant_nvfp4 ? d_x_nvfp4_s : (uint8_t*)nullptr,
                        quant_nvfp4 ? d_x_nvfp4_s2 : (float*)nullptr
                    );
                }
                return;
            }
            if (hc_16split) {
                launch_pdl(use_pdl, k_hc_down_inj_fp8_16split_b8, dim3(has_inj ? 9 : 8, 16), dim3(128), 0, stream,
                    (const uint8_t*)d_hyper_mxfp8_w, (const uint8_t*)d_hyper_mxfp8_s, (const __nv_bfloat16*)d_hyper_norm,
                    (const uint8_t*)hc.down_fp8, (const float*)hc.down_sc,
                    has_inj ? hc.inj : (const __nv_bfloat16*)nullptr,
                    d_hc_down_part32, has_inj ? d_hc_inj_part32 : (float*)nullptr, d_done_hc,
                    d_hc_down_fp8, d_hc_down_sc, has_inj ? d_hc_inj_w : (float*)nullptr, B
                );
            } else {
                launch_pdl(use_pdl, k_hc_down_inj_fp8_lastblk_b8, dim3(has_inj ? 9 : 8, 32), dim3(128), 0, stream,
                    (const uint8_t*)d_hyper_mxfp8_w, (const uint8_t*)d_hyper_mxfp8_s, (const __nv_bfloat16*)d_hyper_norm,
                    (const uint8_t*)hc.down_fp8, (const float*)hc.down_sc,
                    has_inj ? hc.inj : (const __nv_bfloat16*)nullptr,
                    d_hc_down_part32, has_inj ? d_hc_inj_part32 : (float*)nullptr, d_done_hc,
                    d_hc_down_fp8, d_hc_down_sc, has_inj ? d_hc_inj_w : (float*)nullptr, B
                );
            }
            if (hc_up_nosplit && !quant_x_out) {
                launch_pdl(use_pdl, k_hc_up_mix_fp8_nosplit_128cta, dim3(HIDDEN_SIZE / 16), dim3(128), 0, stream,
                    (const uint8_t*)d_hc_down_fp8, (const uint8_t*)d_hc_down_sc,
                    (const uint8_t*)hc.up_fp8, (const float*)hc.up_sc,
                    (const __nv_bfloat16*)d_hyper_norm, d_x_in, B,
                    write_f16 ? d_x_f16 : (__half*)nullptr
                );
            } else {
                launch_pdl(use_pdl, k_hc_up_mix_fp8_lastblk, dim3(HIDDEN_SIZE / 32, 2), dim3(256), 0, stream,
                    (const uint8_t*)d_hc_down_fp8, (const uint8_t*)d_hc_down_sc,
                    (const uint8_t*)hc.up_fp8, (const float*)hc.up_sc,
                    (const __nv_bfloat16*)d_hyper_norm, d_hc_up_part2, d_done_hc_up, d_x_in,
                    quant_x_out ? d_x_mxfp8_w : (uint8_t*)nullptr,
                    quant_x_out ? d_x_mxfp8_s : (uint8_t*)nullptr, B,
                    write_f16 ? d_x_f16 : (__half*)nullptr
                );
            }
        } else {
            launch_pdl(use_pdl, k_hc_down_inj_bf16_lastblk_b8, dim3(has_inj ? 9 : 8, 32), dim3(128), 0, stream,
                (const __nv_bfloat16*)d_hyper_norm, hc.down,
                has_inj ? hc.inj : (const __nv_bfloat16*)nullptr,
                d_hc_down_part32, has_inj ? d_hc_inj_part32 : (float*)nullptr, d_done_hc,
                d_hc_down, has_inj ? d_hc_inj_w : (float*)nullptr, B
            );
            launch_pdl(use_pdl, k_hc_up_mix_bf16_v2, dim3(HIDDEN_SIZE / 32), dim3(256), 0, stream,
                (const __nv_bfloat16*)d_hc_down, hc.up,
                (const __nv_bfloat16*)d_hyper_norm, d_x_in,
                quant_x_out ? d_x_mxfp8_w : (uint8_t*)nullptr,
                quant_x_out ? d_x_mxfp8_s : (uint8_t*)nullptr, B,
                write_f16 ? d_x_f16 : (__half*)nullptr
            );
        }
    }

    // Wave 19/21: Head-Major Multi-precision QSA KV Append & Split-KV FlashDecoding Dispatchers
    void dispatch_qsa_kvappend(
        int qsa_i, const __nv_bfloat16* qkv, const __nv_bfloat16* qn, const __nv_bfloat16* kn,
        __nv_bfloat16* q_rot, __nv_bfloat16* gate, const int* d_sp, int sp_imm, int B
    ) {
        if (kv_mode == 0) {
            k_qsa_qknorm_rope_kvappend_v2<0><<<dim3(B, 18), 256, 0, stream>>>(
                qkv, qn, kn, q_rot, gate, d_k_data[qsa_i], nullptr, d_v_data[qsa_i], nullptr, d_sp, sp_imm, max_seq
            );
        } else if (kv_mode == 1) {
            k_qsa_qknorm_rope_kvappend_v2<1><<<dim3(B, 18), 256, 0, stream>>>(
                qkv, qn, kn, q_rot, gate, d_k_data[qsa_i], d_k_sc[qsa_i], d_v_data[qsa_i], d_v_sc[qsa_i], d_sp, sp_imm, max_seq
            );
        } else {
            k_qsa_qknorm_rope_kvappend_v2<2><<<dim3(B, 18), 256, 0, stream>>>(
                qkv, qn, kn, q_rot, gate, d_k_data[qsa_i], d_k_sc[qsa_i], d_v_data[qsa_i], d_v_sc[qsa_i], d_sp, sp_imm, max_seq
            );
        }
    }

    template<int B_T>
    void dispatch_qsa_splitkv(int qsa_i, int B, const int* d_sp, bool sparse_qsa = true) {
        // Wave 22b: Native Qwen4 QSA Top-2048 Sparse Attention (high-occupancy 510/680-CTA scorer + 64-split KV!)
        if (sparse_qsa && qsa_sparse && kv_mode != 0) {
            constexpr int IDX_SPLITS = (B_T > 1) ? 510 : 680;
            k_qsa_idx_score_fp8tc<B_T><<<dim3(IDX_SPLITS, 1), (B_T > 1) ? 256 : 128, 0, stream>>>(
                d_idx_q_fp8, d_idx_q_sc, d_idx_k_fp8[qsa_i], d_idx_k_sc[qsa_i],
                d_idx_scores, d_idx_hist, d_sp, -1, 0, B, max_groups
            );
            k_qsa_idx_find_cut<<<B, 256, 0, stream>>>(
                d_idx_hist, d_idx_meta, d_idx_topk_g, d_sp, -1, 0, B, false
            );
            k_qsa_idx_collect<<<dim3(64, B), 256, 0, stream>>>(
                d_idx_scores, d_idx_meta, d_idx_topk_g, d_idx_tie_g, d_idx_tie_v,
                d_sp, -1, 0, max_groups
            );
            k_qsa_idx_finalize_top512<<<B, 256, 0, stream>>>(
                d_idx_scores, d_idx_meta, d_idx_topk_g, d_idx_tie_g, d_idx_tie_v,
                d_sp, -1, 0, max_groups
            );
            dim3 sgrid(2, QSA_SPARSE_SPLITS, B);
            if (kv_mode == 1) {
                k_qsa_sparse_splitkv_fp8tc<1><<<sgrid, 128, 0, stream>>>(
                    d_q_rot, d_k_data[qsa_i], d_k_sc[qsa_i], d_v_data[qsa_i], d_v_sc[qsa_i],
                    d_idx_topk_g, d_qsa_split_o, d_qsa_split_ml, d_sp, max_seq
                );
            } else {
                k_qsa_sparse_splitkv_fp8tc<2><<<sgrid, 128, 0, stream>>>(
                    d_q_rot, d_k_data[qsa_i], d_k_sc[qsa_i], d_v_data[qsa_i], d_v_sc[qsa_i],
                    d_idx_topk_g, d_qsa_split_o, d_qsa_split_ml, d_sp, max_seq
                );
            }
            launch_pdl(use_pdl, k_qsa_sparse_reduce_w22, dim3(B, 16), dim3(256), 0, stream,
                (const float*)d_qsa_split_o, (const float2*)d_qsa_split_ml, (const __nv_bfloat16*)d_attn_gate,
                d_core_out,
                (attn_mode != 2) ? d_x_mxfp8_w : (uint8_t*)nullptr,
                (attn_mode != 2) ? d_x_mxfp8_s : (uint8_t*)nullptr,
                (attn_mode == 2 && w21_fused_nvfp4) ? d_x_nvfp4_w : (uint8_t*)nullptr,
                (attn_mode == 2 && w21_fused_nvfp4) ? d_x_nvfp4_s : (uint8_t*)nullptr,
                (attn_mode == 2 && w21_fused_nvfp4) ? d_x_nvfp4_s2 : (float*)nullptr
            );
            return;
        }
        dim3 grid(2, QSA_SPLIT_KV);
        bool use_v2 = (w21_qsa_fp8tc && kv_mode != 0);
        if (use_v2) {
            if (jmeans_attn_margin < 1e6f) {
                if (kv_mode == 1) {
                    k_qsa_seed_bounds<1><<<dim3(2, B), 256, 0, stream>>>(
                        d_q_rot, d_k_data[qsa_i], d_k_sc[qsa_i], d_qsa_seed_m, d_sp, B, max_seq
                    );
                    k_qsa_splitkv_stage1_fp8tc_v2<1, B_T><<<grid, (B_T > 1) ? 256 : 128, 0, stream>>>(
                        d_q_rot, d_k_data[qsa_i], d_k_sc[qsa_i], d_v_data[qsa_i], d_v_sc[qsa_i],
                        d_qsa_seed_m, d_qsa_split_o, d_qsa_split_ml, d_sp, B, max_seq, jmeans_attn_margin
                    );
                } else {
                    k_qsa_seed_bounds<2><<<dim3(2, B), 256, 0, stream>>>(
                        d_q_rot, d_k_data[qsa_i], d_k_sc[qsa_i], d_qsa_seed_m, d_sp, B, max_seq
                    );
                    k_qsa_splitkv_stage1_fp8tc_v2<2, B_T><<<grid, (B_T > 1) ? 256 : 128, 0, stream>>>(
                        d_q_rot, d_k_data[qsa_i], d_k_sc[qsa_i], d_v_data[qsa_i], d_v_sc[qsa_i],
                        d_qsa_seed_m, d_qsa_split_o, d_qsa_split_ml, d_sp, B, max_seq, jmeans_attn_margin
                    );
                }
            } else {
                // Wave 21C Zero-Spill 4-D-Warp 32-Warps/SM Native FP8/INT4 TC Split-KV v3!
                int threads = (B_T > 1) ? 512 : 128;
                if (kv_mode == 1) {
                    k_qsa_splitkv_stage1_fp8tc_v3<1, B_T><<<grid, threads, 0, stream>>>(
                        d_q_rot, d_k_data[qsa_i], d_k_sc[qsa_i], d_v_data[qsa_i], d_v_sc[qsa_i],
                        d_qsa_split_o, d_qsa_split_ml, d_sp, B, max_seq
                    );
                } else {
                    k_qsa_splitkv_stage1_fp8tc_v3<2, B_T><<<grid, threads, 0, stream>>>(
                        d_q_rot, d_k_data[qsa_i], d_k_sc[qsa_i], d_v_data[qsa_i], d_v_sc[qsa_i],
                        d_qsa_split_o, d_qsa_split_ml, d_sp, B, max_seq
                    );
                }
            }
            launch_pdl(use_pdl, k_qsa_splitkv_reduce_w21_dyn<QSA_SPLIT_KV, 32>, dim3(B, 16), dim3(256), 0, stream,
                (const float*)d_qsa_split_o, (const float2*)d_qsa_split_ml, (const __nv_bfloat16*)d_attn_gate,
                d_sp, B, d_core_out,
                (attn_mode != 2) ? d_x_mxfp8_w : (uint8_t*)nullptr,
                (attn_mode != 2) ? d_x_mxfp8_s : (uint8_t*)nullptr,
                (attn_mode == 2 && w21_fused_nvfp4) ? d_x_nvfp4_w : (uint8_t*)nullptr,
                (attn_mode == 2 && w21_fused_nvfp4) ? d_x_nvfp4_s : (uint8_t*)nullptr,
                (attn_mode == 2 && w21_fused_nvfp4) ? d_x_nvfp4_s2 : (float*)nullptr
            );
        } else {
            int threads = (B_T > 1) ? 512 : 128;
            if (kv_mode == 0) {
                k_qsa_splitkv_stage1<0, B_T><<<grid, threads, 0, stream>>>(
                    d_q_rot, d_k_data[qsa_i], nullptr, d_v_data[qsa_i], nullptr,
                    d_qsa_split_o, d_qsa_split_ml, d_sp, B, max_seq
                );
            } else if (kv_mode == 1) {
                k_qsa_splitkv_stage1<1, B_T><<<grid, threads, 0, stream>>>(
                    d_q_rot, d_k_data[qsa_i], d_k_sc[qsa_i], d_v_data[qsa_i], d_v_sc[qsa_i],
                    d_qsa_split_o, d_qsa_split_ml, d_sp, B, max_seq
                );
            } else {
                k_qsa_splitkv_stage1<2, B_T><<<grid, threads, 0, stream>>>(
                    d_q_rot, d_k_data[qsa_i], d_k_sc[qsa_i], d_v_data[qsa_i], d_v_sc[qsa_i],
                    d_qsa_split_o, d_qsa_split_ml, d_sp, B, max_seq
                );
            }
            launch_pdl(use_pdl, k_qsa_splitkv_reduce_w21_dyn<QSA_SPLIT_KV, 16>, dim3(B, 16), dim3(256), 0, stream,
                (const float*)d_qsa_split_o, (const float2*)d_qsa_split_ml, (const __nv_bfloat16*)d_attn_gate,
                d_sp, B, d_core_out,
                (attn_mode != 2) ? d_x_mxfp8_w : (uint8_t*)nullptr,
                (attn_mode != 2) ? d_x_mxfp8_s : (uint8_t*)nullptr,
                (attn_mode == 2 && w21_fused_nvfp4) ? d_x_nvfp4_w : (uint8_t*)nullptr,
                (attn_mode == 2 && w21_fused_nvfp4) ? d_x_nvfp4_s : (uint8_t*)nullptr,
                (attn_mode == 2 && w21_fused_nvfp4) ? d_x_nvfp4_s2 : (float*)nullptr
            );
        }
    }

    void dispatch_pf_qsa_attn(int qsa_i, const TargetLayerWeights& lw, int start_pos, int C, uint8_t* mxfp8_w, uint8_t* mxfp8_s) {
        // Wave 22: Always update QSA indexer K cache & tail during prefill; run sparse attention past 2,051 tokens!
        if (qsa_sparse && kv_mode != 0) {
            auto align256 = [](size_t x) -> size_t { return (x + 255ULL) & ~255ULL; };
            uint8_t* base = reinterpret_cast<uint8_t*>(d_pf_moe_part8); // 100% idle during QSA prefill!
            const size_t total_cap = (size_t)pf_max_c * TOP_K * HIDDEN_SIZE * sizeof(float);
            size_t off = 0;
            auto carve = [&](size_t bytes) -> void* {
                void* p = base + off;
                off += align256(bytes);
                return p;
            };
            const int n_qblk = (C + 15) / 16;
            auto* pf_idx_qk     = static_cast<__nv_bfloat16*>(carve((size_t)C * 640 * sizeof(__nv_bfloat16)));
            auto* pf_idx_q_fp8  = static_cast<uint8_t*>(carve((size_t)C * 4 * QSA_INDEX_HEAD_DIM * sizeof(uint8_t)));
            auto* pf_idx_q_sc   = static_cast<float*>(carve((size_t)C * 4 * sizeof(float)));
            auto* pf_idx_topk_g = static_cast<int*>(carve((size_t)C * QSA_GROUP_BUDGET * sizeof(int)));
            auto* pf_union_g    = static_cast<int*>(carve((size_t)n_qblk * QSA_PF_UNION_CAP * sizeof(int)));
            auto* pf_union_m    = static_cast<uint16_t*>(carve((size_t)n_qblk * QSA_PF_UNION_CAP * sizeof(uint16_t)));
            auto* pf_union_cnt  = static_cast<int*>(carve((size_t)n_qblk * sizeof(int)));

            // 1. Project idx_qk [C, 640], normalize+RoPE Q_idx, compress group-4 K_idx -> FP8 cache, update tail!
            k_pf_bf16_gemm<<<dim3((C + 63) / 64, 640 / 32), 128, 0, stream>>>(
                d_pf_x_in, lw.idx_qk, pf_idx_qk, C, 640, HIDDEN_SIZE
            );
            k_qsa_idx_norm_rope_compress<<<dim3(C, 5), 128, 0, stream>>>(
                pf_idx_qk, lw.idx_qn, lw.idx_kn, d_idx_tail[qsa_i],
                pf_idx_q_fp8, pf_idx_q_sc, d_idx_k_fp8[qsa_i], d_idx_k_sc[qsa_i],
                nullptr, nullptr, nullptr, nullptr, start_pos, C
            );
            k_qsa_idx_update_tail<<<1, 128, 0, stream>>>(
                pf_idx_qk + 512, d_idx_tail[qsa_i], nullptr, start_pos, C, 640
            );

            // 2. Past 2,051 tokens: exact mini-batched Top-512 selection + 16-way union + sparse FP8/INT4 TC!
            if (start_pos + C > QSA_TOKEN_BUDGET + 3) {
                const int score_stride = std::min(max_groups, (((start_pos + C + 3) >> 2) + 31) & ~31);
                const size_t per_q_bytes = (size_t)QSA_IDX_BINS * sizeof(int) + 4 * sizeof(int)
                                         + (size_t)QSA_IDX_TIE_CAP * (sizeof(int) + sizeof(float))
                                         + (size_t)score_stride * sizeof(float) + 1024;
                const size_t avail = (total_cap > off) ? (total_cap - off) : 0;
                int mb_cap = std::min(QSA_PF_IDX_MBATCH, (int)(avail / per_q_bytes) & ~31);
                if (mb_cap < 32) mb_cap = 32;

                auto* pf_idx_hist   = static_cast<int*>(carve((size_t)mb_cap * QSA_IDX_BINS * sizeof(int)));
                auto* pf_idx_meta   = static_cast<int*>(carve((size_t)mb_cap * 4 * sizeof(int)));
                auto* pf_idx_tie_g  = static_cast<int*>(carve((size_t)mb_cap * QSA_IDX_TIE_CAP * sizeof(int)));
                auto* pf_idx_tie_v  = static_cast<float*>(carve((size_t)mb_cap * QSA_IDX_TIE_CAP * sizeof(float)));
                auto* pf_idx_scores = static_cast<float*>(carve((size_t)mb_cap * score_stride * sizeof(float)));

                for (int q_off = 0; q_off < C; q_off += mb_cap) {
                    const int mb = std::min(mb_cap, C - q_off);
                    CUDA_CHECK(cudaMemsetAsync(pf_idx_hist, 0, (size_t)mb * QSA_IDX_BINS * sizeof(int), stream));
                    CUDA_CHECK(cudaMemsetAsync(pf_idx_meta, 0, (size_t)mb * 4 * sizeof(int), stream));
                    k_pf_qsa_idx_score_q32<<<dim3(170, (mb + 31) / 32), 256, 0, stream>>>(
                        pf_idx_q_fp8, pf_idx_q_sc, d_idx_k_fp8[qsa_i], d_idx_k_sc[qsa_i],
                        pf_idx_scores, pf_idx_hist, start_pos, q_off, mb, score_stride
                    );
                    k_qsa_idx_find_cut<<<mb, 256, 0, stream>>>(
                        pf_idx_hist, pf_idx_meta, pf_idx_topk_g + (size_t)q_off * QSA_GROUP_BUDGET,
                        nullptr, start_pos, q_off, mb, true
                    );
                    k_qsa_idx_collect<<<dim3(64, mb), 256, 0, stream>>>(
                        pf_idx_scores, pf_idx_meta, pf_idx_topk_g + (size_t)q_off * QSA_GROUP_BUDGET,
                        pf_idx_tie_g, pf_idx_tie_v, nullptr, start_pos, q_off, score_stride
                    );
                    k_qsa_idx_finalize_top512<<<mb, 256, 0, stream>>>(
                        pf_idx_scores, pf_idx_meta, pf_idx_topk_g + (size_t)q_off * QSA_GROUP_BUDGET,
                        pf_idx_tie_g, pf_idx_tie_v, nullptr, start_pos, q_off, score_stride
                    );
                }
                k_pf_qsa_build_union16<<<(n_qblk + 3) / 4, 128, 0, stream>>>(
                    pf_idx_topk_g, pf_union_g, pf_union_m, pf_union_cnt, C, n_qblk
                );
                dim3 sgrid(n_qblk, 2);
                if (kv_mode == 1) {
                    k_pf_qsa_attn_fp8tc_sparse<1><<<sgrid, 512, 0, stream>>>(
                        d_pf_q_rot, d_pf_attn_gate, d_k_data[qsa_i], d_k_sc[qsa_i], d_v_data[qsa_i], d_v_sc[qsa_i],
                        pf_union_g, pf_union_m, pf_union_cnt, d_pf_core_out, start_pos, C, max_seq, mxfp8_w, mxfp8_s
                    );
                } else {
                    k_pf_qsa_attn_fp8tc_sparse<2><<<sgrid, 512, 0, stream>>>(
                        d_pf_q_rot, d_pf_attn_gate, d_k_data[qsa_i], d_k_sc[qsa_i], d_v_data[qsa_i], d_v_sc[qsa_i],
                        pf_union_g, pf_union_m, pf_union_cnt, d_pf_core_out, start_pos, C, max_seq, mxfp8_w, mxfp8_s
                    );
                }
                return;
            }
        }
        if (kv_mode == 0) {
            dim3 grid((C + 7) / 8, 2);
            k_pf_qsa_attn<0><<<grid, 512, 0, stream>>>(
                d_pf_q_rot, d_pf_attn_gate, d_k_data[qsa_i], nullptr, d_v_data[qsa_i], nullptr,
                d_pf_core_out, start_pos, C, max_seq, mxfp8_w, mxfp8_s
            );
        } else if (kv_mode == 1) {
            dim3 grid((C + 15) / 16, 2);
            k_pf_qsa_attn_fp8tc<1><<<grid, 512, 0, stream>>>(
                d_pf_q_rot, d_pf_attn_gate, d_k_data[qsa_i], d_k_sc[qsa_i], d_v_data[qsa_i], d_v_sc[qsa_i],
                d_pf_core_out, start_pos, C, max_seq, mxfp8_w, mxfp8_s
            );
        } else {
            dim3 grid((C + 15) / 16, 2);
            k_pf_qsa_attn_fp8tc<2><<<grid, 512, 0, stream>>>(
                d_pf_q_rot, d_pf_attn_gate, d_k_data[qsa_i], d_k_sc[qsa_i], d_v_data[qsa_i], d_v_sc[qsa_i],
                d_pf_core_out, start_pos, C, max_seq, mxfp8_w, mxfp8_s
            );
        }
    }

    void dispatch_pf_gdn_conv1d_silu(int gdn_i, const TargetLayerWeights& lw, int C) {
        if (C < 64 || !w21_pf_v2) {
            k_pf_gdn_conv1d_silu<<<GDN_CONV_DIM / 256, 256, 0, stream>>>(
                d_pf_qkvz, lw.gdn_conv, d_gdn_conv_state[gdn_i], C
            );
            return;
        }
        const int n_chunks = (C + 63) / 64;
        // Zero-VRAM-cost alias onto idle d_pf_moe_part8 (<= 2.11 MiB vs 168 MiB buffer!)
        __nv_bfloat16* halo = reinterpret_cast<__nv_bfloat16*>(d_pf_moe_part8);
        k_pf_gdn_conv1d_save_halo<<<dim3(GDN_CONV_DIM / 1024, n_chunks + 1), 128, 0, stream>>>(
            d_pf_qkvz, d_gdn_conv_state[gdn_i], halo, C, n_chunks
        );
        k_pf_gdn_conv1d_silu_par<<<dim3(GDN_CONV_DIM / 256, n_chunks), 128, 0, stream>>>(
            d_pf_qkvz, lw.gdn_conv, halo, d_gdn_conv_state[gdn_i], C, n_chunks
        );
    }

    void dispatch_pf_gdn_wy(int gdn_i, const TargetLayerWeights& lw, int C) {
        if (C < 64) {
            k_pf_gdn_recurrent<<<dim3(32, 16), 128, 0, stream>>>(
                d_pf_qkvz, d_pf_ba, lw.gdn_neg_A, lw.gdn_dt_bias, d_gdn_state[gdn_i], d_pf_core_out, C
            );
            return;
        }
        const int n_chunks = (C + 63) / 64;
        const int C_pad    = n_chunks * 64;
        // Zero-VRAM-cost alias onto d_pf_moe_part8 (36.8 KB/tok <= 65.5 KB/tok, completely idle during GDN!)
        __nv_bfloat16* wy_W  = reinterpret_cast<__nv_bfloat16*>(d_pf_moe_part8);
        __nv_bfloat16* wy_Ut = wy_W  + (size_t)32 * C_pad * 128;
        __nv_bfloat16* wy_Qs = wy_Ut + (size_t)32 * C_pad * 128;
        __nv_bfloat16* wy_Ks = wy_Qs + (size_t)32 * C_pad * 128;
        __nv_bfloat16* wy_Mq = wy_Ks + (size_t)32 * C_pad * 128;
        float*         wy_Gl = reinterpret_cast<float*>(wy_Mq + (size_t)32 * n_chunks * 64 * 64);

        if (w21_pf_v2) {
            k_pf_gdn_wy_prep_v2<<<dim3(32, n_chunks), 128, 0, stream>>>(
                d_pf_qkvz, d_pf_ba, lw.gdn_neg_A, lw.gdn_dt_bias,
                wy_W, wy_Ut, wy_Qs, wy_Ks, wy_Mq, wy_Gl, C, C_pad, n_chunks
            );
            k_pf_gdn_wy_state_and_out_v2<<<dim3(32, 4), 256, 0, stream>>>(
                wy_W, wy_Ut, wy_Qs, wy_Ks, wy_Mq, wy_Gl, d_gdn_state[gdn_i], d_pf_core_out, C, C_pad, n_chunks
            );
        } else {
            k_pf_gdn_wy_prep<<<dim3(32, n_chunks), 128, 0, stream>>>(
                d_pf_qkvz, d_pf_ba, lw.gdn_neg_A, lw.gdn_dt_bias,
                wy_W, wy_Ut, wy_Qs, wy_Ks, wy_Mq, wy_Gl, C, C_pad, n_chunks
            );
            k_pf_gdn_wy_state_and_out<<<dim3(32, 8), 128, 0, stream>>>(
                wy_W, wy_Ut, wy_Qs, wy_Ks, wy_Mq, wy_Gl, d_gdn_state[gdn_i], d_pf_core_out, C, C_pad, n_chunks
            );
        }
    }

    void dispatch_pf_fp8_gemm(
        const uint8_t* X_fp8, const uint8_t* X_sc, const uint8_t* W_intl, const float* W_sc,
        __nv_bfloat16* Y, int C, int M, int K
    ) {
        if (M >= 512 && C >= 128) {
            k_pf_fp8_gemm_64x128<<<dim3((C + 127) / 128, (M + 63) / 64), 256, 0, stream>>>(
                X_fp8, X_sc, W_intl, W_sc, Y, C, M, K
            );
        } else {
            k_pf_fp8_gemm<<<dim3((C + 63) / 64, M / 32), 128, 0, stream>>>(
                X_fp8, X_sc, W_intl, W_sc, Y, C, M, K
            );
        }
    }

    void dispatch_pf_mxfp8_gemm(
        const uint8_t* X_fp8, const uint8_t* X_sc, const uint8_t* W_intl, const uint8_t* W_sc,
        __nv_bfloat16* Y, int C, int M, int K
    ) {
        if (M >= 512 && C >= 128) {
            k_pf_mxfp8_gemm_64x128<<<dim3((C + 127) / 128, (M + 63) / 64), 256, 0, stream>>>(
                X_fp8, X_sc, W_intl, W_sc, Y, C, M, K
            );
        } else {
            k_pf_mxfp8_gemm<<<dim3((C + 63) / 64, M / 32), 128, 0, stream>>>(
                X_fp8, X_sc, W_intl, W_sc, Y, C, M, K
            );
        }
    }

    void dispatch_pf_mxfp6_gemm(
        const uint8_t* X_fp8, const uint8_t* X_sc,
        const uint8_t* W_lo4, const uint8_t* W_hi2, const uint8_t* W_sc,
        __nv_bfloat16* Y, int C, int M, int K
    ) {
        if (M >= 512 && C >= 128) {
            k_pf_mxfp6_gemm_64x128<<<dim3((C + 127) / 128, (M + 63) / 64), 256, 0, stream>>>(
                X_fp8, X_sc, W_lo4, W_hi2, W_sc, Y, C, M, K
            );
        } else {
            k_pf_mxfp6_gemm<<<dim3((C + 63) / 64, M / 32), 128, 0, stream>>>(
                X_fp8, X_sc, W_lo4, W_hi2, W_sc, Y, C, M, K
            );
        }
    }

    void dispatch_pf_nvfp4_gemm(
        const uint8_t* X_fp4, const uint8_t* X_sc, const float* X_s2,
        const uint8_t* W_fp4, const uint8_t* W_sc, const float* W_s2,
        __nv_bfloat16* Y, int C, int M, int K
    ) {
        if (M >= 512 && C >= 128) {
            k_pf_nvfp4_gemm_64x128<<<dim3((C + 127) / 128, (M + 63) / 64), 256, 0, stream>>>(
                X_fp4, X_sc, X_s2, W_fp4, W_sc, W_s2, Y, C, M, K
            );
        } else {
            k_pf_nvfp4_gemm<<<dim3((C + 63) / 64, M / 32), 128, 0, stream>>>(
                X_fp4, X_sc, X_s2, W_fp4, W_sc, W_s2, Y, C, M, K
            );
        }
    }

    void dispatch_dflash_sliding_attn(int l, const int* d_ctx_len, uint8_t* mxfp8_w, uint8_t* mxfp8_s, bool pdl) {
        launch_pdl(pdl, k_dflash_sliding_attn_tc_splitkv, dim3(2, DF_SPLIT_KV), dim3(256), 0, stream,
            (const __nv_bfloat16*)d_df_q, (const __nv_bfloat16*)d_df_k_cache[l], (const __nv_bfloat16*)d_df_v_cache[l],
            (const __nv_bfloat16*)d_df_kblk, (const __nv_bfloat16*)d_df_vblk,
            d_df_split_o, d_df_split_ml, d_ctx_len
        );
        launch_pdl(pdl, k_dflash_sliding_attn_reduce, dim3(8, 16), dim3(128), 0, stream,
            (const float*)d_df_split_o, (const float2*)d_df_split_ml, d_df_tmp, mxfp8_w, mxfp8_s
        );
    }

    void run_pf_hc_mix(const HCWeights& hc, int C, bool has_inj, bool quant_x_out, bool write_f16) {
        int n_tiles = (C + 63) / 64;
        if (hc_use_fp8) {
            dispatch_pf_fp8_gemm(
                d_pf_hyper_mxfp8_w, d_pf_hyper_mxfp8_s, hc.down_fp8, hc.down_sc,
                d_pf_hc_down, C, HC_LOWRANK, HC_DIM
            );
        } else {
            k_pf_bf16_gemm<<<dim3(n_tiles, HC_LOWRANK / 32), 128, 0, stream>>>(
                d_pf_hyper_norm, hc.down, d_pf_hc_down, C, HC_LOWRANK, HC_DIM
            );
        }
        k_pf_hc_inj_and_quant_down<<<C, 256, 0, stream>>>(
            d_pf_hyper_norm, has_inj ? hc.inj : nullptr, d_pf_hc_down,
            has_inj ? d_pf_hc_inj_w : nullptr,
            hc_use_fp8 ? d_pf_hc_down_fp8 : nullptr,
            hc_use_fp8 ? d_pf_hc_down_sc : nullptr
        );
        if (hc_use_fp8) {
            dispatch_pf_fp8_gemm(
                d_pf_hc_down_fp8, d_pf_hc_down_sc, hc.up_fp8, hc.up_sc,
                d_pf_hc_up, C, HC_DIM, HC_LOWRANK
            );
        } else {
            k_pf_bf16_gemm<<<dim3(n_tiles, HC_DIM / 32), 128, 0, stream>>>(
                d_pf_hc_down, hc.up, d_pf_hc_up, C, HC_DIM, HC_LOWRANK
            );
        }
        k_pf_hc_up_mix<<<dim3(C, HIDDEN_SIZE / 256), 256, 0, stream>>>(
            d_pf_hc_up, d_pf_hyper_norm, d_pf_x_in,
            quant_x_out ? d_pf_x_mxfp8_w : nullptr,
            quant_x_out ? d_pf_x_mxfp8_s : nullptr,
            write_f16   ? d_pf_x_f16     : nullptr
        );
    }

    // Wave 19: Fast Batched Chunked Prefill (C <= pf_max_c: 18k-25k+ tok/s!)
    void forward_prefill_chunk(
        const int64_t* h_tokens, int C, int start_pos, int64_t ple_a, int64_t ple_b,
        bool capture_aux, bool run_lm_head
    ) {
        const int n_tiles = (C + 63) / 64;
        CUDA_CHECK(cudaMemcpyAsync(d_pf_tok, h_tokens, (size_t)C * sizeof(int64_t), cudaMemcpyHostToDevice, stream));
        k_set_i64x2<<<1, 1, 0, stream>>>(d_ple_prev_ctx, ple_a, ple_b);

        k_embed_and_widen<<<dim3(C, 8), 256, 0, stream>>>(d_pf_tok, embed_tokens, d_pf_hyper, nullptr, nullptr);
        k_grouped_rmsnorm_2048<<<dim3(C, 4), 256, 0, stream>>>(
            d_pf_hyper, layers[0].ahc.norm, d_pf_hyper_norm,
            hc_use_fp8 ? d_pf_hyper_mxfp8_w : nullptr,
            hc_use_fp8 ? d_pf_hyper_mxfp8_s : nullptr
        );

        int gdn_i = 0, qsa_i = 0;
        for (int l = 0; l < NUM_LAYERS; ++l) {
            const auto& lw = layers[l];

            if (l == PLE_LAYER_IDX) {
                // Zero-VRAM-cost aliased PLE scratch (unused until after PLE!)
                __nv_bfloat16* ple_emb = d_pf_block_out;
                __nv_bfloat16* ple_v   = d_pf_x_in;
                __nv_bfloat16* ple_k   = d_pf_hc_up;
                __nv_bfloat16* ple_kn  = d_pf_qkvz;
                __nv_bfloat16* ple_qn  = reinterpret_cast<__nv_bfloat16*>(d_pf_moe_part8);
                __nv_bfloat16* ple_gv  = ple_qn + (size_t)pf_max_c * HC_DIM;
                __nv_bfloat16* ple_gvn = ple_gv + (size_t)pf_max_c * HC_DIM;

                k_ple_uva_hash_and_gather<<<dim3(C, PLE_NGRAM_HEADS), PLE_HEAD_DIM, 0, stream>>>(
                    d_pf_tok, d_ple_prev_ctx, ple_mult, ple_offs, ple_vsizes,
                    ple_host.d_ptr, ple_wscale, ple_emb, C
                );
                k_pf_bf16_gemm<<<dim3(n_tiles, HC_DIM / 32), 128, 0, stream>>>(
                    ple_emb, ple_key_proj, ple_k, C, HC_DIM, PLE_EMBED_DIM
                );
                k_pf_bf16_gemm<<<dim3(n_tiles, HIDDEN_SIZE / 32), 128, 0, stream>>>(
                    ple_emb, ple_val_proj, ple_v, C, HIDDEN_SIZE, PLE_EMBED_DIM
                );
                k_grouped_rmsnorm_2048<<<dim3(C, 4), 256, 0, stream>>>(ple_k, ple_norm_k, ple_kn);
                k_grouped_rmsnorm_2048<<<dim3(C, 4), 256, 0, stream>>>(d_pf_hyper, ple_norm_q, ple_qn);
                k_ple_gate_streams<<<dim3(C, 4), 256, 0, stream>>>(ple_kn, ple_qn, ple_v, ple_norm_c, ple_gv, ple_gvn);
                k_pf_ple_dilated_conv_add<<<HC_DIM / 256, 256, 0, stream>>>(
                    d_pf_hyper, ple_gv, ple_gvn, ple_conv1d, d_ple_conv_state, C
                );
                k_grouped_rmsnorm_2048<<<dim3(C, 4), 256, 0, stream>>>(
                    d_pf_hyper, lw.ahc.norm, d_pf_hyper_norm,
                    hc_use_fp8 ? d_pf_hyper_mxfp8_w : nullptr,
                    hc_use_fp8 ? d_pf_hyper_mxfp8_s : nullptr
                );
            }

            run_pf_hc_mix(lw.ahc, C, true, attn_mode != 2, false);

            if (capture_aux) {
                for (int slot = 0; slot < 5; ++slot) {
                    if (l == DFLASH_TARGET_LAYERS[slot]) {
                        CUDA_CHECK(cudaMemcpy2DAsync(
                            d_pf_aux_hidden + slot * HIDDEN_SIZE, 5 * HIDDEN_SIZE * sizeof(__nv_bfloat16),
                            d_pf_x_in, HIDDEN_SIZE * sizeof(__nv_bfloat16),
                            HIDDEN_SIZE * sizeof(__nv_bfloat16), C,
                            cudaMemcpyDeviceToDevice, stream
                        ));
                    }
                }
            }

            if (attn_mode == 2) {
                k_quantize_bf16_to_nvfp4_intl<<<C, 128, 0, stream>>>(
                    d_pf_x_in, d_pf_x_nvfp4_w, d_pf_x_nvfp4_s, d_pf_x_nvfp4_s2, C, HIDDEN_SIZE
                );
            }

            if (!lw.is_full_attn) {
                if (attn_mode == 1) {
                    dispatch_pf_mxfp6_gemm(
                        d_pf_x_mxfp8_w, d_pf_x_mxfp8_s, lw.qkv_fp6_lo4, lw.qkv_fp6_hi2, lw.qkv_fp6_sc,
                        d_pf_qkvz, C, 12288, HIDDEN_SIZE
                    );
                } else if (attn_mode == 2) {
                    dispatch_pf_nvfp4_gemm(
                        d_pf_x_nvfp4_w, d_pf_x_nvfp4_s, d_pf_x_nvfp4_s2,
                        lw.qkv_fp4_w, lw.qkv_fp4_s, lw.qkv_fp4_s2, d_pf_qkvz, C, 12288, HIDDEN_SIZE
                    );
                } else {
                    dispatch_pf_mxfp8_gemm(
                        d_pf_x_mxfp8_w, d_pf_x_mxfp8_s, lw.gdn_qkvz_w, lw.gdn_qkvz_s,
                        d_pf_qkvz, C, 12288, HIDDEN_SIZE
                    );
                }
                k_pf_bf16_gemm<<<dim3(n_tiles, 64 / 32), 128, 0, stream>>>(
                    d_pf_x_in, lw.gdn_ba_w, d_pf_ba, C, 64, HIDDEN_SIZE
                );
                dispatch_pf_gdn_conv1d_silu(gdn_i, lw, C);
                dispatch_pf_gdn_wy(gdn_i, lw, C);
                k_gdn_rmsnorm_gated<<<dim3(C, 32), 128, 0, stream>>>(
                    d_pf_core_out, d_pf_qkvz, lw.gdn_norm,
                    (attn_mode != 2) ? d_pf_x_mxfp8_w : nullptr,
                    (attn_mode != 2) ? d_pf_x_mxfp8_s : nullptr,
                    nullptr
                );
                if (attn_mode == 1) {
                    dispatch_pf_mxfp6_gemm(
                        d_pf_x_mxfp8_w, d_pf_x_mxfp8_s, lw.out_fp6_lo4, lw.out_fp6_hi2, lw.out_fp6_sc,
                        d_pf_block_out, C, HIDDEN_SIZE, GDN_VAL_DIM
                    );
                } else if (attn_mode == 2) {
                    k_quantize_bf16_to_nvfp4_intl<<<C, 128, 0, stream>>>(
                        d_pf_core_out, d_pf_x_nvfp4_w, d_pf_x_nvfp4_s, d_pf_x_nvfp4_s2, C, GDN_VAL_DIM
                    );
                    dispatch_pf_nvfp4_gemm(
                        d_pf_x_nvfp4_w, d_pf_x_nvfp4_s, d_pf_x_nvfp4_s2,
                        lw.out_fp4_w, lw.out_fp4_s, lw.out_fp4_s2, d_pf_block_out, C, HIDDEN_SIZE, GDN_VAL_DIM
                    );
                } else {
                    dispatch_pf_mxfp8_gemm(
                        d_pf_x_mxfp8_w, d_pf_x_mxfp8_s, lw.gdn_out_w, lw.gdn_out_s,
                        d_pf_block_out, C, HIDDEN_SIZE, GDN_VAL_DIM
                    );
                }
                gdn_i++;
            } else {
                if (attn_mode == 1) {
                    dispatch_pf_mxfp6_gemm(
                        d_pf_x_mxfp8_w, d_pf_x_mxfp8_s, lw.qkv_fp6_lo4, lw.qkv_fp6_hi2, lw.qkv_fp6_sc,
                        d_pf_qkvz, C, 9216, HIDDEN_SIZE
                    );
                } else if (attn_mode == 2) {
                    dispatch_pf_nvfp4_gemm(
                        d_pf_x_nvfp4_w, d_pf_x_nvfp4_s, d_pf_x_nvfp4_s2,
                        lw.qkv_fp4_w, lw.qkv_fp4_s, lw.qkv_fp4_s2, d_pf_qkvz, C, 9216, HIDDEN_SIZE
                    );
                } else {
                    dispatch_pf_mxfp8_gemm(
                        d_pf_x_mxfp8_w, d_pf_x_mxfp8_s, lw.attn_qkv_w, lw.attn_qkv_s,
                        d_pf_qkvz, C, 9216, HIDDEN_SIZE
                    );
                }
                dispatch_qsa_kvappend(
                    qsa_i, d_pf_qkvz, lw.attn_q_norm, lw.attn_k_norm,
                    d_pf_q_rot, d_pf_attn_gate, nullptr, start_pos, C
                );
                dispatch_pf_qsa_attn(
                    qsa_i, lw, start_pos, C,
                    (attn_mode != 2) ? d_pf_x_mxfp8_w : nullptr,
                    (attn_mode != 2) ? d_pf_x_mxfp8_s : nullptr
                );
                if (attn_mode == 1) {
                    dispatch_pf_mxfp6_gemm(
                        d_pf_x_mxfp8_w, d_pf_x_mxfp8_s, lw.out_fp6_lo4, lw.out_fp6_hi2, lw.out_fp6_sc,
                        d_pf_block_out, C, HIDDEN_SIZE, ATTN_Q_DIM
                    );
                } else if (attn_mode == 2) {
                    k_quantize_bf16_to_nvfp4_intl<<<C, 128, 0, stream>>>(
                        d_pf_core_out, d_pf_x_nvfp4_w, d_pf_x_nvfp4_s, d_pf_x_nvfp4_s2, C, ATTN_Q_DIM
                    );
                    dispatch_pf_nvfp4_gemm(
                        d_pf_x_nvfp4_w, d_pf_x_nvfp4_s, d_pf_x_nvfp4_s2,
                        lw.out_fp4_w, lw.out_fp4_s, lw.out_fp4_s2, d_pf_block_out, C, HIDDEN_SIZE, ATTN_Q_DIM
                    );
                } else {
                    dispatch_pf_mxfp8_gemm(
                        d_pf_x_mxfp8_w, d_pf_x_mxfp8_s, lw.attn_o_w, lw.attn_o_s,
                        d_pf_block_out, C, HIDDEN_SIZE, ATTN_Q_DIM
                    );
                }
                qsa_i++;
            }

            k_pf_hc_combine_and_norm<<<dim3(C, 4), 256, 0, stream>>>(
                d_pf_hyper, d_pf_block_out, nullptr, nullptr, nullptr, d_pf_hc_inj_w,
                lw.mhc.norm, d_pf_hyper_norm,
                hc_use_fp8 ? d_pf_hyper_mxfp8_w : nullptr,
                hc_use_fp8 ? d_pf_hyper_mxfp8_s : nullptr
            );

            bool pf_use_w4a4 = moe_w4a4;
            run_pf_hc_mix(lw.mhc, C, true, shared_mode != 0, !pf_use_w4a4);

            const __nv_bfloat16* next_nw = nullptr;
            if (l + 1 < NUM_LAYERS) {
                next_nw = (l + 1 == PLE_LAYER_IDX) ? nullptr : layers[l + 1].ahc.norm;
            } else {
                next_nw = hc_mixer.norm;
            }

            // Shared Expert
            if (shared_mode == 2) {
                dispatch_pf_mxfp8_gemm(
                    d_pf_x_mxfp8_w, d_pf_x_mxfp8_s, lw.sh_gu_mxfp8_w, lw.sh_gu_mxfp8_s,
                    d_pf_sh_gu, C, 2 * SHARED_INTER, HIDDEN_SIZE
                );
            } else if (shared_mode == 1) {
                dispatch_pf_fp8_gemm(
                    d_pf_x_mxfp8_w, d_pf_x_mxfp8_s, lw.sh_gu_fp8, lw.sh_gu_sc,
                    d_pf_sh_gu, C, 2 * SHARED_INTER, HIDDEN_SIZE
                );
            } else {
                k_pf_bf16_gemm<<<dim3(n_tiles, (2 * SHARED_INTER) / 32), 128, 0, stream>>>(
                    d_pf_x_in, lw.sh_gu, d_pf_sh_gu, C, 2 * SHARED_INTER, HIDDEN_SIZE
                );
            }
            k_pf_sh_swiglu_and_gate<<<C, SHARED_INTER, 0, stream>>>(
                d_pf_sh_gu, d_pf_x_in, lw.sh_gate, d_pf_sh_inter,
                (shared_mode != 0) ? d_pf_sh_inter_fp8 : nullptr,
                (shared_mode != 0) ? d_pf_sh_inter_sc  : nullptr,
                d_pf_sh_gate_sig
            );
            if (shared_mode == 2) {
                dispatch_pf_mxfp8_gemm(
                    d_pf_sh_inter_fp8, d_pf_sh_inter_sc, lw.sh_down_mxfp8_w, lw.sh_down_mxfp8_s,
                    d_pf_sh_out, C, HIDDEN_SIZE, SHARED_INTER
                );
            } else if (shared_mode == 1) {
                dispatch_pf_fp8_gemm(
                    d_pf_sh_inter_fp8, d_pf_sh_inter_sc, lw.sh_down_fp8, lw.sh_down_sc,
                    d_pf_sh_out, C, HIDDEN_SIZE, SHARED_INTER
                );
            } else {
                k_pf_bf16_gemm<<<dim3(n_tiles, HIDDEN_SIZE / 32), 128, 0, stream>>>(
                    d_pf_sh_inter, lw.sh_down, d_pf_sh_out, C, HIDDEN_SIZE, SHARED_INTER
                );
            }

            // Batched 32-token-tiled MoE (W4A4 NVFP4-TC in --fp4, FP16-TC in --fp6!)
            k_pf_bf16_gemm<<<dim3(n_tiles, NUM_EXPERTS / 32), 128, 0, stream>>>(
                d_pf_x_in, lw.router, d_pf_router, C, NUM_EXPERTS, HIDDEN_SIZE
            );
            k_pf_moe_topk<<<C, NUM_EXPERTS, 0, stream>>>(d_pf_router, d_pf_tok_eids, d_pf_tok_ws);
            k_pf_moe_bucket<<<1, 256, 0, stream>>>(d_pf_tok_eids, d_pf_tok_ws, d_pf_wl, C);
            int max_tiles = std::min(C * TOP_K, (C * TOP_K) / PF_MOE_TILE + NUM_EXPERTS);
            if (pf_use_w4a4) {
                k_quantize_bf16_to_nvfp4_intl<<<C, 128, 0, stream>>>(
                    d_pf_x_in, d_pf_x_nvfp4_w, d_pf_x_nvfp4_s, d_pf_x_nvfp4_s2, C, HIDDEN_SIZE
                );
                k_pf_moe_gu_w4a4_t32<<<dim3(max_tiles, MOE_INTER / 16), 128, 0, stream>>>(
                    d_pf_x_nvfp4_w, d_pf_x_nvfp4_s, d_pf_x_nvfp4_s2,
                    d_pf_wl, lw.gu_w, lw.gu_s, lw.gu_s2, d_pf_moe_inter
                );
                k_pf_moe_down_w4a4_t32<<<dim3(max_tiles, HIDDEN_SIZE / 32), 128, 0, stream>>>(
                    d_pf_moe_inter, d_pf_wl, lw.dn_w, lw.dn_s, lw.dn_s2, d_pf_moe_part8
                );
            } else if (w21_pf_v2) {
                k_pf_moe_gu_f16tc_t32_r64<<<dim3(max_tiles, MOE_INTER / 64), 256, 0, stream>>>(
                    d_pf_x_f16, d_pf_wl, lw.gu_w, lw.gu_s, lw.gu_s2, d_pf_moe_inter
                );
                k_pf_moe_down_f16tc_t32_r128<<<dim3(max_tiles, HIDDEN_SIZE / 128), 256, 0, stream>>>(
                    d_pf_moe_inter, d_pf_wl, lw.dn_w, lw.dn_s, lw.dn_s2, d_pf_moe_part8
                );
            } else {
                k_pf_moe_gu_f16tc_t32<<<dim3(max_tiles, MOE_INTER / 16), 128, 0, stream>>>(
                    d_pf_x_f16, d_pf_wl, lw.gu_w, lw.gu_s, lw.gu_s2, d_pf_moe_inter
                );
                k_pf_moe_down_f16tc_t32<<<dim3(max_tiles, HIDDEN_SIZE / 32), 128, 0, stream>>>(
                    d_pf_moe_inter, d_pf_wl, lw.dn_w, lw.dn_s, lw.dn_s2, d_pf_moe_part8
                );
            }

            k_pf_hc_combine_and_norm<<<dim3(C, 4), 256, 0, stream>>>(
                d_pf_hyper, nullptr, d_pf_moe_part8, d_pf_sh_out, d_pf_sh_gate_sig, d_pf_hc_inj_w,
                next_nw, d_pf_hyper_norm,
                (next_nw && hc_use_fp8) ? d_pf_hyper_mxfp8_w : nullptr,
                (next_nw && hc_use_fp8) ? d_pf_hyper_mxfp8_s : nullptr
            );
        }

        if (run_lm_head) {
            // Compute exact LM-head argmax ONLY for the final prompt token (C - 1)!
            CUDA_CHECK(cudaMemcpyAsync(
                d_hyper_norm, d_pf_hyper_norm + (size_t)(C - 1) * HC_DIM,
                HC_DIM * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream
            ));
            if (hc_use_fp8) {
                CUDA_CHECK(cudaMemcpyAsync(
                    d_hyper_mxfp8_w, d_pf_hyper_mxfp8_w + (size_t)(C - 1) * HC_DIM,
                    HC_DIM * sizeof(uint8_t), cudaMemcpyDeviceToDevice, stream
                ));
                CUDA_CHECK(cudaMemcpyAsync(
                    d_hyper_mxfp8_s, d_pf_hyper_mxfp8_s + (size_t)(C - 1) * (HC_DIM / 32),
                    (HC_DIM / 32) * sizeof(uint8_t), cudaMemcpyDeviceToDevice, stream
                ));
            }
            run_hc_mix<1>(hc_mixer, 1, false, false);
            if (enable_sampling) {
                k_tc_lmhead_logits_bf16<<<510, 128, 0, stream>>>(d_x_in, lm_head, d_sample_logits, 1);
                q4_sample::k_logits_topk64_stage1<<<dim3(q4_sample::SAMPLE_TOPK_PARTS, 1), 256, 0, stream>>>(
                    d_sample_logits, d_topk_part_v, d_topk_part_i
                );
                q4_sample::k_logits_topk64_stage2<<<1, 256, 0, stream>>>(
                    d_topk_part_v, d_topk_part_i, d_topk_v, d_topk_i, d_tok_out
                );
            } else if (target_jmeans_lm) {
                k_jm_quant_and_preseed_bf16<<<1, 256, 0, stream>>>(
                    d_x_in, lm_head, nullptr, nullptr,
                    d_x_mxfp8_w, d_x_mxfp8_s, d_jm_x_hat_norm, d_jm_x_err_norm,
                    d_jm_tau_ord, d_jm_tau, d_jm_seed_id, d_jm_surv_cnt, 1
                );
                if (jmeans_use_mxfp6) {
                    launch_pdl(use_pdl, k_tc_lmhead_jmeans_mxfp6_v2, dim3(510), dim3(128), 0, stream,
                        (const uint8_t*)d_x_mxfp8_w, (const uint8_t*)d_x_mxfp8_s,
                        (const uint8_t*)d_lm_fp6_lo4, (const uint8_t*)d_lm_fp6_hi2, (const uint8_t*)d_lm_fp6_sc,
                        (const float2*)d_lm_fp6_bounds,
                        (const float*)d_jm_x_hat_norm, (const float*)d_jm_x_err_norm,
                        d_jm_tau_ord, (const int64_t*)d_jm_seed_id, d_jm_surv_ids, d_jm_surv_ub, d_jm_surv_cnt, 1
                    );
                } else {
                    launch_pdl(use_pdl, k_tc_lmhead_jmeans_fp8_fused, dim3(680), dim3(128), 0, stream,
                        (const uint8_t*)d_x_mxfp8_w, (const uint8_t*)d_x_mxfp8_s,
                        lm_head_fp8_w, lm_head_fp8_s,
                        (const float*)d_lm_w_norm, (const float*)d_lm_fp8_eps,
                        (const float*)d_jm_x_hat_norm, (const float*)d_jm_x_err_norm,
                        d_jm_tau_ord, (const int64_t*)d_jm_seed_id, d_jm_surv_ids, d_jm_surv_cnt, 1
                    );
                }
                k_jm_lmhead_exact_bf16_verify<<<dim3(1, 64), 128, 0, stream>>>(
                    d_x_in, lm_head, d_jm_surv_ids, d_jm_surv_cnt, d_jm_tau, d_jm_seed_id,
                    d_lm_part_v, d_lm_part_i,
                    jmeans_use_mxfp6 ? d_jm_surv_ub : nullptr,
                    jmeans_use_mxfp6 ? d_jm_tau_ord : nullptr
                );
                k_lm_head_argmax_stage2<<<1, 256, 0, stream>>>(d_lm_part_v, d_lm_part_i, d_tok_out, nullptr, 1, 64);
            } else if (target_nvfp4_lm) {
                k_quant_dflash_x_nvfp4_interleaved<<<1, 128, 0, stream>>>(d_x_in, d_df_x_nvfp4_w, d_df_x_nvfp4_s, d_df_x_nvfp4_s2);
                launch_pdl(use_pdl, k_tc_lmhead_argmax_stage1_nvfp4_ldg128, dim3(510), dim3(128), 0, stream,
                    (const uint8_t*)d_df_x_nvfp4_w, (const uint8_t*)d_df_x_nvfp4_s,
                    (const uint8_t*)d_lm_nvfp4_w, (const uint8_t*)d_lm_nvfp4_s, (const float*)d_lm_nvfp4_s2,
                    d_lm_part_v, d_lm_part_i, 1
                );
                k_lm_head_argmax_stage2<<<1, 256, 0, stream>>>(d_lm_part_v, d_lm_part_i, d_tok_out, nullptr, 1, 510);
            } else if (target_fp8_lm) {
                k_quant_act_mxfp8<<<dim3(1, HIDDEN_SIZE / 128), 128, 0, stream>>>(d_x_in, d_x_mxfp8_w, d_x_mxfp8_s, HIDDEN_SIZE);
                launch_pdl(use_pdl, k_tc_lmhead_argmax_stage1_fp8_noshfl, dim3(510), dim3(128), 0, stream,
                    (const uint8_t*)d_x_mxfp8_w, (const uint8_t*)d_x_mxfp8_s, lm_head_fp8_w, lm_head_fp8_s, d_lm_part_v, d_lm_part_i, 1
                );
                k_lm_head_argmax_stage2<<<1, 256, 0, stream>>>(d_lm_part_v, d_lm_part_i, d_tok_out, nullptr, 1, 510);
            } else {
                k_tc_lmhead_argmax_stage1_bf16<<<510, 128, 0, stream>>>(d_x_in, lm_head, d_lm_part_v, d_lm_part_i, 1);
                k_lm_head_argmax_stage2<<<1, 256, 0, stream>>>(d_lm_part_v, d_lm_part_i, d_tok_out, nullptr, 1, 510);
            }
        }
    }

    // Core target forward pass for B tokens (UNIFIED zero-atomic kernels for BOTH B=1 and B=8 -> 0-diff parity!)
    template<int B_T>
    void forward_target(
        const int64_t* d_tokens, int B, const int* d_start_pos,
        bool capture_aux, bool save_backup, bool run_lm_head,
        bool sparse_qsa = true
    ) {
        // 0. Embed + widen to 4 streams
        k_embed_and_widen<<<dim3(B, 8), 256, 0, stream>>>(
            d_tokens, embed_tokens, d_hyper, nullptr, nullptr
        );
        // Layer 0 input norm (+ inline MXFP8 when FP8 HC!)
        k_grouped_rmsnorm_2048<<<dim3(B, 4), 256, 0, stream>>>(
            d_hyper, layers[0].ahc.norm, d_hyper_norm,
            hc_use_fp8 ? d_hyper_mxfp8_w : nullptr,
            hc_use_fp8 ? d_hyper_mxfp8_s : nullptr
        );

        int gdn_i = 0, qsa_i = 0;
        for (int l = 0; l < NUM_LAYERS; ++l) {
            const auto& lw = layers[l];

            // Layer 1 PLE (Zero-Copy GPU-Direct PCIe UVA! Exact BF16 projections -> ~7 us, 0 accuracy loss!)
            if (l == PLE_LAYER_IDX) {
                k_ple_uva_hash_and_gather<<<dim3(B, PLE_NGRAM_HEADS), PLE_HEAD_DIM, 0, stream>>>(
                    d_tokens, d_ple_prev_ctx, ple_mult, ple_offs, ple_vsizes,
                    ple_host.d_ptr, ple_wscale, d_ple_emb, B
                );
                k_tc_bf16_gemm_b8<4><<<HC_DIM / 64, 128, 0, stream>>>(
                    d_ple_emb, ple_key_proj, d_ple_k, B, HC_DIM, PLE_EMBED_DIM, false
                );
                k_tc_bf16_gemm_b8<4><<<HIDDEN_SIZE / 64, 128, 0, stream>>>(
                    d_ple_emb, ple_val_proj, d_ple_v, B, HIDDEN_SIZE, PLE_EMBED_DIM, false
                );
                k_grouped_rmsnorm_2048<<<dim3(B, 4), 256, 0, stream>>>(d_ple_k, ple_norm_k, d_ple_kn);
                k_grouped_rmsnorm_2048<<<dim3(B, 4), 256, 0, stream>>>(d_hyper, ple_norm_q, d_ple_qn);
                k_ple_gate_streams<<<dim3(B, 4), 256, 0, stream>>>(
                    d_ple_kn, d_ple_qn, d_ple_v, ple_norm_c, d_ple_gv, d_ple_gvn
                );
                // Read-only verify when save_backup=true (commit_n=0); committed in-place overlapped on stream_aux!
                k_ple_dilated_conv_add<<<HC_DIM / 256, 256, 0, stream>>>(
                    d_hyper, d_ple_gv, d_ple_gvn, ple_conv1d,
                    d_ple_conv_state, save_backup ? nullptr : d_ple_conv_state, B, save_backup ? 0 : B
                );
                // Now normalize updated d_hyper with L1.ahc.norm (+ inline MXFP8 when FP8 HC!)
                k_grouped_rmsnorm_2048<<<dim3(B, 4), 256, 0, stream>>>(
                    d_hyper, lw.ahc.norm, d_hyper_norm,
                    hc_use_fp8 ? d_hyper_mxfp8_w : nullptr,
                    hc_use_fp8 ? d_hyper_mxfp8_s : nullptr
                );
            }

            // Attention Hyper-Connection Mix -> d_x_in [B, 2048] (+ INLINE MXFP8 or INLINE NVFP4!)
            bool ahc_inline_nvfp4 = (attn_mode == 2 && w21_fused_nvfp4 && w21_hc_nofence && hc_use_fp8);
            run_hc_mix<B_T>(lw.ahc, B, true, attn_mode != 2, false, ahc_inline_nvfp4);

            // Capture aux hidden state for DFlash2 at layers {20, 24, 28, 32, 36}!
            if (capture_aux) {
                for (int slot = 0; slot < 5; ++slot) {
                    if (l == DFLASH_TARGET_LAYERS[slot]) {
                        CUDA_CHECK(cudaMemcpy2DAsync(
                            d_aux_hidden + slot * HIDDEN_SIZE, 5 * HIDDEN_SIZE * sizeof(__nv_bfloat16),
                            d_x_in, HIDDEN_SIZE * sizeof(__nv_bfloat16),
                            HIDDEN_SIZE * sizeof(__nv_bfloat16), B,
                            cudaMemcpyDeviceToDevice, stream
                        ));
                    }
                }
            }

            if (attn_mode == 2 && !ahc_inline_nvfp4) {
                launch_pdl(use_pdl, k_quant_bf16_to_nvfp4_intl_b8<HIDDEN_SIZE>, dim3(B), dim3(128), 0, stream,
                    (const __nv_bfloat16*)d_x_in, d_x_nvfp4_w, d_x_nvfp4_s, d_x_nvfp4_s2
                );
            }

            // Attention / GDN Block (Wave 18/21: MXFP8 | MXFP6 | NVFP4 + Full PDL!)
            if (!lw.is_full_attn) {
                __nv_bfloat16* qkvz_buf = save_backup ? d_gdn_qkvz_saved[gdn_i] : d_qkvz;
                __nv_bfloat16* ba_buf   = save_backup ? d_gdn_ba_saved[gdn_i]   : d_ba;
                if (w21_1stream) {
                    launch_pdl(use_pdl, k_tc_bf16_ba_nosplit_4cta, dim3(4), dim3(256), 0, stream,
                        (const __nv_bfloat16*)d_x_in, lw.gdn_ba_w, ba_buf, B
                    );
                } else {
                    CUDA_CHECK(cudaEventRecord(ev_fork, stream));
                    CUDA_CHECK(cudaStreamWaitEvent(stream_aux, ev_fork, 0));
                    k_tc_bf16_ba_lastblk<<<dim3(4, 16), 64, 0, stream_aux>>>(
                        d_x_in, lw.gdn_ba_w, d_ba_part16, d_done_ba, ba_buf, B
                    );
                    CUDA_CHECK(cudaEventRecord(ev_join, stream_aux));
                }

                if (attn_mode == 1) {
                    launch_pdl(use_pdl, k_tc_mxfp6_nosplit_b8, dim3(12288 / 32), dim3(128), 0, stream,
                        (const uint8_t*)d_x_mxfp8_w, (const uint8_t*)d_x_mxfp8_s,
                        (const uint8_t*)lw.qkv_fp6_lo4, (const uint8_t*)lw.qkv_fp6_hi2, (const uint8_t*)lw.qkv_fp6_sc,
                        qkvz_buf, B, 12288, HIDDEN_SIZE
                    );
                } else if (attn_mode == 2) {
                    if (w21_340cta) {
                        launch_pdl(use_pdl, k_tc_nvfp4_nosplit_340cta_b8, dim3(340), dim3(128), 0, stream,
                            (const uint8_t*)d_x_nvfp4_w, (const uint8_t*)d_x_nvfp4_s, (const float*)d_x_nvfp4_s2,
                            (const uint8_t*)lw.qkv_fp4_w, (const uint8_t*)lw.qkv_fp4_s, (const float*)lw.qkv_fp4_s2,
                            qkvz_buf, B
                        );
                    } else {
                        launch_pdl(use_pdl, k_tc_nvfp4_nosplit_b8, dim3(12288 / 32), dim3(128), 0, stream,
                            (const uint8_t*)d_x_nvfp4_w, (const uint8_t*)d_x_nvfp4_s, (const float*)d_x_nvfp4_s2,
                            (const uint8_t*)lw.qkv_fp4_w, (const uint8_t*)lw.qkv_fp4_s, (const float*)lw.qkv_fp4_s2,
                            qkvz_buf, B, 12288
                        );
                    }
                } else {
                    launch_pdl(use_pdl, k_tc_mxfp8_nosplit_b8, dim3(12288 / 32), dim3(128), 0, stream,
                        (const uint8_t*)d_x_mxfp8_w, (const uint8_t*)d_x_mxfp8_s,
                        lw.gdn_qkvz_w, lw.gdn_qkvz_s, qkvz_buf, B, 12288, HIDDEN_SIZE
                    );
                }
                launch_pdl(use_pdl, k_gdn_conv1d_silu, dim3(GDN_CONV_DIM / 256), dim3(256), 0, stream,
                    qkvz_buf, lw.gdn_conv, d_gdn_conv_state[gdn_i],
                    save_backup ? (__nv_bfloat16*)nullptr : d_gdn_conv_state[gdn_i],
                    save_backup ? d_gdn_preconv_saved[gdn_i] : (__nv_bfloat16*)nullptr,
                    B, save_backup ? 0 : B, (__nv_bfloat16*)nullptr, (const float*)nullptr
                );
                if (!w21_1stream) {
                    CUDA_CHECK(cudaStreamWaitEvent(stream, ev_join, 0));
                }

                // Read-only 60 MiB GDN state during verify; PDL prefetches state while conv1d finishes!
                launch_pdl(use_pdl, k_fused_gdn_recurrent_v2, dim3(32, 16), dim3(128), 0, stream,
                    (const __nv_bfloat16*)qkvz_buf, (const __nv_bfloat16*)ba_buf, lw.gdn_neg_A, lw.gdn_dt_bias,
                    (const float*)d_gdn_state[gdn_i],
                    save_backup ? (float*)nullptr : d_gdn_state[gdn_i],
                    (float*)nullptr, d_core_out, B, (const float*)nullptr, (__nv_bfloat16*)nullptr
                );
                if (attn_mode == 2 && w21_fused_nvfp4) {
                    launch_pdl(use_pdl, k_gdn_rmsnorm_gated_w21, dim3(B, 32), dim3(128), 0, stream,
                        d_core_out, (const __nv_bfloat16*)qkvz_buf, lw.gdn_norm,
                        (uint8_t*)nullptr, (uint8_t*)nullptr,
                        d_x_nvfp4_w, d_x_nvfp4_s, d_x_nvfp4_s2
                    );
                } else {
                    launch_pdl(use_pdl, k_gdn_rmsnorm_gated, dim3(B, 32), dim3(128), 0, stream,
                        d_core_out, (const __nv_bfloat16*)qkvz_buf, lw.gdn_norm,
                        (attn_mode != 2) ? d_x_mxfp8_w : (uint8_t*)nullptr,
                        (attn_mode != 2) ? d_x_mxfp8_s : (uint8_t*)nullptr,
                        (const float*)nullptr
                    );
                }
                if (attn_mode == 1) {
                    launch_pdl(use_pdl, k_tc_mxfp6_splitk_noatomic_b8<1024>, dim3(HIDDEN_SIZE / 16, 4), dim3(128), 0, stream,
                        (const uint8_t*)d_x_mxfp8_w, (const uint8_t*)d_x_mxfp8_s,
                        (const uint8_t*)lw.out_fp6_lo4, (const uint8_t*)lw.out_fp6_hi2, (const uint8_t*)lw.out_fp6_sc,
                        d_out_part8, B, HIDDEN_SIZE, GDN_VAL_DIM
                    );
                } else if (attn_mode == 2) {
                    if (!w21_fused_nvfp4) {
                        launch_pdl(use_pdl, k_quant_bf16_to_nvfp4_intl_b8<GDN_VAL_DIM>, dim3(B), dim3(256), 0, stream,
                            (const __nv_bfloat16*)d_core_out, d_x_nvfp4_w, d_x_nvfp4_s, d_x_nvfp4_s2
                        );
                    }
                    launch_pdl(use_pdl, k_tc_nvfp4_splitk_noatomic_b8<1024>, dim3(HIDDEN_SIZE / 16, 4), dim3(128), 0, stream,
                        (const uint8_t*)d_x_nvfp4_w, (const uint8_t*)d_x_nvfp4_s, (const float*)d_x_nvfp4_s2,
                        (const uint8_t*)lw.out_fp4_w, (const uint8_t*)lw.out_fp4_s, (const float*)lw.out_fp4_s2,
                        d_out_part8, B, HIDDEN_SIZE, GDN_VAL_DIM
                    );
                } else {
                    launch_pdl(use_pdl, k_tc_mxfp8_splitk_noatomic_b8<1024>, dim3(HIDDEN_SIZE / 16, 4), dim3(128), 0, stream,
                        (const uint8_t*)d_x_mxfp8_w, (const uint8_t*)d_x_mxfp8_s,
                        lw.gdn_out_w, lw.gdn_out_s, d_out_part8, (__nv_bfloat16*)nullptr, B, HIDDEN_SIZE, GDN_VAL_DIM
                    );
                }
                gdn_i++;
            } else {
                const bool use_idx = (sparse_qsa && qsa_sparse && kv_mode != 0);
                if (use_idx) {
                    if (w21_1stream) {
                        k_tc_bf16_gemm_b8<1><<<640 / 16, 32, 0, stream>>>(
                            d_x_in, lw.idx_qk, d_idx_qk_out, B, 640, HIDDEN_SIZE, false
                        );
                    } else {
                        CUDA_CHECK(cudaEventRecord(ev_fork, stream));
                        CUDA_CHECK(cudaStreamWaitEvent(stream_aux, ev_fork, 0));
                        k_tc_bf16_gemm_b8<1><<<640 / 16, 32, 0, stream_aux>>>(
                            d_x_in, lw.idx_qk, d_idx_qk_out, B, 640, HIDDEN_SIZE, false
                        );
                        CUDA_CHECK(cudaEventRecord(ev_join, stream_aux));
                    }
                }
                if (attn_mode == 1) {
                    launch_pdl(use_pdl, k_tc_mxfp6_nosplit_b8, dim3(9216 / 32), dim3(128), 0, stream,
                        (const uint8_t*)d_x_mxfp8_w, (const uint8_t*)d_x_mxfp8_s,
                        (const uint8_t*)lw.qkv_fp6_lo4, (const uint8_t*)lw.qkv_fp6_hi2, (const uint8_t*)lw.qkv_fp6_sc,
                        d_qkvz, B, 9216, HIDDEN_SIZE
                    );
                } else if (attn_mode == 2) {
                    launch_pdl(use_pdl, k_tc_nvfp4_nosplit_b8, dim3(9216 / 32), dim3(128), 0, stream,
                        (const uint8_t*)d_x_nvfp4_w, (const uint8_t*)d_x_nvfp4_s, (const float*)d_x_nvfp4_s2,
                        (const uint8_t*)lw.qkv_fp4_w, (const uint8_t*)lw.qkv_fp4_s, (const float*)lw.qkv_fp4_s2,
                        d_qkvz, B, 9216
                    );
                } else {
                    launch_pdl(use_pdl, k_tc_mxfp8_nosplit_b8, dim3(9216 / 32), dim3(128), 0, stream,
                        (const uint8_t*)d_x_mxfp8_w, (const uint8_t*)d_x_mxfp8_s,
                        lw.attn_qkv_w, lw.attn_qkv_s, d_qkvz, B, 9216, HIDDEN_SIZE
                    );
                }
                dispatch_qsa_kvappend(
                    qsa_i, d_qkvz, lw.attn_q_norm, lw.attn_k_norm,
                    d_q_rot, d_attn_gate, d_start_pos, -1, B
                );
                if (use_idx) {
                    if (!w21_1stream) CUDA_CHECK(cudaStreamWaitEvent(stream, ev_join, 0));
                    k_qsa_idx_norm_rope_compress<<<dim3(B, 5), 128, 0, stream>>>(
                        d_idx_qk_out, lw.idx_qn, lw.idx_kn, d_idx_tail[qsa_i],
                        d_idx_q_fp8, d_idx_q_sc, d_idx_k_fp8[qsa_i], d_idx_k_sc[qsa_i],
                        save_backup ? d_idx_k_raw_saved[qsa_i] : nullptr,
                        d_idx_hist, d_idx_meta, d_start_pos, -1, B
                    );
                    if (!save_backup) {
                        k_qsa_idx_update_tail<<<1, 128, 0, stream>>>(
                            d_idx_qk_out + 512, d_idx_tail[qsa_i], d_start_pos, -1, B, 640
                        );
                    }
                }
                dispatch_qsa_splitkv<B_T>(qsa_i, B, d_start_pos, sparse_qsa);
                if (attn_mode == 1) {
                    launch_pdl(use_pdl, k_tc_mxfp6_splitk_noatomic_b8<1024>, dim3(HIDDEN_SIZE / 16, 4), dim3(128), 0, stream,
                        (const uint8_t*)d_x_mxfp8_w, (const uint8_t*)d_x_mxfp8_s,
                        (const uint8_t*)lw.out_fp6_lo4, (const uint8_t*)lw.out_fp6_hi2, (const uint8_t*)lw.out_fp6_sc,
                        d_out_part8, B, HIDDEN_SIZE, ATTN_Q_DIM
                    );
                } else if (attn_mode == 2) {
                    if (!w21_fused_nvfp4) {
                        launch_pdl(use_pdl, k_quant_bf16_to_nvfp4_intl_b8<ATTN_Q_DIM>, dim3(B), dim3(256), 0, stream,
                            (const __nv_bfloat16*)d_core_out, d_x_nvfp4_w, d_x_nvfp4_s, d_x_nvfp4_s2
                        );
                    }
                    launch_pdl(use_pdl, k_tc_nvfp4_splitk_noatomic_b8<1024>, dim3(HIDDEN_SIZE / 16, 4), dim3(128), 0, stream,
                        (const uint8_t*)d_x_nvfp4_w, (const uint8_t*)d_x_nvfp4_s, (const float*)d_x_nvfp4_s2,
                        (const uint8_t*)lw.out_fp4_w, (const uint8_t*)lw.out_fp4_s, (const float*)lw.out_fp4_s2,
                        d_out_part8, B, HIDDEN_SIZE, ATTN_Q_DIM
                    );
                } else {
                    launch_pdl(use_pdl, k_tc_mxfp8_splitk_noatomic_b8<1024>, dim3(HIDDEN_SIZE / 16, 4), dim3(128), 0, stream,
                        (const uint8_t*)d_x_mxfp8_w, (const uint8_t*)d_x_mxfp8_s,
                        lw.attn_o_w, lw.attn_o_s, d_out_part8, (__nv_bfloat16*)nullptr, B, HIDDEN_SIZE, ATTN_Q_DIM
                    );
                }
                qsa_i++;
            }

            // ZERO-ATOMIC FUSED Attn combine (pre-computed d_hc_inj_w!) + MLP HC norm + inline MXFP8 (PDL chained!)
            launch_pdl(use_pdl, k_hc_combine_part_and_norm, dim3(B, 4), dim3(256), 0, stream,
                d_hyper, (const float*)d_out_part8, (const __nv_bfloat16*)nullptr, (const float*)nullptr,
                lw.mhc.norm, d_hyper_norm,
                hc_use_fp8 ? d_hyper_mxfp8_w : (uint8_t*)nullptr,
                hc_use_fp8 ? d_hyper_mxfp8_s : (uint8_t*)nullptr,
                (const float*)d_hc_inj_w
            );

            // MLP Hyper-Connection Mix -> d_x_in [B, 2048] + INLINE MXFP8 (Shared) + INLINE FP16/NVFP4 (MoE)!
            bool mhc_inline_nvfp4 = (moe_w4a4 && w21_fused_nvfp4 && w21_hc_nofence && hc_use_fp8);
            run_hc_mix<B_T>(lw.mhc, B, true, shared_mode != 0, !moe_w4a4, mhc_inline_nvfp4);

            const __nv_bfloat16* next_nw = nullptr;
            if (l + 1 < NUM_LAYERS) {
                next_nw = (l + 1 == PLE_LAYER_IDX) ? nullptr : layers[l + 1].ahc.norm;
            } else {
                next_nw = hc_mixer.norm;
            }

            int max_slots = std::min(MAX_ACT_SLOTS, B * TOP_K);

            // Shared Expert (either concurrent stream_aux OR single-stream PDL when --w21-1stream!)
            cudaStream_t sh_stream = w21_1stream ? stream : stream_aux;
            if (!w21_1stream) {
                CUDA_CHECK(cudaEventRecord(ev_fork, stream));
                CUDA_CHECK(cudaStreamWaitEvent(stream_aux, ev_fork, 0));
            }
            if (shared_mode == 2) {
                launch_pdl(use_pdl, k_sh_gu_gate_mxfp8_lastblk_b8, dim3(17, 8), dim3(128), 0, sh_stream,
                    (const uint8_t*)d_x_mxfp8_w, (const uint8_t*)d_x_mxfp8_s, (const __nv_bfloat16*)d_x_in,
                    (const uint8_t*)lw.sh_gu_mxfp8_w, (const uint8_t*)lw.sh_gu_mxfp8_s,
                    lw.sh_gate, d_sh_gu_part4, d_sh_gate_part4, d_done_sh,
                    d_sh_inter_fp8, d_sh_inter_sc, d_sh_gate_sig, B
                );
                launch_pdl(use_pdl, k_sh_down_mxfp8_noatomic_b8, dim3(HIDDEN_SIZE / 16), dim3(128), 0, sh_stream,
                    (const uint8_t*)d_sh_inter_fp8, (const uint8_t*)d_sh_inter_sc,
                    (const uint8_t*)lw.sh_down_mxfp8_w, (const uint8_t*)lw.sh_down_mxfp8_s,
                    (const float*)d_sh_gate_sig, d_sh_out_bf16, B
                );
            } else if (shared_mode == 1) {
                launch_pdl(use_pdl, k_sh_gu_gate_fp8_lastblk_b8, dim3(17, 8), dim3(128), 0, sh_stream,
                    (const uint8_t*)d_x_mxfp8_w, (const uint8_t*)d_x_mxfp8_s, (const __nv_bfloat16*)d_x_in,
                    (const uint8_t*)lw.sh_gu_fp8, (const float*)lw.sh_gu_sc,
                    lw.sh_gate, d_sh_gu_part4, d_sh_gate_part4, d_done_sh,
                    d_sh_inter_fp8, d_sh_inter_sc, d_sh_gate_sig, B
                );
                launch_pdl(use_pdl, k_sh_down_fp8_noatomic_b8, dim3(HIDDEN_SIZE / 16), dim3(128), 0, sh_stream,
                    (const uint8_t*)d_sh_inter_fp8, (const uint8_t*)d_sh_inter_sc,
                    (const uint8_t*)lw.sh_down_fp8, (const float*)lw.sh_down_sc,
                    (const float*)d_sh_gate_sig, d_sh_out_bf16, B
                );
            } else {
                launch_pdl(use_pdl, k_sh_gu_gate_bf16_noatomic_b8, dim3(64, 4), dim3(128), 0, sh_stream,
                    (const __nv_bfloat16*)d_x_in, lw.sh_gu, lw.sh_gate, d_sh_gu_part4, d_sh_gate_part4, B
                );
                launch_pdl(use_pdl, k_sh_swiglu_bf16, dim3(B), dim3(SHARED_INTER), 0, sh_stream,
                    (const float*)d_sh_gu_part4, (const float*)d_sh_gate_part4, d_sh_inter, d_sh_gate_sig
                );
                launch_pdl(use_pdl, k_sh_down_bf16_noatomic_b8, dim3(HIDDEN_SIZE / 16), dim3(128), 0, sh_stream,
                    (const __nv_bfloat16*)d_sh_inter, lw.sh_down, (const float*)d_sh_gate_sig, d_sh_out_bf16, B
                );
            }
            if (!w21_1stream) {
                CUDA_CHECK(cudaEventRecord(ev_join, stream_aux));
            }

            // Main stream: Zero-Fence 8-Split Router + L2-Reduce Top-K + MoE!
            if (w21_router_nofence) {
                launch_pdl(use_pdl, k_tc_bf16_router_nofence, dim3(NUM_EXPERTS / 16, 8), dim3(128), 0, stream,
                    (const __nv_bfloat16*)d_x_in, lw.router, d_router_part16, B
                );
                if (moe_w4a4 && !mhc_inline_nvfp4) {
                    launch_pdl(use_pdl, k_quant_bf16_to_nvfp4_intl_b8<HIDDEN_SIZE>, dim3(B), dim3(128), 0, stream,
                        (const __nv_bfloat16*)d_x_in, d_x_nvfp4_w, d_x_nvfp4_s, d_x_nvfp4_s2
                    );
                }
                launch_pdl(use_pdl, k_moe_topk_and_pack_part8, dim3(1), dim3(256), 0, stream,
                    (const float*)d_router_part16, d_wl, B
                );
            } else {
                launch_pdl(use_pdl, k_tc_bf16_router_lastblk, dim3(NUM_EXPERTS / 16, 8), dim3(128), 0, stream,
                    (const __nv_bfloat16*)d_x_in, lw.router, d_router_part16, d_done_router, d_router_f32, B
                );
                if (moe_w4a4 && !mhc_inline_nvfp4) {
                    launch_pdl(use_pdl, k_quant_bf16_to_nvfp4_intl_b8<HIDDEN_SIZE>, dim3(B), dim3(128), 0, stream,
                        (const __nv_bfloat16*)d_x_in, d_x_nvfp4_w, d_x_nvfp4_s, d_x_nvfp4_s2
                    );
                }
                launch_pdl(use_pdl, k_moe_topk_and_pack_fast<false>, dim3(1), dim3(256), 0, stream,
                    d_router_f32, d_wl, B, (float*)nullptr, (const float*)nullptr
                );
            }
            if (moe_w4a4) {
                launch_pdl(use_pdl, k_nvfp4_moe_gu_w4a4, dim3(max_slots, MOE_INTER / 16), dim3(128), 0, stream,
                    (const uint8_t*)d_x_nvfp4_w, (const uint8_t*)d_x_nvfp4_s, (const float*)d_x_nvfp4_s2,
                    (const MoeWorklist*)d_wl, lw.gu_w, lw.gu_s, lw.gu_s2,
                    reinterpret_cast<__half*>(d_moe_inter)
                );
                launch_pdl(use_pdl, k_nvfp4_moe_down_w4a4, dim3(max_slots, HIDDEN_SIZE / 32), dim3(128), 0, stream,
                    (const __half*)d_moe_inter, (const MoeWorklist*)d_wl, lw.dn_w, lw.dn_s, lw.dn_s2, d_moe_part8
                );
            } else {
                launch_pdl(use_pdl, k_nvfp4_moe_gu_f16tc, dim3(max_slots, MOE_INTER / 16), dim3(128), 0, stream,
                    (const __half*)d_x_f16, (const MoeWorklist*)d_wl, lw.gu_w, lw.gu_s, lw.gu_s2,
                    reinterpret_cast<__half*>(d_moe_inter)
                );
                launch_pdl(use_pdl, k_nvfp4_moe_down_f16tc, dim3(max_slots, HIDDEN_SIZE / 32), dim3(128), 0, stream,
                    (const __half*)d_moe_inter, (const MoeWorklist*)d_wl, lw.dn_w, lw.dn_s, lw.dn_s2, d_moe_part8
                );
            }

            // Join stream_aux & fuse deterministic (moe_part8 + sh_out_bf16 + d_hc_inj_w) + next RMSNorm + inline MXFP8!
            if (!w21_1stream) {
                CUDA_CHECK(cudaStreamWaitEvent(stream, ev_join, 0));
            }
            launch_pdl(use_pdl, k_hc_combine_moe_part_sh_and_norm, dim3(B, 4), dim3(256), 0, stream,
                d_hyper, (const float*)d_moe_part8, (const __nv_bfloat16*)d_sh_out_bf16, (const float*)nullptr,
                next_nw, d_hyper_norm,
                (next_nw && hc_use_fp8) ? d_hyper_mxfp8_w : (uint8_t*)nullptr,
                (next_nw && hc_use_fp8) ? d_hyper_mxfp8_s : (uint8_t*)nullptr,
                (const float*)d_hc_inj_w
            );
        }

        if (run_lm_head) {
            // Final HC Mixer -> d_x_in [B, 2048]
            run_hc_mix<B_T>(hc_mixer, B, false, false);
            // Target LM-Head Argmax -> d_tok_out [B] (UNIFIED B=1 & B=8!)
            if (enable_sampling) {
                k_tc_lmhead_logits_bf16<<<510, 128, 0, stream>>>(d_x_in, lm_head, d_sample_logits, B);
                q4_sample::k_logits_topk64_stage1<<<dim3(q4_sample::SAMPLE_TOPK_PARTS, B), 256, 0, stream>>>(
                    d_sample_logits, d_topk_part_v, d_topk_part_i
                );
                q4_sample::k_logits_topk64_stage2<<<B, 256, 0, stream>>>(
                    d_topk_part_v, d_topk_part_i, d_topk_v, d_topk_i, d_tok_out
                );
            } else if (target_jmeans_lm) {
                const int JM_BLOCKS = (B == 1) ? 510 : 680; // B=1: 3x170 waves; B=8: 4x170 waves for fast tau convergence!
                k_jm_quant_and_preseed_bf16<<<B, 256, 0, stream>>>(
                    d_x_in, lm_head,
                    save_backup ? (const int64_t*)d_df_cand_i : nullptr,
                    save_backup ? (const int64_t*)d_df_block_ids : nullptr,
                    d_x_mxfp8_w, d_x_mxfp8_s, d_jm_x_hat_norm, d_jm_x_err_norm,
                    d_jm_tau_ord, d_jm_tau, d_jm_seed_id, d_jm_surv_cnt, B
                );
                if (jmeans_use_mxfp6) {
                    launch_pdl(use_pdl, k_tc_lmhead_jmeans_mxfp6_v2, dim3(JM_BLOCKS), dim3(128), 0, stream,
                        (const uint8_t*)d_x_mxfp8_w, (const uint8_t*)d_x_mxfp8_s,
                        (const uint8_t*)d_lm_fp6_lo4, (const uint8_t*)d_lm_fp6_hi2, (const uint8_t*)d_lm_fp6_sc,
                        (const float2*)d_lm_fp6_bounds,
                        (const float*)d_jm_x_hat_norm, (const float*)d_jm_x_err_norm,
                        d_jm_tau_ord, (const int64_t*)d_jm_seed_id, d_jm_surv_ids, d_jm_surv_ub, d_jm_surv_cnt, B
                    );
                } else {
                    launch_pdl(use_pdl, k_tc_lmhead_jmeans_fp8_fused, dim3(680), dim3(128), 0, stream,
                        (const uint8_t*)d_x_mxfp8_w, (const uint8_t*)d_x_mxfp8_s,
                        lm_head_fp8_w, lm_head_fp8_s,
                        (const float*)d_lm_w_norm, (const float*)d_lm_fp8_eps,
                        (const float*)d_jm_x_hat_norm, (const float*)d_jm_x_err_norm,
                        d_jm_tau_ord, (const int64_t*)d_jm_seed_id, d_jm_surv_ids, d_jm_surv_cnt, B
                    );
                }
                k_jm_lmhead_exact_bf16_verify<<<dim3(B, 64), 128, 0, stream>>>(
                    d_x_in, lm_head, d_jm_surv_ids, d_jm_surv_cnt, d_jm_tau, d_jm_seed_id,
                    d_lm_part_v, d_lm_part_i,
                    jmeans_use_mxfp6 ? d_jm_surv_ub : nullptr,
                    jmeans_use_mxfp6 ? d_jm_tau_ord : nullptr
                );
                k_lm_head_argmax_stage2<<<B, 256, 0, stream>>>(
                    d_lm_part_v, d_lm_part_i, d_tok_out, nullptr, B, 64
                );
            } else if (target_nvfp4_lm) {
                constexpr int TC_LM_PARTS = 510;
                k_quant_dflash_x_nvfp4_interleaved<<<B, 128, 0, stream>>>(
                    d_x_in, d_df_x_nvfp4_w, d_df_x_nvfp4_s, d_df_x_nvfp4_s2
                );
                launch_pdl(use_pdl, k_tc_lmhead_argmax_stage1_nvfp4_ldg128, dim3(TC_LM_PARTS), dim3(128), 0, stream,
                    (const uint8_t*)d_df_x_nvfp4_w, (const uint8_t*)d_df_x_nvfp4_s,
                    (const uint8_t*)d_lm_nvfp4_w, (const uint8_t*)d_lm_nvfp4_s, (const float*)d_lm_nvfp4_s2,
                    d_lm_part_v, d_lm_part_i, B
                );
                k_lm_head_argmax_stage2<<<B, 256, 0, stream>>>(
                    d_lm_part_v, d_lm_part_i, d_tok_out, nullptr, B, TC_LM_PARTS
                );
            } else if (target_fp8_lm) {
                constexpr int TC_LM_PARTS = 510;
                k_quant_act_mxfp8<<<dim3(B, HIDDEN_SIZE / 128), 128, 0, stream>>>(d_x_in, d_x_mxfp8_w, d_x_mxfp8_s, HIDDEN_SIZE);
                launch_pdl(use_pdl, k_tc_lmhead_argmax_stage1_fp8_noshfl, dim3(TC_LM_PARTS), dim3(128), 0, stream,
                    (const uint8_t*)d_x_mxfp8_w, (const uint8_t*)d_x_mxfp8_s, lm_head_fp8_w, lm_head_fp8_s, d_lm_part_v, d_lm_part_i, B
                );
                k_lm_head_argmax_stage2<<<B, 256, 0, stream>>>(
                    d_lm_part_v, d_lm_part_i, d_tok_out, nullptr, B, TC_LM_PARTS
                );
            } else {
                constexpr int TC_LM_PARTS = 510; // Unified exact BF16 Tensor Core LM-Head for BOTH B=1 & B=8!
                k_tc_lmhead_argmax_stage1_bf16<<<TC_LM_PARTS, 128, 0, stream>>>(
                    d_x_in, lm_head, d_lm_part_v, d_lm_part_i, B
                );
                k_lm_head_argmax_stage2<<<B, 256, 0, stream>>>(
                    d_lm_part_v, d_lm_part_i, d_tok_out, nullptr, B, TC_LM_PARTS
                );
            }
        }
    }

    // Device-only in-place state commit (100% CUDA-Graph capturable!): advances PLE conv +
    // 30 GDN conv/recurrent states in-place by exact `acc_len` (1..8) tokens on stream_aux,
    // 100% overlapped behind DFlash2 drafting (ZERO backup buffers, ZERO visible latency)!
    void rollback_states_device_only(int acc_len, cudaStream_t rb_stream = nullptr, bool do_qsa_idx = true) {
        if (!rb_stream) rb_stream = stream;
        // 1. Advance PLE conv state in-place by `acc_len` steps (skip hyper_io write!)
        k_ple_dilated_conv_add<<<HC_DIM / 256, 256, 0, rb_stream>>>(
            nullptr, d_ple_gv, d_ple_gvn, ple_conv1d,
            d_ple_conv_state, d_ple_conv_state, acc_len, acc_len
        );

        // 2. Advance all 30 GDN conv states in ONE batched kernel (-55 us!) + 30x 128-thread recurrent!
        k_gdn_conv_state_commit_all30<<<dim3(GDN_CONV_DIM / 256, 30), 256, 0, rb_stream>>>(
            d_gdn_conv_state_ptrs, d_gdn_preconv_saved_ptrs, acc_len
        );
        int gdn_i = 0;
        for (int l = 0; l < NUM_LAYERS; ++l) {
            if (layers[l].is_full_attn) continue;
            k_fused_gdn_recurrent_v2<<<dim3(32, 16), 128, 0, rb_stream>>>(
                d_gdn_qkvz_saved[gdn_i], d_gdn_ba_saved[gdn_i],
                layers[l].gdn_neg_A, layers[l].gdn_dt_bias,
                d_gdn_state[gdn_i], d_gdn_state[gdn_i], nullptr, nullptr, acc_len
            );
            gdn_i++;
        }
        // 3. Wave 22: Commit exact accepted tokens into QSA indexer group-4 tail [3, 128] (100% overlapped!)
        if (do_qsa_idx && qsa_sparse && kv_mode != 0) {
            for (int qi = 0; qi < 10; ++qi) {
                k_qsa_idx_update_tail<<<1, 128, 0, rb_stream>>>(
                    d_idx_k_raw_saved[qi], d_idx_tail[qi], d_pos_commit, -1, acc_len, QSA_INDEX_HEAD_DIM
                );
            }
        }
    }

    // DFlash2: Append committed target aux hidden states [N, 10240] into DFlash2's 5-layer KV cache
    // Wave 15: ZERO-ATOMIC 10-split df_fc + fused RMSNorm/MXFP8 + 5x 4-split ctx_kv (ZERO f32_to_bf16!)
    template<int B_T>
    void dflash2_append_context(int N, const int* d_start_pos) {
        if (dflash_use_fp8) {
            k_quant_act_mxfp8<<<dim3(N, (5 * HIDDEN_SIZE) / 128), 128, 0, stream>>>(
                d_aux_hidden, d_x_mxfp8_w, d_x_mxfp8_s, 5 * HIDDEN_SIZE
            );
            launch_pdl(use_pdl, k_tc_fp8_splitk_noatomic_b8<1024>, dim3(HIDDEN_SIZE / 16, 10), dim3(128), 0, stream,
                (const uint8_t*)d_x_mxfp8_w, (const uint8_t*)d_x_mxfp8_s,
                df_fc_fp8_w, df_fc_fp8_s, d_df_part, (__nv_bfloat16*)nullptr, N, HIDDEN_SIZE, 5 * HIDDEN_SIZE
            );
            k_plain_rmsnorm_2048<<<N, 256, 0, stream>>>(
                nullptr, df_hidden_norm, d_df_ctx_h, d_x_mxfp8_w, d_x_mxfp8_s, d_df_part
            );
            for (int l = 0; l < DFLASH_NUM_LAYERS; ++l) {
                const auto& dl = df_layers[l];
                launch_pdl(use_pdl, k_tc_fp8_splitk_noatomic_b8<512>, dim3(512 / 16, 4), dim3(128), 0, stream,
                    (const uint8_t*)d_x_mxfp8_w, (const uint8_t*)d_x_mxfp8_s,
                    dl.qkv_fp8_w + (size_t)2048 * HIDDEN_SIZE, dl.qkv_fp8_s + 2048,
                    d_df_part, (__nv_bfloat16*)nullptr, N, 512, HIDDEN_SIZE
                );
                k_dflash_ctx_kv_store<<<dim3(N, 2), 128, 0, stream>>>(
                    nullptr, dl.k_norm, d_df_k_cache[l], d_df_v_cache[l], d_start_pos, d_df_part
                );
            }
        } else {
            launch_bf16_gemm<B_T>(d_aux_hidden, df_fc_bf16, d_df_ctx_h, N, HIDDEN_SIZE, 5 * HIDDEN_SIZE);
            k_plain_rmsnorm_2048<<<N, 256, 0, stream>>>(d_df_ctx_h, df_hidden_norm, d_df_ctx_h);
            for (int l = 0; l < DFLASH_NUM_LAYERS; ++l) {
                const auto& dl = df_layers[l];
                launch_bf16_gemm<B_T>(d_df_ctx_h, dl.qkv_bf16 + (size_t)2048 * HIDDEN_SIZE,
                                      d_df_ctx_kv, N, 512, HIDDEN_SIZE);
                k_dflash_ctx_kv_store<<<dim3(N, 2), 128, 0, stream>>>(
                    d_df_ctx_kv, dl.k_norm, d_df_k_cache[l], d_df_v_cache[l], d_start_pos
                );
            }
        }
    }

    // DFlash2: Device-only draft block (Wave 15 ZERO-ATOMIC fused pipeline!)
    // Collapses ~115 kernels -> ~61 kernels, FP8 aconv/mconv/sel.hproj, 16-warp selector!
    void dflash2_draft_block_dev(const int* d_ctx_len) {
        k_embed_lookup<<<dim3(8, 8), 256, 0, stream>>>(d_df_mask_ids, embed_tokens, d_df_res);
        k_plain_rmsnorm_2048<<<8, 256, 0, stream>>>(
            d_df_res, df_layers[0].in_norm, d_df_h,
            dflash_use_fp8 ? d_x_mxfp8_w : nullptr,
            dflash_use_fp8 ? d_x_mxfp8_s : nullptr
        );

        for (int l = 0; l < DFLASH_NUM_LAYERS; ++l) {
            const auto& dl = df_layers[l];
            const __nv_bfloat16* next_n = (l + 1 < DFLASH_NUM_LAYERS) ? df_layers[l + 1].in_norm : df_norm;

            if (dflash_use_fp8) {
                // Attention grouped conv prepare (FP8 4-split aconv_proj -> fused conv + inline MXFP8/NVFP4!)
                launch_pdl(use_pdl, k_tc_fp8_splitk_noatomic_b8<512>, dim3(512 / 16, 4), dim3(128), 0, stream,
                    (const uint8_t*)d_x_mxfp8_w, (const uint8_t*)d_x_mxfp8_s,
                    (const uint8_t*)dl.aconv_proj_fp8, (const float*)dl.aconv_proj_sc,
                    d_df_part, (__nv_bfloat16*)nullptr, 8, 512, HIDDEN_SIZE
                );
                if (dflash_nvfp4_attn) {
                    launch_pdl(use_pdl, k_dflash_grouped_conv_nvfp4, dim3(8), dim3(128), 0, stream,
                        (const __nv_bfloat16*)d_df_h, d_df_conv_c, dl.aconv_base,
                        d_df_x_nvfp4_w, d_df_x_nvfp4_s, d_df_x_nvfp4_s2, (const float*)d_df_part
                    );
                    launch_pdl(use_pdl, k_tc_nvfp4_splitk_noatomic_b8<512>, dim3(2560 / 16, 4), dim3(128), 0, stream,
                        (const uint8_t*)d_df_x_nvfp4_w, (const uint8_t*)d_df_x_nvfp4_s, (const float*)d_df_x_nvfp4_s2,
                        (const uint8_t*)dl.qkv_fp4_w, (const uint8_t*)dl.qkv_fp4_s, (const float*)dl.qkv_fp4_s2,
                        d_df_part, 8, 2560, HIDDEN_SIZE
                    );
                } else {
                    k_dflash_grouped_conv<<<dim3(8, 8), 256, 0, stream>>>(
                        d_df_h, d_df_conv_c, dl.aconv_base, d_df_tmp, 0, 8, d_x_mxfp8_w, d_x_mxfp8_s, d_df_part
                    );
                    launch_pdl(use_pdl, k_tc_fp8_splitk_noatomic_b8<512>, dim3(2560 / 16, 4), dim3(128), 0, stream,
                        (const uint8_t*)d_x_mxfp8_w, (const uint8_t*)d_x_mxfp8_s,
                        dl.qkv_fp8_w, dl.qkv_fp8_s, d_df_part, (__nv_bfloat16*)nullptr, 8, 2560, HIDDEN_SIZE
                    );
                }
                launch_pdl(use_pdl, k_dflash_block_qknorm_rope, dim3(8, 18), dim3(128), 0, stream,
                    (const __nv_bfloat16*)nullptr, dl.q_norm, dl.k_norm, d_df_q, d_df_kblk, d_df_vblk, d_ctx_len, (const float*)d_df_part
                );
                if (dflash_nvfp4_attn) {
                    dispatch_dflash_sliding_attn(l, d_ctx_len, nullptr, nullptr, use_pdl);
                    k_quant_dflash_x_nvfp4_interleaved<<<8, 128, 0, stream>>>(
                        d_df_tmp, d_df_x_nvfp4_w, d_df_x_nvfp4_s, d_df_x_nvfp4_s2
                    );
                    launch_pdl(use_pdl, k_tc_nvfp4_splitk_noatomic_b8<512>, dim3(HIDDEN_SIZE / 16, 4), dim3(128), 0, stream,
                        (const uint8_t*)d_df_x_nvfp4_w, (const uint8_t*)d_df_x_nvfp4_s, (const float*)d_df_x_nvfp4_s2,
                        (const uint8_t*)dl.o_fp4_w, (const uint8_t*)dl.o_fp4_s, (const float*)dl.o_fp4_s2,
                        d_df_part, 8, HIDDEN_SIZE, HIDDEN_SIZE
                    );
                } else {
                    dispatch_dflash_sliding_attn(l, d_ctx_len, d_x_mxfp8_w, d_x_mxfp8_s, use_pdl);
                    launch_pdl(use_pdl, k_tc_fp8_splitk_noatomic_b8<512>, dim3(HIDDEN_SIZE / 16, 4), dim3(128), 0, stream,
                        (const uint8_t*)d_x_mxfp8_w, (const uint8_t*)d_x_mxfp8_s,
                        dl.o_fp8_w, dl.o_fp8_s, d_df_part, (__nv_bfloat16*)nullptr, 8, HIDDEN_SIZE, HIDDEN_SIZE
                    );
                }
                launch_pdl(use_pdl, k_dflash_conv_finish_add_rmsnorm<4>, dim3(8), dim3(256), 0, stream,
                    (const float*)d_df_part, (const __nv_bfloat16*)nullptr, (const __nv_bfloat16*)d_df_conv_c,
                    dl.aconv_base, d_df_res, dl.post_norm, d_df_h, d_x_mxfp8_w, d_x_mxfp8_s
                );

                // MLP grouped conv prepare + SwiGLU MLP + fused conv finish + add + next norm (+ inline MXFP8!)
                launch_pdl(use_pdl, k_tc_fp8_splitk_noatomic_b8<512>, dim3(512 / 16, 4), dim3(128), 0, stream,
                    (const uint8_t*)d_x_mxfp8_w, (const uint8_t*)d_x_mxfp8_s,
                    (const uint8_t*)dl.mconv_proj_fp8, (const float*)dl.mconv_proj_sc,
                    d_df_part, (__nv_bfloat16*)nullptr, 8, 512, HIDDEN_SIZE
                );
                if (dflash_nvfp4_mlp) {
                    launch_pdl(use_pdl, k_dflash_grouped_conv_nvfp4, dim3(8), dim3(128), 0, stream,
                        (const __nv_bfloat16*)d_df_h, d_df_conv_c, dl.mconv_base,
                        d_df_x_nvfp4_w, d_df_x_nvfp4_s, d_df_x_nvfp4_s2, (const float*)d_df_part
                    );
                    launch_pdl(use_pdl, k_tc_nvfp4_nosplit_b8, dim3((2 * DFLASH_INTER) / 32), dim3(128), 0, stream,
                        (const uint8_t*)d_df_x_nvfp4_w, (const uint8_t*)d_df_x_nvfp4_s, (const float*)d_df_x_nvfp4_s2,
                        (const uint8_t*)dl.gu_fp4_w, (const uint8_t*)dl.gu_fp4_s, (const float*)dl.gu_fp4_s2,
                        d_df_gu, 8, 2 * DFLASH_INTER
                    );
                    launch_pdl(use_pdl, k_dflash_swiglu_nvfp4, dim3(8), dim3(384), 0, stream,
                        (const __nv_bfloat16*)d_df_gu, d_df_x_nvfp4_w, d_df_x_nvfp4_s, d_df_x_nvfp4_s2
                    );
                    launch_pdl(use_pdl, k_tc_nvfp4_splitk_noatomic_b8<2048>, dim3(HIDDEN_SIZE / 16, 3), dim3(128), 0, stream,
                        (const uint8_t*)d_df_x_nvfp4_w, (const uint8_t*)d_df_x_nvfp4_s, (const float*)d_df_x_nvfp4_s2,
                        (const uint8_t*)dl.dn_fp4_w, (const uint8_t*)dl.dn_fp4_s, (const float*)dl.dn_fp4_s2,
                        d_df_part, 8, HIDDEN_SIZE, DFLASH_INTER
                    );
                    launch_pdl(use_pdl, k_dflash_conv_finish_add_rmsnorm<3>, dim3(8), dim3(256), 0, stream,
                        (const float*)d_df_part, (const __nv_bfloat16*)nullptr, (const __nv_bfloat16*)d_df_conv_c,
                        dl.mconv_base, d_df_res, next_n, d_df_h, d_x_mxfp8_w, d_x_mxfp8_s
                    );
                } else {
                    k_dflash_grouped_conv<<<dim3(8, 8), 256, 0, stream>>>(
                        d_df_h, d_df_conv_c, dl.mconv_base, d_df_tmp, 0, 8, d_x_mxfp8_w, d_x_mxfp8_s, d_df_part
                    );
                    launch_pdl(use_pdl, k_tc_fp8_nosplit_b8, dim3((2 * DFLASH_INTER) / 32), dim3(128), 0, stream,
                        (const uint8_t*)d_x_mxfp8_w, (const uint8_t*)d_x_mxfp8_s,
                        dl.gu_fp8_w, dl.gu_fp8_s, d_df_gu, 8, 2 * DFLASH_INTER, HIDDEN_SIZE
                    );
                    k_dflash_swiglu<<<dim3(8, DFLASH_INTER / 256), 256, 0, stream>>>(
                        d_df_gu, d_df_act, 8, d_x_mxfp8_w, d_x_mxfp8_s, nullptr
                    );
                    launch_pdl(use_pdl, k_tc_fp8_splitk_noatomic_b8<1024>, dim3(HIDDEN_SIZE / 16, 6), dim3(128), 0, stream,
                        (const uint8_t*)d_x_mxfp8_w, (const uint8_t*)d_x_mxfp8_s,
                        dl.dn_fp8_w, dl.dn_fp8_s, d_df_part, (__nv_bfloat16*)nullptr, 8, HIDDEN_SIZE, DFLASH_INTER
                    );
                    k_dflash_conv_finish_add_rmsnorm<6><<<8, 256, 0, stream>>>(
                        d_df_part, nullptr, d_df_conv_c, dl.mconv_base, d_df_res, next_n, d_df_h, d_x_mxfp8_w, d_x_mxfp8_s
                    );
                }
            } else {
                launch_bf16_gemm<8>(d_df_h, dl.aconv_proj, d_df_conv_c, 8, 512, HIDDEN_SIZE);
                k_dflash_grouped_conv<<<dim3(8, 8), 256, 0, stream>>>(d_df_h, d_df_conv_c, dl.aconv_base, d_df_tmp, 0, 8);
                launch_bf16_gemm<8>(d_df_tmp, dl.qkv_bf16, d_df_qkv, 8, 2560, HIDDEN_SIZE);
                k_dflash_block_qknorm_rope<<<dim3(8, 18), 128, 0, stream>>>(
                    d_df_qkv, dl.q_norm, dl.k_norm, d_df_q, d_df_kblk, d_df_vblk, d_ctx_len
                );
                dispatch_dflash_sliding_attn(l, d_ctx_len, nullptr, nullptr, false);
                launch_bf16_gemm<8>(d_df_tmp, dl.o_bf16, d_df_h, 8, HIDDEN_SIZE, HIDDEN_SIZE);
                k_dflash_grouped_conv<<<dim3(8, 8), 256, 0, stream>>>(d_df_h, d_df_conv_c, dl.aconv_base, d_df_tmp, 1, 8);
                k_add_plain_rmsnorm_2048<<<8, 256, 0, stream>>>(d_df_tmp, d_df_res, dl.post_norm, d_df_h);

                launch_bf16_gemm<8>(d_df_h, dl.mconv_proj, d_df_conv_c, 8, 512, HIDDEN_SIZE);
                k_dflash_grouped_conv<<<dim3(8, 8), 256, 0, stream>>>(d_df_h, d_df_conv_c, dl.mconv_base, d_df_tmp, 0, 8);
                launch_bf16_gemm<8>(d_df_tmp, dl.gu_bf16, d_df_gu, 8, 2 * DFLASH_INTER, HIDDEN_SIZE);
                k_dflash_swiglu<<<dim3(8, DFLASH_INTER / 256), 256, 0, stream>>>(d_df_gu, d_df_act, 8);
                launch_bf16_gemm<8>(d_df_act, dl.dn_bf16, d_df_h, 8, HIDDEN_SIZE, DFLASH_INTER);
                k_dflash_grouped_conv<<<dim3(8, 8), 256, 0, stream>>>(d_df_h, d_df_conv_c, dl.mconv_base, d_df_tmp, 1, 8);
                k_add_plain_rmsnorm_2048<<<8, 256, 0, stream>>>(d_df_tmp, d_df_res, next_n, d_df_h);
            }
        }

        // Proposal slots are positions 1..7 (d_df_h + HIDDEN_SIZE)!
        const __nv_bfloat16* prop_h = d_df_h + HIDDEN_SIZE;
        if (dflash_nvfp4_lm) {
            k_quant_dflash_x_nvfp4_interleaved<<<7, 128, 0, stream>>>(
                prop_h, d_df_x_nvfp4_w, d_df_x_nvfp4_s, d_df_x_nvfp4_s2
            );
            launch_pdl(use_pdl, k_tc_dflash_lmhead_nvfp4_ldg128, dim3(DF_TOPK_BLOCKS), dim3(128), 0, stream,
                (const uint8_t*)d_df_x_nvfp4_w, (const uint8_t*)d_df_x_nvfp4_s, (const float*)d_df_x_nvfp4_s2,
                (const uint8_t*)d_lm_nvfp4_w, (const uint8_t*)d_lm_nvfp4_s, (const float*)d_lm_nvfp4_s2,
                d_df_part_v, d_df_part_i, df_vocab_limit, (const int*)d_df_extra_ids, (const int*)d_df_num_extra
            );
        } else {
            k_tc_dflash_lmhead_topk16_stage1_fp8<<<DF_TOPK_BLOCKS, 128, 0, stream>>>(
                prop_h, lm_head_fp8_w, lm_head_fp8_s, d_df_part_v, d_df_part_i
            );
        }
        launch_pdl(use_pdl, k_dflash_lmhead_topk16_stage2, dim3(7), dim3(128), 0, stream,
            (const float*)d_df_part_v, (const int*)d_df_part_i, d_df_cand_v, d_df_cand_i
        );
        if (dflash_use_fp8) {
            launch_pdl(use_pdl, k_tc_fp8_splitk_noatomic_b8<512>, dim3(DFLASH_SEL_RANK / 16, 4), dim3(128), 0, stream,
                (const uint8_t*)(d_x_mxfp8_w + HIDDEN_SIZE), (const uint8_t*)(d_x_mxfp8_s + (HIDDEN_SIZE >> 5)),
                (const uint8_t*)df_sel_hproj_fp8, (const float*)df_sel_hproj_sc,
                d_df_part, (__nv_bfloat16*)nullptr, 7, DFLASH_SEL_RANK, HIDDEN_SIZE
            );
            launch_pdl(use_pdl, k_dflash2_selector_greedy, dim3(1), dim3(512), 0, stream,
                (const int64_t*)d_df_mask_ids, (const int64_t*)d_df_cand_i, (const float*)d_df_cand_v,
                (const __nv_bfloat16*)nullptr, df_sel_pred_cb, df_sel_succ_cb, d_df_block_ids, (const float*)d_df_part
            );
        } else {
            launch_bf16_gemm<8>(prop_h, df_sel_hproj, d_df_hproj, 7, DFLASH_SEL_RANK, HIDDEN_SIZE);
            k_dflash2_selector_greedy<<<1, 512, 0, stream>>>(
                d_df_mask_ids, d_df_cand_i, d_df_cand_v, d_df_hproj,
                df_sel_pred_cb, df_sel_succ_cb, d_df_block_ids
            );
        }
    }

    // Helper: update host-tracked prev2 PLE tokens via pushbuffer immediate (zero host-DMA race!)
    void sync_ple_prev2(const std::vector<int64_t>& all_toks) {
        size_t n = all_toks.size();
        int64_t a = (n >= 2) ? all_toks[n - 2] : PLE_EOS_TOKEN_ID;
        int64_t b = (n >= 1) ? all_toks[n - 1] : PLE_EOS_TOKEN_ID;
        k_set_i64x2<<<1, 1, 0, stream>>>(d_ple_prev_ctx, a, b);
    }

    // Complete Generation: No-Spec Autoregressive (B=1) — 100% Static CUDA Graph!
    std::vector<int64_t> generate_nospec(const std::vector<int64_t>& prompt_ids, int max_new_tokens, double& out_tps, bool stream_tokens = false) {
        if ((int)prompt_ids.size() + max_new_tokens > max_seq) {
            fprintf(stderr, "ERROR: prompt (%zu) + max_new (%d) exceeds --max-seq %d! Pass --max-seq %zu (and --kv int4 for >256K).\n",
                    prompt_ids.size(), max_new_tokens, max_seq, prompt_ids.size() + max_new_tokens);
            std::exit(1);
        }
        reset_state();
        std::vector<int64_t> hist;
        hist.reserve(prompt_ids.size() + max_new_tokens);

        const bool use_sampling = (enable_sampling && sample_cfg.temp > 0.0f);
        std::mt19937_64 rng(sample_cfg.seed);
        const bool use_short_graph = (qsa_sparse && kv_mode != 0 && (int)prompt_ids.size() + max_new_tokens <= QSA_TOKEN_BUDGET + 3);
        auto pt0 = std::chrono::high_resolution_clock::now();
        int pos = 0;
        int64_t next_tok = 0;
        if (use_chunked_prefill && (int)prompt_ids.size() > 32) {
            while (pos < (int)prompt_ids.size()) {
                int chunk = std::min(pf_max_c, (int)prompt_ids.size() - pos);
                int64_t ple_a = (pos >= 2) ? prompt_ids[pos - 2] : PLE_EOS_TOKEN_ID;
                int64_t ple_b = (pos >= 1) ? prompt_ids[pos - 1] : PLE_EOS_TOKEN_ID;
                bool is_last = (pos + chunk == (int)prompt_ids.size());
                forward_prefill_chunk(prompt_ids.data() + pos, chunk, pos, ple_a, ple_b, false, is_last);
                for (int i = 0; i < chunk; ++i) hist.push_back(prompt_ids[pos + i]);
                pos += chunk;
                if (is_last) {
                    if (use_sampling) {
                        CUDA_CHECK(cudaMemcpyAsync(h_topk_v_pin, d_topk_v, q4_sample::SAMPLE_TOPK * sizeof(float), cudaMemcpyDeviceToHost, stream));
                        CUDA_CHECK(cudaMemcpyAsync(h_topk_i_pin, d_topk_i, q4_sample::SAMPLE_TOPK * sizeof(int),   cudaMemcpyDeviceToHost, stream));
                        CUDA_CHECK(cudaStreamSynchronize(stream));
                        next_tok = q4_sample::sample_from_dist(q4_sample::build_sample_dist(h_topk_v_pin, h_topk_i_pin, sample_cfg), rng);
                    } else {
                        CUDA_CHECK(cudaMemcpyAsync(h_pred_pin, d_tok_out, sizeof(int64_t), cudaMemcpyDeviceToHost, stream));
                        CUDA_CHECK(cudaStreamSynchronize(stream));
                        next_tok = h_pred_pin[0];
                    }
                }
            }
        } else {
            while (pos < (int)prompt_ids.size()) {
                int chunk = std::min(8, (int)prompt_ids.size() - pos);
                sync_ple_prev2(hist);
                set_pos_async(pos);
                CUDA_CHECK(cudaMemcpyAsync(d_tok_in, prompt_ids.data() + pos, chunk * sizeof(int64_t), cudaMemcpyHostToDevice, stream));
                bool is_last = (pos + chunk == (int)prompt_ids.size());
                forward_target<8>(d_tok_in, chunk, d_pos, false, false, is_last, !use_short_graph);
                for (int i = 0; i < chunk; ++i) hist.push_back(prompt_ids[pos + i]);
                pos += chunk;
                if (is_last) {
                    if (use_sampling) {
                        CUDA_CHECK(cudaMemcpyAsync(h_topk_v_pin, d_topk_v, (size_t)chunk * q4_sample::SAMPLE_TOPK * sizeof(float), cudaMemcpyDeviceToHost, stream));
                        CUDA_CHECK(cudaMemcpyAsync(h_topk_i_pin, d_topk_i, (size_t)chunk * q4_sample::SAMPLE_TOPK * sizeof(int),   cudaMemcpyDeviceToHost, stream));
                        CUDA_CHECK(cudaStreamSynchronize(stream));
                        int off = (chunk - 1) * q4_sample::SAMPLE_TOPK;
                        next_tok = q4_sample::sample_from_dist(q4_sample::build_sample_dist(h_topk_v_pin + off, h_topk_i_pin + off, sample_cfg), rng);
                    } else {
                        CUDA_CHECK(cudaMemcpyAsync(h_pred_pin, d_tok_out, chunk * sizeof(int64_t), cudaMemcpyDeviceToHost, stream));
                        CUDA_CHECK(cudaStreamSynchronize(stream));
                        next_tok = h_pred_pin[chunk - 1];
                    }
                }
            }
        }
        auto pt1 = std::chrono::high_resolution_clock::now();
        last_ttft_s = std::chrono::duration<double>(pt1 - pt0).count();
        last_prefill_tps = (last_ttft_s > 0.0) ? ((double)prompt_ids.size() / last_ttft_s) : 0.0;

        std::vector<int64_t> gen;
        gen.push_back(next_tok);
        if (stream_tokens) { printf("T %lld\n", (long long)next_tok); fflush(stdout); }

        cudaGraphExec_t b1_g = use_short_graph ? graph_b1_short : graph_b1;
        auto t0 = std::chrono::high_resolution_clock::now();
        for (int step = 1; step < max_new_tokens; ++step) {
            if (stop_ids.count(next_tok)) break;
            sync_ple_prev2(hist);
            set_pos_async(pos);
            k_set_i64<<<1, 1, 0, stream>>>(d_tok_in, next_tok);
            CUDA_CHECK(cudaGraphLaunch(b1_g, stream));
            hist.push_back(next_tok);
            pos++;
            if (use_sampling) {
                CUDA_CHECK(cudaMemcpyAsync(h_topk_v_pin, d_topk_v, q4_sample::SAMPLE_TOPK * sizeof(float), cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaMemcpyAsync(h_topk_i_pin, d_topk_i, q4_sample::SAMPLE_TOPK * sizeof(int),   cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                next_tok = q4_sample::sample_from_dist(q4_sample::build_sample_dist(h_topk_v_pin, h_topk_i_pin, sample_cfg), rng);
            } else {
                CUDA_CHECK(cudaMemcpyAsync(h_pred_pin, d_tok_out, sizeof(int64_t), cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                next_tok = h_pred_pin[0];
            }
            gen.push_back(next_tok);
            if (stream_tokens) { printf("T %lld\n", (long long)next_tok); fflush(stdout); }
        }
        auto t1 = std::chrono::high_resolution_clock::now();
        double dt = std::chrono::duration<double>(t1 - t0).count();
        out_tps = (gen.size() > 1) ? ((gen.size() - 1) / dt) : 0.0;
        return gen;
    }

    // Complete Generation: 100%-Lossless DFlash2 (or Hybrid DFlash2 + Suffix-Tree N-Gram) Speculation (B=8)
    // When use_suffix=true: scans prompt+output history (< 2us on CPU) for a matching 4-gram ending at
    // anchor_tok; on a hit, skips DFlash2 drafting completely (0.00 ms draft!) and verifies the exact
    // suffix continuation via graph_b8_verify (100% lossless greedy verification!).
    std::vector<int64_t> generate_dflash2(
        const std::vector<int64_t>& prompt_ids, int max_new_tokens,
        double& out_tps, double& out_avg_accept,
        bool use_suffix = false, int* out_suffix_hits = nullptr, int* out_total_steps = nullptr,
        bool stream_tokens = false
    ) {
        if ((int)prompt_ids.size() + max_new_tokens + 8 > max_seq) {
            fprintf(stderr, "ERROR: prompt (%zu) + max_new (%d) + 8 exceeds --max-seq %d! Pass --max-seq %zu (and --kv int4 for >256K).\n",
                    prompt_ids.size(), max_new_tokens, max_seq, prompt_ids.size() + max_new_tokens + 8);
            std::exit(1);
        }
        reset_state();
        std::vector<int64_t> hist;
        hist.reserve(prompt_ids.size() + max_new_tokens + 16);

        const bool use_sampling = (enable_sampling && sample_cfg.temp > 0.0f);
        std::mt19937_64 rng(sample_cfg.seed);
        const bool use_short_graph = (qsa_sparse && kv_mode != 0 && (int)prompt_ids.size() + max_new_tokens <= QSA_TOKEN_BUDGET + 3);
        auto pt0 = std::chrono::high_resolution_clock::now();
        int pos = 0;
        int64_t anchor_tok = 0;
        const int df_win_start = std::max(0, (int)prompt_ids.size() - DFLASH_SLIDING_WIN);
        if (use_chunked_prefill && (int)prompt_ids.size() > 32) {
            while (pos < (int)prompt_ids.size()) {
                int chunk = std::min(pf_max_c, (int)prompt_ids.size() - pos);
                int64_t ple_a = (pos >= 2) ? prompt_ids[pos - 2] : PLE_EOS_TOKEN_ID;
                int64_t ple_b = (pos >= 1) ? prompt_ids[pos - 1] : PLE_EOS_TOKEN_ID;
                bool need_aux = (pos + chunk > df_win_start);
                bool is_last  = (pos + chunk == (int)prompt_ids.size());
                forward_prefill_chunk(prompt_ids.data() + pos, chunk, pos, ple_a, ple_b, need_aux, is_last);
                if (need_aux) {
                    int skip = std::max(0, df_win_start - pos);
                    for (int off = skip; off < chunk; off += 8) {
                        int n = std::min(8, chunk - off);
                        CUDA_CHECK(cudaMemcpyAsync(
                            d_aux_hidden, d_pf_aux_hidden + (size_t)off * 5 * HIDDEN_SIZE,
                            (size_t)n * 5 * HIDDEN_SIZE * sizeof(__nv_bfloat16),
                            cudaMemcpyDeviceToDevice, stream
                        ));
                        set_pos_async(pos + off);
                        dflash2_append_context<8>(n, d_pos);
                    }
                }
                for (int i = 0; i < chunk; ++i) hist.push_back(prompt_ids[pos + i]);
                pos += chunk;
                if (is_last) {
                    if (use_sampling) {
                        CUDA_CHECK(cudaMemcpyAsync(h_topk_v_pin, d_topk_v, q4_sample::SAMPLE_TOPK * sizeof(float), cudaMemcpyDeviceToHost, stream));
                        CUDA_CHECK(cudaMemcpyAsync(h_topk_i_pin, d_topk_i, q4_sample::SAMPLE_TOPK * sizeof(int),   cudaMemcpyDeviceToHost, stream));
                        CUDA_CHECK(cudaStreamSynchronize(stream));
                        anchor_tok = q4_sample::sample_from_dist(q4_sample::build_sample_dist(h_topk_v_pin, h_topk_i_pin, sample_cfg), rng);
                    } else {
                        CUDA_CHECK(cudaMemcpyAsync(h_pred_pin, d_tok_out, sizeof(int64_t), cudaMemcpyDeviceToHost, stream));
                        CUDA_CHECK(cudaStreamSynchronize(stream));
                        anchor_tok = h_pred_pin[0];
                    }
                }
            }
        } else {
            while (pos < (int)prompt_ids.size()) {
                int chunk = std::min(8, (int)prompt_ids.size() - pos);
                sync_ple_prev2(hist);
                set_pos_async(pos);
                CUDA_CHECK(cudaMemcpyAsync(d_tok_in, prompt_ids.data() + pos, chunk * sizeof(int64_t), cudaMemcpyHostToDevice, stream));
                bool need_aux = (pos + chunk > df_win_start);
                bool is_last  = (pos + chunk == (int)prompt_ids.size());
                forward_target<8>(d_tok_in, chunk, d_pos, need_aux, false, is_last, !use_short_graph);
                if (need_aux) dflash2_append_context<8>(chunk, d_pos);
                for (int i = 0; i < chunk; ++i) hist.push_back(prompt_ids[pos + i]);
                pos += chunk;
                if (is_last) {
                    if (use_sampling) {
                        CUDA_CHECK(cudaMemcpyAsync(h_topk_v_pin, d_topk_v, (size_t)chunk * q4_sample::SAMPLE_TOPK * sizeof(float), cudaMemcpyDeviceToHost, stream));
                        CUDA_CHECK(cudaMemcpyAsync(h_topk_i_pin, d_topk_i, (size_t)chunk * q4_sample::SAMPLE_TOPK * sizeof(int),   cudaMemcpyDeviceToHost, stream));
                        CUDA_CHECK(cudaStreamSynchronize(stream));
                        int off = (chunk - 1) * q4_sample::SAMPLE_TOPK;
                        anchor_tok = q4_sample::sample_from_dist(q4_sample::build_sample_dist(h_topk_v_pin + off, h_topk_i_pin + off, sample_cfg), rng);
                    } else {
                        CUDA_CHECK(cudaMemcpyAsync(h_pred_pin, d_tok_out, chunk * sizeof(int64_t), cudaMemcpyDeviceToHost, stream));
                        CUDA_CHECK(cudaStreamSynchronize(stream));
                        anchor_tok = h_pred_pin[chunk - 1];
                    }
                }
            }
        }
        auto pt1 = std::chrono::high_resolution_clock::now();
        last_ttft_s = std::chrono::duration<double>(pt1 - pt0).count();
        last_prefill_tps = (last_ttft_s > 0.0) ? ((double)prompt_ids.size() / last_ttft_s) : 0.0;

        // Populate dynamic prompt+output token shortlist bonus (any unique token >= df_vocab_limit)
        std::unordered_set<int> seen_extra;
        int n_extra = 0;
        if (df_vocab_limit < VOCAB_SIZE) {
            std::vector<int> extra_ids;
            for (int64_t tid : prompt_ids) {
                if (tid >= df_vocab_limit && tid < VOCAB_SIZE && seen_extra.insert((int)tid).second) {
                    extra_ids.push_back((int)tid);
                    if (extra_ids.size() >= 512) break;
                }
            }
            n_extra = (int)extra_ids.size();
            if (n_extra > 0) {
                CUDA_CHECK(cudaMemcpyAsync(d_df_extra_ids, extra_ids.data(), n_extra * sizeof(int), cudaMemcpyHostToDevice, stream));
            }
            k_set_int<<<1, 1, 0, stream>>>(d_df_num_extra, n_extra);
        } else {
            k_set_int<<<1, 1, 0, stream>>>(d_df_num_extra, 0);
        }

        std::vector<int64_t> gen;
        gen.push_back(anchor_tok);
        if (stream_tokens) { printf("T %lld\n", (long long)anchor_tok); fflush(stdout); }

        int verify_steps = 0;
        int total_accepted = 0;
        int suffix_hits = 0;
        int pending_acc = 0;
        int pending_pos = 0;
        auto t0 = std::chrono::high_resolution_clock::now();

        while ((int)gen.size() < max_new_tokens && !stop_ids.count(anchor_tok)) {
            // Check 4-gram suffix match over [hist..., anchor_tok] (< 2 us!)
            bool did_suffix = false;
            if (use_suffix && hist.size() >= 12) {
                int n = (int)hist.size();
                int64_t t3 = anchor_tok, t2 = hist[n - 1], t1 = hist[n - 2], t0_s = hist[n - 3];
                int min_i = std::max(3, n - 65536);
                for (int i = n - 8; i >= min_i; --i) {
                    if (hist[i] == t3 && hist[i - 1] == t2 && hist[i - 2] == t1 && hist[i - 3] == t0_s) {
                        h_tok_pin[0] = anchor_tok;
                        for (int k = 1; k < 8; ++k) h_tok_pin[k] = hist[i + k];
                        did_suffix = true;
                        break;
                    }
                }
            }

            size_t hn = hist.size();
            int64_t ple_a = (hn >= 2) ? hist[hn - 2] : PLE_EOS_TOKEN_ID;
            int64_t ple_b = (hn >= 1) ? hist[hn - 1] : PLE_EOS_TOKEN_ID;

            if (did_suffix) {
                k_set_spec_step_args<<<1, 1, 0, stream>>>(
                    d_pos_commit, pending_pos, d_pos, pos, d_df_mask_ids, anchor_tok, d_ple_prev_ctx, ple_a, ple_b
                );
                if (pending_acc > 0) {
                    CUDA_CHECK(cudaGraphLaunch(use_short_graph ? graph_commit_rb_short[pending_acc] : graph_commit_rb[pending_acc], stream));
                }
                CUDA_CHECK(cudaMemcpyAsync(d_df_block_ids, h_tok_pin, 8 * sizeof(int64_t), cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaGraphLaunch(use_short_graph ? graph_b8_verify_short : graph_b8_verify, stream));
                suffix_hits++;
            } else {
                // WAVE 12 ZERO-STALL MEGA-GRAPH:
                //   Step 0: draft + verify in ONE launch
                //   Step 1..N: rollback (stream_aux) || [append_context + draft (stream)] -> verify in ONE launch!
                k_set_spec_step_args<<<1, 1, 0, stream>>>(
                    d_pos_commit, pending_pos, d_pos, pos, d_df_mask_ids, anchor_tok, d_ple_prev_ctx, ple_a, ple_b
                );
                if (pending_acc > 0) {
                    CUDA_CHECK(cudaGraphLaunch(use_short_graph ? graph_commit_draft_verify_short[pending_acc] : graph_commit_draft_verify[pending_acc], stream));
                } else {
                    CUDA_CHECK(cudaGraphLaunch(use_short_graph ? graph_draft_verify_short : graph_draft_verify, stream));
                }
            }

            // Read proposed block & target predictions (pinned DMA)
            CUDA_CHECK(cudaMemcpyAsync(h_pred_pin,     d_df_block_ids, 8 * sizeof(int64_t), cudaMemcpyDeviceToHost, stream));
            if (use_sampling) {
                CUDA_CHECK(cudaMemcpyAsync(h_topk_v_pin, d_topk_v, (size_t)8 * q4_sample::SAMPLE_TOPK * sizeof(float), cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaMemcpyAsync(h_topk_i_pin, d_topk_i, (size_t)8 * q4_sample::SAMPLE_TOPK * sizeof(int),   cudaMemcpyDeviceToHost, stream));
            } else {
                CUDA_CHECK(cudaMemcpyAsync(h_pred_pin + 8, d_tok_out, 8 * sizeof(int64_t), cudaMemcpyDeviceToHost, stream));
            }
            CUDA_CHECK(cudaStreamSynchronize(stream));

            const int64_t* block_toks   = h_pred_pin;
            int acc_len = 1;
            int64_t next_anchor = 0;
            if (use_sampling) {
                // Exact lossless Leviathan et al. (2023) speculative verification against target top-k/top-p/temp dist!
                bool rejected = false;
                for (int k = 0; k < 7; ++k) {
                    auto dist = q4_sample::build_sample_dist(
                        h_topk_v_pin + k * q4_sample::SAMPLE_TOPK,
                        h_topk_i_pin + k * q4_sample::SAMPLE_TOPK,
                        sample_cfg
                    );
                    int64_t rej_tok = 0;
                    if (q4_sample::spec_verify_sample(dist, block_toks[k + 1], rng, rej_tok)) {
                        acc_len++;
                    } else {
                        next_anchor = rej_tok;
                        rejected = true;
                        break;
                    }
                }
                if (!rejected) {
                    auto dist7 = q4_sample::build_sample_dist(
                        h_topk_v_pin + 7 * q4_sample::SAMPLE_TOPK,
                        h_topk_i_pin + 7 * q4_sample::SAMPLE_TOPK,
                        sample_cfg
                    );
                    next_anchor = q4_sample::sample_from_dist(dist7, rng);
                }
            } else {
                const int64_t* target_preds = h_pred_pin + 8;
                // Exact lossless greedy verification:
                while (acc_len < 8 && block_toks[acc_len] == target_preds[acc_len - 1]) {
                    acc_len++;
                }
                next_anchor = target_preds[acc_len - 1];
            }

            // Defer commit+rollback to overlap 100% behind next step's DFlash2 draft!
            pending_acc = acc_len;
            pending_pos = pos;

            for (int i = 0; i < acc_len; ++i) {
                hist.push_back(block_toks[i]);
                if (df_vocab_limit < VOCAB_SIZE && n_extra < 512 &&
                    block_toks[i] >= df_vocab_limit && block_toks[i] < VOCAB_SIZE &&
                    seen_extra.insert((int)block_toks[i]).second) {
                    k_set_int<<<1, 1, 0, stream>>>(d_df_extra_ids + n_extra, (int)block_toks[i]);
                    n_extra++;
                    k_set_int<<<1, 1, 0, stream>>>(d_df_num_extra, n_extra);
                }
            }
            pos += acc_len;

            bool hit_stop = false;
            size_t prev_gen_sz = gen.size();
            for (int i = 1; i < acc_len && (int)gen.size() < max_new_tokens; ++i) {
                gen.push_back(block_toks[i]);
                if (stop_ids.count(block_toks[i])) { hit_stop = true; break; }
            }
            if (!hit_stop && (int)gen.size() < max_new_tokens) {
                gen.push_back(next_anchor);
                if (stop_ids.count(next_anchor)) hit_stop = true;
            }
            if (stream_tokens && gen.size() > prev_gen_sz) {
                printf("T ");
                for (size_t k = prev_gen_sz; k < gen.size(); ++k)
                    printf("%s%lld", (k > prev_gen_sz) ? "," : "", (long long)gen[k]);
                printf("\n");
                fflush(stdout);
            }

            anchor_tok = hit_stop ? PLE_EOS_TOKEN_ID : next_anchor;
            verify_steps++;
            total_accepted += acc_len;
        }

        CUDA_CHECK(cudaStreamSynchronize(stream));
        auto t1 = std::chrono::high_resolution_clock::now();
        double dt = std::chrono::duration<double>(t1 - t0).count();
        out_tps = (gen.size() > 1) ? ((gen.size() - 1) / dt) : 0.0;
        out_avg_accept = (verify_steps > 0) ? ((double)total_accepted / verify_steps) : 0.0;
        if (out_suffix_hits) *out_suffix_hits = suffix_hits;
        if (out_total_steps) *out_total_steps = verify_steps;
        return gen;
    }
    // Detailed per-component GPU profiler for B=1 and B=8 (Eager vs CUDA Graph!)
    void run_profile() {
        reset_state();
        int64_t tok8[8] = {1005, 42835, 20538, 6330, 25, 198, 262, 4071};
        CUDA_CHECK(cudaMemcpy(d_tok_in, tok8, sizeof(tok8), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_df_block_ids, tok8, sizeof(tok8), cudaMemcpyHostToDevice));
        // Warmup + put 64 tokens in KV cache
        for (int i = 0; i < 8; ++i) {
            set_pos_async(i * 8);
            forward_target<8>(d_tok_in, 8, d_pos, true, false, true);
        }
        set_pos_async(0);
        dflash2_append_context<8>(8, d_pos);
        set_pos_async(64);
        k_set_i64<<<1, 1, 0, stream>>>(d_df_mask_ids, tok8[7]);
        dflash2_draft_block_dev(d_pos);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        auto time_fn = [&](auto fn, int iters = 10) -> double {
            cudaEvent_t e0, e1;
            cudaEventCreate(&e0); cudaEventCreate(&e1);
            fn();
            CUDA_CHECK(cudaStreamSynchronize(stream));
            cudaEventRecord(e0, stream);
            for (int i = 0; i < iters; ++i) fn();
            cudaEventRecord(e1, stream);
            cudaEventSynchronize(e1);
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, e0, e1);
            cudaEventDestroy(e0); cudaEventDestroy(e1);
            return ms / iters;
        };

        auto profile_B = [&](auto tag_B, int B, const char* label) {
            using TagB = decltype(tag_B);
            constexpr int BT = TagB::value;
            const auto& gdn_l = layers[0];
            const auto& qsa_l = layers[3];
            set_pos_async(64);
            // Prepare valid worklist for layer 0 (Wave 17 8-Split 128-CTA Last-Block Router!)
            launch_pdl(use_pdl, k_tc_bf16_router_lastblk, dim3(NUM_EXPERTS / 16, 8), dim3(128), 0, stream,
                (const __nv_bfloat16*)d_x_in, gdn_l.router, d_router_part16, d_done_router, d_router_f32, B
            );
            k_moe_topk_and_pack_fast<false><<<1, 256, 0, stream>>>(d_router_f32, d_wl, B, nullptr, nullptr);
            int max_slots = std::min(MAX_ACT_SLOTS, B * TOP_K);
            int num_act = 0;
            CUDA_CHECK(cudaMemcpy(&num_act, &d_wl->num_active, sizeof(int), cudaMemcpyDeviceToHost));

            double t_hc1 = time_fn([&]() {
                run_hc_mix<TagB::value>(gdn_l.ahc, B, true, attn_mode != 2, false);
                k_hc_combine_part_and_norm<<<dim3(B, 4), 256, 0, stream>>>(
                    d_hyper, d_out_part8, nullptr, nullptr, gdn_l.mhc.norm, d_hyper_norm,
                    hc_use_fp8 ? d_hyper_mxfp8_w : nullptr, hc_use_fp8 ? d_hyper_mxfp8_s : nullptr, d_hc_inj_w
                );
            });
            double t_gdn_proj = time_fn([&]() {
                if (attn_mode == 1) {
                    launch_pdl(use_pdl, k_tc_mxfp6_nosplit_b8, dim3(12288 / 32), dim3(128), 0, stream,
                        (const uint8_t*)d_x_mxfp8_w, (const uint8_t*)d_x_mxfp8_s,
                        (const uint8_t*)gdn_l.qkv_fp6_lo4, (const uint8_t*)gdn_l.qkv_fp6_hi2, (const uint8_t*)gdn_l.qkv_fp6_sc,
                        d_qkvz, B, 12288, HIDDEN_SIZE
                    );
                    k_tc_bf16_ba_lastblk<<<dim3(4, 16), 64, 0, stream>>>(d_x_in, gdn_l.gdn_ba_w, d_ba_part16, d_done_ba, d_ba, B);
                    launch_pdl(use_pdl, k_tc_mxfp6_splitk_noatomic_b8<1024>, dim3(HIDDEN_SIZE / 16, 4), dim3(128), 0, stream,
                        (const uint8_t*)d_x_mxfp8_w, (const uint8_t*)d_x_mxfp8_s,
                        (const uint8_t*)gdn_l.out_fp6_lo4, (const uint8_t*)gdn_l.out_fp6_hi2, (const uint8_t*)gdn_l.out_fp6_sc,
                        d_out_part8, B, HIDDEN_SIZE, GDN_VAL_DIM
                    );
                } else if (attn_mode == 2) {
                    launch_pdl(use_pdl, k_quant_bf16_to_nvfp4_intl_b8<HIDDEN_SIZE>, dim3(B), dim3(128), 0, stream,
                        (const __nv_bfloat16*)d_x_in, d_x_nvfp4_w, d_x_nvfp4_s, d_x_nvfp4_s2
                    );
                    launch_pdl(use_pdl, k_tc_nvfp4_nosplit_b8, dim3(12288 / 32), dim3(128), 0, stream,
                        (const uint8_t*)d_x_nvfp4_w, (const uint8_t*)d_x_nvfp4_s, (const float*)d_x_nvfp4_s2,
                        (const uint8_t*)gdn_l.qkv_fp4_w, (const uint8_t*)gdn_l.qkv_fp4_s, (const float*)gdn_l.qkv_fp4_s2,
                        d_qkvz, B, 12288
                    );
                    k_tc_bf16_ba_lastblk<<<dim3(4, 16), 64, 0, stream>>>(d_x_in, gdn_l.gdn_ba_w, d_ba_part16, d_done_ba, d_ba, B);
                    launch_pdl(use_pdl, k_quant_bf16_to_nvfp4_intl_b8<GDN_VAL_DIM>, dim3(B), dim3(256), 0, stream,
                        (const __nv_bfloat16*)d_core_out, d_x_nvfp4_w, d_x_nvfp4_s, d_x_nvfp4_s2
                    );
                    launch_pdl(use_pdl, k_tc_nvfp4_splitk_noatomic_b8<1024>, dim3(HIDDEN_SIZE / 16, 4), dim3(128), 0, stream,
                        (const uint8_t*)d_x_nvfp4_w, (const uint8_t*)d_x_nvfp4_s, (const float*)d_x_nvfp4_s2,
                        (const uint8_t*)gdn_l.out_fp4_w, (const uint8_t*)gdn_l.out_fp4_s, (const float*)gdn_l.out_fp4_s2,
                        d_out_part8, B, HIDDEN_SIZE, GDN_VAL_DIM
                    );
                } else {
                    launch_pdl(use_pdl, k_tc_mxfp8_nosplit_b8, dim3(12288 / 32), dim3(128), 0, stream,
                        (const uint8_t*)d_x_mxfp8_w, (const uint8_t*)d_x_mxfp8_s,
                        gdn_l.gdn_qkvz_w, gdn_l.gdn_qkvz_s, d_qkvz, B, 12288, HIDDEN_SIZE
                    );
                    k_tc_bf16_ba_lastblk<<<dim3(4, 16), 64, 0, stream>>>(d_x_in, gdn_l.gdn_ba_w, d_ba_part16, d_done_ba, d_ba, B);
                    launch_pdl(use_pdl, k_tc_mxfp8_splitk_noatomic_b8<1024>, dim3(HIDDEN_SIZE / 16, 4), dim3(128), 0, stream,
                        (const uint8_t*)d_x_mxfp8_w, (const uint8_t*)d_x_mxfp8_s,
                        gdn_l.gdn_out_w, gdn_l.gdn_out_s, d_out_part8, (__nv_bfloat16*)nullptr, B, HIDDEN_SIZE, GDN_VAL_DIM
                    );
                }
            });
            double t_gdn_core = time_fn([&]() {
                k_gdn_conv1d_silu<<<GDN_CONV_DIM / 256, 256, 0, stream>>>(d_qkvz, gdn_l.gdn_conv, d_gdn_conv_state[0], (BT > 1) ? nullptr : d_gdn_conv_state[0], nullptr, B, (BT > 1) ? 0 : B, nullptr);
                k_fused_gdn_recurrent_v2<<<dim3(32, 16), 128, 0, stream>>>(d_qkvz, d_ba, gdn_l.gdn_neg_A, gdn_l.gdn_dt_bias, d_gdn_state[0], (BT > 1) ? nullptr : d_gdn_state[0], nullptr, d_core_out, B);
                k_gdn_rmsnorm_gated<<<dim3(B, 32), 128, 0, stream>>>(d_core_out, d_qkvz, gdn_l.gdn_norm, (attn_mode != 2) ? d_x_mxfp8_w : nullptr, (attn_mode != 2) ? d_x_mxfp8_s : nullptr);
            });
            double t_qsa_proj = time_fn([&]() {
                if (attn_mode == 1) {
                    launch_pdl(use_pdl, k_tc_mxfp6_nosplit_b8, dim3(9216 / 32), dim3(128), 0, stream,
                        (const uint8_t*)d_x_mxfp8_w, (const uint8_t*)d_x_mxfp8_s,
                        (const uint8_t*)qsa_l.qkv_fp6_lo4, (const uint8_t*)qsa_l.qkv_fp6_hi2, (const uint8_t*)qsa_l.qkv_fp6_sc,
                        d_qkvz, B, 9216, HIDDEN_SIZE
                    );
                    launch_pdl(use_pdl, k_tc_mxfp6_splitk_noatomic_b8<1024>, dim3(HIDDEN_SIZE / 16, 4), dim3(128), 0, stream,
                        (const uint8_t*)d_x_mxfp8_w, (const uint8_t*)d_x_mxfp8_s,
                        (const uint8_t*)qsa_l.out_fp6_lo4, (const uint8_t*)qsa_l.out_fp6_hi2, (const uint8_t*)qsa_l.out_fp6_sc,
                        d_out_part8, B, HIDDEN_SIZE, ATTN_Q_DIM
                    );
                } else if (attn_mode == 2) {
                    launch_pdl(use_pdl, k_quant_bf16_to_nvfp4_intl_b8<HIDDEN_SIZE>, dim3(B), dim3(128), 0, stream,
                        (const __nv_bfloat16*)d_x_in, d_x_nvfp4_w, d_x_nvfp4_s, d_x_nvfp4_s2
                    );
                    launch_pdl(use_pdl, k_tc_nvfp4_nosplit_b8, dim3(9216 / 32), dim3(128), 0, stream,
                        (const uint8_t*)d_x_nvfp4_w, (const uint8_t*)d_x_nvfp4_s, (const float*)d_x_nvfp4_s2,
                        (const uint8_t*)qsa_l.qkv_fp4_w, (const uint8_t*)qsa_l.qkv_fp4_s, (const float*)qsa_l.qkv_fp4_s2,
                        d_qkvz, B, 9216
                    );
                    launch_pdl(use_pdl, k_quant_bf16_to_nvfp4_intl_b8<ATTN_Q_DIM>, dim3(B), dim3(256), 0, stream,
                        (const __nv_bfloat16*)d_core_out, d_x_nvfp4_w, d_x_nvfp4_s, d_x_nvfp4_s2
                    );
                    launch_pdl(use_pdl, k_tc_nvfp4_splitk_noatomic_b8<1024>, dim3(HIDDEN_SIZE / 16, 4), dim3(128), 0, stream,
                        (const uint8_t*)d_x_nvfp4_w, (const uint8_t*)d_x_nvfp4_s, (const float*)d_x_nvfp4_s2,
                        (const uint8_t*)qsa_l.out_fp4_w, (const uint8_t*)qsa_l.out_fp4_s, (const float*)qsa_l.out_fp4_s2,
                        d_out_part8, B, HIDDEN_SIZE, ATTN_Q_DIM
                    );
                } else {
                    launch_pdl(use_pdl, k_tc_mxfp8_nosplit_b8, dim3(9216 / 32), dim3(128), 0, stream,
                        (const uint8_t*)d_x_mxfp8_w, (const uint8_t*)d_x_mxfp8_s,
                        qsa_l.attn_qkv_w, qsa_l.attn_qkv_s, d_qkvz, B, 9216, HIDDEN_SIZE
                    );
                    launch_pdl(use_pdl, k_tc_mxfp8_splitk_noatomic_b8<1024>, dim3(HIDDEN_SIZE / 16, 4), dim3(128), 0, stream,
                        (const uint8_t*)d_x_mxfp8_w, (const uint8_t*)d_x_mxfp8_s,
                        qsa_l.attn_o_w, qsa_l.attn_o_s, d_out_part8, (__nv_bfloat16*)nullptr, B, HIDDEN_SIZE, ATTN_Q_DIM
                    );
                }
            });
            double t_qsa_attn = time_fn([&]() {
                dispatch_qsa_kvappend(0, d_qkvz, qsa_l.attn_q_norm, qsa_l.attn_k_norm, d_q_rot, d_attn_gate, d_pos, -1, B);
                dispatch_qsa_splitkv<TagB::value>(0, B, d_pos, false);
            });
            double t_moe_route = time_fn([&]() {
                launch_pdl(use_pdl, k_tc_bf16_router_lastblk, dim3(NUM_EXPERTS / 16, 8), dim3(128), 0, stream,
                    (const __nv_bfloat16*)d_x_in, gdn_l.router, d_router_part16, d_done_router, d_router_f32, B
                );
                k_moe_topk_and_pack_fast<false><<<1, 256, 0, stream>>>(d_router_f32, d_wl, B, nullptr, nullptr);
            });
            if (moe_w4a4) {
                k_quant_bf16_to_nvfp4_intl_b8<HIDDEN_SIZE><<<B, 128, 0, stream>>>(d_x_in, d_x_nvfp4_w, d_x_nvfp4_s, d_x_nvfp4_s2);
            }
            double t_moe_gu = time_fn([&]() {
                if (moe_w4a4) {
                    launch_pdl(use_pdl, k_nvfp4_moe_gu_w4a4, dim3(max_slots, MOE_INTER / 16), dim3(128), 0, stream,
                        (const uint8_t*)d_x_nvfp4_w, (const uint8_t*)d_x_nvfp4_s, (const float*)d_x_nvfp4_s2,
                        (const MoeWorklist*)d_wl, gdn_l.gu_w, gdn_l.gu_s, gdn_l.gu_s2, reinterpret_cast<__half*>(d_moe_inter)
                    );
                } else {
                    k_nvfp4_moe_gu_f16tc<<<dim3(max_slots, MOE_INTER / 16), 128, 0, stream>>>(d_x_f16, d_wl, gdn_l.gu_w, gdn_l.gu_s, gdn_l.gu_s2, reinterpret_cast<__half*>(d_moe_inter));
                }
            });
            double t_moe_dn = time_fn([&]() {
                if (moe_w4a4) {
                    launch_pdl(use_pdl, k_nvfp4_moe_down_w4a4, dim3(max_slots, HIDDEN_SIZE / 32), dim3(128), 0, stream,
                        (const __half*)d_moe_inter, (const MoeWorklist*)d_wl, gdn_l.dn_w, gdn_l.dn_s, gdn_l.dn_s2, d_moe_part8
                    );
                } else {
                    k_nvfp4_moe_down_f16tc<<<dim3(max_slots, HIDDEN_SIZE / 32), 128, 0, stream>>>(reinterpret_cast<const __half*>(d_moe_inter), d_wl, gdn_l.dn_w, gdn_l.dn_s, gdn_l.dn_s2, d_moe_part8);
                }
            });
            double t_shared = time_fn([&]() {
                if (shared_mode == 2) {
                    launch_pdl(use_pdl, k_sh_gu_gate_mxfp8_lastblk_b8, dim3(17, 8), dim3(128), 0, stream,
                        (const uint8_t*)d_x_mxfp8_w, (const uint8_t*)d_x_mxfp8_s, (const __nv_bfloat16*)d_x_in,
                        (const uint8_t*)gdn_l.sh_gu_mxfp8_w, (const uint8_t*)gdn_l.sh_gu_mxfp8_s,
                        gdn_l.sh_gate, d_sh_gu_part4, d_sh_gate_part4, d_done_sh,
                        d_sh_inter_fp8, d_sh_inter_sc, d_sh_gate_sig, B
                    );
                    launch_pdl(use_pdl, k_sh_down_mxfp8_noatomic_b8, dim3(HIDDEN_SIZE / 16), dim3(128), 0, stream,
                        (const uint8_t*)d_sh_inter_fp8, (const uint8_t*)d_sh_inter_sc,
                        (const uint8_t*)gdn_l.sh_down_mxfp8_w, (const uint8_t*)gdn_l.sh_down_mxfp8_s,
                        (const float*)d_sh_gate_sig, d_sh_out_bf16, B
                    );
                } else if (shared_mode == 1) {
                    launch_pdl(use_pdl, k_sh_gu_gate_fp8_lastblk_b8, dim3(17, 8), dim3(128), 0, stream,
                        (const uint8_t*)d_x_mxfp8_w, (const uint8_t*)d_x_mxfp8_s, (const __nv_bfloat16*)d_x_in,
                        (const uint8_t*)gdn_l.sh_gu_fp8, (const float*)gdn_l.sh_gu_sc,
                        gdn_l.sh_gate, d_sh_gu_part4, d_sh_gate_part4, d_done_sh,
                        d_sh_inter_fp8, d_sh_inter_sc, d_sh_gate_sig, B
                    );
                    launch_pdl(use_pdl, k_sh_down_fp8_noatomic_b8, dim3(HIDDEN_SIZE / 16), dim3(128), 0, stream,
                        (const uint8_t*)d_sh_inter_fp8, (const uint8_t*)d_sh_inter_sc,
                        (const uint8_t*)gdn_l.sh_down_fp8, (const float*)gdn_l.sh_down_sc,
                        (const float*)d_sh_gate_sig, d_sh_out_bf16, B
                    );
                } else {
                    launch_pdl(use_pdl, k_sh_gu_gate_bf16_noatomic_b8, dim3(64, 4), dim3(128), 0, stream,
                        (const __nv_bfloat16*)d_x_in, gdn_l.sh_gu, gdn_l.sh_gate, d_sh_gu_part4, d_sh_gate_part4, B
                    );
                    launch_pdl(use_pdl, k_sh_swiglu_bf16, dim3(B), dim3(SHARED_INTER), 0, stream,
                        (const float*)d_sh_gu_part4, (const float*)d_sh_gate_part4, d_sh_inter, d_sh_gate_sig
                    );
                    launch_pdl(use_pdl, k_sh_down_bf16_noatomic_b8, dim3(HIDDEN_SIZE / 16), dim3(128), 0, stream,
                        (const __nv_bfloat16*)d_sh_inter, gdn_l.sh_down, (const float*)d_sh_gate_sig, d_sh_out_bf16, B
                    );
                }
            });
            const bool prof_short = (qsa_sparse && kv_mode != 0);
            double t_full_graph = time_fn([&]() {
                CUDA_CHECK(cudaGraphLaunch((BT == 1) ? (prof_short ? graph_b1_short : graph_b1)
                                                     : (prof_short ? graph_b8_verify_short : graph_b8_verify), stream));
            }, 10);
            // Measure LM Head on the REAL final hc_mixer hidden state d_x_in!
            double t_lm = time_fn([&]() {
                if (target_jmeans_lm) {
                    k_jm_quant_and_preseed_bf16<<<B, 256, 0, stream>>>(
                        d_x_in, lm_head,
                        (BT > 1) ? (const int64_t*)d_df_cand_i : nullptr,
                        (BT > 1) ? (const int64_t*)d_df_block_ids : nullptr,
                        d_x_mxfp8_w, d_x_mxfp8_s, d_jm_x_hat_norm, d_jm_x_err_norm,
                        d_jm_tau_ord, d_jm_tau, d_jm_seed_id, d_jm_surv_cnt, B
                    );
                    if (jmeans_use_mxfp6) {
                        const int JM_BLOCKS = (B == 1) ? 510 : 680;
                        launch_pdl(use_pdl, k_tc_lmhead_jmeans_mxfp6_v2, dim3(JM_BLOCKS), dim3(128), 0, stream,
                            (const uint8_t*)d_x_mxfp8_w, (const uint8_t*)d_x_mxfp8_s,
                            (const uint8_t*)d_lm_fp6_lo4, (const uint8_t*)d_lm_fp6_hi2, (const uint8_t*)d_lm_fp6_sc,
                            (const float2*)d_lm_fp6_bounds,
                            (const float*)d_jm_x_hat_norm, (const float*)d_jm_x_err_norm,
                            d_jm_tau_ord, (const int64_t*)d_jm_seed_id, d_jm_surv_ids, d_jm_surv_ub, d_jm_surv_cnt, B
                        );
                    } else {
                        launch_pdl(use_pdl, k_tc_lmhead_jmeans_fp8_fused, dim3(680), dim3(128), 0, stream,
                            (const uint8_t*)d_x_mxfp8_w, (const uint8_t*)d_x_mxfp8_s,
                            lm_head_fp8_w, lm_head_fp8_s,
                            (const float*)d_lm_w_norm, (const float*)d_lm_fp8_eps,
                            (const float*)d_jm_x_hat_norm, (const float*)d_jm_x_err_norm,
                            d_jm_tau_ord, (const int64_t*)d_jm_seed_id, d_jm_surv_ids, d_jm_surv_cnt, B
                        );
                    }
                    k_jm_lmhead_exact_bf16_verify<<<dim3(B, 64), 128, 0, stream>>>(
                        d_x_in, lm_head, d_jm_surv_ids, d_jm_surv_cnt, d_jm_tau, d_jm_seed_id,
                        d_lm_part_v, d_lm_part_i,
                        jmeans_use_mxfp6 ? d_jm_surv_ub : nullptr,
                        jmeans_use_mxfp6 ? d_jm_tau_ord : nullptr
                    );
                    k_lm_head_argmax_stage2<<<B, 256, 0, stream>>>(d_lm_part_v, d_lm_part_i, d_tok_out, nullptr, B, 64);
                } else if (target_nvfp4_lm) {
                    k_quant_dflash_x_nvfp4_interleaved<<<B, 128, 0, stream>>>(d_x_in, d_df_x_nvfp4_w, d_df_x_nvfp4_s, d_df_x_nvfp4_s2);
                    launch_pdl(use_pdl, k_tc_lmhead_argmax_stage1_nvfp4_ldg128, dim3(510), dim3(128), 0, stream,
                        (const uint8_t*)d_df_x_nvfp4_w, (const uint8_t*)d_df_x_nvfp4_s,
                        (const uint8_t*)d_lm_nvfp4_w, (const uint8_t*)d_lm_nvfp4_s, (const float*)d_lm_nvfp4_s2,
                        d_lm_part_v, d_lm_part_i, B
                    );
                    k_lm_head_argmax_stage2<<<B, 256, 0, stream>>>(d_lm_part_v, d_lm_part_i, d_tok_out, nullptr, B, 510);
                } else if (target_fp8_lm) {
                    k_quant_act_mxfp8<<<dim3(B, HIDDEN_SIZE / 128), 128, 0, stream>>>(d_x_in, d_x_mxfp8_w, d_x_mxfp8_s, HIDDEN_SIZE);
                    k_tc_lmhead_argmax_stage1_fp8_noshfl<<<510, 128, 0, stream>>>(d_x_mxfp8_w, d_x_mxfp8_s, lm_head_fp8_w, lm_head_fp8_s, d_lm_part_v, d_lm_part_i, B);
                    k_lm_head_argmax_stage2<<<B, 256, 0, stream>>>(d_lm_part_v, d_lm_part_i, d_tok_out, nullptr, B, 510);
                } else {
                    k_tc_lmhead_argmax_stage1_bf16<<<510, 128, 0, stream>>>(d_x_in, lm_head, d_lm_part_v, d_lm_part_i, B);
                    k_lm_head_argmax_stage2<<<B, 256, 0, stream>>>(d_lm_part_v, d_lm_part_i, d_tok_out, nullptr, B, 510);
                }
            });
            int jm_match = 0;
            double jm_avg_surv = 0.0;
            if (target_jmeans_lm) {
                int h_surv[8] = {0};
                int64_t h_jm_tok[8] = {0}, h_ref_tok[8] = {0};
                CUDA_CHECK(cudaMemcpy(h_surv, d_jm_surv_cnt, B * sizeof(int), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(h_jm_tok, d_tok_out, B * sizeof(int64_t), cudaMemcpyDeviceToHost));
                k_tc_lmhead_argmax_stage1_bf16<<<510, 128, 0, stream>>>(d_x_in, lm_head, d_lm_part_v, d_lm_part_i, B);
                k_lm_head_argmax_stage2<<<B, 256, 0, stream>>>(d_lm_part_v, d_lm_part_i, d_tok_out, nullptr, B, 510);
                CUDA_CHECK(cudaStreamSynchronize(stream));
                CUDA_CHECK(cudaMemcpy(h_ref_tok, d_tok_out, B * sizeof(int64_t), cudaMemcpyDeviceToHost));
                int sum_surv = 0;
                for (int b = 0; b < B; ++b) {
                    if (h_jm_tok[b] == h_ref_tok[b]) jm_match++;
                    sum_surv += h_surv[b];
                }
                jm_avg_surv = (double)sum_surv / B;
            }

            // TRUE COLD 40-LAYER COMPONENT PROFILER (cycles all 40 layers' real weights -> ZERO L2 cheating!)
            double c_hc = time_fn([&]() {
                for (int l = 0; l < NUM_LAYERS; ++l) {
                    run_hc_mix<TagB::value>(layers[l].ahc, B, true, attn_mode != 2, false);
                    k_hc_combine_part_and_norm<<<dim3(B, 4), 256, 0, stream>>>(
                        d_hyper, d_out_part8, nullptr, nullptr, layers[l].mhc.norm, d_hyper_norm,
                        hc_use_fp8 ? d_hyper_mxfp8_w : nullptr, hc_use_fp8 ? d_hyper_mxfp8_s : nullptr, d_hc_inj_w
                    );
                    run_hc_mix<TagB::value>(layers[l].mhc, B, true, shared_mode != 0, !moe_w4a4);
                    k_hc_combine_part_and_norm<<<dim3(B, 4), 256, 0, stream>>>(
                        d_hyper, d_out_part8, nullptr, nullptr, layers[l].ahc.norm, d_hyper_norm,
                        hc_use_fp8 ? d_hyper_mxfp8_w : nullptr, hc_use_fp8 ? d_hyper_mxfp8_s : nullptr, d_hc_inj_w
                    );
                }
            }, 3);
            double c_gdn_p = time_fn([&]() {
                for (int l = 0; l < NUM_LAYERS; ++l) {
                    if (layers[l].is_full_attn) continue;
                    if (attn_mode == 1) {
                        launch_pdl(use_pdl, k_tc_mxfp6_nosplit_b8, dim3(12288 / 32), dim3(128), 0, stream,
                            (const uint8_t*)d_x_mxfp8_w, (const uint8_t*)d_x_mxfp8_s,
                            (const uint8_t*)layers[l].qkv_fp6_lo4, (const uint8_t*)layers[l].qkv_fp6_hi2, (const uint8_t*)layers[l].qkv_fp6_sc,
                            d_qkvz, B, 12288, HIDDEN_SIZE
                        );
                        k_tc_bf16_ba_lastblk<<<dim3(4, 16), 64, 0, stream>>>(d_x_in, layers[l].gdn_ba_w, d_ba_part16, d_done_ba, d_ba, B);
                        launch_pdl(use_pdl, k_tc_mxfp6_splitk_noatomic_b8<1024>, dim3(HIDDEN_SIZE / 16, 4), dim3(128), 0, stream,
                            (const uint8_t*)d_x_mxfp8_w, (const uint8_t*)d_x_mxfp8_s,
                            (const uint8_t*)layers[l].out_fp6_lo4, (const uint8_t*)layers[l].out_fp6_hi2, (const uint8_t*)layers[l].out_fp6_sc,
                            d_out_part8, B, HIDDEN_SIZE, GDN_VAL_DIM
                        );
                    } else if (attn_mode == 2) {
                        if (!w21_fused_nvfp4) {
                            launch_pdl(use_pdl, k_quant_bf16_to_nvfp4_intl_b8<HIDDEN_SIZE>, dim3(B), dim3(128), 0, stream,
                                (const __nv_bfloat16*)d_x_in, d_x_nvfp4_w, d_x_nvfp4_s, d_x_nvfp4_s2
                            );
                        }
                        if (w21_340cta) {
                            launch_pdl(use_pdl, k_tc_nvfp4_nosplit_340cta_b8, dim3(340), dim3(128), 0, stream,
                                (const uint8_t*)d_x_nvfp4_w, (const uint8_t*)d_x_nvfp4_s, (const float*)d_x_nvfp4_s2,
                                (const uint8_t*)layers[l].qkv_fp4_w, (const uint8_t*)layers[l].qkv_fp4_s, (const float*)layers[l].qkv_fp4_s2,
                                d_qkvz, B
                            );
                        } else {
                            launch_pdl(use_pdl, k_tc_nvfp4_nosplit_b8, dim3(12288 / 32), dim3(128), 0, stream,
                                (const uint8_t*)d_x_nvfp4_w, (const uint8_t*)d_x_nvfp4_s, (const float*)d_x_nvfp4_s2,
                                (const uint8_t*)layers[l].qkv_fp4_w, (const uint8_t*)layers[l].qkv_fp4_s, (const float*)layers[l].qkv_fp4_s2,
                                d_qkvz, B, 12288
                            );
                        }
                        if (w21_1stream) {
                            launch_pdl(use_pdl, k_tc_bf16_ba_nosplit_4cta, dim3(4), dim3(256), 0, stream,
                                (const __nv_bfloat16*)d_x_in, layers[l].gdn_ba_w, d_ba, B
                            );
                        } else {
                            k_tc_bf16_ba_lastblk<<<dim3(4, 16), 64, 0, stream>>>(d_x_in, layers[l].gdn_ba_w, d_ba_part16, d_done_ba, d_ba, B);
                        }
                        if (!w21_fused_nvfp4) {
                            launch_pdl(use_pdl, k_quant_bf16_to_nvfp4_intl_b8<GDN_VAL_DIM>, dim3(B), dim3(256), 0, stream,
                                (const __nv_bfloat16*)d_core_out, d_x_nvfp4_w, d_x_nvfp4_s, d_x_nvfp4_s2
                            );
                        }
                        launch_pdl(use_pdl, k_tc_nvfp4_splitk_noatomic_b8<1024>, dim3(HIDDEN_SIZE / 16, 4), dim3(128), 0, stream,
                            (const uint8_t*)d_x_nvfp4_w, (const uint8_t*)d_x_nvfp4_s, (const float*)d_x_nvfp4_s2,
                            (const uint8_t*)layers[l].out_fp4_w, (const uint8_t*)layers[l].out_fp4_s, (const float*)layers[l].out_fp4_s2,
                            d_out_part8, B, HIDDEN_SIZE, GDN_VAL_DIM
                        );
                    } else {
                        launch_pdl(use_pdl, k_tc_mxfp8_nosplit_b8, dim3(12288 / 32), dim3(128), 0, stream,
                            (const uint8_t*)d_x_mxfp8_w, (const uint8_t*)d_x_mxfp8_s,
                            layers[l].gdn_qkvz_w, layers[l].gdn_qkvz_s, d_qkvz, B, 12288, HIDDEN_SIZE
                        );
                        k_tc_bf16_ba_lastblk<<<dim3(4, 16), 64, 0, stream>>>(d_x_in, layers[l].gdn_ba_w, d_ba_part16, d_done_ba, d_ba, B);
                        launch_pdl(use_pdl, k_tc_mxfp8_splitk_noatomic_b8<1024>, dim3(HIDDEN_SIZE / 16, 4), dim3(128), 0, stream,
                            (const uint8_t*)d_x_mxfp8_w, (const uint8_t*)d_x_mxfp8_s,
                            layers[l].gdn_out_w, layers[l].gdn_out_s, d_out_part8, (__nv_bfloat16*)nullptr, B, HIDDEN_SIZE, GDN_VAL_DIM
                        );
                    }
                }
            }, 3);
            double c_gdn_c = time_fn([&]() {
                int gi = 0;
                for (int l = 0; l < NUM_LAYERS; ++l) {
                    if (layers[l].is_full_attn) continue;
                    k_gdn_conv1d_silu<<<GDN_CONV_DIM / 256, 256, 0, stream>>>(d_qkvz, layers[l].gdn_conv, d_gdn_conv_state[gi], (BT > 1) ? nullptr : d_gdn_conv_state[gi], nullptr, B, (BT > 1) ? 0 : B, nullptr);
                    k_fused_gdn_recurrent_v2<<<dim3(32, 16), 128, 0, stream>>>(d_qkvz, d_ba, layers[l].gdn_neg_A, layers[l].gdn_dt_bias, d_gdn_state[gi], (BT > 1) ? nullptr : d_gdn_state[gi], nullptr, d_core_out, B);
                    k_gdn_rmsnorm_gated<<<dim3(B, 32), 128, 0, stream>>>(d_core_out, d_qkvz, layers[l].gdn_norm, (attn_mode != 2) ? d_x_mxfp8_w : nullptr, (attn_mode != 2) ? d_x_mxfp8_s : nullptr);
                    gi++;
                }
            }, 3);
            double c_qsa_p = time_fn([&]() {
                for (int l = 0; l < NUM_LAYERS; ++l) {
                    if (!layers[l].is_full_attn) continue;
                    if (attn_mode == 1) {
                        launch_pdl(use_pdl, k_tc_mxfp6_nosplit_b8, dim3(9216 / 32), dim3(128), 0, stream,
                            (const uint8_t*)d_x_mxfp8_w, (const uint8_t*)d_x_mxfp8_s,
                            (const uint8_t*)layers[l].qkv_fp6_lo4, (const uint8_t*)layers[l].qkv_fp6_hi2, (const uint8_t*)layers[l].qkv_fp6_sc,
                            d_qkvz, B, 9216, HIDDEN_SIZE
                        );
                        launch_pdl(use_pdl, k_tc_mxfp6_splitk_noatomic_b8<1024>, dim3(HIDDEN_SIZE / 16, 4), dim3(128), 0, stream,
                            (const uint8_t*)d_x_mxfp8_w, (const uint8_t*)d_x_mxfp8_s,
                            (const uint8_t*)layers[l].out_fp6_lo4, (const uint8_t*)layers[l].out_fp6_hi2, (const uint8_t*)layers[l].out_fp6_sc,
                            d_out_part8, B, HIDDEN_SIZE, ATTN_Q_DIM
                        );
                    } else if (attn_mode == 2) {
                        launch_pdl(use_pdl, k_quant_bf16_to_nvfp4_intl_b8<HIDDEN_SIZE>, dim3(B), dim3(128), 0, stream,
                            (const __nv_bfloat16*)d_x_in, d_x_nvfp4_w, d_x_nvfp4_s, d_x_nvfp4_s2
                        );
                        launch_pdl(use_pdl, k_tc_nvfp4_nosplit_b8, dim3(9216 / 32), dim3(128), 0, stream,
                            (const uint8_t*)d_x_nvfp4_w, (const uint8_t*)d_x_nvfp4_s, (const float*)d_x_nvfp4_s2,
                            (const uint8_t*)layers[l].qkv_fp4_w, (const uint8_t*)layers[l].qkv_fp4_s, (const float*)layers[l].qkv_fp4_s2,
                            d_qkvz, B, 9216
                        );
                        launch_pdl(use_pdl, k_quant_bf16_to_nvfp4_intl_b8<ATTN_Q_DIM>, dim3(B), dim3(256), 0, stream,
                            (const __nv_bfloat16*)d_core_out, d_x_nvfp4_w, d_x_nvfp4_s, d_x_nvfp4_s2
                        );
                        launch_pdl(use_pdl, k_tc_nvfp4_splitk_noatomic_b8<1024>, dim3(HIDDEN_SIZE / 16, 4), dim3(128), 0, stream,
                            (const uint8_t*)d_x_nvfp4_w, (const uint8_t*)d_x_nvfp4_s, (const float*)d_x_nvfp4_s2,
                            (const uint8_t*)layers[l].out_fp4_w, (const uint8_t*)layers[l].out_fp4_s, (const float*)layers[l].out_fp4_s2,
                            d_out_part8, B, HIDDEN_SIZE, ATTN_Q_DIM
                        );
                    } else {
                        launch_pdl(use_pdl, k_tc_mxfp8_nosplit_b8, dim3(9216 / 32), dim3(128), 0, stream,
                            (const uint8_t*)d_x_mxfp8_w, (const uint8_t*)d_x_mxfp8_s,
                            layers[l].attn_qkv_w, layers[l].attn_qkv_s, d_qkvz, B, 9216, HIDDEN_SIZE
                        );
                        launch_pdl(use_pdl, k_tc_mxfp8_splitk_noatomic_b8<1024>, dim3(HIDDEN_SIZE / 16, 4), dim3(128), 0, stream,
                            (const uint8_t*)d_x_mxfp8_w, (const uint8_t*)d_x_mxfp8_s,
                            layers[l].attn_o_w, layers[l].attn_o_s, d_out_part8, (__nv_bfloat16*)nullptr, B, HIDDEN_SIZE, ATTN_Q_DIM
                        );
                    }
                }
            }, 3);
            double c_moe_r = time_fn([&]() {
                for (int l = 0; l < NUM_LAYERS; ++l) {
                    if (w21_router_nofence) {
                        launch_pdl(use_pdl, k_tc_bf16_router_nofence, dim3(NUM_EXPERTS / 16, 8), dim3(128), 0, stream,
                            (const __nv_bfloat16*)d_x_in, layers[l].router, d_router_part16, B
                        );
                        launch_pdl(use_pdl, k_moe_topk_and_pack_part8, dim3(1), dim3(256), 0, stream,
                            (const float*)d_router_part16, d_wl, B
                        );
                    } else {
                        launch_pdl(use_pdl, k_tc_bf16_router_lastblk, dim3(NUM_EXPERTS / 16, 8), dim3(128), 0, stream,
                            (const __nv_bfloat16*)d_x_in, layers[l].router, d_router_part16, d_done_router, d_router_f32, B
                        );
                        k_moe_topk_and_pack_fast<false><<<1, 256, 0, stream>>>(d_router_f32, d_wl, B, nullptr, nullptr);
                    }
                }
            }, 3);
            // Re-seed d_wl with layer 0's worklist
            launch_pdl(use_pdl, k_tc_bf16_router_lastblk, dim3(NUM_EXPERTS / 16, 8), dim3(128), 0, stream,
                (const __nv_bfloat16*)d_x_in, gdn_l.router, d_router_part16, d_done_router, d_router_f32, B
            );
            k_moe_topk_and_pack_fast<false><<<1, 256, 0, stream>>>(d_router_f32, d_wl, B, nullptr, nullptr);
            if (moe_w4a4) {
                k_quant_bf16_to_nvfp4_intl_b8<HIDDEN_SIZE><<<B, 128, 0, stream>>>(d_x_in, d_x_nvfp4_w, d_x_nvfp4_s, d_x_nvfp4_s2);
            }
            double c_moe_gu = time_fn([&]() {
                for (int l = 0; l < NUM_LAYERS; ++l) {
                    if (moe_w4a4) {
                        launch_pdl(use_pdl, k_nvfp4_moe_gu_w4a4, dim3(max_slots, MOE_INTER / 16), dim3(128), 0, stream,
                            (const uint8_t*)d_x_nvfp4_w, (const uint8_t*)d_x_nvfp4_s, (const float*)d_x_nvfp4_s2,
                            (const MoeWorklist*)d_wl, layers[l].gu_w, layers[l].gu_s, layers[l].gu_s2, reinterpret_cast<__half*>(d_moe_inter)
                        );
                    } else {
                        k_nvfp4_moe_gu_f16tc<<<dim3(max_slots, MOE_INTER / 16), 128, 0, stream>>>(d_x_f16, d_wl, layers[l].gu_w, layers[l].gu_s, layers[l].gu_s2, reinterpret_cast<__half*>(d_moe_inter));
                    }
                }
            }, 3);
            double c_moe_dn = time_fn([&]() {
                for (int l = 0; l < NUM_LAYERS; ++l) {
                    if (moe_w4a4) {
                        launch_pdl(use_pdl, k_nvfp4_moe_down_w4a4, dim3(max_slots, HIDDEN_SIZE / 32), dim3(128), 0, stream,
                            (const __half*)d_moe_inter, (const MoeWorklist*)d_wl, layers[l].dn_w, layers[l].dn_s, layers[l].dn_s2, d_moe_part8
                        );
                    } else {
                        k_nvfp4_moe_down_f16tc<<<dim3(max_slots, HIDDEN_SIZE / 32), 128, 0, stream>>>(reinterpret_cast<const __half*>(d_moe_inter), d_wl, layers[l].dn_w, layers[l].dn_s, layers[l].dn_s2, d_moe_part8);
                    }
                }
            }, 3);
            double c_sh = time_fn([&]() {
                for (int l = 0; l < NUM_LAYERS; ++l) {
                    if (shared_mode == 2) {
                        launch_pdl(use_pdl, k_sh_gu_gate_mxfp8_lastblk_b8, dim3(17, 8), dim3(128), 0, stream,
                            (const uint8_t*)d_x_mxfp8_w, (const uint8_t*)d_x_mxfp8_s, (const __nv_bfloat16*)d_x_in,
                            (const uint8_t*)layers[l].sh_gu_mxfp8_w, (const uint8_t*)layers[l].sh_gu_mxfp8_s,
                            layers[l].sh_gate, d_sh_gu_part4, d_sh_gate_part4, d_done_sh,
                            d_sh_inter_fp8, d_sh_inter_sc, d_sh_gate_sig, B
                        );
                        launch_pdl(use_pdl, k_sh_down_mxfp8_noatomic_b8, dim3(HIDDEN_SIZE / 16), dim3(128), 0, stream,
                            (const uint8_t*)d_sh_inter_fp8, (const uint8_t*)d_sh_inter_sc,
                            (const uint8_t*)layers[l].sh_down_mxfp8_w, (const uint8_t*)layers[l].sh_down_mxfp8_s,
                            (const float*)d_sh_gate_sig, d_sh_out_bf16, B
                        );
                    } else if (shared_mode == 1) {
                        launch_pdl(use_pdl, k_sh_gu_gate_fp8_lastblk_b8, dim3(17, 8), dim3(128), 0, stream,
                            (const uint8_t*)d_x_mxfp8_w, (const uint8_t*)d_x_mxfp8_s, (const __nv_bfloat16*)d_x_in,
                            (const uint8_t*)layers[l].sh_gu_fp8, (const float*)layers[l].sh_gu_sc,
                            layers[l].sh_gate, d_sh_gu_part4, d_sh_gate_part4, d_done_sh,
                            d_sh_inter_fp8, d_sh_inter_sc, d_sh_gate_sig, B
                        );
                        launch_pdl(use_pdl, k_sh_down_fp8_noatomic_b8, dim3(HIDDEN_SIZE / 16), dim3(128), 0, stream,
                            (const uint8_t*)d_sh_inter_fp8, (const uint8_t*)d_sh_inter_sc,
                            (const uint8_t*)layers[l].sh_down_fp8, (const float*)layers[l].sh_down_sc,
                            (const float*)d_sh_gate_sig, d_sh_out_bf16, B
                        );
                    } else {
                        launch_pdl(use_pdl, k_sh_gu_gate_bf16_noatomic_b8, dim3(64, 4), dim3(128), 0, stream,
                            (const __nv_bfloat16*)d_x_in, layers[l].sh_gu, layers[l].sh_gate, d_sh_gu_part4, d_sh_gate_part4, B
                        );
                        launch_pdl(use_pdl, k_sh_swiglu_bf16, dim3(B), dim3(SHARED_INTER), 0, stream,
                            (const float*)d_sh_gu_part4, (const float*)d_sh_gate_part4, d_sh_inter, d_sh_gate_sig
                        );
                        launch_pdl(use_pdl, k_sh_down_bf16_noatomic_b8, dim3(HIDDEN_SIZE / 16), dim3(128), 0, stream,
                            (const __nv_bfloat16*)d_sh_inter, layers[l].sh_down, (const float*)d_sh_gate_sig, d_sh_out_bf16, B
                        );
                    }
                }
            }, 3);

            const char* sh_str   = (shared_mode == 2) ? "MXFP8" : (shared_mode == 1 ? "FP8" : "BF16");
            const char* attn_str = (attn_mode == 2) ? "NVFP4" : (attn_mode == 1 ? "MXFP6" : "MXFP8");
            const char* moe_str  = moe_w4a4 ? "W4A4" : "F16TC";
            double hc_mb  = hc_use_fp8 ? 342.0 : 684.0;
            double sh_mb  = (shared_mode == 2) ? 124.0 : (shared_mode == 1 ? 120.0 : 252.0);
            double gdn_mb = (attn_mode == 2) ? 571.0 : (attn_mode == 1 ? 793.0 : 1015.0);
            double qsa_mb = (attn_mode == 2) ? 153.0 : (attn_mode == 1 ? 213.0 : 273.0);
            printf("\n=== PROFILE %s (B=%d, active_experts_L0=%d, hc=%s, sh=%s, attn=%s, moe=%s) — L2-warm vs TRUE COLD GDDR7 ===\n",
                   label, B, num_act, hc_use_fp8 ? "FP8" : "BF16", sh_str, attn_str, moe_str);
            printf("  HC (80x):       warm %6.3f ms | COLD %6.3f ms  (%.0f MB -> %.0f GB/s)\n", t_hc1 * 80.0, c_hc, hc_mb, hc_mb / c_hc);
            printf("  GDN proj (30x): warm %6.3f ms | COLD %6.3f ms  (%.0f MB -> %.0f GB/s)\n", t_gdn_proj * 30, c_gdn_p, gdn_mb, gdn_mb / c_gdn_p);
            printf("  GDN core (30x): warm %6.3f ms | COLD %6.3f ms\n", t_gdn_core * 30, c_gdn_c);
            printf("  QSA proj (10x): warm %6.3f ms | COLD %6.3f ms  (%.0f MB -> %.0f GB/s)\n", t_qsa_proj * 10, c_qsa_p, qsa_mb, qsa_mb / c_qsa_p);
            printf("  QSA attn (10x): warm %6.3f ms\n", t_qsa_attn * 10);
            printf("  MoE route(40x): warm %6.3f ms | COLD %6.3f ms\n", t_moe_route * 40, c_moe_r);
            printf("  MoE GU   (40x): warm %6.3f ms | COLD %6.3f ms  (%.0f MB -> %.0f GB/s)\n", t_moe_gu * 40, c_moe_gu, 40.0 * num_act * 1.18, (40.0 * num_act * 1.18) / c_moe_gu);
            printf("  MoE Down (40x): warm %6.3f ms | COLD %6.3f ms  (%.0f MB -> %.0f GB/s)\n", t_moe_dn * 40, c_moe_dn, 40.0 * num_act * 0.59, (40.0 * num_act * 0.59) / c_moe_dn);
            printf("  Shared   (40x): warm %6.3f ms | COLD %6.3f ms  (%.0f MB -> %.0f GB/s)\n", t_shared * 40, c_sh, sh_mb, sh_mb / c_sh);
            double lm_mb = target_nvfp4_lm ? 286.1 : (target_jmeans_lm ? (jmeans_use_mxfp6 ? 397.3 : 508.6) : (target_fp8_lm ? 508.6 : 1017.1));
            printf("  LM Head  (1x):  COLD %6.3f ms                 (%.0f MB -> %.0f GB/s)\n", t_lm, lm_mb, lm_mb / t_lm);
            if (target_jmeans_lm) {
                printf("  jmeans Exact:   %d/%d bit-exact vs BF16 (%s) | avg_survivors = %.1f / %d (%.3f%% pruned!)\n",
                       jm_match, B, jmeans_use_mxfp6 ? "MXFP6" : "FP8", jm_avg_surv, VOCAB_SIZE, 100.0 * (1.0 - jm_avg_surv / VOCAB_SIZE));
            }
            double c_sum = c_hc + c_gdn_p + c_gdn_c + c_qsa_p + t_qsa_attn * 10 + c_moe_r + c_moe_gu + c_moe_dn + c_sh + t_lm;
            printf("  COLD SUM:            %6.3f ms | FULL GRAPH: %6.3f ms (%.1f steps/s)\n", c_sum, t_full_graph, 1000.0 / t_full_graph);
        };

        profile_B(std::integral_constant<int, 1>{}, 1, "TARGET DECODE");
        profile_B(std::integral_constant<int, 8>{}, 8, "TARGET VERIFY");

        k_set_int<<<1, 1, 0, stream>>>(d_pos_commit, 59);
        set_pos_async(64);
        const bool prof_short_df = (qsa_sparse && kv_mode != 0);
        double t_df_ctx_only = time_fn([&]() { CUDA_CHECK(cudaGraphLaunch(graph_commit_only[5], stream)); }, 10);
        double t_df_ctx_rb   = time_fn([&]() { CUDA_CHECK(cudaGraphLaunch(prof_short_df ? graph_commit_rb_short[5] : graph_commit_rb[5], stream)); }, 10);
        double t_df_draft    = time_fn([&]() { CUDA_CHECK(cudaGraphLaunch(graph_df_draft, stream)); }, 10);
        double t_mega        = time_fn([&]() { CUDA_CHECK(cudaGraphLaunch(prof_short_df ? graph_draft_verify_short : graph_draft_verify, stream)); }, 10);
        double t_full_step   = time_fn([&]() { CUDA_CHECK(cudaGraphLaunch(prof_short_df ? graph_commit_draft_verify_short[5] : graph_commit_draft_verify[5], stream)); }, 10);
        double t_df_lm = time_fn([&]() {
            if (dflash_nvfp4_lm) {
                k_quant_dflash_x_nvfp4_interleaved<<<7, 128, 0, stream>>>(d_df_h + HIDDEN_SIZE, d_df_x_nvfp4_w, d_df_x_nvfp4_s, d_df_x_nvfp4_s2);
                k_tc_dflash_lmhead_nvfp4_ldg128<<<DF_TOPK_BLOCKS, 128, 0, stream>>>(
                    d_df_x_nvfp4_w, d_df_x_nvfp4_s, d_df_x_nvfp4_s2, d_lm_nvfp4_w, d_lm_nvfp4_s, d_lm_nvfp4_s2,
                    d_df_part_v, d_df_part_i, df_vocab_limit, d_df_extra_ids, d_df_num_extra
                );
            } else {
                k_tc_dflash_lmhead_topk16_stage1_fp8<<<DF_TOPK_BLOCKS, 128, 0, stream>>>(d_df_h + HIDDEN_SIZE, lm_head_fp8_w, lm_head_fp8_s, d_df_part_v, d_df_part_i);
            }
            k_dflash_lmhead_topk16_stage2<<<7, 128, 0, stream>>>(d_df_part_v, d_df_part_i, d_df_cand_v, d_df_cand_i);
        });
        printf("\n=== PROFILE DFLASH2 CUDA GRAPHS (fp8=%d, nvfp4_lm=%d, df_vocab=%d, pdl=%d, hc=%s[16s=%d,ns=%d], sh=%s, attn=%s, moe=%s, tgt_lm=%s) ===\n",
               (int)dflash_use_fp8, (int)dflash_nvfp4_lm, df_vocab_limit, (int)use_pdl,
               hc_use_fp8 ? "FP8" : "BF16", (int)hc_16split, (int)hc_up_nosplit,
               (shared_mode == 2) ? "MXFP8" : (shared_mode == 1 ? "FP8" : "BF16"),
               (attn_mode == 2) ? "NVFP4" : (attn_mode == 1 ? "MXFP6" : "MXFP8"),
               moe_w4a4 ? "W4A4" : "F16TC",
               target_jmeans_lm ? (jmeans_use_mxfp6 ? "jmeans-MXFP6-EXACT-BF16" : "jmeans-FP8-EXACT-BF16")
                                : (target_nvfp4_lm ? "NVFP4" : (target_fp8_lm ? "FP8" : "BF16")));
        printf("  ingest_only(5): %6.3f ms\n", t_df_ctx_only);
        printf("  commit+rb(5):   %6.3f ms\n", t_df_ctx_rb);
        printf("  draft_block:    %6.3f ms (of which lmhead_topk16 = %.3f ms)\n", t_df_draft, t_df_lm);
        printf("  MEGA DRAFT+VER: %6.3f ms (%.1f spec steps/s!)\n", t_mega, 1000.0 / t_mega);
        printf("  MEGA FULL STEP: %6.3f ms (%.1f spec steps/s! — rollback 100%% overlapped!)\n", t_full_step, 1000.0 / t_full_step);

        // Quick Wave 20 Prefill (C=pf_max_c) & Long-Context Split-KV & DFlash2 @2K Profiler!
        set_pos_async(2048);
        double t_df_draft_2k = time_fn([&]() { CUDA_CHECK(cudaGraphLaunch(graph_df_draft, stream)); }, 10);
        const int PC = pf_max_c;
        std::vector<int64_t> pf_ids(PC, 1005);
        for (int i = 0; i < PC; ++i) pf_ids[i] = 100 + (i * 37) % 10000;
        double t_pf_full = time_fn([&]() { forward_prefill_chunk(pf_ids.data(), PC, 0, PLE_EOS_TOKEN_ID, PLE_EOS_TOKEN_ID, false, false); }, 3);
        int pf_tiles = (PC + 63) / 64;
        bool pf_use_w4a4 = moe_w4a4;
        double t_pf_hc = time_fn([&]() {
            for (int l = 0; l < NUM_LAYERS; ++l) {
                run_pf_hc_mix(layers[l].ahc, PC, true, attn_mode != 2, false);
                run_pf_hc_mix(layers[l].mhc, PC, true, shared_mode != 0, !pf_use_w4a4);
            }
        }, 2);
        double t_pf_gdn_conv = time_fn([&]() {
            int gi = 0;
            for (int l = 0; l < NUM_LAYERS; ++l) {
                if (layers[l].is_full_attn) continue;
                dispatch_pf_gdn_conv1d_silu(gi, layers[l], PC);
                gi++;
            }
        }, 2);
        double t_pf_gdn_wy = time_fn([&]() {
            int gi = 0;
            for (int l = 0; l < NUM_LAYERS; ++l) {
                if (layers[l].is_full_attn) continue;
                dispatch_pf_gdn_wy(gi, layers[l], PC);
                gi++;
            }
        }, 2);
        k_pf_bf16_gemm<<<dim3(pf_tiles, NUM_EXPERTS / 32), 128, 0, stream>>>(d_pf_x_in, layers[0].router, d_pf_router, PC, NUM_EXPERTS, HIDDEN_SIZE);
        k_pf_moe_topk<<<PC, NUM_EXPERTS, 0, stream>>>(d_pf_router, d_pf_tok_eids, d_pf_tok_ws);
        k_pf_moe_bucket<<<1, 256, 0, stream>>>(d_pf_tok_eids, d_pf_tok_ws, d_pf_wl, PC);
        int max_t = std::min(PC * TOP_K, (PC * TOP_K) / PF_MOE_TILE + NUM_EXPERTS);
        double t_pf_moe_f16 = time_fn([&]() {
            for (int l = 0; l < NUM_LAYERS; ++l) {
                if (w21_pf_v2) {
                    k_pf_moe_gu_f16tc_t32_r64<<<dim3(max_t, MOE_INTER / 64), 256, 0, stream>>>(d_pf_x_f16, d_pf_wl, layers[l].gu_w, layers[l].gu_s, layers[l].gu_s2, d_pf_moe_inter);
                    k_pf_moe_down_f16tc_t32_r128<<<dim3(max_t, HIDDEN_SIZE / 128), 256, 0, stream>>>(d_pf_moe_inter, d_pf_wl, layers[l].dn_w, layers[l].dn_s, layers[l].dn_s2, d_pf_moe_part8);
                } else {
                    k_pf_moe_gu_f16tc_t32<<<dim3(max_t, MOE_INTER / 16), 128, 0, stream>>>(d_pf_x_f16, d_pf_wl, layers[l].gu_w, layers[l].gu_s, layers[l].gu_s2, d_pf_moe_inter);
                    k_pf_moe_down_f16tc_t32<<<dim3(max_t, HIDDEN_SIZE / 32), 128, 0, stream>>>(d_pf_moe_inter, d_pf_wl, layers[l].dn_w, layers[l].dn_s, layers[l].dn_s2, d_pf_moe_part8);
                }
            }
        }, 2);
        k_quantize_bf16_to_nvfp4_intl<<<PC, 128, 0, stream>>>(d_pf_x_in, d_pf_x_nvfp4_w, d_pf_x_nvfp4_s, d_pf_x_nvfp4_s2, PC, HIDDEN_SIZE);
        double t_pf_moe_w4 = time_fn([&]() {
            for (int l = 0; l < NUM_LAYERS; ++l) {
                k_pf_moe_gu_w4a4_t32<<<dim3(max_t, MOE_INTER / 16), 128, 0, stream>>>(d_pf_x_nvfp4_w, d_pf_x_nvfp4_s, d_pf_x_nvfp4_s2, d_pf_wl, layers[l].gu_w, layers[l].gu_s, layers[l].gu_s2, d_pf_moe_inter);
                k_pf_moe_down_w4a4_t32<<<dim3(max_t, HIDDEN_SIZE / 32), 128, 0, stream>>>(d_pf_moe_inter, d_pf_wl, layers[l].dn_w, layers[l].dn_s, layers[l].dn_s2, d_pf_moe_part8);
            }
        }, 2);
        double t_pf_qsa_8k = time_fn([&]() {
            for (int i = 0; i < 10; ++i) dispatch_pf_qsa_attn(i, layers[i * 4 + 3], 8192 - PC, PC, d_pf_x_mxfp8_w, d_pf_x_mxfp8_s);
        }, 2);
        double t_pf_qsa_128k = (max_seq >= 131072) ? time_fn([&]() {
            for (int i = 0; i < 10; ++i) dispatch_pf_qsa_attn(i, layers[i * 4 + 3], 131072 - PC, PC, d_pf_x_mxfp8_w, d_pf_x_mxfp8_s);
        }, 2) : 0.0;
        double t_pf_qsa_1m = (max_seq >= 1048576) ? time_fn([&]() {
            for (int i = 0; i < 10; ++i) dispatch_pf_qsa_attn(i, layers[i * 4 + 3], 1048576 - PC, PC, d_pf_x_mxfp8_w, d_pf_x_mxfp8_s);
        }, 2) : 0.0;
        auto run_prof_dec_qsa = [&](auto tag, int B) {
            constexpr int BT = decltype(tag)::value;
            for (int i = 0; i < 10; ++i) {
                if (qsa_sparse && kv_mode != 0) {
                    const auto& lw = layers[i * 4 + 3];
                    k_qsa_idx_norm_rope_compress<<<dim3(B, 5), 128, 0, stream>>>(
                        d_idx_qk_out, lw.idx_qn, lw.idx_kn, d_idx_tail[i],
                        d_idx_q_fp8, d_idx_q_sc, d_idx_k_fp8[i], d_idx_k_sc[i],
                        nullptr, d_idx_hist, d_idx_meta, d_pos, -1, B
                    );
                }
                dispatch_qsa_splitkv<BT>(i, B, d_pos);
            }
        };
        double t_dec_qsa1_128k = 0.0, t_dec_qsa8_128k = 0.0;
        double t_dec_qsa1_256k = 0.0, t_dec_qsa8_256k = 0.0;
        double t_dec_qsa1_1m = 0.0, t_dec_qsa8_1m = 0.0;
        if (max_seq >= 131072) {
            set_pos_async(131000);
            t_dec_qsa1_128k = time_fn([&]() { run_prof_dec_qsa(std::integral_constant<int, 1>{}, 1); }, 3);
            t_dec_qsa8_128k = time_fn([&]() { run_prof_dec_qsa(std::integral_constant<int, 8>{}, 8); }, 3);
        }
        if (max_seq >= 262144) {
            set_pos_async(262000);
            t_dec_qsa1_256k = time_fn([&]() { run_prof_dec_qsa(std::integral_constant<int, 1>{}, 1); }, 3);
            t_dec_qsa8_256k = time_fn([&]() { run_prof_dec_qsa(std::integral_constant<int, 8>{}, 8); }, 3);
        }
        if (max_seq >= 1048576) {
            set_pos_async(1048000);
            t_dec_qsa1_1m = time_fn([&]() { run_prof_dec_qsa(std::integral_constant<int, 1>{}, 1); }, 3);
            t_dec_qsa8_1m = time_fn([&]() { run_prof_dec_qsa(std::integral_constant<int, 8>{}, 8); }, 3);
        }
        printf("\n=== PROFILE WAVE 22 PREFILL (C=%d) & LONG-CTX QSA DECODE (%s) ===\n",
               PC, (qsa_sparse && kv_mode != 0) ? "QSA-Top2048" : "QSA-Dense");
        printf("  DFlash2 draft @ctx=2048:   %6.3f ms (TC Split-KV!)\n", t_df_draft_2k);
        printf("  PF full chunk(%d, pos=0): %6.2f ms (%.1f tok/s)\n", PC, t_pf_full, (double)PC * 1000.0 / t_pf_full);
        printf("    PF HC (80x):             %6.2f ms\n", t_pf_hc);
        printf("    PF GDN Conv1D (30x):     %6.2f ms\n", t_pf_gdn_conv);
        printf("    PF GDN WY (30x):         %6.2f ms\n", t_pf_gdn_wy);
        printf("    PF MoE F16TC-32 (40x):   %6.2f ms\n", t_pf_moe_f16);
        printf("    PF MoE W4A4-32  (40x):   %6.2f ms\n", t_pf_moe_w4);
        printf("    PF QSA FP8TC @ 8K (10x): %6.2f ms\n", t_pf_qsa_8k);
        if (max_seq >= 131072) {
            printf("    PF QSA FP8TC@128K (10x): %6.2f ms\n", t_pf_qsa_128k);
            printf("  DECODE Split-KV @128K B=1: %6.3f ms (10x QSA)\n", t_dec_qsa1_128k);
            printf("  DECODE Split-KV @128K B=8: %6.3f ms (10x QSA)\n", t_dec_qsa8_128k);
        }
        if (max_seq >= 262144) {
            printf("  DECODE Split-KV @256K B=1: %6.3f ms (10x QSA)\n", t_dec_qsa1_256k);
            printf("  DECODE Split-KV @256K B=8: %6.3f ms (10x QSA)\n", t_dec_qsa8_256k);
        }
        if (max_seq >= 1048576) {
            printf("    PF QSA FP8TC@  1M (10x): %6.2f ms\n", t_pf_qsa_1m);
            printf("  DECODE Split-KV @  1M B=1: %6.3f ms (10x QSA)\n", t_dec_qsa1_1m);
            printf("  DECODE Split-KV @  1M B=8: %6.3f ms (10x QSA)\n", t_dec_qsa8_1m);
        }
        fflush(stdout);
    }

    void dump_logits(const std::vector<std::vector<int64_t>>& prompts, const std::string& out_path);
};

__global__ void __launch_bounds__(128) k_dump_lm_logits_bf16_to_fp16(
    const __nv_bfloat16* __restrict__ X,  // [C, HIDDEN_SIZE]
    const __nv_bfloat16* __restrict__ W,  // [VOCAB_SIZE, HIDDEN_SIZE]
    __half* __restrict__ out,             // [C, VOCAB_SIZE]
    int C
) {
    int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    int b = blockIdx.y;
    if (row >= VOCAB_SIZE || b >= C) return;
    int lane = threadIdx.x & 31;
    const uint4* xp = reinterpret_cast<const uint4*>(X + (size_t)b * HIDDEN_SIZE);
    const uint4* wp = reinterpret_cast<const uint4*>(W + (size_t)row * HIDDEN_SIZE);
    float acc = 0.0f;
    #pragma unroll 4
    for (int k = lane; k < HIDDEN_SIZE / 8; k += 32) {
        uint4 xv = xp[k];
        uint4 wv = wp[k];
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 fx = __bfloat1622float2(x2[j]);
            float2 fw = __bfloat1622float2(w2[j]);
            acc = fmaf(fx.x, fw.x, acc);
            acc = fmaf(fx.y, fw.y, acc);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
    if (lane == 0) out[(size_t)b * VOCAB_SIZE + row] = __float2half_rn(acc);
}

void Qwen4Engine::dump_logits(const std::vector<std::vector<int64_t>>& prompts, const std::string& out_path) {
    constexpr int CHUNK = 64;
    uint32_t total_toks = 0;
    for (const auto& pr : prompts) total_toks += (uint32_t)pr.size();
    FILE* fout = fopen(out_path.c_str(), "wb");
    if (!fout) { fprintf(stderr, "Cannot open %s for writing\n", out_path.c_str()); std::exit(1); }
    uint32_t hdr[4] = {0x474C3451u, total_toks, (uint32_t)VOCAB_SIZE, 16u}; // "Q4LG", N, V, FP16
    fwrite(hdr, sizeof(uint32_t), 4, fout);

    __half* d_logits_f16 = nullptr;
    CUDA_CHECK(cudaMalloc(&d_logits_f16, (size_t)CHUNK * VOCAB_SIZE * sizeof(__half)));
    std::vector<uint16_t> h_f16((size_t)CHUNK * VOCAB_SIZE);

    auto t0 = std::chrono::high_resolution_clock::now();
    for (const auto& pr : prompts) {
        reset_state();
        int N = (int)pr.size();
        for (int pos = 0; pos < N; pos += CHUNK) {
            int C = std::min(CHUNK, N - pos);
            int64_t ple_a = (pos >= 2) ? pr[pos - 2] : PLE_EOS_TOKEN_ID;
            int64_t ple_b = (pos >= 1) ? pr[pos - 1] : PLE_EOS_TOKEN_ID;
            forward_prefill_chunk(pr.data() + pos, C, pos, ple_a, ple_b, false, false);
            run_pf_hc_mix(hc_mixer, C, false, false, false);
            k_dump_lm_logits_bf16_to_fp16<<<dim3((VOCAB_SIZE + 3) / 4, C), 128, 0, stream>>>(
                d_pf_x_in, lm_head, d_logits_f16, C
            );
            size_t tot = (size_t)C * VOCAB_SIZE;
            CUDA_CHECK(cudaMemcpyAsync(h_f16.data(), d_logits_f16, tot * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            fwrite(h_f16.data(), sizeof(uint16_t), tot, fout);
        }
    }
    fclose(fout);
    CUDA_CHECK(cudaFree(d_logits_f16));
    double sec = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t0).count();
    printf("[KLD] Dumped %u x %d FP16 logits to %s in %.2fs\n", total_toks, VOCAB_SIZE, out_path.c_str(), sec);
    fflush(stdout);
}

// ============================================================================
// CLI Entrypoint: takes comma-separated prompt token IDs, runs nospec or dflash2
// ============================================================================
int main(int argc, char** argv) {
    std::string target_q4b = "/root/models/qwen4_gpu.q4b";
    std::string dflash_q4b = "/root/models/dflash2.q4b";
    std::string raw_dir    = "/root/models/qwen4_nvfp4";
    std::string mode         = "both";
    std::string ids_str      = "9707,1879"; // default "Hello world"
    std::string ids_list     = "";          // optional semicolon-separated list of prompts (single model load!)
    std::string prompts_file = "";          // optional newline-separated comma-delimited prompt token IDs file!
    std::string stop_ids_str = "";          // optional comma-separated extra stop token IDs
    int max_new              = 128;
    bool df_bf16             = false;
    bool df_fp8_lm           = false;
    bool df_nvfp4_mlp        = true;
    bool df_nvfp4_attn       = false;
    bool fp8_lmhead          = false;
    bool nvfp4_lmhead        = false;
    bool jmeans_lmhead       = false;
    bool jmeans_fp8          = false;
    bool hc_bf16             = false;
    int  shared_mode         = 0;
    int  attn_mode           = 0;
    bool moe_w4a4            = false;
            bool hc_16split          = true;
    bool hc_up_nosplit       = true;
    bool w21_hc_nofence      = true;
    bool w21_fused_nvfp4     = true;
    bool w21_router_nofence  = true;
    bool w21_340cta          = true;
    bool w21_1stream         = false;
    bool w21_qsa_fp8tc       = true;
    bool w21_pf_v2           = true;
    float jmeans_attn_margin = 1e9f;
    float pf_lazy_margin     = 16.6355f;
    bool quiet               = false;
    int  df_vocab            = 32768;
    bool no_pdl              = false;
    bool l2pin               = false;
    bool do_profile          = false;
    bool serve_stdin         = false;
    std::string dump_logits  = "";
    int  max_seq             = 262144;
    int  kv_mode             = -1;
    bool qsa_sparse          = true;
    bool no_chunked_prefill  = false;
    bool allow_sampling      = false;
    q4_sample::SampleConfig sample_cfg;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) target_q4b = argv[++i];
        else if (a == "--dflash" && i + 1 < argc) dflash_q4b = argv[++i];
        else if (a == "--ple-dir" && i + 1 < argc) raw_dir = argv[++i];
        else if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (a == "--ids" && i + 1 < argc) ids_str = argv[++i];
        else if (a == "--ids-list" && i + 1 < argc) ids_list = argv[++i];
        else if (a == "--prompts-file" && i + 1 < argc) prompts_file = argv[++i];
        else if (a == "--stop-ids" && i + 1 < argc) stop_ids_str = argv[++i];
        else if (a == "--max-new" && i + 1 < argc) max_new = atoi(argv[++i]);
        else if (a == "--max-seq" && i + 1 < argc) max_seq = atoi(argv[++i]);
        else if (a == "--kv" && i + 1 < argc) {
            std::string kv = argv[++i];
            if (kv == "bf16") kv_mode = 0;
            else if (kv == "fp8") kv_mode = 1;
            else if (kv == "int4") kv_mode = 2;
            else if (kv == "auto") kv_mode = -1;
            else { fprintf(stderr, "Unknown --kv %s (use auto|bf16|fp8|int4)\n", kv.c_str()); return 1; }
        }
        else if (a == "--no-chunked-prefill") no_chunked_prefill = true;
        else if (a == "--no-qsa-sparse") qsa_sparse = false;
        else if (a == "--qsa-sparse") qsa_sparse = true;
        else if (a == "--df-bf16") df_bf16 = true;
        else if (a == "--df-fp8-lm") df_fp8_lm = true;
        else if (a == "--no-df-nvfp4-mlp") df_nvfp4_mlp = false;
        else if (a == "--df-nvfp4-attn") df_nvfp4_attn = true;
        else if (a == "--fp8-lmhead") fp8_lmhead = true;
        else if (a == "--nvfp4-lmhead") nvfp4_lmhead = true;
        else if (a == "--jmeans-lmhead") jmeans_lmhead = true;
        else if (a == "--jmeans-fp8") jmeans_fp8 = true;
        else if (a == "--fp6") { jmeans_lmhead = true; nvfp4_lmhead = false; fp8_lmhead = false; attn_mode = 1; shared_mode = 2; moe_w4a4 = false; }
        else if (a == "--fp4") { nvfp4_lmhead = true; jmeans_lmhead = false; fp8_lmhead = false; attn_mode = 2; shared_mode = 2; moe_w4a4 = false; }
        else if (a == "--dense-bf16") { hc_bf16 = true; shared_mode = 0; attn_mode = 0; moe_w4a4 = false; }
        else if (a == "--hc-bf16") hc_bf16 = true;
        else if (a == "--shared-bf16") shared_mode = 0;
        else if (a == "--shared-fp8") shared_mode = 1;
        else if (a == "--shared-mxfp8") shared_mode = 2;
        else if (a == "--attn-mxfp8") attn_mode = 0;
        else if (a == "--attn-mxfp6") attn_mode = 1;
        else if (a == "--attn-nvfp4") attn_mode = 2;
        else if (a == "--moe-w4a4") moe_w4a4 = true;
        else if (a == "--no-moe-w4a4") moe_w4a4 = false;
        else if (a == "--no-hc-16split") hc_16split = false;
        else if (a == "--no-hc-up-nosplit") hc_up_nosplit = false;
        else if (a == "--no-w21-hc") w21_hc_nofence = false;
        else if (a == "--no-w21-nvfp4") w21_fused_nvfp4 = false;
        else if (a == "--no-w21-router") w21_router_nofence = false;
        else if (a == "--no-w21-340") w21_340cta = false;
        else if (a == "--w21-1stream") w21_1stream = true;
        else if (a == "--no-w21-qsa") w21_qsa_fp8tc = false;
        else if (a == "--no-w21-pf") w21_pf_v2 = false;
        else if (a == "--jmeans-margin" && i + 1 < argc) jmeans_attn_margin = (float)atof(argv[++i]);
        else if (a == "--no-jmeans-attn") jmeans_attn_margin = 1e9f;
        else if (a == "--pf-lazy-margin" && i + 1 < argc) pf_lazy_margin = (float)atof(argv[++i]);
        else if (a == "--no-pf-lazy") pf_lazy_margin = 1e9f;
        else if (a == "--no-w21") { w21_hc_nofence = false; w21_fused_nvfp4 = false; w21_router_nofence = false; w21_340cta = false; w21_1stream = false; w21_qsa_fp8tc = false; w21_pf_v2 = false; }
        else if (a == "--quiet") quiet = true;
        else if (a == "--df-vocab" && i + 1 < argc) df_vocab = atoi(argv[++i]);
        else if (a == "--no-pdl") no_pdl = true;
        else if (a == "--no-l2pin") l2pin = false;
        else if (a == "--l2pin") l2pin = true;
        else if (a == "--profile") do_profile = true;
        else if (a == "--serve-stdin") serve_stdin = true;
        else if (a == "--dump-logits" && i + 1 < argc) dump_logits = argv[++i];
        else if (a == "--allow-sampling") allow_sampling = true;
        else if (a == "--temp" && i + 1 < argc) { sample_cfg.temp = (float)atof(argv[++i]); if (sample_cfg.temp > 0.0f) allow_sampling = true; }
        else if (a == "--top-p" && i + 1 < argc) sample_cfg.top_p = (float)atof(argv[++i]);
        else if (a == "--top-k" && i + 1 < argc) sample_cfg.top_k = atoi(argv[++i]);
        else if (a == "--seed" && i + 1 < argc) sample_cfg.seed = (uint64_t)std::strtoull(argv[++i], nullptr, 10);
    }

    auto parse_ids = [](const std::string& s) {
        std::vector<int64_t> out;
        std::stringstream ss(s);
        std::string tok;
        while (std::getline(ss, tok, ',')) {
            if (!tok.empty()) out.push_back(std::stoll(tok));
        }
        return out;
    };

    std::vector<std::vector<int64_t>> prompts;
    if (!prompts_file.empty()) {
        std::ifstream fin(prompts_file);
        if (!fin) { perror(("open " + prompts_file).c_str()); return 1; }
        std::string line;
        while (std::getline(fin, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (!line.empty()) prompts.push_back(parse_ids(line));
        }
    } else if (!ids_list.empty()) {
        std::stringstream ss(ids_list);
        std::string part;
        while (std::getline(ss, part, ';')) {
            if (!part.empty()) prompts.push_back(parse_ids(part));
        }
    } else {
        prompts.push_back(parse_ids(ids_str));
    }

    Qwen4Engine eng;
    eng.dflash_use_fp8   = !df_bf16;
    eng.dflash_nvfp4_lm  = !df_fp8_lm;
    eng.dflash_nvfp4_mlp  = df_nvfp4_mlp;
    eng.dflash_nvfp4_attn = df_nvfp4_attn;
    eng.target_fp8_lm    = fp8_lmhead;
    eng.target_nvfp4_lm  = nvfp4_lmhead;
    eng.target_jmeans_lm = jmeans_lmhead;
    eng.jmeans_use_mxfp6 = !jmeans_fp8;
    eng.hc_use_fp8       = !hc_bf16;
    eng.shared_mode      = shared_mode;
    eng.attn_mode        = attn_mode;
    eng.moe_w4a4         = moe_w4a4;
    eng.hc_16split       = hc_16split;
    eng.hc_up_nosplit    = hc_up_nosplit;
    eng.w21_hc_nofence   = w21_hc_nofence;
    eng.w21_fused_nvfp4  = w21_fused_nvfp4;
    eng.w21_router_nofence = w21_router_nofence;
    eng.w21_340cta       = w21_340cta;
    eng.w21_1stream      = w21_1stream;
    eng.w21_qsa_fp8tc    = w21_qsa_fp8tc;
    eng.w21_pf_v2        = w21_pf_v2;
    eng.jmeans_attn_margin = jmeans_attn_margin;
    eng.pf_lazy_margin   = pf_lazy_margin;
    eng.df_vocab_limit   = df_vocab;
    eng.use_pdl          = !no_pdl;
    eng.use_l2_pin       = l2pin;
    eng.quiet_mode       = quiet;
    eng.max_seq          = max_seq;
    eng.kv_mode          = kv_mode;
    eng.qsa_sparse       = qsa_sparse;
    eng.use_chunked_prefill = !no_chunked_prefill;
    eng.enable_sampling  = allow_sampling;
    eng.sample_cfg       = sample_cfg;
    if (!stop_ids_str.empty()) {
        for (int64_t sid : parse_ids(stop_ids_str)) eng.stop_ids.insert(sid);
    }
    eng.init(target_q4b, dflash_q4b, raw_dir);

    if (do_profile) {
        eng.run_profile();
        return 0;
    }

    if (!dump_logits.empty()) {
        eng.dump_logits(prompts, dump_logits);
        return 0;
    }

    // Warmup once on a short <=64-token slice (avoids wasting 2x long-context prefill!)
    double wtps = 0.0, wal = 0.0;
    std::vector<int64_t> w_prompt(prompts[0].begin(), prompts[0].begin() + std::min<size_t>(64, prompts[0].size()));
    eng.generate_nospec(w_prompt, 8, wtps);
    if (mode != "nospec") eng.generate_dflash2(w_prompt, 16, wtps, wal);

    if (serve_stdin) {
        const auto default_stops = eng.stop_ids;
        const auto default_sample = eng.sample_cfg;
        printf("READY\n");
        fflush(stdout);
        std::string line;
        while (std::getline(std::cin, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty()) continue;
            if (line == "QUIT") break;
            std::istringstream iss(line);
            std::string cmd, req_mode, req_stops, req_ids;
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
                if (!(iss >> req_mode >> req_max_new >> r_temp >> r_top_p >> r_top_k >> r_seed >> req_stops >> req_ids)) {
                    printf("ERR bad_request\n");
                    fflush(stdout);
                    continue;
                }
                eng.sample_cfg.temp  = r_temp;
                eng.sample_cfg.top_p = r_top_p;
                eng.sample_cfg.top_k = r_top_k;
                eng.sample_cfg.seed  = r_seed;
            } else if (cmd == "GEN") {
                if (!(iss >> req_mode >> req_max_new >> req_stops >> req_ids)) {
                    printf("ERR bad_request\n");
                    fflush(stdout);
                    continue;
                }
            } else {
                printf("ERR bad_request\n");
                fflush(stdout);
                continue;
            }
            auto req_prompt = parse_ids(req_ids);
            if (req_prompt.empty()) {
                printf("ERR empty_prompt\n");
                fflush(stdout);
                continue;
            }
            int avail = eng.max_seq - (int)req_prompt.size() - 16;
            if (avail < 1) {
                printf("ERR prompt_too_long %zu %d\n", req_prompt.size(), eng.max_seq);
                fflush(stdout);
                continue;
            }
            if (req_max_new < 1) req_max_new = 1;
            if (req_max_new > avail) req_max_new = avail;
            if (req_stops == "-") {
                eng.stop_ids = default_stops;
            } else {
                eng.stop_ids.clear();
                for (int64_t sid : parse_ids(req_stops)) eng.stop_ids.insert(sid);
            }
            double tps = 0.0, al = 1.0;
            std::vector<int64_t> out;
            if (req_mode == "nospec") {
                out = eng.generate_nospec(req_prompt, req_max_new, tps, true);
            } else {
                bool use_sfx = (req_mode == "hybrid");
                out = eng.generate_dflash2(req_prompt, req_max_new, tps, al, use_sfx, nullptr, nullptr, true);
            }
            printf("DONE %zu %.1f %.1f %.3f\n", out.size(), eng.last_prefill_tps, tps, al);
            fflush(stdout);
        }
        return 0;
    }

    for (size_t pi = 0; pi < prompts.size(); ++pi) {
        const auto& prompt_ids = prompts[pi];
        if (prompts.size() > 1) printf("=== PROMPT_IDX %zu (%zu tokens) ===\n", pi, prompt_ids.size());

        if (mode == "nospec" || mode == "both" || mode == "all") {
            double tps = 0.0;
            auto out = eng.generate_nospec(prompt_ids, max_new, tps);
            printf("[NOSPEC]  %zu tokens | %.1f tok/s | prefill=%.1f tok/s (ttft=%.3fs)",
                   out.size(), tps, eng.last_prefill_tps, eng.last_ttft_s);
            if (!eng.quiet_mode) {
                printf(" | first 24 ids:");
                for (size_t i = 0; i < std::min<size_t>(24, out.size()); ++i) printf(" %lld", (long long)out[i]);
            }
            printf("\nALL_NOSPEC_IDS:");
            for (size_t i = 0; i < out.size(); ++i) printf("%s%lld", i ? "," : "", (long long)out[i]);
            printf("\n");
            fflush(stdout);
        }

        if (mode == "dflash2" || mode == "both" || mode == "all") {
            double tps = 0.0, al = 0.0;
            auto out = eng.generate_dflash2(prompt_ids, max_new, tps, al, false);
            printf("[DFLASH2] %zu tokens | %.1f tok/s | avg_accept=%.3f | prefill=%.1f tok/s (ttft=%.3fs)",
                   out.size(), tps, al, eng.last_prefill_tps, eng.last_ttft_s);
            if (!eng.quiet_mode) {
                printf(" | first 24 ids:");
                for (size_t i = 0; i < std::min<size_t>(24, out.size()); ++i) printf(" %lld", (long long)out[i]);
            }
            printf("\nALL_DFLASH2_IDS:");
            for (size_t i = 0; i < out.size(); ++i) printf("%s%lld", i ? "," : "", (long long)out[i]);
            printf("\n");
            fflush(stdout);
        }

        if (mode == "hybrid" || mode == "all") {
            double tps = 0.0, al = 0.0;
            int sh = 0, st = 0;
            auto out = eng.generate_dflash2(prompt_ids, max_new, tps, al, true, &sh, &st);
            printf("[HYBRID]  %zu tokens | %.1f tok/s | avg_accept=%.3f | suffix_hits=%d/%d | prefill=%.1f tok/s (ttft=%.3fs)",
                   out.size(), tps, al, sh, st, eng.last_prefill_tps, eng.last_ttft_s);
            if (!eng.quiet_mode) {
                printf(" | first 24 ids:");
                for (size_t i = 0; i < std::min<size_t>(24, out.size()); ++i) printf(" %lld", (long long)out[i]);
            }
            printf("\nALL_HYBRID_IDS:");
            for (size_t i = 0; i < out.size(); ++i) printf("%s%lld", i ? "," : "", (long long)out[i]);
            printf("\n");
            fflush(stdout);
        }
    }

    return 0;
}
