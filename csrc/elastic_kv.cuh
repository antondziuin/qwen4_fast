#pragma once

#include "model_format_iq.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <errno.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>
#endif

namespace q4iq {

// ============================================================================
// Constants & Page Layouts
// ============================================================================

static constexpr int KV_PAGE_SHIFT   = 6;
static constexpr int KV_PAGE_TOKENS  = 64;
static constexpr int KV_PAGE_MASK    = 63;

static constexpr int IDX_PAGE_SHIFT  = 10;
static constexpr int IDX_PAGE_GROUPS = 1024;
static constexpr int IDX_PAGE_MASK   = 1023;

static constexpr size_t KV_DISK_ALIGN = 4096;

struct KvPageLayout {
    size_t k_off;
    size_t v_off;
    size_t ks_off;
    size_t vs_off;
    size_t page_bytes;
};

__host__ __device__ __forceinline__ KvPageLayout get_kv_page_layout(int kv_mode) {
    if (kv_mode == 0) {
        // BF16: 64 tok * 512 * 2B = 65536B K + 65536B V = 131072B (128 KiB)
        return KvPageLayout{0, 65536, 0, 0, 131072};
    } else if (kv_mode == 2) {
        // INT4: 16384B K + 16384B V + 2048B Ks + 2048B Vs = 36864B (36 KiB, 4 KiB-aligned)
        return KvPageLayout{0, 16384, 32768, 34816, 36864};
    } else {
        // INT8 (kv_mode == 1): 32768B K + 32768B V + 2048B Ks + 2048B Vs -> 73728B (72 KiB, 4 KiB-aligned)
        return KvPageLayout{0, 32768, 65536, 67584, 73728};
    }
}

static constexpr size_t IDX_PAGE_K_OFF  = 0;
static constexpr size_t IDX_PAGE_SC_OFF = 131072;
static constexpr size_t IDX_PAGE_BYTES  = 135168; // 132 KiB (4 KiB-aligned)

enum class KvTier : uint8_t {
    UNALLOC  = 0,
    VRAM     = 1,
    RAM_UVA  = 2,
    NVME_SSD = 3
};

// ============================================================================
// Configuration & Telemetry
// ============================================================================

struct ElasticKvConfig {
    int         kv_mode            = 1;
    int         num_layers         = NUM_QSA_LAYERS;
    int         max_virtual_seq    = 1048576;
    size_t      vram_budget_bytes  = 512ULL << 20;
    size_t      ram_budget_bytes   = 8192ULL << 20;
    std::string ssd_dir            = "";
    size_t      ssd_budget_bytes   = 0;
    size_t      ssd_min_free_bytes = 2ULL << 30;
    int         pin_tail_pages     = 8;
    bool        trim_idle          = false;
};

struct ElasticKvStats {
    int      active_tokens    = 0;
    int      active_kv_pages  = 0;
    int      active_idx_pages = 0;
    int      vram_pages_total = 0;
    int      ram_pages_total  = 0;
    int      ssd_pages_total  = 0;
    int      vram_cap_pages   = 0;
    int      ram_cap_pages    = 0;
    int      ssd_cap_pages    = 0;
    uint64_t vram_evictions   = 0;
    uint64_t ram_evictions    = 0;
    uint64_t ssd_writes       = 0;
    uint64_t ssd_reads        = 0;
    size_t   vram_alloc_bytes = 0;
    size_t   ram_alloc_bytes  = 0;
    size_t   ssd_file_bytes   = 0;
};

// ============================================================================
// ElasticKvManager: 3-Tier (VRAM -> Pinned UVA RAM -> NVMe Direct I/O) Manager
// ============================================================================

class ElasticKvManager {
public:
    ElasticKvManager() = default;
    ElasticKvManager(const ElasticKvManager&) = delete;
    ElasticKvManager& operator=(const ElasticKvManager&) = delete;
    ~ElasticKvManager() { destroy(); }

    // ------------------------------------------------------------------------
    // Static OS helpers
    // ------------------------------------------------------------------------
    static size_t query_free_disk_bytes(const std::string& dir) {
        if (dir.empty()) return 0;
#ifdef _WIN32
        std::string probe = dir;
        while (!probe.empty()) {
            DWORD attrs = GetFileAttributesA(probe.c_str());
            if (attrs != INVALID_FILE_ATTRIBUTES && (attrs & FILE_ATTRIBUTE_DIRECTORY)) {
                break;
            }
            size_t pos = probe.find_last_of("\\/");
            if (pos == std::string::npos) {
                probe.clear();
                break;
            }
            if (pos == 2 && probe.size() >= 2 && probe[1] == ':') {
                probe = probe.substr(0, 3);
                break;
            }
            probe.resize(pos);
        }
        if (probe.empty()) probe = ".";
        ULARGE_INTEGER avail{}, total{}, total_free{};
        if (GetDiskFreeSpaceExA(probe.c_str(), &avail, &total, &total_free)) {
            return static_cast<size_t>(avail.QuadPart);
        }
        return 0;
#else
        std::string probe = dir;
        struct stat st{};
        while (!probe.empty()) {
            if (stat(probe.c_str(), &st) == 0 && S_ISDIR(st.st_mode)) break;
            size_t pos = probe.find_last_of('/');
            if (pos == std::string::npos) {
                probe = ".";
                break;
            }
            if (pos == 0) {
                probe = "/";
                break;
            }
            probe.resize(pos);
        }
        if (probe.empty()) probe = ".";
        struct statvfs vfs{};
        if (statvfs(probe.c_str(), &vfs) == 0) {
            return static_cast<size_t>(vfs.f_bavail) * static_cast<size_t>(vfs.f_frsize);
        }
        return 0;
#endif
    }

    static size_t query_free_ram_bytes() {
#ifdef _WIN32
        MEMORYSTATUSEX ms{};
        ms.dwLength = sizeof(ms);
        if (GlobalMemoryStatusEx(&ms)) {
            return static_cast<size_t>(ms.ullAvailPhys);
        }
        return 0;
#else
        FILE* f = std::fopen("/proc/meminfo", "r");
        if (!f) return 0;
        char line[256];
        size_t avail_kb = 0;
        size_t free_kb  = 0;
        while (std::fgets(line, sizeof(line), f)) {
            unsigned long long val = 0;
            if (std::sscanf(line, "MemAvailable: %llu kB", &val) == 1) {
                avail_kb = static_cast<size_t>(val);
                break;
            }
            if (std::sscanf(line, "MemFree: %llu kB", &val) == 1) {
                free_kb = static_cast<size_t>(val);
            }
        }
        std::fclose(f);
        return (avail_kb > 0 ? avail_kb : free_kb) * 1024ULL;
#endif
    }

    // ------------------------------------------------------------------------
    // Lifecycle
    // ------------------------------------------------------------------------
    bool init(const ElasticKvConfig& cfg) {
        destroy();

        if (cfg.num_layers <= 0 || cfg.max_virtual_seq <= 0) return false;
        if (cfg.kv_mode < 0 || cfg.kv_mode > 2) return false;

        cfg_       = cfg;
        kv_layout_ = get_kv_page_layout(cfg_.kv_mode);
        if (cfg_.pin_tail_pages < 0) cfg_.pin_tail_pages = 0;

        max_kv_pages_  = (cfg_.max_virtual_seq + KV_PAGE_TOKENS - 1) >> KV_PAGE_SHIFT;
        int max_groups = (cfg_.max_virtual_seq + 3) >> 2;
        max_idx_pages_ = (max_groups + IDX_PAGE_GROUPS - 1) >> IDX_PAGE_SHIFT;

        if (max_kv_pages_ <= 0 || max_idx_pages_ <= 0) return false;

        // Allocate fixed GPU page pointer tables (NEVER reallocated -> CUDA Graph safe!)
        const size_t kv_ptrs_total  = static_cast<size_t>(cfg_.num_layers) * static_cast<size_t>(max_kv_pages_);
        const size_t idx_ptrs_total = static_cast<size_t>(cfg_.num_layers) * static_cast<size_t>(max_idx_pages_);

        if (cudaMalloc(&d_kv_ptr_pool_, kv_ptrs_total * sizeof(uint8_t*)) != cudaSuccess) {
            cudaGetLastError();
            destroy();
            return false;
        }
        if (cudaMemset(d_kv_ptr_pool_, 0, kv_ptrs_total * sizeof(uint8_t*)) != cudaSuccess) {
            cudaGetLastError();
            destroy();
            return false;
        }

        if (cudaMalloc(&d_idx_ptr_pool_, idx_ptrs_total * sizeof(uint8_t*)) != cudaSuccess) {
            cudaGetLastError();
            destroy();
            return false;
        }
        if (cudaMemset(d_idx_ptr_pool_, 0, idx_ptrs_total * sizeof(uint8_t*)) != cudaSuccess) {
            cudaGetLastError();
            destroy();
            return false;
        }

        d_kv_page_ptrs_.resize(cfg_.num_layers);
        d_idx_page_ptrs_.resize(cfg_.num_layers);
        h_kv_ptrs_.assign(cfg_.num_layers, std::vector<uint8_t*>(max_kv_pages_, nullptr));
        h_idx_ptrs_.assign(cfg_.num_layers, std::vector<uint8_t*>(max_idx_pages_, nullptr));
        kv_dirty_min_.assign(cfg_.num_layers, INT_MAX);
        kv_dirty_max_.assign(cfg_.num_layers, -1);
        idx_dirty_min_.assign(cfg_.num_layers, INT_MAX);
        idx_dirty_max_.assign(cfg_.num_layers, -1);
        layer_ssd_count_.assign(cfg_.num_layers, 0);

        for (int l = 0; l < cfg_.num_layers; ++l) {
            d_kv_page_ptrs_[l]  = d_kv_ptr_pool_ + static_cast<size_t>(l) * static_cast<size_t>(max_kv_pages_);
            d_idx_page_ptrs_[l] = d_idx_ptr_pool_ + static_cast<size_t>(l) * static_cast<size_t>(max_idx_pages_);
        }

        // Metadata tables
        kv_meta_.resize(kv_ptrs_total);
        for (int l = 0; l < cfg_.num_layers; ++l) {
            for (int p = 0; p < max_kv_pages_; ++p) {
                KvPageMeta& m = kv_meta_[page_key(l, p)];
                m.tier      = KvTier::UNALLOC;
                m.ssd_clean = 0;
                m.slot_id   = -1;
                m.ssd_slot  = -1;
                m.lru_prev  = -1;
                m.lru_next  = -1;
                m.layer     = l;
                m.pid       = p;
            }
        }
        kv_protect_gen_.assign(kv_ptrs_total, 0);
        protect_gen_ = 1;

        idx_meta_.assign(idx_ptrs_total, IdxPageMeta{});

        // Compute capacities
        vram_cap_pages_ = static_cast<int>(cfg_.vram_budget_bytes / kv_layout_.page_bytes);
        ram_cap_pages_  = static_cast<int>(cfg_.ram_budget_bytes / kv_layout_.page_bytes);
        ssd_cap_pages_  = 0;
        ssd_enabled_    = false;

        // Setup Tier 2 NVMe swap file if configured
        if (!cfg_.ssd_dir.empty() && cfg_.ssd_budget_bytes >= kv_layout_.page_bytes) {
            if (!init_ssd_file()) {
                // Non-fatal if SSD directory cannot be opened? Actually fail cleanly if user explicitly asked
                // or check disk space: if disk space < min_free, ssd_cap_pages_ = 0 (graceful).
            }
        }

        // Allocate reusable 4 KiB-aligned bounce buffer (1 page) for SSD -> VRAM promotions
        if (ssd_enabled_) {
            if (cudaHostAlloc(&ssd_bounce_raw_, kv_layout_.page_bytes + KV_DISK_ALIGN, cudaHostAllocDefault) != cudaSuccess) {
                cudaGetLastError();
                destroy();
                return false;
            }
            uintptr_t addr = reinterpret_cast<uintptr_t>(ssd_bounce_raw_);
            uintptr_t aligned = (addr + KV_DISK_ALIGN - 1) & ~(KV_DISK_ALIGN - 1);
            ssd_bounce_ptr_ = reinterpret_cast<uint8_t*>(aligned);
        }

        stats_ = ElasticKvStats{};
        stats_.vram_cap_pages = vram_cap_pages_;
        stats_.ram_cap_pages  = ram_cap_pages_;
        stats_.ssd_cap_pages  = ssd_cap_pages_;

        initialized_ = true;
        return true;
    }

    void destroy() {
        auto safe_cuda_free = [](void* p) {
            if (!p) return;
            cudaError_t rc = cudaFree(p);
            if (rc != cudaSuccess && rc != cudaErrorCudartUnloading) cudaGetLastError();
        };
        auto safe_cuda_free_host = [](void* p) {
            if (!p) return;
            cudaError_t rc = cudaFreeHost(p);
            if (rc != cudaSuccess && rc != cudaErrorCudartUnloading) cudaGetLastError();
        };

        close_ssd_file();

        safe_cuda_free_host(ssd_bounce_raw_);
        ssd_bounce_raw_ = nullptr;
        ssd_bounce_ptr_ = nullptr;

        for (auto& s : vram_slabs_)     safe_cuda_free(s.ptr);
        for (auto& s : ram_slabs_)      safe_cuda_free_host(s.raw_host_ptr);
        for (auto& s : overflow_slabs_) safe_cuda_free_host(s.raw_host_ptr);
        for (auto& s : idx_vram_slabs_) safe_cuda_free(s.ptr);
        for (auto& s : idx_ram_slabs_)  safe_cuda_free_host(s.raw_host_ptr);

        vram_slabs_.clear();
        ram_slabs_.clear();
        overflow_slabs_.clear();
        idx_vram_slabs_.clear();
        idx_ram_slabs_.clear();

        vram_slots_.clear();
        vram_free_slots_.clear();
        ram_slots_.clear();
        ram_free_slots_.clear();
        idx_vram_slots_.clear();
        idx_vram_free_slots_.clear();
        idx_ram_slots_.clear();
        idx_ram_free_slots_.clear();

        safe_cuda_free(d_kv_ptr_pool_);
        safe_cuda_free(d_idx_ptr_pool_);
        d_kv_ptr_pool_  = nullptr;
        d_idx_ptr_pool_ = nullptr;

        d_kv_page_ptrs_.clear();
        d_idx_page_ptrs_.clear();
        h_kv_ptrs_.clear();
        h_idx_ptrs_.clear();
        kv_dirty_min_.clear();
        kv_dirty_max_.clear();
        idx_dirty_min_.clear();
        idx_dirty_max_.clear();
        layer_ssd_count_.clear();
        kv_meta_.clear();
        kv_protect_gen_.clear();
        idx_meta_.clear();
        ssd_free_slots_.clear();
        needed_pids_.clear();
        missing_pids_.clear();

        vram_lru_.clear();
        ram_lru_.clear();

        kv_vram_alloc_bytes_  = 0;
        kv_ram_alloc_bytes_   = 0;
        idx_vram_alloc_bytes_ = 0;
        idx_ram_alloc_bytes_  = 0;
        overflow_ram_bytes_   = 0;
        ssd_next_slot_        = 0;
        vram_cap_pages_       = 0;
        ram_cap_pages_        = 0;
        ssd_cap_pages_        = 0;
        ssd_enabled_          = false;
        max_kv_pages_             = 0;
        max_idx_pages_            = 0;
        highest_touched_kv_page_  = 0;
        highest_touched_idx_page_ = 0;
        stats_                    = ElasticKvStats{};
        initialized_              = false;
    }

    // ------------------------------------------------------------------------
    // Accessors (CUDA Graph safe fixed GPU pointers)
    // ------------------------------------------------------------------------
    uint8_t** kv_page_ptrs(int layer) const {
        return (layer >= 0 && layer < cfg_.num_layers) ? d_kv_page_ptrs_[layer] : nullptr;
    }

    uint8_t** idx_page_ptrs(int layer) const {
        return (layer >= 0 && layer < cfg_.num_layers) ? d_idx_page_ptrs_[layer] : nullptr;
    }

    bool has_any_ssd_pages() const {
        return stats_.ssd_pages_total > 0;
    }

    bool has_any_idx_ram_pages() const {
        return idx_ram_alloc_bytes_ > 0;
    }

    bool layer_has_ssd_pages(int layer) const {
        return (layer >= 0 && layer < cfg_.num_layers) ? (layer_ssd_count_[layer] > 0) : false;
    }

    int max_total_tokens() const {
        if (!initialized_ || cfg_.num_layers <= 0) return 0;
        int64_t total_pages = static_cast<int64_t>(vram_cap_pages_)
                            + static_cast<int64_t>(ram_cap_pages_)
                            + static_cast<int64_t>(ssd_cap_pages_);
        int64_t per_layer = total_pages / static_cast<int64_t>(cfg_.num_layers);
        int64_t toks = per_layer * static_cast<int64_t>(KV_PAGE_TOKENS);
        if (toks > static_cast<int64_t>(cfg_.max_virtual_seq)) {
            toks = static_cast<int64_t>(cfg_.max_virtual_seq);
        }
        return static_cast<int>(toks);
    }

    int max_virtual_seq() const { return cfg_.max_virtual_seq; }
    int kv_mode() const { return cfg_.kv_mode; }

    ElasticKvStats get_stats() const {
        ElasticKvStats s = stats_;
        s.vram_cap_pages   = vram_cap_pages_;
        s.ram_cap_pages    = ram_cap_pages_;
        s.ssd_cap_pages    = ssd_cap_pages_;
        s.vram_alloc_bytes = kv_vram_alloc_bytes_ + idx_vram_alloc_bytes_;
        s.ram_alloc_bytes  = kv_ram_alloc_bytes_ + idx_ram_alloc_bytes_ + overflow_ram_bytes_;
        return s;
    }

    // ------------------------------------------------------------------------
    // ensure_capacity: Lazy page growth, VRAM pinning, LRU spilling
    // ------------------------------------------------------------------------
    bool ensure_capacity(int needed_tokens, int current_pos, cudaStream_t stream) {
        if (!initialized_) return false;
        if (needed_tokens <= 0) return true;
        if (needed_tokens > cfg_.max_virtual_seq) return false;

        if (current_pos < 0) current_pos = 0;
        if (current_pos >= needed_tokens) current_pos = needed_tokens - 1;

        const int need_kv_pages  = (needed_tokens + KV_PAGE_TOKENS - 1) >> KV_PAGE_SHIFT;
        const int need_groups    = (needed_tokens + 3) >> 2;
        const int need_idx_pages = (need_groups + IDX_PAGE_GROUPS - 1) >> IDX_PAGE_SHIFT;

        if (need_kv_pages > max_kv_pages_ || need_idx_pages > max_idx_pages_) return false;

        bool synced = false;

        // 1. Lazily allocate Index pages [active_idx_pages_ .. need_idx_pages - 1]
        if (need_idx_pages > stats_.active_idx_pages) {
            for (int ip = stats_.active_idx_pages; ip < need_idx_pages; ++ip) {
                if (ip + 1 > highest_touched_idx_page_) highest_touched_idx_page_ = ip + 1;
                for (int l = 0; l < cfg_.num_layers; ++l) {
                    if (!allocate_idx_page(l, ip)) {
                        flush_dirty_idx_ptrs(stream);
                        flush_dirty_kv_ptrs(stream);
                        return false;
                    }
                }
            }
            stats_.active_idx_pages = need_idx_pages;
        }

        // Update effective KV VRAM cap (accounting for any VRAM used by Index slabs)
        update_kv_vram_cap();

        // 2. Compute VRAM pinning range: Page 0 (attention sink) + tail pages
        const int write_start_pid = current_pos >> KV_PAGE_SHIFT;
        const int last_needed_pid = need_kv_pages - 1;

        const int max_pin_per_layer = (vram_cap_pages_ > 0) ? (vram_cap_pages_ / cfg_.num_layers) : 0;
        const bool pin_page0        = (max_pin_per_layer >= 2);
        const int tail_pin_budget   = std::max(0, max_pin_per_layer - (pin_page0 ? 1 : 0));

        int desired_tail_tok   = current_pos - cfg_.pin_tail_pages * KV_PAGE_TOKENS;
        if (desired_tail_tok < 0) desired_tail_tok = 0;
        int desired_tail_start = desired_tail_tok >> KV_PAGE_SHIFT;

        int pin_tail_start = last_needed_pid + 1;
        if (tail_pin_budget > 0) {
            int clamped_start = last_needed_pid - tail_pin_budget + 1;
            if (clamped_start < 0) clamped_start = 0;
            pin_tail_start = std::max(desired_tail_start, clamped_start);
            if (pin_tail_start > last_needed_pid) pin_tail_start = last_needed_pid;
        }

        auto is_pinned = [pin_page0, pin_tail_start, last_needed_pid](int pid) -> bool {
            if (pin_page0 && pid == 0) return true;
            if (pid >= pin_tail_start && pid <= last_needed_pid) return true;
            return false;
        };

        // Protect currently-written & pinned pages from Pass-1 SSD eviction
        uint32_t pgen = next_protect_gen();
        for (int l = 0; l < cfg_.num_layers; ++l) {
            if (pin_page0 && stats_.active_kv_pages > 0) {
                kv_protect_gen_[page_key(l, 0)] = pgen;
            }
            int p_lo = std::min(write_start_pid, pin_tail_start);
            int p_hi = std::min(last_needed_pid, max_kv_pages_ - 1);
            for (int p = p_lo; p <= p_hi; ++p) {
                kv_protect_gen_[page_key(l, p)] = pgen;
            }
        }

        // Mark pages in the active write range as dirty (will be modified by GPU)
        {
            int existing_hi = std::min(last_needed_pid, stats_.active_kv_pages - 1);
            for (int p = write_start_pid; p <= existing_hi; ++p) {
                for (int l = 0; l < cfg_.num_layers; ++l) {
                    kv_meta_[page_key(l, p)].ssd_clean = 0;
                }
            }
        }

        // 3. Ensure existing pinned pages are promoted to VRAM (and active write pages not on SSD)
        if (stats_.active_kv_pages > 0) {
            // Page 0
            if (pin_page0) {
                for (int l = 0; l < cfg_.num_layers; ++l) {
                    int key = page_key(l, 0);
                    if (kv_meta_[key].tier != KvTier::UNALLOC && kv_meta_[key].tier != KvTier::VRAM) {
                        if (!promote_page_to_vram(key, is_pinned, pgen, stream, synced)) {
                            // If VRAM couldn't promote, at least ensure not on SSD
                            if (kv_meta_[key].tier == KvTier::NVME_SSD) {
                                if (!promote_ssd_page_to_ram(key, pgen, /*allow_fallback=*/true, stream, synced)) {
                                    flush_dirty_idx_ptrs(stream);
                                    flush_dirty_kv_ptrs(stream);
                                    return false;
                                }
                            }
                        }
                    } else if (kv_meta_[key].tier == KvTier::VRAM) {
                        vram_lru_.touch(key, kv_meta_);
                    }
                }
            }

            // Existing tail / write pages
            int exist_lo = std::min(write_start_pid, pin_tail_start);
            int exist_hi = std::min(last_needed_pid, stats_.active_kv_pages - 1);
            for (int p = exist_lo; p <= exist_hi; ++p) {
                if (p == 0 && pin_page0) continue;
                bool want_vram = is_pinned(p);
                for (int l = 0; l < cfg_.num_layers; ++l) {
                    int key = page_key(l, p);
                    KvPageMeta& m = kv_meta_[key];
                    if (m.tier == KvTier::UNALLOC) continue;
                    if (want_vram) {
                        if (m.tier != KvTier::VRAM) {
                            if (!promote_page_to_vram(key, is_pinned, pgen, stream, synced)) {
                                if (m.tier == KvTier::NVME_SSD) {
                                    if (!promote_ssd_page_to_ram(key, pgen, /*allow_fallback=*/true, stream, synced)) {
                                        flush_dirty_idx_ptrs(stream);
                                        flush_dirty_kv_ptrs(stream);
                                        return false;
                                    }
                                }
                            }
                        } else {
                            vram_lru_.touch(key, kv_meta_);
                        }
                    } else if (m.tier == KvTier::NVME_SSD && p >= write_start_pid) {
                        if (!promote_ssd_page_to_ram(key, pgen, /*allow_fallback=*/true, stream, synced)) {
                            flush_dirty_idx_ptrs(stream);
                            flush_dirty_kv_ptrs(stream);
                            return false;
                        }
                    }
                }
            }
        }

        // 4. Lazily allocate new KV pages [active_kv_pages_ .. need_kv_pages - 1]
        for (int p = stats_.active_kv_pages; p < need_kv_pages; ++p) {
            if (p + 1 > highest_touched_kv_page_) highest_touched_kv_page_ = p + 1;
            for (int l = 0; l < cfg_.num_layers; ++l) {
                int key = page_key(l, p);
                if (kv_meta_[key].tier != KvTier::UNALLOC) continue;

                // Protect this exact page from being chosen in Pass-2 eviction
                if (!allocate_new_kv_page(key, is_pinned, pgen, stream, synced)) {
                    flush_dirty_idx_ptrs(stream);
                    flush_dirty_kv_ptrs(stream);
                    return false;
                }
            }
            stats_.active_kv_pages = p + 1;
        }

        if (needed_tokens > stats_.active_tokens) {
            stats_.active_tokens = needed_tokens;
        }

        flush_dirty_idx_ptrs(stream);
        flush_dirty_kv_ptrs(stream);
        return true;
    }

    // ------------------------------------------------------------------------
    // fault_in_ssd_pages: Parallel NVMe demand paging into Tier 1 UVA RAM
    // ------------------------------------------------------------------------
    bool fault_in_ssd_pages(int layer, const int* h_topk_grp, int B, int valid_len, cudaStream_t stream) {
        if (!initialized_) return false;
        if (layer < 0 || layer >= cfg_.num_layers) return false;
        if (valid_len <= 0) return true;
        if (!layer_has_ssd_pages(layer)) return true;

        uint32_t pgen = next_protect_gen();
        needed_pids_.clear();
        missing_pids_.clear();

        auto add_needed = [&](int pid) {
            if (pid < 0 || pid >= stats_.active_kv_pages) return;
            int key = page_key(layer, pid);
            if (kv_protect_gen_[key] == pgen) return;
            kv_protect_gen_[key] = pgen;
            needed_pids_.push_back(pid);

            KvPageMeta& m = kv_meta_[key];
            if (m.tier == KvTier::NVME_SSD) {
                missing_pids_.push_back(pid);
            } else if (m.tier == KvTier::RAM_UVA) {
                ram_lru_.touch(key, kv_meta_);
            } else if (m.tier == KvTier::VRAM) {
                vram_lru_.touch(key, kv_meta_);
            }
        };

        if (h_topk_grp != nullptr) {
            const int total_entries = B * 512;
            for (int i = 0; i < total_entries; ++i) {
                int g = h_topk_grp[i];
                if (g >= 0) {
                    add_needed(g >> 4);
                }
            }
            // Tail pages covering [(valid_len & ~3) >> 6 .. (valid_len - 1) >> 6]
            int tail_lo = (valid_len & ~3) >> KV_PAGE_SHIFT;
            int tail_hi = (valid_len - 1) >> KV_PAGE_SHIFT;
            for (int p = tail_lo; p <= tail_hi; ++p) {
                add_needed(p);
            }
        } else {
            // Dense attention: all pages [0 .. (valid_len - 1) >> 6]
            int last_p = (valid_len - 1) >> KV_PAGE_SHIFT;
            for (int p = 0; p <= last_p; ++p) {
                add_needed(p);
            }
        }

        if (missing_pids_.empty()) return true;

        bool synced = false;
        const size_t n_miss = missing_pids_.size();
        std::vector<int> assigned_slots(n_miss, -1);
        std::vector<SsdIoReq> io_reqs(n_miss);

        // Acquire RAM slots for all missing pages (evicting unprotected LRU pages,
        // or allocating a temporary overflow UVA slab if RAM pool < needed_set!)
        for (size_t i = 0; i < n_miss; ++i) {
            int slot = acquire_ram_slot_for_fault(pgen, static_cast<int>(n_miss - i), stream, synced);
            if (slot < 0) {
                // Rollback already acquired slots back to free list
                for (size_t j = 0; j < i; ++j) {
                    if (assigned_slots[j] >= 0) ram_free_slots_.push_back(assigned_slots[j]);
                }
                flush_dirty_kv_ptrs(stream);
                return false;
            }
            assigned_slots[i] = slot;

            int pid = missing_pids_[i];
            int key = page_key(layer, pid);
            io_reqs[i].ssd_slot = kv_meta_[key].ssd_slot;
            io_reqs[i].host_ptr = ram_slots_[slot].host_ptr;
        }

        // Ensure GPU is done reading/writing any recycled RAM slots before CPU overwrites them
        ensure_stream_synced(stream, synced);

        // Parallel NVMe Direct I/O read
        if (!ssd_read_batch(io_reqs)) {
            for (size_t i = 0; i < n_miss; ++i) {
                if (assigned_slots[i] >= 0) ram_free_slots_.push_back(assigned_slots[i]);
            }
            flush_dirty_kv_ptrs(stream);
            return false;
        }

        // Publish faulted pages into Tier 1 UVA RAM & GPU page table
        for (size_t i = 0; i < n_miss; ++i) {
            int pid  = missing_pids_[i];
            int slot = assigned_slots[i];
            int key  = page_key(layer, pid);

            KvPageMeta& m = kv_meta_[key];
            m.tier      = KvTier::RAM_UVA;
            m.slot_id   = slot;
            m.ssd_clean = 1; // SSD copy remains valid -> 0 writes on future re-eviction!
            ram_lru_.push_front(key, kv_meta_);

            stats_.ssd_pages_total--;
            stats_.ram_pages_total++;
            layer_ssd_count_[layer]--;
            stats_.ssd_reads++;

            set_kv_ptr(layer, pid, ram_slots_[slot].dev_ptr);
        }

        flush_dirty_kv_ptrs(stream);
        return true;
    }

    // ------------------------------------------------------------------------
    // reset_sequence: O(active_pages) logical reset + optional idle trim
    // ------------------------------------------------------------------------
    void reset_sequence(cudaStream_t stream) {
        if (!initialized_) return;

        if (stats_.active_kv_pages > 0 || stats_.active_idx_pages > 0 ||
            highest_touched_kv_page_ > 0 || highest_touched_idx_page_ > 0) {
            cudaError_t rc = cudaStreamSynchronize(stream);
            if (rc != cudaSuccess && rc != cudaErrorCudartUnloading) cudaGetLastError();
        }

        // 1. Reclaim active (and any partially-allocated) KV pages
        const int active_kv = std::max(stats_.active_kv_pages, highest_touched_kv_page_);
        if (active_kv > 0) {
            for (int l = 0; l < cfg_.num_layers; ++l) {
                for (int p = 0; p < active_kv; ++p) {
                    int key = page_key(l, p);
                    KvPageMeta& m = kv_meta_[key];
                    if (m.tier == KvTier::VRAM) {
                        if (m.slot_id >= 0) vram_free_slots_.push_back(m.slot_id);
                    } else if (m.tier == KvTier::RAM_UVA) {
                        if (m.slot_id >= 0 && !ram_slots_[m.slot_id].is_overflow) {
                            ram_free_slots_.push_back(m.slot_id);
                        }
                    }
                    m.tier      = KvTier::UNALLOC;
                    m.ssd_clean = 0;
                    m.slot_id   = -1;
                    m.ssd_slot  = -1;
                    m.lru_prev  = -1;
                    m.lru_next  = -1;
                    h_kv_ptrs_[l][p] = nullptr;
                }
                cudaMemsetAsync(d_kv_page_ptrs_[l], 0, static_cast<size_t>(active_kv) * sizeof(uint8_t*), stream);
                kv_dirty_min_[l]    = INT_MAX;
                kv_dirty_max_[l]    = -1;
                layer_ssd_count_[l] = 0;
            }
        }
        highest_touched_kv_page_ = 0;
        vram_lru_.clear();
        ram_lru_.clear();
        ssd_free_slots_.clear();
        ssd_next_slot_ = 0;

        // 2. Reclaim active (and any partially-allocated) Index pages
        const int active_idx = std::max(stats_.active_idx_pages, highest_touched_idx_page_);
        if (active_idx > 0) {
            for (int l = 0; l < cfg_.num_layers; ++l) {
                for (int ip = 0; ip < active_idx; ++ip) {
                    int ikey = idx_key(l, ip);
                    IdxPageMeta& im = idx_meta_[ikey];
                    if (im.tier == KvTier::VRAM && im.slot_id >= 0) {
                        idx_vram_free_slots_.push_back(im.slot_id);
                    } else if (im.tier == KvTier::RAM_UVA && im.slot_id >= 0) {
                        idx_ram_free_slots_.push_back(im.slot_id);
                    }
                    im.tier    = KvTier::UNALLOC;
                    im.slot_id = -1;
                    h_idx_ptrs_[l][ip] = nullptr;
                }
                cudaMemsetAsync(d_idx_page_ptrs_[l], 0, static_cast<size_t>(active_idx) * sizeof(uint8_t*), stream);
                idx_dirty_min_[l] = INT_MAX;
                idx_dirty_max_[l] = -1;
            }
        }
        highest_touched_idx_page_ = 0;

        // 3. Always free temporary overflow RAM slabs so repeated requests never leak
        if (!overflow_slabs_.empty()) {
            for (auto& s : overflow_slabs_) {
                if (s.raw_host_ptr) {
                    cudaError_t rc = cudaFreeHost(s.raw_host_ptr);
                    if (rc != cudaSuccess && rc != cudaErrorCudartUnloading) cudaGetLastError();
                }
            }
            overflow_slabs_.clear();
            overflow_ram_bytes_ = 0;
            rebuild_permanent_ram_slots();
        }

        // 4. Optional idle trimming: release RAM slabs and truncate SSD swap file
        if (cfg_.trim_idle) {
            for (auto& s : ram_slabs_) {
                if (s.raw_host_ptr) {
                    cudaError_t rc = cudaFreeHost(s.raw_host_ptr);
                    if (rc != cudaSuccess && rc != cudaErrorCudartUnloading) cudaGetLastError();
                }
            }
            ram_slabs_.clear();
            ram_slots_.clear();
            ram_free_slots_.clear();
            kv_ram_alloc_bytes_ = 0;

            for (auto& s : idx_ram_slabs_) {
                if (s.raw_host_ptr) {
                    cudaError_t rc = cudaFreeHost(s.raw_host_ptr);
                    if (rc != cudaSuccess && rc != cudaErrorCudartUnloading) cudaGetLastError();
                }
            }
            idx_ram_slabs_.clear();
            idx_ram_slots_.clear();
            idx_ram_free_slots_.clear();
            idx_ram_alloc_bytes_ = 0;

            truncate_ssd_file();
        }

        // Reset active & per-sequence counters
        stats_.active_tokens    = 0;
        stats_.active_kv_pages  = 0;
        stats_.active_idx_pages = 0;
        stats_.vram_pages_total = 0;
        stats_.ram_pages_total  = 0;
        stats_.ssd_pages_total  = 0;
        stats_.vram_evictions   = 0;
        stats_.ram_evictions    = 0;
        stats_.ssd_writes       = 0;
        stats_.ssd_reads        = 0;
    }

    // ------------------------------------------------------------------------
    // truncate_to: Keep prefix pages [0 .. keep_tokens/64 - 1] intact and
    // reclaim tail pages >= keep_tokens/64 for Hybrid Prefix Caching!
    // Requires keep_tokens % KV_PAGE_TOKENS == 0.
    // ------------------------------------------------------------------------
    void truncate_to(int keep_tokens, cudaStream_t stream) {
        if (!initialized_) return;
        if (keep_tokens <= 0) {
            reset_sequence(stream);
            return;
        }
        const int keep_kv_pages  = keep_tokens >> KV_PAGE_SHIFT;
        const int keep_groups    = keep_tokens >> 2;
        const int keep_idx_pages = (keep_groups + IDX_PAGE_GROUPS - 1) >> IDX_PAGE_SHIFT;

        const int active_kv  = std::max(stats_.active_kv_pages, highest_touched_kv_page_);
        const int active_idx = std::max(stats_.active_idx_pages, highest_touched_idx_page_);
        if (keep_kv_pages >= active_kv && keep_idx_pages >= active_idx) {
            stats_.active_tokens = keep_tokens;
            return;
        }

        cudaError_t rc = cudaStreamSynchronize(stream);
        if (rc != cudaSuccess && rc != cudaErrorCudartUnloading) cudaGetLastError();

        if (keep_kv_pages < active_kv) {
            for (int l = 0; l < cfg_.num_layers; ++l) {
                for (int p = keep_kv_pages; p < active_kv; ++p) {
                    int key = page_key(l, p);
                    KvPageMeta& m = kv_meta_[key];
                    if (m.tier == KvTier::VRAM) {
                        vram_lru_.remove(key, kv_meta_);
                        if (m.slot_id >= 0) vram_free_slots_.push_back(m.slot_id);
                        if (stats_.vram_pages_total > 0) stats_.vram_pages_total--;
                    } else if (m.tier == KvTier::RAM_UVA) {
                        ram_lru_.remove(key, kv_meta_);
                        if (m.slot_id >= 0 && !ram_slots_[m.slot_id].is_overflow) {
                            ram_free_slots_.push_back(m.slot_id);
                        }
                        if (stats_.ram_pages_total > 0) stats_.ram_pages_total--;
                    } else if (m.tier == KvTier::NVME_SSD) {
                        if (m.ssd_slot >= 0) ssd_free_slots_.push_back(m.ssd_slot);
                        if (layer_ssd_count_[l] > 0) layer_ssd_count_[l]--;
                        if (stats_.ssd_pages_total > 0) stats_.ssd_pages_total--;
                    }
                    m.tier      = KvTier::UNALLOC;
                    m.ssd_clean = 0;
                    m.slot_id   = -1;
                    m.ssd_slot  = -1;
                    m.lru_prev  = -1;
                    m.lru_next  = -1;
                    h_kv_ptrs_[l][p] = nullptr;
                }
                int n_clr = active_kv - keep_kv_pages;
                cudaMemsetAsync(d_kv_page_ptrs_[l] + keep_kv_pages, 0,
                                static_cast<size_t>(n_clr) * sizeof(uint8_t*), stream);
                kv_dirty_min_[l] = INT_MAX;
                kv_dirty_max_[l] = -1;
            }
            highest_touched_kv_page_ = keep_kv_pages;
            stats_.active_kv_pages   = keep_kv_pages;
        }

        if (keep_idx_pages < active_idx) {
            for (int l = 0; l < cfg_.num_layers; ++l) {
                for (int ip = keep_idx_pages; ip < active_idx; ++ip) {
                    int ikey = idx_key(l, ip);
                    IdxPageMeta& im = idx_meta_[ikey];
                    if (im.tier == KvTier::VRAM && im.slot_id >= 0) {
                        idx_vram_free_slots_.push_back(im.slot_id);
                    } else if (im.tier == KvTier::RAM_UVA && im.slot_id >= 0) {
                        idx_ram_free_slots_.push_back(im.slot_id);
                    }
                    im.tier    = KvTier::UNALLOC;
                    im.slot_id = -1;
                    h_idx_ptrs_[l][ip] = nullptr;
                }
                int n_clr = active_idx - keep_idx_pages;
                cudaMemsetAsync(d_idx_page_ptrs_[l] + keep_idx_pages, 0,
                                static_cast<size_t>(n_clr) * sizeof(uint8_t*), stream);
                idx_dirty_min_[l] = INT_MAX;
                idx_dirty_max_[l] = -1;
            }
            highest_touched_idx_page_ = keep_idx_pages;
            stats_.active_idx_pages   = keep_idx_pages;
        }

        stats_.active_tokens = keep_tokens;
    }

private:
    // ------------------------------------------------------------------------
    // Internal Data Structures
    // ------------------------------------------------------------------------
    struct KvPageMeta {
        KvTier   tier      = KvTier::UNALLOC;
        uint8_t  ssd_clean = 0;
        int32_t  slot_id   = -1;
        int32_t  ssd_slot  = -1;
        int32_t  lru_prev  = -1;
        int32_t  lru_next  = -1;
        int32_t  layer     = 0;
        int32_t  pid       = 0;
    };

    struct IdxPageMeta {
        KvTier  tier    = KvTier::UNALLOC;
        int32_t slot_id = -1;
    };

    struct VramSlab {
        uint8_t* ptr   = nullptr;
        size_t   bytes = 0;
    };

    struct RamSlab {
        void*    raw_host_ptr = nullptr;
        uint8_t* host_ptr     = nullptr; // 4 KiB-aligned
        uint8_t* dev_ptr      = nullptr; // UVA device pointer matching host_ptr
        size_t   alloc_bytes  = 0;
        int      num_slots    = 0;
    };

    struct RamSlot {
        uint8_t* host_ptr    = nullptr;
        uint8_t* dev_ptr     = nullptr;
        bool     is_overflow = false;
    };

    struct SsdIoReq {
        int      ssd_slot = -1;
        uint8_t* host_ptr = nullptr;
    };

    struct LruList {
        int head  = -1; // MRU
        int tail  = -1; // LRU
        int count = 0;

        void clear() { head = -1; tail = -1; count = 0; }

        void push_front(int key, std::vector<KvPageMeta>& meta) {
            KvPageMeta& m = meta[key];
            m.lru_prev = -1;
            m.lru_next = head;
            if (head >= 0) {
                meta[head].lru_prev = key;
            } else {
                tail = key;
            }
            head = key;
            count++;
        }

        void remove(int key, std::vector<KvPageMeta>& meta) {
            KvPageMeta& m = meta[key];
            if (m.lru_prev >= 0) {
                meta[m.lru_prev].lru_next = m.lru_next;
            } else {
                head = m.lru_next;
            }
            if (m.lru_next >= 0) {
                meta[m.lru_next].lru_prev = m.lru_prev;
            } else {
                tail = m.lru_prev;
            }
            m.lru_prev = -1;
            m.lru_next = -1;
            count--;
        }

        void touch(int key, std::vector<KvPageMeta>& meta) {
            if (head == key) return;
            remove(key, meta);
            push_front(key, meta);
        }
    };

    // ------------------------------------------------------------------------
    // Indexing & Sync Helpers
    // ------------------------------------------------------------------------
    inline int page_key(int layer, int pid) const {
        return layer * max_kv_pages_ + pid;
    }

    inline int idx_key(int layer, int ip) const {
        return layer * max_idx_pages_ + ip;
    }

    uint32_t next_protect_gen() {
        protect_gen_++;
        if (protect_gen_ == 0) {
            std::fill(kv_protect_gen_.begin(), kv_protect_gen_.end(), 0);
            protect_gen_ = 1;
        }
        return protect_gen_;
    }

    static void ensure_stream_synced(cudaStream_t stream, bool& synced) {
        if (!synced) {
            cudaError_t rc = cudaStreamSynchronize(stream);
            if (rc != cudaSuccess && rc != cudaErrorCudartUnloading) cudaGetLastError();
            synced = true;
        }
    }

    void set_kv_ptr(int layer, int pid, uint8_t* ptr) {
        h_kv_ptrs_[layer][pid] = ptr;
        if (pid < kv_dirty_min_[layer]) kv_dirty_min_[layer] = pid;
        if (pid > kv_dirty_max_[layer]) kv_dirty_max_[layer] = pid;
    }

    void set_idx_ptr(int layer, int ip, uint8_t* ptr) {
        h_idx_ptrs_[layer][ip] = ptr;
        if (ip < idx_dirty_min_[layer]) idx_dirty_min_[layer] = ip;
        if (ip > idx_dirty_max_[layer]) idx_dirty_max_[layer] = ip;
    }

    void flush_dirty_kv_ptrs(cudaStream_t stream) {
        constexpr int kMaxChunk = 4096; // 32 KiB per H2D copy
        for (int l = 0; l < cfg_.num_layers; ++l) {
            int lo = kv_dirty_min_[l];
            int hi = kv_dirty_max_[l];
            if (lo > hi) continue;
            for (int pos = lo; pos <= hi; pos += kMaxChunk) {
                int cnt = std::min(kMaxChunk, hi - pos + 1);
                cudaMemcpyAsync(
                    d_kv_page_ptrs_[l] + pos,
                    h_kv_ptrs_[l].data() + pos,
                    static_cast<size_t>(cnt) * sizeof(uint8_t*),
                    cudaMemcpyHostToDevice,
                    stream);
            }
            kv_dirty_min_[l] = INT_MAX;
            kv_dirty_max_[l] = -1;
        }
    }

    void flush_dirty_idx_ptrs(cudaStream_t stream) {
        constexpr int kMaxChunk = 4096;
        for (int l = 0; l < cfg_.num_layers; ++l) {
            int lo = idx_dirty_min_[l];
            int hi = idx_dirty_max_[l];
            if (lo > hi) continue;
            for (int pos = lo; pos <= hi; pos += kMaxChunk) {
                int cnt = std::min(kMaxChunk, hi - pos + 1);
                cudaMemcpyAsync(
                    d_idx_page_ptrs_[l] + pos,
                    h_idx_ptrs_[l].data() + pos,
                    static_cast<size_t>(cnt) * sizeof(uint8_t*),
                    cudaMemcpyHostToDevice,
                    stream);
            }
            idx_dirty_min_[l] = INT_MAX;
            idx_dirty_max_[l] = -1;
        }
    }

    size_t idx_vram_reserve_bytes() const {
        // Reserve a small slice of Tier-0 VRAM for tiny Group-4 indexer pages (~33 B/tok)
        // so lazy KV slabs cannot starve indexer pages into PCIe RAM at 12K..100K+ context!
        if (cfg_.ram_budget_bytes < IDX_PAGE_BYTES || cfg_.vram_budget_bytes < (64ULL << 20)) {
            return 0;
        }
        return std::min<size_t>(cfg_.vram_budget_bytes / 6ULL, 96ULL << 20);
    }

    void update_kv_vram_cap() {
        size_t idx_hold = std::max(idx_vram_alloc_bytes_, idx_vram_reserve_bytes());
        size_t avail = (cfg_.vram_budget_bytes > idx_hold)
                       ? (cfg_.vram_budget_bytes - idx_hold)
                       : 0;
        vram_cap_pages_ = static_cast<int>(avail / kv_layout_.page_bytes);
    }

    // ------------------------------------------------------------------------
    // Slab Allocators (Lazy Growth with Small-Budget Clamping)
    // ------------------------------------------------------------------------
    bool grow_kv_vram_slab() {
        const size_t idx_hold   = std::max(idx_vram_alloc_bytes_, idx_vram_reserve_bytes());
        const size_t total_vram = kv_vram_alloc_bytes_ + idx_hold;
        if (total_vram >= cfg_.vram_budget_bytes) return false;
        const size_t rem = cfg_.vram_budget_bytes - total_vram;
        if (rem < kv_layout_.page_bytes) return false;

        // Target 32 MiB slab; clamp cleanly down for small budgets (e.g. 4 MiB tests)
        size_t target = 32ULL << 20;
        if (cfg_.vram_budget_bytes < (128ULL << 20)) {
            target = std::max(kv_layout_.page_bytes * 8ULL, cfg_.vram_budget_bytes / 4ULL);
        }
        size_t slab_bytes = std::min(target, rem);
        size_t n_slots    = slab_bytes / kv_layout_.page_bytes;
        if (n_slots == 0) return false;
        slab_bytes = n_slots * kv_layout_.page_bytes;

        void* ptr = nullptr;
        if (cudaMalloc(&ptr, slab_bytes) != cudaSuccess) {
            cudaGetLastError();
            // Retry with smaller chunk down to 1 page if fragmented
            while (n_slots > 1) {
                n_slots /= 2;
                slab_bytes = n_slots * kv_layout_.page_bytes;
                if (cudaMalloc(&ptr, slab_bytes) == cudaSuccess) break;
                cudaGetLastError();
                ptr = nullptr;
            }
            if (!ptr) return false;
        }

        uint8_t* base = static_cast<uint8_t*>(ptr);
        vram_slabs_.push_back(VramSlab{base, slab_bytes});
        kv_vram_alloc_bytes_ += slab_bytes;

        const int start_slot = static_cast<int>(vram_slots_.size());
        vram_slots_.reserve(vram_slots_.size() + n_slots);
        vram_free_slots_.reserve(vram_free_slots_.size() + n_slots);
        for (size_t i = 0; i < n_slots; ++i) {
            vram_slots_.push_back(base + i * kv_layout_.page_bytes);
            vram_free_slots_.push_back(start_slot + static_cast<int>(n_slots - 1 - i));
        }
        return true;
    }

    bool alloc_pinned_aligned_slab(size_t n_slots, size_t slot_bytes, RamSlab& out) {
        const size_t payload = n_slots * slot_bytes;
        void* raw = nullptr;
        size_t alloc_sz = payload;
        if (cudaHostAlloc(&raw, alloc_sz, cudaHostAllocMapped) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }

        uintptr_t addr = reinterpret_cast<uintptr_t>(raw);
        if ((addr & (KV_DISK_ALIGN - 1)) != 0) {
            // Reallocate with alignment padding so every slot is strictly 4 KiB-aligned for Direct I/O
            cudaFreeHost(raw);
            raw = nullptr;
            alloc_sz = payload + KV_DISK_ALIGN;
            if (cudaHostAlloc(&raw, alloc_sz, cudaHostAllocMapped) != cudaSuccess) {
                cudaGetLastError();
                return false;
            }
            addr = reinterpret_cast<uintptr_t>(raw);
        }

        uintptr_t aligned = (addr + KV_DISK_ALIGN - 1) & ~(KV_DISK_ALIGN - 1);
        size_t delta      = static_cast<size_t>(aligned - addr);

        void* raw_dev = nullptr;
        if (cudaHostGetDevicePointer(&raw_dev, raw, 0) != cudaSuccess) {
            cudaGetLastError();
            cudaFreeHost(raw);
            return false;
        }

        out.raw_host_ptr = raw;
        out.host_ptr     = reinterpret_cast<uint8_t*>(aligned);
        out.dev_ptr      = static_cast<uint8_t*>(raw_dev) + delta;
        out.alloc_bytes  = payload;
        out.num_slots    = static_cast<int>(n_slots);
        return true;
    }

    bool grow_kv_ram_slab() {
        const size_t total_ram = kv_ram_alloc_bytes_ + (ssd_enabled_ ? 0 : idx_ram_alloc_bytes_);
        if (total_ram >= cfg_.ram_budget_bytes) return false;
        const size_t rem = cfg_.ram_budget_bytes - total_ram;
        if (rem < kv_layout_.page_bytes) return false;

        // Target 64 MiB slab; clamp cleanly down for small budgets
        size_t target = 64ULL << 20;
        if (cfg_.ram_budget_bytes < (256ULL << 20)) {
            target = std::max(kv_layout_.page_bytes * 16ULL, cfg_.ram_budget_bytes / 4ULL);
        }
        size_t slab_bytes = std::min(target, rem);
        size_t n_slots    = slab_bytes / kv_layout_.page_bytes;
        if (n_slots == 0) return false;

        RamSlab slab{};
        if (!alloc_pinned_aligned_slab(n_slots, kv_layout_.page_bytes, slab)) {
            while (n_slots > 1) {
                n_slots /= 2;
                if (alloc_pinned_aligned_slab(n_slots, kv_layout_.page_bytes, slab)) break;
                slab.raw_host_ptr = nullptr;
            }
            if (!slab.raw_host_ptr) return false;
        }

        ram_slabs_.push_back(slab);
        kv_ram_alloc_bytes_ += slab.alloc_bytes;

        const int start_slot = static_cast<int>(ram_slots_.size());
        ram_slots_.reserve(ram_slots_.size() + slab.num_slots);
        ram_free_slots_.reserve(ram_free_slots_.size() + slab.num_slots);
        for (int i = 0; i < slab.num_slots; ++i) {
            ram_slots_.push_back(RamSlot{
                slab.host_ptr + static_cast<size_t>(i) * kv_layout_.page_bytes,
                slab.dev_ptr + static_cast<size_t>(i) * kv_layout_.page_bytes,
                false
            });
            ram_free_slots_.push_back(start_slot + (slab.num_slots - 1 - i));
        }
        return true;
    }

    bool allocate_overflow_ram_slab(int min_slots) {
        int n_slots = std::max(1, min_slots);
        RamSlab slab{};
        if (!alloc_pinned_aligned_slab(static_cast<size_t>(n_slots), kv_layout_.page_bytes, slab)) {
            return false;
        }
        overflow_slabs_.push_back(slab);
        overflow_ram_bytes_ += slab.alloc_bytes;

        const int start_slot = static_cast<int>(ram_slots_.size());
        ram_slots_.reserve(ram_slots_.size() + slab.num_slots);
        ram_free_slots_.reserve(ram_free_slots_.size() + slab.num_slots);
        for (int i = 0; i < slab.num_slots; ++i) {
            ram_slots_.push_back(RamSlot{
                slab.host_ptr + static_cast<size_t>(i) * kv_layout_.page_bytes,
                slab.dev_ptr + static_cast<size_t>(i) * kv_layout_.page_bytes,
                true
            });
            ram_free_slots_.push_back(start_slot + (slab.num_slots - 1 - i));
        }
        return true;
    }

    void rebuild_permanent_ram_slots() {
        ram_slots_.clear();
        ram_free_slots_.clear();
        for (const auto& slab : ram_slabs_) {
            const int start_slot = static_cast<int>(ram_slots_.size());
            for (int i = 0; i < slab.num_slots; ++i) {
                ram_slots_.push_back(RamSlot{
                    slab.host_ptr + static_cast<size_t>(i) * kv_layout_.page_bytes,
                    slab.dev_ptr + static_cast<size_t>(i) * kv_layout_.page_bytes,
                    false
                });
                ram_free_slots_.push_back(start_slot + (slab.num_slots - 1 - i));
            }
        }
    }

    // ------------------------------------------------------------------------
    // Index Page Allocator (Prefers VRAM, falls back transparently to UVA RAM)
    // ------------------------------------------------------------------------
    bool grow_idx_vram_slab() {
        const size_t total_vram = kv_vram_alloc_bytes_ + idx_vram_alloc_bytes_;
        if (total_vram >= cfg_.vram_budget_bytes) return false;
        size_t rem = cfg_.vram_budget_bytes - total_vram;

        // When Tier 1 RAM is enabled, cap Index VRAM at 25% of VRAM budget so KV pages aren't starved
        if (cfg_.ram_budget_bytes >= IDX_PAGE_BYTES) {
            size_t idx_cap = cfg_.vram_budget_bytes / 4ULL;
            if (idx_vram_alloc_bytes_ >= idx_cap) return false;
            rem = std::min(rem, idx_cap - idx_vram_alloc_bytes_);
        }
        if (rem < IDX_PAGE_BYTES) return false;

        size_t want_slots = static_cast<size_t>(std::max(1, cfg_.num_layers));
        size_t n_slots    = std::min(want_slots, rem / IDX_PAGE_BYTES);
        if (n_slots == 0) return false;
        size_t slab_bytes = n_slots * IDX_PAGE_BYTES;

        void* ptr = nullptr;
        if (cudaMalloc(&ptr, slab_bytes) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }

        uint8_t* base = static_cast<uint8_t*>(ptr);
        idx_vram_slabs_.push_back(VramSlab{base, slab_bytes});
        idx_vram_alloc_bytes_ += slab_bytes;
        update_kv_vram_cap();

        const int start_slot = static_cast<int>(idx_vram_slots_.size());
        for (size_t i = 0; i < n_slots; ++i) {
            idx_vram_slots_.push_back(base + i * IDX_PAGE_BYTES);
            idx_vram_free_slots_.push_back(start_slot + static_cast<int>(n_slots - 1 - i));
        }
        return true;
    }

    bool grow_idx_ram_slab() {
        // When SSD is disabled, enforce ram_budget_bytes_; when SSD is enabled, index pages
        // (tiny: ~33 B/tok) are never evicted to SSD and allowed to grow in pinned UVA RAM.
        size_t want_slots = static_cast<size_t>(std::max(1, cfg_.num_layers));
        size_t n_slots    = want_slots;
        if (!ssd_enabled_) {
            const size_t total_ram = kv_ram_alloc_bytes_ + idx_ram_alloc_bytes_;
            if (total_ram >= cfg_.ram_budget_bytes) return false;
            const size_t rem = cfg_.ram_budget_bytes - total_ram;
            if (rem < IDX_PAGE_BYTES) return false;
            n_slots = std::min(want_slots, rem / IDX_PAGE_BYTES);
            if (n_slots == 0) return false;
        }

        RamSlab slab{};
        if (!alloc_pinned_aligned_slab(n_slots, IDX_PAGE_BYTES, slab)) return false;

        idx_ram_slabs_.push_back(slab);
        idx_ram_alloc_bytes_ += slab.alloc_bytes;

        const int start_slot = static_cast<int>(idx_ram_slots_.size());
        for (int i = 0; i < slab.num_slots; ++i) {
            idx_ram_slots_.push_back(RamSlot{
                slab.host_ptr + static_cast<size_t>(i) * IDX_PAGE_BYTES,
                slab.dev_ptr + static_cast<size_t>(i) * IDX_PAGE_BYTES,
                false
            });
            idx_ram_free_slots_.push_back(start_slot + (slab.num_slots - 1 - i));
        }
        return true;
    }

    bool allocate_idx_page(int layer, int ip) {
        IdxPageMeta& im = idx_meta_[idx_key(layer, ip)];
        if (im.tier != KvTier::UNALLOC) return true;

        // 1. Prefer Tier 0 VRAM
        if (idx_vram_free_slots_.empty()) {
            grow_idx_vram_slab();
        }
        if (!idx_vram_free_slots_.empty()) {
            int slot = idx_vram_free_slots_.back();
            idx_vram_free_slots_.pop_back();
            im.tier    = KvTier::VRAM;
            im.slot_id = slot;
            set_idx_ptr(layer, ip, idx_vram_slots_[slot]);
            return true;
        }

        // 2. Fall back transparently to Tier 1 Pinned UVA RAM
        if (idx_ram_free_slots_.empty()) {
            grow_idx_ram_slab();
        }
        if (!idx_ram_free_slots_.empty()) {
            int slot = idx_ram_free_slots_.back();
            idx_ram_free_slots_.pop_back();
            im.tier    = KvTier::RAM_UVA;
            im.slot_id = slot;
            set_idx_ptr(layer, ip, idx_ram_slots_[slot].dev_ptr);
            return true;
        }

        return false;
    }

    // ------------------------------------------------------------------------
    // Eviction & Promotion Logic
    // ------------------------------------------------------------------------
    int alloc_ssd_slot() {
        if (!ssd_enabled_) return -1;
        if (!ssd_free_slots_.empty()) {
            int s = ssd_free_slots_.back();
            ssd_free_slots_.pop_back();
            return s;
        }
        if (ssd_next_slot_ < ssd_cap_pages_) {
            return ssd_next_slot_++;
        }
        // Reclaim an SSD slot currently cached by a page resident in RAM or VRAM
        for (int k = ram_lru_.tail; k >= 0; k = kv_meta_[k].lru_prev) {
            if (kv_meta_[k].ssd_slot >= 0) {
                int s = kv_meta_[k].ssd_slot;
                kv_meta_[k].ssd_slot  = -1;
                kv_meta_[k].ssd_clean = 0;
                return s;
            }
        }
        for (int k = vram_lru_.tail; k >= 0; k = kv_meta_[k].lru_prev) {
            if (kv_meta_[k].ssd_slot >= 0) {
                int s = kv_meta_[k].ssd_slot;
                kv_meta_[k].ssd_slot  = -1;
                kv_meta_[k].ssd_clean = 0;
                return s;
            }
        }
        return -1;
    }

    // Evicts one LRU page from Tier 1 RAM -> Tier 2 NVMe SSD, returning its freed RAM slot_id (or -1)
    int evict_ram_page_to_ssd(uint32_t pgen, bool allow_fallback, int exclude_key, cudaStream_t stream, bool& synced) {
        if (!ssd_enabled_ || ram_lru_.count == 0) return -1;

        int victim = -1;
        // Pass 1: oldest unprotected page in RAM
        for (int k = ram_lru_.tail; k >= 0; k = kv_meta_[k].lru_prev) {
            if (k == exclude_key) continue;
            if (kv_protect_gen_[k] != pgen) {
                victim = k;
                break;
            }
        }
        // Pass 2 (only during large ensure_capacity): oldest non-excluded page
        if (victim < 0 && allow_fallback) {
            for (int k = ram_lru_.tail; k >= 0; k = kv_meta_[k].lru_prev) {
                if (k == exclude_key) continue;
                victim = k;
                break;
            }
        }
        if (victim < 0) return -1;

        KvPageMeta& vm   = kv_meta_[victim];
        const int rslot  = vm.slot_id;
        uint8_t* h_ptr   = ram_slots_[rslot].host_ptr;

        // Always sync stream before reading or repurposing a GPU-visible RAM slot
        ensure_stream_synced(stream, synced);

        if (!vm.ssd_clean || vm.ssd_slot < 0) {
            int sslot = (vm.ssd_slot >= 0) ? vm.ssd_slot : alloc_ssd_slot();
            if (sslot < 0) return -1;

            if (!ssd_write_page(sslot, h_ptr)) {
                if (vm.ssd_slot < 0) ssd_free_slots_.push_back(sslot);
                return -1;
            }
            vm.ssd_slot  = sslot;
            vm.ssd_clean = 1;
            stats_.ssd_writes++;

            size_t end_bytes = static_cast<size_t>(sslot + 1) * kv_layout_.page_bytes;
            if (end_bytes > stats_.ssd_file_bytes) {
                stats_.ssd_file_bytes = end_bytes;
            }
        }
        // Clean page already on SSD -> 0 disk writes!

        ram_lru_.remove(victim, kv_meta_);
        vm.tier    = KvTier::NVME_SSD;
        vm.slot_id = -1;

        stats_.ram_pages_total--;
        stats_.ssd_pages_total++;
        stats_.ram_evictions++;
        layer_ssd_count_[vm.layer]++;

        set_kv_ptr(vm.layer, vm.pid, nullptr);
        return rslot;
    }

    int acquire_ram_slot(uint32_t pgen, bool allow_fallback, int exclude_key, cudaStream_t stream, bool& synced) {
        if (!ram_free_slots_.empty()) {
            int s = ram_free_slots_.back();
            ram_free_slots_.pop_back();
            return s;
        }
        if (grow_kv_ram_slab() && !ram_free_slots_.empty()) {
            int s = ram_free_slots_.back();
            ram_free_slots_.pop_back();
            return s;
        }
        return evict_ram_page_to_ssd(pgen, allow_fallback, exclude_key, stream, synced);
    }

    int acquire_ram_slot_for_fault(uint32_t pgen, int remaining_needed, cudaStream_t stream, bool& synced) {
        if (!ram_free_slots_.empty()) {
            int s = ram_free_slots_.back();
            ram_free_slots_.pop_back();
            return s;
        }
        if (grow_kv_ram_slab() && !ram_free_slots_.empty()) {
            int s = ram_free_slots_.back();
            ram_free_slots_.pop_back();
            return s;
        }
        int evicted = evict_ram_page_to_ssd(pgen, /*allow_fallback=*/false, -1, stream, synced);
        if (evicted >= 0) return evicted;

        // Tier 1 RAM pool is smaller than needed_set -> allocate temporary overflow UVA slab
        if (allocate_overflow_ram_slab(remaining_needed) && !ram_free_slots_.empty()) {
            int s = ram_free_slots_.back();
            ram_free_slots_.pop_back();
            return s;
        }
        return -1;
    }

    // Evicts oldest unpinned page from Tier 0 VRAM -> Tier 1 Pinned UVA RAM, returning freed vram slot_id (or -1)
    template <typename PinPred>
    int evict_vram_page_to_ram(PinPred&& is_pinned, uint32_t pgen, int exclude_key, cudaStream_t stream, bool& synced) {
        if (vram_lru_.count == 0) return -1;

        int victim = -1;
        for (int k = vram_lru_.tail; k >= 0; k = kv_meta_[k].lru_prev) {
            if (k == exclude_key) continue;
            if (!is_pinned(kv_meta_[k].pid)) {
                victim = k;
                break;
            }
        }
        if (victim < 0) return -1;

        int rslot = acquire_ram_slot(pgen, /*allow_fallback=*/true, victim, stream, synced);
        if (rslot < 0) return -1;

        KvPageMeta& vm  = kv_meta_[victim];
        const int vslot = vm.slot_id;
        uint8_t* v_ptr  = vram_slots_[vslot];
        uint8_t* rh_ptr = ram_slots_[rslot].host_ptr;
        uint8_t* rd_ptr = ram_slots_[rslot].dev_ptr;

        // Async D2H on stream -> strictly ordered after any prior writes to v_ptr
        cudaMemcpyAsync(rh_ptr, v_ptr, kv_layout_.page_bytes, cudaMemcpyDeviceToHost, stream);
        synced = false;

        vram_lru_.remove(victim, kv_meta_);
        vm.tier    = KvTier::RAM_UVA;
        vm.slot_id = rslot;
        ram_lru_.push_front(victim, kv_meta_);

        stats_.vram_pages_total--;
        stats_.ram_pages_total++;
        stats_.vram_evictions++;

        set_kv_ptr(vm.layer, vm.pid, rd_ptr);
        return vslot;
    }

    template <typename PinPred>
    int acquire_vram_slot(PinPred&& is_pinned, uint32_t pgen, int exclude_key, cudaStream_t stream, bool& synced) {
        if (!vram_free_slots_.empty()) {
            int s = vram_free_slots_.back();
            vram_free_slots_.pop_back();
            return s;
        }
        if (grow_kv_vram_slab() && !vram_free_slots_.empty()) {
            int s = vram_free_slots_.back();
            vram_free_slots_.pop_back();
            return s;
        }
        return evict_vram_page_to_ram(is_pinned, pgen, exclude_key, stream, synced);
    }

    bool promote_ssd_page_to_ram(int key, uint32_t pgen, bool allow_fallback, cudaStream_t stream, bool& synced) {
        KvPageMeta& m = kv_meta_[key];
        if (m.tier != KvTier::NVME_SSD) return true;

        int rslot = acquire_ram_slot(pgen, allow_fallback, key, stream, synced);
        if (rslot < 0) return false;

        ensure_stream_synced(stream, synced);
        SsdIoReq req{m.ssd_slot, ram_slots_[rslot].host_ptr};
        std::vector<SsdIoReq> batch(1, req);
        if (!ssd_read_batch(batch)) {
            ram_free_slots_.push_back(rslot);
            return false;
        }

        m.tier    = KvTier::RAM_UVA;
        m.slot_id = rslot;
        ram_lru_.push_front(key, kv_meta_);

        stats_.ssd_pages_total--;
        stats_.ram_pages_total++;
        layer_ssd_count_[m.layer]--;
        stats_.ssd_reads++;

        set_kv_ptr(m.layer, m.pid, ram_slots_[rslot].dev_ptr);
        return true;
    }

    template <typename PinPred>
    bool promote_page_to_vram(int key, PinPred&& is_pinned, uint32_t pgen, cudaStream_t stream, bool& synced) {
        KvPageMeta& m = kv_meta_[key];
        if (m.tier == KvTier::VRAM) {
            vram_lru_.touch(key, kv_meta_);
            return true;
        }
        if (vram_cap_pages_ <= 0) return false;

        int vslot = acquire_vram_slot(is_pinned, pgen, key, stream, synced);
        if (vslot < 0) return false;

        uint8_t* v_ptr = vram_slots_[vslot];

        if (m.tier == KvTier::RAM_UVA) {
            int old_rslot  = m.slot_id;
            uint8_t* rh_ptr = ram_slots_[old_rslot].host_ptr;
            cudaMemcpyAsync(v_ptr, rh_ptr, kv_layout_.page_bytes, cudaMemcpyHostToDevice, stream);
            synced = false;

            ram_lru_.remove(key, kv_meta_);
            ram_free_slots_.push_back(old_rslot);
            stats_.ram_pages_total--;
        } else if (m.tier == KvTier::NVME_SSD) {
            if (!ssd_bounce_ptr_) {
                vram_free_slots_.push_back(vslot);
                return false;
            }
            ensure_stream_synced(stream, synced);
            SsdIoReq req{m.ssd_slot, ssd_bounce_ptr_};
            std::vector<SsdIoReq> batch(1, req);
            if (!ssd_read_batch(batch)) {
                vram_free_slots_.push_back(vslot);
                return false;
            }
            cudaMemcpyAsync(v_ptr, ssd_bounce_ptr_, kv_layout_.page_bytes, cudaMemcpyHostToDevice, stream);
            // Wait for bounce copy before bounce buffer can be reused
            cudaStreamSynchronize(stream);
            synced = true;

            stats_.ssd_pages_total--;
            layer_ssd_count_[m.layer]--;
            stats_.ssd_reads++;
        } else {
            vram_free_slots_.push_back(vslot);
            return false;
        }

        m.tier    = KvTier::VRAM;
        m.slot_id = vslot;
        vram_lru_.push_front(key, kv_meta_);
        stats_.vram_pages_total++;

        set_kv_ptr(m.layer, m.pid, v_ptr);
        return true;
    }

    template <typename PinPred>
    bool allocate_new_kv_page(int key, PinPred&& is_pinned, uint32_t pgen, cudaStream_t stream, bool& synced) {
        KvPageMeta& m = kv_meta_[key];

        // 1. Try Tier 0 VRAM first
        if (vram_cap_pages_ > 0) {
            int vslot = acquire_vram_slot(is_pinned, pgen, key, stream, synced);
            if (vslot >= 0) {
                m.tier      = KvTier::VRAM;
                m.slot_id   = vslot;
                m.ssd_clean = 0;
                m.ssd_slot  = -1;
                vram_lru_.push_front(key, kv_meta_);
                stats_.vram_pages_total++;
                set_kv_ptr(m.layer, m.pid, vram_slots_[vslot]);
                return true;
            }
        }

        // 2. Fall back to Tier 1 Pinned UVA RAM (when VRAM is disabled or all VRAM slots are pinned)
        int rslot = acquire_ram_slot(pgen, /*allow_fallback=*/true, key, stream, synced);
        if (rslot >= 0) {
            m.tier      = KvTier::RAM_UVA;
            m.slot_id   = rslot;
            m.ssd_clean = 0;
            m.ssd_slot  = -1;
            ram_lru_.push_front(key, kv_meta_);
            stats_.ram_pages_total++;
            set_kv_ptr(m.layer, m.pid, ram_slots_[rslot].dev_ptr);
            return true;
        }

        return false;
    }

    // ------------------------------------------------------------------------
    // Tier 2 NVMe Direct I/O Backend (Win32 Overlapped + POSIX O_DIRECT)
    // ------------------------------------------------------------------------
    static bool ensure_dir_exists(const std::string& path) {
        if (path.empty()) return false;
#ifdef _WIN32
        std::string cur;
        cur.reserve(path.size());
        for (size_t i = 0; i < path.size(); ++i) {
            char c = path[i];
            cur.push_back(c);
            if (c == '\\' || c == '/') {
                if (cur.size() <= 3 && cur.size() >= 2 && cur[1] == ':') continue;
                CreateDirectoryA(cur.c_str(), nullptr);
            }
        }
        CreateDirectoryA(path.c_str(), nullptr);
        DWORD attrs = GetFileAttributesA(path.c_str());
        return (attrs != INVALID_FILE_ATTRIBUTES) && ((attrs & FILE_ATTRIBUTE_DIRECTORY) != 0);
#else
        std::string cur;
        cur.reserve(path.size());
        for (size_t i = 0; i < path.size(); ++i) {
            char c = path[i];
            cur.push_back(c);
            if (c == '/' && cur.size() > 1) {
                mkdir(cur.c_str(), 0755);
            }
        }
        mkdir(path.c_str(), 0755);
        struct stat st{};
        return (stat(path.c_str(), &st) == 0) && S_ISDIR(st.st_mode);
#endif
    }

    bool init_ssd_file() {
        if (!ensure_dir_exists(cfg_.ssd_dir)) return false;

        size_t free_disk = query_free_disk_bytes(cfg_.ssd_dir);
        if (free_disk <= cfg_.ssd_min_free_bytes) {
            ssd_cap_pages_ = 0;
            ssd_enabled_   = false;
            return false;
        }
        size_t usable = std::min(cfg_.ssd_budget_bytes, free_disk - cfg_.ssd_min_free_bytes);
        ssd_cap_pages_ = static_cast<int>(usable / kv_layout_.page_bytes);
        if (ssd_cap_pages_ <= 0) {
            ssd_enabled_ = false;
            return false;
        }

        static std::atomic<uint64_t> s_swap_seq{1};
        uint64_t seq = s_swap_seq.fetch_add(1, std::memory_order_relaxed);

#ifdef _WIN32
        DWORD pid = GetCurrentProcessId();
        char fname[128];
        std::snprintf(fname, sizeof(fname), "kv_swap_%lu_%llu.bin",
                      static_cast<unsigned long>(pid),
                      static_cast<unsigned long long>(seq));
        std::string full = cfg_.ssd_dir;
        if (!full.empty() && full.back() != '\\' && full.back() != '/') full.push_back('\\');
        full += fname;

        DWORD flags = FILE_FLAG_OVERLAPPED | FILE_FLAG_NO_BUFFERING
                    | FILE_FLAG_RANDOM_ACCESS | FILE_FLAG_DELETE_ON_CLOSE;
        ssd_handle_ = CreateFileA(
            full.c_str(),
            GENERIC_READ | GENERIC_WRITE,
            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
            nullptr,
            CREATE_ALWAYS,
            flags,
            nullptr);
        if (ssd_handle_ == INVALID_HANDLE_VALUE) {
            // Fallback without NO_BUFFERING if underlying filesystem does not support unbuffered I/O
            DWORD fb_flags = FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS | FILE_FLAG_DELETE_ON_CLOSE;
            ssd_handle_ = CreateFileA(
                full.c_str(),
                GENERIC_READ | GENERIC_WRITE,
                FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                nullptr,
                CREATE_ALWAYS,
                fb_flags,
                nullptr);
            if (ssd_handle_ == INVALID_HANDLE_VALUE) {
                ssd_cap_pages_ = 0;
                return false;
            }
        }

        ssd_events_.resize(kMaxIoBatch, nullptr);
        for (size_t i = 0; i < kMaxIoBatch; ++i) {
            ssd_events_[i] = CreateEventA(nullptr, TRUE, FALSE, nullptr);
            if (!ssd_events_[i]) {
                close_ssd_file();
                ssd_cap_pages_ = 0;
                return false;
            }
        }
#else
        pid_t pid = getpid();
        char fname[128];
        std::snprintf(fname, sizeof(fname), "kv_swap_%ld_%llu.bin",
                      static_cast<long>(pid),
                      static_cast<unsigned long long>(seq));
        std::string full = cfg_.ssd_dir;
        if (!full.empty() && full.back() != '/') full.push_back('/');
        full += fname;

        int oflags = O_RDWR | O_CREAT | O_EXCL;
#ifdef O_DIRECT
        oflags |= O_DIRECT;
#endif
        ssd_fd_ = open(full.c_str(), oflags, 0600);
        if (ssd_fd_ < 0) {
            ssd_fd_ = open(full.c_str(), O_RDWR | O_CREAT | O_EXCL, 0600);
            if (ssd_fd_ < 0) {
                ssd_cap_pages_ = 0;
                return false;
            }
        }
        // Unlink immediately -> auto-removed on close or process crash
        unlink(full.c_str());
#endif
        ssd_enabled_ = true;
        return true;
    }

    void close_ssd_file() {
#ifdef _WIN32
        for (HANDLE ev : ssd_events_) {
            if (ev) CloseHandle(ev);
        }
        ssd_events_.clear();
        if (ssd_handle_ != INVALID_HANDLE_VALUE) {
            CloseHandle(ssd_handle_);
            ssd_handle_ = INVALID_HANDLE_VALUE;
        }
#else
        if (ssd_fd_ >= 0) {
            close(ssd_fd_);
            ssd_fd_ = -1;
        }
#endif
        ssd_enabled_ = false;
    }

    void truncate_ssd_file() {
        if (!ssd_enabled_) return;
#ifdef _WIN32
        if (ssd_handle_ != INVALID_HANDLE_VALUE) {
            LARGE_INTEGER zero{};
            if (SetFilePointerEx(ssd_handle_, zero, nullptr, FILE_BEGIN)) {
                SetEndOfFile(ssd_handle_);
            }
        }
#else
        if (ssd_fd_ >= 0) {
            if (ftruncate(ssd_fd_, 0) != 0) {
                // ignore
            }
        }
#endif
        stats_.ssd_file_bytes = 0;
    }

    bool ssd_write_page(int ssd_slot, const uint8_t* host_ptr) {
        if (!ssd_enabled_ || ssd_slot < 0 || !host_ptr) return false;
        const uint64_t offset = static_cast<uint64_t>(ssd_slot) * static_cast<uint64_t>(kv_layout_.page_bytes);
        const size_t nbytes   = kv_layout_.page_bytes;

#ifdef _WIN32
        OVERLAPPED ov{};
        ov.Offset     = static_cast<DWORD>(offset & 0xFFFFFFFFULL);
        ov.OffsetHigh = static_cast<DWORD>(offset >> 32);
        ov.hEvent     = ssd_events_[0];
        ResetEvent(ov.hEvent);

        DWORD written = 0;
        BOOL ok = WriteFile(ssd_handle_, host_ptr, static_cast<DWORD>(nbytes), &written, &ov);
        if (!ok) {
            if (GetLastError() != ERROR_IO_PENDING) return false;
            if (!GetOverlappedResult(ssd_handle_, &ov, &written, TRUE)) return false;
        }
        return written == static_cast<DWORD>(nbytes);
#else
        size_t done = 0;
        while (done < nbytes) {
            ssize_t w = pwrite(ssd_fd_, host_ptr + done, nbytes - done, static_cast<off_t>(offset + done));
            if (w < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (w == 0) return false;
            done += static_cast<size_t>(w);
        }
        return true;
#endif
    }

    bool ssd_read_batch(const std::vector<SsdIoReq>& reqs) {
        if (!ssd_enabled_ || reqs.empty()) return true;
        const size_t nbytes = kv_layout_.page_bytes;

#ifdef _WIN32
        const size_t total = reqs.size();
        OVERLAPPED ovs[kMaxIoBatch];
        DWORD      xfer[kMaxIoBatch];
        bool       pending[kMaxIoBatch];

        for (size_t base = 0; base < total; base += kMaxIoBatch) {
            const size_t cnt = std::min(kMaxIoBatch, total - base);
            bool submit_ok = true;

            // Submit all overlapped reads in parallel to the NVMe queue
            for (size_t i = 0; i < cnt; ++i) {
                const SsdIoReq& r = reqs[base + i];
                uint64_t offset   = static_cast<uint64_t>(r.ssd_slot) * static_cast<uint64_t>(nbytes);
                std::memset(&ovs[i], 0, sizeof(OVERLAPPED));
                ovs[i].Offset     = static_cast<DWORD>(offset & 0xFFFFFFFFULL);
                ovs[i].OffsetHigh = static_cast<DWORD>(offset >> 32);
                ovs[i].hEvent     = ssd_events_[i];
                ResetEvent(ovs[i].hEvent);
                xfer[i]    = 0;
                pending[i] = false;

                BOOL ok = ReadFile(ssd_handle_, r.host_ptr, static_cast<DWORD>(nbytes), &xfer[i], &ovs[i]);
                if (!ok) {
                    if (GetLastError() == ERROR_IO_PENDING) {
                        pending[i] = true;
                    } else {
                        submit_ok = false;
                    }
                } else {
                    if (xfer[i] != static_cast<DWORD>(nbytes)) submit_ok = false;
                }
            }

            // Wait for every pending read in the batch to complete
            bool wait_ok = true;
            for (size_t i = 0; i < cnt; ++i) {
                if (pending[i]) {
                    if (!GetOverlappedResult(ssd_handle_, &ovs[i], &xfer[i], TRUE) ||
                        xfer[i] != static_cast<DWORD>(nbytes)) {
                        wait_ok = false;
                    }
                }
            }
            if (!submit_ok || !wait_ok) return false;
        }
        return true;
#else
        auto read_one = [&](const SsdIoReq& r) -> bool {
            uint64_t offset = static_cast<uint64_t>(r.ssd_slot) * static_cast<uint64_t>(nbytes);
            size_t done = 0;
            while (done < nbytes) {
                ssize_t n = pread(ssd_fd_, r.host_ptr + done, nbytes - done, static_cast<off_t>(offset + done));
                if (n < 0) {
                    if (errno == EINTR) continue;
                    return false;
                }
                if (n == 0) return false;
                done += static_cast<size_t>(n);
            }
            return true;
        };

        if (reqs.size() <= 4) {
            for (const auto& r : reqs) {
                if (!read_one(r)) return false;
            }
            return true;
        }

        const size_t n_threads = std::min<size_t>(8, reqs.size());
        std::atomic<size_t> next_idx{0};
        std::atomic<bool>   all_ok{true};
        std::vector<std::thread> workers;
        workers.reserve(n_threads);
        for (size_t t = 0; t < n_threads; ++t) {
            workers.emplace_back([&]() {
                while (true) {
                    size_t i = next_idx.fetch_add(1, std::memory_order_relaxed);
                    if (i >= reqs.size()) break;
                    if (!read_one(reqs[i])) {
                        all_ok.store(false, std::memory_order_relaxed);
                    }
                }
            });
        }
        for (auto& w : workers) w.join();
        return all_ok.load(std::memory_order_relaxed);
#endif
    }

    // ------------------------------------------------------------------------
    // Member State
    // ------------------------------------------------------------------------
    static constexpr size_t kMaxIoBatch = 64;

    bool            initialized_    = false;
    ElasticKvConfig cfg_{};
    KvPageLayout    kv_layout_{};
    ElasticKvStats  stats_{};

    int max_kv_pages_             = 0;
    int max_idx_pages_            = 0;
    int highest_touched_kv_page_  = 0;
    int highest_touched_idx_page_ = 0;
    int vram_cap_pages_           = 0;
    int ram_cap_pages_  = 0;
    int ssd_cap_pages_  = 0;
    bool ssd_enabled_   = false;

    // Fixed device page pointer tables
    uint8_t**               d_kv_ptr_pool_  = nullptr;
    uint8_t**               d_idx_ptr_pool_ = nullptr;
    std::vector<uint8_t**>  d_kv_page_ptrs_;
    std::vector<uint8_t**>  d_idx_page_ptrs_;

    // Host mirrors + dirty ranges
    std::vector<std::vector<uint8_t*>> h_kv_ptrs_;
    std::vector<std::vector<uint8_t*>> h_idx_ptrs_;
    std::vector<int>                   kv_dirty_min_;
    std::vector<int>                   kv_dirty_max_;
    std::vector<int>                   idx_dirty_min_;
    std::vector<int>                   idx_dirty_max_;

    // Logical metadata & LRU
    std::vector<KvPageMeta>  kv_meta_;
    std::vector<uint32_t>    kv_protect_gen_;
    uint32_t                 protect_gen_ = 1;
    std::vector<IdxPageMeta> idx_meta_;
    std::vector<int>         layer_ssd_count_;

    LruList vram_lru_;
    LruList ram_lru_;

    // Slabs & slot pools
    std::vector<VramSlab> vram_slabs_;
    std::vector<uint8_t*> vram_slots_;
    std::vector<int>      vram_free_slots_;

    std::vector<RamSlab>  ram_slabs_;
    std::vector<RamSlab>  overflow_slabs_;
    std::vector<RamSlot>  ram_slots_;
    std::vector<int>      ram_free_slots_;

    std::vector<VramSlab> idx_vram_slabs_;
    std::vector<uint8_t*> idx_vram_slots_;
    std::vector<int>      idx_vram_free_slots_;

    std::vector<RamSlab>  idx_ram_slabs_;
    std::vector<RamSlot>  idx_ram_slots_;
    std::vector<int>      idx_ram_free_slots_;

    size_t kv_vram_alloc_bytes_  = 0;
    size_t kv_ram_alloc_bytes_   = 0;
    size_t idx_vram_alloc_bytes_ = 0;
    size_t idx_ram_alloc_bytes_  = 0;
    size_t overflow_ram_bytes_   = 0;

    // SSD state
    std::vector<int> ssd_free_slots_;
    int              ssd_next_slot_ = 0;
    void*            ssd_bounce_raw_ = nullptr;
    uint8_t*         ssd_bounce_ptr_ = nullptr;

    // Scratch buffers for fault_in_ssd_pages
    std::vector<int> needed_pids_;
    std::vector<int> missing_pids_;

#ifdef _WIN32
    HANDLE              ssd_handle_ = INVALID_HANDLE_VALUE;
    std::vector<HANDLE> ssd_events_;
#else
    int ssd_fd_ = -1;
#endif
};

} // namespace q4iq
