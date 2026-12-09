// Standalone GPU unit test for q4iq::ElasticKvManager (3-tier VRAM -> UVA RAM -> NVMe SSD)

#include "elastic_kv.cuh"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace q4iq;

#define CHECK_CUDA(call)                                                                          \
    do {                                                                                          \
        cudaError_t _e = (call);                                                                  \
        if (_e != cudaSuccess) {                                                                  \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,                    \
                         cudaGetErrorString(_e));                                                 \
            std::exit(1);                                                                         \
        }                                                                                         \
    } while (0)

#define REQUIRE(cond, msg)                                                                        \
    do {                                                                                          \
        if (!(cond)) {                                                                            \
            std::fprintf(stderr, "FAIL %s:%d: %s (%s)\n", __FILE__, __LINE__, msg, #cond);        \
            std::exit(1);                                                                         \
        }                                                                                         \
    } while (0)

// Deterministic byte pattern unique to (layer, pid, byte_idx, salt)
__host__ __device__ __forceinline__ uint8_t expected_byte(int layer, int pid, uint32_t byte_idx, uint32_t salt) {
    uint32_t x = static_cast<uint32_t>(layer) * 0x9E3779B1u
               ^ static_cast<uint32_t>(pid)   * 0x85EBCA77u
               ^ byte_idx                     * 0xC2B2AE3Du
               ^ salt                         * 0x27D4EB2Fu;
    x ^= x >> 16;
    x *= 0x7FEB352Du;
    x ^= x >> 15;
    return static_cast<uint8_t>(x & 0xFFu);
}

// Writes deterministic byte pattern across every byte of pages [start_pid .. end_pid - 1]
__global__ void k_write_kv_pages(
    uint8_t** page_ptrs,
    int layer,
    int start_pid,
    int end_pid,
    size_t page_bytes,
    uint32_t salt)
{
    int pid = start_pid + static_cast<int>(blockIdx.x);
    if (pid >= end_pid) return;
    uint8_t* ptr = page_ptrs[pid];
    if (!ptr) return;

    // Use 4-byte vectorized writes (page_bytes is always a multiple of 4096)
    size_t n_u32 = page_bytes >> 2;
    uint32_t* ptr32 = reinterpret_cast<uint32_t*>(ptr);
    for (size_t i = threadIdx.x; i < n_u32; i += blockDim.x) {
        uint32_t b0 = static_cast<uint32_t>(expected_byte(layer, pid, static_cast<uint32_t>(i * 4 + 0), salt));
        uint32_t b1 = static_cast<uint32_t>(expected_byte(layer, pid, static_cast<uint32_t>(i * 4 + 1), salt));
        uint32_t b2 = static_cast<uint32_t>(expected_byte(layer, pid, static_cast<uint32_t>(i * 4 + 2), salt));
        uint32_t b3 = static_cast<uint32_t>(expected_byte(layer, pid, static_cast<uint32_t>(i * 4 + 3), salt));
        ptr32[i] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }
}

// Verifies every single byte of pages [start_pid .. end_pid - 1]
__global__ void k_verify_kv_pages(
    uint8_t** page_ptrs,
    int layer,
    int start_pid,
    int end_pid,
    size_t page_bytes,
    uint32_t salt,
    unsigned long long* d_errors)
{
    int pid = start_pid + static_cast<int>(blockIdx.x);
    if (pid >= end_pid) return;
    const uint8_t* ptr = page_ptrs[pid];
    if (!ptr) {
        if (threadIdx.x == 0) atomicAdd(d_errors, 1ULL);
        return;
    }

    size_t n_u32 = page_bytes >> 2;
    const uint32_t* ptr32 = reinterpret_cast<const uint32_t*>(ptr);
    unsigned long long local_err = 0;
    for (size_t i = threadIdx.x; i < n_u32; i += blockDim.x) {
        uint32_t b0 = static_cast<uint32_t>(expected_byte(layer, pid, static_cast<uint32_t>(i * 4 + 0), salt));
        uint32_t b1 = static_cast<uint32_t>(expected_byte(layer, pid, static_cast<uint32_t>(i * 4 + 1), salt));
        uint32_t b2 = static_cast<uint32_t>(expected_byte(layer, pid, static_cast<uint32_t>(i * 4 + 2), salt));
        uint32_t b3 = static_cast<uint32_t>(expected_byte(layer, pid, static_cast<uint32_t>(i * 4 + 3), salt));
        uint32_t exp = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        if (ptr32[i] != exp) {
            local_err++;
        }
    }
    if (local_err > 0) atomicAdd(d_errors, local_err);
}

// Verifies every single byte of a specific list of page IDs
__global__ void k_verify_selected_kv_pages(
    uint8_t** page_ptrs,
    const int* d_pids,
    int n_pids,
    int layer,
    size_t page_bytes,
    uint32_t salt,
    unsigned long long* d_errors)
{
    int idx = static_cast<int>(blockIdx.x);
    if (idx >= n_pids) return;
    int pid = d_pids[idx];
    const uint8_t* ptr = page_ptrs[pid];
    if (!ptr) {
        if (threadIdx.x == 0) atomicAdd(d_errors, 1ULL);
        return;
    }

    size_t n_u32 = page_bytes >> 2;
    const uint32_t* ptr32 = reinterpret_cast<const uint32_t*>(ptr);
    unsigned long long local_err = 0;
    for (size_t i = threadIdx.x; i < n_u32; i += blockDim.x) {
        uint32_t b0 = static_cast<uint32_t>(expected_byte(layer, pid, static_cast<uint32_t>(i * 4 + 0), salt));
        uint32_t b1 = static_cast<uint32_t>(expected_byte(layer, pid, static_cast<uint32_t>(i * 4 + 1), salt));
        uint32_t b2 = static_cast<uint32_t>(expected_byte(layer, pid, static_cast<uint32_t>(i * 4 + 2), salt));
        uint32_t b3 = static_cast<uint32_t>(expected_byte(layer, pid, static_cast<uint32_t>(i * 4 + 3), salt));
        uint32_t exp = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        if (ptr32[i] != exp) {
            local_err++;
        }
    }
    if (local_err > 0) atomicAdd(d_errors, local_err);
}

// Writes & verifies Index pages (132 KiB each)
__global__ void k_write_idx_pages(uint8_t** idx_ptrs, int layer, int n_pages) {
    int ip = static_cast<int>(blockIdx.x);
    if (ip >= n_pages) return;
    uint8_t* ptr = idx_ptrs[ip];
    if (!ptr) return;
    size_t n_u32 = IDX_PAGE_BYTES >> 2;
    uint32_t* ptr32 = reinterpret_cast<uint32_t*>(ptr);
    for (size_t i = threadIdx.x; i < n_u32; i += blockDim.x) {
        ptr32[i] = static_cast<uint32_t>((layer + 1) * 1000003u + ip * 9176u + i);
    }
}

__global__ void k_verify_idx_pages(uint8_t** idx_ptrs, int layer, int n_pages, unsigned long long* d_errors) {
    int ip = static_cast<int>(blockIdx.x);
    if (ip >= n_pages) return;
    const uint8_t* ptr = idx_ptrs[ip];
    if (!ptr) {
        if (threadIdx.x == 0) atomicAdd(d_errors, 1ULL);
        return;
    }
    size_t n_u32 = IDX_PAGE_BYTES >> 2;
    const uint32_t* ptr32 = reinterpret_cast<const uint32_t*>(ptr);
    unsigned long long local_err = 0;
    for (size_t i = threadIdx.x; i < n_u32; i += blockDim.x) {
        uint32_t exp = static_cast<uint32_t>((layer + 1) * 1000003u + ip * 9176u + i);
        if (ptr32[i] != exp) local_err++;
    }
    if (local_err > 0) atomicAdd(d_errors, local_err);
}

// Device-side layout verification kernel
__global__ void k_check_device_layouts(int* d_ok) {
    KvPageLayout l0 = get_kv_page_layout(0);
    KvPageLayout l1 = get_kv_page_layout(1);
    KvPageLayout l2 = get_kv_page_layout(2);
    int ok = 1;
    if (l0.k_off != 0 || l0.v_off != 65536 || l0.ks_off != 0 || l0.vs_off != 0 || l0.page_bytes != 131072) ok = 0;
    if (l1.k_off != 0 || l1.v_off != 32768 || l1.ks_off != 65536 || l1.vs_off != 67584 || l1.page_bytes != 73728) ok = 0;
    if (l2.k_off != 0 || l2.v_off != 16384 || l2.ks_off != 32768 || l2.vs_off != 34816 || l2.page_bytes != 36864) ok = 0;
    *d_ok = ok;
}

static void test_layouts_and_os_helpers(cudaStream_t stream) {
    std::printf("[Test 1] Layouts & OS helpers...\n");
    KvPageLayout l0 = get_kv_page_layout(0);
    KvPageLayout l1 = get_kv_page_layout(1);
    KvPageLayout l2 = get_kv_page_layout(2);
    REQUIRE(l0.page_bytes == 131072 && (l0.page_bytes % KV_DISK_ALIGN) == 0, "BF16 layout");
    REQUIRE(l1.page_bytes == 73728  && (l1.page_bytes % KV_DISK_ALIGN) == 0, "INT8 layout");
    REQUIRE(l2.page_bytes == 36864  && (l2.page_bytes % KV_DISK_ALIGN) == 0, "INT4 layout");
    REQUIRE(IDX_PAGE_BYTES == 135168 && (IDX_PAGE_BYTES % KV_DISK_ALIGN) == 0, "IDX layout");

    int* d_ok = nullptr;
    CHECK_CUDA(cudaMalloc(&d_ok, sizeof(int)));
    k_check_device_layouts<<<1, 1, 0, stream>>>(d_ok);
    int h_ok = 0;
    CHECK_CUDA(cudaMemcpyAsync(&h_ok, d_ok, sizeof(int), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    CHECK_CUDA(cudaFree(d_ok));
    REQUIRE(h_ok == 1, "Device-side get_kv_page_layout matches host");

    size_t free_ram  = ElasticKvManager::query_free_ram_bytes();
    size_t free_disk = ElasticKvManager::query_free_disk_bytes("C:\\tmp_qwen4_fast");
    std::printf("  Free RAM: %.2f GiB | Free Disk (C:\\tmp_qwen4_fast): %.2f GiB\n",
                static_cast<double>(free_ram) / (1024.0 * 1024.0 * 1024.0),
                static_cast<double>(free_disk) / (1024.0 * 1024.0 * 1024.0));
    REQUIRE(free_ram > 0, "query_free_ram_bytes > 0");
    REQUIRE(free_disk > 0, "query_free_disk_bytes > 0");
    std::printf("  PASS\n");
}

static void test_lazy_growth_all_modes(cudaStream_t stream, unsigned long long* d_errors) {
    std::printf("[Test 2] Lazy growth 0 -> 4K -> 32K across BF16/INT8/INT4...\n");
    const char* mode_names[3] = {"BF16", "INT8", "INT4"};

    for (int mode = 0; mode < 3; ++mode) {
        ElasticKvConfig cfg{};
        cfg.kv_mode           = mode;
        cfg.num_layers        = NUM_QSA_LAYERS;
        cfg.max_virtual_seq   = 131072;
        cfg.vram_budget_bytes = 1024ULL << 20; // 1 GiB
        cfg.ram_budget_bytes  = 1024ULL << 20; // 1 GiB

        ElasticKvManager mgr;
        REQUIRE(mgr.init(cfg), "init lazy growth");
        REQUIRE(mgr.kv_mode() == mode, "kv_mode getter");
        REQUIRE(mgr.max_virtual_seq() == 131072, "max_virtual_seq getter");

        // Record fixed GPU pointer table addresses (CUDA Graph invariance)
        std::vector<uint8_t**> fixed_kv_ptrs(NUM_QSA_LAYERS);
        std::vector<uint8_t**> fixed_idx_ptrs(NUM_QSA_LAYERS);
        for (int l = 0; l < NUM_QSA_LAYERS; ++l) {
            fixed_kv_ptrs[l]  = mgr.kv_page_ptrs(l);
            fixed_idx_ptrs[l] = mgr.idx_page_ptrs(l);
            REQUIRE(fixed_kv_ptrs[l] != nullptr, "kv_page_ptrs non-null");
            REQUIRE(fixed_idx_ptrs[l] != nullptr, "idx_page_ptrs non-null");
        }

        // At 0 tokens: zero slab allocations!
        ElasticKvStats s0 = mgr.get_stats();
        REQUIRE(s0.active_tokens == 0 && s0.vram_alloc_bytes == 0 && s0.ram_alloc_bytes == 0,
                "Lazy: 0 bytes allocated before ensure_capacity");

        // Grow to 4096 tokens
        REQUIRE(mgr.ensure_capacity(4096, 0, stream), "ensure_capacity(4096)");
        ElasticKvStats s4k = mgr.get_stats();
        REQUIRE(s4k.active_tokens == 4096, "active_tokens == 4096");
        REQUIRE(s4k.active_kv_pages == 64, "active_kv_pages == 64");
        REQUIRE(s4k.active_idx_pages == 1, "active_idx_pages == 1");
        REQUIRE(s4k.vram_alloc_bytes > 0 && s4k.vram_alloc_bytes < (128ULL << 20),
                "Lazy growth at 4K uses modest VRAM");

        // Grow to 32768 tokens
        REQUIRE(mgr.ensure_capacity(32768, 4096, stream), "ensure_capacity(32768)");
        ElasticKvStats s32k = mgr.get_stats();
        REQUIRE(s32k.active_tokens == 32768, "active_tokens == 32768");
        REQUIRE(s32k.active_kv_pages == 512, "active_kv_pages == 512");
        REQUIRE(s32k.active_idx_pages == 8, "active_idx_pages == 8");
        REQUIRE(s32k.vram_alloc_bytes > s4k.vram_alloc_bytes, "VRAM grew lazily from 4K to 32K");

        // Verify GPU pointer table addresses NEVER moved
        for (int l = 0; l < NUM_QSA_LAYERS; ++l) {
            REQUIRE(mgr.kv_page_ptrs(l) == fixed_kv_ptrs[l], "kv_page_ptrs fixed");
            REQUIRE(mgr.idx_page_ptrs(l) == fixed_idx_ptrs[l], "idx_page_ptrs fixed");
        }

        // Write and verify GPU data on layer 0 & layer 9 (both KV and Index pages)
        KvPageLayout lay = get_kv_page_layout(mode);
        CHECK_CUDA(cudaMemsetAsync(d_errors, 0, sizeof(unsigned long long), stream));
        for (int l : {0, NUM_QSA_LAYERS - 1}) {
            k_write_kv_pages<<<512, 256, 0, stream>>>(mgr.kv_page_ptrs(l), l, 0, 512, lay.page_bytes, 100u + mode);
            k_verify_kv_pages<<<512, 256, 0, stream>>>(mgr.kv_page_ptrs(l), l, 0, 512, lay.page_bytes, 100u + mode, d_errors);
            k_write_idx_pages<<<8, 256, 0, stream>>>(mgr.idx_page_ptrs(l), l, 8);
            k_verify_idx_pages<<<8, 256, 0, stream>>>(mgr.idx_page_ptrs(l), l, 8, d_errors);
        }
        unsigned long long h_err = 0;
        CHECK_CUDA(cudaMemcpyAsync(&h_err, d_errors, sizeof(unsigned long long), cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        REQUIRE(h_err == 0, "Zero byte errors on 32K GPU write+readback");

        std::printf("  %s: 0->4K (%.1f MiB) -> 32K (%.1f MiB) VRAM, 0 errors\n",
                    mode_names[mode],
                    static_cast<double>(s4k.vram_alloc_bytes) / (1024.0 * 1024.0),
                    static_cast<double>(s32k.vram_alloc_bytes) / (1024.0 * 1024.0));
    }
    std::printf("  PASS\n");
}

static void test_tier0_to_tier1_spill(cudaStream_t stream, unsigned long long* d_errors) {
    std::printf("[Test 3] Forced Tier 0 VRAM (4 MiB) -> Tier 1 UVA RAM spill + bit-exact GPU verify...\n");

    ElasticKvConfig cfg{};
    cfg.kv_mode           = 1; // INT8 (72 KiB / page)
    cfg.num_layers        = NUM_QSA_LAYERS;
    cfg.max_virtual_seq   = 32768;
    cfg.vram_budget_bytes = 4ULL << 20;  // 4 MiB VRAM!
    cfg.ram_budget_bytes  = 64ULL << 20; // 64 MiB UVA RAM
    cfg.pin_tail_pages    = 8;

    ElasticKvManager mgr;
    REQUIRE(mgr.init(cfg), "init Tier 0 -> Tier 1 test");

    KvPageLayout lay = get_kv_page_layout(cfg.kv_mode);
    const int total_pages = 64; // 4096 tokens * 10 layers = 640 pages (~45 MiB >> 4 MiB VRAM)
    const uint32_t salt   = 0xCAFEBABEu;

    // Grow 1 page (64 tokens) at a time, writing full page on GPU while it is in VRAM
    for (int pid = 0; pid < total_pages; ++pid) {
        int cur_pos = pid * KV_PAGE_TOKENS;
        int needed  = (pid + 1) * KV_PAGE_TOKENS;
        REQUIRE(mgr.ensure_capacity(needed, cur_pos, stream), "ensure_capacity step");
        for (int l = 0; l < cfg.num_layers; ++l) {
            k_write_kv_pages<<<1, 256, 0, stream>>>(mgr.kv_page_ptrs(l), l, pid, pid + 1, lay.page_bytes, salt);
        }
    }
    CHECK_CUDA(cudaStreamSynchronize(stream));

    ElasticKvStats st = mgr.get_stats();
    std::printf("  Stats: vram_pg=%d ram_pg=%d vram_evict=%llu vram_alloc=%.2f MiB ram_alloc=%.2f MiB\n",
                st.vram_pages_total, st.ram_pages_total,
                static_cast<unsigned long long>(st.vram_evictions),
                static_cast<double>(st.vram_alloc_bytes) / (1024.0 * 1024.0),
                static_cast<double>(st.ram_alloc_bytes) / (1024.0 * 1024.0));
    REQUIRE(st.vram_evictions > 0, "VRAM evictions occurred");
    REQUIRE(st.ram_pages_total > 0, "Pages spilled to Tier 1 UVA RAM");
    REQUIRE(st.ssd_pages_total == 0, "No SSD pages when SSD disabled");
    REQUIRE(st.vram_alloc_bytes <= cfg.vram_budget_bytes, "VRAM stayed within 4 MiB budget");

    // Inspect actual GPU pointer tables to verify Page 0 + tail remain pinned in VRAM, middle spilled to UVA RAM
    std::vector<uint8_t*> h_ptrs(total_pages);
    int host_ptr_count = 0;
    for (int l = 0; l < cfg.num_layers; ++l) {
        CHECK_CUDA(cudaMemcpy(h_ptrs.data(), mgr.kv_page_ptrs(l), total_pages * sizeof(uint8_t*), cudaMemcpyDeviceToHost));
        cudaPointerAttributes attr0{}, attr_tail{};
        CHECK_CUDA(cudaPointerGetAttributes(&attr0, h_ptrs[0]));
        CHECK_CUDA(cudaPointerGetAttributes(&attr_tail, h_ptrs[total_pages - 1]));
        REQUIRE(attr0.type == cudaMemoryTypeDevice, "Page 0 remains pinned in Tier 0 VRAM");
        REQUIRE(attr_tail.type == cudaMemoryTypeDevice, "Active tail page remains pinned in Tier 0 VRAM");

        for (int pid = 0; pid < total_pages; ++pid) {
            REQUIRE(h_ptrs[pid] != nullptr, "All pages accessible via VRAM or UVA RAM");
            cudaPointerAttributes attr{};
            CHECK_CUDA(cudaPointerGetAttributes(&attr, h_ptrs[pid]));
            if (attr.type == cudaMemoryTypeHost) host_ptr_count++;
        }
    }
    REQUIRE(host_ptr_count == st.ram_pages_total, "GPU pointer table UVA count matches stats.ram_pages_total");

    // GPU kernel reads EVERY SINGLE BYTE of all 640 pages (47.18 MB) across VRAM + UVA RAM
    CHECK_CUDA(cudaMemsetAsync(d_errors, 0, sizeof(unsigned long long), stream));
    for (int l = 0; l < cfg.num_layers; ++l) {
        k_verify_kv_pages<<<total_pages, 256, 0, stream>>>(
            mgr.kv_page_ptrs(l), l, 0, total_pages, lay.page_bytes, salt, d_errors);
    }
    unsigned long long h_err = 0;
    CHECK_CUDA(cudaMemcpyAsync(&h_err, d_errors, sizeof(unsigned long long), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    REQUIRE(h_err == 0, "100% bit-exact GPU readback after VRAM -> UVA RAM spill");
    std::printf("  Verified %zu bytes across VRAM + UVA RAM with 0 mismatches. PASS\n",
                static_cast<size_t>(cfg.num_layers) * total_pages * lay.page_bytes);
}

static void test_tier1_to_tier2_ssd_spill_and_fault(cudaStream_t stream, unsigned long long* d_errors) {
    std::printf("[Test 4] Forced Tier 1 RAM -> Tier 2 NVMe SSD spill, clean re-eviction & parallel fault-in...\n");

    ElasticKvConfig cfg{};
    cfg.kv_mode           = 1; // INT8 (72 KiB / page)
    cfg.num_layers        = NUM_QSA_LAYERS;
    cfg.max_virtual_seq   = 32768;
    cfg.vram_budget_bytes = 4ULL << 20;  // 4 MiB VRAM
    cfg.ram_budget_bytes  = 8ULL << 20;  // 8 MiB RAM
    cfg.ssd_dir           = "C:\\tmp_qwen4_fast\\kv_test_swap";
    cfg.ssd_budget_bytes  = 64ULL << 20; // 64 MiB NVMe SSD
    cfg.pin_tail_pages    = 8;

    ElasticKvManager mgr;
    REQUIRE(mgr.init(cfg), "init Tier 2 SSD test");

    KvPageLayout lay = get_kv_page_layout(cfg.kv_mode);
    const int total_pages = 64; // 4096 tokens * 10 layers = 640 pages (~45 MiB >> 4+8=12 MiB)
    const uint32_t salt   = 0x13579BDFu;

    for (int pid = 0; pid < total_pages; ++pid) {
        int cur_pos = pid * KV_PAGE_TOKENS;
        int needed  = (pid + 1) * KV_PAGE_TOKENS;
        REQUIRE(mgr.ensure_capacity(needed, cur_pos, stream), "ensure_capacity SSD spill step");
        for (int l = 0; l < cfg.num_layers; ++l) {
            k_write_kv_pages<<<1, 256, 0, stream>>>(mgr.kv_page_ptrs(l), l, pid, pid + 1, lay.page_bytes, salt);
        }
    }
    CHECK_CUDA(cudaStreamSynchronize(stream));

    ElasticKvStats st = mgr.get_stats();
    std::printf("  After spill: vram_pg=%d ram_pg=%d ssd_pg=%d ssd_writes=%llu ssd_file=%.2f MiB\n",
                st.vram_pages_total, st.ram_pages_total, st.ssd_pages_total,
                static_cast<unsigned long long>(st.ssd_writes),
                static_cast<double>(st.ssd_file_bytes) / (1024.0 * 1024.0));
    REQUIRE(mgr.has_any_ssd_pages(), "has_any_ssd_pages() is true");
    REQUIRE(st.ram_evictions > 0 && st.ssd_pages_total > 0 && st.ssd_writes > 0, "Pages spilled to NVMe SSD");

    // Collect which pages are currently on SSD (nullptr in GPU page table) for layer 3
    const int test_layer = 3;
    REQUIRE(mgr.layer_has_ssd_pages(test_layer), "layer_has_ssd_pages(3) is true");

    std::vector<uint8_t*> h_ptrs(total_pages);
    CHECK_CUDA(cudaMemcpy(h_ptrs.data(), mgr.kv_page_ptrs(test_layer), total_pages * sizeof(uint8_t*), cudaMemcpyDeviceToHost));
    std::vector<int> ssd_pids;
    for (int pid = 0; pid < total_pages; ++pid) {
        if (h_ptrs[pid] == nullptr) ssd_pids.push_back(pid);
    }
    REQUIRE(ssd_pids.size() >= 20, "At least 20 pages of layer 3 are on NVMe SSD");

    // Batch A: fault in first 16 SSD pages via sparse h_topk_grp (B = 1)
    std::vector<int> batch_a(ssd_pids.begin(), ssd_pids.begin() + 16);
    std::vector<int> h_topk(512, -1);
    for (size_t i = 0; i < batch_a.size(); ++i) {
        h_topk[i] = batch_a[i] << 4; // group g = pid * 16 -> g >> 4 == pid
    }

    uint64_t reads_before = mgr.get_stats().ssd_reads;
    REQUIRE(mgr.fault_in_ssd_pages(test_layer, h_topk.data(), 1, total_pages * KV_PAGE_TOKENS, stream),
            "fault_in_ssd_pages Batch A");
    ElasticKvStats st_a = mgr.get_stats();
    REQUIRE(st_a.ssd_reads == reads_before + batch_a.size(), "ssd_reads incremented by exact fault count");

    // Verify 100% byte-exact GPU readback of Batch A
    int* d_pids = nullptr;
    CHECK_CUDA(cudaMalloc(&d_pids, total_pages * sizeof(int)));
    CHECK_CUDA(cudaMemcpyAsync(d_pids, batch_a.data(), batch_a.size() * sizeof(int), cudaMemcpyHostToDevice, stream));
    CHECK_CUDA(cudaMemsetAsync(d_errors, 0, sizeof(unsigned long long), stream));
    k_verify_selected_kv_pages<<<static_cast<unsigned>(batch_a.size()), 256, 0, stream>>>(
        mgr.kv_page_ptrs(test_layer), d_pids, static_cast<int>(batch_a.size()), test_layer, lay.page_bytes, salt, d_errors);
    unsigned long long h_err = 0;
    CHECK_CUDA(cudaMemcpyAsync(&h_err, d_errors, sizeof(unsigned long long), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    REQUIRE(h_err == 0, "100% byte-exact GPU readback of faulted Batch A from NVMe SSD");

    // Now test clean-page re-eviction (0 duplicate SSD writes!):
    // Fault in many SSD pages across layers 0..9 so that EVERY previously faulted clean page in RAM
    // gets evicted back to SSD!
    // First fault in enough pages so that the entire 8 MiB RAM pool (116 pages) is filled with clean faulted pages
    for (int l = 0; l < cfg.num_layers; ++l) {
        CHECK_CUDA(cudaMemcpy(h_ptrs.data(), mgr.kv_page_ptrs(l), total_pages * sizeof(uint8_t*), cudaMemcpyDeviceToHost));
        std::fill(h_topk.begin(), h_topk.end(), -1);
        int k = 0;
        for (int pid = 0; pid < total_pages && k < 20; ++pid) {
            if (h_ptrs[pid] == nullptr) h_topk[k++] = pid << 4;
        }
        if (k > 0) {
            REQUIRE(mgr.fault_in_ssd_pages(l, h_topk.data(), 1, total_pages * KV_PAGE_TOKENS, stream),
                    "warmup fault across layers to populate RAM with clean pages");
        }
    }
    // Now RAM holds ONLY clean pages (previously faulted from SSD).
    // Fault in another batch of SSD pages and verify ram_evictions > 0 while ssd_writes += 0!
    ElasticKvStats st_before_clean = mgr.get_stats();
    int clean_faulted = 0;
    for (int l = 0; l < cfg.num_layers && clean_faulted < 40; ++l) {
        CHECK_CUDA(cudaMemcpy(h_ptrs.data(), mgr.kv_page_ptrs(l), total_pages * sizeof(uint8_t*), cudaMemcpyDeviceToHost));
        std::fill(h_topk.begin(), h_topk.end(), -1);
        std::vector<int> verify_list;
        int k = 0;
        for (int pid = 0; pid < total_pages && k < 16; ++pid) {
            if (h_ptrs[pid] == nullptr) {
                h_topk[k++] = pid << 4;
                verify_list.push_back(pid);
            }
        }
        if (k > 0) {
            REQUIRE(mgr.fault_in_ssd_pages(l, h_topk.data(), 1, total_pages * KV_PAGE_TOKENS, stream),
                    "clean-eviction fault batch");
            clean_faulted += k;
            CHECK_CUDA(cudaMemcpyAsync(d_pids, verify_list.data(), verify_list.size() * sizeof(int),
                                       cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemsetAsync(d_errors, 0, sizeof(unsigned long long), stream));
            k_verify_selected_kv_pages<<<static_cast<unsigned>(verify_list.size()), 256, 0, stream>>>(
                mgr.kv_page_ptrs(l), d_pids, static_cast<int>(verify_list.size()), l, lay.page_bytes, salt, d_errors);
            CHECK_CUDA(cudaMemcpyAsync(&h_err, d_errors, sizeof(unsigned long long), cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));
            REQUIRE(h_err == 0, "Byte-exact readback on clean-eviction fault batch");
        }
    }
    ElasticKvStats st_after_clean = mgr.get_stats();
    uint64_t delta_ram_evict  = st_after_clean.ram_evictions - st_before_clean.ram_evictions;
    uint64_t delta_ssd_writes = st_after_clean.ssd_writes - st_before_clean.ssd_writes;
    std::printf("  Clean re-eviction check: delta_ram_evictions=%llu, delta_ssd_writes=%llu (expected 0!)\n",
                static_cast<unsigned long long>(delta_ram_evict),
                static_cast<unsigned long long>(delta_ssd_writes));
    REQUIRE(delta_ram_evict > 0, "RAM evictions occurred during clean re-eviction test");
    REQUIRE(delta_ssd_writes == 0, "Zero duplicate SSD writes on clean-page re-eviction!");

    // Test dense fault_in_ssd_pages (h_topk_grp == nullptr) for layer 0 -> all 64 pages resident & bit-exact
    REQUIRE(mgr.fault_in_ssd_pages(0, nullptr, 1, total_pages * KV_PAGE_TOKENS, stream),
            "dense fault_in_ssd_pages(layer=0, nullptr)");
    REQUIRE(!mgr.layer_has_ssd_pages(0), "layer 0 has 0 SSD pages after dense fault-in");
    CHECK_CUDA(cudaMemsetAsync(d_errors, 0, sizeof(unsigned long long), stream));
    k_verify_kv_pages<<<total_pages, 256, 0, stream>>>(
        mgr.kv_page_ptrs(0), 0, 0, total_pages, lay.page_bytes, salt, d_errors);
    CHECK_CUDA(cudaMemcpyAsync(&h_err, d_errors, sizeof(unsigned long long), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    REQUIRE(h_err == 0, "100% bit-exact GPU readback of all 64 pages after dense fault-in");

    CHECK_CUDA(cudaFree(d_pids));
    std::printf("  PASS\n");
}

static void test_tiny_ram_overflow_fault(cudaStream_t stream, unsigned long long* d_errors) {
    std::printf("[Test 5] Tiny-RAM overflow UVA slab during fault_in_ssd_pages (needed_set > ram_budget)...\n");

    ElasticKvConfig cfg{};
    cfg.kv_mode           = 1;
    cfg.num_layers        = 2;
    cfg.max_virtual_seq   = 16384;
    cfg.vram_budget_bytes = 1ULL << 20;  // 1 MiB VRAM (~14 pages)
    cfg.ram_budget_bytes  = 1ULL << 20;  // 1 MiB RAM (~14 pages)
    cfg.ssd_dir           = "C:\\tmp_qwen4_fast\\kv_test_swap";
    cfg.ssd_budget_bytes  = 32ULL << 20; // 32 MiB SSD
    cfg.pin_tail_pages    = 2;

    ElasticKvManager mgr;
    REQUIRE(mgr.init(cfg), "init tiny-RAM overflow test");

    KvPageLayout lay = get_kv_page_layout(cfg.kv_mode);
    const int total_pages = 48; // 48 pages/layer * 2 = 96 pages (~6.9 MiB >> 2 MiB VRAM+RAM)
    const uint32_t salt   = 0xABCD1234u;

    for (int pid = 0; pid < total_pages; ++pid) {
        REQUIRE(mgr.ensure_capacity((pid + 1) * KV_PAGE_TOKENS, pid * KV_PAGE_TOKENS, stream),
                "ensure_capacity tiny-RAM spill");
        for (int l = 0; l < cfg.num_layers; ++l) {
            k_write_kv_pages<<<1, 256, 0, stream>>>(mgr.kv_page_ptrs(l), l, pid, pid + 1, lay.page_bytes, salt);
        }
    }
    CHECK_CUDA(cudaStreamSynchronize(stream));
    REQUIRE(mgr.layer_has_ssd_pages(0), "layer 0 spilled to SSD");

    // Dense fault-in of ALL 48 pages (> 14-page RAM budget!) -> must allocate temporary overflow UVA slab!
    REQUIRE(mgr.fault_in_ssd_pages(0, nullptr, 1, total_pages * KV_PAGE_TOKENS, stream),
            "dense fault_in_ssd_pages with needed_set > RAM budget succeeds via overflow slab");
    REQUIRE(!mgr.layer_has_ssd_pages(0), "all 48 pages of layer 0 resident");

    CHECK_CUDA(cudaMemsetAsync(d_errors, 0, sizeof(unsigned long long), stream));
    k_verify_kv_pages<<<total_pages, 256, 0, stream>>>(
        mgr.kv_page_ptrs(0), 0, 0, total_pages, lay.page_bytes, salt, d_errors);
    unsigned long long h_err = 0;
    CHECK_CUDA(cudaMemcpyAsync(&h_err, d_errors, sizeof(unsigned long long), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    REQUIRE(h_err == 0, "100% bit-exact readback across overflow UVA slab");

    // Reset sequence must free the temporary overflow slab cleanly
    size_t ram_with_overflow = mgr.get_stats().ram_alloc_bytes;
    mgr.reset_sequence(stream);
    size_t ram_after_reset = mgr.get_stats().ram_alloc_bytes;
    REQUIRE(ram_after_reset < ram_with_overflow, "reset_sequence reclaimed temporary overflow UVA slab");
    std::printf("  Overflow RAM %.2f MiB -> %.2f MiB after reset. PASS\n",
                static_cast<double>(ram_with_overflow) / (1024.0 * 1024.0),
                static_cast<double>(ram_after_reset) / (1024.0 * 1024.0));
}

static void test_graceful_exhaustion(cudaStream_t stream) {
    std::printf("[Test 6] Graceful ensure_capacity() == false when all tiers exhausted...\n");

    ElasticKvConfig cfg{};
    cfg.kv_mode           = 1;
    cfg.num_layers        = NUM_QSA_LAYERS;
    cfg.max_virtual_seq   = 16384;
    cfg.vram_budget_bytes = 2ULL << 20; // 2 MiB
    cfg.ram_budget_bytes  = 2ULL << 20; // 2 MiB
    cfg.ssd_dir           = "";         // SSD off
    cfg.ssd_budget_bytes  = 0;

    ElasticKvManager mgr;
    REQUIRE(mgr.init(cfg), "init exhaustion test");

    // Exceeding max_virtual_seq must return false immediately
    REQUIRE(!mgr.ensure_capacity(cfg.max_virtual_seq + 64, 0, stream),
            "ensure_capacity > max_virtual_seq returns false");

    int last_ok_tokens = 0;
    bool hit_false     = false;
    for (int tok = 64; tok <= 8192; tok += 64) {
        if (mgr.ensure_capacity(tok, tok - 64, stream)) {
            last_ok_tokens = tok;
        } else {
            hit_false = true;
            break;
        }
    }
    REQUIRE(hit_false, "ensure_capacity returned false gracefully when VRAM+RAM exhausted");
    REQUIRE(last_ok_tokens > 0, "Allocated some tokens before exhaustion");

    // After reset_sequence, manager must recover completely and allocate again
    mgr.reset_sequence(stream);
    REQUIRE(mgr.get_stats().active_tokens == 0, "active_tokens == 0 after reset");
    REQUIRE(mgr.ensure_capacity(last_ok_tokens, 0, stream), "Recovery after exhaustion + reset");
    std::printf("  Exhausted cleanly after %d tokens and recovered after reset. PASS\n", last_ok_tokens);
}

static void test_reset_and_reuse_no_leak(cudaStream_t stream, unsigned long long* d_errors) {
    std::printf("[Test 7] reset_sequence() + repeated reuse without memory leaks (trim_idle=false & true)...\n");

    for (int trim_mode = 0; trim_mode < 2; ++trim_mode) {
        ElasticKvConfig cfg{};
        cfg.kv_mode           = 1;
        cfg.num_layers        = NUM_QSA_LAYERS;
        cfg.max_virtual_seq   = 16384;
        cfg.vram_budget_bytes = 4ULL << 20;
        cfg.ram_budget_bytes  = 8ULL << 20;
        cfg.ssd_dir           = "C:\\tmp_qwen4_fast\\kv_test_swap";
        cfg.ssd_budget_bytes  = 64ULL << 20;
        cfg.trim_idle         = (trim_mode == 1);

        ElasticKvManager mgr;
        REQUIRE(mgr.init(cfg), "init reuse test");
        KvPageLayout lay = get_kv_page_layout(cfg.kv_mode);

        size_t baseline_vram = 0;
        size_t baseline_ram  = 0;

        for (int round = 0; round < 5; ++round) {
            uint32_t salt = 0x5000u + static_cast<uint32_t>(round) * 17u;
            const int pages = 32; // 2048 tokens -> spills to VRAM + RAM + SSD
            for (int pid = 0; pid < pages; ++pid) {
                REQUIRE(mgr.ensure_capacity((pid + 1) * KV_PAGE_TOKENS, pid * KV_PAGE_TOKENS, stream),
                        "reuse ensure_capacity");
                for (int l = 0; l < cfg.num_layers; ++l) {
                    k_write_kv_pages<<<1, 256, 0, stream>>>(mgr.kv_page_ptrs(l), l, pid, pid + 1, lay.page_bytes, salt);
                }
            }
            REQUIRE(mgr.fault_in_ssd_pages(0, nullptr, 1, pages * KV_PAGE_TOKENS, stream), "reuse fault");
            CHECK_CUDA(cudaMemsetAsync(d_errors, 0, sizeof(unsigned long long), stream));
            k_verify_kv_pages<<<pages, 256, 0, stream>>>(
                mgr.kv_page_ptrs(0), 0, 0, pages, lay.page_bytes, salt, d_errors);
            unsigned long long h_err = 0;
            CHECK_CUDA(cudaMemcpyAsync(&h_err, d_errors, sizeof(unsigned long long), cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));
            REQUIRE(h_err == 0, "reuse bit-exact verify");

            mgr.reset_sequence(stream);
            ElasticKvStats st = mgr.get_stats();
            REQUIRE(st.active_tokens == 0 && st.vram_pages_total == 0 &&
                    st.ram_pages_total == 0 && st.ssd_pages_total == 0,
                    "all counters zero after reset_sequence");

            if (cfg.trim_idle) {
                REQUIRE(st.ram_alloc_bytes == 0 && st.ssd_file_bytes == 0,
                        "trim_idle releases RAM slabs and truncates SSD file");
            } else {
                if (round == 0) {
                    baseline_vram = st.vram_alloc_bytes;
                    baseline_ram  = st.ram_alloc_bytes;
                } else {
                    REQUIRE(st.vram_alloc_bytes == baseline_vram, "no VRAM slab leak across reuse rounds");
                    REQUIRE(st.ram_alloc_bytes == baseline_ram, "no RAM slab leak across reuse rounds");
                }
            }
        }
        std::printf("  trim_idle=%s: 5 rounds passed with 0 leaks\n", cfg.trim_idle ? "true" : "false");
    }
    std::printf("  PASS\n");
}

static void test_1m_three_tier_stress(cudaStream_t stream, unsigned long long* d_errors) {
    std::printf("[Test 8 --1m] Full 1,048,576-token (1M) 3-Tier Stress Test (VRAM 512 MiB -> UVA RAM 2048 MiB -> NVMe SSD 6144 MiB)...\n");

    const std::string swap_dir = "C:\\tmp_qwen4_fast\\kv_test_1m";
    ElasticKvConfig cfg{};
    cfg.kv_mode            = 2; // INT4: 36 KiB/page -> 163,840 pages = 5.625 GiB KV + 338 MiB index
    cfg.num_layers         = NUM_QSA_LAYERS;
    cfg.max_virtual_seq    = 1048576;
    cfg.vram_budget_bytes  = 512ULL << 20;
    cfg.ram_budget_bytes   = 2048ULL << 20;
    cfg.ssd_dir            = swap_dir;
    cfg.ssd_budget_bytes   = 6144ULL << 20;
    cfg.ssd_min_free_bytes = 2ULL << 30;
    cfg.pin_tail_pages     = 8;
    cfg.trim_idle          = true;

    auto t0 = std::chrono::steady_clock::now();
    {
        ElasticKvManager mgr;
        REQUIRE(mgr.init(cfg), "init 1M 3-tier stress test");
        KvPageLayout lay = get_kv_page_layout(cfg.kv_mode);

        uint8_t** fixed_kv0  = mgr.kv_page_ptrs(0);
        uint8_t** fixed_idx0 = mgr.idx_page_ptrs(0);

        const int total_tokens = 1048576;
        const int chunk_tokens = 4096; // 64 pages per chunk, 256 chunks
        const uint32_t salt    = 0x1048576u;

        for (int pos = 0; pos < total_tokens; pos += chunk_tokens) {
            int next_pos = pos + chunk_tokens;
            REQUIRE(mgr.ensure_capacity(next_pos, pos, stream), "1M ensure_capacity");
            int p_start = pos >> KV_PAGE_SHIFT;
            int p_end   = next_pos >> KV_PAGE_SHIFT;
            for (int l = 0; l < cfg.num_layers; ++l) {
                k_write_kv_pages<<<p_end - p_start, 256, 0, stream>>>(
                    mgr.kv_page_ptrs(l), l, p_start, p_end, lay.page_bytes, salt);
            }
            if ((next_pos & ((262144) - 1)) == 0) {
                ElasticKvStats st = mgr.get_stats();
                double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                std::printf("  [%7d tok | %5.1fs] vram_pg=%d ram_pg=%d ssd_pg=%d | vram=%.1fMiB ram=%.1fMiB ssd=%.1fMiB\n",
                            st.active_tokens, el, st.vram_pages_total, st.ram_pages_total, st.ssd_pages_total,
                            st.vram_alloc_bytes / 1048576.0, st.ram_alloc_bytes / 1048576.0, st.ssd_file_bytes / 1048576.0);
                std::fflush(stdout);
            }
        }
        CHECK_CUDA(cudaStreamSynchronize(stream));

        REQUIRE(mgr.kv_page_ptrs(0) == fixed_kv0, "1M kv_page_ptrs fixed");
        REQUIRE(mgr.idx_page_ptrs(0) == fixed_idx0, "1M idx_page_ptrs fixed");

        ElasticKvStats st = mgr.get_stats();
        REQUIRE(st.active_tokens == total_tokens, "active_tokens == 1,048,576");
        REQUIRE(st.vram_pages_total > 0 && st.ram_pages_total > 0 && st.ssd_pages_total > 0,
                "All 3 tiers (VRAM, RAM, SSD) active at 1M");
        REQUIRE(st.ssd_writes > 0, "SSD writes > 0 at 1M");

        // Sparse QSA top-512 groups spread uniformly across the ENTIRE 0..1,048,575 token range!
        std::vector<int> topk_grp(512, -1);
        std::vector<int> sampled_pages;
        sampled_pages.reserve(512);
        const int total_pages = total_tokens >> KV_PAGE_SHIFT; // 16384
        for (int i = 0; i < 512; ++i) {
            int pid = (i * (total_pages - 1)) / 511; // spans page 0 .. page 16383
            topk_grp[i] = pid * 16; // first QSA group in page pid
            sampled_pages.push_back(pid);
        }

        auto tf0 = std::chrono::steady_clock::now();
        for (int l = 0; l < cfg.num_layers; ++l) {
            REQUIRE(mgr.fault_in_ssd_pages(l, topk_grp.data(), 1, total_tokens, stream),
                    "1M sparse fault_in_ssd_pages");
        }
        double fault_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tf0).count();

        // Verify ALL 512 sampled pages across ALL 10 layers bit-exact on GPU!
        int* d_pids = nullptr;
        CHECK_CUDA(cudaMalloc(&d_pids, sampled_pages.size() * sizeof(int)));
        CHECK_CUDA(cudaMemcpyAsync(d_pids, sampled_pages.data(), sampled_pages.size() * sizeof(int),
                                   cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemsetAsync(d_errors, 0, sizeof(unsigned long long), stream));
        for (int l = 0; l < cfg.num_layers; ++l) {
            k_verify_selected_kv_pages<<<static_cast<int>(sampled_pages.size()), 256, 0, stream>>>(
                mgr.kv_page_ptrs(l), d_pids, static_cast<int>(sampled_pages.size()), l, lay.page_bytes, salt, d_errors);
        }
        unsigned long long h_err = 0;
        CHECK_CUDA(cudaMemcpyAsync(&h_err, d_errors, sizeof(unsigned long long), cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        CHECK_CUDA(cudaFree(d_pids));
        REQUIRE(h_err == 0, "1M 3-tier sparse readback 100% bit-exact (0 mismatches across 5120 pages)");

        ElasticKvStats st2 = mgr.get_stats();
        double total_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("  1M verified! 5120 sampled pages (10L x 512) bit-exact=PASS | fault_in(10L)=%.1f ms | "
                    "ssd_reads=%llu ssd_writes=%llu | total=%.1fs\n",
                    fault_ms,
                    static_cast<unsigned long long>(st2.ssd_reads),
                    static_cast<unsigned long long>(st2.ssd_writes),
                    total_s);

        mgr.reset_sequence(stream);
        REQUIRE(mgr.get_stats().active_tokens == 0, "1M reset_sequence clean");
    }
    std::printf("  PASS\n");
}

int main(int argc, char** argv) {
    bool run_1m = false;
    bool only_1m = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--1m") run_1m = true;
        if (std::string(argv[i]) == "--only-1m") { run_1m = true; only_1m = true; }
    }

    int dev = 0;
    CHECK_CUDA(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, dev));
    std::printf("=== ElasticKV Standalone GPU Test on %s (sm_%d%d) ===\n",
                prop.name, prop.major, prop.minor);

    cudaStream_t stream = nullptr;
    CHECK_CUDA(cudaStreamCreate(&stream));

    unsigned long long* d_errors = nullptr;
    CHECK_CUDA(cudaMalloc(&d_errors, sizeof(unsigned long long)));

    if (!only_1m) {
        test_layouts_and_os_helpers(stream);
        test_lazy_growth_all_modes(stream, d_errors);
        test_tier0_to_tier1_spill(stream, d_errors);
        test_tier1_to_tier2_ssd_spill_and_fault(stream, d_errors);
        test_tiny_ram_overflow_fault(stream, d_errors);
        test_graceful_exhaustion(stream);
        test_reset_and_reuse_no_leak(stream, d_errors);
    }
    if (run_1m) {
        test_1m_three_tier_stress(stream, d_errors);
    }

    CHECK_CUDA(cudaFree(d_errors));
    CHECK_CUDA(cudaStreamDestroy(stream));

    std::printf("\n=== ALL ELASTICKV GPU TESTS PASSED! ===\n");
    return 0;
}
