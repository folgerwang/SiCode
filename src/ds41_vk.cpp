// 3-Tier (VRAM + RAM + NVMe SSD) Vulkan Compute Backend for DeepSeek-V4.1-Flash ("deepseek41").
//
// Memory hierarchy designed for 748B UD-Q4_K_XL (506.85 GB across 9 GGUF shards) on a single 24 GB GPU
// desktop with large DDR5 RAM + fast NVMe SSD (e.g. RTX 4090 + 190 GB RAM + WD_BLACK SN850X E:\):
//   * Permanent VRAM (~9.3 GB on 748B): ALL dense weights (Q8_0 planar + F32), CSA2 FP16 KV caches
//     (only 5 MB window + ~205 MB compressed @ 64k ctx), and activation buffers.
//   * Tier-1 VRAM Expert Cache (remaining free VRAM, ~10-11 GB = ~550-600 hottest MXFP4 experts):
//     GPU-computed directly at full VRAM bandwidth; hotness tracked & persisted in expert_usage.bin.
//   * Tier-2 RAM Expert Cache (Mem::HostRead Vulkan buffers, auto-sized from available physical RAM
//     or --ram-cache MB; ~128 GB = ~7,100 warm MXFP4 experts):
//     - CPU AVX-512 dot_mxfp4 reads directly at ~65 GB/s during decode (overlapped with GPU Tier-1!)
//     - GPU transfer queue (tqueue_) DMAs directly to VRAM ping-pong waves @ ~25 GB/s during prefill!
//   * Tier-3 NVMe SSD (Shards 2-7 = 288.78 GB MXFP4 experts + Shard 8 = 208.90 GB Q8_0 Engram table):
//     - Ds41EngramReader streams multi-layer Engram rows via 32 parallel FILE_FLAG_RANDOM_ACCESS handles
//       with async prefetch overlapping prior transformer layers (Layer 0 hides Layer 1, Layers 2-13 hide Layer 14!).
//     - Ds41ExpertStore streams cold MXFP4 experts directly into Tier-2 RAM LRU slots (or staging slots
//       when --ram-cache 0) with 1 MiB striped parallel NVMe reads.
#include "ds41.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include "cpu_kernels.h"
#include "threadpool.h"
#include "vk_common.h"

namespace {

using namespace vkc;

constexpr double kPi = 3.14159265358979323846;
constexpr int CHUNK_MAX = 512;        // max tokens per forward chunk (keeps scratch VRAM compact)
constexpr int NT = 8;                 // matches q4_matmul.comp / q4_matmul_dp4a.comp
constexpr int DECODE_HYBRID_MAX = 32; // default n <= 32: Tier-1 GPU + Tier-2/3 CPU AVX-512 overlapped
constexpr int WIDE_ROWS = 512;
constexpr int MAX_PROMOTIONS_PER_LAYER = 2;

static int ds41_expert_threads(int requested) {
    if (requested > 0) return requested;
    if (const char* ev = std::getenv("QW_DS41_THREADS"); ev && std::atoi(ev) > 0) return std::atoi(ev);
    const int hw = (int)std::thread::hardware_concurrency();
    // 20 threads on 16C/32T (9950X3D) saturates DDR5 (~60 GB/s) while keeping cores free for NVMe + Vulkan driver
    if (hw >= 32) return 20;
    return std::max(1, hw >= 16 ? hw * 3 / 4 : hw - 2);
}

static int ds41_hybrid_max() {
    if (const char* ev = std::getenv("QW_HYBRID_MAX"); ev && std::atoi(ev) > 0)
        return std::clamp(std::atoi(ev), 1, DECODE_HYBRID_MAX);
    return DECODE_HYBRID_MAX;
}

static VkDeviceSize vram_margin_bytes() {
    const char* ev = std::getenv("QW_VRAM_MARGIN_MB");
    const int mb = ev ? std::max(0, std::atoi(ev)) : 2048;
    return (VkDeviceSize)mb << 20;
}

uint32_t groups(uint32_t n, uint32_t per) { return (n + per - 1u) / per; }
VkDeviceSize align256(VkDeviceSize v) { return (v + 255u) & ~VkDeviceSize(255u); }

void unpack_q8_row(const uint8_t* src, int cols, uint8_t* w, float* s) {
    for (int j = 0; j < cols; j += 32, src += 34) {
        uint16_t h;
        std::memcpy(&h, src, 2);
        s[j / 32] = ck::half_to_f32(h);
        std::memcpy(w + j, src + 2, 32);
    }
}

void build_rope_interleaved(int max_ctx, int rope_dim, float base, int orig_ctx, float factor,
                            float beta_fast, float beta_slow, std::vector<float>& out) {
    const int half = rope_dim / 2;
    std::vector<double> freqs((size_t)half);
    for (int i = 0; i < half; i++)
        freqs[i] = 1.0 / std::pow((double)base, (double)(2 * i) / (double)rope_dim);
    if (orig_ctx > 0 && factor > 1.0f) {
        auto cdim = [&](double rot) {
            return (double)rope_dim * std::log((double)orig_ctx / (rot * 2.0 * kPi)) /
                   (2.0 * std::log((double)base));
        };
        const double low = std::max(std::floor(cdim(beta_fast)), 0.0);
        const double high = std::min(std::ceil(cdim(beta_slow)), (double)(rope_dim - 1));
        const double denom = std::max(high - low, 1e-3);
        for (int i = 0; i < half; i++) {
            const double ramp = std::clamp(((double)i - low) / denom, 0.0, 1.0);
            const double smooth = 1.0 - ramp;
            freqs[i] = freqs[i] / (double)factor * (1.0 - smooth) + freqs[i] * smooth;
        }
    }
    out.resize((size_t)max_ctx * rope_dim);
    for (int p = 0; p < max_ctx; p++) {
        for (int i = 0; i < half; i++) {
            const double ang = (double)p * freqs[i];
            out[(size_t)p * rope_dim + 2 * i] = (float)std::cos(ang);
            out[(size_t)p * rope_dim + 2 * i + 1] = (float)std::sin(ang);
        }
    }
}

// Push-constant structs matching shaders/ds41_*.comp, q4_matmul*.comp, q4_quant_x.comp, mmq_*.comp
struct PcMat { uint64_t w1, s1, w2, s2, x, y; uint32_t rows, cols, n, x_stride, y_stride, post; float post_scale; };
struct PcQuantX { uint64_t x, xq, xs; uint32_t cols, x_stride, n; };
struct PcMatDp4a { uint64_t w1, s1, w2, s2, xq, xs, y; uint32_t rows, cols, n, y_stride, post; float post_scale; };
struct PcExpert { uint64_t table, toks, x, y; uint32_t woff1, soff1, woff2, soff2, rows, cols, x_stride, y_stride, x_mode; };
struct PcExpertF32 { uint64_t table, toks, x, y; uint32_t woff1, woff2, rows, cols, x_stride, y_stride, x_mode; };
struct PcExpertDp4a { uint64_t table, toks, xq, xs, y; uint32_t woff1, woff2, rows, cols, y_stride, x_mode; };
struct PcMmqQuant { uint64_t x, codes, meta; uint32_t blocks; };
struct PcMmqExpert { uint64_t table, toks, x, meta, y; uint32_t woff1, soff1, woff2, soff2, rows, cols; };
struct PcMmqExpertPacked { uint64_t table, toks, x, meta, y; uint32_t woff1, soff1, woff2, soff2, rows, cols; uint64_t outMeta; };
struct PcRmsNorm { uint64_t x, w, y; uint32_t dim; float eps; };
struct PcBroadcast { uint64_t emb, h, pre; uint32_t dim, hc, n; };
struct PcSinkhorn { uint64_t mixes, hc_scale, hc_base, pre, post, comb; uint32_t n, hc, iters; float eps; };
struct PcHcPreNorm { uint64_t h, pre, w, out_buf; uint32_t dim, hc; float eps; };
struct PcHcPost { uint64_t x, res, post, comb, out_buf; uint32_t n, dim, hc; };
struct PcEngramFuse { uint64_t h, kv, egate; uint32_t dim, hc; float eps; };
struct PcSwigluClamp { uint64_t g, u, out_buf; uint32_t total; float lim; };
struct PcRope { uint64_t data, cos_sin; uint32_t n, n_vecs, dim, rope_dim, pos0, pos_stride, inverse; };
struct PcWinPack { uint64_t win_cache, kv_cur, win_buf; uint32_t pos0, n, n_prev, win, head_dim, phase; };
struct PcCompPool { uint64_t raw_kv, raw_sc, part_kv, part_sc, norm_w, latents; uint32_t pos0, n, n_new, head_dim; float eps; };
struct PcF32ToF16 { uint64_t src, dst; uint32_t n, dim, dst_row0; };
struct PcIdxScore {
    uint64_t iq, iw, ik_f16, cand_bits, scores_u32;
    uint32_t pos0, n, n_comp, ratio, idx_heads, idx_dim, use_cand, cand_bs, cand_words;
    float iw_scale;
};
struct PcIdxCand { uint64_t scores_u32, cand_bits, blk_scratch; uint32_t pos0, n, n_comp, ratio, cand_bs, cand_kb, n_blk, cand_words; };
struct PcIdxTopk { uint64_t scores_u32, topk_idxs; uint32_t pos0, n, n_comp, ratio, K; };
struct PcSparseAttn {
    uint64_t q, win_buf, comp_kv, topk_idxs, sinks, cos_sin, oa_in;
    uint32_t pos0, n, n_prev, win, n_heads, head_dim, rope_dim, comp_k, o_groups;
    float scale;
};
struct PcMoeRoute { uint64_t logits, bias, sel, selw; uint32_t n_experts, top_k, gating_func, norm_prob; float route_scale; };
struct PcMoeCombine { uint64_t sh_y, ey, cy, row_ids, selw, out_buf; uint32_t n, dim, top_k; };

struct ExpertEntry { uint64_t base; uint32_t start, count; };
static_assert(sizeof(ExpertEntry) == 16, "ExpertEntry layout");

struct GM {
    Ptr w, s;
    int rows = 0, cols = 0;
    bool q8 = false;
};

struct GDs41Layer {
    GM hc_attn_fn, hc_ffn_fn;
    Ptr hc_attn_base, hc_attn_scale, hc_ffn_base, hc_ffn_scale;
    GM engram_kv;
    Ptr engram_gate;
    Ptr attn_norm, attn_q_a_norm, attn_kv_norm, attn_sinks;
    GM wq_a, wq_b, wkv, wo_a_all, wo_b;
    std::vector<GM> wo_a;  // [o_groups], each [o_lora_rank, o_group_in] (views into wo_a_all when Q8_0)
    GM comp_wkv, comp_wgate, idx_k, idx_q_b, idx_proj;
    Ptr comp_norm, idx_k_norm;
    Ptr ffn_norm, exp_bias;
    GM router, sh_gate, sh_up, sh_down;
};

// 3-Tier Expert Storage Pool:
//   * Tier-1 VRAM (Mem::Device): hottest experts computed directly on GPU.
//   * Tier-2 Plain OS DDR5 RAM (VirtualAlloc / aligned chunks): bypasses Windows' 50% WDDM shared-GPU
//     memory cap (unlocking ~145 GB = ~8,100 experts on 190 GB RAM!), eliminates ~9s WDDM pinning at
//     startup, and gives full CPU DDR5 bandwidth (~60 GB/s) + fast NVMe ReadFile (~6.5 GB/s).
//   * Tier-3 NVMe SSD (Ds41ExpertStore): parallel striped FILE_FLAG_RANDOM_ACCESS reads overlapped
//     asynchronously with Tier-1 GPU and Tier-2 CPU execution.
class TieredExpertPool {
public:
    struct SlotLoc {
        Buf* buf = nullptr;
        VkDeviceSize off = 0;
        uint64_t addr = 0;
        uint8_t* map = nullptr;  // non-null for Tier-2 RAM & overflow slots
    };

    void init(Gpu& gpu, const Ds41Config& c, const Ds41Weights& w, const Ds41ExpertStore& store,
              const Ds41Options& opt, uint64_t sys_free_vram0) {
        (void)w;
        gpu_ = &gpu;
        c_ = &c;
        store_ = &store;
        stats_path_ = opt.vk.stats_path;
        slot_bytes_ = store.layout().total_bytes;
        total_exps_ = c.n_layers * c.n_experts;

        usage_.assign((size_t)total_exps_, 0);
        load_usage_stats();

        // 1. Dedicated VRAM ping-pong streaming scratch (used for prefill waves + 0-MB VRAM fallback).
        wave_size_ = (opt.vk.expert_cache_set && opt.vk.expert_cache_mb == 0) ? 2 : 8;
        wave_size_ = std::min(wave_size_, std::max(1, c.n_experts));
        const size_t stream_cnt = (size_t)wave_size_ * 2;
        stream_buf_ = gpu.create((VkDeviceSize)stream_cnt * slot_bytes_, Mem::Device);
        stream_locs_.resize(stream_cnt);
        for (size_t i = 0; i < stream_cnt; i++) {
            const VkDeviceSize off = (VkDeviceSize)i * slot_bytes_;
            stream_locs_[i] = {stream_buf_, off, stream_buf_->addr + off, nullptr};
        }

        // 2. CPU-cached host-visible DMA staging banks (3 x wave_size for 3-stage NVMe/DMA/GPU prefill
        //    pipeline + MAX_PROMOTIONS_PER_LAYER for async VRAM promotion). Using Mem::HostRead keeps CPU
        //    writes/ReadFile at full DDR5 speed (~60 GB/s) with direct PCIe DMA!
        for (int b = 0; b < 3; b++)
            dma_stage_[b] = gpu.create((VkDeviceSize)wave_size_ * slot_bytes_, Mem::HostRead);
        promote_stage_ = gpu.create((VkDeviceSize)MAX_PROMOTIONS_PER_LAYER * slot_bytes_, Mem::HostRead);

        // 3. Tier-1 VRAM Expert Cache
        VkDeviceSize vram_budget = 0;
        if (opt.vk.expert_cache_set) {
            vram_budget = (VkDeviceSize)opt.vk.expert_cache_mb << 20;
        } else {
            const VkDeviceSize margin = vram_margin_bytes();
            VkDeviceSize avail = 0;
            if (sys_free_vram0 > gpu.allocated_device() + margin)
                avail = sys_free_vram0 - gpu.allocated_device() - margin;
            else if (gpu.device_free() > margin)
                avail = gpu.device_free() - margin;
            vram_budget = avail;
        }
        const size_t want_vram = (size_t)std::min<VkDeviceSize>((VkDeviceSize)total_exps_, vram_budget / slot_bytes_);
        alloc_vram_chunks(want_vram);
        vram_key_.assign(vram_locs_.size(), -1);
        vram_stamp_.assign(vram_locs_.size(), 0);
        vram_ready_.assign(vram_locs_.size(), 1);
        key_to_vram_.assign((size_t)total_exps_, -1);

        // 4. Tier-2 Plain OS DDR5 RAM Expert Cache (strictly capped <= 90% of max usable physical RAM!)
        const Ds41RamBudget rb = ds41_compute_ram_budget(opt.ram_cache_mb, opt.ram_cache_set);
        ram_min_free_bytes_ = rb.min_free_bytes;
        const VkDeviceSize ram_budget = (VkDeviceSize)rb.budget_bytes;
        const size_t rem_exps = total_exps_ > (int)vram_locs_.size() ? (size_t)total_exps_ - vram_locs_.size() : 0;
        const size_t want_ram = std::min(rem_exps, (size_t)(ram_budget / slot_bytes_));
        alloc_plain_ram_chunks(want_ram);
        ram_key_.assign(ram_locs_.size(), -1);
        ram_stamp_.assign(ram_locs_.size(), 0);
        key_to_ram_.assign((size_t)total_exps_, -1);
        ram_free_head_ = 0;

        // 5. Double-buffered startup preload of Tier-1 VRAM (when small model or expert_usage.bin exists).
        const bool all_fit_small = (!store.file_backed() && (VkDeviceSize)total_exps_ * slot_bytes_ <= (512ull << 20));
        const bool has_usage = std::any_of(usage_.begin(), usage_.end(), [](uint64_t u) { return u > 0; });
        std::vector<int> order;
        if (!vram_locs_.empty() && (all_fit_small || has_usage)) {
            order.resize((size_t)total_exps_);
            std::iota(order.begin(), order.end(), 0);
            if (has_usage) {
                const size_t top_n = std::min((size_t)total_exps_, vram_locs_.size() + ram_locs_.size());
                std::partial_sort(order.begin(), order.begin() + top_n, order.end(),
                                  [&](int a, int b) { return usage_[a] != usage_[b] ? usage_[a] > usage_[b] : a < b; });
            }
            const size_t n_pre = std::min(vram_locs_.size(), (size_t)total_exps_);
            std::vector<uint8_t> read_tmp((size_t)wave_size_ * slot_bytes_);
            std::vector<std::pair<int, int>> reqs;
            std::vector<uint8_t*> dsts;
            std::vector<std::pair<Buf*, VkBufferCopy>> copies;
            int bank = 0;
            for (size_t i = 0; i < n_pre; i += (size_t)wave_size_) {
                const size_t cnt = std::min((size_t)wave_size_, n_pre - i);
                reqs.clear(); dsts.clear(); copies.clear();
                for (size_t j = 0; j < cnt; j++) {
                    const int key = order[i + j];
                    const int l = key / c.n_experts, e = key % c.n_experts;
                    reqs.push_back({l, e});
                    dsts.push_back(read_tmp.data() + j * slot_bytes_);
                    copies.push_back({vram_locs_[i + j].buf, {j * slot_bytes_, vram_locs_[i + j].off, slot_bytes_}});
                    vram_key_[i + j] = key;
                    vram_stamp_[i + j] = 1;
                    vram_ready_[i + j] = 1;
                    key_to_vram_[key] = (int)(i + j);
                }
                store.read_experts_batch(reqs, dsts);
                gpu.async_wait();
                std::memcpy(dma_stage_[bank]->map, read_tmp.data(), cnt * slot_bytes_);
                gpu.async_copies(dma_stage_[bank], copies);
                bank ^= 1;
            }
            gpu.async_wait();
        }

        // 6. Start low-overhead idle background warmer for Tier-2 plain DDR5 RAM (pauses instantly during forward()).
        if (has_usage && !ram_locs_.empty() && store.file_backed() && !std::getenv("QW_NO_BG_WARM")) {
            if (order.empty()) {
                order.resize((size_t)total_exps_);
                std::iota(order.begin(), order.end(), 0);
                const size_t top_n = std::min((size_t)total_exps_, vram_locs_.size() + ram_locs_.size());
                std::partial_sort(order.begin(), order.begin() + top_n, order.end(),
                                  [&](int a, int b) { return usage_[a] != usage_[b] ? usage_[a] > usage_[b] : a < b; });
            }
            const size_t start_k = std::min(vram_locs_.size(), order.size());
            const size_t end_k = std::min(start_k + ram_locs_.size(), order.size());
            bg_order_.reserve(end_k - start_k);
            for (size_t k = start_k; k < end_k; k++) {
                const int key = order[k];
                if (usage_[(size_t)key] > 0 && key_to_vram_[(size_t)key] < 0) bg_order_.push_back(key);
            }
            if (!bg_order_.empty()) {
                bg_thread_ = std::thread([this] { bg_warm_loop(); });
            }
        }

        std::fprintf(stderr,
                     "[ds41 3-tier] expert=%.2f MB | Tier-1 VRAM: %zu/%d slots (%.2f GB) | "
                     "Tier-2 DDR5 RAM: %zu slots (%.2f GB, cap %.1f/%.1f GB) | Tier-3 SSD: %s | stream wave=%d\n",
                     (double)slot_bytes_ / 1048576.0,
                     vram_locs_.size(), total_exps_, (double)(vram_locs_.size() * slot_bytes_) / (1024.0 * 1024.0 * 1024.0),
                     ram_locs_.size(), (double)(ram_locs_.size() * slot_bytes_) / (1024.0 * 1024.0 * 1024.0),
                     (double)rb.sys_cap_bytes / (1024.0 * 1024.0 * 1024.0),
                     (double)rb.total_phys / (1024.0 * 1024.0 * 1024.0),
                     store.file_backed() ? "NVMe file-backed" : "mmapped", wave_size_);
    }

    ~TieredExpertPool() {
        stop_bg_warmer();
        wait_promotions();
        save_usage_stats();
        free_plain_chunks(ram_host_chunks_);
        free_plain_chunks(overflow_host_chunks_);
    }

    void begin_forward() {
        if (!bg_thread_.joinable()) return;
        std::unique_lock<std::mutex> lk(bg_mu_);
        bg_paused_ = true;
        bg_idle_cv_.wait(lk, [&] { return !bg_working_; });
    }

    void end_forward() {
        if (!bg_thread_.joinable()) return;
        {
            std::lock_guard<std::mutex> lk(bg_mu_);
            bg_paused_ = false;
        }
        bg_cv_.notify_one();
    }

    void poll_promotions() {
        if (promote_in_flight_ && gpu_->async_done()) {
            for (int s : promote_pending_slots_) vram_ready_[(size_t)s] = 1;
            promote_pending_slots_.clear();
            promote_in_flight_ = false;
        }
    }

    void wait_promotions() {
        if (!promote_in_flight_) return;
        gpu_->async_wait();
        for (int s : promote_pending_slots_) vram_ready_[(size_t)s] = 1;
        promote_pending_slots_.clear();
        promote_in_flight_ = false;
    }

    int vram_slot(int layer, int expert) const {
        const int s = key_to_vram_[(size_t)(layer * c_->n_experts + expert)];
        return (s >= 0 && vram_ready_[(size_t)s]) ? s : -1;
    }
    const SlotLoc& vram_loc(int slot) const { return vram_locs_[(size_t)slot]; }
    const SlotLoc& stream_loc(int slot) const { return stream_locs_[(size_t)slot]; }
    Buf* dma_stage(int bank) const { return dma_stage_[bank % 3]; }
    size_t vram_capacity() const { return vram_locs_.size(); }
    size_t vram_resident() const {
        size_t n = 0;
        for (int k : vram_key_) if (k >= 0) n++;
        return n;
    }
    int wave_size() const { return wave_size_; }
    size_t slot_bytes() const { return slot_bytes_; }

    void touch_vram(int slot) {
        const int key = vram_key_[(size_t)slot];
        vram_stamp_[(size_t)slot] = ++clock_;
        if (key >= 0) usage_[(size_t)key]++;
        vram_hits_++;
    }

    // Partitions `exps` into Tier-2 RAM hits (`hit_idx`) and Tier-3 NVMe misses (`miss_idx`), allocating
    // Tier-2 RAM (usage-aware LFU+LRU) or overflow/direct-stage slots for misses without performing I/O yet.
    void prepare_host_wave(int layer, const std::vector<int>& exps, std::vector<SlotLoc>& out_locs,
                           std::vector<size_t>& hit_idx, std::vector<size_t>& miss_idx,
                           std::vector<std::pair<int, int>>& miss_reqs, std::vector<uint8_t*>& miss_dsts,
                           bool allow_evict_hot = true, uint8_t* direct_stage_base = nullptr) {
        out_locs.resize(exps.size());
        hit_idx.clear();
        miss_idx.clear();
        miss_reqs.clear();
        miss_dsts.clear();
        if (exps.empty()) return;

        ++clock_;
        for (size_t i = 0; i < exps.size(); i++) {
            const int key = layer * c_->n_experts + exps[i];
            usage_[(size_t)key]++;
            const int rs = key_to_ram_[(size_t)key];
            if (rs >= 0) {
                ram_stamp_[(size_t)rs] = clock_;
                out_locs[i] = ram_locs_[(size_t)rs];
                hit_idx.push_back(i);
                ram_hits_++;
            } else {
                miss_idx.push_back(i);
                ssd_misses_++;
            }
        }
        if (miss_idx.empty()) return;

        miss_reqs.reserve(miss_idx.size());
        miss_dsts.reserve(miss_idx.size());
        size_t ovf_used = 0;
        bool can_grow_ram = (ram_free_head_ < ram_locs_.size()) && ram_headroom_ok();

        for (size_t m = 0; m < miss_idx.size(); m++) {
            const size_t i = miss_idx[m];
            const int e = exps[i];
            const int key = layer * c_->n_experts + e;
            const uint64_t cand_use = usage_[(size_t)key];

            // Fast path: claim next never-used Tier-2 slot in O(1) while system RAM stays <= cap
            size_t victim = ram_locs_.size();
            if (can_grow_ram) {
                while (ram_free_head_ < ram_locs_.size() && ram_key_[ram_free_head_] >= 0) ram_free_head_++;
                if (ram_free_head_ < ram_locs_.size()) {
                    victim = ram_free_head_++;
                    if ((m & 7u) == 7u) can_grow_ram = ram_headroom_ok();
                } else {
                    can_grow_ram = false;
                }
            }
            if (victim >= ram_locs_.size() && !ram_locs_.empty()) {
                // Usage-aware LFU+LRU victim selection over already-committed Tier-2 slots
                // (protects hot decode experts from prefill flushes and never faults new pages past RAM cap!)
                uint64_t best_use = std::numeric_limits<uint64_t>::max();
                uint64_t best_stamp = std::numeric_limits<uint64_t>::max();
                for (size_t s = 0; s < ram_locs_.size(); s++) {
                    if (ram_key_[s] < 0 || ram_stamp_[s] >= clock_) continue;  // virgin or pinned by current wave
                    const uint64_t u = usage_[(size_t)ram_key_[s]];
                    if (u < best_use || (u == best_use && ram_stamp_[s] < best_stamp)) {
                        best_use = u;
                        best_stamp = ram_stamp_[s];
                        victim = s;
                        if (best_use <= 1 && best_stamp <= 1) break;
                    }
                }
                // During large prefill (allow_evict_hot=false), don't evict a hot decode expert for a cold 1-hit expert!
                if (!allow_evict_hot && victim < ram_locs_.size() && best_use >= cand_use)
                    victim = ram_locs_.size();
            }

            if (victim < ram_locs_.size()) {
                if (ram_key_[victim] >= 0) key_to_ram_[(size_t)ram_key_[victim]] = -1;
                ram_key_[victim] = key;
                ram_stamp_[victim] = clock_;
                key_to_ram_[(size_t)key] = (int)victim;
                out_locs[i] = ram_locs_[victim];
                miss_reqs.push_back({layer, e});
                miss_dsts.push_back(ram_locs_[victim].map);
            } else if (direct_stage_base) {
                // Direct-to-DMA-stage bypass: ReadFile writes straight into dma_stage_[bank] (zero memcpy!)
                uint8_t* dst = direct_stage_base + i * slot_bytes_;
                out_locs[i] = {nullptr, 0, 0, dst};
                miss_reqs.push_back({layer, e});
                miss_dsts.push_back(dst);
            } else {
                // Overflow / 0-RAM / prefill-bypass: stage into plain DDR5 overflow slots (zero WDDM overhead!)
                if (ovf_used >= overflow_locs_.size()) grow_overflow_slots(std::max<size_t>(16, ovf_used + 8));
                const SlotLoc& sl = overflow_locs_[ovf_used++];
                out_locs[i] = sl;
                miss_reqs.push_back({layer, e});
                miss_dsts.push_back(sl.map);
            }
        }
    }

    // Synchronous convenience wrapper (used by Path 2 prefill waves).
    void ensure_host_wave(int layer, const std::vector<int>& exps, std::vector<SlotLoc>& out_locs,
                          bool allow_evict_hot = true) {
        std::vector<size_t> hit_idx, miss_idx;
        std::vector<std::pair<int, int>> reqs;
        std::vector<uint8_t*> dsts;
        prepare_host_wave(layer, exps, out_locs, hit_idx, miss_idx, reqs, dsts, allow_evict_hot);
        if (!reqs.empty()) store_->read_experts_batch(reqs, dsts);
    }

    // Asynchronous non-blocking Tier-1 VRAM promotion: never stalls the main loop!
    // Copies up to MAX_PROMOTIONS_PER_LAYER hot experts from plain DDR5 RAM -> promote_stage_ -> VRAM via tqueue_.
    void maybe_promote_to_vram(int layer, const std::vector<int>& exps, const std::vector<SlotLoc>& locs) {
        if (vram_locs_.empty() || exps.empty()) return;
        poll_promotions();
        if (promote_in_flight_) return;  // previous async promotion still DMA'ing on tqueue_ -> zero stall!

        std::vector<std::pair<Buf*, VkBufferCopy>> copies;
        copies.reserve(MAX_PROMOTIONS_PER_LAYER);
        promote_pending_slots_.clear();
        int promoted = 0;
        for (size_t i = 0; i < exps.size() && promoted < MAX_PROMOTIONS_PER_LAYER; i++) {
            if (!locs[i].map) continue;
            const int key = layer * c_->n_experts + exps[i];
            if (key_to_vram_[(size_t)key] >= 0) continue;

            // Prefer empty VRAM slot; otherwise evict coldest ready VRAM slot whose usage is strictly lower
            size_t victim = vram_locs_.size();
            uint64_t min_use = std::numeric_limits<uint64_t>::max();
            uint64_t min_stamp = std::numeric_limits<uint64_t>::max();
            for (size_t s = 0; s < vram_locs_.size(); s++) {
                if (!vram_ready_[s]) continue;
                if (vram_key_[s] < 0) { victim = s; min_use = 0; break; }
                const uint64_t u = usage_[(size_t)vram_key_[s]];
                if (u < min_use || (u == min_use && vram_stamp_[s] < min_stamp)) {
                    min_use = u;
                    min_stamp = vram_stamp_[s];
                    victim = s;
                }
            }
            if (victim >= vram_locs_.size()) break;
            if (vram_key_[victim] >= 0 && usage_[(size_t)key] < min_use + 4) continue;

            if (vram_key_[victim] >= 0) key_to_vram_[(size_t)vram_key_[victim]] = -1;
            vram_key_[victim] = key;
            vram_stamp_[victim] = ++clock_;
            vram_ready_[victim] = 0;  // hidden from compute until async_done() signals!
            key_to_vram_[(size_t)key] = (int)victim;

            const VkDeviceSize stg_off = (VkDeviceSize)promoted * slot_bytes_;
            std::memcpy(promote_stage_->map + stg_off, locs[i].map, slot_bytes_);
            copies.push_back({vram_locs_[victim].buf, {stg_off, vram_locs_[victim].off, slot_bytes_}});
            promote_pending_slots_.push_back((int)victim);
            promoted++;
        }
        if (!copies.empty()) {
            promotions_ += copies.size();
            gpu_->async_copies(promote_stage_, copies);
            if (gpu_->copy_engine()) {
                promote_in_flight_ = true;
            } else {
                for (int s : promote_pending_slots_) vram_ready_[(size_t)s] = 1;
                promote_pending_slots_.clear();
            }
        }
    }

    uint64_t vram_hits() const { return vram_hits_; }
    uint64_t ram_hits() const { return ram_hits_; }
    uint64_t ssd_misses() const { return ssd_misses_; }
    uint64_t promotions() const { return promotions_; }
    void reset_counters() { vram_hits_ = ram_hits_ = ssd_misses_ = promotions_ = 0; }

private:
    struct PlainChunk { uint8_t* ptr = nullptr; size_t bytes = 0; };

    static uint8_t* alloc_plain_bytes(size_t bytes) {
#ifdef _WIN32
        return (uint8_t*)VirtualAlloc(nullptr, bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
#else
        return new (std::nothrow) uint8_t[bytes];
#endif
    }

    static void free_plain_chunks(std::vector<PlainChunk>& chunks) {
        for (auto& ch : chunks) {
            if (!ch.ptr) continue;
#ifdef _WIN32
            VirtualFree(ch.ptr, 0, MEM_RELEASE);
#else
            delete[] ch.ptr;
#endif
        }
        chunks.clear();
    }

    void alloc_plain_ram_chunks(size_t want_slots) {
        if (want_slots == 0) return;
        const size_t per_chunk = std::max<size_t>(1, (size_t)((1ull << 30) / slot_bytes_));
        size_t left = want_slots;
        ram_locs_.reserve(want_slots);
        while (left > 0) {
            size_t take = std::min(left, per_chunk);
            uint8_t* p = alloc_plain_bytes(take * slot_bytes_);
            while (!p && take > 1) {
                take /= 2;
                p = alloc_plain_bytes(take * slot_bytes_);
            }
            if (!p) break;
            ram_host_chunks_.push_back({p, take * slot_bytes_});
            for (size_t i = 0; i < take; i++)
                ram_locs_.push_back({nullptr, 0, 0, p + i * slot_bytes_});
            left -= take;
        }
    }

    void grow_overflow_slots(size_t target) {
        if (target <= overflow_locs_.size()) return;
        const size_t add = target - overflow_locs_.size();
        uint8_t* p = alloc_plain_bytes(add * slot_bytes_);
        if (!p) throw std::runtime_error("ds41: failed to allocate overflow host staging buffer");
        overflow_host_chunks_.push_back({p, add * slot_bytes_});
        for (size_t i = 0; i < add; i++)
            overflow_locs_.push_back({nullptr, 0, 0, p + i * slot_bytes_});
    }

    void alloc_vram_chunks(size_t want_slots) {
        if (want_slots == 0) return;
        const VkDeviceSize max_chunk = std::min<VkDeviceSize>(CHUNK, gpu_->max_buffer_size());
        const size_t per_chunk = std::max<size_t>(1, (size_t)(max_chunk / slot_bytes_));
        size_t left = want_slots;
        while (left > 0) {
            const size_t take = std::min(left, per_chunk);
            Buf* b = gpu_->create((VkDeviceSize)take * slot_bytes_, Mem::Device, /*may_fail=*/true);
            if (!b) {
                size_t t2 = take / 2;
                while (t2 > 0 && !b) {
                    b = gpu_->create((VkDeviceSize)t2 * slot_bytes_, Mem::Device, /*may_fail=*/true);
                    if (!b) t2 /= 2;
                }
                if (!b) break;
                vram_chunks_.push_back(b);
                for (size_t i = 0; i < t2; i++) {
                    const VkDeviceSize off = (VkDeviceSize)i * slot_bytes_;
                    vram_locs_.push_back({b, off, b->addr + off, nullptr});
                }
                left -= t2;
                break;
            }
            vram_chunks_.push_back(b);
            for (size_t i = 0; i < take; i++) {
                const VkDeviceSize off = (VkDeviceSize)i * slot_bytes_;
                vram_locs_.push_back({b, off, b->addr + off, nullptr});
            }
            left -= take;
        }
    }

    bool ram_headroom_ok(uint64_t extra_pad = 0) const {
        if (ram_min_free_bytes_ == 0) return true;
        const Ds41RamInfo info = ds41_query_ram();
        if (info.total_phys == 0) return true;
        return info.avail_phys > ram_min_free_bytes_ + extra_pad;
    }

    void bg_warm_loop() {
        size_t idx = 0;
        std::vector<std::pair<int, int>> reqs;
        std::vector<uint8_t*> dsts;
        std::vector<std::pair<int, size_t>> placed;
        while (idx < bg_order_.size()) {
            {
                std::unique_lock<std::mutex> lk(bg_mu_);
                bg_cv_.wait(lk, [&] { return bg_stop_ || !bg_paused_; });
                if (bg_stop_) return;
                bg_working_ = true;
            }
            const bool headroom = ram_headroom_ok(512ull << 20);
            reqs.clear(); dsts.clear(); placed.clear();
            while (headroom && idx < bg_order_.size() && reqs.size() < 8) {
                const int key = bg_order_[idx++];
                if (key_to_vram_[(size_t)key] >= 0 || key_to_ram_[(size_t)key] >= 0) continue;
                while (ram_free_head_ < ram_locs_.size() && ram_key_[ram_free_head_] >= 0) ram_free_head_++;
                if (ram_free_head_ >= ram_locs_.size()) break;
                const size_t slot = ram_free_head_++;
                reqs.push_back({key / c_->n_experts, key % c_->n_experts});
                dsts.push_back(ram_locs_[slot].map);
                placed.push_back({key, slot});
            }
            if (!reqs.empty()) {
                store_->read_experts_batch(reqs, dsts);
                for (auto [key, slot] : placed) {
                    ram_key_[slot] = key;
                    ram_stamp_[slot] = 1;
                    key_to_ram_[(size_t)key] = (int)slot;
                }
            }
            const bool done = !headroom || (ram_free_head_ >= ram_locs_.size() && placed.empty()) || idx >= bg_order_.size();
            {
                std::lock_guard<std::mutex> lk(bg_mu_);
                bg_working_ = false;
            }
            bg_idle_cv_.notify_all();
            if (done) break;
        }
    }

    void stop_bg_warmer() {
        if (!bg_thread_.joinable()) return;
        {
            std::lock_guard<std::mutex> lk(bg_mu_);
            bg_stop_ = true;
        }
        bg_cv_.notify_all();
        bg_thread_.join();
    }

    void load_usage_stats() {
        if (stats_path_.empty()) return;
        std::ifstream f(stats_path_, std::ios::binary);
        if (!f) return;
        uint32_t magic = 0, cnt = 0;
        f.read((char*)&magic, 4);
        f.read((char*)&cnt, 4);
        if (magic != 0x31345344u || (int)cnt != total_exps_) return;  // "DS41"
        f.read((char*)usage_.data(), (std::streamsize)(usage_.size() * sizeof(uint64_t)));
    }

    void save_usage_stats() {
        if (stats_path_.empty() || usage_.empty()) return;
        if (!std::any_of(usage_.begin(), usage_.end(), [](uint64_t u) { return u > 0; })) return;
        std::ofstream f(stats_path_, std::ios::binary | std::ios::trunc);
        if (!f) return;
        const uint32_t magic = 0x31345344u, cnt = (uint32_t)total_exps_;
        f.write((const char*)&magic, 4);
        f.write((const char*)&cnt, 4);
        f.write((const char*)usage_.data(), (std::streamsize)(usage_.size() * sizeof(uint64_t)));
    }

    Gpu* gpu_ = nullptr;
    const Ds41Config* c_ = nullptr;
    const Ds41ExpertStore* store_ = nullptr;
    std::string stats_path_;
    size_t slot_bytes_ = 0;
    int total_exps_ = 0;
    int wave_size_ = 8;
    uint64_t clock_ = 1;
    uint64_t vram_hits_ = 0, ram_hits_ = 0, ssd_misses_ = 0, promotions_ = 0;

    std::vector<Buf*> vram_chunks_;
    std::vector<PlainChunk> ram_host_chunks_, overflow_host_chunks_;
    Buf* stream_buf_ = nullptr;
    Buf* dma_stage_[3] = {nullptr, nullptr, nullptr};
    Buf* promote_stage_ = nullptr;
    std::vector<SlotLoc> vram_locs_, ram_locs_, stream_locs_, overflow_locs_;
    std::vector<int> vram_key_, ram_key_, key_to_vram_, key_to_ram_;
    std::vector<uint8_t> vram_ready_;
    std::vector<uint64_t> vram_stamp_, ram_stamp_, usage_;
    size_t ram_free_head_ = 0;
    uint64_t ram_min_free_bytes_ = 0;

    // Async promotion state
    bool promote_in_flight_ = false;
    std::vector<int> promote_pending_slots_;

    // Background idle Tier-2 warmer
    std::vector<int> bg_order_;
    std::thread bg_thread_;
    std::mutex bg_mu_;
    std::condition_variable bg_cv_, bg_idle_cv_;
    bool bg_stop_ = false, bg_paused_ = false, bg_working_ = false;
};

class Ds41Vulkan final : public Backend {
public:
    Ds41Vulkan(const Ds41Config& c, const Ds41Weights& w, int max_ctx, const Ds41Options& opt)
        : c_(c), w_(w), max_ctx_(max_ctx), opt_(opt), arena_(gpu_), up_(gpu_),
          cpu_(ds41_expert_threads(opt.vk.threads)) {
        if (c.head_dim > 512 || c.head_dim % 32 != 0 || c.idx_dim > 256 || c.n_experts > 1024 || c.hc > 8)
            throw std::runtime_error("ds41 vulkan: unsupported model dimensions");

        use_dp4a_ = gpu_.dp4a() && (std::getenv("QW_DP4A") != nullptr);
        hybrid_max_ = ds41_hybrid_max();
        by_exp_.resize((size_t)c.n_experts);
        vram_exps_.reserve((size_t)c.n_experts);
        host_exps_.reserve((size_t)c.n_experts);

        sys_free0_ = qw_system_free_vram(gpu_.device_name());
        upload_dense_weights();
        alloc_kv_and_state();

        const size_t engram_mb = opt.engram_cache_mb > 0 ? opt.engram_cache_mb : 512;
        engram_reader_.init(c_, w_, engram_mb, std::min(cpu_.size(), 16), opt.force_file_io);
        expert_store_.init(c_, w_, std::min(cpu_.size(), 16), opt.force_file_io);
        pool_.init(gpu_, c_, w_, expert_store_, opt_, sys_free0_);
        prof_enabled_ = std::getenv("QW_DS41_PROFILE") != nullptr;
    }

    ~Ds41Vulkan() override {
        if (prof_enabled_) print_profile();
    }

    void reset() override {
        engram_reader_.wait_async();
        pos_ = 0;
        history_.clear();
        gpu_.begin();
        for (Buf* b : win_kv_) gpu_.fill_zero(b);
        for (Buf* b : partial_kv_) if (b) gpu_.fill_zero(b);
        for (Buf* b : partial_sc_) if (b) gpu_.fill_zero(b);
        gpu_.barrier();
        gpu_.submit_wait();
    }

    int pos() const override { return pos_; }
    int max_ctx() const override { return max_ctx_; }
    const char* name() const override { return "vulkan 3-tier (deepseek41)"; }

    void save_state() override {
        snap_pos_ = pos_;
        snap_history_ = history_;
        snap_win_.resize((size_t)c_.n_layers);
        snap_pk_.resize((size_t)c_.n_layers);
        snap_ps_.resize((size_t)c_.n_layers);
        const size_t wb = (size_t)c_.window_size * c_.head_dim * 2;
        const size_t pb = (size_t)c_.head_dim * 4;
        Buf* tmp = gpu_.create(std::max(wb, pb), Mem::HostRead);
        for (int l = 0; l < c_.n_layers; l++) {
            gpu_.begin();
            gpu_.copy(win_kv_[l], 0, tmp, 0, wb);
            gpu_.barrier();
            gpu_.submit_wait();
            snap_win_[l].assign(tmp->map, tmp->map + wb);
            if (partial_kv_[l]) {
                gpu_.begin();
                gpu_.copy(partial_kv_[l], 0, tmp, 0, pb);
                gpu_.barrier();
                gpu_.submit_wait();
                snap_pk_[l].assign(tmp->map, tmp->map + pb);
                gpu_.begin();
                gpu_.copy(partial_sc_[l], 0, tmp, 0, pb);
                gpu_.barrier();
                gpu_.submit_wait();
                snap_ps_[l].assign(tmp->map, tmp->map + pb);
            }
        }
        gpu_.destroy(tmp);
    }

    void restore_state() override {
        pos_ = snap_pos_;
        history_ = snap_history_;
        const size_t wb = (size_t)c_.window_size * c_.head_dim * 2;
        const size_t pb = (size_t)c_.head_dim * 4;
        for (int l = 0; l < c_.n_layers; l++) {
            if (!snap_win_[l].empty()) up_.put({win_kv_[l], 0}, snap_win_[l].data(), wb);
            if (partial_kv_[l] && !snap_pk_[l].empty()) {
                up_.put({partial_kv_[l], 0}, snap_pk_[l].data(), pb);
                up_.put({partial_sc_[l], 0}, snap_ps_[l].data(), pb);
            }
        }
        up_.flush();
    }

    bool cache_stats(CacheStats& s) const override {
        s.hits = pool_.vram_hits() + pool_.ram_hits();
        s.misses = pool_.ssd_misses();
        s.cached = pool_.vram_resident();
        s.experts = (unsigned long long)c_.n_layers * (unsigned long long)c_.n_experts;
        return true;
    }

    void forward(const int* tokens, int n, float* logits) override {
        if (n <= 0) return;
        if (pos_ + n > max_ctx_) throw std::runtime_error("ds41 vulkan: context length exceeded");

        struct FwdGuard {
            TieredExpertPool& p;
            explicit FwdGuard(TieredExpertPool& pool) : p(pool) { p.begin_forward(); }
            ~FwdGuard() { p.end_forward(); }
        } guard(pool_);

        for (int off = 0; off < n; off += CHUNK_MAX) {
            const int nc = std::min(CHUNK_MAX, n - off);
            const bool want_logits = (off + nc == n) && (logits != nullptr);
            forward_chunk(tokens + off, nc, want_logits ? logits : nullptr);
        }
    }

private:
    Ptr up_f32(const std::vector<float>& v) {
        const VkDeviceSize sz = (VkDeviceSize)v.size() * 4;
        Ptr p = arena_.alloc(sz);
        up_.put(p, v.data(), sz);
        return p;
    }

    GM up_mat(const gq::GMat& m, bool force_f32 = false) {
        GM g;
        g.rows = m.rows;
        g.cols = m.cols;
        if (!force_f32 && m.type == GType::Q8_0) {
            g.q8 = true;
            const VkDeviceSize wbytes = (VkDeviceSize)m.rows * m.cols;
            const VkDeviceSize sbytes = (VkDeviceSize)m.rows * (m.cols / 32) * 4;
            g.w = arena_.alloc(wbytes);
            g.s = arena_.alloc(sbytes);
            // Unpack in row chunks so staging buffer stays bounded
            std::vector<uint8_t> wb;
            std::vector<float> sb;
            const int rchunk = std::max(1, (int)((32ull << 20) / std::max<size_t>(1, (size_t)m.cols)));
            for (int r0 = 0; r0 < m.rows; r0 += rchunk) {
                const int nr = std::min(rchunk, m.rows - r0);
                wb.resize((size_t)nr * m.cols);
                sb.resize((size_t)nr * (m.cols / 32));
                for (int i = 0; i < nr; i++)
                    unpack_q8_row(m.row(r0 + i), m.cols, wb.data() + (size_t)i * m.cols,
                                  sb.data() + (size_t)i * (m.cols / 32));
                up_.put({g.w.b, g.w.off + (VkDeviceSize)r0 * m.cols}, wb.data(), (VkDeviceSize)nr * m.cols);
                up_.put({g.s.b, g.s.off + (VkDeviceSize)r0 * (m.cols / 32) * 4}, sb.data(),
                        (VkDeviceSize)nr * (m.cols / 32) * 4);
            }
            return g;
        }
        g.q8 = false;
        const VkDeviceSize sz = (VkDeviceSize)m.rows * m.cols * 4;
        g.w = arena_.alloc(sz);
        if (m.type == GType::F32) {
            up_.put(g.w, m.data, sz);
        } else {
            std::vector<float> row((size_t)m.cols);
            for (int r = 0; r < m.rows; r++) {
                gq::dequant_row(m.type, m.row(r), m.cols, row.data());
                up_.put({g.w.b, g.w.off + (VkDeviceSize)r * m.cols * 4}, row.data(), (VkDeviceSize)m.cols * 4);
            }
        }
        return g;
    }

    void upload_dense_weights() {
        auto t0 = std::chrono::steady_clock::now();
        output_norm_ = up_f32(w_.output_norm);
        output_ = up_mat(w_.output);

        L_.resize((size_t)c_.n_layers);
        for (int l = 0; l < c_.n_layers; l++) {
            const Ds41Layer& src = w_.layers[l];
            GDs41Layer& dst = L_[l];
            dst.hc_attn_fn = up_mat(src.hc_attn_fn, true);
            dst.hc_attn_base = up_f32(src.hc_attn_base);
            dst.hc_attn_scale = up_f32(src.hc_attn_scale);
            dst.hc_ffn_fn = up_mat(src.hc_ffn_fn, true);
            dst.hc_ffn_base = up_f32(src.hc_ffn_base);
            dst.hc_ffn_scale = up_f32(src.hc_ffn_scale);

            if (c_.engram_idx_of[l] >= 0) {
                dst.engram_kv = up_mat(src.engram_kv);
                dst.engram_gate = up_f32(src.engram_gate);
            }

            dst.attn_norm = up_f32(src.attn_norm);
            dst.attn_q_a_norm = up_f32(src.attn_q_a_norm);
            dst.attn_kv_norm = up_f32(src.attn_kv_norm);
            dst.attn_sinks = up_f32(src.attn_sinks);
            dst.wq_a = up_mat(src.wq_a);
            dst.wq_b = up_mat(src.wq_b);
            dst.wkv = up_mat(src.wkv);
            dst.wo_b = up_mat(src.wo_b);

            // Upload wo_a contiguously once, then create zero-copy per-group views for fallback/prefill
            dst.wo_a_all = up_mat(src.wo_a);
            dst.wo_a.resize((size_t)c_.o_groups);
            for (int g = 0; g < c_.o_groups; g++) {
                GM& sub = dst.wo_a[g];
                sub.rows = c_.o_lora_rank;
                sub.cols = c_.o_group_in();
                sub.q8 = dst.wo_a_all.q8;
                if (sub.q8) {
                    sub.w = {dst.wo_a_all.w.b, dst.wo_a_all.w.off + (VkDeviceSize)g * sub.rows * sub.cols};
                    sub.s = {dst.wo_a_all.s.b, dst.wo_a_all.s.off + (VkDeviceSize)g * sub.rows * (sub.cols / 32) * 4};
                } else {
                    sub.w = {dst.wo_a_all.w.b, dst.wo_a_all.w.off + (VkDeviceSize)g * sub.rows * sub.cols * 4};
                }
            }

            if (c_.kv_src[l] == l) {
                dst.comp_wkv = up_mat(src.comp_wkv);
                dst.comp_norm = up_f32(src.comp_norm);
                if (c_.compress_ratios[l] > 1) dst.comp_wgate = up_mat(src.comp_wgate);
                dst.idx_k = up_mat(src.idx_k);
                dst.idx_k_norm = up_f32(src.idx_k_norm);
            }
            if (c_.topk_src[l] == l) {
                dst.idx_q_b = up_mat(src.idx_q_b);
                dst.idx_proj = up_mat(src.idx_proj);
            }

            dst.ffn_norm = up_f32(src.ffn_norm);
            dst.exp_bias = up_f32(src.exp_bias);
            dst.router = up_mat(src.router, true);
            dst.sh_gate = up_mat(src.sh_gate);
            dst.sh_up = up_mat(src.sh_up);
            dst.sh_down = up_mat(src.sh_down);
        }

        std::vector<float> wr, cr;
        build_rope_interleaved(max_ctx_, c_.rope_dim, c_.rope_theta, 0, 1.0f, 0.0f, 0.0f, wr);
        build_rope_interleaved(max_ctx_, c_.rope_dim, c_.compress_rope_theta, c_.rope_orig_ctx,
                               c_.rope_factor, c_.yarn_beta_fast, c_.yarn_beta_slow, cr);
        win_rope_ = up_f32(wr);
        comp_rope_ = up_f32(cr);
        up_.flush();

        const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "[ds41 vulkan] dense weights uploaded (%.2f GB VRAM) in %.2fs\n",
                     (double)gpu_.allocated_device() / (1024.0 * 1024.0 * 1024.0), dt);
    }

    void alloc_kv_and_state() {
        const int H = c_.hidden, HC = c_.hc, HCD = c_.hc_dim(), HD = c_.head_dim;
        const int NH = c_.n_heads, QLR = c_.q_lora_rank, MI = c_.moe_inter;
        const int OG = c_.o_groups, OLR = c_.o_lora_rank, NE = c_.n_experts, TK = c_.top_k;
        const int N = CHUNK_MAX;

        // KV caches (FP16)
        win_kv_.resize((size_t)c_.n_layers, nullptr);
        comp_kv_.resize((size_t)c_.n_layers, nullptr);
        idx_k_cache_.resize((size_t)c_.n_layers, nullptr);
        partial_kv_.resize((size_t)c_.n_layers, nullptr);
        partial_sc_.resize((size_t)c_.n_layers, nullptr);

        for (int l = 0; l < c_.n_layers; l++) {
            win_kv_[l] = gpu_.create((VkDeviceSize)c_.window_size * HD * 2, Mem::Device);
            if (c_.kv_src[l] == l) {
                const int r = c_.compress_ratios[l];
                const VkDeviceSize max_comp = (VkDeviceSize)(max_ctx_ / r + 2);
                comp_kv_[l] = gpu_.create(max_comp * HD * 2, Mem::Device);
                idx_k_cache_[l] = gpu_.create(max_comp * c_.idx_dim * 2, Mem::Device);
                if (r > 1) {
                    partial_kv_[l] = gpu_.create((VkDeviceSize)HD * 4, Mem::Device);
                    partial_sc_[l] = gpu_.create((VkDeviceSize)HD * 4, Mem::Device);
                }
            }
        }

        // Core activation buffers
        h_ = gpu_.create((VkDeviceSize)N * HCD * 4, Mem::Device);
        res_ = gpu_.create((VkDeviceSize)N * HCD * 4, Mem::Device);
        hc_norm_ = gpu_.create((VkDeviceSize)N * HCD * 4, Mem::Device);
        hc_raw_ = gpu_.create((VkDeviceSize)N * c_.hc_mix_dim() * 4, Mem::Device);
        pre_prev_ = gpu_.create((VkDeviceSize)N * HC * 4, Mem::Device);
        attn_pre_ = gpu_.create((VkDeviceSize)N * HC * 4, Mem::Device);
        post_ = gpu_.create((VkDeviceSize)N * HC * 4, Mem::Device);
        comb_ = gpu_.create((VkDeviceSize)N * HC * HC * 4, Mem::Device);
        sub_in_ = gpu_.create((VkDeviceSize)N * H * 4, Mem::Device);
        sub_out_ = gpu_.create((VkDeviceSize)N * H * 4, Mem::Device);

        // Engram buffers
        if (!c_.engram_layers.empty()) {
            const VkDeviceSize er_sz = (VkDeviceSize)N * c_.engram_in_dim() * 4;
            engram_rows_gpu_ = gpu_.create(er_sz, Mem::Device);
            engram_kv_out_ = gpu_.create((VkDeviceSize)N * (HC + 1) * H * 4, Mem::Device);
            engram_host_up_ = gpu_.create(er_sz, Mem::HostUpload);
            engram_host_buf_.resize((size_t)N * c_.engram_in_dim());
        }

        // Attention buffers
        qr_ = gpu_.create((VkDeviceSize)N * QLR * 4, Mem::Device);
        q_ = gpu_.create((VkDeviceSize)N * NH * HD * 4, Mem::Device);
        kv_cur_ = gpu_.create((VkDeviceSize)N * HD * 4, Mem::Device);
        win_buf_ = gpu_.create((VkDeviceSize)(c_.window_size + N) * HD * 2, Mem::Device);
        oa_in_ = gpu_.create((VkDeviceSize)N * NH * HD * 4, Mem::Device);
        oa_cat_ = gpu_.create((VkDeviceSize)N * OG * OLR * 4, Mem::Device);

        // Compressor + Indexer buffers
        comp_raw_kv_ = gpu_.create((VkDeviceSize)N * HD * 4, Mem::Device);
        comp_raw_sc_ = gpu_.create((VkDeviceSize)N * HD * 4, Mem::Device);
        comp_latents_ = gpu_.create((VkDeviceSize)N * HD * 4, Mem::Device);
        idx_k_new_ = gpu_.create((VkDeviceSize)N * c_.idx_dim * 4, Mem::Device);
        idx_q_ = gpu_.create((VkDeviceSize)N * c_.idx_heads * c_.idx_dim * 4, Mem::Device);
        idx_w_ = gpu_.create((VkDeviceSize)N * c_.idx_heads * 4, Mem::Device);
        const VkDeviceSize max_scores = (VkDeviceSize)N * std::max(1, max_ctx_) * 4;
        // Allocate indexer score buffer dynamically on demand if max_ctx is huge (> 32k)
        idx_scores_cap_ = std::min<VkDeviceSize>(max_scores, 64ull << 20);
        idx_scores_ = gpu_.create(std::max<VkDeviceSize>(idx_scores_cap_, 4096), Mem::Device);
        const int max_blks = c_.cand_block_size > 0 ? (max_ctx_ / c_.cand_block_size + 2) : 1;
        cand_words_max_ = (max_blks + 31) / 32;
        cand_bits_ = gpu_.create((VkDeviceSize)N * std::max(1, cand_words_max_) * 4, Mem::Device);
        blk_scratch_ = gpu_.create((VkDeviceSize)N * std::max(1, max_blks) * 4, Mem::Device);
        topk_idxs_ = gpu_.create((VkDeviceSize)N * std::max(1, c_.idx_topk) * 4, Mem::Device);

        // MoE buffers
        router_logits_ = gpu_.create((VkDeviceSize)N * NE * 4, Mem::Device);
        sel_ = gpu_.create((VkDeviceSize)N * TK * 4, Mem::Device);
        selw_ = gpu_.create((VkDeviceSize)N * TK * 4, Mem::Device);
        sh_g_ = gpu_.create((VkDeviceSize)N * MI * 4, Mem::Device);
        sh_u_ = gpu_.create((VkDeviceSize)N * MI * 4, Mem::Device);
        sh_y_ = gpu_.create((VkDeviceSize)N * H * 4, Mem::Device);

        const size_t max_rows = (size_t)N * TK;
        ex_mid_ = gpu_.create((VkDeviceSize)max_rows * MI * 4, Mem::Device);
        ex_ey_ = gpu_.create((VkDeviceSize)max_rows * H * 4, Mem::Device);
        ex_cy_ = gpu_.create((VkDeviceSize)N * H * 4, Mem::Device);
        row_ids_ = gpu_.create((VkDeviceSize)max_rows * 4, Mem::Device);
        ex_entries_ = gpu_.create((VkDeviceSize)(max_rows + NE) * sizeof(ExpertEntry), Mem::HostUpload);
        ex_toks_ = gpu_.create((VkDeviceSize)max_rows * 4, Mem::HostUpload);

        // MMQ INT8 activation quantization buffers (for Tensor Core prefill experts)
        if (gpu_.coop_i8()) {
            mmq_xq_ = gpu_.create((VkDeviceSize)N * H, Mem::Device);
            mmq_xmeta_ = gpu_.create((VkDeviceSize)N * (H / 32) * 8, Mem::Device);
            mmq_midq_ = gpu_.create((VkDeviceSize)max_rows * MI, Mem::Device);
            mmq_midmeta_ = gpu_.create((VkDeviceSize)max_rows * (MI / 32) * 8, Mem::Device);
        }

        // DP4A Q8_1 activation scratch buffers (< 1 MB total VRAM for fast decode!)
        if (use_dp4a_) {
            const size_t max_xq = std::max<size_t>({
                (size_t)NT * H,
                (size_t)NT * OG * c_.o_group_in(),
                (size_t)NT * OG * OLR,
                (size_t)NT * QLR,
                (size_t)NT * MI,
                (size_t)NT * std::max(1, c_.engram_in_dim()),
                (size_t)NT * HD
            });
            dp4a_xq_ = gpu_.create(align256(max_xq), Mem::Device);
            dp4a_xs_ = gpu_.create(align256((max_xq / 32 + 1) * 4), Mem::Device);
            dp4a_ex_xq_ = gpu_.create(align256((size_t)DECODE_HYBRID_MAX * H), Mem::Device);
            dp4a_ex_xs_ = gpu_.create(align256((size_t)DECODE_HYBRID_MAX * (H / 32) * 4), Mem::Device);
            dp4a_mid_xq_ = gpu_.create(align256((size_t)DECODE_HYBRID_MAX * TK * MI), Mem::Device);
            dp4a_mid_xs_ = gpu_.create(align256((size_t)DECODE_HYBRID_MAX * TK * (MI / 32) * 4), Mem::Device);
        }

        // Host staging / readback buffers
        emb_up_ = gpu_.create((VkDeviceSize)N * H * 4, Mem::HostUpload);
        cy_up_ = gpu_.create((VkDeviceSize)N * H * 4, Mem::HostUpload);
        row_ids_up_ = gpu_.create((VkDeviceSize)max_rows * 4, Mem::HostUpload);
        route_rb_ = gpu_.create((VkDeviceSize)N * TK * 8 + (VkDeviceSize)DECODE_HYBRID_MAX * H * 4, Mem::HostRead);
        logits_dev_ = gpu_.create((VkDeviceSize)c_.vocab * 4, Mem::Device);
        logits_rb_ = gpu_.create((VkDeviceSize)c_.vocab * 4, Mem::HostRead);

        // Zero persistent caches
        gpu_.begin();
        for (Buf* b : win_kv_) gpu_.fill_zero(b);
        for (Buf* b : partial_kv_) if (b) gpu_.fill_zero(b);
        for (Buf* b : partial_sc_) if (b) gpu_.fill_zero(b);
        gpu_.barrier();
        gpu_.submit_wait();
    }

    void ensure_idx_scores(int n, int n_comp) {
        const VkDeviceSize need = (VkDeviceSize)n * std::max(1, n_comp) * 4;
        if (need <= idx_scores_cap_) return;
        gpu_.destroy(idx_scores_);
        idx_scores_cap_ = align256(need);
        idx_scores_ = gpu_.create(idx_scores_cap_, Mem::Device);
    }

    void quant_x(uint64_t x, Buf* xq, Buf* xs, int n, int cols, uint32_t x_stride = 0) {
        const uint32_t xs_in = x_stride ? x_stride : (uint32_t)cols;
        const uint32_t nblk = (uint32_t)(cols / 32);
        gpu_.dispatch("q4_quant_x", PcQuantX{x, xq->addr, xs->addr, (uint32_t)cols, xs_in, (uint32_t)n},
                      groups(nblk, 8), (uint32_t)n);
    }

    void dense_mm_dp4a(const GM& m, Buf* xq, Buf* xs, uint64_t y, int n, uint32_t y_stride = 0) {
        const uint32_t ys = y_stride ? y_stride : (uint32_t)m.rows;
        PcMatDp4a pc{m.w.addr(), m.s.addr(), 0, 0, xq->addr, xs->addr, y,
                     (uint32_t)m.rows, (uint32_t)m.cols, (uint32_t)n, ys, 0, 0.0f};
        if (m.rows <= WIDE_ROWS && m.cols >= 2048) {
            gpu_.dispatch(n == 1 ? "q4_matmul_wide_dp4a_d1" : "q4_matmul_wide_dp4a", pc, (uint32_t)m.rows);
        } else {
            gpu_.dispatch(n == 1 ? "q4_matmul_dp4a_d1" : "q4_matmul_dp4a", pc, groups((uint32_t)m.rows, 8));
        }
    }

    void dense_mm(const GM& m, uint64_t x, uint64_t y, int n, uint32_t x_stride = 0, uint32_t y_stride = 0) {
        const uint32_t xs = x_stride ? x_stride : (uint32_t)m.cols;
        const uint32_t ys = y_stride ? y_stride : (uint32_t)m.rows;
        if (use_dp4a_ && n <= NT && m.q8 && (m.cols % 32 == 0)) {
            quant_x(x, dp4a_xq_, dp4a_xs_, n, m.cols, xs);
            gpu_.compute_barrier();
            dense_mm_dp4a(m, dp4a_xq_, dp4a_xs_, y, n, ys);
            return;
        }
        PcMat pc{m.w.addr(), m.s.addr(), 0, 0, x, y, (uint32_t)m.rows, (uint32_t)m.cols, (uint32_t)n, xs, ys, 0, 0.0f};
        if (n == 1 && m.q8 && (m.cols % 32 == 0) && xs == (uint32_t)m.cols && ys == (uint32_t)m.rows) {
            if (m.rows <= WIDE_ROWS && m.cols >= 2048)
                gpu_.dispatch("ds41_q8_wide_d1", pc, (uint32_t)m.rows);
            else
                gpu_.dispatch("ds41_q8_d1", pc, groups((uint32_t)m.rows, 8));
            return;
        }
        if (n == 1 && !m.q8 && m.rows <= WIDE_ROWS && m.cols >= 2048 && (m.cols % 4 == 0) &&
            xs == (uint32_t)m.cols && ys == (uint32_t)m.rows) {
            gpu_.dispatch("ds41_f32_wide_d1", pc, (uint32_t)m.rows);
            return;
        }
        if (n > NT && gpu_.coop() && (m.rows % 64 == 0) && (m.cols % 32 == 0)) {
            gpu_.dispatch(m.q8 ? "q4_gemm_coop_q8" : "q4_gemm_coop_f32", pc,
                          groups((uint32_t)m.rows, 64), groups((uint32_t)n, 64));
        } else if (n <= NT && m.rows <= WIDE_ROWS && m.cols >= 2048) {
            gpu_.dispatch(m.q8 ? "q4_matmul_wide_q8" : "q4_matmul_wide_f32", pc,
                          (uint32_t)m.rows, groups((uint32_t)n, NT));
        } else {
            gpu_.dispatch(m.q8 ? "q4_matmul_q8" : "q4_matmul_f32", pc,
                          groups((uint32_t)m.rows, 8), groups((uint32_t)n, NT));
        }
    }

    void record_hc_mixes(const GDs41Layer& L, bool is_attn, int n, uint64_t pre_out) {
        const uint32_t hc_dim = (uint32_t)c_.hc_dim();
        gpu_.dispatch("ds41_rmsnorm", PcRmsNorm{h_->addr, 0, hc_norm_->addr, hc_dim, c_.rms_eps}, (uint32_t)n);
        gpu_.compute_barrier();
        dense_mm(is_attn ? L.hc_attn_fn : L.hc_ffn_fn, hc_norm_->addr, hc_raw_->addr, n);
        gpu_.compute_barrier();
        gpu_.dispatch("ds41_hc_sinkhorn",
                      PcSinkhorn{hc_raw_->addr,
                                 (is_attn ? L.hc_attn_scale : L.hc_ffn_scale).addr(),
                                 (is_attn ? L.hc_attn_base : L.hc_ffn_base).addr(),
                                 pre_out, post_->addr, comb_->addr,
                                 (uint32_t)n, (uint32_t)c_.hc, (uint32_t)c_.hc_sinkhorn_iters, c_.hc_eps},
                      groups((uint32_t)n, 256));
    }

    void record_attention(int l, int pos0, int n) {
        const GDs41Layer& L = L_[l];
        const int NH = c_.n_heads, HD = c_.head_dim, RD = c_.rope_dim, QLR = c_.q_lora_rank;
        const int ratio = c_.compress_ratios[l];
        const int kv_s = c_.kv_src[l], idx_s = c_.topk_src[l];
        const uint64_t rope_addr = (ratio > 0 ? comp_rope_ : win_rope_).addr();
        const int n_prev = std::min(pos0, c_.window_size - 1);
        const int n_comp = ratio > 0 ? (pos0 + n) / ratio : 0;

        // 1. qr = wq_a(x), kv = wkv(x), and optionally comp_wkv / comp_wgate / idx_proj
        const bool can_dp4a_in = use_dp4a_ && n <= NT && (c_.hidden % 32 == 0);
        if (can_dp4a_in) {
            quant_x(sub_in_->addr, dp4a_xq_, dp4a_xs_, n, c_.hidden);
            gpu_.compute_barrier();
        }
        auto mm_in = [&](const GM& m, uint64_t y) {
            if (can_dp4a_in && m.q8) dense_mm_dp4a(m, dp4a_xq_, dp4a_xs_, y, n);
            else dense_mm(m, sub_in_->addr, y, n);
        };
        mm_in(L.wq_a, qr_->addr);
        mm_in(L.wkv, kv_cur_->addr);
        if (kv_s == l) {
            mm_in(L.comp_wkv, comp_raw_kv_->addr);
            if (ratio > 1) mm_in(L.comp_wgate, comp_raw_sc_->addr);
        }
        if (idx_s == l && n_comp > 0) mm_in(L.idx_proj, idx_w_->addr);
        gpu_.compute_barrier();

        // 2. Norms + kv RoPE
        gpu_.dispatch("ds41_rmsnorm", PcRmsNorm{qr_->addr, L.attn_q_a_norm.addr(), qr_->addr, (uint32_t)QLR, c_.rms_eps}, (uint32_t)n);
        gpu_.dispatch("ds41_rmsnorm", PcRmsNorm{kv_cur_->addr, L.attn_kv_norm.addr(), kv_cur_->addr, (uint32_t)HD, c_.rms_eps}, (uint32_t)n);
        gpu_.compute_barrier();

        gpu_.dispatch("ds41_rope", PcRope{kv_cur_->addr, rope_addr, (uint32_t)n, 1u, (uint32_t)HD, (uint32_t)RD, (uint32_t)pos0, 1u, 0u},
                      groups((uint32_t)(n * (RD / 2)), 256));
        const bool can_dp4a_qr = use_dp4a_ && n <= NT && (QLR % 32 == 0) &&
                                 (L.wq_b.q8 || (idx_s == l && n_comp > 0 && L.idx_q_b.q8));
        if (can_dp4a_qr) {
            quant_x(qr_->addr, dp4a_xq_, dp4a_xs_, n, QLR);
            gpu_.compute_barrier();
            if (L.wq_b.q8) dense_mm_dp4a(L.wq_b, dp4a_xq_, dp4a_xs_, q_->addr, n);
            else dense_mm(L.wq_b, qr_->addr, q_->addr, n);
            if (idx_s == l && n_comp > 0) {
                if (L.idx_q_b.q8) dense_mm_dp4a(L.idx_q_b, dp4a_xq_, dp4a_xs_, idx_q_->addr, n);
                else dense_mm(L.idx_q_b, qr_->addr, idx_q_->addr, n);
            }
        } else {
            dense_mm(L.wq_b, qr_->addr, q_->addr, n);
            if (idx_s == l && n_comp > 0) dense_mm(L.idx_q_b, qr_->addr, idx_q_->addr, n);
        }
        gpu_.compute_barrier();

        // 3. RoPE Q + pack sliding window FP16
        gpu_.dispatch("ds41_rope", PcRope{q_->addr, rope_addr, (uint32_t)n, (uint32_t)NH, (uint32_t)HD, (uint32_t)RD, (uint32_t)pos0, 1u, 0u},
                      groups((uint32_t)(n * NH * (RD / 2)), 256));
        gpu_.dispatch("ds41_win_kv_pack",
                      PcWinPack{win_kv_[l]->addr, kv_cur_->addr, win_buf_->addr,
                                (uint32_t)pos0, (uint32_t)n, (uint32_t)n_prev, (uint32_t)c_.window_size, (uint32_t)HD, 0u},
                      groups((uint32_t)((n_prev + n) * (HD / 2)), 256));
        gpu_.compute_barrier();
        const uint32_t n_upd = (uint32_t)std::min(n, c_.window_size);
        gpu_.dispatch("ds41_win_kv_pack",
                      PcWinPack{win_kv_[l]->addr, kv_cur_->addr, win_buf_->addr,
                                (uint32_t)pos0, (uint32_t)n, (uint32_t)n_prev, (uint32_t)c_.window_size, (uint32_t)HD, 1u},
                      groups(n_upd * (uint32_t)(HD / 2), 256));

        // 4. Compressor (kv_src == l)
        if (ratio > 0 && kv_s == l) {
            const int g_start = pos0 / ratio;
            const int g_end = (pos0 + n) / ratio;
            const int n_new = g_end - g_start;
            if (ratio == 1) {
                if (n_new > 0)
                    gpu_.dispatch("ds41_rmsnorm",
                                  PcRmsNorm{comp_raw_kv_->addr, L.comp_norm.addr(), comp_latents_->addr, (uint32_t)HD, c_.rms_eps},
                                  (uint32_t)n_new);
            } else {
                // ratio == 2: run even if n_new == 0 so wg 0 persists the odd boundary token!
                gpu_.dispatch("ds41_comp_pool",
                              PcCompPool{comp_raw_kv_->addr, comp_raw_sc_->addr, partial_kv_[l]->addr, partial_sc_[l]->addr,
                                         L.comp_norm.addr(), comp_latents_->addr,
                                         (uint32_t)pos0, (uint32_t)n, (uint32_t)n_new, (uint32_t)HD, c_.rms_eps},
                              (uint32_t)std::max(1, n_new));
            }
            if (n_new > 0) {
                gpu_.compute_barrier();
                // Indexer K from pre-RoPE latent
                dense_mm(L.idx_k, comp_latents_->addr, idx_k_new_->addr, n_new);
                gpu_.compute_barrier();
                gpu_.dispatch("ds41_rmsnorm",
                              PcRmsNorm{idx_k_new_->addr, L.idx_k_norm.addr(), idx_k_new_->addr, (uint32_t)c_.idx_dim, c_.rms_eps},
                              (uint32_t)n_new);
                gpu_.compute_barrier();
                const uint32_t comp_pos0 = (uint32_t)(g_start * ratio);
                gpu_.dispatch("ds41_rope",
                              PcRope{idx_k_new_->addr, rope_addr, (uint32_t)n_new, 1u, (uint32_t)c_.idx_dim, (uint32_t)RD, comp_pos0, (uint32_t)ratio, 0u},
                              groups((uint32_t)(n_new * (RD / 2)), 256));
                gpu_.dispatch("ds41_rope",
                              PcRope{comp_latents_->addr, rope_addr, (uint32_t)n_new, 1u, (uint32_t)HD, (uint32_t)RD, comp_pos0, (uint32_t)ratio, 0u},
                              groups((uint32_t)(n_new * (RD / 2)), 256));
                gpu_.compute_barrier();
                gpu_.dispatch("ds41_f32_to_f16",
                              PcF32ToF16{idx_k_new_->addr, idx_k_cache_[l]->addr, (uint32_t)n_new, (uint32_t)c_.idx_dim, (uint32_t)g_start},
                              groups((uint32_t)(n_new * (c_.idx_dim / 2)), 256));
                gpu_.dispatch("ds41_f32_to_f16",
                              PcF32ToF16{comp_latents_->addr, comp_kv_[l]->addr, (uint32_t)n_new, (uint32_t)HD, (uint32_t)g_start},
                              groups((uint32_t)(n_new * (HD / 2)), 256));
            }
        }
        gpu_.compute_barrier();

        // 5. Indexer (topk_src == l)
        if (ratio > 0 && idx_s == l) {
            shared_topk_k_ = std::min(c_.idx_topk, n_comp);
            if (n_comp > 0) {
                const int IH = c_.idx_heads, ID = c_.idx_dim;
                gpu_.dispatch("ds41_rope",
                              PcRope{idx_q_->addr, rope_addr, (uint32_t)n, (uint32_t)IH, (uint32_t)ID, (uint32_t)RD, (uint32_t)pos0, 1u, 0u},
                              groups((uint32_t)(n * IH * (RD / 2)), 256));
                gpu_.compute_barrier();

                const bool is_cand_src = (c_.cand_src == l);
                const bool use_cand = (c_.cand_src >= 0 && l > c_.cand_src);
                const uint32_t n_blk = c_.cand_block_size > 0 ? (uint32_t)((n_comp + c_.cand_block_size - 1) / c_.cand_block_size) : 1u;
                const uint32_t cw = (n_blk + 31u) / 32u;
                const float iw_scale = 1.0f / std::sqrt((float)(ID * IH));

                gpu_.dispatch("ds41_indexer_score",
                              PcIdxScore{idx_q_->addr, idx_w_->addr, idx_k_cache_[kv_s]->addr, cand_bits_->addr, idx_scores_->addr,
                                         (uint32_t)pos0, (uint32_t)n, (uint32_t)n_comp, (uint32_t)ratio, (uint32_t)IH, (uint32_t)ID,
                                         use_cand ? 1u : 0u, (uint32_t)std::max(1, c_.cand_block_size), cw, iw_scale},
                              groups((uint32_t)n_comp, 8), (uint32_t)n);
                gpu_.compute_barrier();

                if (is_cand_src) {
                    gpu_.dispatch("ds41_indexer_cand",
                                  PcIdxCand{idx_scores_->addr, cand_bits_->addr, blk_scratch_->addr,
                                            (uint32_t)pos0, (uint32_t)n, (uint32_t)n_comp, (uint32_t)ratio,
                                            (uint32_t)c_.cand_block_size, (uint32_t)c_.cand_topk_blocks, n_blk, cw},
                                  (uint32_t)n);
                }
                gpu_.dispatch("ds41_indexer_topk",
                              PcIdxTopk{idx_scores_->addr, topk_idxs_->addr, (uint32_t)pos0, (uint32_t)n,
                                        (uint32_t)n_comp, (uint32_t)ratio, (uint32_t)shared_topk_k_},
                              (uint32_t)n);
                gpu_.compute_barrier();
            }
        }

        // 6. Sparse Attention + attn_sink + fused inverse RoPE -> group-major oa_in[g, t, GIN]
        const uint32_t comp_k = (ratio > 0 && n_comp > 0) ? (uint32_t)shared_topk_k_ : 0u;
        const uint64_t ckv_addr = (ratio > 0 && n_comp > 0) ? comp_kv_[kv_s]->addr : win_buf_->addr;
        gpu_.dispatch("ds41_sparse_attn",
                      PcSparseAttn{q_->addr, win_buf_->addr, ckv_addr, topk_idxs_->addr, L.attn_sinks.addr(),
                                   rope_addr, oa_in_->addr,
                                   (uint32_t)pos0, (uint32_t)n, (uint32_t)n_prev, (uint32_t)c_.window_size,
                                   (uint32_t)NH, (uint32_t)HD, (uint32_t)RD, comp_k, (uint32_t)c_.o_groups,
                                   1.0f / std::sqrt((float)HD)},
                      (uint32_t)NH, (uint32_t)n);
        gpu_.compute_barrier();

        // 7. Block-diagonal grouped wo_a -> oa_cat[n, OG * OLR] -> wo_b -> sub_out[n, H]
        const int OG = c_.o_groups, OLR = c_.o_lora_rank, GIN = c_.o_group_in();
        if (use_dp4a_ && n <= NT && L.wo_a_all.q8 && (GIN % 32 == 0)) {
            // Single fused quant + single 3D-grid grouped DP4A dispatch across all 16 groups!
            quant_x(oa_in_->addr, dp4a_xq_, dp4a_xs_, OG * n, GIN);
            gpu_.compute_barrier();
            PcMatDp4a pc{L.wo_a_all.w.addr(), L.wo_a_all.s.addr(), 0, 0, dp4a_xq_->addr, dp4a_xs_->addr, oa_cat_->addr,
                         (uint32_t)OLR, (uint32_t)GIN, (uint32_t)n, (uint32_t)(OG * OLR), 0, 0.0f};
            gpu_.dispatch(n == 1 ? "q4_matmul_dp4a_grouped_d1" : "q4_matmul_dp4a_grouped",
                          pc, groups((uint32_t)OLR, 8), 1u, (uint32_t)OG);
        } else if (n == 1 && L.wo_a_all.q8 && (GIN % 32 == 0)) {
            // Single 3D-grid coalesced exact-FP32 dispatch across all 16 groups (zero quantization!)
            PcMat pc{L.wo_a_all.w.addr(), L.wo_a_all.s.addr(), 0, 0, oa_in_->addr, oa_cat_->addr,
                     (uint32_t)OLR, (uint32_t)GIN, 1u, (uint32_t)GIN, (uint32_t)(OG * OLR), 0, 0.0f};
            gpu_.dispatch("ds41_q8_grouped_d1", pc, groups((uint32_t)OLR, 8), 1u, (uint32_t)OG);
        } else {
            for (int g = 0; g < OG; g++) {
                const uint64_t x_addr = oa_in_->addr + (uint64_t)g * n * GIN * 4u;
                const uint64_t y_addr = oa_cat_->addr + (uint64_t)g * OLR * 4u;
                dense_mm(L.wo_a[g], x_addr, y_addr, n, (uint32_t)GIN, (uint32_t)(OG * OLR));
            }
        }
        gpu_.compute_barrier();
        dense_mm(L.wo_b, oa_cat_->addr, sub_out_->addr, n);
    }

    // Dispatches a wave of GPU MXFP4 experts (entries already populated in ex_entries_ / ex_toks_).
    // Uses 16x16x32 INT8 Tensor Core MMQ for prefill, dedicated DP4A MXFP4 for decode, else subgroup FP32.
    void dispatch_gpu_experts(int l, int n_entries, int row_start, int wave_rows, bool use_mmq, bool use_dp4a = false,
                              int n_tok = 0) {
        if (n_entries <= 0 || wave_rows <= 0) return;
        const int H = c_.hidden, MI = c_.moe_inter;
        const auto& lay = expert_store_.layout();
        const float lim = c_.swiglu_clamp_exp[l];
        const bool is_c10 = std::fabs(lim - 10.0f) < 1e-4f;
        const bool is_c0 = (lim <= 0.0f);

        if (use_mmq && gpu_.coop_i8() && (MI % 64 == 0) && (H % 64 == 0) && (is_c10 || is_c0)) {
            const char* up_pipe = is_c10 ? "mmq_expert_mxfp4_swiglu_c10" : "mmq_expert_mxfp4_swiglu";
            PcMmqExpert pcu{ex_entries_->addr, ex_toks_->addr, mmq_xq_->addr, mmq_xmeta_->addr, ex_mid_->addr,
                            0u, 0u, (uint32_t)lay.up_off, 0u, (uint32_t)MI, (uint32_t)H};
            gpu_.dispatch(up_pipe, pcu, groups((uint32_t)MI, 64), (uint32_t)n_entries);
            gpu_.compute_barrier();
            const uint32_t mblks = (uint32_t)(wave_rows * (MI / 32));
            const uint64_t mid_src = ex_mid_->addr + (uint64_t)row_start * MI * 4u;
            const uint64_t mid_q = mmq_midq_->addr + (uint64_t)row_start * MI;
            const uint64_t mid_m = mmq_midmeta_->addr + (uint64_t)row_start * (MI / 32) * 8u;
            gpu_.dispatch("mmq_quant", PcMmqQuant{mid_src, mid_q, mid_m, mblks}, groups(mblks, 8));
            gpu_.compute_barrier();
            PcMmqExpert pcd{ex_entries_->addr, ex_toks_->addr, mmq_midq_->addr, mmq_midmeta_->addr, ex_ey_->addr,
                            (uint32_t)lay.down_off, 0u, 0u, 0u, (uint32_t)H, (uint32_t)MI};
            gpu_.dispatch("mmq_expert_mxfp4", pcd, groups((uint32_t)H, 64), (uint32_t)n_entries);
            return;
        }

        if (use_dp4a && use_dp4a_ && row_start == 0 && (MI % 32 == 0) && (H % 32 == 0) && (is_c10 || is_c0)) {
            const bool d1 = (n_tok == 1);
            const char* up_pipe = is_c10 ? (d1 ? "q4_expert_mxfp4_dp4a_swiglu_c10_d1" : "q4_expert_mxfp4_dp4a_swiglu_c10")
                                         : (d1 ? "q4_expert_mxfp4_dp4a_swiglu_d1" : "q4_expert_mxfp4_dp4a_swiglu");
            PcExpertDp4a pcu{ex_entries_->addr, ex_toks_->addr, dp4a_ex_xq_->addr, dp4a_ex_xs_->addr, ex_mid_->addr,
                             0u, (uint32_t)lay.up_off, (uint32_t)MI, (uint32_t)H, (uint32_t)MI, 0u};
            gpu_.dispatch(up_pipe, pcu, groups((uint32_t)MI, 8), (uint32_t)n_entries);
            gpu_.compute_barrier();
            quant_x(ex_mid_->addr, dp4a_mid_xq_, dp4a_mid_xs_, wave_rows, MI);
            gpu_.compute_barrier();
            PcExpertDp4a pcd{ex_entries_->addr, ex_toks_->addr, dp4a_mid_xq_->addr, dp4a_mid_xs_->addr, ex_ey_->addr,
                             (uint32_t)lay.down_off, 0u, (uint32_t)H, (uint32_t)MI, (uint32_t)H, 1u};
            gpu_.dispatch(d1 ? "q4_expert_mxfp4_dp4a_d1" : "q4_expert_mxfp4_dp4a",
                          pcd, groups((uint32_t)H, 8), (uint32_t)n_entries);
            return;
        }

        if ((MI % 32 == 0) && (H % 32 == 0) && (is_c10 || is_c0)) {
            const bool d1 = (n_tok == 1);
            const char* up_pipe = is_c10 ? (d1 ? "q4_expert_mxfp4_f32_swiglu_c10_d1" : "q4_expert_mxfp4_f32_swiglu_c10")
                                         : (d1 ? "q4_expert_mxfp4_f32_swiglu_d1" : "q4_expert_mxfp4_f32_swiglu");
            PcExpertF32 pcu{ex_entries_->addr, ex_toks_->addr, sub_in_->addr, ex_mid_->addr,
                            0u, (uint32_t)lay.up_off, (uint32_t)MI, (uint32_t)H, (uint32_t)H, (uint32_t)MI, 0u};
            gpu_.dispatch(up_pipe, pcu, groups((uint32_t)MI, 8), (uint32_t)n_entries);
            gpu_.compute_barrier();
            PcExpertF32 pcd{ex_entries_->addr, ex_toks_->addr, ex_mid_->addr, ex_ey_->addr,
                            (uint32_t)lay.down_off, 0u, (uint32_t)H, (uint32_t)MI, (uint32_t)MI, (uint32_t)H, 1u};
            gpu_.dispatch(d1 ? "q4_expert_mxfp4_f32_d1" : "q4_expert_mxfp4_f32",
                          pcd, groups((uint32_t)H, 8), (uint32_t)n_entries);
            return;
        }

        const char* up_pipe = is_c10 ? "q4_expert_mxfp4_swiglu_c10" : "q4_expert_mxfp4_swiglu";
        PcExpert pcu{ex_entries_->addr, ex_toks_->addr, sub_in_->addr, ex_mid_->addr,
                     0u, 0u, (uint32_t)lay.up_off, 0u, (uint32_t)MI, (uint32_t)H, (uint32_t)H, (uint32_t)MI, 0u};
        gpu_.dispatch(up_pipe, pcu, groups((uint32_t)MI, 8), (uint32_t)n_entries);
        gpu_.compute_barrier();
        PcExpert pcd{ex_entries_->addr, ex_toks_->addr, ex_mid_->addr, ex_ey_->addr,
                     (uint32_t)lay.down_off, 0u, 0u, 0u, (uint32_t)H, (uint32_t)MI, (uint32_t)MI, (uint32_t)H, 1u};
        gpu_.dispatch("q4_expert_mxfp4", pcd, groups((uint32_t)H, 8), (uint32_t)n_entries);
    }

    // Runs AVX-512 MXFP4 compute for a subset of `host_exps_` (indices in `sub_idx`), accumulating weighted
    // outputs into `cy_dst`. Zero heap allocations after warm-up; fuses gate+up+SwiGLU+routing_weight on n==1.
    void run_cpu_expert_subset(int l, int n, const float* h_x, float* cy_dst,
                               const std::vector<size_t>& sub_idx, float lim_ex) {
        if (sub_idx.empty()) return;
        const int H = c_.hidden, MI = c_.moe_inter;
        const size_t nh = sub_idx.size();
        gates_.resize(nh); ups_.resize(nh); downs_.resize(nh);
        counts_.resize(nh); offs_.resize(nh + 1); offs_[0] = 0;
        for (size_t k = 0; k < nh; k++) {
            const size_t i = sub_idx[k];
            counts_[k] = (int)by_exp_[host_exps_[i]].size();
            offs_[k + 1] = offs_[k] + counts_[k];
            expert_store_.views_from_buf(l, hlocs_[i].map, gates_[k], ups_[k], downs_[k]);
        }
        const int tot = offs_[nh];
        cpu_ex_mid_.resize((size_t)tot * MI);
        cpu_ex_out_.resize((size_t)tot * H);
        row_scales_.resize((size_t)tot);
        ujobs_.resize(nh); djobs_.resize(nh);

        if (n == 1) {
            // Fast decode path: every expert has 1 token sharing h_x directly (zero input copy, fused routing weight!)
            for (size_t k = 0; k < nh; k++) {
                const auto& lst = by_exp_[host_exps_[sub_idx[k]]];
                row_scales_[k] = lst[0].w;
                ujobs_[k] = {&gates_[k], h_x, cpu_ex_mid_.data() + (size_t)offs_[k] * MI,
                             1, nullptr, &ups_[k], lim_ex, &row_scales_[k]};
                djobs_[k] = {&downs_[k], cpu_ex_mid_.data() + (size_t)offs_[k] * MI,
                             cpu_ex_out_.data() + (size_t)offs_[k] * H, 1};
            }
            gq::run_jobs(cpu_, ujobs_);
            gq::run_jobs(cpu_, djobs_);
            for (size_t k = 0; k < nh; k++) {
                const float* src = cpu_ex_out_.data() + (size_t)offs_[k] * H;
                for (int d = 0; d < H; d++) cy_dst[d] += src[d];
            }
            return;
        }

        cpu_ex_x_.resize((size_t)tot * H);
        for (size_t k = 0; k < nh; k++) {
            const auto& lst = by_exp_[host_exps_[sub_idx[k]]];
            for (int r = 0; r < counts_[k]; r++) {
                std::memcpy(cpu_ex_x_.data() + (size_t)(offs_[k] + r) * H,
                            h_x + (size_t)lst[r].tok * H, (size_t)H * 4);
                row_scales_[(size_t)(offs_[k] + r)] = lst[r].w;
            }
            ujobs_[k] = {&gates_[k], cpu_ex_x_.data() + (size_t)offs_[k] * H,
                         cpu_ex_mid_.data() + (size_t)offs_[k] * MI, counts_[k], nullptr, &ups_[k], lim_ex,
                         row_scales_.data() + offs_[k]};
            djobs_[k] = {&downs_[k], cpu_ex_mid_.data() + (size_t)offs_[k] * MI,
                         cpu_ex_out_.data() + (size_t)offs_[k] * H, counts_[k]};
        }
        gq::run_jobs(cpu_, ujobs_);
        gq::run_jobs(cpu_, djobs_);
        for (size_t k = 0; k < nh; k++) {
            const auto& lst = by_exp_[host_exps_[sub_idx[k]]];
            for (int r = 0; r < counts_[k]; r++) {
                const float* src = cpu_ex_out_.data() + (size_t)(offs_[k] + r) * H;
                float* dst = cy_dst + (size_t)lst[r].tok * H;
                for (int d = 0; d < H; d++) dst[d] += src[d];
            }
        }
    }

    void run_moe_layer(int l, int n) {
        const GDs41Layer& L = L_[l];
        const int H = c_.hidden, NE = c_.n_experts, TK = c_.top_k, MI = c_.moe_inter;
        const float lim_sh = c_.swiglu_clamp_shexp[l];
        const float lim_ex = c_.swiglu_clamp_exp[l];
        const bool use_cpu_hybrid = (n <= hybrid_max_) && (opt_.vk.hybrid != 0);
        const bool can_dp4a_sub = use_dp4a_ && (n <= NT || use_cpu_hybrid) && (H % 32 == 0);

        // 1. Router + Shared expert (always in VRAM!) + route selection
        // Quantize sub_in_ into dp4a_ex_xq_/dp4a_ex_xs_ ONCE (shared by sh_gate+sh_up AND Tier-1 GPU MXFP4 experts!).
        if (can_dp4a_sub) {
            quant_x(sub_in_->addr, dp4a_ex_xq_, dp4a_ex_xs_, n, H);
            gpu_.compute_barrier();
        }
        dense_mm(L.router, sub_in_->addr, router_logits_->addr, n);
        if (use_dp4a_ && n <= NT && std::fabs(lim_sh - 10.0f) < 1e-4f && L.sh_gate.q8 && L.sh_up.q8 && (H % 32 == 0)) {
            PcMatDp4a pc{L.sh_gate.w.addr(), L.sh_gate.s.addr(), L.sh_up.w.addr(), L.sh_up.s.addr(),
                         dp4a_ex_xq_->addr, dp4a_ex_xs_->addr, sh_g_->addr,
                         (uint32_t)MI, (uint32_t)H, (uint32_t)n, (uint32_t)MI, 0, 0.0f};
            gpu_.dispatch(n == 1 ? "q4_matmul_dp4a_swiglu_c10_d1" : "q4_matmul_dp4a_swiglu_c10",
                          pc, groups((uint32_t)MI, 8));
        } else if (n == 1 && std::fabs(lim_sh - 10.0f) < 1e-4f && L.sh_gate.q8 && L.sh_up.q8 && (H % 32 == 0)) {
            PcMat pc{L.sh_gate.w.addr(), L.sh_gate.s.addr(), L.sh_up.w.addr(), L.sh_up.s.addr(),
                     sub_in_->addr, sh_g_->addr, (uint32_t)MI, (uint32_t)H, 1u, (uint32_t)H, (uint32_t)MI, 0, 0.0f};
            gpu_.dispatch("ds41_q8_swiglu_c10_d1", pc, groups((uint32_t)MI, 8));
        } else if (n <= NT && std::fabs(lim_sh - 10.0f) < 1e-4f && L.sh_gate.q8 && L.sh_up.q8) {
            PcMat pc{L.sh_gate.w.addr(), L.sh_gate.s.addr(), L.sh_up.w.addr(), L.sh_up.s.addr(),
                     sub_in_->addr, sh_g_->addr, (uint32_t)MI, (uint32_t)H, (uint32_t)n, (uint32_t)H, (uint32_t)MI, 0, 0.0f};
            gpu_.dispatch("q4_matmul_q8_swiglu_c10", pc, groups((uint32_t)MI, 8), groups((uint32_t)n, NT));
        } else {
            if (can_dp4a_sub && n <= NT && L.sh_gate.q8) dense_mm_dp4a(L.sh_gate, dp4a_ex_xq_, dp4a_ex_xs_, sh_g_->addr, n);
            else dense_mm(L.sh_gate, sub_in_->addr, sh_g_->addr, n);
            if (can_dp4a_sub && n <= NT && L.sh_up.q8) dense_mm_dp4a(L.sh_up, dp4a_ex_xq_, dp4a_ex_xs_, sh_u_->addr, n);
            else dense_mm(L.sh_up, sub_in_->addr, sh_u_->addr, n);
            gpu_.compute_barrier();
            gpu_.dispatch("ds41_swiglu_clamp",
                          PcSwigluClamp{sh_g_->addr, sh_u_->addr, sh_g_->addr, (uint32_t)(n * MI), lim_sh},
                          groups((uint32_t)(n * MI), 256));
        }
        gpu_.compute_barrier();
        dense_mm(L.sh_down, sh_g_->addr, sh_y_->addr, n);
        gpu_.dispatch("ds41_moe_route",
                      PcMoeRoute{router_logits_->addr, L.exp_bias.addr(), sel_->addr, selw_->addr,
                                 (uint32_t)NE, (uint32_t)TK, (uint32_t)c_.expert_gating_func,
                                 c_.norm_topk_prob ? 1u : 0u, c_.route_scale},
                      (uint32_t)n);

        // Pre-quantize x_norm for MMQ if we are on the prefill GPU path
        if (!use_cpu_hybrid && gpu_.coop_i8()) {
            const uint32_t nblk = (uint32_t)(n * (H / 32));
            gpu_.dispatch("mmq_quant", PcMmqQuant{sub_in_->addr, mmq_xq_->addr, mmq_xmeta_->addr, nblk},
                          groups(nblk, 8));
        }
        gpu_.barrier();

        // Copy routing decisions (and x_norm for CPU hybrid decode) to host
        const VkDeviceSize sel_bytes = (VkDeviceSize)n * TK * 4;
        gpu_.copy(sel_, 0, route_rb_, 0, sel_bytes);
        gpu_.copy(selw_, 0, route_rb_, sel_bytes, sel_bytes);
        if (use_cpu_hybrid) gpu_.copy(sub_in_, 0, route_rb_, sel_bytes * 2, (VkDeviceSize)n * H * 4);
        gpu_.barrier();
        gpu_.submit_wait();

        const uint32_t* h_sel = (const uint32_t*)route_rb_->map;
        const float* h_selw = (const float*)(route_rb_->map + sel_bytes);
        const float* h_x = use_cpu_hybrid ? (const float*)(route_rb_->map + sel_bytes * 2) : nullptr;

        // Finalize any completed async VRAM promotions so they can hit immediately on this layer!
        pool_.poll_promotions();

        // Group (token, k) assignments by expert ID (zero heap allocations!)
        for (int e = 0; e < NE; e++) by_exp_[e].clear();
        for (int t = 0; t < n; t++)
            for (int k = 0; k < TK; k++)
                by_exp_[h_sel[(size_t)t * TK + k]].push_back({(uint32_t)t, (uint32_t)k, h_selw[(size_t)t * TK + k]});

        vram_exps_.clear();
        host_exps_.clear();
        for (int e = 0; e < NE; e++) {
            if (by_exp_[e].empty()) continue;
            if (pool_.vram_slot(l, e) >= 0) vram_exps_.push_back(e);
            else host_exps_.push_back(e);
        }

        uint32_t* h_row_ids = (uint32_t*)row_ids_up_->map;
        std::fill_n(h_row_ids, (size_t)n * TK, 0xFFFFFFFFu);

        ProfAcc& P = (n == 1) ? p_dec_ : p_pre_;

        if (use_cpu_hybrid) {
            // ===== PATH 1: Decode / small chunk (n <= hybrid_max_) =====
            // Full 3-way concurrency across all tiers:
            //   1. GPU computes Tier-1 VRAM hits via fast DP4A MXFP4.
            //   2. NVMe I/O pool asynchronously streams Tier-3 SSD misses into Tier-2 plain DDR5 RAM.
            //   3. CPU AVX-512 immediately computes Tier-2 RAM hits in parallel with BOTH (1) and (2),
            //      then computes the freshly landed Tier-3 misses!
            ExpertEntry* entries = (ExpertEntry*)ex_entries_->map;
            uint32_t* toks = (uint32_t*)ex_toks_->map;
            int n_entries = 0, n_rows = 0;
            for (int e : vram_exps_) {
                const int vs = pool_.vram_slot(l, e);
                pool_.touch_vram(vs);
                const uint64_t base = pool_.vram_loc(vs).addr;
                const auto& lst = by_exp_[e];
                for (size_t s = 0; s < lst.size(); s += NT) {
                    const uint32_t cnt = (uint32_t)std::min<size_t>(NT, lst.size() - s);
                    entries[n_entries++] = {base, (uint32_t)n_rows, cnt};
                    for (uint32_t j = 0; j < cnt; j++) {
                        toks[n_rows] = lst[s + j].tok;
                        h_row_ids[lst[s + j].tok * TK + lst[s + j].k] = (uint32_t)n_rows;
                        n_rows++;
                    }
                }
            }

            if (n_entries > 0) {
                gpu_.begin();
                dispatch_gpu_experts(l, n_entries, 0, n_rows, /*use_mmq=*/false, /*use_dp4a=*/true, n);
                gpu_.barrier();
                gpu_.submit();  // async while CPU + NVMe run host_exps_!
            }

            bool has_cy = false;
            if (!host_exps_.empty()) {
                has_cy = true;
                auto tp0 = std::chrono::steady_clock::now();
                pool_.prepare_host_wave(l, host_exps_, hlocs_, hit_idx_, miss_idx_, miss_reqs_, miss_dsts_, true);
                const bool has_ssd = !miss_reqs_.empty();
                if (has_ssd) {
                    expert_store_.start_read_experts_batch(std::move(miss_reqs_), std::move(miss_dsts_));
                }

                // Accumulate into L1-cached host memory (NEVER read-modify-write uncached Mem::HostUpload cy_up_->map!)
                cpu_cy_acc_.assign((size_t)n * H, 0.0f);
                float* cy_dst = cpu_cy_acc_.data();

                // Overlap Tier-2 RAM AVX-512 compute with Tier-3 NVMe fetch AND Tier-1 GPU compute!
                auto tc0 = std::chrono::steady_clock::now();
                P.t_ssd += std::chrono::duration<double>(tc0 - tp0).count();
                run_cpu_expert_subset(l, n, h_x, cy_dst, hit_idx_, lim_ex);
                auto tc1 = std::chrono::steady_clock::now();
                P.t_cpu_moe += std::chrono::duration<double>(tc1 - tc0).count();

                // Wait for any remaining unhidden Tier-3 NVMe fetch, then compute those newly landed experts!
                if (has_ssd) {
                    expert_store_.wait_read_experts_batch();
                    auto ts1 = std::chrono::steady_clock::now();
                    P.t_ssd += std::chrono::duration<double>(ts1 - tc1).count();
                    run_cpu_expert_subset(l, n, h_x, cy_dst, miss_idx_, lim_ex);
                    auto tc2 = std::chrono::steady_clock::now();
                    P.t_cpu_moe += std::chrono::duration<double>(tc2 - ts1).count();
                }
                // Single sequential write to HostUpload staging buffer (zero WC read stalls!)
                std::memcpy(cy_up_->map, cy_dst, (size_t)n * H * 4);

                // Wait for GPU Tier-1 experts before kicking off async promotion (never clobber active slots)
                auto tw0 = std::chrono::steady_clock::now();
                if (n_entries > 0) gpu_.wait();
                auto tw1 = std::chrono::steady_clock::now();
                P.t_gpu_wait += std::chrono::duration<double>(tw1 - tw0).count();

                // Non-blocking async promotion over tqueue_ (zero async_wait stall!)
                pool_.maybe_promote_to_vram(l, host_exps_, hlocs_);
                auto tw2 = std::chrono::steady_clock::now();
                P.t_promote += std::chrono::duration<double>(tw2 - tw1).count();
            } else if (n_entries > 0) {
                auto tw0 = std::chrono::steady_clock::now();
                gpu_.wait();
                P.t_gpu_wait += std::chrono::duration<double>(std::chrono::steady_clock::now() - tw0).count();
            }

            // Combine sh_y + GPU ey + CPU cy -> sub_out, then resume main cmd recording
            gpu_.begin();
            gpu_.copy(row_ids_up_, 0, row_ids_, 0, (VkDeviceSize)n * TK * 4);
            if (has_cy) gpu_.copy(cy_up_, 0, ex_cy_, 0, (VkDeviceSize)n * H * 4);
            gpu_.barrier();
            gpu_.dispatch("ds41_moe_combine",
                          PcMoeCombine{sh_y_->addr, ex_ey_->addr, has_cy ? ex_cy_->addr : 0ul,
                                       row_ids_->addr, selw_->addr, sub_out_->addr,
                                       (uint32_t)n, (uint32_t)H, (uint32_t)TK},
                          groups((uint32_t)(n * H), 256));
            return;
        }

        // ===== PATH 2: Prefill / large chunk (n > hybrid_max_, or --no-hybrid) =====
        // Execute ALL routed experts on GPU using Tensor Core MMQ (or subgroup q4_expert_mxfp4):
        //   1. Tier-1 VRAM hits directly from VRAM cache.
        //   2. Tier-2 plain DDR5 RAM + Tier-3 NVMe misses copied via parallel memcpy -> dma_stage_[bank] -> VRAM!
        pool_.wait_promotions();
        const bool can_mmq = gpu_.coop_i8() && (MI % 64 == 0) && (H % 64 == 0) &&
                             (std::fabs(lim_ex - 10.0f) < 1e-4f || lim_ex <= 0.0f);
        const int entry_max = can_mmq ? 64 : NT;

        int next_row = 0;
        // 2a. Tier-1 VRAM hits
        if (!vram_exps_.empty()) {
            ExpertEntry* entries = (ExpertEntry*)ex_entries_->map;
            uint32_t* toks = (uint32_t*)ex_toks_->map;
            int n_entries = 0;
            const int row0 = next_row;
            for (int e : vram_exps_) {
                const int vs = pool_.vram_slot(l, e);
                pool_.touch_vram(vs);
                const uint64_t base = pool_.vram_loc(vs).addr;
                const auto& lst = by_exp_[e];
                for (size_t s = 0; s < lst.size(); s += entry_max) {
                    const uint32_t cnt = (uint32_t)std::min<size_t>(entry_max, lst.size() - s);
                    entries[n_entries++] = {base, (uint32_t)next_row, cnt};
                    for (uint32_t j = 0; j < cnt; j++) {
                        toks[next_row] = lst[s + j].tok;
                        h_row_ids[lst[s + j].tok * TK + lst[s + j].k] = (uint32_t)next_row;
                        next_row++;
                    }
                }
            }
            auto tg0 = std::chrono::steady_clock::now();
            gpu_.begin();
            dispatch_gpu_experts(l, n_entries, row0, next_row - row0, can_mmq);
            gpu_.barrier();
            gpu_.submit_wait();
            P.t_gpu_wait += std::chrono::duration<double>(std::chrono::steady_clock::now() - tg0).count();
        }

        // 2b. Stream Tier-2 RAM + Tier-3 NVMe experts with a 3-stage pipeline:
        //     GPU executes wave `w` (VRAM bank w&1) | tqueue_ DMAs wave `w+1` (HostRead bank (w+1)%3)
        //     | NVMe asynchronously reads wave `w+2` (HostRead bank (w+2)%3) while CPU copies RAM hits!
        const int ws = pool_.wave_size();
        const int n_waves = ((int)host_exps_.size() + ws - 1) / ws;
        if (n_waves > 0) {
            const size_t sb = pool_.slot_bytes();
            struct WaveState {
                int sbank = 0;
                bool has_io = false;
                std::vector<int> exps;
                std::vector<TieredExpertPool::SlotLoc> locs;
                std::vector<size_t> hits, misses;
                std::vector<std::pair<int, int>> reqs;
                std::vector<uint8_t*> dsts;
            };
            WaveState W[3];

            auto start_wave_io = [&](int widx) {
                WaveState& st = W[widx % 3];
                st.sbank = widx % 3;
                st.has_io = false;
                const int i0 = widx * ws;
                const int i1 = std::min((int)host_exps_.size(), i0 + ws);
                st.exps.assign(host_exps_.begin() + i0, host_exps_.begin() + i1);
                Buf* stg = pool_.dma_stage(st.sbank);
                // Always ReadFile into plain OS DDR5 (Tier-2 RAM or VirtualAlloc overflow), never directly
                // into vkMapMemory(Mem::HostRead) (WDDM GPU-aperture ReadFile drops to ~1.4 GB/s vs ~5 GB/s!).
                pool_.prepare_host_wave(l, st.exps, st.locs, st.hits, st.misses, st.reqs, st.dsts,
                                        /*allow_evict_hot=*/false, nullptr);
                if (!st.reqs.empty()) {
                    expert_store_.start_read_experts_batch(std::move(st.reqs), std::move(st.dsts));
                    st.has_io = true;
                }
                // Copy already-resident Tier-2 RAM hits into CPU-cached Mem::HostRead dma_stage_ while NVMe runs!
                if (!st.hits.empty()) {
                    cpu_.parallel_for((int64_t)st.hits.size(), [&](int64_t b, int64_t e) {
                        for (int64_t k = b; k < e; k++) {
                            const size_t j = st.hits[(size_t)k];
                            std::memcpy(stg->map + j * sb, st.locs[j].map, sb);
                        }
                    }, 1);
                }
            };

            auto finish_wave_dma = [&](int widx) {
                WaveState& st = W[widx % 3];
                if (st.has_io) {
                    auto ts0 = std::chrono::steady_clock::now();
                    expert_store_.wait_read_experts_batch();
                    P.t_ssd += std::chrono::duration<double>(std::chrono::steady_clock::now() - ts0).count();
                    st.has_io = false;
                }
                Buf* stg = pool_.dma_stage(st.sbank);
                // Copy only misses that landed in Tier-2 RAM (direct-staged misses are already in stg->map!)
                if (!st.misses.empty()) {
                    cpu_.parallel_for((int64_t)st.misses.size(), [&](int64_t b, int64_t e) {
                        for (int64_t k = b; k < e; k++) {
                            const size_t j = st.misses[(size_t)k];
                            uint8_t* dst = stg->map + j * sb;
                            if (st.locs[j].map != dst) std::memcpy(dst, st.locs[j].map, sb);
                        }
                    }, 1);
                }
                const int vbank = widx & 1;
                std::vector<std::pair<Buf*, VkBufferCopy>> copies;
                copies.reserve(st.exps.size());
                for (size_t j = 0; j < st.exps.size(); j++) {
                    const auto& dst = pool_.stream_loc(vbank * ws + (int)j);
                    copies.push_back({dst.buf, {(VkDeviceSize)j * sb, dst.off, sb}});
                }
                gpu_.async_copies(stg, copies);
            };

            // Prologue: prime wave 0 into VRAM bank 0 while wave 1 starts NVMe I/O
            start_wave_io(0);
            finish_wave_dma(0);
            if (n_waves > 1) start_wave_io(1);
            gpu_.async_wait();

            for (int widx = 0; widx < n_waves; widx++) {
                const int vbank = widx & 1;
                const WaveState& cur = W[widx % 3];
                ExpertEntry* entries = (ExpertEntry*)ex_entries_->map;
                uint32_t* toks = (uint32_t*)ex_toks_->map;
                int n_entries = 0;
                const int row0 = next_row;
                for (size_t j = 0; j < cur.exps.size(); j++) {
                    const int e = cur.exps[j];
                    const uint64_t base = pool_.stream_loc(vbank * ws + (int)j).addr;
                    const auto& lst = by_exp_[e];
                    for (size_t s = 0; s < lst.size(); s += entry_max) {
                        const uint32_t cnt = (uint32_t)std::min<size_t>(entry_max, lst.size() - s);
                        entries[n_entries++] = {base, (uint32_t)next_row, cnt};
                        for (uint32_t r = 0; r < cnt; r++) {
                            toks[next_row] = lst[s + r].tok;
                            h_row_ids[lst[s + r].tok * TK + lst[s + r].k] = (uint32_t)next_row;
                            next_row++;
                        }
                    }
                }
                gpu_.begin();
                dispatch_gpu_experts(l, n_entries, row0, next_row - row0, can_mmq);
                gpu_.barrier();
                gpu_.submit();  // GPU computes wave `widx` in VRAM bank `vbank`

                if (widx + 1 < n_waves) finish_wave_dma(widx + 1);  // tqueue_ DMAs wave `widx+1` into VRAM bank `vbank^1`
                if (widx + 2 < n_waves) start_wave_io(widx + 2);    // NVMe reads wave `widx+2` concurrently with GPU + DMA!

                auto tw0 = std::chrono::steady_clock::now();
                gpu_.wait();
                if (widx + 1 < n_waves) gpu_.async_wait();
                P.t_gpu_wait += std::chrono::duration<double>(std::chrono::steady_clock::now() - tw0).count();
            }
        }

        // Combine sh_y + all GPU routed expert outputs -> sub_out, leaving main cmd open for hc_post!
        gpu_.begin();
        gpu_.copy(row_ids_up_, 0, row_ids_, 0, (VkDeviceSize)n * TK * 4);
        gpu_.barrier();
        gpu_.dispatch("ds41_moe_combine",
                      PcMoeCombine{sh_y_->addr, ex_ey_->addr, 0ul,
                                   row_ids_->addr, selw_->addr, sub_out_->addr,
                                   (uint32_t)n, (uint32_t)H, (uint32_t)TK},
                      groups((uint32_t)(n * H), 256));
    }

    void forward_chunk(const int* tokens, int n, float* logits) {
        auto tf0 = std::chrono::steady_clock::now();
        ProfAcc& P = (n == 1) ? p_dec_ : p_pre_;
        P.calls++;
        P.tokens += n;
        const uint64_t vh0 = pool_.vram_hits(), rh0 = pool_.ram_hits(), sm0 = pool_.ssd_misses();

        const int pos0 = pos_;
        history_.insert(history_.end(), tokens, tokens + n);
        const int H = c_.hidden, HC = c_.hc, HCD = c_.hc_dim();

        // Ensure indexer score scratch can hold [n, max_comp]
        const int max_n_comp = pos0 + n;
        ensure_idx_scores(n, max_n_comp);

        // Kick off async NVMe Engram prefetch for module 0 (Layer 1) BEFORE Layer 0 starts!
        if (!c_.engram_layers.empty() && engram_reader_.direct()) {
            engram_reader_.start_async(0, history_.data(), pos0, n, engram_host_buf_.data());
        }

        // Dequant token embeddings on CPU -> upload to GPU -> broadcast to hc streams
        float* emb_dst = (float*)emb_up_->map;
        for (int t = 0; t < n; t++)
            gq::dequant_row(w_.embed.type, w_.embed.row(tokens[t]), H, emb_dst + (size_t)t * H);

        gpu_.begin();
        gpu_.copy(emb_up_, 0, sub_in_, 0, (VkDeviceSize)n * H * 4);
        gpu_.barrier();
        gpu_.dispatch("ds41_hc_broadcast",
                      PcBroadcast{sub_in_->addr, h_->addr, pre_prev_->addr, (uint32_t)H, (uint32_t)HC, (uint32_t)n},
                      groups((uint32_t)(n * H), 256));
        gpu_.compute_barrier();

        for (int l = 0; l < c_.n_layers; l++) {
            const GDs41Layer& L = L_[l];

            // Engram (runs before hc_attn)
            const int e_idx = c_.engram_idx_of[l];
            if (e_idx >= 0) {
                auto te0 = std::chrono::steady_clock::now();
                const VkDeviceSize er_bytes = (VkDeviceSize)n * c_.engram_in_dim() * 4;
                if (engram_reader_.direct()) {
                    engram_reader_.wait_async();
                } else {
                    engram_reader_.embed_batch(e_idx, cpu_, history_.data(), pos0, n, engram_host_buf_.data());
                }
                P.t_engram += std::chrono::duration<double>(std::chrono::steady_clock::now() - te0).count();
                std::memcpy(engram_host_up_->map, engram_host_buf_.data(), er_bytes);
                // Immediately prefetch the NEXT Engram layer (e.g. Layer 14 overlaps Layers 2..13!)
                if (e_idx + 1 < (int)c_.engram_layers.size() && engram_reader_.direct()) {
                    engram_reader_.start_async(e_idx + 1, history_.data(), pos0, n, engram_host_buf_.data());
                }
                gpu_.copy(engram_host_up_, 0, engram_rows_gpu_, 0, er_bytes);
                gpu_.barrier();
                dense_mm(L.engram_kv, engram_rows_gpu_->addr, engram_kv_out_->addr, n);
                gpu_.compute_barrier();
                gpu_.dispatch("ds41_engram_fuse",
                              PcEngramFuse{h_->addr, engram_kv_out_->addr, L.engram_gate.addr(), (uint32_t)H, (uint32_t)HC, c_.rms_eps},
                              (uint32_t)n, (uint32_t)HC);
                gpu_.compute_barrier();
            }

            // Attention sublayer: save residual -> hc_attn mixes -> hc_pre+attn_norm -> CSA2 -> hc_post
            gpu_.copy(h_, 0, res_, 0, (VkDeviceSize)n * HCD * 4);
            record_hc_mixes(L, true, n, attn_pre_->addr);
            gpu_.dispatch("ds41_hc_pre_norm",
                          PcHcPreNorm{h_->addr, pre_prev_->addr, L.attn_norm.addr(), sub_in_->addr, (uint32_t)H, (uint32_t)HC, c_.rms_eps},
                          (uint32_t)n);
            gpu_.barrier();
            record_attention(l, pos0, n);
            gpu_.compute_barrier();
            gpu_.dispatch("ds41_hc_post",
                          PcHcPost{sub_out_->addr, res_->addr, post_->addr, comb_->addr, h_->addr,
                                   (uint32_t)n, (uint32_t)H, (uint32_t)HC},
                          groups((uint32_t)(n * H), 256));
            gpu_.compute_barrier();

            // FFN / MoE sublayer: save residual -> hc_ffn mixes (writes pre_prev_ for next layer!) -> hc_pre+ffn_norm -> 3-tier MoE -> hc_post
            gpu_.copy(h_, 0, res_, 0, (VkDeviceSize)n * HCD * 4);
            record_hc_mixes(L, false, n, pre_prev_->addr);
            gpu_.dispatch("ds41_hc_pre_norm",
                          PcHcPreNorm{h_->addr, attn_pre_->addr, L.ffn_norm.addr(), sub_in_->addr, (uint32_t)H, (uint32_t)HC, c_.rms_eps},
                          (uint32_t)n);
            gpu_.barrier();

            // run_moe_layer submits + syncs routing, executes 3-tier MoE, and re-opens cmd_ with sub_out_ ready!
            auto tm0 = std::chrono::steady_clock::now();
            run_moe_layer(l, n);
            P.t_moe_all += std::chrono::duration<double>(std::chrono::steady_clock::now() - tm0).count();
            gpu_.compute_barrier();
            gpu_.dispatch("ds41_hc_post",
                          PcHcPost{sub_out_->addr, res_->addr, post_->addr, comb_->addr, h_->addr,
                                   (uint32_t)n, (uint32_t)H, (uint32_t)HC},
                          groups((uint32_t)(n * H), 256));
            gpu_.compute_barrier();
        }

        if (logits) {
            auto tl0 = std::chrono::steady_clock::now();
            // Collapse last token with pre_prev_[n - 1] + output_norm -> output (lm_head) -> readback
            const uint64_t h_last = h_->addr + (uint64_t)(n - 1) * HCD * 4u;
            const uint64_t p_last = pre_prev_->addr + (uint64_t)(n - 1) * HC * 4u;
            gpu_.dispatch("ds41_hc_pre_norm",
                          PcHcPreNorm{h_last, p_last, output_norm_.addr(), sub_in_->addr, (uint32_t)H, (uint32_t)HC, c_.rms_eps},
                          1u);
            gpu_.compute_barrier();
            dense_mm(output_, sub_in_->addr, logits_dev_->addr, 1);
            gpu_.barrier();
            gpu_.copy(logits_dev_, 0, logits_rb_, 0, (VkDeviceSize)c_.vocab * 4);
            gpu_.barrier();
            gpu_.submit_wait();
            std::memcpy(logits, logits_rb_->map, (size_t)c_.vocab * 4);
            P.t_lm += std::chrono::duration<double>(std::chrono::steady_clock::now() - tl0).count();
        } else {
            gpu_.barrier();
            gpu_.submit_wait();
        }

        P.t_total += std::chrono::duration<double>(std::chrono::steady_clock::now() - tf0).count();
        P.vram_hits += pool_.vram_hits() - vh0;
        P.ram_hits += pool_.ram_hits() - rh0;
        P.ssd_misses += pool_.ssd_misses() - sm0;
        pos_ += n;
    }

    struct ProfAcc {
        int calls = 0, tokens = 0;
        double t_total = 0, t_engram = 0, t_moe_all = 0, t_ssd = 0, t_cpu_moe = 0, t_gpu_wait = 0, t_promote = 0, t_lm = 0;
        uint64_t vram_hits = 0, ram_hits = 0, ssd_misses = 0;
    };
    bool prof_enabled_ = false;
    ProfAcc p_pre_, p_dec_;

    void print_profile() const {
        auto dump = [&](const char* tag, const ProfAcc& p) {
            if (p.calls == 0) return;
            const double tot_ex = (double)(p.vram_hits + p.ram_hits + p.ssd_misses);
            const double t_gpu_dense_attn = std::max(0.0, p.t_total - p.t_engram - p.t_ssd - p.t_cpu_moe - p.t_gpu_wait - p.t_promote - p.t_lm);
            std::fprintf(stderr,
                "\n[ds41 profile: %s | calls=%d tokens=%d | %.2f tok/s | %.1f ms/tok]\n"
                "  Total wall          : %8.1f ms (%6.1f ms/tok)\n"
                "  GPU dense/attn/sync : %8.1f ms (%6.1f ms/tok)\n"
                "  Engram wait (NVMe)  : %8.1f ms (%6.1f ms/tok)\n"
                "  Tier-3 SSD fetch    : %8.1f ms (%6.1f ms/tok) | %llu misses (%.1f%%) = %.2f GB\n"
                "  Tier-2 CPU AVX-512  : %8.1f ms (%6.1f ms/tok) | %llu RAM hits (%.1f%%)\n"
                "  Tier-1 GPU wait     : %8.1f ms (%6.1f ms/tok) | %llu VRAM hits (%.1f%%)\n"
                "  VRAM promote stall  : %8.1f ms (%6.1f ms/tok)\n"
                "  LM head + readback  : %8.1f ms (%6.1f ms/tok)\n",
                tag, p.calls, p.tokens, p.tokens / std::max(p.t_total, 1e-9), p.t_total * 1000.0 / p.tokens,
                p.t_total * 1000.0, p.t_total * 1000.0 / p.tokens,
                t_gpu_dense_attn * 1000.0, t_gpu_dense_attn * 1000.0 / p.tokens,
                p.t_engram * 1000.0, p.t_engram * 1000.0 / p.tokens,
                p.t_ssd * 1000.0, p.t_ssd * 1000.0 / p.tokens, (unsigned long long)p.ssd_misses,
                tot_ex > 0 ? 100.0 * p.ssd_misses / tot_ex : 0.0,
                (double)p.ssd_misses * expert_store_.layout().total_bytes / (1024.0 * 1024.0 * 1024.0),
                p.t_cpu_moe * 1000.0, p.t_cpu_moe * 1000.0 / p.tokens, (unsigned long long)p.ram_hits,
                tot_ex > 0 ? 100.0 * p.ram_hits / tot_ex : 0.0,
                p.t_gpu_wait * 1000.0, p.t_gpu_wait * 1000.0 / p.tokens, (unsigned long long)p.vram_hits,
                tot_ex > 0 ? 100.0 * p.vram_hits / tot_ex : 0.0,
                p.t_promote * 1000.0, p.t_promote * 1000.0 / p.tokens,
                p.t_lm * 1000.0, p.t_lm * 1000.0 / p.tokens);
        };
        dump("PREFILL", p_pre_);
        dump("DECODE", p_dec_);
    }

    const Ds41Config& c_;
    const Ds41Weights& w_;
    int max_ctx_ = 0;
    Ds41Options opt_;
    int pos_ = 0;
    uint64_t sys_free0_ = 0;

    Gpu gpu_;
    Arena arena_;
    Uploader up_;
    ThreadPool cpu_;

    std::vector<int> history_;
    std::vector<GDs41Layer> L_;
    Ptr output_norm_, win_rope_, comp_rope_;
    GM output_;

    // Persistent CSA2 KV caches
    std::vector<Buf*> win_kv_, comp_kv_, idx_k_cache_, partial_kv_, partial_sc_;

    // Snapshot buffers for save_state / restore_state
    int snap_pos_ = 0;
    std::vector<int> snap_history_;
    std::vector<std::vector<uint8_t>> snap_win_, snap_pk_, snap_ps_;

    // Activation / scratch GPU buffers
    Buf *h_ = nullptr, *res_ = nullptr, *hc_norm_ = nullptr, *hc_raw_ = nullptr;
    Buf *pre_prev_ = nullptr, *attn_pre_ = nullptr, *post_ = nullptr, *comb_ = nullptr;
    Buf *sub_in_ = nullptr, *sub_out_ = nullptr;
    Buf *engram_rows_gpu_ = nullptr, *engram_kv_out_ = nullptr, *engram_host_up_ = nullptr;
    Buf *qr_ = nullptr, *q_ = nullptr, *kv_cur_ = nullptr, *win_buf_ = nullptr, *oa_in_ = nullptr, *oa_cat_ = nullptr;
    Buf *comp_raw_kv_ = nullptr, *comp_raw_sc_ = nullptr, *comp_latents_ = nullptr;
    Buf *idx_k_new_ = nullptr, *idx_q_ = nullptr, *idx_w_ = nullptr;
    Buf *idx_scores_ = nullptr, *cand_bits_ = nullptr, *blk_scratch_ = nullptr, *topk_idxs_ = nullptr;
    VkDeviceSize idx_scores_cap_ = 0;
    int cand_words_max_ = 1;
    int shared_topk_k_ = 0;

    Buf *router_logits_ = nullptr, *sel_ = nullptr, *selw_ = nullptr;
    Buf *sh_g_ = nullptr, *sh_u_ = nullptr, *sh_y_ = nullptr;
    Buf *ex_mid_ = nullptr, *ex_ey_ = nullptr, *ex_cy_ = nullptr, *row_ids_ = nullptr;
    Buf *ex_entries_ = nullptr, *ex_toks_ = nullptr;
    Buf *mmq_xq_ = nullptr, *mmq_xmeta_ = nullptr, *mmq_midq_ = nullptr, *mmq_midmeta_ = nullptr;
    Buf *dp4a_xq_ = nullptr, *dp4a_xs_ = nullptr;
    Buf *dp4a_ex_xq_ = nullptr, *dp4a_ex_xs_ = nullptr;
    Buf *dp4a_mid_xq_ = nullptr, *dp4a_mid_xs_ = nullptr;
    Buf *emb_up_ = nullptr, *cy_up_ = nullptr, *row_ids_up_ = nullptr, *route_rb_ = nullptr;
    Buf *logits_dev_ = nullptr, *logits_rb_ = nullptr;
    bool use_dp4a_ = false;
    int hybrid_max_ = DECODE_HYBRID_MAX;

    // 3-Tier NVMe + RAM + VRAM storage
    Ds41EngramReader engram_reader_;
    Ds41ExpertStore expert_store_;
    TieredExpertPool pool_;

    // Reusable host buffers (zero per-layer heap allocations!)
    struct Assign { uint32_t tok; uint32_t k; float w; };
    std::vector<std::vector<Assign>> by_exp_;
    std::vector<int> vram_exps_, host_exps_;
    std::vector<TieredExpertPool::SlotLoc> hlocs_;
    std::vector<size_t> hit_idx_, miss_idx_;
    std::vector<std::pair<int, int>> miss_reqs_;
    std::vector<uint8_t*> miss_dsts_;
    std::vector<gq::GMat> gates_, ups_, downs_;
    std::vector<int> counts_, offs_;
    std::vector<float> row_scales_;
    std::vector<gq::Job> ujobs_, djobs_;
    std::vector<float> engram_host_buf_;
    std::vector<float> cpu_ex_x_, cpu_ex_mid_, cpu_ex_out_, cpu_cy_acc_;
};

}  // namespace

std::unique_ptr<Backend> make_ds41_vulkan_backend(const Ds41Config& cfg, const Ds41Weights& w, int max_ctx,
                                                  const Ds41Options& opt) {
    return std::make_unique<Ds41Vulkan>(cfg, w, max_ctx, opt);
}
