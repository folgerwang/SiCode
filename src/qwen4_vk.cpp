// Vulkan compute backend for the qwen4exp architecture (Qwen3.8-Flash-Next GGUF).
//
// Memory placement (tuned for a machine with far more RAM than VRAM):
//   * Dense weights (attention, DeltaNet, shared experts, hyper-connections, output head) live in VRAM.
//   * The routed experts stay in the memory-mapped GGUF. A VRAM cache of slots holds the most used ones;
//     every other expert is computed by the CPU straight from RAM, which has several times the bandwidth of
//     reading the weights over PCIe. Each layer syncs once after routing: the GPU runs the cached experts
//     while the CPU threads compute the rest, then the GPU combines both.
// What else differs from vk_backend.cpp:
//   * weights stay GGUF-quantized: experts keep their native Q4_K / Q5_K / Q5_1 blocks (decoded by the
//     shaders), Q8_0 is repacked planar (int8 weights + one f32 scale per 32), other types become f32
//   * expert slots are sized per layer (the quantization mix differs between layers); the VRAM cache is
//     split into one pool per slot size
//   * hyper-connections replace the layer norms; PLE injects hashed n-gram embeddings (gathered on the CPU)
//   * Long QSA batches score and select blocks on the GPU. Decode uses the CPU indexer; the prompt
//     also records raw index keys for its continuation and rollback paths.
#include "expert_predictor.h"
#include <future>
#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <climits>
#include <condition_variable>
#include <fstream>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "cpu_kernels.h"
#include "qwen4.h"
#include "qwen4_qsa.h"
#include "vk_common.h"
#include "vk_paged_kv.h"

#if defined(__AVX512F__) || defined(__F16C__)
#include <immintrin.h>
#endif

namespace {

using namespace vkc;

constexpr int NMAX = 32768;         // max tokens per forward chunk (streamed experts, see stream_run)
constexpr int NSMALL = 1024;        // max tokens per chunk when the CPU computes the uncached experts
// Prompts from this many tokens are read in chunks of up to NMAX with every uncached expert streamed to the
// card. Streaming a layer costs the same whatever the chunk holds (about 1.3 GB repacked and copied), the CPU
// experts cost about 11 us per token and expert, so it only pays for long chunks.
constexpr int STREAM_MIN = 1024;
constexpr int NT = 8;               // tokens per matvec pass (matches q4_matmul)
constexpr int GEMM_MIN = 9;         // dense matrices use the tiled GEMM from this many tokens
constexpr int EXPERT_GEMM_MIN = 33; // grouped experts use the tiled GEMM from this many tokens
constexpr int ATT_PART_MAX = 2048;  // max (tokens x key splits) for split-K attention scratch
// Few-row matrices over a wide input (hc_down 320 x 10240, router 512 x 2560, alpha/beta, hc_inject) take the
// "wide" shader: one workgroup per row. In the default one, 8 rows share a workgroup and each lane walks
// cols / 512 steps in series, which left hc_down at 29 us against 15 us (router 12.7 -> 9.3 us).
constexpr int WIDE_ROWS = 512;
constexpr int MAX_FILLS = 64;        // cache fills per forward pass (each is a CPU repack + upload)
constexpr uint32_t FILL_MARGIN = 2; // session uses an expert needs over the cached one it replaces
// VRAM budget for cached experts when the driver cannot say how much VRAM is really free (see vram_query.cpp).
// Deliberately modest: the free-VRAM figure Vulkan reports does not account for what other programs hold, and
// an overcommitted card is far slower than a small cache. With a real figure the cache takes all free VRAM.
constexpr VkDeviceSize AUTO_CACHE = 6ull << 30;
constexpr float DRAFT_P_MIN = 0.5f; // stop drafting when the draft head's best token is less likely than this
constexpr int KV_START = 16384;      // tokens the K/V caches start with
// Left free for the driver, the display and other programs: 2 GB. QW_VRAM_MARGIN_MB changes it (for tests: a
// card filled to the brim can freeze the desktop, and an overcommitted one is far slower).
static const VkDeviceSize VRAM_MARGIN =
    (VkDeviceSize)(std::getenv("QW_VRAM_MARGIN_MB") ? std::max(0, std::atoi(std::getenv("QW_VRAM_MARGIN_MB"))) : 2048) << 20;

// Push-constant layouts (must match the shaders, std430)
struct PcMat { uint64_t w1, s1, w2, s2, x, y; uint32_t rows, cols, n, x_stride, y_stride, post; float post_scale; };
struct PcQuantX { uint64_t x, xq, xs; uint32_t cols, x_stride, n; };
struct PcMatDp4a { uint64_t w1, s1, w2, s2, xq, xs, y; uint32_t rows, cols, n, y_stride, post; float post_scale; };
struct PcExpert { uint64_t table, toks, x, y; uint32_t woff1, soff1, woff2, soff2, rows, cols, x_stride, y_stride, x_mode; };
struct PcHc { uint64_t a, b, c; uint32_t dim, hc; float eps; };
struct PcHcStep { uint64_t a, b, c, winj, inj_out, inj_in, blk; uint32_t dim, hc; float eps; };
struct PcPleGate { uint64_t key, value, x, wk, wq, wc, gated, pad; uint32_t dim, hc, hist; float eps; };
struct PcPleConv { uint64_t x, gated, pad, w; uint32_t width, kernel, dil, hist; };
struct PcNorm { uint64_t x, delta, w, out; uint32_t dim; float eps; };
struct PcConv { uint64_t data, w, state; uint32_t n, channels; uint64_t snap; uint32_t snap_stride; };
struct PcDelta { uint64_t qkv, a, b, neg_a, dt_bias, state, out; uint32_t n, conv_dim, key_dim, n_v_heads, ratio; uint64_t snap; uint32_t snap_stride; };
struct PcGatedNorm { uint64_t o, z, w; uint32_t n_heads; float eps; };
struct PcQkRope { uint64_t qg, k, v, q_out, kcache, vcache, qn, kn, rope; uint32_t pos, n_heads, n_kv, rope_dim; float eps; };
struct PcAttn { uint64_t q, kcache, vcache, part; uint32_t pos, n_heads, n_kv, chunk, n_split; float scale; };
struct PcAttnQsa { uint64_t q, kcache, vcache, part; uint32_t pos, n_heads, n_kv, chunk, n_split; float scale; uint64_t mask; uint32_t cr, mask_words; };
struct PcAttnCombine { uint64_t part, qg, out; uint32_t n_heads, n_split; };
struct PcRoute { uint64_t logits, sel, selw; uint32_t n_experts, top_k; };
struct PcGroup { uint64_t sel, selw, loc, entries, toks, comb, args; uint32_t n_sel, top_k, n_experts, chunk, gx_up, gx_down; };
struct PcCombine { uint64_t x, sgate, sy, ey, table; uint32_t dim, top_k; };
struct PcMoeCombineHc { uint64_t x, inj, sgate, sy, ey, cy16, row_ids, selw; uint32_t dim, hc, top_k, gpu_rows, inj_parts; };
struct PcCombW { uint64_t comb, selw; uint32_t n; };

struct ExpertEntry { uint64_t base; uint32_t start, count; };  // matches `Entry` in the expert shaders
static_assert(sizeof(ExpertEntry) == 16, "ExpertEntry layout");

// GPU-side dense matrix: planar Q8 (w = int8 weights, s = f32 scales) or plain f32 (w only).
struct GM { Ptr w, s; int rows = 0, cols = 0; bool q8 = false, q6k = false; };  // neither: f32
struct GHc { Ptr norm; GM down, up, inject; bool has_inject = false; };

struct GLayer {
    GHc hc_attn, hc_ffn;
    GM idx_q, idx_k;
    Ptr idx_q_norm, idx_k_norm;
    GM q, k, v, o; Ptr qn, kn;                                   // attention
    GM qkv, z, out, alpha, beta; Ptr conv, neg_a, dt_bias, lnorm;  // deltanet
    GM ple_key, ple_value; Ptr ple_wk, ple_wq, ple_wc, ple_conv;   // PLE
    GM router, sgate, sh_gate, sh_up, sh_down;
    // expert slot layout (bytes from the slot base) and the pipelines that decode it
    uint32_t off_up = 0, off_down = 0, s_gate = 0, s_up = 0, s_down = 0;
    VkDeviceSize slot_size = 0;
    int cls = 0;
    std::string pipe_up, pipe_down, gemm_up, gemm_down, mmq_up, mmq_up_packed, mmq_down;
};

uint32_t groups(uint32_t n, uint32_t per) { return (n + per - 1) / per; }
VkDeviceSize align256(VkDeviceSize v) { return (v + 255) & ~VkDeviceSize(255); }

inline uint16_t f32_to_f16_scalar(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int exp = (int)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x800000u;
        uint32_t t = mant >> (14 - exp);
        return (uint16_t)(sign | t);
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7BFFu);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | ((mant + 0x1000u) >> 13));
}

void f32_to_f16_vec(const float* src, uint16_t* dst, size_t n) {
    size_t i = 0;
#if defined(__AVX512F__)
    for (; i + 16 <= n; i += 16) {
        __m512 v = _mm512_loadu_ps(src + i);
        __m256i h = _mm512_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), h);
    }
#elif defined(__F16C__)
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_loadu_ps(src + i);
        __m128i h = _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), h);
    }
#endif
    for (; i < n; i++) dst[i] = f32_to_f16_scalar(src[i]);
}

// One Q8_0 row -> planar int8 weights + f32 scales.
void unpack_q8_row(const uint8_t* src, int cols, uint8_t* w, float* s) {
    for (int j = 0; j < cols; j += 32, src += 34) {
        uint16_t h;
        std::memcpy(&h, src, 2);
        s[j / 32] = ck::half_to_f32(h);
        std::memcpy(w + j, src + 2, 32);
    }
}

using gq::q6k_row_bytes;
using gq::repack_q6k_row;

// CPU dot products can read the GPU arena directly only for unchanged GGUF layouts.
bool native_expert_layout(GType type) { return type != GType::Q8_0 && type != GType::Q6_K; }

// Bytes of one expert matrix inside a slot: native blocks, planar weights + scales for Q8_0, repacked Q6_K.
VkDeviceSize expert_part_bytes(const gq::GMat& m) {
    if (m.type == GType::Q8_0) return align256((VkDeviceSize)m.rows * m.cols) + align256((VkDeviceSize)m.rows * (m.cols / 32) * 4);
    if (m.type == GType::Q6_K) return align256((VkDeviceSize)m.rows * q6k_row_bytes(m.cols));
    return align256(m.nbytes());
}

// ---------------------------------------------------------------------------------------------
class Qwen4Vulkan final : public Backend {
public:
    Qwen4Vulkan(const Q4Config& c, const Q4Weights& w, int max_ctx, const VulkanOptions& opt)
        : c_(c), w_(w), max_ctx_(max_ctx), opt_(opt), arena_(gpu_), up_(gpu_), fill_up_(gpu_), cpu_(expert_threads(opt.threads)), qsa_(c, w, max_ctx, cpu_) {
        if (c.head_dim != 256 || c.lin_k_dim != 128 || c.lin_v_dim != 128 || c.conv_kernel != 4 || c.hidden % 256 ||
            c.n_experts > 1024 || c.rope_dim > 256)
            throw std::runtime_error("model dimensions not supported by the Vulkan shaders");
        // These defaults were measured on the 4090.
        if (std::strcmp(gpu_.device_name(), "NVIDIA GeForce RTX 4090") == 0) {
            prompt_fuse_ = true;
            tune_prompt_cache_ = c.hidden == 2560 && c.n_layers == 48 && c.n_experts == 512;
            if (!std::getenv("QW_GPU_SELECT")) gpu_select_ = true;
            if (!std::getenv("QW_DRAFT_VOCAB")) draft_vocab_ = 65536;
        }
        if (std::strcmp(gpu_.device_name(), "NVIDIA GeForce RTX 5090") == 0) {
            direct_dense_ = true;
            prompt_fuse_ = true;
            tune_5090_prompt_ = true;
            pack_routes_ = true;
        }
        if (const char* ev = std::getenv("QW_MMQ_PACK")) pack_routes_ = std::atoi(ev) != 0;
        if (const char* ev = std::getenv("QW_DIRECT_DENSE")) direct_dense_ = std::atoi(ev) != 0;
        if (const char* ev = std::getenv("QW_PROMPT_FUSE")) prompt_fuse_ = std::atoi(ev) != 0;
        if (const char* ev = std::getenv("QW_HC_DOWN_PACK")) hc_down_pack_ = std::atoi(ev) != 0;
        dense_i8_ = gpu_.coop_i8() ? 2 : 0;
        if (const char* ev = std::getenv("QW_DENSE_I8")) dense_i8_ = std::atoi(ev);
        if (const char* ev = std::getenv("QW_DENSE_I8_MIN")) dense_i8_min_ = std::max(512, std::atoi(ev));
        if (const char* ev = std::getenv("QW_DENSE_I8_F32")) dense_i8_f32_ = std::atoi(ev) != 0;
        if (!gpu_.coop_i8()) dense_i8_ = 0;
        // tokens the MTP head drafts per pass; with them a pass is draft_ + 1 tokens, one matvec chunk at most
        use_dp4a_ = gpu_.dp4a() && std::getenv("QW_DP4A") != nullptr;
        mtp_steps_ = w.has_mtp ? std::clamp(opt.draft, 0, NT - 1) : 0;
        draft_ = mtp_steps_;
        if (const char* suffix = std::getenv("QW_SUFFIX_DRAFT"); suffix && mtp_steps_ > 0)
            draft_ = std::clamp(std::atoi(suffix), mtp_steps_, NT - 1);
        if (const char* tp = std::getenv("QW_TRACE")) trace_ = std::fopen(tp, "ab");
        sys_free0_ = qw_system_free_vram(gpu_.device_name());  // before our buffers: Windows only counts them once used
        // QW_VRAM_LIMIT_MB: the most VRAM this process may take (weights, state, K/V caches and expert cache).
        // The free figure is what everything is sized from, and VRAM_MARGIN of it is always left unused.
        if (const char* lim = std::getenv("QW_VRAM_LIMIT_MB")) {
            const VkDeviceSize cap = ((VkDeviceSize)std::max(0ll, std::atoll(lim)) << 20) + VRAM_MARGIN;
            sys_free0_ = sys_free0_ ? std::min(sys_free0_, cap) : cap;
        }
        upload_weights();
        alloc_state();
        if (ple_hist_) ple_reader_.init(c_, w_, cpu_.size());
        setup_experts();
        if (const char* ev = std::getenv("QW_STREAM_MIN")) stream_min_ = std::max(0, std::atoi(ev));  // 0 = off
        if (const char* ev = std::getenv("QW_STREAM_CHUNK")) stream_chunk_ = std::max(1, std::min(NMAX, std::atoi(ev)));
        if (const char* ev = std::getenv("QW_STREAM_THREADS")) stream_threads_ = std::max(1, std::atoi(ev));
        if (!gpu_.copy_engine()) stream_min_ = 0;  // the stream thread needs a queue of its own
        build_arena();
        if (!stream_chunk_ && xarena_.empty()) stream_chunk_ = 8192;
        reset();
        warm_experts();
    }

    // Touches the pages of the experts the CPU will compute, most used first: the first access to a page of the
    // mapped GGUF is a page fault (and a disk read if the file is not cached), which would otherwise land in
    // the middle of the first replies.
    const bool shared_arena_ = !std::getenv("QW_SHARED_ARENA") || std::atoi(std::getenv("QW_SHARED_ARENA")) != 0;
    bool arena_ready_ = false;
    void warm_experts() {
        auto t0 = std::chrono::steady_clock::now();
        std::vector<int> keys;
        for (int k = 0; k < (int)n_keys(); k++)
            if (where_[k].first < 0) keys.push_back(k);
        std::stable_sort(keys.begin(), keys.end(), [&](int a, int b) { return usage_[a] > usage_[b]; });
        std::atomic<size_t> next{0}, bytes{0};
        std::atomic<unsigned> sink{0};
        cpu_.parallel_for(cpu_.size(), [&](int64_t, int64_t) {
            unsigned sum = 0;
            size_t done = 0;
            for (size_t i; (i = next.fetch_add(1)) < keys.size();) {
                const int l = keys[i] / c_.n_experts, e = keys[i] % c_.n_experts;
                for (const gq::GMat* st : {&w_.layers[l].ex_gate, &w_.layers[l].ex_up, &w_.layers[l].ex_down}) {
                    if (shared_arena_ && arena_ready_ && native_expert_layout(st->type)) continue;
                    const gq::GMat m = st->slice(e);
                    for (size_t o = 0; o < m.nbytes(); o += 4096) sum += m.data[o];
                    done += m.nbytes();
                }
            }
            sink += sum;
            bytes += done;
        });
        std::fprintf(stderr, "[vulkan] touched %.1f GB of experts in RAM in %.1fs\n", bytes / 1073741824.0,
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    }

    // The GPU round trip of every layer needs a free core for the driver, and the experts are bound by memory
    // bandwidth well before all hardware threads are busy (16 of 32 measured fastest on a 16-core CPU).
    static int expert_threads(int requested) {
        if (requested > 0) return requested;
        const int hw = (int)std::thread::hardware_concurrency();
        return std::max(1, hw >= 16 ? hw / 2 : hw - 2);
    }

    ~Qwen4Vulkan() override {
        ple_reader_.wait_async();
        if (filling_) fills_landed();  // the repack thread writes into the staging buffer
        if (stream_thread_.joinable()) { stream_synced(INT_MAX); stream_thread_.join(); }
        std::fprintf(stderr, "[vulkan] expert lookups: %llu on the GPU (cached), %llu on the CPU; %llu cache fills\n",
                     (unsigned long long)hits_, (unsigned long long)misses_, (unsigned long long)fills_);
        std::fprintf(stderr, "[vulkan] %llu experts computed on the CPU; %llu lookups left out (QW_TAIL_SKIP=%d)\n",
                     (unsigned long long)cpu_exp_n_, (unsigned long long)skipped_, tail_skip_);
        if (xcopied_)
            std::fprintf(stderr, "[vulkan] %llu more lookups on the GPU from experts copied for one layer; %llu experts copied inside a layer "
                                 "(%.0f%% of a layer's missed experts on average)\n",
                         (unsigned long long)direct_, (unsigned long long)xcopied_, xfrac_n_ ? 100.0 * xfrac_sum_ / xfrac_n_ : 0.0);
        if (streamed_)
            std::fprintf(stderr, "[vulkan] prompt reading: %llu lookups on experts streamed to the GPU (%.1f GB sent); "
                                 "%.2fs waiting for them, %.2fs giving the VRAM back to the cache\n",
                         (unsigned long long)streamed_, (stream_bytes_ + stream_demand_bytes_) / 1073741824.0, t_swait_, t_sback_);
        if (stream_demand_bytes_)
            std::fprintf(stderr, "[vulkan] streamed expert bytes copied after routing: %llu\n", (unsigned long long)stream_demand_bytes_);
        if (paged_kv_) {
            const uint64_t tot = kv_page_hits_ + kv_page_misses_;
            std::fprintf(stderr, "[vulkan] paged KV: %llu hits, %llu misses (%.1f%% hit), %llu evicts, %llu writebacks, %llu host fallbacks\n",
                         (unsigned long long)kv_page_hits_, (unsigned long long)kv_page_misses_,
                         tot ? 100.0 * kv_page_hits_ / tot : 100.0,
                         (unsigned long long)kv_page_evicts_, (unsigned long long)kv_page_writebacks_,
                         (unsigned long long)kv_host_fallbacks_);
            if (kv_prompt_stage_bytes_)
                std::fprintf(stderr, "[vulkan] staged sparse prompt KV: %.2f MiB from host\n",
                             kv_prompt_stage_bytes_ / 1048576.0);
        }
        if (std::getenv("QW_PROFILE"))
        {
            std::fprintf(stderr, "[vulkan] moe time: %.2fs waiting for the GPU, %.2fs CPU experts, %.2fs cache fills\n", t_gpu_, t_cpu_, t_fill_);
            std::fprintf(stderr, "[vulkan] of the CPU time: %.2fs tables, %.2fs submit; pass tail (output head and final wait) %.2fs\n",
                         t_tab_, t_sub_, t_tail_);
            std::fprintf(stderr, "[vulkan] host: %.2fs recording a layer's commands, %.2fs in %llu submits before a wait; "
                                 "the GPU part outlasted the CPU part %llu times, %.2fs (QW_PROFILE=3)\n",
                         t_rec_, gpu_.t_submit_, (unsigned long long)gpu_.n_submit_, (unsigned long long)n_lag_, t_lag_);
            for (int m = 0; m < 16 && prof_lag_; m++)
                if (lag_n_[m])
                    std::fprintf(stderr, "[vulkan] lag: %2d missed experts: %5llu layers, %.1f copied, CPU part %3.0f us, GPU part late in %2.0f%%, by %3.0f us on average\n",
                                 m, (unsigned long long)lag_n_[m], (double)lag_x_[m] / lag_n_[m], 1e6 * lag_cpu_[m] / lag_n_[m],
                                 100.0 * lag_late_[m] / lag_n_[m], 1e6 * lag_t_[m] / lag_n_[m]);
            std::fprintf(stderr, "[vulkan] outside the moe: %.2fs embeddings; sparse attention %.2fs GPU wait, %.2fs selection, %.2fs key update\n",
                         t_emb_, t_qwait_, t_qsel_, t_qupd_);
            // the hit rate a cache of this size would have had with this session's hottest experts in it
            uint64_t best = 0, tot = 0, distinct = 0;
            for (size_t k = 0; k < slots_.size(); k++) {
                std::vector<uint32_t> v;
                for (int key = 0; key < n_keys(); key++)
                    if (L_[key / c_.n_experts].cls == (int)k && recent_[key]) v.push_back(recent_[key]);
                std::sort(v.begin(), v.end(), std::greater<uint32_t>());
                distinct += v.size();
                for (size_t i = 0; i < v.size(); i++) { tot += v[i]; if (i < slots_[k].size()) best += v[i]; }
            }
            std::fprintf(stderr, "[vulkan] %llu distinct experts used; a cache holding the hottest would serve %.0f%% of lookups\n",
                         (unsigned long long)distinct, tot ? 100.0 * best / tot : 0.0);
        }
        save_stats();
        if (trace_) std::fclose(trace_);
        if (pred_ready_) {
            if (pred_job_.valid()) pred_job_.get();
            pred_.save();
            std::fprintf(stderr, "[vulkan] expert predictor: %llu training steps, loss %.3f, %.2fs\n",
                         (unsigned long long)pred_.trained(), pred_.loss(), t_pred_);
        }
    }

    void reset() override {
        ple_reader_.wait_async();
        ple_prefetched_pos_ = -1;
        ple_prefetched_n_ = 0;
        pos_ = 0;
        prefer_window_reuse_ = false;
        if (paged_kv_) kv_reset_all();
        gpu_.begin();
        gpu_.fill_zero(conv_state_);
        gpu_.fill_zero(rec_state_);
        gpu_.fill_zero(ple_state_);
        if (draft_) gpu_.fill_zero(hlast_);
        gpu_.submit_wait();
    }
    int pos() const override { return pos_; }
    int max_ctx() const override { return max_ctx_; }
    const char* name() const override { return "vulkan"; }
    bool cache_stats(CacheStats& s) const override {
        s.hits = hits_;
        s.misses = misses_;
        s.cached = 0;
        for (const auto& pool : slots_)
            for (const Slot& sl : pool) s.cached += sl.key >= 0;
        s.experts = n_keys();
        return true;
    }

    void save_state() override {
        gpu_.begin();
        gpu_.copy(conv_state_, 0, conv_saved_, 0, conv_state_->size);
        gpu_.copy(rec_state_, 0, rec_saved_, 0, rec_state_->size);
        gpu_.copy(ple_state_, 0, ple_saved_, 0, ple_state_->size);
        if (draft_) gpu_.copy(hlast_, 0, hlast_saved_, 0, hlast_->size);
        gpu_.submit_wait();
        saved_pos_ = pos_;
    }
    void restore_state() override {
        gpu_.begin();
        gpu_.copy(conv_saved_, 0, conv_state_, 0, conv_state_->size);
        gpu_.copy(rec_saved_, 0, rec_state_, 0, rec_state_->size);
        gpu_.copy(ple_saved_, 0, ple_state_, 0, ple_state_->size);
        if (draft_) gpu_.copy(hlast_saved_, 0, hlast_, 0, hlast_->size);
        gpu_.submit_wait();
        pos_ = saved_pos_;
        if (paged_kv_) kv_restore(saved_pos_);
    }

    void forward(const int* tokens, int n, float* logits) override {
        forward_output(tokens, n, logits, nullptr);
    }
    bool try_forward_greedy(int token, int& winner) override {
        if (!gpu_select_) return false;
        forward_output(&token, 1, nullptr, &winner);
        return true;
    }
    int stream_batch(int remaining, int limit) const {
        if (remaining <= limit) return remaining;
        // A second streamed pass reads all layers' missed experts again. Give it
        // enough tokens to hide those transfers. A small CPU-only tail is cheaper to keep.
        if (remaining % limit < stream_min_) return limit;
        const int passes = 1 + (remaining - 1) / limit;
        const int average = 1 + (remaining - 1) / passes;
        return std::min(limit, ((average + NSMALL - 1) / NSMALL) * NSMALL);
    }
    void forward_output(const int* tokens, int n, float* logits, int* winner) {
        check_tokens(tokens, n);
        const bool long_first_prompt = tune_prompt_cache_ && pos_ == 0 && n >= STREAM_MIN;
        const bool phase_trace = std::getenv("QW_PHASE_TRACE") && std::atoi(std::getenv("QW_PHASE_TRACE")) != 0 && n >= STREAM_MIN;
        const auto pt_start = phase_trace ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        // Start Chunk-0 PLE random-access I/O immediately so it overlaps ensure_kv, stream_prepare, w_.embed, and Layer 0.
        if (ple_hist_ && n >= stream_min_) {
            for (int i = 0; i < n; i++) toks_[pos_ + i] = tokens[i];
            if (ple_reader_.direct() && ple_layer_ > 0 && stream_min_ > 0 &&
                !(ple_prefetched_pos_ == pos_ && ple_prefetched_n_ > 0)) {
                const int auto_chunk = lease_cap_ >= 12288 ? std::min(NMAX, lease_cap_) : (n <= 12288 ? n : 8192);
                const int limit = stream_chunk_ ? stream_chunk_ : auto_chunk;
                int m0 = std::min(limit, n);
                if (c_.moe_inter % 64 && c_.top_k > 0)
                    m0 = std::min(m0, (65535 - c_.n_experts) * NT / c_.top_k);
                m0 = stream_batch(n, m0);
                if (m0 > 0 && m0 <= host_cap_) {
                    ple_prefetched_pos_ = pos_;
                    ple_prefetched_n_ = m0;
                    ple_reader_.start_async(toks_.data(), pos_, m0, (float*)hemb_->map);
                }
            }
        }
        // Reserve the growing K/V cache before lending the remaining VRAM to a streamed prompt.
        const int kv_needed = pos_ + n + (draft_ && pos_ + n < max_ctx_);
        if (kv_needed > kv_cap_) {
            if (filling_) fills_landed();
            ensure_kv(kv_needed);
        }
        const auto pt_after_kv = phase_trace ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        double pt_prep_s = 0, pt_chunk_s = 0, pt_mtp_s = 0;
        for (int done = 0; done < n;) {
            const int rem = n - done, p0 = pos_;
            bool stream = stream_min_ > 0 && rem >= stream_min_;
            // With zero-allocation cache leasing, run prompts up to lease_cap_ (down to 12K on 24 GB GPUs).
            const int auto_chunk = lease_cap_ >= 12288 ? std::min(NMAX, lease_cap_) : (rem <= 12288 ? rem : 8192);
            const int limit = stream_chunk_ ? stream_chunk_ : auto_chunk;
            int m = std::min(stream ? limit : NSMALL, rem);
            const auto pt0 = phase_trace ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            if (stream) {  // the largest chunk whose buffers the expert cache can lend
                // Untiled experts use one Y workgroup per NT rows, rounded up per expert.
                if (c_.moe_inter % 64 && c_.top_k > 0)
                    m = std::min(m, (65535 - c_.n_experts) * NT / c_.top_k);
                // Borrow only enough cache for the balanced pass we will actually dispatch.
                m = stream_batch(rem, m);
                int cap = (m + NSMALL - 1) / NSMALL * NSMALL;
                while (cap >= NSMALL && !stream_prepare(cap)) cap -= NSMALL;
                stream = cap >= NSMALL;
                if (!stream) m = std::min(NSMALL, rem);
                else if (cap < m) m = stream_batch(rem, cap);
            }
            int next_ple_n = 0;
            if (stream && ple_hist_ && ple_reader_.direct() && ple_layer_ >= 0 && done + m < n) {
                const int next_rem = n - (done + m);
                if (next_rem >= stream_min_) {
                    int nm = std::min(limit, next_rem);
                    if (c_.moe_inter % 64 && c_.top_k > 0)
                        nm = std::min(nm, (65535 - c_.n_experts) * NT / c_.top_k);
                    nm = stream_batch(next_rem, nm);
                    if (nm <= host_cap_ && nm <= acts_cap_) next_ple_n = nm;
                }
            }
            const auto pt1 = phase_trace ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            if (stream && std::getenv("QW_PROFILE"))
                std::fprintf(stderr, "[vulkan] streamed prompt chunk: %d tokens at position %d\n", m, p0);
            forward_chunk(tokens + done, m, done + m == n ? logits : nullptr, false, stream,
                          done + m == n ? winner : nullptr, next_ple_n);
            const auto pt2 = phase_trace ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            if (draft_) {  // keep the draft block's KV cache in step
                for (int o = 0; o < m; o += NSMALL)
                    mtp_run(tokens + done + o, std::min(NSMALL, m - o), p0 + o, true, 0, o);
            }
            const auto pt3 = phase_trace ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            if (phase_trace) {
                pt_prep_s += std::chrono::duration<double>(pt1 - pt0).count();
                pt_chunk_s += std::chrono::duration<double>(pt2 - pt1).count();
                pt_mtp_s += std::chrono::duration<double>(pt3 - pt2).count();
            }
            done += m;
        }
        if (long_first_prompt) {
            // A single long prompt can outvote hundreds of subsequent decode windows.
            // Keep its frequent experts as a prior while allowing generation to replace them.
            for (auto& count : recent_) count = std::min(count, 4u);
            prefer_window_reuse_ = true;
        }
        const auto pt_before_back = phase_trace ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        if (stream_[0] || stream_[1] || acts_cap_ > NSMALL) stream_give_back();
        if (phase_trace) {
            const auto pt_end = std::chrono::steady_clock::now();
            auto ms = [](auto d) { return 1000.0 * std::chrono::duration<double>(d).count(); };
            std::fprintf(stderr,
                         "[phase] n=%d total=%.1fms | kv_grow=%.1fms prep=%.1fms (host=%.1fms acts=%.1fms stream_buf=%.1fms) "
                         "chunk=%.1fms mtp=%.1fms give_back=%.1fms (free_acts=%.1fms realloc=%.1fms copy=%.1fms)\n",
                         n, ms(pt_end - pt_start), ms(pt_after_kv - pt_start), 1000.0 * pt_prep_s,
                         1000.0 * pt_host_res_, 1000.0 * pt_acts_alloc_, 1000.0 * pt_stream_alloc_,
                         1000.0 * pt_chunk_s, 1000.0 * pt_mtp_s, ms(pt_end - pt_before_back),
                         1000.0 * pt_gb_free_, 1000.0 * pt_gb_realloc_, 1000.0 * pt_gb_copy_);
        }
    }

    // ---- speculative decoding with the MTP draft block ----------------------------------------------------
    // The block sees, at position p + 1, the trunk's residual streams of position p and the token at p + 1. Its
    // KV cache is filled from the real trunk states (after every pass); a draft chains its own output instead.
    int max_draft() const override { return draft_; }

    int draft(int token, int n, int* out) override {
        n = std::min({n, mtp_steps_, max_ctx_ - pos_ - 2});
        int cnt = 0;
        for (int k = 0; k < n; k++) {
            // A prefix shortlist only affects the proposal. Verification always uses the full head.
            // Use the full proposal vocabulary following an out-of-shortlist token.
            const int width = draft_vocab_ > 0 && token < draft_vocab_ ? std::min(c_.vocab, draft_vocab_) : c_.vocab;
            mtp_run(&token, 1, pos_ + k, k == 0, width);
            int best;
            const TokenResult result = gpu_select_ ? *reinterpret_cast<const TokenResult*>(hlog_->map) : TokenResult{};
            // Near the cutoff, use the original double sum to preserve the draft decision.
            if (gpu_select_ && result.token < (uint32_t)width && std::isfinite(result.sum) &&
                std::abs(result.sum - 1.0 / DRAFT_P_MIN) > 1e-4) {
                if (1.0 / result.sum < DRAFT_P_MIN) break;
                best = (int)result.token;
            } else {
                if (gpu_select_) {
                    gpu_.begin();
                    gpu_.copy(logits_.b, logits_.off, hlog_, 0, (VkDeviceSize)width * 4);
                    gpu_.barrier();
                    gpu_.submit_wait();
                }
                const float* row = reinterpret_cast<const float*>(hlog_->map);
                mlogits_.assign(row, row + width);
                best = (int)(std::max_element(mlogits_.begin(), mlogits_.end()) - mlogits_.begin());
                double sum = 0;
                for (float v : mlogits_) sum += std::exp((double)(v - mlogits_[best]));
                if (1.0 / sum < DRAFT_P_MIN) break;
            }
            out[cnt++] = token = best;
        }
        return cnt;
    }

    void forward_all(const int* tokens, int n, float* logits) override {
        verify(tokens, n, logits, nullptr);
    }

    bool try_verify_greedy(const int* tokens, int n, int* winners) override {
        if (!gpu_select_) return false;
        verify(tokens, n, nullptr, winners);
        return true;
    }

    void verify(const int* tokens, int n, float* logits, int* winners) {
        if (n < 1 || n > draft_ + 1) throw std::runtime_error("forward_all: bad token count");
        check_tokens(tokens, n);
        spec_pos0_ = pos_;
        spec_toks_.assign(tokens, tokens + n);
        forward_chunk(tokens, n, logits, true, false, winners);
    }

    void accept(int keep) override {
        const int n = (int)spec_toks_.size();
        if (keep < 1 || keep > n) throw std::runtime_error("accept: bad count");
        if (keep < n) {  // roll the recurrent state back to the snapshot taken after token keep - 1
            gpu_.begin();
            gpu_.copy(conv_snap_, (VkDeviceSize)(keep - 1) * conv_state_->size, conv_state_, 0, conv_state_->size);
            gpu_.copy(rec_snap_, (VkDeviceSize)(keep - 1) * rec_state_->size, rec_state_, 0, rec_state_->size);
            if (ple_hist_)  // the normed rows of this pass are still in the conv input buffer
                gpu_.copy(ppad_.b, ppad_.off + (VkDeviceSize)keep * c_.hc_dim() * 4, ple_state_, 0, (VkDeviceSize)ple_hist_ * c_.hc_dim() * 4);
            gpu_.submit_wait();
            pos_ = spec_pos0_ + keep;
        }
        mtp_run(spec_toks_.data(), keep, spec_pos0_, true);
        spec_toks_.clear();
    }

private:
    void check_tokens(const int* tokens, int n) const {
        if (pos_ + n > max_ctx_) throw std::runtime_error("context overflow");
        for (int t = 0; t < n; t++)
            if (tokens[t] < 0 || tokens[t] >= c_.vocab) throw std::runtime_error("token id out of range");
    }

    const Q4Config& c_;
    const Q4Weights& w_;
    int max_ctx_;
    VkDeviceSize sys_free0_ = 0, kv_bytes_ = 0;
    int kv_cap_ = 0, n_kv_slots_ = 0;  // tokens the K/V caches hold now, full-attention layers in them
    // Block-indexed paged KV cache (KVFlash-style): fixed VRAM block pool + growing host RAM backing + page table.
    static constexpr uint32_t KV_HOST_BIT = 0x80000000u;
    struct KvLayer {
        int blk_size = 64;             // tokens per block (matches QSA compress when > 0)
        int vram_blks = 0;             // fixed physical slots in VRAM
        int host_blks = 0;             // currently allocated blocks in host RAM
        int max_blks = 0;              // blocks needed for max_ctx_
        VkDeviceSize blk_bytes = 0;    // bytes per block for K (same for V)
        VkDeviceSize vram_off = 0;     // byte offset in kcache_ / vcache_
        VkDeviceSize host_off = 0;     // byte offset in hkcache_ / hvcache_
        VkDeviceSize tbl_off = 0;      // byte offset in kv_tbl_
        uint64_t clock = 0;
        std::vector<int32_t> slot_to_blk;   // [vram_blks] -> logical block or -1
        std::vector<uint64_t> slot_last;    // [vram_blks] -> last use clock
        std::vector<uint8_t> slot_dirty;    // [vram_blks] -> 1 if VRAM newer than host RAM
        std::vector<uint32_t> blk_to_ent;   // [max_blks]  -> vram slot or KV_HOST_BIT
    };
    struct KvKernels { const char *write, *dense, *masked, *expand; };
    KvKernels kv_kernels_{"qk_norm_rope_kv16_paged", "attention_kv16_paged", "attention_qsa_kv16_paged", nullptr};
    int kv_bits_ = 16;
    bool contiguous_i8_ = false;
    bool paged_kv_ = false;
    int kv_resident_tokens_ = 8192;
    std::vector<KvLayer> kv_layers_;
    Buf* hkcache_ = nullptr;           // full-context K backing in host RAM (Mem::HostRead)
    Buf* hvcache_ = nullptr;           // full-context V backing in host RAM (Mem::HostRead)
    Buf* kv_tbl_ = nullptr;            // device-readable block tables (Mem::HostUpload)
    uint64_t kv_page_hits_ = 0, kv_page_misses_ = 0, kv_page_evicts_ = 0, kv_page_writebacks_ = 0, kv_host_fallbacks_ = 0;
    uint64_t kv_prompt_stage_bytes_ = 0;
    VulkanOptions opt_;
    int pos_ = 0, saved_pos_ = 0;
    Gpu gpu_;
    Arena arena_;
    Uploader up_;
    Uploader fill_up_;                        // cache fills: repacked in parallel, uploaded without waiting
    ThreadPool cpu_;
    Ptr mmq_codes_, mmq_meta_;
    bool pack_routes_ = false;
    bool prompt_fuse_ = false;
    bool hc_down_pack_ = true;
    int dense_i8_ = 0;
    int dense_i8_min_ = 1024;
    bool dense_i8_f32_ = false;
    Q4PleReader ple_reader_;
    int ple_layer_ = -1;
    int ple_prefetched_pos_ = -1, ple_prefetched_n_ = 0;
    bool sparse_prompt_ = !std::getenv("QW_SPARSE_PROMPT") || std::atoi(std::getenv("QW_SPARSE_PROMPT")) != 0;
    bool project_qsa_ = std::getenv("QW_PROJECT_QSA") && std::atoi(std::getenv("QW_PROJECT_QSA")) != 0;
    QsaIndexer qsa_;

    std::vector<GLayer> L_;
    GM output_;
    GHc hc_head_;
    // MTP draft block (layer index c_.n_layers of L_ / w_.layers)
    int draft_ = 0, mtp_steps_ = 0, spec_pos0_ = 0;
    std::vector<int> spec_toks_;
    int draft_vocab_ = std::getenv("QW_DRAFT_VOCAB") ? std::atoi(std::getenv("QW_DRAFT_VOCAB")) : 0;
    std::vector<float> mlogits_;
    bool gpu_select_ = std::getenv("QW_GPU_SELECT") && std::atoi(std::getenv("QW_GPU_SELECT")) != 0;
    Ptr select_tiles_, plan_entries_, plan_tokens_;
    bool gpu_route_ = std::getenv("QW_GPU_ROUTE") && std::atoi(std::getenv("QW_GPU_ROUTE")) != 0;
    Buf* plan_locations_ = nullptr;
    Buf* plan_result_ = nullptr;  // resident rows, distinct resident experts, row per selection
    static constexpr uint32_t PLAN_CAP = 128;
    struct TokenResult { float maximum; uint32_t token; float sum; };
    static_assert(sizeof(TokenResult) == 12);
    void select_tokens(int rows, bool confidence, int width) {
        struct PC { uint64_t src, dst; uint32_t width, merge, confidence; };
        const uint32_t tiles = groups(width, 1024);
        gpu_.dispatch("token_select", PC{logits_.addr(), select_tiles_.addr(), (uint32_t)width, 0, confidence}, tiles, rows);
        gpu_.barrier();
        gpu_.dispatch("token_select", PC{select_tiles_.addr(), hlog_->addr, tiles, 1, confidence}, 1, rows);
    }
    GM mtp_eh_;
    GHc mtp_head_;
    Ptr mtp_enorm_, mtp_hnorm_, mx_, mh_, mcat_, men_, memb_;
    Buf* hme_ = nullptr;          // token embeddings of the draft block's rows (CPU -> GPU)
    Buf* hlast_ = nullptr;        // trunk residual of the last position, waiting for the token that follows it
    Buf* hlast_saved_ = nullptr;
    Buf* conv_snap_ = nullptr;    // recurrent state after each token of a speculative pass, [draft_][state]
    Buf* rec_snap_ = nullptr;
    Ptr rope_;
    std::vector<int> slot_;      // per layer: index into the full-attn or linear-attn state arrays
    std::vector<int> qsa_slot_;  // per layer: index into hqsa_ or -1
    std::vector<int> toks_;      // token at every position (PLE n-gram context)
    int ple_hist_ = 0, mask_words_ = 1;

    // activations (device local)
    // The injection logits live in inj_ and inj2_ in turn (inj_cur_ = the latest), so that one dispatch can
    // read a mixer's logits and write the next one's. QW_HC_FUSE=0 keeps the separate hyper-connection steps.
    Ptr inj2_, inj_cur_;
    bool inj_parts_ = false;                  // inj_cur_ holds per-stream parts [t][s][j] (written by q4_hc_step)
    bool all_inject_f32_ = false;
    bool hc_fuse_ = !(std::getenv("QW_HC_FUSE") && std::atoi(std::getenv("QW_HC_FUSE")) == 0);
    Ptr x_, xnorm_, gate_, lo_, inj_, xn_, mix_, qkv_, z_, a_, b_, core_, qg_, kb_, vb_, qo_, att_, part_, sact_, sy_, sgate_, act_, ey_, cy16_;
    Ptr rlogits_, selw_, comb_, sel_, logits_, emb_, pkey_, pval_, pgated_, ppad_, xq_, xs_;
    bool use_dp4a_ = false, qx_valid_ = false;
    uint64_t qx_x_ = 0;
    int qx_n_ = 0, qx_cols_ = 0, qx_stride_ = 0;
    Buf* kcache_ = nullptr;
    Buf* vcache_ = nullptr;
    Buf* conv_state_ = nullptr;
    Buf* rec_state_ = nullptr;
    Buf* ple_state_ = nullptr;
    Buf* conv_saved_ = nullptr;
    Buf* rec_saved_ = nullptr;
    Buf* ple_saved_ = nullptr;
    // host-visible
    Buf* hx_ = nullptr;     // token embeddings (short decode batches include all residual streams)
    Buf* hemb_ = nullptr;   // PLE n-gram embeddings of the current chunk
    Buf* hsel_ = nullptr;   // selected expert ids of the current layer, [host_cap_ * top_k]
    Buf* hlog_ = nullptr;   // final logits
    Buf* hqsa_ = nullptr;   // block inputs or projected keys of the QSA layers (GPU -> CPU)
    Buf* hmask_ = nullptr;  // QSA selection bitmask, [host_cap_][mask_words] (CPU -> GPU)
    VkDeviceSize qsa_layer_stride_ = 0, hqsa_query_off_ = 0;
    bool qsa_all_idx_k_ = false;
    int qsa_min_cr_ = 1;
    bool trunk_broadcast_ = false;

    // experts
    struct Slot { Buf* buf = nullptr; VkDeviceSize off = 0; int key = -1; uint64_t tick = 0; };
    std::vector<std::vector<Slot>> slots_;    // VRAM cache, one pool per slot-size class
    std::vector<VkDeviceSize> cls_size_;
    std::vector<std::pair<int, int>> where_;  // key (layer * n_experts + expert) -> (class, slot) or (-1, -1)
    std::vector<int> pending_;                // keys to bring into the cache at the start of the next pass
    std::vector<std::vector<int>> per_;       // scratch: selections per expert
    std::vector<int> cpu_experts_;
    std::vector<float> cg_, cu_, cx_, cy_f32_;
    bool paired_experts_ = std::getenv("QW_PAIRED_EXPERTS") && std::atoi(std::getenv("QW_PAIRED_EXPERTS")) != 0;
    std::vector<gq::GMat> cmats_;
    std::vector<uint64_t> usage_;             // selection counts per key (persisted)
    std::vector<uint32_t> recent_;            // the same for this session only
    bool tune_prompt_cache_ = false, prefer_window_reuse_ = false;
    std::vector<float> heat_;                 // QW_EMA=passes: use counts decayed with that time constant
    float ema_ = 0, ema_margin_ = 2.5f;
    // QW_PRED=1: the cache follows a model trained while the engine runs (expert_predictor.h)
    ExpertPredictor pred_;
    bool use_pred_ = false, pred_ready_ = false;
    float pred_margin_ = 1.f;
    double t_pred_ = 0;
    std::future<void> pred_job_;
    std::vector<std::pair<int, uint32_t>> pass_used_;
    float heat(int key) const { return use_pred_ ? pred_.score(key) : ema_ > 0 ? heat_[key] : (float)recent_[key]; }
    float fill_margin() const { return use_pred_ ? pred_margin_ : ema_ > 0 ? ema_margin_ : (float)FILL_MARGIN; }
    FILE* trace_ = nullptr;                   // QW_TRACE=path: tokens and expert selections of every pass
    Buf* hxn_ = nullptr;                      // block input of the layer (GPU -> CPU)
    Buf* htab_ = nullptr;                     // entries | toks | comb tables written by the CPU
    Buf* hcy_ = nullptr;                      // expert outputs computed on the CPU (CPU -> GPU)
    VkDeviceSize htab_toks_ = 0, htab_comb_ = 0;
    std::vector<uint8_t> fresh_;              // per key: filled in this pass, upload not known to be finished
    std::vector<int> fill_keys_;              // the keys with fresh_ set
    bool filling_ = false;                    // cache fills are being repacked or uploaded (copy engine)
    bool arena_fill_ = false;                 // fills are direct async copies from xarena_ (no staging conflict)
    std::future<void> fill_job_;              // the repack; valid until the upload has been started
    std::atomic<bool> fill_repacked_{false};
    bool window_timing_ = std::getenv("QW_WINDOW_TIMING") && std::atoi(std::getenv("QW_WINDOW_TIMING")) != 0;
    double t_tab_ = 0, t_sub_ = 0, t_tail_ = 0;
    double lag_t_[16] = {}, lag_cpu_[16] = {}; uint64_t lag_n_[16] = {}, lag_late_[16] = {}, lag_x_[16] = {};  // by missed experts
    double t_rec_ = 0, t_lag_ = 0;            // recording between two layers' syncs; GPU part outlasting the CPU part
    uint64_t n_lag_ = 0;
    bool prof_lag_ = std::getenv("QW_PROFILE") && std::atoi(std::getenv("QW_PROFILE")) >= 3;
    std::chrono::steady_clock::time_point moe_end_{};
    // Long prompts (stream_prepare .. stream_give_back): chunks of up to NMAX tokens, the uncached experts of
    // every layer streamed into one of two VRAM regions a layer ahead of the trunk.
    int stream_min_ = STREAM_MIN, stream_chunk_ = 0, stream_threads_ = 12;
    Buf* acts_ = nullptr;                        // the activations, sized for acts_cap_ tokens
    Buf* small_acts_ = nullptr;                  // persistent NSMALL activations preserved during a leased prompt
    Buf* lease_acts_ = nullptr;                  // tail expert-cache buffer leased in-place for prompt activations
    Buf* lease_stream_[2] = {nullptr, nullptr};  // tail expert-cache buffers leased in-place for streamed experts
    int lease_cls_ = -1, lease_cap_ = 0;
    bool leased_ = false;
    std::vector<Slot> leased_slots_;
    int acts_cap_ = 0, host_cap_ = 0;
    Buf* stream_[2] = {nullptr, nullptr};        // VRAM regions, layer l uses stream_[l & 1]
    Buf* sstage_[2] = {nullptr, nullptr};        // their staging buffers (host), without the arena
    std::vector<Buf*> xarena_;                   // per layer: all its experts in slot layout, host memory (build_arena)
    bool borrowing_ = false, stream_on_ = false;
    std::vector<std::pair<int, size_t>> borrowed_;  // (class, slots) of the cache buffers released for the above
    std::vector<std::vector<int>> stream_list_;  // per layer: the experts streamed, in region order
    std::vector<int> stream_idx_;                // key -> prefetched slot, -1 when cached or left for demand copying
    std::thread stream_thread_;
    std::atomic<size_t> stream_next_{0};
    std::mutex stream_mu_;
    std::condition_variable stream_cv_;
    int stream_synced_ = -1, stream_landed_ = -1;  // last layer whose routing has synced / whose experts are on the card
    uint64_t streamed_ = 0, stream_bytes_ = 0, stream_demand_bytes_ = 0;
    double t_swait_ = 0, t_sback_ = 0;
    bool direct_dense_ = false;
    bool tune_5090_prompt_ = false;
    std::vector<float> qsa_x_;                // sparse attention: the layer input and the block mask, built in
    std::vector<uint32_t> qsa_mask_;          // ordinary memory
    double t_emb_ = 0,t_qwait_ = 0, t_qsel_ = 0, t_qupd_ = 0;  // embeddings; sparse attention: GPU wait, selection, key update  // parts of the CPU time, and the rest of a pass
    double t_gpu_ = 0, t_cpu_ = 0, t_fill_ = 0;  // seconds per stage of the MoE sync (QW_PROFILE)
    uint64_t tick_ = 0, hits_ = 0, misses_ = 0, fills_ = 0;
    // With the arena, a layer's missed experts can be copied from host memory inside the layer's own submission
    // and run on the GPU at once (xdirect_max_ per layer): into a cache slot when the expert earns one, else
    // into a scratch region.
    int xdirect_max_ = 16;
    bool direct_limit_set_ = false;
    int direct_limit(int rows) const {
        // Reused experts amortize a transfer over many prompt rows. Keep the
        // small decode scratch allocation and admit extra experts to resident slots.
        if (!direct_limit_set_ && tune_prompt_cache_ && rows >= 128 && rows < STREAM_MIN)
            return std::clamp(rows / 4, xdirect_max_, 128);
        return xdirect_max_;
    }
    // Share of a layer's missed experts that is copied. It follows the balance: after the CPU has finished its
    // experts, the GPU part of the layer should just have finished too (QW_DIRECT_FRAC fixes it).
    float xdirect_frac_ = 0.4f;
    bool xdirect_tune_ = true;
    double xfrac_sum_ = 0;
    uint64_t xfrac_n_ = 0;
    Buf* xscratch_ = nullptr;
    std::vector<std::vector<int>> victims_;   // per class: the coldest slots at the start of the pass, coldest first
    std::vector<size_t> vnext_;
    std::vector<uint64_t> xbase_;             // per expert of the layer: address in the scratch region, or 0
    std::vector<int> xmiss_;
    struct XCopy { Buf* dst; VkDeviceSize doff; int e; };
    std::vector<XCopy> xcopies_;
    uint64_t direct_ = 0, xcopied_ = 0;       // lookups served from the scratch region; experts copied in a layer
    // QW_TAIL_SKIP=N (Strata's "route tail skip", where N = 7 is the default): a missed expert that every token of
    // the pass routes at rank N or lower (1 = the strongest of the top_k) is left out instead of computed. At 7
    // that is about 40% of the missed experts in generation, for about a sixth more speed. Off by default: in 25
    // contexts the next token changed in 4 and the top logits moved by 1.1 to 9.4 (CLAUDE.md).
    int tail_skip_ = std::getenv("QW_TAIL_SKIP") ? std::atoi(std::getenv("QW_TAIL_SKIP")) : 0;
    std::vector<uint8_t> xskip_;
    std::vector<int> xskip_idx_;
    uint64_t skipped_ = 0, cpu_exp_n_ = 0;    // lookups left out; experts (not lookups) computed on the CPU

    // ---- setup ----------------------------------------------------------------------------
    // Q8_0 goes up planar, a Q6_K matrix with many rows (the output head) repacked; anything else is dequantized
    // to f32 (small or float tensors in practice).
    GM up_dense(const gq::GMat& m, bool force_f32 = false) {
        GM g;
        g.rows = m.rows;
        g.cols = m.cols;
        if (m.cols % 32) throw std::runtime_error("matrix width not a multiple of 32");
        g.q8 = m.type == GType::Q8_0 && !force_f32;
        g.q6k = m.type == GType::Q6_K && !force_f32 && m.rows > WIDE_ROWS && m.rows % 64 == 0 && m.cols % 256 == 0;
        const size_t nb = (size_t)m.cols / 32,
                     row_bytes = g.q8 ? (size_t)m.cols : g.q6k ? q6k_row_bytes(m.cols) : (size_t)m.cols * 4;
        g.w = arena_.alloc((VkDeviceSize)m.rows * row_bytes);
        if (g.q8) g.s = arena_.alloc((VkDeviceSize)m.rows * nb * 4);
        const int batch = std::max<int>(1, (int)(((size_t)48 << 20) / row_bytes));
        std::vector<uint8_t> wbuf;
        std::vector<float> sbuf;
        for (int r0 = 0; r0 < m.rows; r0 += batch) {
            const int nr = std::min(batch, m.rows - r0);
            wbuf.resize((size_t)nr * row_bytes);
            sbuf.resize((size_t)nr * nb);
            cpu_.parallel_for(nr, [&](int64_t b, int64_t e) {
                for (int64_t r = b; r < e; r++) {
                    if (g.q8) unpack_q8_row(m.row(r0 + r), m.cols, &wbuf[(size_t)r * row_bytes], &sbuf[(size_t)r * nb]);
                    else if (g.q6k) repack_q6k_row(m.row(r0 + r), m.cols, &wbuf[(size_t)r * row_bytes]);
                    else gq::dequant_row(m.type, m.row(r0 + r), m.cols, (float*)&wbuf[(size_t)r * row_bytes]);
                }
            }, 16);
            up_.put({g.w.b, g.w.off + (VkDeviceSize)r0 * row_bytes}, wbuf.data(), wbuf.size());
            if (g.q8) up_.put({g.s.b, g.s.off + (VkDeviceSize)r0 * nb * 4}, sbuf.data(), sbuf.size() * 4);
        }
        return g;
    }
    Ptr up_f32(const std::vector<float>& v) {
        Ptr p = arena_.alloc(v.size() * 4);
        up_.put(p, v.data(), v.size() * 4);
        return p;
    }
    // A float vector as a 1-row f32 matrix.
    GM up_row(const std::vector<float>& v) {
        GM g;
        g.rows = 1;
        g.cols = (int)v.size();
        g.w = up_f32(v);
        return g;
    }
    GHc up_hc(const Q4Hc& h) {
        GHc g;
        g.norm = up_f32(h.norm);
        g.down = up_dense(h.down);
        g.up = up_dense(h.up);
        g.has_inject = h.inject.data != nullptr;
        if (g.has_inject) g.inject = up_dense(h.inject, true);
        return g;
    }
    // qk_norm_rope multiplies by (1 + w); the GGUF gammas already contain the 1.
    Ptr up_norm_minus1(std::vector<float> v) {
        for (float& x : v) x -= 1.0f;
        return up_f32(v);
    }

    void upload_weights() {
        auto t0 = std::chrono::steady_clock::now();
        output_ = up_dense(w_.output);
        hc_head_ = up_hc(w_.hc_head);
        int nf = 0, nl = 0, nq = 0;
        const int n_blocks = c_.n_layers + (draft_ ? 1 : 0);
        if (draft_) {
            mtp_eh_ = up_dense(w_.mtp_eh);
            mtp_enorm_ = up_norm_minus1(w_.mtp_enorm);  // add_rmsnorm multiplies by (1 + w)
            mtp_hnorm_ = up_f32(w_.mtp_hnorm);
            mtp_head_ = up_hc(w_.mtp_head);
        }
        for (int l = 0; l < n_blocks; l++) {
            const Q4Layer& W = w_.layers[l];
            GLayer g;
            g.hc_attn = up_hc(W.hc_attn);
            g.hc_ffn = up_hc(W.hc_ffn);
            if (W.full_attn) {
                slot_.push_back(nf++);
                const bool sparse = sparse_prompt_ && gpu_.sparse_coop() && c_.idx_dim == 128 &&
                                    c_.idx_heads == 4 && c_.rope_dim <= 128 && c_.head_dim == 256 &&
                                    c_.n_heads % c_.n_kv_heads == 0 && c_.n_heads / c_.n_kv_heads <= 16;
                if ((project_qsa_ || sparse) && W.compress > 0 && qsa_.needs_select(l, 0, max_ctx_) &&
                    c_.idx_dim <= c_.n_kv_heads * c_.head_dim &&
                    (int64_t)(c_.idx_heads + 1) * c_.idx_dim <= c_.hidden &&
                    (int64_t)c_.idx_heads * c_.idx_dim <= 2LL * c_.n_heads * c_.head_dim) {
                    g.idx_q = up_dense(W.idx_q);
                    g.idx_k = up_dense(W.idx_k);
                    if (sparse) {
                        g.idx_q_norm = up_f32(W.idx_q_norm);
                        g.idx_k_norm = up_f32(W.idx_k_norm);
                    }
                }
                g.q = up_dense(W.q); g.k = up_dense(W.k); g.v = up_dense(W.v); g.o = up_dense(W.o);
                g.qn = up_norm_minus1(W.q_norm);
                g.kn = up_norm_minus1(W.k_norm);
            } else {
                slot_.push_back(nl++);
                g.qkv = up_dense(W.qkv); g.z = up_dense(W.z); g.out = up_dense(W.out);
                g.alpha = up_dense(W.alpha); g.beta = up_dense(W.beta);
                g.conv = up_f32(W.conv1d);
                g.neg_a = up_f32(W.ssm_a);
                g.dt_bias = up_f32(W.dt_bias);
                g.lnorm = up_f32(W.ssm_norm);
            }
            qsa_slot_.push_back(W.full_attn && W.compress > 0 ? nq++ : -1);
            if (W.ple) {
                g.ple_key = up_dense(W.ple_key); g.ple_value = up_dense(W.ple_value);
                g.ple_wk = up_f32(W.ple_norm_key); g.ple_wq = up_f32(W.ple_norm_query); g.ple_wc = up_f32(W.ple_norm_conv);
                g.ple_conv = up_f32(W.ple_conv1d);
            }
            g.router = up_dense(W.router);
            g.sgate = up_row(W.shared_gate);
            // the swiglu pipeline decodes gate and up with one codec
            const bool sq8 = W.sh_gate.type == GType::Q8_0 && W.sh_up.type == GType::Q8_0;
            g.sh_gate = up_dense(W.sh_gate, !sq8); g.sh_up = up_dense(W.sh_up, !sq8); g.sh_down = up_dense(W.sh_down);
            L_.push_back(g);
        }
        qsa_all_idx_k_ = nq > 0;
        qsa_min_cr_ = INT_MAX;
        all_inject_f32_ = true;
        for (size_t l = 0; l < L_.size(); l++) {
            if ((L_[l].hc_attn.has_inject && L_[l].hc_attn.inject.q8) ||
                (L_[l].hc_ffn.has_inject && L_[l].hc_ffn.inject.q8))
                all_inject_f32_ = false;
            if (qsa_slot_[l] < 0) continue;
            if (L_[l].idx_k.rows == 0 || L_[l].idx_q.rows == 0) qsa_all_idx_k_ = false;
            qsa_min_cr_ = std::min(qsa_min_cr_, std::max(1, w_.layers[l].compress));
        }
        if (qsa_min_cr_ == INT_MAX) qsa_min_cr_ = 1;
        // rope table [max_ctx][rope_dim/2] of (cos, sin), computed like the CPU path
        const int half = c_.rope_dim / 2;
        std::vector<float> rope((size_t)max_ctx_ * c_.rope_dim);
        for (int p = 0; p < max_ctx_; p++)
            for (int i = 0; i < half; i++) {
                float inv = (float)(1.0 / std::pow((double)c_.rope_theta, (2.0 * i) / c_.rope_dim));
                float ang = (float)p * inv;
                rope[(size_t)p * c_.rope_dim + 2 * i] = std::cos(ang);
                rope[(size_t)p * c_.rope_dim + 2 * i + 1] = std::sin(ang);
            }
        rope_ = up_f32(rope);
        up_.flush();
        std::fprintf(stderr, "[vulkan] dense weights uploaded in %.1fs\n",
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    }

    void alloc_state() {
        const int H = c_.hidden, HC = c_.hc_dim(), TK = c_.top_k;
        const int n_lin = (int)std::count(c_.is_full_attn.begin(), c_.is_full_attn.end(), false);
        const int n_full = (int)L_.size() - n_lin;  // includes the draft block
        ple_hist_ = c_.ple_ngram > 0 ? (c_.ple_kernel - 1) * c_.ple_ngram : 0;
        ple_layer_ = -1;
        for (int l = 0; l < c_.n_layers; l++)
            if (c_.is_ple[l]) { ple_layer_ = l; break; }
        int max_blocks = 1;
        for (size_t l = 0; l < L_.size(); l++)
            if (w_.layers[l].compress > 0) max_blocks = std::max(max_blocks, max_ctx_ / w_.layers[l].compress + 1);
        mask_words_ = (max_blocks + 31) / 32;
        toks_.assign(max_ctx_, 0);

        alloc_acts(NSMALL);
        if (gpu_route_) {
            plan_locations_ = gpu_.create((VkDeviceSize)c_.n_experts * 8, Mem::HostUpload);
            plan_result_ = gpu_.create((2 + PLAN_CAP) * 4, Mem::HostRead);
            plan_entries_ = arena_.alloc(PLAN_CAP * sizeof(ExpertEntry));
            plan_tokens_ = arena_.alloc(PLAN_CAP * 4);
        }
        if (gpu_select_) select_tiles_ = arena_.alloc((VkDeviceSize)groups(c_.vocab, 1024) * (draft_ + 1) * sizeof(TokenResult));
        logits_ = arena_.alloc((VkDeviceSize)c_.vocab * 4 * (draft_ + 1));
        const size_t max_qcols = (size_t)std::max({HC, 2 * H, c_.lin_value_dim(), c_.n_heads * c_.head_dim,
                                                   c_.shared_inter, c_.moe_inter});
        xq_ = arena_.alloc((VkDeviceSize)NT * max_qcols);
        xs_ = arena_.alloc((VkDeviceSize)NT * (max_qcols / 32) * 4);
        n_kv_slots_ = n_full;
        const char* ks = std::getenv("QW_KV_START");  // tests force growth with a small start
        const char* kp = std::getenv("QW_KV_PAGED");
        const char* kpages = std::getenv("QW_KV_PAGES");
        const char* bits = std::getenv("QW_KV_BITS");
        // An explicit legacy INT8 attention request selects its contiguous layout.
        paged_kv_ = n_full > 0 && (kp ? std::atoi(kp) != 0 : bits || !gpu_.attn_i8());
        contiguous_i8_ = !paged_kv_ && !bits && gpu_.attn_i8();
        if (!bits && paged_kv_) bits = "8";
        if (bits) {
            if (std::strcmp(bits, "8") == 0) {
                kv_bits_ = 8;
                kv_kernels_ = {"qk_norm_rope_kv8_paged", "attention_kv8_paged", "attention_qsa_kv8_paged", "kv_expand_8"};
            } else if (std::strcmp(bits, "4") == 0) {
                kv_bits_ = 4;
                kv_kernels_ = {"qk_norm_rope_kv4_paged", "attention_kv4_paged", "attention_qsa_kv4_paged", "kv_expand_4"};
            } else if (std::strcmp(bits, "16") != 0) throw std::runtime_error("QW_KV_BITS must be 4, 8 or 16");
        }
        if (kv_bits_ != 16 && !paged_kv_) throw std::runtime_error("quantized KV requires paged Vulkan KV");
        if (kpages) kv_resident_tokens_ = std::max(1, std::atoi(kpages));
        else if (paged_kv_ && kv_bits_ <= 8 && sys_free0_ >= (24ull << 30))
            kv_resident_tokens_ = std::min(max_ctx_, 32768);
        if (paged_kv_) {
            const int head_bytes = kv_bits_ == 16 ? c_.head_dim * 2 : (c_.head_dim / 32) * (1 + kv_bits_) * 4;
            const VkDeviceSize tok_bytes = (VkDeviceSize)c_.n_kv_heads * head_bytes;
            kv_cap_ = std::min(max_ctx_, ks ? std::max(1, std::atoi(ks)) : std::max(KV_START, kv_resident_tokens_));
            kv_layers_.assign(n_full, {});
            VkDeviceSize vram_total = 0, host_total = 0, tbl_total = 0;
            for (size_t l = 0; l < L_.size(); l++) {
                if (!w_.layers[l].full_attn) continue;
                const int s = slot_[l];
                KvLayer& L = kv_layers_[s];
                const int cr = w_.layers[l].compress;
                int bs = cr > 0 ? cr : 64;
                if (bs < 64 && kv_resident_tokens_ >= 64 && max_ctx_ >= 128 && (64 % bs == 0)) bs = 64;
                else if (bs < 16 && kv_resident_tokens_ >= 16 && max_ctx_ >= 128 && (16 % bs == 0)) bs = 16;
                L.blk_size = bs;
                L.max_blks = (max_ctx_ + L.blk_size - 1) / L.blk_size;
                L.vram_blks = std::max(1, std::min(L.max_blks, (kv_resident_tokens_ + L.blk_size - 1) / L.blk_size));
                L.host_blks = std::max(1, std::min(L.max_blks, (kv_cap_ + L.blk_size - 1) / L.blk_size));
                L.blk_bytes = (VkDeviceSize)L.blk_size * tok_bytes;
                L.vram_off = vram_total;
                L.host_off = host_total;
                L.tbl_off = tbl_total;
                vram_total += (VkDeviceSize)L.vram_blks * L.blk_bytes;
                host_total += (VkDeviceSize)L.host_blks * L.blk_bytes;
                tbl_total += align256((VkDeviceSize)L.max_blks * 4);
                L.slot_to_blk.assign(L.vram_blks, -1);
                L.slot_last.assign(L.vram_blks, 0);
                L.slot_dirty.assign(L.vram_blks, 0);
                L.blk_to_ent.assign(L.max_blks, KV_HOST_BIT);
            }
            kv_bytes_ = 2 * vram_total;
            kcache_ = gpu_.create(std::max<VkDeviceSize>(vram_total, 256), Mem::Device);
            vcache_ = gpu_.create(std::max<VkDeviceSize>(vram_total, 256), Mem::Device);
            hkcache_ = gpu_.create(std::max<VkDeviceSize>(host_total, 256), Mem::HostRead);
            hvcache_ = gpu_.create(std::max<VkDeviceSize>(host_total, 256), Mem::HostRead);
            kv_tbl_ = gpu_.create(std::max<VkDeviceSize>(tbl_total, 256), Mem::HostUpload);
            std::fprintf(stderr, "[vulkan] paged KV cache: %d resident tokens/layer (%.1f MB VRAM fixed, %.1f MB host backing), %d-bit\n",
                         std::min(max_ctx_, kv_resident_tokens_), kv_bytes_ / 1048576.0, 2.0 * host_total / 1048576.0, kv_bits_);
        } else {
            kv_cap_ = std::min(max_ctx_, ks ? std::max(1, std::atoi(ks)) : KV_START);
            const VkDeviceSize kv = (VkDeviceSize)n_full * kv_layer_bytes(kv_cap_);
            kv_bytes_ = 2 * kv;
            kcache_ = gpu_.create(std::max<VkDeviceSize>(kv, 256), Mem::Device);
            vcache_ = gpu_.create(std::max<VkDeviceSize>(kv, 256), Mem::Device);
        }
        const VkDeviceSize cs = std::max<VkDeviceSize>((VkDeviceSize)n_lin * (c_.conv_kernel - 1) * c_.conv_dim() * 4, 256);
        const VkDeviceSize rs = std::max<VkDeviceSize>((VkDeviceSize)n_lin * c_.lin_v_heads * c_.lin_k_dim * c_.lin_v_dim * 4, 256);
        const VkDeviceSize ps = std::max<VkDeviceSize>((VkDeviceSize)ple_hist_ * HC * 4, 256);
        conv_state_ = gpu_.create(cs, Mem::Device);
        rec_state_ = gpu_.create(rs, Mem::Device);
        ple_state_ = gpu_.create(ps, Mem::Device);
        conv_saved_ = gpu_.create(cs, Mem::Device);
        rec_saved_ = gpu_.create(rs, Mem::Device);
        ple_saved_ = gpu_.create(ps, Mem::Device);
        if (draft_) {
            hme_ = gpu_.create((VkDeviceSize)NSMALL * H * 4, Mem::HostUpload);
            hlast_ = gpu_.create((VkDeviceSize)HC * 4, Mem::Device);
            hlast_saved_ = gpu_.create((VkDeviceSize)HC * 4, Mem::Device);
            conv_snap_ = gpu_.create(cs * draft_, Mem::Device);
            rec_snap_ = gpu_.create(rs * draft_, Mem::Device);
        }
        hcy_ = gpu_.create((VkDeviceSize)NSMALL * TK * H * 2, Mem::HostUpload);
        hlog_ = gpu_.create((VkDeviceSize)std::max(c_.vocab, 3) * 4 * (draft_ + 1), Mem::HostRead);
        if (!reserve_prompt_host(std::min(NMAX, max_ctx_)) &&
            !reserve_prompt_host(std::min(8192, max_ctx_)) &&
            !reserve_prompt_host(std::min(NSMALL, max_ctx_)))
            throw std::runtime_error("could not allocate host buffers for prompt processing");
    }

    // Allocate a larger set only when a real prompt can use it. If any allocation
    // fails, the previous set is still valid and the caller can try a smaller chunk.
    bool reserve_prompt_host(int cap) {
        if (cap <= host_cap_) return true;
        ple_reader_.wait_async();
        ple_prefetched_pos_ = -1;
        ple_prefetched_n_ = 0;
        const VkDeviceSize n = cap, h = c_.hidden, ne = n * c_.top_k;
        const VkDeviceSize toks = align256(ne * sizeof(ExpertEntry)), comb = align256(toks + ne * 4);
        const size_t layers = std::count_if(qsa_slot_.begin(), qsa_slot_.end(), [](int slot) { return slot >= 0; });
        VkDeviceSize per_qsa = align256(std::max<VkDeviceSize>(n * h * 4, 256));
        VkDeviceSize query_tail = 0;
        if (qsa_all_idx_k_) {
            const VkDeviceSize max_blocks = (VkDeviceSize)(max_ctx_ / std::max(1, qsa_min_cr_) + 2);
            per_qsa = align256(std::max<VkDeviceSize>({(n + max_blocks) * c_.idx_dim * 4,
                                                       (VkDeviceSize)GEMM_MIN * h * 4, 256}));
            query_tail = align256(std::max<VkDeviceSize>(n * c_.idx_dim * std::max(1, c_.idx_heads) * 4, 256));
        }
        const VkDeviceSize hqsa_bytes = std::max<VkDeviceSize>(layers * per_qsa + query_tail, 256);
        struct Request { Buf*& slot; VkDeviceSize size; Mem kind; Buf* next = nullptr; };
        Request requests[] = {
            {hx_, std::max(n * h, std::min<VkDeviceSize>(n, NT) * c_.hc_dim()) * 4, Mem::HostUpload},
            {hemb_, ple_hist_ ? n * h * 4 : 256, Mem::HostUpload},
            {hsel_, ne * 4, Mem::HostRead},
            {hxn_, std::max<VkDeviceSize>(std::min<VkDeviceSize>(n, NSMALL) * h * 4, 256), Mem::HostRead},
            {htab_, comb + ne * 4, Mem::HostUpload},
            {hqsa_, hqsa_bytes, Mem::HostRead},
            {hmask_, std::max<VkDeviceSize>(n * mask_words_ * 4, 256), Mem::HostUpload}
        };
        for (auto& request : requests) {
            if (request.size > gpu_.max_buffer_size()) return false;
        }
        for (auto& request : requests) {
            request.next = gpu_.create(request.size, request.kind, true);
            if (!request.next) {
                for (auto& allocated : requests) if (allocated.next) gpu_.destroy(allocated.next);
                return false;
            }
        }
        for (auto& request : requests) {
            if (request.slot) gpu_.destroy(request.slot);
            request.slot = request.next;
        }
        htab_toks_ = toks;
        htab_comb_ = comb;
        qsa_layer_stride_ = per_qsa;
        hqsa_query_off_ = query_tail ? layers * per_qsa : 0;
        host_cap_ = cap;
        return true;
    }

    // The per-token activations for chunks of up to `cap` tokens, laid out in one buffer (buf == nullptr: only
    // the size). Buffers that only the CPU-expert path and the draft block use stay at NSMALL rows.
    VkDeviceSize layout_acts(Buf* buf, int cap) {
        const int H = c_.hidden, HC = c_.hc_dim(), TK = c_.top_k;
        const size_t n = (size_t)cap, sm = (size_t)std::min(cap, NSMALL);
        VkDeviceSize off = 0;
        auto bytes = [&](VkDeviceSize b) {
            Ptr p{buf, off};
            off += align256(b);
            return p;
        };
        auto act = [&](size_t floats) { return bytes((VkDeviceSize)floats * 4); };
        x_ = act(n * HC);
        inj_ = act(n * c_.hc * c_.hc);  // room for the per-stream parts of the fused step
        inj2_ = act(n * c_.hc * c_.hc);
        inj_cur_ = inj_;
        xn_ = act(n * H);
        mix_ = act(n * H);
        act_ = act(n * TK * c_.moe_inter);
        ey_ = act(n * TK * H);
        cy16_ = bytes((VkDeviceSize)sm * TK * H * 2);
        if (draft_) {
            mx_ = act(sm * HC);
            mh_ = act(sm * HC);
            mcat_ = act(sm * HC * 2);
            men_ = act(sm * H);
            memb_ = act(sm * H);
        }
        if (ple_hist_) emb_ = act(n * H);

        // These stages run in order on the compute queue. Only their outputs above
        // survive into the next stage, so their temporary buffers share one range.
        const auto scratch = off;
        xnorm_ = act(n * HC);
        gate_ = act(n * HC);
        lo_ = act(n * c_.hc_rank);
        auto end = off;
        off = scratch;
        qkv_ = act(n * c_.conv_dim());
        z_ = act(n * c_.lin_value_dim());
        a_ = act(n * c_.lin_v_heads);
        b_ = act(n * c_.lin_v_heads);
        core_ = act(n * c_.lin_value_dim());
        end = std::max(end, off);
        off = scratch;
        qg_ = act(n * c_.n_heads * c_.head_dim * 2);
        kb_ = act(n * c_.n_kv_heads * c_.head_dim);
        vb_ = act(n * c_.n_kv_heads * c_.head_dim);
        qo_ = act(n * c_.n_heads * c_.head_dim);
        att_ = act(n * c_.n_heads * c_.head_dim);
        // attention_result slices untiled batches into at most ATT_PART_MAX rows per dispatch.
        part_ = act((size_t)ATT_PART_MAX * c_.n_heads * (c_.head_dim + 2));
        end = std::max(end, off);
        off = scratch;
        if (ple_hist_) {
            pkey_ = act(n * HC);
            pval_ = act(n * H);
            // q4_ple_gate finishes reading key before barrier() and writing gated per (token, stream).
            pgated_ = pkey_;
            if (cap > NSMALL) ppad_ = act((n + ple_hist_) * HC);
        }
        end = std::max(end, off);
        off = scratch;
        // During MoE the HC, DeltaNet, attention and PLE temporaries are idle.
        sact_ = act(n * c_.shared_inter);
        sy_ = act(n * H);
        sgate_ = act(n);
        rlogits_ = act(n * c_.n_experts);
        selw_ = act(n * TK);
        comb_ = bytes((VkDeviceSize)n * TK * 4);
        sel_ = bytes((VkDeviceSize)n * TK * 4);
        if (gpu_.coop_i8()) {
            const size_t values = n * std::max(H, TK * c_.moe_inter);
            mmq_codes_ = bytes(values);
            mmq_meta_ = bytes(values / 32 * 2 * sizeof(float));
        }
        end = std::max(end, off);
        if (ple_hist_ && cap <= NSMALL) {
            // Keep ppad_ disjoint from all scratch stages so speculative accept(keep < n) can roll ple_state_ back.
            off = end;
            ppad_ = act((n + ple_hist_) * HC);
            end = off;
        }
        return end;
    }
    // Keep the old mappings until the larger set fits. A failed probe can retry a smaller chunk.
    // (Re)allocates the activations; nothing may be recorded or running, and their contents are lost. The
    // VRAM comes out of the expert cache when the card has none left.
    void alloc_acts(int cap) {
        if (acts_ && acts_ != lease_acts_ && acts_ != small_acts_) gpu_.destroy(acts_);
        acts_ = nullptr;
        const VkDeviceSize need = layout_acts(nullptr, cap);
        while (vram_left() < need && release_expert_chunk()) {}
        while (!(acts_ = gpu_.create(need, Mem::Device, true)))
            if (!release_expert_chunk()) throw std::runtime_error("out of VRAM for the activations");
        layout_acts(acts_, cap);
        acts_cap_ = cap;
        qx_valid_ = false;
    }

    void unlease_buffers() {
        if (!leased_) return;
        stream_[0] = stream_[1] = nullptr;
        if (small_acts_) {
            acts_ = small_acts_;
            small_acts_ = nullptr;
            layout_acts(acts_, NSMALL);
            acts_cap_ = NSMALL;
            qx_valid_ = false;
        }
        auto& pool = slots_[lease_cls_];
        while (!leased_slots_.empty()) {
            Slot sl = leased_slots_.back();
            leased_slots_.pop_back();
            sl.key = -1;
            sl.tick = 0;
            pool.push_back(sl);
        }
        leased_ = false;
    }

    // ---- long prompts: experts streamed to the card ---------------------------------------------
    // With n tokens in a chunk nearly every expert of a layer is selected, each for about n / 50 tokens. The CPU
    // needs about 11 us per token and expert; repacking an expert and copying it to the card costs about 0.2 ms
    // whatever n is, and the GPU then runs it for all its tokens. So long prompts go through in chunks of up
    // to NMAX tokens, with all the uncached experts of a layer copied into a VRAM region while the trunk is
    // still busy with the layer before. Two regions alternate, as layer l + 1 arrives while layer l is in use.
    // The VRAM for the regions and the larger activations is borrowed from the expert cache (which matters
    // little meanwhile) and goes back when the prompt has been read.
    bool stream_prepare(int cap) {
        if (stream_[0] && stream_[1] && acts_cap_ >= cap) return true;
        if (filling_) fills_landed();
        if (leased_ && acts_cap_ < cap) unlease_buffers();
        VkDeviceSize ss = 0, cache = 0;
        for (int l = 0; l < c_.n_layers; l++) ss = std::max(ss, L_[l].slot_size);
        const VkDeviceSize region = ss * c_.n_experts;
        if (!leased_ && lease_acts_ && lease_stream_[0] && lease_stream_[1] && cap <= lease_cap_) {
            const auto th0 = std::chrono::steady_clock::now();
            if (!reserve_prompt_host(cap)) return false;
            if (xarena_.empty()) {
                for (Buf*& b : sstage_)
                    if (!b) b = gpu_.create(region, Mem::HostUpload, true);
                if (!sstage_[0] || !sstage_[1]) return false;
            }
            const auto th1 = std::chrono::steady_clock::now();
            pt_host_res_ += std::chrono::duration<double>(th1 - th0).count();
            const VkDeviceSize need_acts = layout_acts(nullptr, cap);
            auto& pool = slots_[lease_cls_];
            // Leased buffers sit at the tail of slots_[lease_cls_], with lease_acts_ ordered from
            // highest offset to 0 so popping the suffix [off < need_acts, stream0, stream1] never
            // shifts the indices of any surviving cached slots.
            while (!pool.empty()) {
                const Slot& sl = pool.back();
                const bool in_stream = sl.buf == lease_stream_[0] || sl.buf == lease_stream_[1];
                const bool in_acts = sl.buf == lease_acts_ && sl.off < need_acts;
                if (!in_stream && !in_acts) break;
                if (sl.key >= 0) where_[sl.key] = {-1, -1};
                leased_slots_.push_back(sl);
                pool.pop_back();
            }
            small_acts_ = acts_;
            acts_ = lease_acts_;
            layout_acts(acts_, cap);
            acts_cap_ = cap;
            qx_valid_ = false;
            stream_[0] = lease_stream_[0];
            stream_[1] = lease_stream_[1];
            leased_ = true;
            return true;
        }
        for (size_t k = 0; k < slots_.size(); k++) cache += slots_[k].size() * cls_size_[k];
        VkDeviceSize need = (stream_[0] ? 0 : region) + (stream_[1] ? 0 : region);
        if (acts_cap_ < cap) {
            const VkDeviceSize activation_bytes = layout_acts(nullptr, cap);
            layout_acts(acts_, acts_cap_);
            if (activation_bytes > gpu_.max_buffer_size()) return false;
            need += activation_bytes - acts_->size;
        }
        const auto th0 = std::chrono::steady_clock::now();
        if (need > vram_left() + cache || !reserve_prompt_host(cap)) return false;
        const auto th1 = std::chrono::steady_clock::now();
        pt_host_res_ += std::chrono::duration<double>(th1 - th0).count();
        borrowing_ = true;
        if (acts_cap_ < cap) alloc_acts(cap);
        const auto th2 = std::chrono::steady_clock::now();
        pt_acts_alloc_ += std::chrono::duration<double>(th2 - th1).count();
        for (Buf*& b : stream_) {
            if (b) continue;
            while (vram_left() < region && release_expert_chunk()) {}
            while (!(b = gpu_.create(region, Mem::Device, true)))
                if (!release_expert_chunk()) throw std::runtime_error("out of VRAM for the expert stream");
        }
        const auto th3 = std::chrono::steady_clock::now();
        pt_stream_alloc_ += std::chrono::duration<double>(th3 - th2).count();
        borrowing_ = false;
        if (xarena_.empty())
            for (Buf*& b : sstage_)
                if (!b) b = gpu_.create(region, Mem::HostUpload);
        return true;
    }

    // The expert arena: every expert once more in host memory the card can read, in the layout of a cache slot.
    // In generation the hottest of a layer's missed experts are copied from it inside the layer's submission
    // (moe), and a long prompt's stream is a plain copy at the speed of the link (24-25 GB/s) instead of a
    // repack into a staging buffer first (11.5 GB/s on all threads). It costs the experts' size in RAM a second
    // time and 5 s at start (27 s on the RTX 4090 machine), so it is built only when that much RAM is free
    // beside the mapped file. QW_ARENA=0 turns it off, QW_ARENA=1 skips the RAM check.
    void build_arena() {
        const char* ev = std::getenv("QW_ARENA");
        if (ev && std::atoi(ev) == 0) return;
        auto t0 = std::chrono::steady_clock::now();
        const int E = c_.n_experts;
        VkDeviceSize total = 0;
        for (const GLayer& g : L_) total += g.slot_size * E;
        if (!ev) {
            const uint64_t avail = qw_available_ram();
            const uint64_t total_ram = qw_total_ram();
            uint64_t min_free = std::max<uint64_t>(8ull << 30, total_ram / 10);
            if (const char* cap_env = std::getenv("QW_RAM_CAP_MB"); cap_env && cap_env[0]) {
                const long long mb = std::atoll(cap_env);
                if (mb > 0 && total_ram > ((uint64_t)mb << 20))
                    min_free = std::max(min_free, total_ram - ((uint64_t)mb << 20));
            }
            VkDeviceSize mapped = total;
            if (shared_arena_) {
                mapped = 0;
                // Repacked GPU formats also need native CPU rows in the GGUF.
                VkDeviceSize largest_layer = 0;
                for (size_t l = 0; l < L_.size(); l++) {
                    largest_layer = std::max(largest_layer, L_[l].slot_size * E);
                    const Q4Layer& w = w_.layers[l];
                    for (auto* matrix : {&w.ex_gate, &w.ex_up, &w.ex_down})
                        if (!native_expert_layout(matrix->type)) mapped += matrix->nbytes() * E;
                }
                mapped += largest_layer;  // current source layer during arena construction
            }
            if (avail < total + mapped + min_free) {
                std::fprintf(stderr, "[vulkan] no expert arena: it needs %.0f GB of free RAM beside the model file (keeping %.0f GB free), %.0f GB are free\n",
                             (total + mapped) / 1073741824.0, min_free / 1073741824.0, avail / 1073741824.0);
                return;
            }
        }
        total = 0;
        for (int l = 0; l < (int)L_.size(); l++) {
            Buf* b = nullptr;
            try {
                b = gpu_.create(L_[l].slot_size * E, Mem::HostRead, true);
            } catch (const std::exception&) {  // mapping failed
            }
            if (!b) {
                for (Buf* a : xarena_) gpu_.destroy(a);
                xarena_.clear();
                std::fprintf(stderr, "[vulkan] no host memory for the expert arena (layer %d): prompts stream through a repack\n", l);
                return;
            }
            xarena_.push_back(b);
            cpu_.parallel_for(E, [&](int64_t i0, int64_t i1) {
                for (int64_t e = i0; e < i1; e++) write_expert(l * E + (int)e, b->map + (size_t)e * L_[l].slot_size);
            }, 1);
            if (shared_arena_) {
                // CPU dots still need the original rows for repacked formats.
                const Q4Layer& layer = w_.layers[l];
                for (const auto* m : {&layer.ex_gate, &layer.ex_up, &layer.ex_down})
                    if (native_expert_layout(m->type)) qw_release_mapped_pages(m->data, m->nbytes() * E);
            }
            total += b->size;
        }
        std::fprintf(stderr, "[vulkan] expert arena: %.1f GB in host memory the card reads directly, filled in %.1fs\n",
                     total / 1073741824.0, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        arena_ready_ = true;
        if (const char* dv = std::getenv("QW_DIRECT"); dv) {
            direct_limit_set_ = true;
            xdirect_max_ = std::clamp(std::atoi(dv), 0, std::min(c_.n_experts, 128));
        }
        if (const char* dv = std::getenv("QW_DIRECT_FRAC")) {
            xdirect_frac_ = (float)std::atof(dv);
            xdirect_tune_ = false;
        }
        if (xdirect_max_ > 0) {
            VkDeviceSize ss = 0;
            for (const GLayer& g : L_) ss = std::max(ss, g.slot_size);
            // Promotions land directly in resident slots. A large prompt can
            // admit more experts than the temporary buffer holds.
            xscratch_ = gpu_.create(ss * std::min(xdirect_max_, 64), Mem::Device, true);
        }
    }
    // Copies from a layer's arena buffer into slots or a stream region, neighbours merged.
    static void add_copy(std::vector<VkBufferCopy>& v, VkDeviceSize src, VkDeviceSize dst, VkDeviceSize size) {
        if (!v.empty() && v.back().srcOffset + v.back().size == src && v.back().dstOffset + v.back().size == dst) v.back().size += size;
        else v.push_back(VkBufferCopy{src, dst, size});
    }

    // Starts the stream for one pass. The cache does not change during a pass, so what has to be streamed for
    // each layer is known now.
    void stream_begin(bool predict) {
        const int E = c_.n_experts, NL = c_.n_layers;
        stream_list_.assign(NL, {});
        stream_idx_.assign(L_.size() * E, -1);
        for (int l = 0; l < NL; l++)
            for (int e = 0; e < E; e++)
                if (where_[l * E + e].first < 0 && (!predict || recent_[l * E + e] >= 2)) {
                    stream_idx_[l * E + e] = (int)stream_list_[l].size();
                    stream_list_[l].push_back(e);
                }
        stream_synced_ = stream_landed_ = -1;
        stream_on_ = true;
        stream_thread_ = std::thread([this] { stream_run(); });
    }
    // The stream thread. Layer l is repacked into its staging buffer as soon as that is free, copied on the
    // copy engine once the trunk has finished layer l - 2 (which used the same region), and layer l + 1 is
    // repacked while that copy runs.
    void stream_run() {
        const int NL = c_.n_layers, E = c_.n_experts;
        if (!xarena_.empty()) {  // straight from the arena: one copy per run of neighbouring experts
            for (int l = 0; l < NL; l++) {
                {
                    std::unique_lock<std::mutex> lk(stream_mu_);
                    stream_cv_.wait(lk, [&] { return stream_synced_ >= l - 1; });
                }
                const VkDeviceSize ss = L_[l].slot_size;
                std::vector<VkBufferCopy> runs;
                for (size_t i = 0; i < stream_list_[l].size(); i++) add_copy(runs, (VkDeviceSize)stream_list_[l][i] * ss, i * ss, ss);
                std::vector<std::pair<Buf*, VkBufferCopy>> copies;
                for (const VkBufferCopy& r : runs) copies.push_back({stream_[l & 1], r});
                if (!copies.empty()) gpu_.async_copies(xarena_[l], copies);
                stream_bytes_ += stream_list_[l].size() * ss;
                gpu_.async_wait();
                {
                    std::lock_guard<std::mutex> lk(stream_mu_);
                    stream_landed_ = l;
                }
                stream_cv_.notify_all();
            }
            return;
        }
        std::vector<std::thread> workers;
        auto repack = [&](int l) {
            const std::vector<int>& list = stream_list_[l];
            stream_next_.store(0);
            const size_t nt = std::min<size_t>((size_t)stream_threads_, list.size());
            for (size_t t = 0; t < nt; t++)
                workers.emplace_back([this, l, E, &list] {
                    uint8_t* dst = sstage_[l & 1]->map;
                    const VkDeviceSize ss = L_[l].slot_size;
                    for (size_t i; (i = stream_next_.fetch_add(1)) < list.size();)
                        write_expert(l * E + list[i], dst + i * ss);
                });
        };
        auto join = [&] {
            for (auto& w : workers) w.join();
            workers.clear();
        };
        repack(0);
        for (int l = 0; l < NL; l++) {
            join();
            {
                std::unique_lock<std::mutex> lk(stream_mu_);
                stream_cv_.wait(lk, [&] { return stream_synced_ >= l - 1; });
            }
            const VkDeviceSize bytes = stream_list_[l].size() * L_[l].slot_size;
            if (bytes) gpu_.async_copies(sstage_[l & 1], {{stream_[l & 1], VkBufferCopy{0, 0, bytes}}});
            stream_bytes_ += bytes;
            if (l + 1 < NL) repack(l + 1);
            gpu_.async_wait();
            {
                std::lock_guard<std::mutex> lk(stream_mu_);
                stream_landed_ = l;
            }
            stream_cv_.notify_all();
        }
        join();
    }
    // The trunk has synced after routing layer l: everything of the layers before it has run.
    void stream_synced(int l) {
        {
            std::lock_guard<std::mutex> lk(stream_mu_);
            stream_synced_ = l;
        }
        stream_cv_.notify_all();
    }
    void stream_wait(int l) {
        auto t0 = std::chrono::steady_clock::now();
        std::unique_lock<std::mutex> lk(stream_mu_);
        stream_cv_.wait(lk, [&] { return stream_landed_ >= l; });
        t_swait_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }
    void stream_end() {
        stream_thread_.join();
        stream_on_ = false;
    }

    // The prompt has been read: the regions and the large activations go, the cache buffers that were released
    // for them come back and take the hottest experts that are not cached.
    double pt_host_res_ = 0, pt_acts_alloc_ = 0, pt_stream_alloc_ = 0;
    double pt_gb_free_ = 0, pt_gb_realloc_ = 0, pt_gb_copy_ = 0;
    void stream_give_back() {
        auto t0 = std::chrono::steady_clock::now();
        if (leased_) {
            unlease_buffers();
        } else {
            for (Buf*& b : stream_) {
                if (b) gpu_.destroy(b);
                b = nullptr;
            }
            if (acts_cap_ > NSMALL) alloc_acts(NSMALL);
        }
        const auto tg1 = std::chrono::steady_clock::now();
        pt_gb_free_ += std::chrono::duration<double>(tg1 - t0).count();
        for (auto [k, cnt] : borrowed_) {
            const VkDeviceSize size = cnt * cls_size_[k];
            if (vram_left() < size) continue;
            Buf* b = gpu_.create(size, Mem::Device, true);
            if (!b) continue;
            for (size_t i = 0; i < cnt; i++) slots_[k].push_back({b, i * cls_size_[k], -1, 0});
        }
        borrowed_.clear();
        const auto tg2 = std::chrono::steady_clock::now();
        pt_gb_realloc_ += std::chrono::duration<double>(tg2 - tg1).count();
        std::vector<std::pair<int, int>> todo;  // (key, slot)
        for (size_t k = 0; k < slots_.size(); k++) {
            std::vector<int> empty, cand;
            for (int i = 0; i < (int)slots_[k].size(); i++)
                if (slots_[k][i].key < 0) empty.push_back(i);
            if (empty.empty()) continue;
            for (int key = 0; key < (int)n_keys(); key++)
                if (L_[key / c_.n_experts].cls == (int)k && where_[key].first < 0) cand.push_back(key);
            // Prime the hottest subset on the 5090 so async copy-engine refill completes
            // without contesting PCIe during initial decode; remaining empty slots promote on demand.
            const size_t eager = (tune_5090_prompt_ && xscratch_ && xdirect_frac_ > 0)
                                     ? std::min<size_t>((empty.size() + 3) / 4, 896)
                                     : empty.size();
            const size_t nf = std::min(eager, cand.size());
            std::partial_sort(cand.begin(), cand.begin() + nf, cand.end(), [&](int a, int b) {
                if (heat(a) != heat(b)) return heat(a) > heat(b);
                return usage_[a] != usage_[b] ? usage_[a] > usage_[b] : a < b;
            });
            for (size_t i = 0; i < nf; i++) {
                slots_[k][empty[i]].key = cand[i];
                where_[cand[i]] = {(int)k, empty[i]};
                todo.push_back({cand[i], empty[i]});
            }
        }
        if (!xarena_.empty() && !todo.empty()) {
            std::sort(todo.begin(), todo.end());
            if (gpu_.copy_engine() && !filling_) {
                std::vector<Gpu::CopyOp> ops;
                ops.reserve(todo.size());
                for (auto [key, slot] : todo) {
                    const int l = key / c_.n_experts;
                    const Slot& sl = slots_[where_[key].first][slot];
                    ops.push_back({xarena_[l], sl.buf,
                                   VkBufferCopy{(VkDeviceSize)(key % c_.n_experts) * L_[l].slot_size, sl.off, L_[l].slot_size}});
                    fresh_[key] = 1;
                    fill_keys_.push_back(key);
                }
                gpu_.async_copies_multi(ops);
                filling_ = true;
                arena_fill_ = true;
            } else {
                gpu_.begin();
                for (auto [key, slot] : todo) {
                    const int l = key / c_.n_experts;
                    const Slot& sl = slots_[where_[key].first][slot];
                    gpu_.copy(xarena_[l], (VkDeviceSize)(key % c_.n_experts) * L_[l].slot_size, sl.buf, sl.off, L_[l].slot_size);
                }
                gpu_.barrier();
                gpu_.submit_wait();
            }
            todo.clear();
        }
        const auto tg3 = std::chrono::steady_clock::now();
        pt_gb_copy_ += std::chrono::duration<double>(tg3 - tg2).count();
        // repacked on all threads straight into a staging buffer, a buffer's worth at a time
        Buf* st = sstage_[0];
        for (size_t i = 0; st && i < todo.size();) {
            std::vector<VkDeviceSize> offs;
            VkDeviceSize used = 0;
            while (i + offs.size() < todo.size()) {
                const VkDeviceSize ss = L_[todo[i + offs.size()].first / c_.n_experts].slot_size;
                if (used + ss > st->size) break;
                offs.push_back(used);
                used += ss;
            }
            cpu_.parallel_for((int64_t)offs.size(), [&](int64_t b, int64_t e) {
                for (int64_t j = b; j < e; j++) write_expert(todo[i + j].first, st->map + offs[j]);
            }, 1);
            std::vector<std::pair<Buf*, VkBufferCopy>> copies;
            for (size_t j = 0; j < offs.size(); j++) {
                const int key = todo[i + j].first;
                const Slot& sl = slots_[where_[key].first][todo[i + j].second];
                copies.push_back({sl.buf, VkBufferCopy{offs[j], sl.off, L_[key / c_.n_experts].slot_size}});
            }
            gpu_.aux_copies(st, copies);
            i += offs.size();
        }
        t_sback_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }

    // ---- experts ------------------------------------------------------------------------------
    size_t n_keys() const { return L_.size() * c_.n_experts; }
    uint64_t slot_addr(std::pair<int, int> cs) const { return slots_[cs.first][cs.second].buf->addr + slots_[cs.first][cs.second].off; }

    static void write_part(const gq::GMat& m, uint8_t* d, uint32_t s_off_rel) {
        if (m.type == GType::Q6_K) {
            for (int r = 0; r < m.rows; r++) repack_q6k_row(m.row(r), m.cols, d + (size_t)r * q6k_row_bytes(m.cols));
            return;
        }
        if (m.type != GType::Q8_0) { std::memcpy(d, m.data, m.nbytes()); return; }
        float* s = (float*)(d + s_off_rel);
        for (int r = 0; r < m.rows; r++) unpack_q8_row(m.row(r), m.cols, d + (size_t)r * m.cols, s + (size_t)r * (m.cols / 32));
    }
    void write_expert(int key, uint8_t* d) const {
        const int l = key / c_.n_experts, e = key % c_.n_experts;
        const Q4Layer& W = w_.layers[l];
        const GLayer& g = L_[l];
        if (arena_ready_ && shared_arena_) {
            std::memcpy(d, xarena_[l]->map + (size_t)e * g.slot_size, g.slot_size);
            return;
        }
        write_part(W.ex_gate.slice(e), d, g.s_gate);
        write_part(W.ex_up.slice(e), d + g.off_up, g.s_up - g.off_up);
        write_part(W.ex_down.slice(e), d + g.off_down, g.s_down - g.off_down);
    }

    static const char* codec(GType t) {
        switch (t) {
            case GType::Q4_K: return "q4k";
            case GType::Q5_K: return "q5k";
            case GType::Q6_K: return "q6k";
            case GType::Q8_0: return "q8";
            case GType::Q5_1: return "q51";
            default: return nullptr;
        }
    }

    // VRAM we may still take: what was free on the card at start (over all processes, when the driver can tell)
    // less our own buffers and a margin. Windows only counts a buffer once it is used, hence the bookkeeping.
    VkDeviceSize vram_left() const {
        const VkDeviceSize own = gpu_.allocated_device();
        VkDeviceSize free = gpu_.device_free();
        if (sys_free0_) free = std::min<VkDeviceSize>(free, sys_free0_ > own ? sys_free0_ - own : 0);
        return free > VRAM_MARGIN ? free - VRAM_MARGIN : 0;
    }

    // Gives one buffer of expert slots back (of the class with the most slots). False when the cache is empty.
    bool release_expert_chunk() {
        size_t k = 0;
        for (size_t i = 1; i < slots_.size(); i++)
            if (slots_[i].size() > slots_[k].size()) k = i;
        if (slots_.empty() || slots_[k].empty()) return false;
        Buf* b = slots_[k].back().buf;
        if (b == lease_acts_ || b == lease_stream_[0] || b == lease_stream_[1]) {
            lease_acts_ = lease_stream_[0] = lease_stream_[1] = nullptr;
            lease_cap_ = 0;
            lease_cls_ = -1;
        }
        size_t cnt = 0;
        while (!slots_[k].empty() && slots_[k].back().buf == b) {
            if (slots_[k].back().key >= 0) where_[slots_[k].back().key] = {-1, -1};
            slots_[k].pop_back();
            cnt++;
        }
        if (borrowing_) borrowed_.push_back({(int)k, cnt});
        gpu_.destroy(b);
        return true;
    }

    // Grows the K/V caches to hold `tokens` positions (doubling, up to the context limit). The VRAM comes out
    // of the expert cache when the card has none left. Call between passes: nothing may be recorded or running.
    VkDeviceSize kv_layer_bytes(int cap) const {
        const VkDeviceSize rows = (VkDeviceSize)cap * c_.n_kv_heads;
        return contiguous_i8_ ? ((rows + 1) / 2) * 528 : rows * c_.head_dim * sizeof(uint16_t);
    }

    void kv_reset_all() {
        for (auto& L : kv_layers_) {
            std::fill(L.slot_to_blk.begin(), L.slot_to_blk.end(), -1);
            std::fill(L.slot_last.begin(), L.slot_last.end(), 0);
            std::fill(L.slot_dirty.begin(), L.slot_dirty.end(), 0);
            std::fill(L.blk_to_ent.begin(), L.blk_to_ent.end(), KV_HOST_BIT);
            L.clock = 0;
        }
    }

    void kv_restore(int saved_pos) {
        for (auto& L : kv_layers_) {
            const int keep_blks = (saved_pos + L.blk_size - 1) / L.blk_size;
            for (int v = 0; v < L.vram_blks; v++) {
                if (L.slot_to_blk[v] >= keep_blks) {
                    L.blk_to_ent[L.slot_to_blk[v]] = KV_HOST_BIT;
                    L.slot_to_blk[v] = -1;
                    L.slot_dirty[v] = 0;
                    L.slot_last[v] = 0;
                }
            }
            for (int b = keep_blks; b < L.max_blks; b++) L.blk_to_ent[b] = KV_HOST_BIT;
        }
    }

    void kv_flush_table(int s, int nblks) {
        const KvLayer& L = kv_layers_[s];
        const int cnt = std::min(nblks, L.max_blks);
        if (cnt > 0) std::memcpy(kv_tbl_->map + L.tbl_off, L.blk_to_ent.data(), (size_t)cnt * 4);
    }

    // Pins the write blocks for [pos, pos + n) in VRAM (as many trailing blocks as fit in the pool).
    // Returns [pin_b0, pin_b1] (inclusive) of the blocks pinned in VRAM for this write.
    std::pair<int, int> kv_pin_write(int s, int pos, int n) {
        KvLayer& L = kv_layers_[s];
        const int b0 = pos / L.blk_size, b1 = (pos + n - 1) / L.blk_size;
        const int pin_b0 = std::max(b0, b1 - L.vram_blks + 1);
        const bool partial_b0 = (pos % L.blk_size) != 0;
        bool need_wb_barrier = false;
        // Any block in [b0, pin_b0) will be written directly to host RAM.
        for (int b = b0; b < pin_b0; b++) {
            const uint32_t ent = L.blk_to_ent[b];
            if ((ent & KV_HOST_BIT) == 0) {
                const int v = (int)ent;
                if (b == b0 && partial_b0 && L.slot_dirty[v]) {
                    gpu_.copy(kcache_, L.vram_off + (VkDeviceSize)v * L.blk_bytes, hkcache_, L.host_off + (VkDeviceSize)b * L.blk_bytes, L.blk_bytes);
                    gpu_.copy(vcache_, L.vram_off + (VkDeviceSize)v * L.blk_bytes, hvcache_, L.host_off + (VkDeviceSize)b * L.blk_bytes, L.blk_bytes);
                    kv_page_writebacks_++;
                    need_wb_barrier = true;
                }
                L.slot_to_blk[v] = -1;
                L.slot_dirty[v] = 0;
                L.slot_last[v] = 0;
                L.blk_to_ent[b] = KV_HOST_BIT;
                kv_page_evicts_++;
            }
        }
        bool load_partial_b0 = false;
        int partial_slot = -1;
        for (int b = pin_b0; b <= b1; b++) {
            const uint32_t ent = L.blk_to_ent[b];
            if ((ent & KV_HOST_BIT) == 0) {
                const int v = (int)ent;
                L.slot_last[v] = ++L.clock;
                L.slot_dirty[v] = 1;
                continue;
            }
            // Pick LRU victim slot not belonging to [pin_b0, b1].
            int victim = -1;
            uint64_t best_t = UINT64_MAX;
            for (int v = 0; v < L.vram_blks; v++) {
                const int ob = L.slot_to_blk[v];
                if (ob >= pin_b0 && ob <= b1) continue;
                if (ob < 0) { victim = v; break; }
                if (L.slot_last[v] < best_t) { best_t = L.slot_last[v]; victim = v; }
            }
            const int ob = L.slot_to_blk[victim];
            if (ob >= 0) {
                if (L.slot_dirty[victim]) {
                    gpu_.copy(kcache_, L.vram_off + (VkDeviceSize)victim * L.blk_bytes, hkcache_, L.host_off + (VkDeviceSize)ob * L.blk_bytes, L.blk_bytes);
                    gpu_.copy(vcache_, L.vram_off + (VkDeviceSize)victim * L.blk_bytes, hvcache_, L.host_off + (VkDeviceSize)ob * L.blk_bytes, L.blk_bytes);
                    kv_page_writebacks_++;
                    need_wb_barrier = true;
                }
                L.blk_to_ent[ob] = KV_HOST_BIT;
                kv_page_evicts_++;
            }
            L.slot_to_blk[victim] = b;
            L.slot_last[victim] = ++L.clock;
            L.slot_dirty[victim] = 1;
            L.blk_to_ent[b] = (uint32_t)victim;
            if (b == b0 && partial_b0) { load_partial_b0 = true; partial_slot = victim; }
        }
        if (need_wb_barrier) gpu_.barrier();
        if (load_partial_b0) {
            gpu_.copy(hkcache_, L.host_off + (VkDeviceSize)b0 * L.blk_bytes, kcache_, L.vram_off + (VkDeviceSize)partial_slot * L.blk_bytes, L.blk_bytes);
            gpu_.copy(hvcache_, L.host_off + (VkDeviceSize)b0 * L.blk_bytes, vcache_, L.vram_off + (VkDeviceSize)partial_slot * L.blk_bytes, L.blk_bytes);
            gpu_.barrier();
        }
        return {pin_b0, b1};
    }

    // Stages required read blocks into VRAM (evicting LRU unpinned slots); overflow stays in host RAM.
    void kv_stage_read(int s, const std::vector<int>& req, int pin_b0, int pin_b1) {
        KvLayer& L = kv_layers_[s];
        std::vector<uint8_t> prot(L.vram_blks, 0);
        for (int b = pin_b0; b <= pin_b1; b++) {
            const uint32_t ent = L.blk_to_ent[b];
            if ((ent & KV_HOST_BIT) == 0) prot[ent] = 1;
        }
        std::vector<int> miss;
        for (int b : req) {
            const uint32_t ent = L.blk_to_ent[b];
            if ((ent & KV_HOST_BIT) == 0) {
                L.slot_last[ent] = ++L.clock;
                prot[ent] = 1;
                kv_page_hits_++;
            } else {
                miss.push_back(b);
                kv_page_misses_++;
            }
        }
        if (miss.empty()) return;
        struct Swap { int slot, old_blk, new_blk; bool dirty; };
        std::vector<Swap> swaps;
        swaps.reserve(miss.size());
        for (int b : miss) {
            int victim = -1;
            uint64_t best_t = UINT64_MAX;
            for (int v = 0; v < L.vram_blks; v++) {
                if (prot[v]) continue;
                if (L.slot_to_blk[v] < 0) { victim = v; break; }
                if (L.slot_last[v] < best_t) { best_t = L.slot_last[v]; victim = v; }
            }
            if (victim < 0) {
                kv_host_fallbacks_++;
                continue;
            }
            prot[victim] = 1;
            const int ob = L.slot_to_blk[victim];
            const bool dirty = ob >= 0 && L.slot_dirty[victim] != 0;
            swaps.push_back({victim, ob, b, dirty});
            if (ob >= 0) { L.blk_to_ent[ob] = KV_HOST_BIT; kv_page_evicts_++; }
            L.slot_to_blk[victim] = b;
            L.slot_dirty[victim] = 0;
            L.slot_last[victim] = ++L.clock;
            L.blk_to_ent[b] = (uint32_t)victim;
        }
        bool wb = false;
        for (const auto& sw : swaps) {
            if (!sw.dirty) continue;
            gpu_.copy(kcache_, L.vram_off + (VkDeviceSize)sw.slot * L.blk_bytes, hkcache_, L.host_off + (VkDeviceSize)sw.old_blk * L.blk_bytes, L.blk_bytes);
            gpu_.copy(vcache_, L.vram_off + (VkDeviceSize)sw.slot * L.blk_bytes, hvcache_, L.host_off + (VkDeviceSize)sw.old_blk * L.blk_bytes, L.blk_bytes);
            kv_page_writebacks_++;
            wb = true;
        }
        if (wb) gpu_.barrier();
        if (!swaps.empty()) {
            for (const auto& sw : swaps) {
                gpu_.copy(hkcache_, L.host_off + (VkDeviceSize)sw.new_blk * L.blk_bytes, kcache_, L.vram_off + (VkDeviceSize)sw.slot * L.blk_bytes, L.blk_bytes);
                gpu_.copy(hvcache_, L.host_off + (VkDeviceSize)sw.new_blk * L.blk_bytes, vcache_, L.vram_off + (VkDeviceSize)sw.slot * L.blk_bytes, L.blk_bytes);
            }
            gpu_.barrier();
        }
    }

    // Grows the K/V caches to hold `tokens` positions (doubling, up to the context limit).
    // In paged mode only the host RAM backing grows; VRAM stays fixed.
    void ensure_kv(int tokens) {
        if (tokens <= kv_cap_) return;
        const int cap = (int)std::min<int64_t>(max_ctx_, std::max<int64_t>(2ll * kv_cap_, tokens));
        if (paged_kv_) {
            VkDeviceSize host_total = 0;
            std::vector<int> new_blks(n_kv_slots_);
            std::vector<VkDeviceSize> new_off(n_kv_slots_);
            for (int s = 0; s < n_kv_slots_; s++) {
                new_blks[s] = std::max(1, std::min(kv_layers_[s].max_blks, (cap + kv_layers_[s].blk_size - 1) / kv_layers_[s].blk_size));
                new_off[s] = host_total;
                host_total += (VkDeviceSize)new_blks[s] * kv_layers_[s].blk_bytes;
            }
            Buf* nk = gpu_.create(std::max<VkDeviceSize>(host_total, 256), Mem::HostRead);
            Buf* nv = gpu_.create(std::max<VkDeviceSize>(host_total, 256), Mem::HostRead);
            for (int s = 0; s < n_kv_slots_; s++) {
                const VkDeviceSize old_sz = (VkDeviceSize)kv_layers_[s].host_blks * kv_layers_[s].blk_bytes;
                std::memcpy(nk->map + new_off[s], hkcache_->map + kv_layers_[s].host_off, old_sz);
                std::memcpy(nv->map + new_off[s], hvcache_->map + kv_layers_[s].host_off, old_sz);
                kv_layers_[s].host_blks = new_blks[s];
                kv_layers_[s].host_off = new_off[s];
            }
            gpu_.destroy(hkcache_);
            gpu_.destroy(hvcache_);
            hkcache_ = nk;
            hvcache_ = nv;
            kv_cap_ = cap;
            std::fprintf(stderr, "[vulkan] paged KV host backing grown to %d tokens (%.1f MB RAM; VRAM unchanged at %.1f MB)\n",
                         cap, 2.0 * host_total / 1048576.0, kv_bytes_ / 1048576.0);
            return;
        }
        const VkDeviceSize old_layer = kv_layer_bytes(kv_cap_), new_layer = kv_layer_bytes(cap);
        const VkDeviceSize size = (VkDeviceSize)n_kv_slots_ * new_layer;
        Buf* nb[2] = {nullptr, nullptr};
        for (Buf*& b : nb) {
            while (vram_left() < size && release_expert_chunk()) {}
            while (!(b = gpu_.create(size, Mem::Device, true)))
                if (!release_expert_chunk()) throw std::runtime_error("out of VRAM growing the K/V caches");
        }
        gpu_.begin();
        for (int s = 0; s < n_kv_slots_; s++) {
            gpu_.copy(kcache_, (VkDeviceSize)s * old_layer, nb[0], (VkDeviceSize)s * new_layer, old_layer);
            gpu_.copy(vcache_, (VkDeviceSize)s * old_layer, nb[1], (VkDeviceSize)s * new_layer, old_layer);
        }
        gpu_.submit_wait();
        gpu_.destroy(kcache_);
        gpu_.destroy(vcache_);
        kcache_ = nb[0];
        vcache_ = nb[1];
        kv_cap_ = cap;
        size_t n_slots = 0;
        for (auto& s : slots_) n_slots += s.size();
        std::fprintf(stderr, "[vulkan] K/V caches grown to %d tokens (%.1f GB); %zu expert slots cached\n", cap,
                     2 * size / 1073741824.0, n_slots);
    }

    void setup_experts() {
        // per-layer slot layout: [gate][up][down], Q8_0 parts as planar weights followed by their scales
        for (int l = 0; l < (int)L_.size(); l++) {
            const Q4Layer& W = w_.layers[l];
            GLayer& g = L_[l];
            const char* cu = codec(W.ex_gate.type);
            const char* cd = codec(W.ex_down.type);
            if (!cu || !cd || W.ex_gate.type != W.ex_up.type || W.ex_gate.type == GType::Q5_1)
                throw std::runtime_error(std::string("layer ") + std::to_string(l) + ": unsupported expert quantization " +
                                         gtype_name(W.ex_gate.type) + "/" + gtype_name(W.ex_up.type) + "/" + gtype_name(W.ex_down.type));
            g.pipe_up = std::string("q4_expert_") + cu + "_swiglu";
            g.pipe_down = std::string("q4_expert_") + cd;
            const std::string gpref = gpu_.coop() ? "q4_gemm_coop_expert_" : "q4_gemm_expert_";
            g.gemm_up = gpref + cu + "_swiglu";
            g.gemm_down = gpref + cd;
            if (gpu_.coop_i8()) {
                g.mmq_up = std::string("mmq_expert_") + cu + "_swiglu";
                g.mmq_up_packed = g.mmq_up + "_packed";
                g.mmq_down = std::string("mmq_expert_") + cd;
            }
            auto planar_w = [](const gq::GMat& m) { return (uint32_t)align256((VkDeviceSize)m.rows * m.cols); };
            const gq::GMat ga = W.ex_gate.slice(0), ua = W.ex_up.slice(0), da = W.ex_down.slice(0);
            VkDeviceSize o = 0;
            g.s_gate = (uint32_t)o + (ga.type == GType::Q8_0 ? planar_w(ga) : 0);
            o += expert_part_bytes(ga);
            g.off_up = (uint32_t)o;
            g.s_up = (uint32_t)o + (ua.type == GType::Q8_0 ? planar_w(ua) : 0);
            o += expert_part_bytes(ua);
            g.off_down = (uint32_t)o;
            g.s_down = (uint32_t)o + (da.type == GType::Q8_0 ? planar_w(da) : 0);
            o += expert_part_bytes(da);
            g.slot_size = o;
            auto it = std::find(cls_size_.begin(), cls_size_.end(), o);
            g.cls = (int)(it - cls_size_.begin());
            if (it == cls_size_.end()) cls_size_.push_back(o);
        }
        usage_.assign(n_keys(), 0);
        recent_.assign(n_keys(), 0);
        if (const char* ev = std::getenv("QW_EMA")) ema_ = (float)std::atof(ev);
        if (const char* ev = std::getenv("QW_EMA_MARGIN")) ema_margin_ = (float)std::atof(ev);
        heat_.assign(n_keys(), 0.f);
        use_pred_ = std::getenv("QW_PRED") != nullptr;
        if (const char* ev = std::getenv("QW_PRED_MARGIN")) pred_margin_ = (float)std::atof(ev);
        load_stats();

        // VRAM cache: the budget is split between the slot-size classes in proportion to their experts' bytes.
        // It never takes VRAM that is not free right now: an overcommitted card makes Windows move buffers
        // to system memory, which slows every shader down.
        const VkDeviceSize own = gpu_.allocated_device(), left = vram_left();
        VkDeviceSize budget = opt_.expert_cache_set ? (VkDeviceSize)opt_.expert_cache_mb << 20 : sys_free0_ ? ~0ull : AUTO_CACHE;
        budget = std::min(budget, left);
        if (sys_free0_)
            std::fprintf(stderr, "[vulkan] VRAM: %.1f GB free at start, %.1f GB dense weights and state, %.1f GB K/V caches "
                                 "for the first %d tokens of context, %.1f GB left for experts\n",
                         sys_free0_ / 1073741824.0, (own - kv_bytes_) / 1073741824.0, kv_bytes_ / 1073741824.0, kv_cap_,
                         left / 1073741824.0);
        const size_t nc = cls_size_.size();
        std::vector<size_t> cls_keys(nc, 0);
        VkDeviceSize total = 0;
        for (int l = 0; l < (int)L_.size(); l++) {
            cls_keys[L_[l].cls] += c_.n_experts;
            total += L_[l].slot_size * c_.n_experts;
        }
        // With a trained usage profile, choose size-class quotas for the experts
        // preload() would prefer if all slots shared a single byte budget.
        std::vector<size_t> profiled_slots;
        const char* profile = std::getenv("QW_CLASS_PROFILE");
        if (profile && std::atoi(profile) && std::any_of(usage_.begin(), usage_.end(), [](uint64_t n) { return n != 0; })) {
            std::vector<int> keys(n_keys());
            std::iota(keys.begin(), keys.end(), 0);
            std::stable_sort(keys.begin(), keys.end(), [&](int a, int b) { return usage_[a] > usage_[b]; });
            profiled_slots.resize(nc);
            VkDeviceSize remaining = budget;
            for (int key : keys) {
                const size_t cls = L_[key / c_.n_experts].cls;
                if (cls_size_[cls] <= remaining) {
                    ++profiled_slots[cls];
                    remaining -= cls_size_[cls];
                }
            }
        }
        slots_.resize(nc);
        std::vector<size_t> wants(nc, 0);
        size_t dom_k = 0;
        for (size_t k = 0; k < nc; k++) {
            const double share = (double)(cls_size_[k] * cls_keys[k]) / (double)total;
            wants[k] = profiled_slots.empty() ? std::min<size_t>(cls_keys[k], (size_t)(budget * share / cls_size_[k]))
                                              : profiled_slots[k];
            if (wants[k] * cls_size_[k] > wants[dom_k] * cls_size_[dom_k]) dom_k = k;
        }
        VkDeviceSize max_ss = 0;
        for (int l = 0; l < c_.n_layers; l++) max_ss = std::max(max_ss, L_[l].slot_size);
        const VkDeviceSize region = max_ss * c_.n_experts;
        size_t n_slots = 0;
        VkDeviceSize slot_bytes = 0;
        for (size_t k = 0; k < nc; k++) {
            const size_t want = wants[k];
            const VkDeviceSize cs = cls_size_[k];
            size_t regular_want = want;
            int chosen_cap = 0;
            size_t s_stream = 0, s_acts = 0;
            if (k == dom_k && gpu_.copy_engine() && region <= gpu_.max_buffer_size()) {
                s_stream = (size_t)((region + cs - 1) / cs);
                const int max_try = (std::min(NMAX, max_ctx_) + NSMALL - 1) / NSMALL * NSMALL;
                for (int c_try = max_try; c_try >= 4096; c_try -= NSMALL) {
                    const VkDeviceSize ab = layout_acts(nullptr, c_try);
                    layout_acts(acts_, acts_cap_);
                    if (ab > gpu_.max_buffer_size()) continue;
                    const size_t sa = (size_t)((ab + cs - 1) / cs);
                    if (2 * s_stream + sa <= want) {
                        chosen_cap = c_try;
                        s_acts = sa;
                        regular_want = want - 2 * s_stream - s_acts;
                        break;
                    }
                }
            }
            const size_t per_chunk = std::max<size_t>(1, CHUNK / cs);
            while (slots_[k].size() < regular_want) {
                const size_t cnt = std::min(per_chunk, regular_want - slots_[k].size());
                Buf* b = gpu_.create(cnt * cs, Mem::Device, true);
                if (!b) break;
                for (size_t i = 0; i < cnt; i++) slots_[k].push_back({b, i * cs, -1, 0});
            }
            if (chosen_cap > 0 && slots_[k].size() == regular_want) {
                Buf* ba = gpu_.create(s_acts * cs, Mem::Device, true);
                Buf* bs0 = ba ? gpu_.create(s_stream * cs, Mem::Device, true) : nullptr;
                Buf* bs1 = bs0 ? gpu_.create(s_stream * cs, Mem::Device, true) : nullptr;
                if (ba && bs0 && bs1) {
                    // Store lease_acts_ slots from highest offset down to 0 so leasing [0, need_acts)
                    // pops a contiguous suffix at the end of slots_[k] without shifting surviving slot indices.
                    for (size_t i = s_acts; i-- > 0;) slots_[k].push_back({ba, i * cs, -1, 0});
                    for (size_t i = 0; i < s_stream; i++) slots_[k].push_back({bs0, i * cs, -1, 0});
                    for (size_t i = 0; i < s_stream; i++) slots_[k].push_back({bs1, i * cs, -1, 0});
                    lease_acts_ = ba;
                    lease_stream_[0] = bs0;
                    lease_stream_[1] = bs1;
                    lease_cls_ = (int)k;
                    lease_cap_ = chosen_cap;
                } else {
                    if (bs1) gpu_.destroy(bs1);
                    if (bs0) gpu_.destroy(bs0);
                    if (ba) gpu_.destroy(ba);
                    while (slots_[k].size() < want) {
                        const size_t cnt = std::min(per_chunk, want - slots_[k].size());
                        Buf* b = gpu_.create(cnt * cs, Mem::Device, true);
                        if (!b) break;
                        for (size_t i = 0; i < cnt; i++) slots_[k].push_back({b, i * cs, -1, 0});
                    }
                }
            }
            n_slots += slots_[k].size();
            slot_bytes += slots_[k].size() * cs;
        }
        where_.assign(n_keys(), {-1, -1});
        fresh_.assign(n_keys(), 0);
        std::fprintf(stderr, "[vulkan] expert cache: %zu slots = %.1f GB of VRAM (%.0f%% of %zu experts, %.1f GB); "
                             "%d CPU threads compute the rest from RAM\n",
                     n_slots, slot_bytes / 1073741824.0, 100.0 * n_slots / n_keys(), n_keys(), total / 1073741824.0, cpu_.size());
        if (std::getenv("QW_PROFILE")) {  // the shapes behind the per-shader times of QW_GPU_PROFILE
            std::fprintf(stderr, "[vulkan] lease_cap=%d region=%.2f GB max_buf=%.2f GB\n",
                         lease_cap_, region / 1073741824.0, gpu_.max_buffer_size() / 1073741824.0);
            auto sh = [](const char* name, const GM& m) {
                std::fprintf(stderr, " %s %dx%d %s", name, m.rows, m.cols, m.q8 ? "q8" : m.q6k ? "q6k" : "f32");
            };
            const GLayer& g = L_[0];
            std::fprintf(stderr, "[vulkan] hidden %d, hc %d, experts %d (top %d, inter %d, %s/%s), vocab %d; layer 0:",
                         c_.hidden, c_.hc, c_.n_experts, c_.top_k, c_.moe_inter, gtype_name(w_.layers[0].ex_gate.type),
                         gtype_name(w_.layers[0].ex_down.type), c_.vocab);
            sh("hc_down", g.hc_attn.down); sh("hc_up", g.hc_attn.up); sh("hc_inject", g.hc_attn.inject);
            sh("router", g.router); sh("sgate", g.sgate); sh("sh_gate", g.sh_gate); sh("sh_down", g.sh_down);
            sh("qkv", g.qkv); sh("z", g.z); sh("alpha", g.alpha); sh("out", g.out); sh("q", g.q); sh("o", g.o);
            sh("lm_head", output_);
            std::fprintf(stderr, "\n");
        }
        preload();
    }

    // Fill the cache with the most used experts (persisted counts), or evenly across layers.
    void preload() {
        std::vector<int> order(n_keys());
        std::iota(order.begin(), order.end(), 0);
        // stable: equal counts keep "expert-major" order (expert 0 of all layers, then expert 1, ...)
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
            const int ea = a % c_.n_experts, eb = b % c_.n_experts;
            return usage_[a] != usage_[b] ? usage_[a] > usage_[b] : ea < eb;
        });
        auto t0 = std::chrono::steady_clock::now();
        std::vector<size_t> used(slots_.size(), 0);
        std::vector<std::pair<int, int>> todo;  // (key, slot)
        for (int key : order) {
            const int k = L_[key / c_.n_experts].cls;
            if (used[k] == slots_[k].size()) continue;
            const int sidx = (int)used[k]++;
            slots_[k][sidx].key = key;
            where_[key] = {k, sidx};
            todo.push_back({key, sidx});
        }
        // repack on all threads, a staging buffer's worth at a time
        const size_t batch = std::max<size_t>(1, (STAGING / 2) / cls_size_[0] / 2);
        std::vector<std::vector<uint8_t>> tmp(batch);
        for (size_t i = 0; i < todo.size(); i += batch) {
            const size_t cnt = std::min(batch, todo.size() - i);
            cpu_.parallel_for((int64_t)cnt, [&](int64_t b, int64_t e) {
                for (int64_t j = b; j < e; j++) {
                    tmp[j].resize(L_[todo[i + j].first / c_.n_experts].slot_size);
                    write_expert(todo[i + j].first, tmp[j].data());
                }
            });
            for (size_t j = 0; j < cnt; j++) {
                const Slot& sl = slots_[where_[todo[i + j].first].first][todo[i + j].second];
                up_.put({sl.buf, sl.off}, tmp[j].data(), tmp[j].size());
            }
        }
        up_.flush();
        std::fprintf(stderr, "[vulkan] preloaded %zu experts (%s) in %.1fs\n", todo.size(),
                     std::any_of(usage_.begin(), usage_.end(), [](uint64_t u) { return u > 0; }) ? "by usage stats" : "uniform",
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    }

    // Moves `key` into the cache if it has been used more in this session than the least used cached expert of
    // its class (not counting slots touched in the current pass). Called between passes. The persisted counts
    // only order the preload: what is hot depends on the conversation. The slot's bytes are written later:
    // the caller repacks all of a pass's fills on the thread pool and uploads them on the copy engine.
    void try_fill(int key, std::vector<std::pair<int, uint8_t*>>& jobs) {
        const int k = L_[key / c_.n_experts].cls;
        auto& sl = slots_[k];
        int v = -1;
        for (int i = 0; i < (int)sl.size(); i++) {
            if (sl[i].key < 0) { v = i; break; }
            if (sl[i].tick == tick_) continue;
            if (v < 0 || heat(sl[i].key) < heat(sl[v].key)) v = i;
        }
        if (v < 0) return;
        if (sl[v].key >= 0) {
            if (heat(key) < heat(sl[v].key) + fill_margin()) return;
            where_[sl[v].key] = {-1, -1};
        }
        uint8_t* d = fill_up_.reserve({sl[v].buf, sl[v].off}, cls_size_[k]);
        if (!d) {  // staging buffer full: leave the slot as it is
            if (sl[v].key >= 0) where_[sl[v].key] = {k, v};
            return;
        }
        jobs.push_back({key, d});
        fresh_[key] = 1;
        sl[v].key = key;
        sl[v].tick = tick_;
        where_[key] = {k, v};
        fills_++;
    }

    void load_stats() {
        if (opt_.stats_path.empty()) return;
        std::ifstream f(opt_.stats_path, std::ios::binary);
        if (!f) return;
        std::vector<uint64_t> v(n_keys(), 0);  // the draft block's counts are the tail and may be missing
        f.read((char*)v.data(), v.size() * 8);
        if ((size_t)f.gcount() >= (size_t)c_.n_layers * c_.n_experts * 8) usage_ = v;
    }
    void save_stats() {
        if (opt_.stats_path.empty()) return;
        std::ofstream f(opt_.stats_path, std::ios::binary);
        f.write((const char*)usage_.data(), usage_.size() * 8);
    }

    void ensure_qx(uint64_t x, int n, int cols, int x_stride) {
        if (qx_valid_ && qx_x_ == x && qx_n_ == n && qx_cols_ == cols && qx_stride_ == x_stride) return;
        PcQuantX pq{x, xq_.addr(), xs_.addr(), (uint32_t)cols, (uint32_t)x_stride, (uint32_t)n};
        gpu_.dispatch("q4_quant_x", pq, groups((uint32_t)(cols >> 5), 8), (uint32_t)n);
        gpu_.barrier();
        qx_valid_ = true;
        qx_x_ = x; qx_n_ = n; qx_cols_ = cols; qx_stride_ = x_stride;
    }

    // ---- recording helpers --------------------------------------------------------------------
    // y[n][rows] = x[n][x_stride >= cols] W^T; post 1 applies silu(y * post_scale).
    void mat(const GM& m, uint64_t x, uint64_t y, int n, int x_stride, uint32_t post = 0, float post_scale = 0, const char* label = nullptr) {
        if (y == qx_x_) qx_valid_ = false;
        PcMat pc{m.w.addr(), m.s.addr(), 0, 0, x, y, (uint32_t)m.rows, (uint32_t)m.cols, (uint32_t)n, (uint32_t)x_stride,
                 (uint32_t)m.rows, post, post_scale};
        if (n >= GEMM_MIN && m.rows % 64 == 0) {
            const char* p = gpu_.coop() ? (m.q8 ? "q4_gemm_coop_q8" : m.q6k ? "q4_gemm_coop_q6k" : "q4_gemm_coop_f32")
                                        : (m.q8 ? "q4_gemm_q8" : m.q6k ? "q4_gemm_q6k" : "q4_gemm_f32");
            gpu_.dispatch(p, pc, groups(m.rows, 64), groups(n, 64), 1, label);
        } else if (m.q6k) {  // up_dense keeps Q6_K only for many rows
            gpu_.dispatch("q4_matmul_q6k", pc, groups(m.rows, 8), groups(n, NT), 1, label);
        } else if (use_dp4a_ && m.q8 && n <= NT) {
            ensure_qx(x, n, m.cols, x_stride);
            PcMatDp4a pd{m.w.addr(), m.s.addr(), 0, 0, xq_.addr(), xs_.addr(), y, (uint32_t)m.rows, (uint32_t)m.cols,
                         (uint32_t)n, (uint32_t)m.rows, post, post_scale};
            if (m.rows <= WIDE_ROWS && m.cols >= 2048)
                gpu_.dispatch("q4_matmul_wide_dp4a", pd, (uint32_t)m.rows, 1, 1, label);
            else
                gpu_.dispatch("q4_matmul_dp4a", pd, groups(m.rows, 8), 1, 1, label);
        } else if (m.q8 && n <= 4 && m.rows >= 2048 && m.cols == 2560) {
            static constexpr const char* decode[] = {"q4_matmul_q8_decode1", "q4_matmul_q8_decode2",
                                                     "q4_matmul_q8_decode3", "q4_matmul_q8_decode4"};
            gpu_.dispatch(decode[n - 1], pc, groups(m.rows, 8), 1, 1, label);
        } else if (m.rows <= WIDE_ROWS && m.cols >= 2048) {
            gpu_.dispatch(m.q8 ? "q4_matmul_wide_q8" : "q4_matmul_wide_f32", pc, (uint32_t)m.rows, groups(n, NT), 1, label);
        } else
            gpu_.dispatch(m.q8 ? "q4_matmul_q8" : "q4_matmul_f32", pc, groups(m.rows, 8), groups(n, NT), 1, label);
    }
    void mat_swiglu(const GM& g, const GM& u, uint64_t x, uint64_t y, int n) {
        if (y == qx_x_) qx_valid_ = false;
        PcMat pc{g.w.addr(), g.s.addr(), u.w.addr(), u.s.addr(), x, y, (uint32_t)g.rows, (uint32_t)g.cols, (uint32_t)n,
                 (uint32_t)g.cols, (uint32_t)g.rows, 0, 0};
        if (n >= GEMM_MIN && g.rows % 64 == 0) {
            const char* p = gpu_.coop() ? (g.q8 ? "q4_gemm_coop_q8_swiglu" : "q4_gemm_coop_f32_swiglu")
                                        : (g.q8 ? "q4_gemm_q8_swiglu" : "q4_gemm_f32_swiglu");
            gpu_.dispatch(p, pc, groups(g.rows, 64), groups(n, 64));
        } else if (use_dp4a_ && g.q8 && n <= NT) {
            ensure_qx(x, n, g.cols, g.cols);
            PcMatDp4a pd{g.w.addr(), g.s.addr(), u.w.addr(), u.s.addr(), xq_.addr(), xs_.addr(), y, (uint32_t)g.rows,
                         (uint32_t)g.cols, (uint32_t)n, (uint32_t)g.rows, 0, 0};
            gpu_.dispatch("q4_matmul_dp4a_swiglu", pd, groups(g.rows, 8), 1);
        } else
            gpu_.dispatch(g.q8 ? "q4_matmul_q8_swiglu" : "q4_matmul_f32_swiglu", pc, groups(g.rows, 8), groups(n, NT));
    }

    // Mixes the residual streams at x[n][hc][H] into the block input xn_[n][H]; inj_ gets the injection logits.
    // combine: first add the block output mix_ into the streams with the logits of the mixer before (hc_combine).
    void hc_mix(const GHc& h, uint64_t x, int n, bool combine = false) {
        qx_valid_ = false;
        const int H = c_.hidden, HC = c_.hc_dim();
        const Ptr inj_in = inj_cur_, inj_out = inj_cur_.addr() == inj_.addr() ? inj2_ : inj_;
        // Fuse combine + norm + injection logits in one dispatch (q4_hc_step), avoiding the separate hc_inject DRAM pass.
        const bool fuse = hc_fuse_ && (n < GEMM_MIN || (prompt_fuse_ && all_inject_f32_ && n <= 65535)) &&
                          !use_dp4a_ && c_.hc <= 4 && H <= 4096 && !(h.has_inject && h.inject.q8);
        if (fuse) {
            PackFmt packed_down = PackFmt::None;
            const uint32_t n_aligned = (uint32_t)((n + 15) / 16 * 16);
            const PackFmt down_fmt = select_dense_fmt(h.down, n);
            bool fuse_pack_i8 = false;
            if (hc_down_pack_ && prompt_fuse_ && down_fmt == PackFmt::I8_256 && !h.down.q6k &&
                H % 256 == 0 && h.down.rows % 16 == 0 && h.down.cols == HC && n_aligned <= 65535) {
                const VkDeviceSize act_bytes = (VkDeviceSize)acts_cap_ * c_.top_k * c_.moe_inter * 4;
                const VkDeviceSize ey_bytes = (VkDeviceSize)acts_cap_ * c_.top_k * c_.hidden * 4;
                const uint32_t ng = groups((uint32_t)HC, 256u);
                const VkDeviceSize wbytes = align256((VkDeviceSize)h.down.rows * HC);
                const VkDeviceSize swbytes = align256((VkDeviceSize)ng * h.down.rows * 4);
                const VkDeviceSize xbytes = align256((VkDeviceSize)n_aligned * HC);
                const VkDeviceSize sxbytes = align256((VkDeviceSize)ng * n_aligned * 4);
                fuse_pack_i8 = (wbytes + swbytes <= ey_bytes && xbytes + sxbytes <= act_bytes);
                if (fuse_pack_i8) {
                    struct PcHcStepPackI8 {
                        uint64_t a, b, c, winj, inj_out, inj_in, blk, pack_x, pack_sx;
                        uint32_t dim, hc, n;
                        float eps;
                    };
                    PcHcStepPackI8 ps{x, h.norm.addr(), xnorm_.addr(), h.has_inject ? h.inject.w.addr() : 0, inj_out.addr(),
                                      combine ? inj_in.addr() : 0, mix_.addr(), act_.addr(), act_.addr() + xbytes,
                                      (uint32_t)H, (uint32_t)c_.hc, (uint32_t)n, c_.rms_eps};
                    gpu_.dispatch("q4_hc_step_pack_i8_kg256", ps, n_aligned, c_.hc, 1, "q4_hc_step");
                    packed_down = PackFmt::I8_256;
                }
            }
            if (!fuse_pack_i8) {
                PcHcStep ps{x, h.norm.addr(), xnorm_.addr(), h.has_inject ? h.inject.w.addr() : 0, inj_out.addr(),
                            combine ? inj_in.addr() : 0, mix_.addr(), (uint32_t)H, (uint32_t)c_.hc, c_.rms_eps};
                gpu_.dispatch("q4_hc_step", ps, n, c_.hc);
            }
            gpu_.compute_barrier();
            if (h.has_inject) { inj_cur_ = inj_out; inj_parts_ = true; }
            if (hc_down_pack_) {
                if (prompt_fuse_) prompt_mat(h.down, xnorm_.addr(), lo_.addr(), n, "hc_down", packed_down, 0, 1.0f / c_.hc);
                else mat(h.down, xnorm_.addr(), lo_.addr(), n, HC, 1, 1.0f / c_.hc, "hc_down");
            } else {
                mat(h.down, xnorm_.addr(), lo_.addr(), n, HC, 1, 1.0f / c_.hc, "hc_down");
            }
            gpu_.compute_barrier();
            qx_valid_ = false;
            if (!prompt_hc_up_mix(h.up, lo_.addr(), xnorm_.addr(), xn_.addr(), n)) {
                prompt_projection(h.up, lo_.addr(), gate_.addr(), n, "hc_up");
                gpu_.compute_barrier();
                PcHc pm{xnorm_.addr(), gate_.addr(), xn_.addr(), (uint32_t)H, (uint32_t)c_.hc, c_.rms_eps};
                gpu_.dispatch("q4_hc_mix", pm, groups(H / 4, 256), n);
            }
            gpu_.compute_barrier();
            qx_valid_ = false;
            return;
        }
        if (combine && inj_parts_) throw std::runtime_error("hyper-connection mixers of one block differ in format");
        if (combine && n >= GEMM_MIN && H <= 4096) {
            PcHcStep pc{x, h.norm.addr(), xnorm_.addr(), 0, 0, inj_in.addr(), mix_.addr(),
                        (uint32_t)H, (uint32_t)c_.hc, c_.rms_eps};
            gpu_.dispatch("q4_hc_combine_norm", pc, n, c_.hc);
        } else {
            if (combine) hc_combine(x, n);
            PcHc pn{x, h.norm.addr(), xnorm_.addr(), (uint32_t)H, (uint32_t)c_.hc, c_.rms_eps};
            gpu_.dispatch("q4_hc_norm", pn, n, c_.hc);
        }
        gpu_.barrier();
        if (hc_down_pack_) prompt_projection(h.down, xnorm_.addr(), lo_.addr(), n, "hc_down", 0, 1.0f / c_.hc);
        else mat(h.down, xnorm_.addr(), lo_.addr(), n, HC, 1, 1.0f / c_.hc, "hc_down");
        if (h.has_inject) {
            mat(h.inject, xnorm_.addr(), inj_out.addr(), n, HC, 0, 0, "hc_inject");
            inj_cur_ = inj_out;
            inj_parts_ = false;
        }
        gpu_.barrier();
        qx_valid_ = false;
        if (!prompt_hc_up_mix(h.up, lo_.addr(), xnorm_.addr(), xn_.addr(), n)) {
            prompt_projection(h.up, lo_.addr(), gate_.addr(), n, "hc_up");
            gpu_.barrier();
            PcHc pm{xnorm_.addr(), gate_.addr(), xn_.addr(), (uint32_t)H, (uint32_t)c_.hc, c_.rms_eps};
            gpu_.dispatch("q4_hc_mix", pm, groups(H / 4, 256), n);
        }
        gpu_.barrier();
        qx_valid_ = false;
    }
    // x[t][s] += 2 * sigmoid(inj[t][s] / hc) * mix_[t]
    void hc_combine(uint64_t x, int n) {
        PcHc pc{x, inj_cur_.addr(), mix_.addr(), (uint32_t)c_.hidden, (uint32_t)c_.hc, c_.rms_eps};
        gpu_.dispatch("q4_hc_combine", pc, groups(c_.hidden, 256), n);
        gpu_.barrier();
    }

    void ple(int l, int n) {
        qx_valid_ = false;
        const GLayer& g = L_[l];
        const int H = c_.hidden, HC = c_.hc_dim();
        const VkDeviceSize hb = (VkDeviceSize)ple_hist_ * HC * 4;
        mat(g.ple_key, emb_.addr(), pkey_.addr(), n, H, 0, 0, "ple_key");
        mat(g.ple_value, emb_.addr(), pval_.addr(), n, H, 0, 0, "ple_value");
        gpu_.copy(ple_state_, 0, ppad_.b, ppad_.off, hb);
        gpu_.barrier();
        PcPleGate pg{pkey_.addr(), pval_.addr(), x_.addr(), g.ple_wk.addr(), g.ple_wq.addr(), g.ple_wc.addr(), pgated_.addr(),
                     ppad_.addr(), (uint32_t)H, (uint32_t)c_.hc, (uint32_t)ple_hist_, c_.rms_eps};
        gpu_.dispatch("q4_ple_gate", pg, n, c_.hc);
        gpu_.barrier();
        PcPleConv pv{x_.addr(), pgated_.addr(), ppad_.addr(), g.ple_conv.addr(), (uint32_t)HC, (uint32_t)c_.ple_kernel,
                     (uint32_t)c_.ple_ngram, (uint32_t)ple_hist_};
        gpu_.dispatch("q4_ple_conv", pv, groups(HC, 256), n);
        gpu_.copy(ppad_.b, ppad_.off + (VkDeviceSize)n * HC * 4, ple_state_, 0, hb);
        gpu_.barrier();
    }

    enum class PackFmt { None, F16, I8_0, I8_256 };

    PackFmt select_dense_fmt(const GM& m, int n) const {
        if (!dense_i8_ || !gpu_.coop_i8() || n < dense_i8_min_) return PackFmt::F16;
        if (!m.q8 && !dense_i8_f32_) return PackFmt::F16;
        if (dense_i8_ == 1) return PackFmt::I8_0;
        if (dense_i8_ == 256) return PackFmt::I8_256;
        if (dense_i8_ == 2) return m.cols <= 512 ? PackFmt::I8_0 : PackFmt::I8_256;
        return PackFmt::I8_256;
    }

    static int i8_kgroup(PackFmt fmt) {
        return fmt == PackFmt::I8_256 ? 256 : 0;
    }

    static void dispatch_pack_i8(Gpu& gpu, PackFmt fmt, bool is_q8, uint64_t src, uint64_t scales,
                                 uint64_t dst, uint64_t dst_scales, uint32_t rows, uint32_t cols) {
        struct PackI8 { uint64_t src, scales, dst, dst_scales; uint32_t rows, cols, stride; };
        const int kg = i8_kgroup(fmt);
        const char* p = kg == 0 ? (is_q8 ? "dense_tile_pack_i8_q8_kg0" : "dense_tile_pack_i8_f32_kg0")
                                : (is_q8 ? "dense_tile_pack_i8_q8_kg256" : "dense_tile_pack_i8_f32_kg256");
        const uint32_t gx = kg == 0 ? 1u : groups(cols, (uint32_t)kg);
        gpu.dispatch(p, PackI8{src, scales, dst, dst_scales, rows, cols, cols}, gx, groups(rows, 16));
    }

    PackFmt prompt_mat(const GM& m, uint64_t x, uint64_t y, int n, const char* label, PackFmt packed = PackFmt::None,
                       VkDeviceSize input_offset = 0, float silu_scale = 0, uint32_t extra_flags = 0) {
        // Reuse the expert buffers. Attention can reserve a prefix for live block IDs.
        const VkDeviceSize act_bytes = (VkDeviceSize)acts_cap_ * c_.top_k * c_.moe_inter * 4;
        const VkDeviceSize ey_bytes = (VkDeviceSize)acts_cap_ * c_.top_k * c_.hidden * 4;
        const PackFmt fmt = select_dense_fmt(m, n);
        const uint32_t n_aligned = (uint32_t)((n + 15) / 16 * 16);
        if (fmt != PackFmt::F16) {
            const int kg = i8_kgroup(fmt);
            const uint32_t ng = kg == 0 ? 1u : groups((uint32_t)m.cols, (uint32_t)kg);
            const VkDeviceSize wbytes = align256((VkDeviceSize)m.rows * m.cols);
            const VkDeviceSize swbytes = align256((VkDeviceSize)ng * m.rows * 4);
            const VkDeviceSize xbytes = align256((VkDeviceSize)n_aligned * m.cols);
            const VkDeviceSize sxbytes = align256((VkDeviceSize)ng * n_aligned * 4);
            if (!m.q6k && n >= 512 && m.rows % 16 == 0 && m.cols % 32 == 0 &&
                wbytes + swbytes <= ey_bytes && xbytes + sxbytes + input_offset <= act_bytes) {
                if (y == qx_x_) qx_valid_ = false;
                uint32_t rows = m.rows, cols = m.cols, tokens = n;
                const uint64_t w_addr = ey_.addr(), sw_addr = w_addr + wbytes;
                const uint64_t x_addr = act_.addr() + input_offset, sx_addr = x_addr + xbytes;
                gpu_.compute_barrier();
                dispatch_pack_i8(gpu_, fmt, m.q8, m.w.addr(), m.q8 ? m.s.addr() : 0, w_addr, sw_addr, rows, cols);
                if (packed != fmt)
                    dispatch_pack_i8(gpu_, fmt, false, x, 0, x_addr, sx_addr, tokens, cols);
                gpu_.compute_barrier();
                struct ProductI8 { uint64_t w, x, sw, sx, y; uint32_t rows, cols, n, flags; float silu_scale; };
                const uint32_t flags = (silu_scale != 0.0f ? 1u : 0u) | extra_flags;
                const char* gp = kg == 0 ? "dense_coop_tile_gemm_i8_kg0" : "dense_coop_tile_gemm_i8_kg256";
                gpu_.dispatch(gp, ProductI8{w_addr, x_addr, sw_addr, sx_addr, y, rows, cols, tokens, flags, silu_scale},
                              groups(rows, 128), groups(tokens, 128), 1, label);
                return fmt;
            }
        }
        const uint64_t wbytes = (uint64_t)m.rows * m.cols * 2;
        const uint64_t xbytes = (uint64_t)n_aligned * m.cols * 2;
        if (extra_flags != 0 || m.q6k || !gpu_.coop() || n < 512 || m.rows % 16 || m.cols % 32 ||
            wbytes > (uint64_t)ey_bytes || xbytes + input_offset > (uint64_t)act_bytes) {
            mat(m, x, y, n, m.cols, silu_scale != 0, silu_scale, label);
            return PackFmt::None;
        }
        if (y == qx_x_) qx_valid_ = false;
        struct Pack { uint64_t src, scales, dst; uint32_t rows, cols, stride; };
        uint32_t rows = m.rows, cols = m.cols, tokens = n;
        gpu_.compute_barrier();
        gpu_.dispatch(m.q8 ? "dense_tile_pack_q8" : "dense_tile_pack_f32",
                      Pack{m.w.addr(), m.q8 ? m.s.addr() : 0, ey_.addr(), rows, cols, cols}, groups(cols, 64), groups(rows, 16));
        // QKV, Z, alpha and beta read the same normalized hidden state.
        if (packed != PackFmt::F16)
            gpu_.dispatch("dense_tile_pack_f32", Pack{x, 0, act_.addr() + input_offset, tokens, cols, cols}, groups(cols, 64), groups(tokens, 16));
        gpu_.compute_barrier();
        struct Product { uint64_t w, x, y; uint32_t rows, cols, n; float silu_scale; };
        gpu_.dispatch(direct_dense_ && n >= 2048 ? "dense_coop_direct_gemm" : "dense_coop_tile_gemm",
                      Product{ey_.addr(), act_.addr() + input_offset, y, rows, cols, tokens, silu_scale},
                      groups(rows, 128), groups(tokens, 128), 1, label);
        return PackFmt::F16;
    }

    bool prompt_mat_swiglu(const GM& g, const GM& u, uint64_t x, uint64_t y, int n) {
        if (!prompt_fuse_ || !dense_i8_ || !gpu_.coop_i8() || n < dense_i8_min_) return false;
        const PackFmt fmt = select_dense_fmt(g, n);
        if (fmt == PackFmt::F16 || select_dense_fmt(u, n) != fmt) return false;
        if (g.rows != u.rows || g.cols != u.cols || g.rows % 16 || g.cols % 32 || g.q6k || u.q6k) return false;
        PackFmt pf = prompt_mat(g, x, y, n, "shared_gate_proj", PackFmt::None, 0, 1.0f, 0);
        if (pf != fmt) return false;
        prompt_mat(u, x, y, n, "shared_up_proj", pf, 0, 0.0f, 2u);
        return true;
    }

    void prompt_projection(const GM& m, uint64_t x, uint64_t y, int n, const char* label,
                           VkDeviceSize input_offset = 0, float silu_scale = 0) {
        if (prompt_fuse_) prompt_mat(m, x, y, n, label, PackFmt::None, input_offset, silu_scale);
        else mat(m, x, y, n, m.cols, silu_scale != 0, silu_scale, label);
    }

    bool prompt_hc_up_mix(const GM& m, uint64_t lo, uint64_t xnorm, uint64_t out, int n) {
        const int H = c_.hidden;
        if (c_.hc != 4 || H % 32 != 0 || m.rows != 4 * H || m.cols % 32 != 0) return false;
        const VkDeviceSize act_bytes = (VkDeviceSize)acts_cap_ * c_.top_k * c_.moe_inter * 4;
        const VkDeviceSize ey_bytes = (VkDeviceSize)acts_cap_ * c_.top_k * c_.hidden * 4;
        if (!prompt_fuse_ || m.q6k || !gpu_.coop() || n < 512) return false;
        const uint32_t n_aligned = (uint32_t)((n + 15) / 16 * 16);
        const PackFmt fmt = select_dense_fmt(m, n);
        if (fmt != PackFmt::F16) {
            const int kg = i8_kgroup(fmt);
            const uint32_t ng = kg == 0 ? 1u : groups((uint32_t)m.cols, (uint32_t)kg);
            const VkDeviceSize wbytes = align256((VkDeviceSize)m.rows * m.cols);
            const VkDeviceSize swbytes = align256((VkDeviceSize)ng * m.rows * 4);
            const VkDeviceSize xbytes = align256((VkDeviceSize)n_aligned * m.cols);
            const VkDeviceSize sxbytes = align256((VkDeviceSize)ng * n_aligned * 4);
            if (wbytes + swbytes <= ey_bytes && xbytes + sxbytes <= act_bytes) {
                if (out == qx_x_) qx_valid_ = false;
                uint32_t rows = m.rows, cols = m.cols, tokens = n;
                const uint64_t w_addr = ey_.addr(), sw_addr = w_addr + wbytes;
                const uint64_t x_addr = act_.addr(), sx_addr = x_addr + xbytes;
                gpu_.compute_barrier();
                dispatch_pack_i8(gpu_, fmt, m.q8, m.w.addr(), m.q8 ? m.s.addr() : 0, w_addr, sw_addr, rows, cols);
                dispatch_pack_i8(gpu_, fmt, false, lo, 0, x_addr, sx_addr, tokens, cols);
                gpu_.compute_barrier();
                struct ProductMixI8 { uint64_t w, x, sw, sx, y, xnorm; uint32_t rows, cols, n, flags; float silu_scale; };
                const char* gp = kg == 0 ? "dense_coop_hc_up_mix_i8_kg0" : "dense_coop_hc_up_mix_i8_kg256";
                gpu_.dispatch(gp, ProductMixI8{w_addr, x_addr, sw_addr, sx_addr, out, xnorm, rows, cols, tokens, 0u, 0.0f},
                              groups(rows, 128), groups(tokens, 128), 1, "hc_up_mix");
                return true;
            }
        }
        const uint64_t wbytes = (uint64_t)m.rows * m.cols * 2;
        const uint64_t xbytes = (uint64_t)n_aligned * m.cols * 2;
        if (wbytes > (uint64_t)ey_bytes || xbytes > (uint64_t)act_bytes)
            return false;
        if (out == qx_x_) qx_valid_ = false;
        struct Pack { uint64_t src, scales, dst; uint32_t rows, cols, stride; };
        uint32_t rows = m.rows, cols = m.cols, tokens = n;
        gpu_.compute_barrier();
        gpu_.dispatch(m.q8 ? "dense_tile_pack_q8" : "dense_tile_pack_f32",
                      Pack{m.w.addr(), m.q8 ? m.s.addr() : 0, ey_.addr(), rows, cols, cols},
                      groups(cols, 64), groups(rows, 16));
        gpu_.dispatch("dense_tile_pack_f32",
                      Pack{lo, 0, act_.addr(), tokens, cols, cols},
                      groups(cols, 64), groups(tokens, 16));
        gpu_.compute_barrier();
        struct ProductMix { uint64_t w, x, y, xnorm; uint32_t rows, cols, n; float silu_scale; };
        gpu_.dispatch(direct_dense_ && n >= 2048 ? "dense_coop_hc_up_mix_direct" : "dense_coop_hc_up_mix",
                      ProductMix{ey_.addr(), act_.addr(), out, xnorm, rows, cols, tokens, 0.0f},
                      groups(rows, 128), groups(tokens, 128), 1, "hc_up_mix");
        return true;
    }

    // snap also stores intermediate states for speculative verification.
    void deltanet(int l, int n, bool snap) {
        const GLayer& g = L_[l];
        const int s = slot_[l], H = c_.hidden;
        PackFmt packed = prompt_mat(g.qkv, xn_.addr(), qkv_.addr(), n, "dn_qkv");
        packed = prompt_mat(g.z, xn_.addr(), z_.addr(), n, "dn_z", packed);
        if (n <= NT && !g.alpha.q8 && !g.beta.q8 && H >= 2048 && g.alpha.rows <= WIDE_ROWS &&
            g.alpha.rows == g.beta.rows && g.alpha.cols == H && g.beta.cols == H) {
            PcMat pair{g.alpha.w.addr(), 0, g.beta.w.addr(), b_.addr(), xn_.addr(), a_.addr(),
                       (uint32_t)g.alpha.rows, (uint32_t)H, (uint32_t)n, (uint32_t)H, (uint32_t)g.alpha.rows, 0, 0};
            gpu_.dispatch("q4_matmul_alpha_beta", pair, g.alpha.rows, 1, 2);
        } else {
            packed = prompt_mat(g.alpha, xn_.addr(), a_.addr(), n, "dn_alpha", packed);
            prompt_mat(g.beta, xn_.addr(), b_.addr(), n, "dn_beta", packed);
        }
        gpu_.barrier();
        const VkDeviceSize cs = (VkDeviceSize)(c_.conv_kernel - 1) * c_.conv_dim() * 4;
        PcConv pcc{qkv_.addr(), g.conv.addr(), conv_state_->addr + s * cs, (uint32_t)n, (uint32_t)c_.conv_dim(),
                   snap ? conv_snap_->addr + s * cs : 0, (uint32_t)conv_state_->size};
        const VkDeviceSize rs = (VkDeviceSize)c_.lin_v_heads * c_.lin_k_dim * c_.lin_v_dim * 4;
        PcDelta pcd{qkv_.addr(), a_.addr(), b_.addr(), g.neg_a.addr(), g.dt_bias.addr(), rec_state_->addr + s * rs,
                    core_.addr(), (uint32_t)n, (uint32_t)c_.conv_dim(), (uint32_t)c_.lin_key_dim(),
                    (uint32_t)c_.lin_v_heads, (uint32_t)(c_.lin_v_heads / c_.lin_k_heads),
                    snap ? rec_snap_->addr + s * rs : 0, (uint32_t)rec_state_->size};
        const bool prompt = !snap && n >= 512 && c_.lin_k_dim == 128 && c_.lin_v_dim == 128 &&
                            (uint64_t)n * c_.conv_dim() <= (uint64_t)acts_cap_ * c_.top_k * H;
        if (prompt) {
            struct Prepare { uint64_t raw, w, hist, dst, a, b, neg_a, bias; uint32_t n, kh, vh; };
            uint32_t kh = c_.lin_k_heads, vh = c_.lin_v_heads;
            gpu_.dispatch("dn_prompt_prepare", Prepare{pcc.data, pcc.w, pcc.state, ey_.addr(), pcd.a, pcd.b,
                          g.neg_a.addr(), g.dt_bias.addr(), (uint32_t)n, kh, vh}, n, 2 * kh + vh);
            gpu_.barrier();
            gpu_.copy(qkv_.b, qkv_.off + (VkDeviceSize)(n - 3) * c_.conv_dim() * 4, conv_state_, s * cs, cs);
            struct Rec { uint64_t prepared, a, b, state, out; uint32_t n, kh, vh; };
            gpu_.dispatch("dn_prompt_recurrence", Rec{ey_.addr(), pcd.a, pcd.b, pcd.state, pcd.out, (uint32_t)n, kh, vh},
                          vh, c_.lin_v_dim / 16);
        } else {
            gpu_.dispatch(snap ? "conv1d_snap" : "conv1d", pcc, groups(c_.conv_dim(), 256));
            gpu_.barrier();
            gpu_.dispatch(snap ? "deltanet_tiled_snap" : "deltanet_tiled", pcd, c_.lin_v_heads, c_.lin_v_dim / 16);
        }
        gpu_.barrier();
        PcGatedNorm pcg{core_.addr(), z_.addr(), g.lnorm.addr(), (uint32_t)c_.lin_v_heads, c_.rms_eps};
        gpu_.dispatch("gated_norm_sigmoid", pcg, n, c_.lin_v_heads);
        gpu_.barrier();
        qx_valid_ = false;
        prompt_mat(g.out, core_.addr(), mix_.addr(), n, "dn_out");
        gpu_.barrier();
    }

    void attention_qkv(const GLayer& g, int s, int n, int pos, VkDeviceSize kv, bool kv_only, VkDeviceSize id_bytes = 0) {
        const int H = c_.hidden;
        PackFmt packed = PackFmt::None;
        if (!kv_only) {
            if (prompt_fuse_) packed = prompt_mat(g.q, xn_.addr(), qg_.addr(), n, "attn_q", PackFmt::None, id_bytes);
            else mat(g.q, xn_.addr(), qg_.addr(), n, H, 0, 0, "attn_q");
        }
        if (prompt_fuse_) {
            packed = prompt_mat(g.k, xn_.addr(), kb_.addr(), n, "attn_k", packed, id_bytes);
            prompt_mat(g.v, xn_.addr(), vb_.addr(), n, "attn_v", packed, id_bytes);
        } else {
            mat(g.k, xn_.addr(), kb_.addr(), n, H, 0, 0, "attn_k");
            mat(g.v, xn_.addr(), vb_.addr(), n, H, 0, 0, "attn_v");
        }
        gpu_.barrier();
        if (paged_kv_) {
            const KvLayer& L = kv_layers_[s];
            PcQkRopePaged pr{qg_.addr(), kb_.addr(), vb_.addr(), qo_.addr(), kcache_->addr + L.vram_off, vcache_->addr + L.vram_off,
                             g.qn.addr(), g.kn.addr(), rope_.addr(), (uint32_t)pos, kv_only ? 0u : (uint32_t)c_.n_heads,
                             (uint32_t)c_.n_kv_heads, (uint32_t)c_.rope_dim, c_.rms_eps, (uint32_t)L.blk_size,
                             hkcache_->addr + L.host_off, hvcache_->addr + L.host_off, kv_tbl_->addr + L.tbl_off};
            gpu_.dispatch(kv_kernels_.write, pr, n, pr.n_heads + c_.n_kv_heads);
        } else {
            PcQkRope pr{qg_.addr(), kb_.addr(), vb_.addr(), qo_.addr(), kcache_->addr + kv, vcache_->addr + kv,
                        g.qn.addr(), g.kn.addr(), rope_.addr(), (uint32_t)pos, kv_only ? 0u : (uint32_t)c_.n_heads,
                        (uint32_t)c_.n_kv_heads, (uint32_t)c_.rope_dim, c_.rms_eps};
            gpu_.dispatch(contiguous_i8_ ? "qk_norm_rope_kv8" : "qk_norm_rope_kv16", pr, n, pr.n_heads + c_.n_kv_heads);
        }
        gpu_.barrier();
    }

    struct QsaUpdate { int layer; bool projected; };
    void finish_qsa_updates(const std::vector<QsaUpdate>& updates, int n, int pos) {
        for (auto [layer, projected] : updates) {
            const auto* host = reinterpret_cast<const float*>(hqsa_->map + (size_t)qsa_slot_[layer] * qsa_layer_stride_);
            qsa_.update(layer, projected ? nullptr : host, n, pos, projected ? host : nullptr);
        }
    }

    // Expert scratch is idle during attention. Pack all prior complete blocks and
    // this chunk's keys there; the selected IDs replace them after scoring.
    void select_prompt_blocks(int l, int n, int pos, VkDeviceSize history_offset) {
        const GLayer& g = L_[l];
        const uint32_t cr = w_.layers[l].compress, top = qsa_.top_blocks(l);
        const uint32_t blocks = (pos + n) / cr, stride = groups(blocks, 16) * 16;
        if (pos) std::memcpy(hqsa_->map + history_offset, qsa_.pooled_keys(l), (size_t)(pos / cr) * 128 * 4);
        struct Prepare {
            uint64_t q, k, prior, queries, keys, wq, wk, rope;
            uint32_t pos, n, cr, rope_dim; float eps;
        };
        gpu_.dispatch("qsa_coop_prepare", Prepare{qg_.addr(), kb_.addr(), hqsa_->addr + history_offset,
            qo_.addr(), act_.addr(), g.idx_q_norm.addr(), g.idx_k_norm.addr(), rope_.addr(),
            (uint32_t)pos, (uint32_t)n, cr, (uint32_t)c_.rope_dim, c_.rms_eps},
            groups(std::max((uint32_t)n, blocks), 16) * 16, 5);
        gpu_.barrier();
        struct Scores { uint64_t q, k, out; uint32_t pos, n, cr, stride; };
        gpu_.dispatch("qsa_coop_scores", Scores{qo_.addr(), act_.addr(), ey_.addr(), (uint32_t)pos, (uint32_t)n, cr, stride},
                      groups(stride, 64), groups(n, 16));
        gpu_.barrier();
        struct Select { uint64_t scores, ids; uint32_t pos, cr, top, stride; };
        gpu_.dispatch("qsa_coop_select", Select{ey_.addr(), act_.addr(), (uint32_t)pos, cr, top, stride}, n);
        gpu_.barrier();
    }
    // GPU block selection has finished with ey_ before attention starts. Stage spilled
    // pages there once per long prompt batch so each query can gather keys/values locally.
    std::pair<uint64_t, uint64_t> prompt_host_kv(const KvLayer& layer, int end_pos) {
        const uint64_t host_k = hkcache_->addr + layer.host_off, host_v = hvcache_->addr + layer.host_off;
        const int blocks = (end_pos + layer.blk_size - 1) / layer.blk_size;
        const VkDeviceSize bytes = (VkDeviceSize)blocks * layer.blk_bytes;
        const VkDeviceSize scratch = (VkDeviceSize)acts_cap_ * c_.top_k * c_.hidden * sizeof(float);
        if (blocks <= layer.vram_blks || bytes > scratch / 2) return {host_k, host_v};
        for (int b = 0; b < blocks;) {
            if (!(layer.blk_to_ent[b] & KV_HOST_BIT)) { ++b; continue; }
            const int first = b++;
            while (b < blocks && (layer.blk_to_ent[b] & KV_HOST_BIT)) ++b;
            const VkDeviceSize offset = (VkDeviceSize)first * layer.blk_bytes;
            const VkDeviceSize count = (VkDeviceSize)(b - first) * layer.blk_bytes;
            gpu_.copy(hkcache_, layer.host_off + offset, ey_.b, ey_.off + offset, count);
            gpu_.copy(hvcache_, layer.host_off + offset, ey_.b, ey_.off + bytes + offset, count);
            kv_prompt_stage_bytes_ += 2 * count;
        }
        gpu_.barrier();
        return {ey_.addr(), ey_.addr() + bytes};
    }

    // Returns with a command buffer open; `deferred` collects the QSA layers whose keys the CPU caches after
    // the pass (dense attention), the others sync here to get their selection mask.
    void attention(int l, int n, int pos, std::vector<QsaUpdate>& deferred, bool kv_only = false) {
        const GLayer& g = L_[l];
        const int s = slot_[l], H = c_.hidden, AD = c_.n_heads * c_.head_dim;
        const VkDeviceSize kv = paged_kv_ ? kv_layers_[s].vram_off : (VkDeviceSize)s * kv_layer_bytes(kv_cap_);
        const VkDeviceSize fp16_bytes = (VkDeviceSize)(pos + n) * c_.n_kv_heads * c_.head_dim * 2;
        const VkDeviceSize scratch_bytes = (VkDeviceSize)acts_cap_ * c_.top_k * H * sizeof(float);
        const bool expand = kv_bits_ != 16 && !kv_only && n >= 128 && gpu_.coop() && 2 * fp16_bytes <= scratch_bytes;
        bool masked = false, qkv_started = false, selected_ids = false;
        if (qsa_slot_[l] >= 0) {
            const VkDeviceSize ho = (VkDeviceSize)qsa_slot_[l] * qsa_layer_stride_;
            const bool select = !kv_only && qsa_.needs_select(l, pos, n);
            const int cr = w_.layers[l].compress, top = qsa_.top_blocks(l);
            const uint64_t padded_blocks = groups((pos + n) / cr, 16) * 16;
            const uint64_t cap = acts_cap_, work = cap * c_.top_k * c_.moe_inter;
            selected_ids = select && (kv_bits_ == 16 || expand) && n >= 2048 && pos % cr == 0 && g.idx_q_norm.b && top > 0 &&
                           padded_blocks <= 65520 &&
                           (uint64_t)n * top <= work && padded_blocks * 128 <= work &&
                           (uint64_t)n * padded_blocks <= cap * c_.top_k * H &&
                           (uint64_t)groups(n, 16) * 16 * 512 <= cap * AD &&
                           ((uint64_t)n + pos / cr) * c_.idx_dim * 4 <= qsa_layer_stride_;
            const bool projected = (selected_ids || project_qsa_ || qsa_all_idx_k_) && select &&
                                   g.idx_q.rows != 0 && g.idx_k.rows != 0;
            const bool project_k_only = !projected && !select && n >= GEMM_MIN && g.idx_k.rows != 0;
            const size_t key_count = (size_t)n * c_.idx_dim;
            const VkDeviceSize q_off = hqsa_query_off_ ? hqsa_query_off_ : ho + key_count * 4;
            if (projected) {
                if (prompt_fuse_) {
                    PackFmt ip = prompt_mat(g.idx_k, xn_.addr(), kb_.addr(), n, "indexer_k");
                    prompt_mat(g.idx_q, xn_.addr(), qg_.addr(), n, "indexer_q", ip);
                } else {
                    mat(g.idx_k, xn_.addr(), kb_.addr(), n, H, 0, 0, "indexer_k");
                    mat(g.idx_q, xn_.addr(), qg_.addr(), n, H, 0, 0, "indexer_q");
                }
                gpu_.barrier();
                gpu_.copy(kb_.b, kb_.off, hqsa_, ho, key_count * 4);
                if (!selected_ids) gpu_.copy(qg_.b, qg_.off, hqsa_, q_off, key_count * c_.idx_heads * 4);
            } else if (project_k_only) {
                prompt_projection(g.idx_k, xn_.addr(), kb_.addr(), n, "indexer_k");
                gpu_.barrier();
                gpu_.copy(kb_.b, kb_.off, hqsa_, ho, key_count * 4);
            } else {
                gpu_.copy(xn_.b, xn_.off, hqsa_, ho, (VkDeviceSize)n * H * 4);
            }
            bool kv_pinned_early = false;
            if (selected_ids) {
                select_prompt_blocks(l, n, pos, ho + key_count * 4);
                deferred.push_back({l, true});
            } else if (select) {
                gpu_.barrier();
                auto ta0 = std::chrono::steady_clock::now();
                gpu_.submit_wait();
                auto ta1 = std::chrono::steady_clock::now();
                t_qwait_ += std::chrono::duration<double>(ta1 - ta0).count();
                gpu_.begin();
                bool kv_all_resident = !paged_kv_;
                if (paged_kv_ && !expand) {
                    const KvLayer& L = kv_layers_[s];
                    const int total_blks = (pos + n + L.blk_size - 1) / L.blk_size;
                    if (total_blks <= L.vram_blks) {
                        kv_all_resident = true;
                        const int b0 = pos / L.blk_size;
                        for (int b = 0; b < b0; b++) {
                            if ((L.blk_to_ent[b] & KV_HOST_BIT) != 0) { kv_all_resident = false; break; }
                        }
                    }
                }
                qkv_started = kv_all_resident && (projected || n >= 128);
                if (qkv_started) {
                    if (paged_kv_) {
                        const KvLayer& L = kv_layers_[s];
                        kv_pin_write(s, pos, n);
                        kv_flush_table(s, (pos + n + L.blk_size - 1) / L.blk_size);
                        kv_pinned_early = true;
                    }
                    // These projections and KV writes do not read the attention mask.
                    attention_qkv(g, s, n, pos, kv, false);
                    gpu_.submit_chain();
                }
                // Work in ordinary memory: the mapped buffers are slow to read (the selection reads its
                // input many times, and building the mask in place reads back write-combined memory).
                const float* host = reinterpret_cast<const float*>(hqsa_->map + ho);
                const float* qhost = reinterpret_cast<const float*>(hqsa_->map + q_off);
                std::vector<std::vector<int>> blocks;
                qsa_mask_.resize((size_t)n * mask_words_);
                if (projected) {
                    qsa_.update(l, nullptr, n, pos, host);
                    qsa_.select(l, nullptr, n, pos, blocks, qhost, qsa_mask_.data(), mask_words_);
                } else {
                    qsa_x_.assign(host, host + (size_t)n * H);
                    qsa_.update(l, qsa_x_.data(), n, pos);
                    qsa_.select(l, qsa_x_.data(), n, pos, blocks, nullptr, qsa_mask_.data(), mask_words_);
                }
                std::memcpy(hmask_->map, qsa_mask_.data(), qsa_mask_.size() * 4);
                t_qsel_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - ta1).count();
                masked = true;
            } else {
                deferred.push_back({l, project_k_only});
            }
            if (paged_kv_ && kv_pinned_early) {
                // Every prior block is already resident in VRAM; update hit stats without touching kv_tbl_.
                KvLayer& L = kv_layers_[s];
                const int complete = (pos + n) / cr;
                const int words = std::min(mask_words_, (complete + 31) / 32);
                const int pin_b0 = pos / L.blk_size;
                int last_page = -1;
                for (int w = 0; w < words; w++) {
                    uint32_t bits = 0;
                    for (int t = 0; t < n; t++) bits |= qsa_mask_[(size_t)t * mask_words_ + w];
                    while (bits) {
                        const int bit = std::countr_zero(bits);
                        bits &= bits - 1;
                        const int qblk = w * 32 + bit;
                        if (qblk >= complete) continue;
                        const int pb0 = (qblk * cr) / L.blk_size;
                        const int pb1 = ((qblk + 1) * cr - 1) / L.blk_size;
                        for (int pb = pb0; pb <= pb1; pb++) {
                            if (pb == last_page || pb >= pin_b0) continue;
                            last_page = pb;
                            const uint32_t ent = L.blk_to_ent[pb];
                            if ((ent & KV_HOST_BIT) == 0) { L.slot_last[ent] = ++L.clock; kv_page_hits_++; }
                        }
                    }
                }
            }
            if (kv_pinned_early) goto after_paged_kv;
        }
        if (paged_kv_) {
            const KvLayer& L = kv_layers_[s];
            const auto [pin_b0, pin_b1] = kv_pin_write(s, pos, n);
            if (!kv_only && !selected_ids && !expand) {
                std::vector<int> req;
                const int total_blks = (pos + n + L.blk_size - 1) / L.blk_size;
                if (masked) {
                    const int cr = w_.layers[l].compress;
                    const int complete = (pos + n) / cr;
                    const int words = std::min(mask_words_, (complete + 31) / 32);
                    int last_page = -1;
                    for (int w = 0; w < words; w++) {
                        uint32_t bits = 0;
                        for (int t = 0; t < n; t++) bits |= qsa_mask_[(size_t)t * mask_words_ + w];
                        while (bits) {
                            const int bit = std::countr_zero(bits);
                            bits &= bits - 1;
                            const int qblk = w * 32 + bit;
                            if (qblk >= complete) continue;
                            const int pb0 = (qblk * cr) / L.blk_size;
                            const int pb1 = ((qblk + 1) * cr - 1) / L.blk_size;
                            for (int pb = pb0; pb <= pb1; pb++) {
                                if (pb == last_page) continue;
                                last_page = pb;
                                if (pb < pin_b0 || pb > pin_b1) req.push_back(pb);
                            }
                        }
                    }
                } else {
                    // Dense attention: stage the most recent prior blocks that fit in VRAM.
                    for (int b = pin_b0 - 1; b >= 0; b--) req.push_back(b);
                }
                if (!req.empty()) kv_stage_read(s, req, pin_b0, pin_b1);
                kv_flush_table(s, total_blks);
            } else {
                kv_flush_table(s, (pos + n + L.blk_size - 1) / L.blk_size);
            }
        }
        after_paged_kv:
        if (!qkv_started) {
            const VkDeviceSize id_bytes = selected_ids ? align256((VkDeviceSize)n * qsa_.top_blocks(l) * sizeof(uint32_t)) : 0;
            attention_qkv(g, s, n, pos, kv, kv_only, id_bytes);
        }
        if (kv_only) return;
        uint64_t keys = kcache_->addr + kv, values = vcache_->addr + kv;
        const bool read_pages = paged_kv_ && !expand;
        if (expand) {
            const KvLayer& L = kv_layers_[s];
            // Reuse the expert output buffer after block selection. Cooperative attention consumes FP16 tiles.
            const uint32_t blocks = groups(pos + n, 8), width = std::min(blocks, 65535u);
            gpu_.dispatch(kv_kernels_.expand, PcKvExpand{keys, values, hkcache_->addr + L.host_off, hvcache_->addr + L.host_off,
                kv_tbl_->addr + L.tbl_off, ey_.addr(), ey_.addr() + fp16_bytes, (uint32_t)(pos + n),
                (uint32_t)c_.n_kv_heads, (uint32_t)L.blk_size}, width, c_.n_kv_heads, groups(blocks, width));
            gpu_.barrier();
            keys = ey_.addr();
            values = keys + fp16_bytes;
        }
        const bool dense_i8 = contiguous_i8_ && !masked && n >= 128 && c_.n_heads % c_.n_kv_heads == 0 &&
                              c_.n_heads / c_.n_kv_heads <= 16;
        if (selected_ids || dense_i8) {
            if (read_pages) {
                const KvLayer& L = kv_layers_[s];
                const auto [host_k, host_v] = prompt_host_kv(L, pos + n);
                struct SparseAttentionPaged {
                    uint64_t q, k, v, gate, output, ids; uint32_t pos, heads, kv_heads, cr, top; float scale;
                    uint64_t hk, hv, blk_table; uint32_t kv_blk;
                };
                gpu_.dispatch("attention_coop_selected_paged", SparseAttentionPaged{qo_.addr(), kcache_->addr + L.vram_off,
                    vcache_->addr + L.vram_off, qg_.addr(), att_.addr(), act_.addr(), (uint32_t)pos, (uint32_t)c_.n_heads,
                    (uint32_t)c_.n_kv_heads, (uint32_t)w_.layers[l].compress, (uint32_t)qsa_.top_blocks(l),
                    1.f / std::sqrt((float)c_.head_dim), host_k, host_v,
                    kv_tbl_->addr + L.tbl_off, (uint32_t)L.blk_size}, n, c_.n_kv_heads);
            } else {
                struct SparseAttention {
                    uint64_t q, k, v, gate, output, ids; uint32_t pos, heads, kv_heads, cr, top; float scale;
                };
                gpu_.dispatch(contiguous_i8_ ? "attention_coop_selected_i8" : "attention_coop_selected", SparseAttention{qo_.addr(), keys, values,
                    qg_.addr(), att_.addr(), act_.addr(), (uint32_t)pos, (uint32_t)c_.n_heads, (uint32_t)c_.n_kv_heads,
                    selected_ids ? (uint32_t)w_.layers[l].compress : 1u, selected_ids ? (uint32_t)qsa_.top_blocks(l) : 0u, 1.f / std::sqrt((float)c_.head_dim)}, n, c_.n_kv_heads);
            }
        } else attention_result(s, n, pos, keys, values, masked ? w_.layers[l].compress : 0, read_pages);
        gpu_.barrier();
        qx_valid_ = false;
        prompt_projection(g.o, att_.addr(), mix_.addr(), n, "attn_o");
        gpu_.barrier();
    }

    void attention_result(int s, int n, int pos, uint64_t keys, uint64_t values, int compress, bool read_pages) {
        const bool can_tile = gpu_.coop() && !contiguous_i8_ && n >= 128 && pos % 16 == 0 && (!read_pages || (kv_bits_ == 16 && kv_layers_[s].blk_size % 16 == 0));
        const int tiled = can_tile ? n / 16 * 16 : 0;
        const float scale = 1.0f / std::sqrt((float)c_.head_dim);
        if (tiled) {
            if (read_pages) {
                const KvLayer& L = kv_layers_[s];
                struct PrefillPagedPC {
                    uint64_t q, k, v, gate, output, mask;
                    uint32_t pos, heads, kv_heads, cr, mask_words;
                    float scale;
                    uint64_t hk, hv, blk_table;
                    uint32_t kv_blk;
                } pc{qo_.addr(), keys, values, qg_.addr(), att_.addr(), hmask_->addr,
                     (uint32_t)pos, (uint32_t)c_.n_heads, (uint32_t)c_.n_kv_heads, (uint32_t)compress, (uint32_t)mask_words_, scale,
                     hkcache_->addr + L.host_off, hvcache_->addr + L.host_off, kv_tbl_->addr + L.tbl_off, (uint32_t)L.blk_size};
                gpu_.dispatch("attention_coop_prefill_paged", pc, tiled / 16, c_.n_heads);
            } else {
                struct PrefillPC {
                    uint64_t q, k, v, gate, output, mask;
                    uint32_t pos, heads, kv_heads, cr, mask_words;
                    float scale;
                } pc{qo_.addr(), keys, values, qg_.addr(), att_.addr(), hmask_->addr,
                     (uint32_t)pos, (uint32_t)c_.n_heads, (uint32_t)c_.n_kv_heads, (uint32_t)compress, (uint32_t)mask_words_, scale};
                gpu_.dispatch("attention_coop_prefill", pc, tiled / 16, c_.n_heads);
            }
            pos += tiled;
            n -= tiled;
            if (!n) return;
        }
        for (int off_t = 0; off_t < n; off_t += ATT_PART_MAX) {
            const int m = std::min(ATT_PART_MAX, n - off_t);
            const int pos_t = pos + off_t;
            const VkDeviceSize offset = (VkDeviceSize)(tiled + off_t) * c_.n_heads * c_.head_dim * 4;
            const VkDeviceSize mask_off = (VkDeviceSize)(tiled + off_t) * mask_words_ * 4;
            // split-K over keys: many splits when few tokens (decode), few when the batch is already wide
            const int maxlen = pos_t + m;
            int splits = m <= NT ? (maxlen + 255) / 256 : (maxlen + 1023) / 1024;
            splits = std::max(1, std::min(splits, std::min(64, ATT_PART_MAX / m)));
            const int chunk = (maxlen + splits - 1) / splits;
            if (read_pages) {
                const KvLayer& L = kv_layers_[s];
                if (compress) {
                    PcAttnQsaPaged pa{qo_.addr() + offset, keys, values, part_.addr(),
                                      (uint32_t)pos_t, (uint32_t)c_.n_heads, (uint32_t)c_.n_kv_heads, (uint32_t)chunk, (uint32_t)splits,
                                      scale, hmask_->addr + mask_off, (uint32_t)compress,
                                      (uint32_t)mask_words_, hkcache_->addr + L.host_off, hvcache_->addr + L.host_off,
                                      kv_tbl_->addr + L.tbl_off, (uint32_t)L.blk_size};
                    gpu_.dispatch(kv_kernels_.masked, pa, m, c_.n_heads, splits);
                } else {
                    PcAttnPaged pa{qo_.addr() + offset, keys, values, part_.addr(),
                                   (uint32_t)pos_t, (uint32_t)c_.n_heads, (uint32_t)c_.n_kv_heads, (uint32_t)chunk, (uint32_t)splits,
                                   scale, hkcache_->addr + L.host_off, hvcache_->addr + L.host_off, kv_tbl_->addr + L.tbl_off,
                                   (uint32_t)L.blk_size};
                    gpu_.dispatch(kv_kernels_.dense, pa, m, c_.n_heads, splits);
                }
            } else if (compress) {
                PcAttnQsa pa{qo_.addr() + offset, keys, values, part_.addr(), (uint32_t)pos_t, (uint32_t)c_.n_heads,
                             (uint32_t)c_.n_kv_heads, (uint32_t)chunk, (uint32_t)splits, scale, hmask_->addr + mask_off,
                             (uint32_t)compress, (uint32_t)mask_words_};
                gpu_.dispatch(contiguous_i8_ ? "attention_qsa_kv8" : "attention_qsa_kv16", pa, m, c_.n_heads, splits);
            } else {
                PcAttn pa{qo_.addr() + offset, keys, values, part_.addr(), (uint32_t)pos_t, (uint32_t)c_.n_heads,
                          (uint32_t)c_.n_kv_heads, (uint32_t)chunk, (uint32_t)splits, scale};
                gpu_.dispatch(contiguous_i8_ ? "attention_kv8" : "attention_kv16", pa, m, c_.n_heads, splits);
            }
            gpu_.barrier();
            PcAttnCombine pc{part_.addr(), qg_.addr() + 2 * offset, att_.addr() + offset, (uint32_t)c_.n_heads, (uint32_t)splits};
            gpu_.dispatch("attn_combine", pc, m, c_.n_heads);
            if (off_t + m < n) gpu_.barrier();
        }
    }

    // In the packed path, ey_ holds the quantized, expert-ordered gate input. The gate
    // writes the down input in act_, with one FP32 scale and scaled sum per 32 codes.
    void dispatch_mmq(const std::string& pipeline, const PcExpert& p, uint32_t n, uint32_t entries,
                      bool packed = false) {
        const bool gate = p.x_mode == 0;
        uint64_t codes = mmq_codes_.addr(), meta = mmq_meta_.addr();
        if (packed) {
            codes = gate ? ey_.addr() : act_.addr();
            meta = codes + (uint64_t)n * p.cols * (gate ? c_.top_k : 1);
        }
        if (!packed || gate) {
            const uint32_t blocks = n * (p.cols / 32);
            const uint32_t tiles = groups(blocks, 8), width = std::min(65535u, tiles);
            struct Quant { uint64_t x, codes, meta; uint32_t blocks, cols, top, pad; uint64_t routes; };
            gpu_.dispatch(packed ? "mmq_pack_routes" : "mmq_quant",
                          Quant{p.x, codes, meta, blocks, p.cols, (uint32_t)c_.top_k, 0, comb_.addr()},
                          width, groups(tiles, width));
            gpu_.barrier();
        }
        struct Product {
            uint64_t table, toks, x, meta, y;
            uint32_t woff1, soff1, woff2, soff2, rows, cols;
            uint64_t out_meta;
        };
        const uint64_t out_meta = packed && gate ? p.y + (uint64_t)n * c_.top_k * p.rows : 0;
        gpu_.dispatch(pipeline.c_str(), Product{p.table, p.toks, codes, meta, p.y,
                      p.woff1, p.soff1, p.woff2, p.soff2, p.rows, p.cols, out_meta}, p.rows / 64, entries);
    }

    // Routed experts of layer l. Syncs once after routing: the GPU runs the experts it has cached while the CPU
    // computes the others from the mapped GGUF; the fused combine injects directly into residual streams `x_addr`.
    void moe(int l, int n, uint64_t x_addr) {
        const GLayer& g = L_[l];
        const Q4Layer& W = w_.layers[l];
        const int H = c_.hidden, TK = c_.top_k, E = c_.n_experts, I = c_.moe_inter;
        prompt_projection(g.router, xn_.addr(), rlogits_.addr(), n, "router");
        gpu_.barrier();
        const bool plan = gpu_route_ && !stream_on_ && !xscratch_ && tail_skip_ == 0 &&
                          n <= NT && n * TK <= PLAN_CAP;
        PcRoute pr{rlogits_.addr(), sel_.addr(), selw_.addr(), (uint32_t)E, (uint32_t)TK};
        const bool direct_handoff = n <= NT && !plan;
        if (direct_handoff) {
            struct HandoffPC { PcRoute route; uint64_t x, host_x; uint32_t hidden; };
            pr.sel = hsel_->addr;
            gpu_.dispatch("moe_route_handoff", HandoffPC{pr, xn_.addr(), hxn_->addr, (uint32_t)H}, n);
        } else {
            gpu_.dispatch("moe_route", pr, n);
            gpu_.barrier();
        }
        if (plan) {
            // Slots with an outstanding upload remain CPU jobs for this layer.
            uint64_t* loc = reinterpret_cast<uint64_t*>(plan_locations_->map);
            for (int e = 0; e < E; e++) {
                int key = l * E + e;
                loc[e] = where_[key].first >= 0 && !(filling_ && fresh_[key]) ? slot_addr(where_[key]) : 0;
            }
            struct PlanPC { uint64_t ids, loc, entries, tokens, result; uint32_t count, top_k; };
            gpu_.dispatch("decode_route_plan", PlanPC{sel_.addr(), plan_locations_->addr, plan_entries_.addr(),
                plan_tokens_.addr(), plan_result_->addr, (uint32_t)(n * TK), (uint32_t)TK}, 1);
        }
        if (!direct_handoff) {
            gpu_.copy(sel_.b, sel_.off, hsel_, 0, (VkDeviceSize)n * TK * 4);
            if (!stream_on_) gpu_.copy(xn_.b, xn_.off, hxn_, 0, (VkDeviceSize)n * H * 4);
        }
        gpu_.barrier();
        auto tp0 = std::chrono::steady_clock::now();
        if (moe_end_.time_since_epoch().count()) t_rec_ += std::chrono::duration<double>(tp0 - moe_end_).count();
        gpu_.submit_wait();
        auto tp1 = std::chrono::steady_clock::now();
        const bool st = stream_on_ && l < c_.n_layers;
        if (st) stream_synced(l);
        const uint64_t sbase = st ? stream_[l & 1]->addr : 0;
        if (filling_) {
            if (fill_job_.valid() && fill_repacked_.load(std::memory_order_acquire)) {
                fill_job_.get();
                fill_up_.flush_async();
            }
            if (!fill_job_.valid() && gpu_.async_done()) fills_landed();
        }

        // split the selections into cached (GPU) and other (CPU) experts, build the GPU tables
        const uint32_t* sel = (const uint32_t*)hsel_->map;
        if (trace_) {  // QW_TRACE: [1, layer, n, selections[n * top_k]]
            const uint32_t h[3] = {1, (uint32_t)l, (uint32_t)n};
            std::fwrite(h, 4, 3, trace_);
            std::fwrite(sel, 4, (size_t)n * TK, trace_);
        }
        per_.resize(E);
        for (auto& p : per_) p.clear();
        for (int i = 0; i < n * TK; i++) per_[sel[i]].push_back(i);  // selection index = t * TK + k
        const bool gemm = n >= EXPERT_GEMM_MIN && I % 64 == 0 && H % 64 == 0;
        const uint32_t chunk = gemm ? 64 : NT, rpw = gemm ? 64 : 8;
        ExpertEntry* ent = (ExpertEntry*)htab_->map;
        uint32_t* toks = (uint32_t*)(htab_->map + htab_toks_);
        uint32_t* comb = (uint32_t*)(htab_->map + htab_comb_);
        uint32_t ne = 0, row = 0;
        if (plan) {
            const auto* result = reinterpret_cast<const uint32_t*>(plan_result_->map);
            row = result[0];
            ne = result[1];
            std::memcpy(comb, result + 2, (size_t)n * TK * sizeof(uint32_t));
        }
        cpu_experts_.clear();
        const bool direct = xscratch_ && !st && !victims_.empty();
        const bool skip = tail_skip_ > 0 && !st;
        if (skip) xskip_.assign(E, 0);
        xskip_idx_.clear();
        xcopies_.clear();
        size_t stream_tail = st ? stream_list_[l].size() : 0;
        xmiss_.clear();
        for (int e = 0; e < E; e++) {
            if (per_[e].empty()) continue;
            const int key = l * E + e;
            usage_[key] += per_[e].size();
            recent_[key] += (uint32_t)per_[e].size();
            if (ema_ > 0) heat_[key] += (float)per_[e].size();
            if (use_pred_) pass_used_.push_back({key, (uint32_t)per_[e].size()});
            if (skip && where_[key].first < 0) {
                bool tail = true;
                for (int i : per_[e]) if (i % TK + 1 < tail_skip_) { tail = false; break; }
                if (tail) { xskip_[e] = 1; continue; }
            }
            if (!direct) continue;
            if (where_[key].first < 0) xmiss_.push_back(e);
            else slots_[where_[key].first][where_[key].second].tick = tick_;
        }
        const bool xd = direct && !xmiss_.empty();
        if (xd) {
            // The hottest missed experts of the layer go to the card now: the copy and their kernels are part of
            // the submission below, so the GPU has them while the CPU computes the others.
            xbase_.assign(E, 0);
            const size_t nd = std::min<size_t>((size_t)direct_limit(n), (size_t)(xdirect_frac_ * xmiss_.size() + 0.5f));
            std::partial_sort(xmiss_.begin(), xmiss_.begin() + nd, xmiss_.end(), [&](int a, int b) {
                // Each transfer costs one expert, even when several tokens reuse it.
                if (prefer_window_reuse_ && per_[a].size() != per_[b].size()) return per_[a].size() > per_[b].size();
                const float ha = heat(l * E + a), hb = heat(l * E + b);
                return ha != hb ? ha > hb : a < b;
            });
            const int k = g.cls;
            auto& sl = slots_[k];
            uint32_t nscratch = 0;
            for (size_t i = 0; i < nd; i++) {
                const int e = xmiss_[i], key = l * E + e;
                int v = -1;
                while (vnext_[k] < victims_[k].size()) {  // the coldest slot not used or uploading in this pass
                    const int c = victims_[k][vnext_[k]];
                    if (sl[c].tick != tick_ && !(sl[c].key >= 0 && fresh_[sl[c].key])) { v = c; break; }
                    vnext_[k]++;
                }
                if (v >= 0 && (sl[v].key < 0 || heat(key) >= heat(sl[v].key) + fill_margin())) {
                    if (sl[v].key >= 0) where_[sl[v].key] = {-1, -1};
                    sl[v].key = key;
                    sl[v].tick = tick_;
                    where_[key] = {k, v};
                    vnext_[k]++;
                    fills_++;
                    xcopies_.push_back({sl[v].buf, sl[v].off, e});
                } else if ((VkDeviceSize)(nscratch + 1) * g.slot_size <= xscratch_->size) {
                    xbase_[e] = xscratch_->addr + (uint64_t)nscratch * g.slot_size;
                    xcopies_.push_back({xscratch_, (VkDeviceSize)nscratch * g.slot_size, e});
                    nscratch++;
                }
            }
            xcopied_ += xcopies_.size();
        }
        for (int e = 0; e < E; e++) {
            if (per_[e].empty()) continue;
            const int key = l * E + e;
            if (plan) {
                if (comb[per_[e][0]] == UINT32_MAX) {
                    if (where_[key].first < 0) pending_.push_back(key);
                    misses_ += per_[e].size();
                    cpu_experts_.push_back(e);
                } else {
                    slots_[where_[key].first][where_[key].second].tick = tick_;
                    hits_ += per_[e].size();
                }
                continue;
            }
            uint64_t base;
            if (skip && xskip_[e]) {
                if (!direct) pending_.push_back(key);
                skipped_ += per_[e].size();
                xskip_idx_.insert(xskip_idx_.end(), per_[e].begin(), per_[e].end());
                continue;
            }
            if (xd && where_[key].first < 0 && xbase_[e]) {
                direct_ += per_[e].size();
                base = xbase_[e];
            } else if (where_[key].first < 0) {
                if (!direct) pending_.push_back(key);
                if (!st) {
                    misses_ += per_[e].size();
                    cpu_experts_.push_back(e);
                    continue;
                }
                streamed_ += per_[e].size();
                int index = stream_idx_[key];
                if (index < 0) {
                    index = (int)stream_tail++;
                    xcopies_.push_back({stream_[l & 1], (VkDeviceSize)index * g.slot_size, e});
                    stream_demand_bytes_ += g.slot_size;
                }
                base = sbase + (VkDeviceSize)index * g.slot_size;
            } else {
                slots_[where_[key].first][where_[key].second].tick = tick_;
                if (filling_ && fresh_[key]) {  // still on its way to the card: the CPU computes it this once
                    misses_ += per_[e].size();
                    cpu_experts_.push_back(e);
                    continue;
                }
                hits_ += per_[e].size();
                base = slot_addr(where_[key]);
            }
            for (size_t i0 = 0; i0 < per_[e].size(); i0 += chunk) {
                const uint32_t cnt = (uint32_t)std::min<size_t>(chunk, per_[e].size() - i0);
                ent[ne++] = {base, row, cnt};
                for (uint32_t j = 0; j < cnt; j++) {
                    const int i = per_[e][i0 + j];
                    toks[row + j] = (uint32_t)(i / TK);
                    comb[i] = row + j;
                }
                row += cnt;
            }
        }
        const uint32_t gpu_rows = row;
        const bool packed = pack_routes_ && gemm && st && gpu_rows == (uint32_t)n * TK && !g.mmq_up.empty();
        if (st) stream_wait(l);
        auto tq1 = std::chrono::steady_clock::now();

        // GPU: start route/expert PCIe uploads immediately and overlap them with the shared-expert dispatches
        // before synchronizing transfers right ahead of the routed-expert kernels.
        gpu_.begin();
        if (packed) gpu_.copy(htab_, htab_comb_, comb_.b, comb_.off, (VkDeviceSize)n * TK * 4);
        if (!xcopies_.empty()) {
            for (const XCopy& c : xcopies_) gpu_.copy(xarena_[l], (VkDeviceSize)c.e * g.slot_size, c.dst, c.doff, g.slot_size);
            gpu_.mark(st ? "prompt_demand_upload" : "decode_expert_upload");
        }
        mat(g.sgate, xn_.addr(), sgate_.addr(), n, H, 0, 0, "shared_gate");
        if (!prompt_mat_swiglu(g.sh_gate, g.sh_up, xn_.addr(), sact_.addr(), n))
            mat_swiglu(g.sh_gate, g.sh_up, xn_.addr(), sact_.addr(), n);
        gpu_.compute_barrier();
        qx_valid_ = false;
        prompt_projection(g.sh_down, sact_.addr(), sy_.addr(), n, "shared_down");
        if (packed || !xcopies_.empty()) {
            gpu_.barrier();
            if (!xcopies_.empty()) gpu_.mark(st ? "prompt_demand_sync" : "decode_expert_sync");
            else gpu_.mark("route_table_upload");
        } else if (ne) {
            gpu_.compute_barrier();
        }
        if (ne) {
            const uint64_t tab = plan ? plan_entries_.addr() : htab_->addr;
            const uint64_t tk = plan ? plan_tokens_.addr() : htab_->addr + htab_toks_;
            PcExpert pu{tab, tk, xn_.addr(), act_.addr(), 0, g.s_gate, g.off_up, g.s_up, (uint32_t)I, (uint32_t)H,
                        (uint32_t)H, (uint32_t)I, 0};
            if (gemm && st && !g.mmq_up.empty()) dispatch_mmq(packed ? g.mmq_up_packed : g.mmq_up, pu, n, ne, packed);
            else gpu_.dispatch((gemm ? g.gemm_up : g.pipe_up).c_str(), pu, groups(I, rpw), ne);
            gpu_.compute_barrier();
            qx_valid_ = false;
            PcExpert pd{tab, tk, act_.addr(), ey_.addr(), g.off_down, g.s_down, 0, 0, (uint32_t)H, (uint32_t)I,
                        (uint32_t)I, (uint32_t)H, 1};
            if (gemm && st && !g.mmq_down.empty()) dispatch_mmq(g.mmq_down, pd, gpu_rows, ne, packed);
            else gpu_.dispatch((gemm ? g.gemm_down : g.pipe_down).c_str(), pd, groups(H, rpw), ne);
        }
        gpu_.barrier();
        gpu_.submit_chain();
        auto tq2 = std::chrono::steady_clock::now();
        t_tab_ += std::chrono::duration<double>(tq1 - tp1).count();
        t_sub_ += std::chrono::duration<double>(tq2 - tq1).count();

        // CPU: the other experts, straight from the mapped weights; pack output to fp16 for 2x less PCIe traffic
        size_t rows_cpu = 0;
        for (int e : cpu_experts_) rows_cpu += per_[e].size();
        cpu_exp_n_ += cpu_experts_.size();
        if (rows_cpu) {
            const float* xn = (const float*)hxn_->map;
            cg_.resize(rows_cpu * I);
            if (!paired_experts_) cu_.resize(rows_cpu * I);
            cx_.resize(rows_cpu * H);
            cy_f32_.resize(rows_cpu * H);
            cmats_.resize(cpu_experts_.size() * 3);
            std::vector<gq::Job> jobs;
            size_t r = 0;
            for (size_t a = 0; a < cpu_experts_.size(); a++) {
                const int e = cpu_experts_[a], cnt = (int)per_[e].size();
                cmats_[a * 3] = W.ex_gate.slice(e);
                cmats_[a * 3 + 1] = W.ex_up.slice(e);
                cmats_[a * 3 + 2] = W.ex_down.slice(e);
                if (shared_arena_ && arena_ready_) {
                    const uint8_t* base = xarena_[l]->map + (size_t)e * g.slot_size;
                    if (native_expert_layout(W.ex_gate.type)) cmats_[a * 3].data = base;
                    if (native_expert_layout(W.ex_up.type)) cmats_[a * 3 + 1].data = base + g.off_up;
                    if (native_expert_layout(W.ex_down.type)) cmats_[a * 3 + 2].data = base + g.off_down;
                }
                // a single token's input is used in place; several are gathered into consecutive rows
                const float* x = xn + (size_t)(per_[e][0] / TK) * H;
                if (cnt > 1) {
                    for (int j = 0; j < cnt; j++) std::memcpy(&cx_[(r + j) * H], xn + (size_t)(per_[e][j] / TK) * H, (size_t)H * 4);
                    x = &cx_[r * H];
                }
                for (int j = 0; j < cnt; j++) comb[per_[e][j]] = gpu_rows + (uint32_t)(r + j);
                jobs.push_back({&cmats_[a * 3], x, &cg_[r * I], cnt});
                if (paired_experts_) jobs.back().up = &cmats_[a * 3 + 1];
                else jobs.push_back({&cmats_[a * 3 + 1], x, &cu_[r * I], cnt});
                r += cnt;
            }
            gq::run_jobs(cpu_, jobs);
            if (!paired_experts_) cpu_.parallel_for((int64_t)cg_.size(), [&](int64_t b, int64_t e2) {
                for (int64_t i = b; i < e2; i++) cg_[i] = ck::silu(cg_[i]) * cu_[i];
            }, 4096);
            jobs.clear();
            r = 0;
            for (size_t a = 0; a < cpu_experts_.size(); a++) {
                const int cnt = (int)per_[cpu_experts_[a]].size();
                jobs.push_back({&cmats_[a * 3 + 2], &cg_[r * I], cy_f32_.data() + r * H, cnt});
                r += cnt;
            }
            gq::run_jobs(cpu_, jobs);
            uint16_t* cy16 = (uint16_t*)hcy_->map;
            cpu_.parallel_for((int64_t)rows_cpu, [&](int64_t b, int64_t e2) {
                f32_to_f16_vec(cy_f32_.data() + (size_t)b * H, cy16 + (size_t)b * H, (size_t)(e2 - b) * H);
            }, 1);
        }
        t_gpu_ += std::chrono::duration<double>(tp1 - tp0).count();
        t_cpu_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - tp1).count();
        const bool chain_done = gpu_.chain_done();  // before the profile below waits for it
        if (prof_lag_) {  // QW_PROFILE=3: how long the GPU part of the layer runs on after the CPU part, by misses
            const auto tl0 = std::chrono::steady_clock::now();
            while (!gpu_.chain_done()) {}
            const double lag = std::chrono::duration<double>(std::chrono::steady_clock::now() - tl0).count();
            if (!chain_done) n_lag_++;
            t_lag_ += lag;
            const size_t m = std::min<size_t>(cpu_experts_.size() + xcopies_.size(), 15);
            lag_n_[m]++; lag_t_[m] += lag; lag_late_[m] += !chain_done; lag_x_[m] += xcopies_.size();
            lag_cpu_[m] += std::chrono::duration<double>(tl0 - tq2).count();
        }
        if (direct && !xmiss_.empty()) {
            if (xdirect_tune_)
                xdirect_frac_ = std::max(0.05f, std::min(0.95f, xdirect_frac_ + (chain_done ? 0.02f : -0.01f)));
            xfrac_sum_ += xdirect_frac_;
            xfrac_n_++;
        }

        // GPU: upload fp16 CPU rows + row_ids, then run fused combine + hyper-connection injection
        size_t rows_up = rows_cpu;
        if (!xskip_idx_.empty()) {  // the lookups left out read a row of zeros behind the CPU rows
            std::memset(hcy_->map + rows_cpu * H * 2, 0, (size_t)H * 2);
            for (int i : xskip_idx_) comb[i] = gpu_rows + (uint32_t)rows_cpu;
            rows_up++;
        }
        if (rows_up) gpu_.copy(hcy_, 0, cy16_.b, cy16_.off, (VkDeviceSize)rows_up * H * 2);
        if (!packed) gpu_.copy(htab_, htab_comb_, comb_.b, comb_.off, (VkDeviceSize)n * TK * 4);
        gpu_.barrier();
        PcMoeCombineHc pc{x_addr, inj_cur_.addr(), sgate_.addr(), sy_.addr(), ey_.addr(), cy16_.addr(), comb_.addr(),
                          selw_.addr(), (uint32_t)H, (uint32_t)c_.hc, (uint32_t)TK, gpu_rows, inj_parts_ ? 1u : 0u};
        gpu_.dispatch("q4_moe_combine_hc", pc, groups(H / 4, 256), n);
        gpu_.barrier();
        moe_end_ = std::chrono::steady_clock::now();
    }

    // One trunk pass over n tokens. logits: of the last token, or with `spec` (a speculative pass of at most
    // draft_ + 1 tokens, see forward_all) of every token, with per-token snapshots of the recurrent state.
    // The cache fills planned before the last pass are in their slots (blocks until they are).
    void fills_landed() {
        if (fill_job_.valid()) {
            fill_job_.get();
            fill_up_.flush_async();
        }
        gpu_.async_wait();
        for (int key : fill_keys_) fresh_[key] = 0;
        fill_keys_.clear();
        filling_ = false;
        arena_fill_ = false;
    }

    void forward_chunk(const int* tokens, int n, float* logits, bool spec, bool stream = false, int* winners = nullptr,
                       int next_ple_n = 0) {
        using Clock = std::chrono::steady_clock;
        const bool timed = window_timing_ && n <= NT;
        const auto start = timed ? Clock::now() : Clock::time_point{};
        const double rec = t_rec_, route_wait = t_gpu_, cpu = t_cpu_, emb = t_emb_, tab = t_tab_, sub = t_sub_, tail = t_tail_;
        if (filling_ && (stream || !arena_fill_ || !pending_.empty() || gpu_.async_done())) fills_landed();
        ensure_kv(pos_ + n);
        const int H = c_.hidden, HC = c_.hc_dim();
        const bool broadcast = n > NT && c_.hc > 1;
        trunk_broadcast_ = broadcast;
        const int embedding_stride = broadcast ? H : HC;
        float* hx = (float*)hx_->map;
        for (int t = 0; t < n; t++) toks_[pos_ + t] = tokens[t];
        if (trace_) {  // QW_TRACE: [0, position, n, tokens[n]]
            const uint32_t h[3] = {0, (uint32_t)pos_, (uint32_t)n};
            std::fwrite(h, 4, 3, trace_);
            std::fwrite(tokens, 4, (size_t)n, trace_);
        }
        auto te0 = std::chrono::steady_clock::now();
        const bool direct_ple = ple_hist_ && ple_reader_.direct();
        const bool ple_hit = direct_ple && ple_prefetched_pos_ == pos_ && ple_prefetched_n_ == n;
        const bool ple_async = direct_ple && !ple_hit && stream && ple_layer_ > 0;
        if (!ple_hit && ple_reader_.async_active()) {
            ple_reader_.wait_async();
            ple_prefetched_pos_ = -1;
            ple_prefetched_n_ = 0;
        }
        if (ple_hit) {
            ple_prefetched_pos_ = -1;
            ple_prefetched_n_ = 0;
        }
        cpu_.parallel_for(n, [&](int64_t b, int64_t e) {
            for (int64_t t = b; t < e; t++) {
                float* x = hx + (size_t)t * embedding_stride;
                gq::dequant_row(w_.embed.type, w_.embed.row(tokens[t]), H, x);
                if (!broadcast)
                    for (int s = 1; s < c_.hc; s++) std::memcpy(x + (size_t)s * H, x, H * sizeof(float));
                if (ple_hist_ && !direct_ple)
                    q4_ple_embed(c_, w_, toks_.data(), pos_ + (int)t, (float*)hemb_->map + (size_t)t * H);
            }
        }, 1);
        if (direct_ple && !ple_hit) {
            if (ple_async) ple_reader_.start_async(toks_.data(), pos_, n, (float*)hemb_->map);
            else ple_reader_.embed_batch(cpu_, toks_.data(), pos_, n, (float*)hemb_->map);
        }
        t_emb_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - te0).count();
        if (use_pred_) {  // learn from the previous pass and rescore the experts
            auto tq0 = std::chrono::steady_clock::now();
            if (!pred_ready_) {
                const char* pf = std::getenv("QW_PRED_FILE");
                pred_.init(n_keys(), usage_, pf ? pf : opt_.stats_path.empty() ? "" : opt_.stats_path + ".pred");
                pred_ready_ = true;
                std::fprintf(stderr, "[vulkan] expert predictor: %llu training steps loaded\n",(unsigned long long)pred_.trained());
            }
            // The step for a pass runs on its own thread during the following pass (the trunk mostly waits
            // for the GPU), so the scores the fills below read are one pass behind.
            if (pred_job_.valid()) pred_job_.get();
            t_pred_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - tq0).count();
        }
        // cache fills queued by the previous pass
        // (the most used of the experts the previous pass missed, over all layers)
        {
            const size_t nf = std::min<size_t>(MAX_FILLS, pending_.size());
            std::partial_sort(pending_.begin(), pending_.begin() + nf, pending_.end(),
                              [&](int a, int b) { return heat(a) != heat(b) ? heat(a) > heat(b) : a < b; });
            auto tf0 = std::chrono::steady_clock::now();
            std::vector<std::pair<int, uint8_t*>> jobs;  // (key, staging memory)
            for (size_t i = 0; i < nf; i++)
                if (where_[pending_[i]].first < 0) try_fill(pending_[i], jobs);
            if (!jobs.empty()) {
                // The repack (RAM-bound, like the CPU experts) runs on its own threads during the pass, whose
                // trunk thread mostly waits for the GPU; moe() starts the upload once it is done. Until the
                // upload has landed the CPU computes these experts.
                for (auto& j : jobs) fill_keys_.push_back(j.first);
                fill_repacked_.store(false, std::memory_order_relaxed);
                fill_job_ = std::async(std::launch::async, [this, jobs = std::move(jobs)] {
                    std::thread half([&] {
                        for (size_t j = 1; j < jobs.size(); j += 2) write_expert(jobs[j].first, jobs[j].second);
                    });
                    for (size_t j = 0; j < jobs.size(); j += 2) write_expert(jobs[j].first, jobs[j].second);
                    half.join();
                    fill_repacked_.store(true, std::memory_order_release);
                });
                filling_ = true;
            }
            t_fill_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - tf0).count();
            pending_.clear();
        }
        if (use_pred_ && !pass_used_.empty()) {
            pred_job_ = std::async(std::launch::async, [this, used = std::move(pass_used_)] { pred_.step(used); });
            pass_used_.clear();
        }
        up_.flush();
        if (stream) {  // the copy engine is the stream's for this pass
            if (filling_) fills_landed();
            // Short follow-up batches can outrun the copy engine. Prefetch recurrently used
            // experts and copy any other selected expert into the unused tail after routing.
            stream_begin(tune_5090_prompt_ && !xarena_.empty() && pos_ > 0 && n <= 6144);
        }
        tick_++;
        if (ema_ > 0) { const float k = 1.f - 1.f / ema_; for (float& h : heat_) h *= k; }
        if (xscratch_ && !stream) {  // the slots this pass may refill: the coldest of each class
            victims_.resize(slots_.size());
            vnext_.assign(slots_.size(), 0);
            const size_t want = (size_t)direct_limit(n) * (L_.size() + 1);
            for (size_t k = 0; k < slots_.size(); k++) {
                std::vector<int>& v = victims_[k];
                v.resize(slots_[k].size());
                std::iota(v.begin(), v.end(), 0);
                const size_t nv = std::min(want, v.size());
                auto cold = [&](int i) { return slots_[k][i].key < 0 ? -1.f : heat(slots_[k][i].key); };
                std::partial_sort(v.begin(), v.begin() + nv, v.end(), [&](int a, int b) { return cold(a) < cold(b); });
                v.resize(nv);
            }
        } else {
            victims_.clear();
        }
        gpu_.begin();
        const auto layer_start = timed ? Clock::now() : Clock::time_point{};
        if (timed) moe_end_ = layer_start;
        if (broadcast) {
            PcHc pc{hx_->addr, 0, x_.addr(), (uint32_t)H, (uint32_t)c_.hc, 0};
            gpu_.dispatch("q4_hc_broadcast", pc, groups(H / 4, 256), n);
        } else {
            gpu_.copy(hx_, 0, x_.b, x_.off, (VkDeviceSize)n * HC * 4);
        }
        if (ple_hist_ && !ple_async && !ple_hit)
            gpu_.copy(hemb_, 0, emb_.b, emb_.off, (VkDeviceSize)n * H * 4);
        gpu_.barrier();
        std::vector<QsaUpdate> deferred;
        for (int l = 0; l < c_.n_layers; l++) {
            const GLayer& g = L_[l];
            if (w_.layers[l].ple) {
                if (ple_async || ple_hit) {
                    auto tw0 = std::chrono::steady_clock::now();
                    ple_reader_.wait_async();
                    t_emb_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - tw0).count();
                    gpu_.copy(hemb_, 0, emb_.b, emb_.off, (VkDeviceSize)n * H * 4);
                    gpu_.barrier();
                }
                ple(l, n);
            } else if (next_ple_n > 0 && l == ple_layer_ + 1) {
                // Layer ple_layer_'s moe() already ran submit_wait(), so hemb_ has finished copying to VRAM.
                ple_prefetched_pos_ = pos_ + n;
                ple_prefetched_n_ = next_ple_n;
                ple_reader_.start_async(toks_.data(), pos_ + n, next_ple_n, (float*)hemb_->map);
            }
            hc_mix(g.hc_attn, x_.addr(), n);
            if (w_.layers[l].full_attn) attention(l, n, pos_, deferred);
            else deltanet(l, n, spec && n > 1);
            hc_mix(g.hc_ffn, x_.addr(), n, true);
            moe(l, n, x_.addr());
        }
        const auto layer_end = moe_end_;
        const int n_out = spec ? n : 1;
        if (logits || winners) {  // the final mixer is the output norm
            hc_mix(hc_head_, x_.addr() + (uint64_t)(n - n_out) * HC * 4, n_out);
            mat(output_, xn_.addr(), logits_.addr(), n_out, H, 0, 0, "lm_head");
            gpu_.barrier();
            if (winners) select_tokens(n_out, false, c_.vocab);
            else gpu_.copy(logits_.b, logits_.off, hlog_, 0, (VkDeviceSize)c_.vocab * 4 * n_out);
        }
        gpu_.barrier();
        auto tt0 = std::chrono::steady_clock::now();
        gpu_.submit_wait();
        t_tail_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - tt0).count();
        if (stream) stream_end();
        if (winners) for (int i = 0; i < n_out; i++) winners[i] = (int)reinterpret_cast<const TokenResult*>(hlog_->map)[i].token;
        if (logits) std::memcpy(logits, hlog_->map, (size_t)c_.vocab * 4 * n_out);
        auto tu0 = std::chrono::steady_clock::now();
        finish_qsa_updates(deferred, n, pos_);
        t_qupd_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - tu0).count();
        if (timed) {
            auto seconds = [](auto duration) { return std::chrono::duration<double>(duration).count(); };
            const double setup = seconds(layer_start - start), body = seconds(layer_end - layer_start);
            const double host_cpu = t_cpu_ - cpu, record = t_rec_ - rec, wait = t_gpu_ - route_wait;
            const double prepare = t_tab_ - tab + t_sub_ - sub, head = seconds(Clock::now() - layer_end);
            std::fprintf(stderr, "[window] pos %d rows %d embed %.8f setup_other %.8f layer_record %.8f route_wait %.8f "
                         "prepare_submit %.8f cpu_work %.8f layer_other %.8f head_wait %.8f head_state_other %.8f\n",
                         pos_, n, t_emb_ - emb, setup - (t_emb_ - emb), record, wait, prepare, host_cpu - prepare,
                         body - record - wait - host_cpu, t_tail_ - tail, head - (t_tail_ - tail));
        }
        pos_ += n;
    }

    // Runs the draft block on n rows at positions p0.. : row i pairs the token toks[i] with the residual streams
    // of the position before it. from_trunk: those are the pending row (hlast_) followed by rows 0..n-2 of the
    // last trunk pass (x_); otherwise (a further draft step, n == 1) the block's own previous output. commit:
    // row n-1 of the trunk pass becomes the new pending row. A nonzero width requests draft logits.
    // x_off: the rows are a part of a longer trunk pass, starting at its row x_off.
    void mtp_run(const int* toks, int n, int p0, bool from_trunk, int width = 0, int x_off = 0) {
        const bool commit = width == 0;
        if (filling_ && (!commit || !arena_fill_ || gpu_.async_done())) fills_landed();
        ensure_kv(std::min(max_ctx_, p0 + n + 1));
        const int H = c_.hidden, HC = c_.hc_dim(), l = c_.n_layers;
        const GLayer& g = L_[l];
        const bool reuse_hx = commit && from_trunk && trunk_broadcast_ && (VkDeviceSize)(x_off + n) * H * 4 <= hx_->size;
        if (!reuse_hx) {
            float* he = (float*)hme_->map;
            cpu_.parallel_for(n, [&](int64_t b, int64_t e) {
                for (int64_t t = b; t < e; t++) gq::dequant_row(w_.embed.type, w_.embed.row(toks[t]), H, he + (size_t)t * H);
            }, 16);
        }
        gpu_.begin();
        if (reuse_hx) gpu_.copy(hx_, (VkDeviceSize)x_off * H * 4, memb_.b, memb_.off, (VkDeviceSize)n * H * 4);
        else gpu_.copy(hme_, 0, memb_.b, memb_.off, (VkDeviceSize)n * H * 4);
        if (from_trunk && x_off > 0) {
            gpu_.copy(x_.b, x_.off + (VkDeviceSize)(x_off - 1) * HC * 4, mh_.b, mh_.off, (VkDeviceSize)n * HC * 4);
        } else if (from_trunk) {
            gpu_.copy(hlast_, 0, mh_.b, mh_.off, (VkDeviceSize)HC * 4);
            if (n > 1) gpu_.copy(x_.b, x_.off, mh_.b, mh_.off + (VkDeviceSize)HC * 4, (VkDeviceSize)(n - 1) * HC * 4);
        } else {
            gpu_.copy(mx_.b, mx_.off, mh_.b, mh_.off, (VkDeviceSize)HC * 4);
        }
        gpu_.barrier();
        if (commit) gpu_.copy(x_.b, x_.off + (VkDeviceSize)(x_off + n - 1) * HC * 4, hlast_, 0, (VkDeviceSize)HC * 4);
        // stream s of the block input = eh_proj(norm(embedding) | norm(stream s of the residual))
        PcNorm pe{memb_.addr(), 0, mtp_enorm_.addr(), men_.addr(), (uint32_t)H, c_.rms_eps};
        gpu_.dispatch("add_rmsnorm", pe, n);
        PcHc ph{mh_.addr(), mtp_hnorm_.addr(), xnorm_.addr(), (uint32_t)H, (uint32_t)c_.hc, c_.rms_eps};
        gpu_.dispatch("q4_hc_norm", ph, n, c_.hc);
        gpu_.barrier();
        PcHc pcat{men_.addr(), xnorm_.addr(), mcat_.addr(), (uint32_t)H, (uint32_t)c_.hc, c_.rms_eps};
        gpu_.dispatch("q4_hc_cat", pcat, groups(2 * H, 256), n * c_.hc);
        gpu_.barrier();
        qx_valid_ = false;
        mat(mtp_eh_, mcat_.addr(), mx_.addr(), n * c_.hc, 2 * H, 0, 0, "mtp_eh");
        gpu_.barrier();
        std::vector<QsaUpdate> deferred;
        hc_mix(g.hc_attn, mx_.addr(), n);
        // Future proposals start from hlast_ and the draft KV cache. The FFN
        // output is only consumed when proposing a token in this call.
        attention(l, n, p0, deferred, commit);
        if (!commit) {
            hc_mix(g.hc_ffn, mx_.addr(), n, true);
            moe(l, n, mx_.addr());
            hc_mix(mtp_head_, mx_.addr() + (uint64_t)(n - 1) * HC * 4, 1);
            GM proposal_head = output_;
            proposal_head.rows = width;
            mat(proposal_head, xn_.addr(), logits_.addr(), 1, H, 0, 0, "mtp_head");
            gpu_.barrier();
            if (gpu_select_) select_tokens(1, true, width);
            else gpu_.copy(logits_.b, logits_.off, hlog_, 0, (VkDeviceSize)width * 4);
        }
        gpu_.barrier();
        gpu_.submit_wait();
        finish_qsa_updates(deferred, n, p0);
    }
};

}  // namespace

std::unique_ptr<Backend> make_qwen4_vulkan_backend(const Q4Config& cfg, const Q4Weights& w, int max_ctx, const VulkanOptions& opt) {
    return std::make_unique<Qwen4Vulkan>(cfg, w, max_ctx, opt);
}
