// DeepSeek-V4.1-Flash ("deepseek41" GGUF architecture): config, weight views, parallel NVMe Engram
// reader, and 3-tier (VRAM + RAM + NVMe SSD) MXFP4 expert store.
//
// Architecture highlights (ref: deepseek-ai/DeepSeek-V4.1-Flash inference/model.py & engram.py):
//  - mHC (Manifold-Constrained Hyper-Connections): `hc` (=4) parallel residual streams mixed via
//    20-iteration Sinkhorn-Knopp doubly-stochastic matrices; each sublayer's pre-mix lags one step.
//  - Multi-layer Engram: hashed n-gram embeddings injected before layers [1, 14] from a 209 GB Q8_0
//    table streamed from NVMe SSD via parallel FILE_FLAG_RANDOM_ACCESS handles + RAM hot-row cache.
//  - CSA2 (Compressed Sparse Attention 2): shared MQA latent (head_dim=512, kv_heads=1) combining a
//    sliding window (128) with compressed KV (2:1 in layers 2..19, 1:1 in layers 20..39) filtered by
//    a two-level Lightning Indexer (candidate blocks at layer 20 -> top-512), learnable attn_sinks,
//    inverse RoPE on attention output, and block-diagonal grouped wo_a + wo_b.
//  - MoE: 384 MXFP4 routed experts (top-6 via sqrt(softplus) + noaux_tc bias, scale 1.5) + 1 Q8_0
//    shared expert, with SwiGLU activation clamp (10.0).
#pragma once
#include <cstdint>
#include <deque>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "backend.h"
#include "gguf.h"
#include "quant.h"

class ThreadPool;

struct Ds41Config {
    int hidden = 0, n_layers = 0, vocab = 0;
    float rms_eps = 1e-20f;
    int max_ctx_model = 1048576;

    // Attention + CSA2
    int n_heads = 0, n_kv_heads = 1, head_dim = 0, rope_dim = 0;
    int q_lora_rank = 0, o_groups = 0, o_lora_rank = 0;
    int window_size = 128;
    float rope_theta = 10000.0f;
    float compress_rope_theta = 160000.0f;
    float rope_factor = 16.0f;
    int rope_orig_ctx = 65536;
    float yarn_beta_fast = 32.0f;
    float yarn_beta_slow = 1.0f;

    std::vector<int> compress_ratios;  // [n_layers]: 0 (window only), 1, or 2
    std::vector<int> kv_src;           // [n_layers]: -1 or latest kv source layer <= l
    std::vector<int> topk_src;         // [n_layers]: -1 or latest index source layer <= l

    // Indexer + two-level candidate block selection
    int idx_heads = 0, idx_dim = 0, idx_topk = 0;
    int cand_src = -1, cand_topk_blocks = 0, cand_block_size = 0;

    // Manifold-Constrained Hyper-Connections (mHC)
    int hc = 4, hc_sinkhorn_iters = 20;
    float hc_eps = 1e-6f;

    // MoE
    int n_experts = 0, n_shared_experts = 1, top_k = 0, moe_inter = 0;
    int expert_gating_func = 4;  // 1=softmax, 2=sigmoid, 4=sqrt(softplus)
    bool norm_topk_prob = true;
    float route_scale = 1.5f;
    std::vector<float> swiglu_clamp_exp;    // [n_layers]
    std::vector<float> swiglu_clamp_shexp;  // [n_layers]

    // Engram (multi-layer PLE)
    std::vector<int> engram_layers;
    std::vector<int> engram_idx_of;  // [n_layers]: -1 if none, else 0..engram_layers.size()-1
    int ple_ngram = 0, ple_per_gram = 0, ple_dim = 0, engram_pad_id = 2;
    std::vector<uint64_t> ple_mult;     // [n_engram * ple_ngram]
    std::vector<uint64_t> ple_offsets;  // [n_engram * ple_heads()]
    std::vector<uint64_t> ple_sizes;    // [n_engram * ple_heads()]
    std::vector<int32_t> engram_token_map;

    std::vector<int> eos_ids;

    int hc_dim() const { return hc * hidden; }
    int hc_mix_dim() const { return (2 + hc) * hc; }
    int ple_heads() const { return ple_ngram >= 2 ? (ple_ngram - 1) * ple_per_gram : 0; }
    int engram_in_dim() const { return ple_heads() * ple_dim; }
    int o_group_in() const { return (n_heads * head_dim) / o_groups; }

    static Ds41Config load(const Gguf& g);
};

struct Ds41FileSlice {
    std::string path;
    uint64_t offset = 0;
    size_t expert_bytes = 0;
};

struct Ds41Layer {
    // mHC
    gq::GMat hc_attn_fn, hc_ffn_fn;  // [hc_mix_dim, hc_dim], F32
    std::vector<float> hc_attn_base, hc_attn_scale;
    std::vector<float> hc_ffn_base, hc_ffn_scale;

    // Engram (only when cfg.engram_idx_of[l] >= 0)
    gq::GMat engram_kv;              // [(hc + 1) * hidden, engram_in_dim]
    std::vector<float> engram_gate;  // [hc * hidden], row s = stream s

    // Attention
    std::vector<float> attn_norm, attn_q_a_norm, attn_kv_norm, attn_sinks;
    gq::GMat wq_a, wq_b, wkv, wo_a, wo_b;

    // Compressor + Indexer K (only when cfg.kv_src[l] == l)
    gq::GMat comp_wkv, comp_wgate;  // comp_wgate present only when compress_ratios[l] > 1
    std::vector<float> comp_norm;
    gq::GMat idx_k;
    std::vector<float> idx_k_norm;

    // Indexer Q + Proj (only when cfg.topk_src[l] == l)
    gq::GMat idx_q_b, idx_proj;

    // MoE
    std::vector<float> ffn_norm, exp_bias;
    gq::GMat router;
    gq::GMat sh_gate, sh_up, sh_down;
    // Routed experts: .data may be nullptr when the expert shards are file-backed (non-mmapped).
    gq::GMat ex_gate, ex_up, ex_down;
    Ds41FileSlice ex_gate_file, ex_up_file, ex_down_file;
};

struct Ds41Weights {
    gq::GMat embed, output;
    std::vector<float> output_norm;

    // Engram table (209 GB Q8_0 in UD-Q4_K_XL): data may be nullptr when file-backed.
    GType engram_type = GType::Unknown;
    size_t engram_row_bytes = 0;
    int64_t engram_rows = 0;
    const uint8_t* engram_data = nullptr;
    std::string engram_file_path;
    uint64_t engram_file_offset = 0;

    std::vector<Ds41Layer> layers;
    std::deque<std::vector<float>> owned;

    void load(const Gguf& g, const Ds41Config& cfg);
};

// Parallel random-access NVMe reader + hot-row RAM cache for DeepSeek-V4.1's multi-layer Engram table.
class Ds41EngramReader {
public:
    Ds41EngramReader();
    ~Ds41EngramReader();
    Ds41EngramReader(const Ds41EngramReader&) = delete;
    Ds41EngramReader& operator=(const Ds41EngramReader&) = delete;

    void init(const Ds41Config& c, const Ds41Weights& w, size_t cache_mb = 512, int threads = 16,
              bool force_file_io = false);
    void embed_batch(int module_idx, ThreadPool& pool, const int* toks, int pos0, int n, float* out_base);
    void start_async(int module_idx, const int* toks, int pos0, int n, float* out_base);
    void wait_async();
    bool direct() const { return direct_ok_; }

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    const Ds41Config* cfg_ = nullptr;
    const Ds41Weights* w_ = nullptr;
    bool direct_ok_ = false;
};

// Contiguous packed expert layout for Tier-2 RAM and Tier-1 VRAM buffers:
//   [0 .. gate_bytes)         = gate matrix
//   [up_off .. up_off+up)     = up matrix   (16-byte aligned)
//   [down_off .. down_off+dn) = down matrix (16-byte aligned)
struct Ds41ExpertLayout {
    size_t gate_bytes = 0, up_bytes = 0, down_bytes = 0;
    size_t up_off = 0, down_off = 0, total_bytes = 0;
    static Ds41ExpertLayout from(const Ds41Config& c, const Ds41Weights& w);
};

// Parallel NVMe SSD reader for file-backed routed MoE experts (Shards 2-7 in UD-Q4_K_XL).
// Reads experts directly into caller-provided Tier-2 RAM buffers (or Mem::HostRead Vulkan buffers)
// with zero intermediate copies. Also provides a standalone RAM LRU cache for CPU inference.
class Ds41ExpertStore {
public:
    Ds41ExpertStore();
    ~Ds41ExpertStore();
    Ds41ExpertStore(const Ds41ExpertStore&) = delete;
    Ds41ExpertStore& operator=(const Ds41ExpertStore&) = delete;

    void init(const Ds41Config& c, const Ds41Weights& w, int io_threads = 16, bool force_file_io = false);
    const Ds41ExpertLayout& layout() const { return layout_; }
    bool file_backed() const { return file_backed_; }

    // Reads one expert (gate, up, down) into `dst` (must be >= layout().total_bytes).
    void read_expert(int layer, int expert, uint8_t* dst) const;
    // Reads multiple experts in parallel across the NVMe handle pool.
    void read_experts_batch(const std::vector<std::pair<int, int>>& reqs,
                            const std::vector<uint8_t*>& dsts) const;
    // Asynchronous version: kicks off read_experts_batch on a persistent coordinator thread so CPU/GPU
    // work on resident Tier-1/Tier-2 experts overlaps Tier-3 NVMe I/O; wait_read_experts_batch() joins.
    void start_read_experts_batch(std::vector<std::pair<int, int>> reqs,
                                  std::vector<uint8_t*> dsts) const;
    void wait_read_experts_batch() const;

    // Returns direct GMat views into a packed expert buffer returned by read_expert().
    void views_from_buf(int layer, const uint8_t* buf, gq::GMat& gate, gq::GMat& up, gq::GMat& down) const;

    // Stats counters (atomic inside Impl) for diagnostics.
    uint64_t ssd_reads() const;
    uint64_t ssd_bytes() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    const Ds41Config* cfg_ = nullptr;
    const Ds41Weights* w_ = nullptr;
    Ds41ExpertLayout layout_;
    bool file_backed_ = false;
};

struct Ds41Options {
    VulkanOptions vk;
    size_t ram_cache_mb = 0;     // Tier-2 RAM expert cache budget (0 = auto from available physical RAM)
    size_t engram_cache_mb = 0;  // Engram hot-row RAM cache (0 = auto: 512 MB)
    bool ram_cache_set = false;  // ram_cache_mb was explicitly specified (even 0)
    bool force_file_io = false;  // force file-backed SSD reads even if shards were mmapped (for 3-tier tests)
};

struct Ds41RamInfo {
    uint64_t total_phys = 0;    // Total usable physical RAM reported by the OS
    uint64_t avail_phys = 0;    // Currently available physical RAM
    uint64_t total_commit = 0;  // System virtual commit limit (Windows)
    uint64_t avail_commit = 0;  // Available virtual commit charge (Windows)
};

struct Ds41RamBudget {
    uint64_t budget_bytes = 0;    // Safe Tier-2 expert cache budget
    uint64_t sys_cap_bytes = 0;   // Effective total system RAM cap (<= 90% of total_phys)
    uint64_t min_free_bytes = 0;  // Minimum free physical RAM to maintain (>= 10% of total_phys)
    uint64_t total_phys = 0;      // Total usable physical RAM
};

// Queries current usable / available physical RAM and commit limits.
Ds41RamInfo ds41_query_ram();
size_t ds41_total_ram_mb();
size_t ds41_available_ram_mb();
// Computes Tier-2 RAM cache budget capped at <= 90% of maximum usable physical RAM
// (respecting QW_RAM_CAP_MB, QW_RAM_LIMIT_MB, and optional --ram-cache).
Ds41RamBudget ds41_compute_ram_budget(size_t ram_cache_mb, bool ram_cache_set);

std::unique_ptr<Backend> make_ds41_cpu_backend(const Ds41Config& cfg, const Ds41Weights& w, int max_ctx,
                                               int threads, const Ds41Options& opt = {});
std::unique_ptr<Backend> make_ds41_vulkan_backend(const Ds41Config& cfg, const Ds41Weights& w, int max_ctx,
                                                  const Ds41Options& opt = {});
