#include "ds41.h"
#include "threadpool.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <unordered_map>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <unistd.h>
#endif

Ds41RamInfo ds41_query_ram() {
    Ds41RamInfo info;
#ifdef _WIN32
    MEMORYSTATUSEX st{};
    st.dwLength = sizeof(st);
    if (GlobalMemoryStatusEx(&st)) {
        info.total_phys = st.ullTotalPhys;
        info.avail_phys = st.ullAvailPhys;
        info.total_commit = st.ullTotalPageFile;
        info.avail_commit = st.ullAvailPageFile;
    }
#else
    const long p_tot = sysconf(_SC_PHYS_PAGES);
    const long p_av = sysconf(_SC_AVPHYS_PAGES);
    const long psz = sysconf(_SC_PAGESIZE);
    if (psz > 0) {
        if (p_tot > 0) info.total_phys = (uint64_t)p_tot * (uint64_t)psz;
        if (p_av > 0) info.avail_phys = (uint64_t)p_av * (uint64_t)psz;
    }
#endif
    return info;
}

size_t ds41_total_ram_mb() { return (size_t)(ds41_query_ram().total_phys >> 20); }
size_t ds41_available_ram_mb() { return (size_t)(ds41_query_ram().avail_phys >> 20); }

Ds41RamBudget ds41_compute_ram_budget(size_t ram_cache_mb, bool ram_cache_set) {
    Ds41RamBudget out;
    const Ds41RamInfo info = ds41_query_ram();
    out.total_phys = info.total_phys;

    // Hard upper ceiling: never allow total system RAM usage to exceed 90% of maximum usable physical RAM.
    const uint64_t max_sys_cap = (info.total_phys / 10) * 9;
    uint64_t sys_cap = max_sys_cap;
    if (const char* cap_env = std::getenv("QW_RAM_CAP_MB"); cap_env && cap_env[0]) {
        const long long mb = std::atoll(cap_env);
        if (mb > 0) {
            const uint64_t req = (uint64_t)mb << 20;
            sys_cap = (max_sys_cap > 0) ? std::min(req, max_sys_cap) : req;
        }
    }
    out.sys_cap_bytes = sys_cap;
    out.min_free_bytes = (info.total_phys > sys_cap) ? (info.total_phys - sys_cap) : (info.total_phys / 10);

    // Reserve a small runtime pad for post-init overflow/scratch buffers and minor OS fluctuations
    // so live physical RAM usage stays strictly at or below the 90% cap.
    const uint64_t runtime_pad = info.total_phys > 0
        ? std::min<uint64_t>(2ull << 30, std::max<uint64_t>(256ull << 20, info.total_phys / 32))
        : (1ull << 30);
    const uint64_t phys_keep = out.min_free_bytes + runtime_pad;
    uint64_t safe_budget = info.avail_phys > phys_keep ? (info.avail_phys - phys_keep) : 0;

    // Also respect Windows commit headroom so VirtualAlloc(MEM_COMMIT) never exhausts the pagefile commit limit.
    if (info.avail_commit > 0) {
        const uint64_t commit_keep = std::min<uint64_t>(out.min_free_bytes, info.total_commit / 10) + runtime_pad;
        const uint64_t commit_budget = info.avail_commit > commit_keep ? (info.avail_commit - commit_keep) : 0;
        safe_budget = std::min(safe_budget, commit_budget);
    }

    if (const char* lim_env = std::getenv("QW_RAM_LIMIT_MB"); lim_env && lim_env[0]) {
        const long long mb = std::atoll(lim_env);
        if (mb >= 0) safe_budget = std::min(safe_budget, (uint64_t)mb << 20);
    }

    if (ram_cache_set) {
        const uint64_t req = (uint64_t)ram_cache_mb << 20;
        out.budget_bytes = (info.total_phys > 0) ? std::min(req, safe_budget) : req;
    } else {
        out.budget_bytes = safe_budget;
    }
    return out;
}

Ds41Config Ds41Config::load(const Gguf& g) {
    const std::string arch = g.kv_str("general.architecture");
    if (arch != "deepseek41") throw std::runtime_error("ds41: expected architecture deepseek41, got " + arch);
    const std::string p = arch + ".";
    auto u = [&](const std::string& k) { return (int)g.kv_u64(p + k); };

    Ds41Config c;
    c.hidden = u("embedding_length");
    c.n_layers = u("block_count");
    c.vocab = (int)g.kv("tokenizer.ggml.tokens").strs.size();
    c.max_ctx_model = (int)g.kv_num(p + "context_length", 1048576);
    c.rms_eps = (float)g.kv_num(p + "attention.layer_norm_rms_epsilon", 1e-20);

    c.n_heads = u("attention.head_count");
    c.n_kv_heads = (int)g.kv_num(p + "attention.head_count_kv", 1);
    c.head_dim = u("attention.key_length");
    c.rope_dim = u("rope.dimension_count");
    c.q_lora_rank = u("attention.q_lora_rank");
    c.o_groups = u("attention.output_group_count");
    c.o_lora_rank = u("attention.output_lora_rank");
    c.window_size = u("attention.sliding_window");

    c.rope_theta = (float)g.kv_num(p + "rope.freq_base", 10000.0);
    c.compress_rope_theta = (float)g.kv_num(p + "attention.compress_rope_freq_base", 160000.0);
    c.rope_factor = (float)g.kv_num(p + "rope.scaling.factor", 1.0);
    c.rope_orig_ctx = (int)g.kv_num(p + "rope.scaling.original_context_length", 0);
    c.yarn_beta_fast = (float)g.kv_num(p + "rope.scaling.yarn_beta_fast", 32.0);
    c.yarn_beta_slow = (float)g.kv_num(p + "rope.scaling.yarn_beta_slow", 1.0);

    c.idx_heads = u("attention.indexer.head_count");
    c.idx_dim = u("attention.indexer.key_length");
    c.idx_topk = u("attention.indexer.top_k");

    c.hc = (int)g.kv_num(p + "hyper_connection.count", 4);
    c.hc_sinkhorn_iters = (int)g.kv_num(p + "hyper_connection.sinkhorn_iterations", 20);
    c.hc_eps = (float)g.kv_num(p + "hyper_connection.epsilon", 1e-6);

    c.n_experts = u("expert_count");
    c.n_shared_experts = (int)g.kv_num(p + "expert_shared_count", 1);
    c.top_k = u("expert_used_count");
    c.moe_inter = u("expert_feed_forward_length");
    c.expert_gating_func = (int)g.kv_num(p + "expert_gating_func", 4);
    c.norm_topk_prob = g.kv_num(p + "expert_weights_norm", 1) != 0;
    c.route_scale = (float)g.kv_num(p + "expert_weights_scale", 1.5);

    if (c.n_layers <= 0 || c.n_layers > 256 || c.n_kv_heads != 1 || c.hc < 1 || c.hc > 8 ||
        c.rope_dim > c.head_dim || c.rope_dim > c.idx_dim || c.rope_dim % 2 != 0 ||
        (c.n_heads * c.head_dim) % c.o_groups != 0 || c.n_shared_experts != 1)
        throw std::runtime_error("ds41: unsupported model dimensions");

    // Compress ratios (array may include extra entries for DSpark/MTP layers beyond n_layers)
    c.compress_ratios.assign(c.n_layers, 0);
    if (const GValue* cr = g.find_kv(p + "attention.compress_ratios")) {
        if (cr->kind == GValue::NumArr) {
            for (int l = 0; l < c.n_layers && l < (int)cr->ints.size(); l++)
                c.compress_ratios[l] = (int)cr->ints[l];
        } else {
            c.compress_ratios.assign(c.n_layers, (int)cr->u64);
        }
    }

    // KV and Indexer source layers
    std::vector<int> kv_sources, idx_sources;
    if (const GValue* v = g.find_kv(p + "attention.kv_source_layers"))
        for (uint64_t x : v->ints) kv_sources.push_back((int)x);
    if (const GValue* v = g.find_kv(p + "attention.indexer.source_layers"))
        for (uint64_t x : v->ints) idx_sources.push_back((int)x);

    c.kv_src.assign(c.n_layers, -1);
    c.topk_src.assign(c.n_layers, -1);
    int last_kv = -1, last_idx = -1;
    for (int l = 0; l < c.n_layers; l++) {
        const int r = c.compress_ratios[l];
        const bool is_kv = std::find(kv_sources.begin(), kv_sources.end(), l) != kv_sources.end();
        const bool is_idx = std::find(idx_sources.begin(), idx_sources.end(), l) != idx_sources.end();
        if ((is_kv || is_idx) && r == 0)
            throw std::runtime_error("ds41: source layer has compress_ratio == 0");
        if (is_kv) last_kv = l;
        if (is_idx) last_idx = l;
        if (r == 0) continue;
        if (r < 0 || r > 2 || last_kv < 0 || last_idx < last_kv ||
            c.compress_ratios[last_kv] != r || c.compress_ratios[last_idx] != r)
            throw std::runtime_error("ds41: invalid compress_ratio / kv_source / index_source mapping");
        c.kv_src[l] = last_kv;
        c.topk_src[l] = last_idx;
    }

    // Candidate block pre-filtering (optional)
    if (const GValue* cs = g.find_kv(p + "attention.indexer.candidate_source_layer")) {
        c.cand_src = (int)(int64_t)cs->u64;
        if (c.cand_src >= 0) {
            c.cand_topk_blocks = u("attention.indexer.candidate_top_k_blocks");
            c.cand_block_size = u("attention.indexer.candidate_block_size");
            if (c.cand_src >= c.n_layers || c.topk_src[c.cand_src] != c.cand_src ||
                c.cand_block_size <= 0 || c.cand_topk_blocks <= 0)
                throw std::runtime_error("ds41: invalid candidate_source_layer configuration");
        }
    }

    // SwiGLU clamps
    c.swiglu_clamp_exp.assign(c.n_layers, 0.0f);
    c.swiglu_clamp_shexp.assign(c.n_layers, 0.0f);
    auto load_clamps = [&](const std::string& key, std::vector<float>& dst) {
        if (const GValue* v = g.find_kv(p + key)) {
            if (v->kind == GValue::NumArr) {
                for (int l = 0; l < c.n_layers && l < (int)v->nums.size(); l++) dst[l] = (float)v->nums[l];
            } else {
                dst.assign(c.n_layers, (float)v->num);
            }
        }
    };
    load_clamps("swiglu_clamp_exp", c.swiglu_clamp_exp);
    load_clamps("swiglu_clamp_shexp", c.swiglu_clamp_shexp);

    // Multi-layer Engram (PLE)
    c.engram_idx_of.assign(c.n_layers, -1);
    if (const GValue* pl = g.find_kv(p + "ple.layers"); pl && !pl->ints.empty()) {
        c.ple_ngram = u("ple.ngram_size");
        c.ple_per_gram = u("ple.heads_per_ngram");
        c.ple_dim = u("embedding_length_per_layer_input");
        c.engram_pad_id = (int)g.kv_num(p + "engram.pad_token_id", 2);
        c.ple_mult = g.kv(p + "ple.layer_multipliers").ints;
        c.ple_offsets = g.kv(p + "ple.head_offsets").ints;
        c.ple_sizes = g.kv(p + "ple.head_vocab_sizes").ints;
        const auto& tm = g.kv(p + "engram.token_map").ints;
        c.engram_token_map.resize(tm.size());
        for (size_t i = 0; i < tm.size(); i++) c.engram_token_map[i] = (int32_t)(int64_t)tm[i];

        const size_t n_e = pl->ints.size();
        const size_t n_cols = (size_t)c.ple_heads();
        if (n_cols == 0 || c.ple_dim <= 0 ||
            c.ple_mult.size() != n_e * (size_t)c.ple_ngram ||
            c.ple_offsets.size() != n_e * n_cols ||
            c.ple_sizes.size() != n_e * n_cols ||
            c.engram_pad_id < 0 || (size_t)c.engram_pad_id >= c.engram_token_map.size())
            throw std::runtime_error("ds41: inconsistent engram metadata");

        for (size_t e = 0; e < n_e; e++) {
            const int l = (int)pl->ints[e];
            if (l < 0 || l >= c.n_layers || (e > 0 && l <= c.engram_layers.back()))
                throw std::runtime_error("ds41: invalid engram layer index");
            c.engram_layers.push_back(l);
            c.engram_idx_of[l] = (int)e;
        }
        for (size_t k = 0; k < n_e * n_cols; k++)
            if (c.ple_sizes[k] < 2) throw std::runtime_error("ds41: bad engram head vocab size");
    }

    c.eos_ids.push_back((int)g.kv_u64("tokenizer.ggml.eos_token_id"));
    return c;
}

namespace {

gq::GMat load_wo_a(const Gguf& g, const std::string& name, int o_groups, int o_lora_rank, int group_in) {
    const GTensor& t = g.get(name);
    if (t.dims.size() == 2)
        return gq::make_mat(t, name, o_groups * o_lora_rank, group_in, 1);
    if (t.dims.size() == 3 && t.dims[0] == group_in && t.dims[1] == o_lora_rank && t.dims[2] == o_groups) {
        gq::GMat m = gq::make_mat(t, name, o_lora_rank, group_in, o_groups);
        m.rows = o_groups * o_lora_rank;
        return m;
    }
    throw std::runtime_error("ds41: shape mismatch for " + name);
}

Ds41FileSlice file_slice_of(const GTensor& t, const gq::GMat& m) {
    Ds41FileSlice fs;
    fs.path = t.file_path;
    fs.offset = t.file_offset;
    fs.expert_bytes = m.nbytes();
    return fs;
}

}  // namespace

void Ds41Weights::load(const Gguf& g, const Ds41Config& c) {
    const int H = c.hidden;
    auto mat = [&](const std::string& n, int rows, int cols, int count = 1) {
        return gq::make_mat(g.get(n), n, rows, cols, count);
    };
    auto vec = [&](const std::string& n, size_t len) { return gq::to_floats(g.get(n), n, len); };

    embed = mat("token_embd.weight", c.vocab, H);
    output_norm = vec("output_norm.weight", H);
    output = g.find("output.weight") ? mat("output.weight", c.vocab, H) : embed;

    if (!c.engram_layers.empty()) {
        const GTensor& pt = g.get("per_layer_token_embd.weight");
        if (pt.dims.size() != 2 || pt.dims[0] != c.ple_dim)
            throw std::runtime_error("ds41: bad per_layer_token_embd.weight shape");
        const int blk = gtype_block(pt.type);
        if (blk == 0) throw std::runtime_error("ds41: unsupported per_layer_token_embd.weight type");
        engram_type = pt.type;
        engram_row_bytes = (size_t)(c.ple_dim / blk) * gtype_block_bytes(pt.type);
        engram_rows = pt.dims[1];
        engram_data = pt.data;
        engram_file_path = pt.file_path;
        engram_file_offset = pt.file_offset;
    }

    layers.resize((size_t)c.n_layers);
    for (int l = 0; l < c.n_layers; l++) {
        Ds41Layer& L = layers[(size_t)l];
        const std::string b = "blk." + std::to_string(l) + ".";

        // mHC
        L.hc_attn_fn = mat(b + "hc_attn_fn.weight", c.hc_mix_dim(), c.hc_dim());
        L.hc_attn_base = vec(b + "hc_attn_base.weight", (size_t)c.hc_mix_dim());
        L.hc_attn_scale = vec(b + "hc_attn_scale.weight", 3);
        L.hc_ffn_fn = mat(b + "hc_ffn_fn.weight", c.hc_mix_dim(), c.hc_dim());
        L.hc_ffn_base = vec(b + "hc_ffn_base.weight", (size_t)c.hc_mix_dim());
        L.hc_ffn_scale = vec(b + "hc_ffn_scale.weight", 3);

        // Engram
        if (c.engram_idx_of[l] >= 0) {
            L.engram_kv = mat(b + "engram_kv.weight", H * (c.hc + 1), c.engram_in_dim());
            L.engram_gate = vec(b + "engram_gate.weight", (size_t)c.hc * H);
        }

        // Attention
        L.attn_norm = vec(b + "attn_norm.weight", H);
        L.attn_sinks = vec(b + "attn_sinks.weight", (size_t)c.n_heads);
        L.wq_a = mat(b + "attn_q_a.weight", c.q_lora_rank, H);
        L.attn_q_a_norm = vec(b + "attn_q_a_norm.weight", (size_t)c.q_lora_rank);
        L.wq_b = mat(b + "attn_q_b.weight", c.n_heads * c.head_dim, c.q_lora_rank);
        L.wkv = mat(b + "attn_kv.weight", c.head_dim, H);
        L.attn_kv_norm = vec(b + "attn_kv_a_norm.weight", (size_t)c.head_dim);
        L.wo_a = load_wo_a(g, b + "attn_output_a.weight", c.o_groups, c.o_lora_rank, c.o_group_in());
        L.wo_b = mat(b + "attn_output_b.weight", H, c.o_groups * c.o_lora_rank);

        if (c.kv_src[l] == l) {
            L.comp_wkv = mat(b + "attn_compressor_kv.weight", c.head_dim, H);
            L.comp_norm = vec(b + "attn_compressor_norm.weight", (size_t)c.head_dim);
            if (c.compress_ratios[l] > 1)
                L.comp_wgate = mat(b + "attn_compressor_gate.weight", c.head_dim, H);
            L.idx_k = mat(b + "indexer.attn_k.weight", c.idx_dim, c.head_dim);
            L.idx_k_norm = vec(b + "indexer.k_norm.weight", (size_t)c.idx_dim);
        }
        if (c.topk_src[l] == l) {
            L.idx_q_b = mat(b + "indexer.attn_q_b.weight", c.idx_heads * c.idx_dim, c.q_lora_rank);
            L.idx_proj = mat(b + "indexer.proj.weight", c.idx_heads, H);
        }

        // MoE
        L.ffn_norm = vec(b + "ffn_norm.weight", H);
        L.router = mat(b + "ffn_gate_inp.weight", c.n_experts, H);
        L.exp_bias = vec(b + "exp_probs_b.bias", (size_t)c.n_experts);
        L.sh_gate = mat(b + "ffn_gate_shexp.weight", c.moe_inter, H);
        L.sh_up = mat(b + "ffn_up_shexp.weight", c.moe_inter, H);
        L.sh_down = mat(b + "ffn_down_shexp.weight", H, c.moe_inter);

        const GTensor& tg = g.get(b + "ffn_gate_exps.weight");
        const GTensor& tu = g.get(b + "ffn_up_exps.weight");
        const GTensor& td = g.get(b + "ffn_down_exps.weight");
        L.ex_gate = gq::make_mat(tg, b + "ffn_gate_exps.weight", c.moe_inter, H, c.n_experts);
        L.ex_up = gq::make_mat(tu, b + "ffn_up_exps.weight", c.moe_inter, H, c.n_experts);
        L.ex_down = gq::make_mat(td, b + "ffn_down_exps.weight", H, c.moe_inter, c.n_experts);
        L.ex_gate_file = file_slice_of(tg, L.ex_gate);
        L.ex_up_file = file_slice_of(tu, L.ex_up);
        L.ex_down_file = file_slice_of(td, L.ex_down);
    }
}

namespace {

inline uint64_t mix_hash64(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdull;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ull;
    return x ^ (x >> 33);
}

inline size_t align256(size_t n) { return (n + 255u) & ~size_t(255u); }

// Computes the `ple_heads()` table row indices for token at position `p` in module `mod`.
inline void engram_hash_pos(const Ds41Config& c, int mod, const int* toks, int p, uint64_t* rows_out) {
    const int ng = c.ple_ngram;
    const int n_head = c.ple_per_gram;
    const int n_cols = c.ple_heads();
    const uint64_t* mult = c.ple_mult.data() + (size_t)mod * ng;
    const uint64_t* primes = c.ple_sizes.data() + (size_t)mod * n_cols;
    const uint64_t* offs = c.ple_offsets.data() + (size_t)mod * n_cols;
    const int32_t pad = c.engram_token_map[(size_t)c.engram_pad_id];
    const int map_n = (int)c.engram_token_map.size();

    auto cid = [&](int t) -> int32_t {
        return (t < 0 || t >= map_n) ? -1 : c.engram_token_map[(size_t)t];
    };

    uint64_t ctoks[16];
    int32_t c0 = cid(toks[p]);
    bool blocked = (c0 < 0);
    ctoks[0] = (uint64_t)(blocked ? pad : c0);
    for (int s = 1; s < ng; s++) {
        const int32_t cs = (p - s < 0) ? -1 : cid(toks[p - s]);
        blocked = blocked || (cs < 0);
        ctoks[s] = (uint64_t)(blocked ? pad : cs);
    }

    uint64_t rolling = ctoks[0] * mult[0];
    for (int o = 1; o < ng; o++) {
        rolling ^= ctoks[o] * mult[o];
        for (int h = 0; h < n_head; h++) {
            const int col = (o - 1) * n_head + h;
            rows_out[col] = (rolling % primes[col]) + offs[col];
        }
    }
}

// Reusable persistent worker pool for parallel NVMe I/O.
struct IoPool {
    std::vector<std::thread> workers;
    std::mutex mu;
    std::condition_variable cv, done_cv;
    std::function<void(int)> fn;
    uint64_t epoch = 0;
    int active = 0;
    int remaining = 0;
    bool stop = false;

    void start(int nw) {
        if (nw <= 1) return;
        workers.reserve((size_t)nw);
        for (int wid = 0; wid < nw; wid++) {
            workers.emplace_back([this, wid] {
                uint64_t seen = 0;
                for (;;) {
                    std::function<void(int)> f;
                    {
                        std::unique_lock<std::mutex> lk(mu);
                        cv.wait(lk, [&] { return stop || epoch != seen; });
                        if (stop) return;
                        seen = epoch;
                        if (wid < active) f = fn;
                    }
                    if (f) {
                        f(wid);
                        std::lock_guard<std::mutex> lk(mu);
                        if (--remaining == 0) done_cv.notify_one();
                    }
                }
            });
        }
    }

    void dispatch(int nt, std::function<void(int)> f) {
        if (nt <= 0) return;
        if (nt == 1 || workers.empty()) {
            f(0);
            return;
        }
        nt = std::min(nt, (int)workers.size());
        {
            std::lock_guard<std::mutex> lk(mu);
            fn = std::move(f);
            active = nt;
            remaining = nt;
            ++epoch;
        }
        cv.notify_all();
        std::unique_lock<std::mutex> lk(mu);
        done_cv.wait(lk, [&] { return remaining == 0; });
        fn = nullptr;
    }

    ~IoPool() {
        if (!workers.empty()) {
            {
                std::lock_guard<std::mutex> lk(mu);
                stop = true;
            }
            cv.notify_all();
            for (auto& th : workers)
                if (th.joinable()) th.join();
        }
    }
};

#ifdef _WIN32
bool win_pread(HANDLE h, uint64_t off, void* dst, size_t nbytes) {
    uint8_t* p = (uint8_t*)dst;
    size_t left = nbytes;
    while (left > 0) {
        const DWORD chunk = (DWORD)std::min<size_t>(left, 16u << 20);
        OVERLAPPED ov{};
        ov.Offset = (DWORD)(off & 0xffffffffull);
        ov.OffsetHigh = (DWORD)(off >> 32);
        DWORD got = 0;
        if (!ReadFile(h, p, chunk, &got, &ov) || got == 0) return false;
        p += got;
        off += got;
        left -= got;
    }
    return true;
}

size_t win_sector_size(const std::filesystem::path& fpath) {
    DWORD bps = 0;
    const std::filesystem::path root = fpath.root_path();
    if (!root.empty() && GetDiskFreeSpaceW(root.c_str(), nullptr, &bps, nullptr, nullptr) && bps >= 512 &&
        (bps & (bps - 1)) == 0) {
        return std::max<size_t>(4096, (size_t)bps);
    }
    return 4096;
}

bool win_use_buffered_io() {
    const char* v = std::getenv("QW_DS41_BUFFERED_IO");
    return v && std::atoi(v) != 0;
}

struct AlignedScratch {
    uint8_t* ptr = nullptr;
    size_t cap = 0;
    uint64_t cached_off = UINT64_MAX;
    size_t cached_len = 0;

    AlignedScratch() = default;
    AlignedScratch(const AlignedScratch&) = delete;
    AlignedScratch& operator=(const AlignedScratch&) = delete;
    AlignedScratch(AlignedScratch&& o) noexcept
        : ptr(o.ptr), cap(o.cap), cached_off(o.cached_off), cached_len(o.cached_len) {
        o.ptr = nullptr;
        o.cap = 0;
        o.cached_off = UINT64_MAX;
        o.cached_len = 0;
    }
    AlignedScratch& operator=(AlignedScratch&& o) noexcept {
        if (this != &o) {
            release();
            ptr = o.ptr;
            cap = o.cap;
            cached_off = o.cached_off;
            cached_len = o.cached_len;
            o.ptr = nullptr;
            o.cap = 0;
            o.cached_off = UINT64_MAX;
            o.cached_len = 0;
        }
        return *this;
    }

    bool ensure(size_t need) {
        if (need <= cap) return true;
        release();
        const size_t sz = (need + 65535u) & ~size_t(65535u);
        ptr = (uint8_t*)VirtualAlloc(nullptr, sz, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
        if (!ptr) return false;
        cap = sz;
        return true;
    }

    void release() {
        if (ptr) {
            VirtualFree(ptr, 0, MEM_RELEASE);
            ptr = nullptr;
        }
        cap = 0;
        cached_off = UINT64_MAX;
        cached_len = 0;
    }

    ~AlignedScratch() { release(); }
};

// Sector-aligned unbuffered ReadFile (bypasses Windows Cache Manager so 507 GB GGUF reads add
// 0 bytes to Windows System Cache Resident Bytes instead of duplicating Tier-2 RAM).
bool win_pread_nobuf(HANDLE h, uint64_t file_size, size_t sector, AlignedScratch& sc,
                     uint64_t off, void* dst, size_t nbytes, bool use_mini_cache = false) {
    if (nbytes == 0) return true;
    if (off + nbytes > file_size) return false;
    if (use_mini_cache && sc.cached_off != UINT64_MAX && off >= sc.cached_off &&
        off + nbytes <= sc.cached_off + sc.cached_len) {
        std::memcpy(dst, sc.ptr + (size_t)(off - sc.cached_off), nbytes);
        return true;
    }
    const uint64_t mask = (uint64_t)sector - 1;
    uint8_t* out = (uint8_t*)dst;
    size_t left = nbytes;
    uint64_t cur = off;
    const size_t max_chunk = 4u << 20;
    while (left > 0) {
        const uint64_t aligned_off = cur & ~mask;
        const size_t lead = (size_t)(cur - aligned_off);
        const size_t take = std::min(left, max_chunk - sector);
        const size_t need_end = lead + take;
        const size_t aligned_len = (need_end + sector - 1) & ~(size_t)mask;
        if (!sc.ensure(aligned_len)) return false;
        size_t have = 0;
        while (have < need_end) {
            OVERLAPPED ov{};
            const uint64_t roff = aligned_off + have;
            ov.Offset = (DWORD)(roff & 0xffffffffull);
            ov.OffsetHigh = (DWORD)(roff >> 32);
            const DWORD want = (DWORD)(aligned_len - have);
            DWORD got = 0;
            if (!ReadFile(h, sc.ptr + have, want, &got, &ov) || got == 0) {
                sc.cached_off = UINT64_MAX;
                sc.cached_len = 0;
                return false;
            }
            have += got;
            if (roff + got >= file_size) break;
        }
        if (have < need_end) {
            sc.cached_off = UINT64_MAX;
            sc.cached_len = 0;
            return false;
        }
        std::memcpy(out, sc.ptr + lead, take);
        if (use_mini_cache && left == take) {
            sc.cached_off = aligned_off;
            sc.cached_len = have;
        } else {
            sc.cached_off = UINT64_MAX;
            sc.cached_len = 0;
        }
        out += take;
        cur += take;
        left -= take;
    }
    return true;
}
#endif

}  // namespace

// ============================================================================
// Ds41EngramReader
// ============================================================================

struct Ds41EngramReader::Impl {
    static constexpr size_t N_BUCKETS = 32;
    size_t cache_size = 0;
    size_t cache_mask = 0;
    size_t row_bytes = 0;
    uint64_t file_offset = 0;
    uint64_t file_size = 0;
    uint64_t max_row = 1;
    std::string file_path;

    std::vector<uint64_t> cache_tag;
    std::vector<uint8_t> cache_data;

    struct Miss { uint64_t row; uint32_t t; uint32_t h; };
    struct Group { uint64_t row; uint32_t bucket; uint32_t first; uint32_t count; };
    std::vector<Miss> misses;
    std::vector<std::vector<std::vector<Miss>>> local_buckets;
    std::vector<std::vector<Miss>> bucket_misses;
    std::vector<std::vector<Group>> bucket_groups;
    std::vector<Group> groups;
    std::vector<uint8_t> unique_raw;

#ifdef _WIN32
    std::vector<HANDLE> handles;
    std::vector<AlignedScratch> worker_scratch;
    size_t sector_size = 4096;
    bool no_buffering = false;
#endif
    IoPool io_pool;
    std::thread async_thread;
    bool async_busy = false;

    void wait() {
        if (async_thread.joinable()) async_thread.join();
        async_busy = false;
    }

    void read_row_raw(int wid, uint64_t row, uint8_t* dst, const Ds41Weights& w) {
        const uint64_t off = file_offset + row * (uint64_t)row_bytes;
        bool ok = false;
#ifdef _WIN32
        if (!handles.empty() && off + row_bytes <= file_size) {
            const size_t wi = (size_t)(wid % (int)handles.size());
            if (no_buffering)
                ok = win_pread_nobuf(handles[wi], file_size, sector_size, worker_scratch[wi],
                                     off, dst, row_bytes, /*use_mini_cache=*/true);
            else
                ok = win_pread(handles[wi], off, dst, row_bytes);
        }
#else
        (void)wid;
        std::ifstream f(std::filesystem::path(file_path), std::ios::binary);
        if (f) {
            f.seekg((std::streamoff)off);
            f.read((char*)dst, (std::streamsize)row_bytes);
            ok = (size_t)f.gcount() == row_bytes;
        }
#endif
        if (!ok) {
            if (w.engram_data)
                std::memcpy(dst, w.engram_data + row * (uint64_t)row_bytes, row_bytes);
            else
                throw std::runtime_error("ds41: failed to read Engram row " + std::to_string(row));
        }
    }

    void run(const Ds41Config& c, const Ds41Weights& w, int mod, const int* toks, int pos0, int n, float* out_base) {
        const int nh = c.ple_heads();
        const int in_dim = c.engram_in_dim();
        const size_t rb = row_bytes;
#ifdef _WIN32
        const int nw = std::max(1, (int)handles.size());
#else
        const int nw = 1;
#endif
        if (n < 256 || nw <= 1) {
            misses.clear();
            misses.reserve((size_t)n * nh);
            uint64_t rows[64];
            for (int t = 0; t < n; t++) {
                float* row_out = out_base + (size_t)t * in_dim;
                engram_hash_pos(c, mod, toks, pos0 + t, rows);
                for (int h = 0; h < nh; h++) {
                    const uint64_t row = rows[h];
                    if (cache_size > 0) {
                        const size_t cslot = (size_t)(mix_hash64(row) & cache_mask);
                        if (cache_tag[cslot] == row + 1) {
                            gq::dequant_row(w.engram_type, cache_data.data() + cslot * rb, c.ple_dim,
                                            row_out + (size_t)h * c.ple_dim);
                            continue;
                        }
                    }
                    misses.push_back({row, (uint32_t)t, (uint32_t)h});
                }
            }
            if (misses.empty()) return;
            std::sort(misses.begin(), misses.end(), [](const Miss& a, const Miss& b) { return a.row < b.row; });
            groups.clear();
            groups.reserve(misses.size());
            for (size_t i = 0; i < misses.size();) {
                const uint64_t row = misses[i].row;
                size_t j = i + 1;
                while (j < misses.size() && misses[j].row == row) j++;
                groups.push_back({row, 0u, (uint32_t)i, (uint32_t)(j - i)});
                i = j;
            }
            const size_t n_groups = groups.size();
            unique_raw.resize(n_groups * rb);
            const size_t grain = n_groups >= 1024 ? 32 : 1;
            std::atomic<size_t> cursor{0};
            const int nt = (int)std::min<size_t>((size_t)nw, n_groups);
            io_pool.dispatch(nt, [&](int wid) {
                for (;;) {
                    const size_t g0 = cursor.fetch_add(grain, std::memory_order_relaxed);
                    if (g0 >= n_groups) break;
                    const size_t g1 = std::min(g0 + grain, n_groups);
                    for (size_t gi = g0; gi < g1; gi++) {
                        const Group& grp = groups[gi];
                        uint8_t* raw = unique_raw.data() + gi * rb;
                        read_row_raw(wid, grp.row, raw, w);
                        for (uint32_t k = 0; k < grp.count; k++) {
                            const Miss& m = misses[grp.first + k];
                            gq::dequant_row(w.engram_type, raw, c.ple_dim,
                                            out_base + (size_t)m.t * in_dim + (size_t)m.h * c.ple_dim);
                        }
                    }
                }
            });
            if (cache_size > 0) {
                for (size_t gi = 0; gi < n_groups; gi++) {
                    const uint64_t row = groups[gi].row;
                    const size_t cslot = (size_t)(mix_hash64(row) & cache_mask);
                    cache_tag[cslot] = row + 1;
                    std::memcpy(cache_data.data() + cslot * rb, unique_raw.data() + gi * rb, rb);
                }
            }
            return;
        }

        // Large prompt path: parallel hash + bucket partition -> parallel sort/dedup -> parallel ReadFile.
        const int p1_workers = std::min(nw, 16);
        const uint64_t bucket_span = std::max<uint64_t>(1, (max_row + N_BUCKETS - 1) / N_BUCKETS);
        if (local_buckets.size() < (size_t)p1_workers) {
            local_buckets.resize((size_t)p1_workers);
            for (auto& wb : local_buckets) wb.resize(N_BUCKETS);
        }
        if (bucket_misses.size() < N_BUCKETS) bucket_misses.resize(N_BUCKETS);
        if (bucket_groups.size() < N_BUCKETS) bucket_groups.resize(N_BUCKETS);

        io_pool.dispatch(p1_workers, [&](int wid) {
            auto& lb = local_buckets[(size_t)wid];
            for (size_t b = 0; b < N_BUCKETS; b++) lb[b].clear();
            const int t0 = (int)((int64_t)n * wid / p1_workers);
            const int t1 = (int)((int64_t)n * (wid + 1) / p1_workers);
            uint64_t rows[64];
            for (int t = t0; t < t1; t++) {
                float* row_out = out_base + (size_t)t * in_dim;
                engram_hash_pos(c, mod, toks, pos0 + t, rows);
                for (int h = 0; h < nh; h++) {
                    const uint64_t row = rows[h];
                    if (cache_size > 0) {
                        const size_t cslot = (size_t)(mix_hash64(row) & cache_mask);
                        if (cache_tag[cslot] == row + 1) {
                            gq::dequant_row(w.engram_type, cache_data.data() + cslot * rb, c.ple_dim,
                                            row_out + (size_t)h * c.ple_dim);
                            continue;
                        }
                    }
                    const size_t b = (size_t)std::min<uint64_t>(N_BUCKETS - 1, row / bucket_span);
                    lb[b].push_back({row, (uint32_t)t, (uint32_t)h});
                }
            }
        });

        const int p2_workers = std::min(nw, (int)N_BUCKETS);
        io_pool.dispatch(p2_workers, [&](int wid) {
            for (size_t b = (size_t)wid; b < N_BUCKETS; b += (size_t)p2_workers) {
                auto& bm = bucket_misses[b];
                size_t total = 0;
                for (int widx = 0; widx < p1_workers; widx++) total += local_buckets[(size_t)widx][b].size();
                bm.clear();
                bm.reserve(total);
                for (int widx = 0; widx < p1_workers; widx++) {
                    const auto& src = local_buckets[(size_t)widx][b];
                    bm.insert(bm.end(), src.begin(), src.end());
                }
                auto& bg = bucket_groups[b];
                bg.clear();
                if (bm.empty()) continue;
                std::sort(bm.begin(), bm.end(), [](const Miss& a, const Miss& b2) { return a.row < b2.row; });
                bg.reserve(bm.size());
                for (size_t i = 0; i < bm.size();) {
                    const uint64_t row = bm[i].row;
                    size_t j = i + 1;
                    while (j < bm.size() && bm[j].row == row) j++;
                    bg.push_back({row, (uint32_t)b, (uint32_t)i, (uint32_t)(j - i)});
                    i = j;
                }
            }
        });

        size_t n_groups = 0;
        for (size_t b = 0; b < N_BUCKETS; b++) n_groups += bucket_groups[b].size();
        if (n_groups == 0) return;
        groups.clear();
        groups.reserve(n_groups);
        for (size_t b = 0; b < N_BUCKETS; b++)
            groups.insert(groups.end(), bucket_groups[b].begin(), bucket_groups[b].end());

        unique_raw.resize(n_groups * rb);
        const size_t grain = 32;
        std::atomic<size_t> cursor{0};
        const int nt = (int)std::min<size_t>((size_t)nw, n_groups);
        io_pool.dispatch(nt, [&](int wid) {
            for (;;) {
                const size_t g0 = cursor.fetch_add(grain, std::memory_order_relaxed);
                if (g0 >= n_groups) break;
                const size_t g1 = std::min(g0 + grain, n_groups);
                for (size_t gi = g0; gi < g1; gi++) {
                    const Group& grp = groups[gi];
                    uint8_t* raw = unique_raw.data() + gi * rb;
                    read_row_raw(wid, grp.row, raw, w);
                    const auto& bm = bucket_misses[grp.bucket];
                    for (uint32_t k = 0; k < grp.count; k++) {
                        const Miss& m = bm[grp.first + k];
                        gq::dequant_row(w.engram_type, raw, c.ple_dim,
                                        out_base + (size_t)m.t * in_dim + (size_t)m.h * c.ple_dim);
                    }
                }
            }
        });

        if (cache_size > 0) {
            for (size_t gi = 0; gi < n_groups; gi++) {
                const uint64_t row = groups[gi].row;
                const size_t cslot = (size_t)(mix_hash64(row) & cache_mask);
                cache_tag[cslot] = row + 1;
                std::memcpy(cache_data.data() + cslot * rb, unique_raw.data() + gi * rb, rb);
            }
        }
    }

    ~Impl() {
        wait();
#ifdef _WIN32
        for (HANDLE h : handles)
            if (h != INVALID_HANDLE_VALUE) CloseHandle(h);
#endif
    }
};

Ds41EngramReader::Ds41EngramReader() = default;
Ds41EngramReader::~Ds41EngramReader() = default;

void Ds41EngramReader::init(const Ds41Config& c, const Ds41Weights& w, size_t cache_mb, int threads,
                            bool force_file_io) {
    cfg_ = &c;
    w_ = &w;
    direct_ok_ = false;
    impl_.reset();
    if (c.engram_layers.empty() || w.engram_row_bytes == 0) return;

    const uint64_t table_bytes = (uint64_t)w.engram_rows * (uint64_t)w.engram_row_bytes;
    const bool need_file_io = force_file_io || (w.engram_data == nullptr) || (table_bytes >= (64ull << 20));
    if (!need_file_io || w.engram_file_path.empty()) return;

    auto imp = std::make_unique<Impl>();
    imp->row_bytes = w.engram_row_bytes;
    imp->file_offset = w.engram_file_offset;
    imp->file_path = w.engram_file_path;
    imp->max_row = std::max<uint64_t>(1, (uint64_t)w.engram_rows);

#ifdef _WIN32
    const int hw = (int)std::thread::hardware_concurrency();
    const int n_handles = std::clamp(std::max(threads, hw > 0 ? std::min(hw, 32) : threads), 1, 32);
    const std::filesystem::path fpath(w.engram_file_path);
    imp->sector_size = win_sector_size(fpath);
    const bool try_nobuf = !win_use_buffered_io();
    DWORD flags = try_nobuf ? FILE_FLAG_NO_BUFFERING : 0;
    imp->handles.reserve((size_t)n_handles);
    for (int i = 0; i < n_handles; i++) {
        HANDLE h = CreateFileW(fpath.c_str(), GENERIC_READ,
                               FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                               nullptr, OPEN_EXISTING, flags, nullptr);
        if (h == INVALID_HANDLE_VALUE && i == 0 && try_nobuf) {
            flags = 0;
            h = CreateFileW(fpath.c_str(), GENERIC_READ,
                            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                            nullptr, OPEN_EXISTING, 0, nullptr);
        }
        if (h == INVALID_HANDLE_VALUE) {
            if (w.engram_data == nullptr)
                throw std::runtime_error("ds41: failed to open Engram shard " + w.engram_file_path);
            return;
        }
        imp->handles.push_back(h);
    }
    imp->no_buffering = (flags == FILE_FLAG_NO_BUFFERING);
    if (imp->no_buffering) imp->worker_scratch.resize((size_t)n_handles);
    LARGE_INTEGER li{};
    if (!GetFileSizeEx(imp->handles[0], &li) || li.QuadPart <= 0) {
        if (w.engram_data == nullptr)
            throw std::runtime_error("ds41: bad Engram shard size " + w.engram_file_path);
        return;
    }
    imp->file_size = (uint64_t)li.QuadPart;
    imp->io_pool.start(n_handles);
#else
    (void)threads;
    imp->file_size = (uint64_t)std::filesystem::file_size(std::filesystem::path(w.engram_file_path));
#endif

    // Power-of-two hot-row RAM cache sized to cache_mb (capped to avoid exceeding table size).
    const size_t target_bytes = std::min<size_t>(cache_mb << 20, (size_t)std::min<uint64_t>(table_bytes, 4ull << 30));
    if (target_bytes >= imp->row_bytes * 1024) {
        size_t slots = 1024;
        while ((slots << 1) * (imp->row_bytes + 8) <= target_bytes && slots < (1u << 23)) slots <<= 1;
        imp->cache_size = slots;
        imp->cache_mask = slots - 1;
        imp->cache_tag.assign(slots, 0);
        imp->cache_data.resize(slots * imp->row_bytes);
    }

    impl_ = std::move(imp);
    direct_ok_ = true;
}

void Ds41EngramReader::embed_batch(int module_idx, ThreadPool& pool, const int* toks, int pos0, int n,
                                   float* out_base) {
    wait_async();
    if (!cfg_ || !w_ || n <= 0) return;
    const Ds41Config& c = *cfg_;
    const Ds41Weights& w = *w_;
    if (direct_ok_ && impl_) {
        impl_->run(c, w, module_idx, toks, pos0, n, out_base);
        return;
    }
    if (!w.engram_data) throw std::runtime_error("ds41: Engram table neither mapped nor file-backed");
    const int nh = c.ple_heads(), in_dim = c.engram_in_dim();
    pool.parallel_for(n, [&](int64_t b, int64_t e) {
        uint64_t rows[64];
        for (int64_t t = b; t < e; t++) {
            float* dst = out_base + (size_t)t * in_dim;
            engram_hash_pos(c, module_idx, toks, pos0 + (int)t, rows);
            for (int h = 0; h < nh; h++)
                gq::dequant_row(w.engram_type, w.engram_data + rows[h] * w.engram_row_bytes,
                                c.ple_dim, dst + (size_t)h * c.ple_dim);
        }
    }, 1);
}

void Ds41EngramReader::start_async(int module_idx, const int* toks, int pos0, int n, float* out_base) {
    wait_async();
    if (!cfg_ || !w_ || n <= 0 || !direct_ok_ || !impl_) return;
    impl_->async_busy = true;
    impl_->async_thread = std::thread([this, module_idx, toks, pos0, n, out_base] {
        impl_->run(*cfg_, *w_, module_idx, toks, pos0, n, out_base);
    });
}

void Ds41EngramReader::wait_async() {
    if (impl_) impl_->wait();
}

// ============================================================================
// Ds41ExpertLayout & Ds41ExpertStore (Parallel NVMe Tier-3 Reader)
// ============================================================================

Ds41ExpertLayout Ds41ExpertLayout::from(const Ds41Config& c, const Ds41Weights& w) {
    Ds41ExpertLayout L;
    if (c.n_layers <= 0) return L;
    const Ds41Layer& l0 = w.layers[0];
    L.gate_bytes = l0.ex_gate.nbytes();
    L.up_bytes = l0.ex_up.nbytes();
    L.down_bytes = l0.ex_down.nbytes();
    L.up_off = align256(L.gate_bytes + 4);
    L.down_off = align256(L.up_off + L.up_bytes + 4);
    L.total_bytes = align256(L.down_off + L.down_bytes + 4);
    return L;
}

struct Ds41ExpertStore::Impl {
    struct FilePool {
        std::string path;
#ifdef _WIN32
        std::vector<HANDLE> handles;
        size_t sector_size = 4096;
        bool no_buffering = false;
#endif
        uint64_t file_size = 0;
        ~FilePool() {
#ifdef _WIN32
            for (HANDLE h : handles)
                if (h != INVALID_HANDLE_VALUE) CloseHandle(h);
#endif
        }
    };

    std::vector<std::unique_ptr<FilePool>> files;
    std::unordered_map<std::string, int> path_to_id;
    // Per layer: file pool indices for gate, up, down (-1 if unavailable).
    struct LayerFiles { int gate = -1, up = -1, down = -1; };
    std::vector<LayerFiles> layer_files;

    int n_workers = 1;
#ifdef _WIN32
    std::vector<AlignedScratch> worker_scratch;
#endif
    IoPool io_pool;
    std::atomic<uint64_t> stat_reads{0};
    std::atomic<uint64_t> stat_bytes{0};

    // Persistent coordinator thread for overlapping NVMe batch reads with CPU/GPU compute
    std::thread async_coord;
    std::mutex async_mu;
    std::condition_variable async_cv, async_done_cv;
    bool async_stop = false;
    bool async_busy = false;
    std::function<void()> async_fn;
    std::exception_ptr async_err;

    void start_coord() {
        async_coord = std::thread([this] {
            for (;;) {
                std::function<void()> f;
                {
                    std::unique_lock<std::mutex> lk(async_mu);
                    async_cv.wait(lk, [&] { return async_stop || async_busy; });
                    if (async_stop) return;
                    f = std::move(async_fn);
                }
                std::exception_ptr err;
                try {
                    if (f) f();
                } catch (...) {
                    err = std::current_exception();
                }
                {
                    std::lock_guard<std::mutex> lk(async_mu);
                    async_err = err;
                    async_busy = false;
                }
                async_done_cv.notify_one();
            }
        });
    }

    ~Impl() {
        if (async_coord.joinable()) {
            {
                std::lock_guard<std::mutex> lk(async_mu);
                async_stop = true;
            }
            async_cv.notify_one();
            async_coord.join();
        }
    }

    int open_file(const std::string& path, int n_handles) {
        if (path.empty()) return -1;
        auto it = path_to_id.find(path);
        if (it != path_to_id.end()) return it->second;
        auto fp = std::make_unique<FilePool>();
        fp->path = path;
#ifdef _WIN32
        const std::filesystem::path fpath(path);
        fp->sector_size = win_sector_size(fpath);
        const bool try_nobuf = !win_use_buffered_io();
        DWORD flags = try_nobuf ? FILE_FLAG_NO_BUFFERING : 0;
        fp->handles.reserve((size_t)n_handles);
        for (int i = 0; i < n_handles; i++) {
            HANDLE h = CreateFileW(fpath.c_str(), GENERIC_READ,
                                   FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                   nullptr, OPEN_EXISTING, flags, nullptr);
            if (h == INVALID_HANDLE_VALUE && i == 0 && try_nobuf) {
                flags = 0;
                h = CreateFileW(fpath.c_str(), GENERIC_READ,
                                FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                nullptr, OPEN_EXISTING, 0, nullptr);
            }
            if (h == INVALID_HANDLE_VALUE)
                throw std::runtime_error("ds41: cannot open expert shard " + path);
            fp->handles.push_back(h);
        }
        fp->no_buffering = (flags == FILE_FLAG_NO_BUFFERING);
        LARGE_INTEGER li{};
        if (!GetFileSizeEx(fp->handles[0], &li) || li.QuadPart <= 0)
            throw std::runtime_error("ds41: bad expert shard size " + path);
        fp->file_size = (uint64_t)li.QuadPart;
#else
        (void)n_handles;
        fp->file_size = (uint64_t)std::filesystem::file_size(std::filesystem::path(path));
#endif
        const int id = (int)files.size();
        files.push_back(std::move(fp));
        path_to_id[path] = id;
        return id;
    }

    void pread_chunk(int file_id, int wid, uint64_t off, uint8_t* dst, size_t nbytes) {
        const FilePool& fp = *files[(size_t)file_id];
#ifdef _WIN32
        const size_t wi = (size_t)(wid % (int)fp.handles.size());
        HANDLE h = fp.handles[wi];
        const bool ok = fp.no_buffering
            ? win_pread_nobuf(h, fp.file_size, fp.sector_size, worker_scratch[wi], off, dst, nbytes)
            : win_pread(h, off, dst, nbytes);
        if (!ok)
            throw std::runtime_error("ds41: NVMe read failed on " + fp.path);
#else
        (void)wid;
        std::ifstream f(std::filesystem::path(fp.path), std::ios::binary);
        f.seekg((std::streamoff)off);
        f.read((char*)dst, (std::streamsize)nbytes);
        if ((size_t)f.gcount() != nbytes)
            throw std::runtime_error("ds41: file read failed on " + fp.path);
#endif
    }
};

Ds41ExpertStore::Ds41ExpertStore() = default;
Ds41ExpertStore::~Ds41ExpertStore() = default;

void Ds41ExpertStore::init(const Ds41Config& c, const Ds41Weights& w, int io_threads, bool force_file_io) {
    cfg_ = &c;
    w_ = &w;
    layout_ = Ds41ExpertLayout::from(c, w);
    impl_.reset();
    file_backed_ = false;
    if (c.n_layers <= 0) return;

    bool any_unmapped = false;
    for (int l = 0; l < c.n_layers; l++) {
        if (!w.layers[l].ex_gate.data || !w.layers[l].ex_up.data || !w.layers[l].ex_down.data) {
            any_unmapped = true;
            break;
        }
    }
    file_backed_ = force_file_io || any_unmapped;
    if (!file_backed_) return;

    auto imp = std::make_unique<Impl>();
    const int hw = (int)std::thread::hardware_concurrency();
    const int nw = std::clamp(io_threads > 0 ? std::min(io_threads, 16) : (hw > 0 ? std::min(hw, 16) : 8), 1, 16);
    imp->n_workers = nw;
#ifdef _WIN32
    imp->worker_scratch.resize((size_t)nw);
#endif
    imp->layer_files.resize((size_t)c.n_layers);
    for (int l = 0; l < c.n_layers; l++) {
        const Ds41Layer& L = w.layers[l];
        imp->layer_files[l].gate = imp->open_file(L.ex_gate_file.path, nw);
        imp->layer_files[l].up = imp->open_file(L.ex_up_file.path, nw);
        imp->layer_files[l].down = imp->open_file(L.ex_down_file.path, nw);
    }
    imp->io_pool.start(nw);
    imp->start_coord();
    impl_ = std::move(imp);
}

void Ds41ExpertStore::read_expert(int layer, int expert, uint8_t* dst) const {
    const std::vector<std::pair<int, int>> reqs = {{layer, expert}};
    const std::vector<uint8_t*> dsts = {dst};
    read_experts_batch(reqs, dsts);
}

void Ds41ExpertStore::read_experts_batch(const std::vector<std::pair<int, int>>& reqs,
                                         const std::vector<uint8_t*>& dsts) const {
    if (reqs.empty()) return;
    const Ds41Weights& w = *w_;
    if (!file_backed_ || !impl_) {
        for (size_t i = 0; i < reqs.size(); i++) {
            const Ds41Layer& L = w.layers[(size_t)reqs[i].first];
            const int e = reqs[i].second;
            uint8_t* dst = dsts[i];
            std::memcpy(dst, L.ex_gate.slice(e).data, layout_.gate_bytes);
            std::memcpy(dst + layout_.up_off, L.ex_up.slice(e).data, layout_.up_bytes);
            std::memcpy(dst + layout_.down_off, L.ex_down.slice(e).data, layout_.down_bytes);
        }
        return;
    }

    // Break all requested (gate, up, down) transfers into <= 1 MiB striped tasks so even a single
    // 18 MB expert saturates NVMe queue depth across multiple handles, and sort by (file, offset).
    struct Task { int fid; uint64_t off; uint8_t* dst; size_t len; };
    constexpr size_t STRIPE = 1u << 20;
    std::vector<Task> tasks;
    tasks.reserve(reqs.size() * (3 + layout_.total_bytes / STRIPE));
    uint64_t total_bytes = 0;

    auto emit = [&](int fid, uint64_t base_off, uint8_t* dst, size_t nbytes) {
        total_bytes += nbytes;
        for (size_t pos = 0; pos < nbytes; pos += STRIPE) {
            const size_t chunk = std::min(STRIPE, nbytes - pos);
            tasks.push_back({fid, base_off + pos, dst + pos, chunk});
        }
    };

    for (size_t i = 0; i < reqs.size(); i++) {
        const int l = reqs[i].first, e = reqs[i].second;
        const Ds41Layer& L = w.layers[(size_t)l];
        const auto& lf = impl_->layer_files[(size_t)l];
        uint8_t* dst = dsts[i];
        emit(lf.gate, L.ex_gate_file.offset + (uint64_t)e * L.ex_gate_file.expert_bytes, dst, layout_.gate_bytes);
        emit(lf.up, L.ex_up_file.offset + (uint64_t)e * L.ex_up_file.expert_bytes, dst + layout_.up_off, layout_.up_bytes);
        emit(lf.down, L.ex_down_file.offset + (uint64_t)e * L.ex_down_file.expert_bytes, dst + layout_.down_off, layout_.down_bytes);
    }

    std::sort(tasks.begin(), tasks.end(), [](const Task& a, const Task& b) {
        return a.fid != b.fid ? a.fid < b.fid : a.off < b.off;
    });

    std::atomic<size_t> cursor{0};
    const int nt = (int)std::min<size_t>((size_t)impl_->n_workers, tasks.size());
    impl_->io_pool.dispatch(nt, [&](int wid) {
        for (;;) {
            const size_t idx = cursor.fetch_add(1, std::memory_order_relaxed);
            if (idx >= tasks.size()) break;
            const Task& t = tasks[idx];
            impl_->pread_chunk(t.fid, wid, t.off, t.dst, t.len);
        }
    });

    impl_->stat_reads.fetch_add(reqs.size(), std::memory_order_relaxed);
    impl_->stat_bytes.fetch_add(total_bytes, std::memory_order_relaxed);
}

void Ds41ExpertStore::start_read_experts_batch(std::vector<std::pair<int, int>> reqs,
                                               std::vector<uint8_t*> dsts) const {
    if (reqs.empty()) return;
    if (!file_backed_ || !impl_) {
        read_experts_batch(reqs, dsts);
        return;
    }
    wait_read_experts_batch();
    {
        std::lock_guard<std::mutex> lk(impl_->async_mu);
        impl_->async_err = nullptr;
        impl_->async_fn = [this, r = std::move(reqs), d = std::move(dsts)]() {
            read_experts_batch(r, d);
        };
        impl_->async_busy = true;
    }
    impl_->async_cv.notify_one();
}

void Ds41ExpertStore::wait_read_experts_batch() const {
    if (!impl_) return;
    std::exception_ptr err;
    {
        std::unique_lock<std::mutex> lk(impl_->async_mu);
        impl_->async_done_cv.wait(lk, [&] { return !impl_->async_busy; });
        err = impl_->async_err;
        impl_->async_err = nullptr;
    }
    if (err) std::rethrow_exception(err);
}

void Ds41ExpertStore::views_from_buf(int layer, const uint8_t* buf, gq::GMat& gate, gq::GMat& up,
                                     gq::GMat& down) const {
    const Ds41Layer& L = w_->layers[(size_t)layer];
    gate = L.ex_gate;
    gate.data = buf;
    up = L.ex_up;
    up.data = buf + layout_.up_off;
    down = L.ex_down;
    down.data = buf + layout_.down_off;
}

uint64_t Ds41ExpertStore::ssd_reads() const {
    return impl_ ? impl_->stat_reads.load(std::memory_order_relaxed) : 0;
}

uint64_t Ds41ExpertStore::ssd_bytes() const {
    return impl_ ? impl_->stat_bytes.load(std::memory_order_relaxed) : 0;
}
