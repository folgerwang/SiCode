#include "qwen4.h"
#include "threadpool.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <thread>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

int q4_draft_token(const float* logits, int vocab) {
    const int best = (int)(std::max_element(logits, logits + vocab) - logits);
    const float mx = logits[best];
    // Short float reductions let the compiler vectorize exp across the vocabulary.
    // A 256-term sum of nonnegative floats has relative rounding error below 2e-5.
    // Recheck a wider interval around the decision boundary in double precision.
    double estimate = 0;
    for (int start = 0; start < vocab;) {
        const int end = start + std::min(256, vocab - start);
        float block = 0;
        for (int i = start; i < end; ++i) block += std::exp(logits[i] - mx);
        estimate += block;
        start = end;
    }
    if (estimate < 1.999) return best;
    if (estimate > 2.001) return -1;
    double sum = 0;
    for (int i = 0; i < vocab; ++i) sum += std::exp((double)(logits[i] - mx));
    return 1.0 / sum < 0.5 ? -1 : best;
}

Q4Config Q4Config::load(const Gguf& g) {
    const std::string arch = g.kv_str("general.architecture");
    if (arch != "qwen4exp") throw std::runtime_error("unsupported GGUF architecture: " + arch);
    const std::string p = arch + ".";
    auto u = [&](const std::string& k) { return (int)g.kv_u64(p + k); };

    Q4Config c;
    c.hidden = u("embedding_length");
    const int blocks = u("block_count");
    const int draft_layers = g.find("blk." + std::to_string(blocks - 1) + ".nextn.eh_proj.weight") ? (int)g.kv_num(p + "nextn_predict_layers", 0) : 0;
    if (draft_layers < 0 || draft_layers > 1 || blocks <= draft_layers)
        throw std::runtime_error("unsupported GGUF trunk/draft layer count");
    c.n_layers = blocks - draft_layers;
    c.embedded_mtp = draft_layers == 1;
    c.vocab = (int)g.kv("tokenizer.ggml.tokens").strs.size();
    c.rms_eps = (float)g.kv_num(p + "attention.layer_norm_rms_epsilon", 1e-6);
    c.n_heads = u("attention.head_count");
    c.n_kv_heads = u("attention.head_count_kv");
    c.head_dim = u("attention.key_length");
    c.rope_dim = u("rope.dimension_count");
    c.rope_theta = (float)g.kv_num(p + "rope.freq_base", 1e7);
    c.idx_heads = u("attention.indexer.head_count");
    c.idx_dim = u("attention.indexer.key_length");
    c.idx_budget = u("attention.indexer.top_k");
    c.lin_k_heads = u("ssm.group_count");
    c.lin_v_heads = u("ssm.time_step_rank");
    c.lin_k_dim = c.lin_v_dim = u("ssm.state_size");
    c.conv_kernel = u("ssm.conv_kernel");
    c.n_experts = u("expert_count");
    c.top_k = u("expert_used_count");
    c.moe_inter = u("expert_feed_forward_length");
    c.shared_inter = u("expert_shared_feed_forward_length");
    c.hc = u("hyper_connection.count");
    c.hc_rank = u("hyper_connection.low_rank");
    if (c.n_layers > 256 || c.n_experts > 1024 || c.top_k > 16 || c.hc < 2 || c.hc > 8 || c.conv_kernel > 8)
        throw std::runtime_error("unsupported model dimensions");
    if (c.rope_dim > c.head_dim || c.rope_dim > c.idx_dim || c.rope_dim % 2) throw std::runtime_error("unsupported rope dimension");
    if (c.lin_v_heads % c.lin_k_heads) throw std::runtime_error("unsupported deltanet head counts");
    if (c.n_heads % c.n_kv_heads) throw std::runtime_error("unsupported attention head counts");

    const int interval = (int)g.kv_num(p + "full_attention_interval", 4);
    const auto* recurrent = g.find_kv(p + "attention.recurrent_layers");
    if (interval <= 0 || (recurrent && recurrent->ints.size() != (size_t)blocks))
        throw std::runtime_error("invalid recurrent layer layout");
    for (int l = 0; l < c.n_layers; l++)
        c.is_full_attn.push_back(recurrent ? !recurrent->ints[l] : (l + 1) % interval == 0);

    c.compress.assign(c.n_layers, 0);
    if (const GValue* cr = g.find_kv(p + "attention.compress_ratios")) {
        if (cr->kind == GValue::NumArr) {
            for (int l = 0; l < c.n_layers && l < (int)cr->ints.size(); l++) c.compress[l] = (int)cr->ints[l];
        } else {
            c.compress.assign(c.n_layers, (int)cr->u64);
        }
    }
    for (int l = 0; l < c.n_layers; l++) {
        if (!c.is_full_attn[l]) c.compress[l] = 0;
        if (c.compress[l] == 1 || (c.compress[l] > 1 && c.idx_budget % c.compress[l]))
            throw std::runtime_error("unsupported QSA compress ratio");
    }

    c.is_ple.assign(c.n_layers, false);
    if (const GValue* pl = g.find_kv(p + "ple.layers"); pl && !pl->ints.empty()) {
        if (pl->ints.size() != 1) throw std::runtime_error("only one PLE layer is supported");
        if (pl->ints[0] >= (uint64_t)c.n_layers) throw std::runtime_error("PLE layer out of range");
        c.is_ple[(size_t)pl->ints[0]] = true;
        c.ple_ngram = u("ple.ngram_size");
        c.ple_per_gram = u("ple.heads_per_ngram");
        c.ple_kernel = u("ple.conv_kernel");
        c.ple_eos = u("ple.eos_token_id");
        c.ple_dim = u("embedding_length_per_layer_input");
        c.ple_mult = g.kv(p + "ple.layer_multipliers").ints;
        c.ple_offsets = g.kv(p + "ple.head_offsets").ints;
        c.ple_sizes = g.kv(p + "ple.head_vocab_sizes").ints;
        const size_t nh = (size_t)c.ple_heads();
        if (c.ple_ngram < 2 || c.ple_ngram > 8 || c.ple_kernel < 1 || c.ple_kernel > 8 || (int)c.ple_mult.size() < c.ple_ngram ||
            c.ple_offsets.size() < nh || c.ple_sizes.size() < nh || c.ple_dim * (int)nh != c.hidden)
            throw std::runtime_error("unsupported PLE configuration");
        for (size_t h = 0; h < nh; h++)
            if (c.ple_sizes[h] == 0) throw std::runtime_error("bad PLE head size");
    }

    // <|im_end|> ends a turn; <|endoftext|> (the pad/bos id) ends the sequence.
    c.eos_ids.push_back((int)g.kv_u64("tokenizer.ggml.eos_token_id"));
    for (const char* k : {"tokenizer.ggml.padding_token_id", "tokenizer.ggml.bos_token_id"})
        if (const GValue* v = g.find_kv(k); v && (int)v->u64 != c.eos_ids[0] && (c.eos_ids.size() < 2 || c.eos_ids[1] != (int)v->u64))
            c.eos_ids.push_back((int)v->u64);
    return c;
}

namespace {

// Rows [r0, r0 + n) of a matrix (any type: rows are whole blocks).
gq::GMat rows_of(gq::GMat m, int r0, int n) {
    m.data += (size_t)r0 * m.row_bytes;
    m.rows = n;
    return m;
}

struct Loader {
    const Gguf& g;
    const Q4Config& c;
    std::deque<std::vector<float>>* own;
    gq::GMat mat(const std::string& n, int rows, int cols, int count = 1) const { return gq::make_mat(g.get(n), n, rows, cols, count); }
    std::vector<float> vec(const std::string& n, size_t len) const { return gq::to_floats(g.get(n), n, len); }
    // A small quantized matrix as f32 (the injection weights: the fused decode step reads them as floats).
    gq::GMat to_f32(const gq::GMat& m) const {
        if (m.type == GType::F32) return m;
        std::vector<float>& v = own->emplace_back((size_t)m.rows * m.cols);
        for (int r = 0; r < m.rows; r++) gq::dequant_row(m.type, m.row(r), m.cols, v.data() + (size_t)r * m.cols);
        gq::GMat f = m;
        f.type = GType::F32;
        f.data = (const uint8_t*)v.data();
        f.row_bytes = (size_t)m.cols * 4;
        return f;
    }
    Q4Hc hc(const std::string& pre, bool inject) const {
        Q4Hc h;
        h.norm = vec(pre + "norm.weight", c.hc_dim());
        if (inject && g.find(pre + "down_inject.weight")) {  // fused: the down rows, then the hc injection rows
            const gq::GMat f = mat(pre + "down_inject.weight", c.hc_rank + c.hc, c.hc_dim());
            h.down = rows_of(f, 0, c.hc_rank);
            h.inject = to_f32(rows_of(f, c.hc_rank, c.hc));
        } else {
            h.down = mat(pre + "down.weight", c.hc_rank, c.hc_dim());
            if (inject) h.inject = mat(pre + "inject.weight", c.hc, c.hc_dim());
        }
        h.up = mat(pre + "up.weight", c.hc_dim(), c.hc_rank);
        return h;
    }
    Q4Layer layer(int l, bool full_attn, int compress, bool ple) const {
        const int H = c.hidden, HC = c.hc_dim();
        Q4Layer L;
        const std::string b = "blk." + std::to_string(l) + ".";
        L.full_attn = full_attn;
        L.compress = compress;
        L.hc_attn = hc(b + "hc_attn_", true);
        L.hc_ffn = hc(b + "hc_ffn_", true);
        if (L.full_attn) {
            const int AD = c.n_heads * c.head_dim, KV = c.n_kv_heads * c.head_dim;
            L.q = mat(b + "attn_q.weight", AD * 2, H);
            L.k = mat(b + "attn_k.weight", KV, H);
            L.v = mat(b + "attn_v.weight", KV, H);
            L.o = mat(b + "attn_output.weight", H, AD);
            L.q_norm = vec(b + "attn_q_norm.weight", c.head_dim);
            L.k_norm = vec(b + "attn_k_norm.weight", c.head_dim);
            if (L.compress > 0) {
                L.idx_q = mat(b + "indexer.q_proj.weight", c.idx_heads * c.idx_dim, H);
                L.idx_k = mat(b + "indexer.k_proj.weight", c.idx_dim, H);
                L.idx_q_norm = vec(b + "indexer.q_norm.weight", c.idx_dim);
                L.idx_k_norm = vec(b + "indexer.k_norm.weight", c.idx_dim);
            }
        } else {
            const int VD = c.lin_value_dim(), NV = c.lin_v_heads;
            if (g.find(b + "attn_qkv_gate.weight")) {  // fused: qkv rows, then the gate (z) rows
                const gq::GMat f = mat(b + "attn_qkv_gate.weight", c.conv_dim() + VD, H);
                L.qkv = rows_of(f, 0, c.conv_dim());
                L.z = rows_of(f, c.conv_dim(), VD);
            } else {
                L.qkv = mat(b + "attn_qkv.weight", c.conv_dim(), H);
                L.z = mat(b + "attn_gate.weight", VD, H);
            }
            if (g.find(b + "ssm_beta_alpha.weight")) {  // fused: beta rows, then alpha rows
                const gq::GMat f = mat(b + "ssm_beta_alpha.weight", 2 * NV, H);
                L.beta = rows_of(f, 0, NV);
                L.alpha = rows_of(f, NV, NV);
            } else {
                L.alpha = mat(b + "ssm_alpha.weight", NV, H);
                L.beta = mat(b + "ssm_beta.weight", NV, H);
            }
            L.out = mat(b + "ssm_out.weight", H, VD);
            L.conv1d = vec(b + "ssm_conv1d.weight", (size_t)c.conv_dim() * c.conv_kernel);
            L.dt_bias = vec(b + "ssm_dt.bias", NV);
            L.ssm_a = vec(b + "ssm_a", NV);
            L.ssm_norm = vec(b + "ssm_norm.weight", c.lin_v_dim);
        }
        if (ple) {
            L.ple = true;
            L.ple_key = mat(b + "ple_key.weight", HC, H);
            L.ple_value = mat(b + "ple_value.weight", H, H);
            L.ple_norm_key = vec(b + "ple_norm_key.weight", HC);
            L.ple_norm_query = vec(b + "ple_norm_query.weight", HC);
            L.ple_norm_conv = vec(b + "ple_norm_conv.weight", HC);
            L.ple_conv1d = vec(b + "ple_conv1d.weight", (size_t)HC * c.ple_kernel);
        }
        L.router = mat(b + "ffn_gate_inp.weight", c.n_experts, H);
        L.shared_gate = vec(b + "ffn_gate_inp_shexp.weight", H);
        L.sh_gate = mat(b + "ffn_gate_shexp.weight", c.shared_inter, H);
        L.sh_up = mat(b + "ffn_up_shexp.weight", c.shared_inter, H);
        L.sh_down = mat(b + "ffn_down_shexp.weight", H, c.shared_inter);
        L.ex_gate = mat(b + "ffn_gate_exps.weight", c.moe_inter, H, c.n_experts);
        L.ex_up = mat(b + "ffn_up_exps.weight", c.moe_inter, H, c.n_experts);
        L.ex_down = mat(b + "ffn_down_exps.weight", H, c.moe_inter, c.n_experts);
        return L;
    }
};

}  // namespace

void Q4Weights::load(const Gguf& g, const Q4Config& c) {
    const Loader ld{g, c, &owned};
    const int H = c.hidden;
    embed = ld.mat("token_embd.weight", c.vocab, H);
    output = g.find("output.weight") ? ld.mat("output.weight", c.vocab, H) : embed;
    hc_head = ld.hc("output_hc_", false);

    bool any_ple = false;
    for (int l = 0; l < c.n_layers; l++) {
        layers.push_back(ld.layer(l, c.is_full_attn[l], c.compress[l], c.is_ple[l]));
        any_ple |= c.is_ple[l];
    }

    if (any_ple) {
        const std::string n = "per_layer_token_embd.weight";
        const GTensor& t = g.get(n);
        uint64_t need = 0;
        for (int h = 0; h < c.ple_heads(); h++) need = std::max(need, c.ple_offsets[h] + c.ple_sizes[h]);
        if (t.dims.size() != 2 || t.dims[0] != c.ple_dim || (uint64_t)t.dims[1] < need || gtype_block(t.type) == 0)
            throw std::runtime_error("bad PLE table: " + n);
        ple_table.type = t.type;
        ple_table.data = t.data;
        ple_table.cols = c.ple_dim;
        ple_table.rows = 0;  // too many rows for an int; index with row()
        ple_table.row_bytes = (size_t)(c.ple_dim / gtype_block(t.type)) * gtype_block_bytes(t.type);
        ple_file_path = t.file_path;
        ple_file_offset = t.file_offset;
    }
}

bool Q4Weights::has_mtp_block(const Gguf& g, const Q4Config& c) {
    return g.find("blk." + std::to_string(c.n_layers) + ".nextn.eh_proj.weight") != nullptr;
}

void Q4Weights::load_mtp(const Gguf& g, const Q4Config& c) {
    const std::string arch = g.kv_str("general.architecture");
    if (arch != "qwen4exp" || (int)g.kv_u64(arch + ".embedding_length") != c.hidden ||
        (int)g.kv_u64(arch + ".expert_count") != c.n_experts || !has_mtp_block(g, c))
        throw std::runtime_error("the MTP draft head does not belong to this model");
    const Loader ld{g, c, &owned};
    const int l = c.n_layers, H = c.hidden, HC = c.hc_dim();
    int compress = 0;  // the MTP block is one more QSA layer with the trunk's block size
    for (int v : c.compress) compress = std::max(compress, v);
    layers.push_back(ld.layer(l, true, compress, false));
    const std::string b = "blk." + std::to_string(l) + ".nextn.";
    mtp_eh = ld.mat(b + "eh_proj.weight", H, 2 * H);
    mtp_enorm = ld.vec(b + "enorm.weight", H);
    mtp_hnorm = ld.vec(b + "hnorm.weight", HC);
    mtp_head = ld.hc(b + "hc_head_", false);
    has_mtp = true;
}

void q4_ple_embed(const Q4Config& c, const Q4Weights& w, const int* toks, int p, float* out) {
    // mixed_n = (t[p] * m[0]) ^ ... ^ (t[p-n+1] * m[n-1]) in wrapping 64-bit; row = mixed_n % size[h] + offset[h]
    uint64_t mixed = (uint64_t)toks[p] * c.ple_mult[0];
    bool cut = false;
    for (int g = 2; g <= c.ple_ngram; g++) {
        const int s = g - 1;
        cut = cut || p - s < 0 || toks[p - s] == c.ple_eos;
        mixed ^= (uint64_t)(cut ? c.ple_eos : toks[p - s]) * c.ple_mult[s];
        for (int k = 0; k < c.ple_per_gram; k++) {
            const int h = (g - 2) * c.ple_per_gram + k;
            const uint64_t row = mixed % c.ple_sizes[h] + c.ple_offsets[h];
            gq::dequant_row(w.ple_table.type, w.ple_table.row((int64_t)row), c.ple_dim, out + (size_t)h * c.ple_dim);
        }
    }
}

namespace {
inline uint64_t ple_mix_hash(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ull;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}
}  // namespace

struct Q4PleReader::Impl {
    static constexpr size_t CACHE_SIZE = 262144;  // 262K hot PLE rows (~22.5 MB for 90 B rows)
    static constexpr size_t CACHE_MASK = CACHE_SIZE - 1;
    static constexpr size_t N_BUCKETS = 32;

    struct Miss {
        uint64_t row;
        uint32_t t;
        uint32_t h;
    };
    struct Group {
        uint64_t row;
        uint32_t bucket;
        uint32_t first;
        uint32_t count;
    };

    size_t row_bytes = 0;
    uint64_t file_offset = 0;
    uint64_t file_size = 0;
    uint64_t max_row = 1;
    std::vector<uint64_t> cache_tag;
    std::vector<uint8_t> cache_data;
    std::vector<Miss> misses;
    std::vector<std::vector<std::vector<Miss>>> local_buckets;  // [worker][bucket]
    std::vector<std::vector<Miss>> bucket_misses;               // [bucket]
    std::vector<std::vector<Group>> bucket_groups;              // [bucket]
    std::vector<Group> groups;
    std::vector<uint8_t> unique_raw;

#ifdef _WIN32
    std::vector<HANDLE> handles;
    // Persistent I/O worker pool (eliminates per-chunk OS thread creation overhead).
    std::vector<std::thread> io_workers;
    std::mutex job_mu;
    std::condition_variable job_cv, done_cv;
    std::function<void(int)> job_fn;
    uint64_t job_epoch = 0;
    int job_active = 0;
    int job_remaining = 0;
    bool job_stop = false;

    void start_workers() {
        const int nw = (int)handles.size();
        io_workers.reserve((size_t)nw);
        for (int wid = 0; wid < nw; wid++) {
            io_workers.emplace_back([this, wid] {
                uint64_t seen = 0;
                for (;;) {
                    std::function<void(int)> fn;
                    {
                        std::unique_lock<std::mutex> lk(job_mu);
                        job_cv.wait(lk, [&] { return job_stop || job_epoch != seen; });
                        if (job_stop) return;
                        seen = job_epoch;
                        if (wid < job_active) fn = job_fn;
                    }
                    if (fn) {
                        fn(wid);
                        std::lock_guard<std::mutex> lk(job_mu);
                        if (--job_remaining == 0) done_cv.notify_one();
                    }
                }
            });
        }
    }

    void dispatch_io(int nt, std::function<void(int)> fn) {
        if (nt <= 0) return;
        if (nt == 1 || io_workers.empty()) {
            fn(0);
            return;
        }
        nt = std::min(nt, (int)io_workers.size());
        {
            std::lock_guard<std::mutex> lk(job_mu);
            job_fn = std::move(fn);
            job_active = nt;
            job_remaining = nt;
            ++job_epoch;
        }
        job_cv.notify_all();
        std::unique_lock<std::mutex> lk(job_mu);
        done_cv.wait(lk, [&] { return job_remaining == 0; });
        job_fn = nullptr;
    }
#endif
    std::thread async_thread;
    bool async_busy = false;

    void wait() {
        if (async_thread.joinable()) async_thread.join();
        async_busy = false;
    }

#ifdef _WIN32
    void run(const Q4Config& c, const Q4Weights& w, const int* toks, int pos0, int n, float* out_base, ThreadPool* pool) {
        (void)pool;
        const int nh = c.ple_heads();
        const size_t rb = row_bytes;
        const int nw = (int)handles.size();

        if (n < 256 || nw <= 1) {
            misses.clear();
            misses.reserve((size_t)n * nh);
            for (int t = 0; t < n; t++) {
                const int p = pos0 + t;
                float* row_out = out_base + (size_t)t * c.hidden;
                uint64_t mixed = (uint64_t)toks[p] * c.ple_mult[0];
                bool cut = false;
                for (int g = 2; g <= c.ple_ngram; g++) {
                    const int s = g - 1;
                    cut = cut || p - s < 0 || toks[p - s] == c.ple_eos;
                    mixed ^= (uint64_t)(cut ? c.ple_eos : toks[p - s]) * c.ple_mult[s];
                    for (int k = 0; k < c.ple_per_gram; k++) {
                        const int h = (g - 2) * c.ple_per_gram + k;
                        const uint64_t row = mixed % c.ple_sizes[h] + c.ple_offsets[h];
                        const size_t cslot = (size_t)(ple_mix_hash(row) & CACHE_MASK);
                        if (cache_tag[cslot] == row + 1) {
                            gq::dequant_row(w.ple_table.type, cache_data.data() + cslot * rb, c.ple_dim,
                                            row_out + (size_t)h * c.ple_dim);
                            continue;
                        }
                        misses.push_back({row, (uint32_t)t, (uint32_t)h});
                    }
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
            dispatch_io(nt, [&](int wid) {
                HANDLE h = handles[(size_t)wid];
                for (;;) {
                    const size_t g0 = cursor.fetch_add(grain, std::memory_order_relaxed);
                    if (g0 >= n_groups) break;
                    const size_t g1 = std::min(g0 + grain, n_groups);
                    for (size_t gi = g0; gi < g1; gi++) {
                        const Group& grp = groups[gi];
                        uint8_t* raw = unique_raw.data() + gi * rb;
                        const uint64_t off = file_offset + grp.row * (uint64_t)rb;
                        DWORD nb = 0;
                        BOOL ok = FALSE;
                        if (off + rb <= file_size) {
                            OVERLAPPED ov{};
                            ov.Offset = (DWORD)(off & 0xffffffffull);
                            ov.OffsetHigh = (DWORD)(off >> 32);
                            ok = ReadFile(h, raw, (DWORD)rb, &nb, &ov);
                        }
                        if (!ok || nb != (DWORD)rb)
                            std::memcpy(raw, w.ple_table.row((int64_t)grp.row), rb);
                        for (uint32_t k = 0; k < grp.count; k++) {
                            const Miss& m = misses[grp.first + k];
                            gq::dequant_row(w.ple_table.type, raw, c.ple_dim,
                                            out_base + (size_t)m.t * c.hidden + (size_t)m.h * c.ple_dim);
                        }
                    }
                }
            });
            for (size_t gi = 0; gi < n_groups; gi++) {
                const uint64_t row = groups[gi].row;
                const size_t cslot = (size_t)(ple_mix_hash(row) & CACHE_MASK);
                cache_tag[cslot] = row + 1;
                std::memcpy(cache_data.data() + cslot * rb, unique_raw.data() + gi * rb, rb);
            }
            return;
        }

        // Large prompt path: parallel Phase 1 (hash + lock-free cache lookup + 32-bucket range partition),
        // parallel Phase 2 (per-bucket sort & deduplication), parallel Phase 3 (32 persistent ReadFile workers).
        const int p1_workers = std::min(nw, 16);
        const uint64_t bucket_span = std::max<uint64_t>(1, (max_row + N_BUCKETS - 1) / N_BUCKETS);
        if (local_buckets.size() < (size_t)p1_workers) {
            local_buckets.resize((size_t)p1_workers);
            for (auto& wb : local_buckets) wb.resize(N_BUCKETS);
        }
        if (bucket_misses.size() < N_BUCKETS) bucket_misses.resize(N_BUCKETS);
        if (bucket_groups.size() < N_BUCKETS) bucket_groups.resize(N_BUCKETS);

        dispatch_io(p1_workers, [&](int wid) {
            auto& lb = local_buckets[(size_t)wid];
            for (size_t b = 0; b < N_BUCKETS; b++) lb[b].clear();
            const int t0 = (int)((int64_t)n * wid / p1_workers);
            const int t1 = (int)((int64_t)n * (wid + 1) / p1_workers);
            for (int t = t0; t < t1; t++) {
                const int p = pos0 + t;
                float* row_out = out_base + (size_t)t * c.hidden;
                uint64_t mixed = (uint64_t)toks[p] * c.ple_mult[0];
                bool cut = false;
                for (int g = 2; g <= c.ple_ngram; g++) {
                    const int s = g - 1;
                    cut = cut || p - s < 0 || toks[p - s] == c.ple_eos;
                    mixed ^= (uint64_t)(cut ? c.ple_eos : toks[p - s]) * c.ple_mult[s];
                    for (int k = 0; k < c.ple_per_gram; k++) {
                        const int h = (g - 2) * c.ple_per_gram + k;
                        const uint64_t row = mixed % c.ple_sizes[h] + c.ple_offsets[h];
                        const size_t cslot = (size_t)(ple_mix_hash(row) & CACHE_MASK);
                        if (cache_tag[cslot] == row + 1) {
                            gq::dequant_row(w.ple_table.type, cache_data.data() + cslot * rb, c.ple_dim,
                                            row_out + (size_t)h * c.ple_dim);
                            continue;
                        }
                        const size_t b = (size_t)std::min<uint64_t>(N_BUCKETS - 1, row / bucket_span);
                        lb[b].push_back({row, (uint32_t)t, (uint32_t)h});
                    }
                }
            }
        });

        const int p2_workers = std::min(nw, (int)N_BUCKETS);
        dispatch_io(p2_workers, [&](int wid) {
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
        dispatch_io(nt, [&](int wid) {
            HANDLE h = handles[(size_t)wid];
            for (;;) {
                const size_t g0 = cursor.fetch_add(grain, std::memory_order_relaxed);
                if (g0 >= n_groups) break;
                const size_t g1 = std::min(g0 + grain, n_groups);
                for (size_t gi = g0; gi < g1; gi++) {
                    const Group& grp = groups[gi];
                    uint8_t* raw = unique_raw.data() + gi * rb;
                    const uint64_t off = file_offset + grp.row * (uint64_t)rb;
                    DWORD nb = 0;
                    BOOL ok = FALSE;
                    if (off + rb <= file_size) {
                        OVERLAPPED ov{};
                        ov.Offset = (DWORD)(off & 0xffffffffull);
                        ov.OffsetHigh = (DWORD)(off >> 32);
                        ok = ReadFile(h, raw, (DWORD)rb, &nb, &ov);
                    }
                    if (!ok || nb != (DWORD)rb)
                        std::memcpy(raw, w.ple_table.row((int64_t)grp.row), rb);
                    const auto& bm = bucket_misses[grp.bucket];
                    for (uint32_t k = 0; k < grp.count; k++) {
                        const Miss& m = bm[grp.first + k];
                        gq::dequant_row(w.ple_table.type, raw, c.ple_dim,
                                        out_base + (size_t)m.t * c.hidden + (size_t)m.h * c.ple_dim);
                    }
                }
            }
        });

        for (size_t gi = 0; gi < n_groups; gi++) {
            const uint64_t row = groups[gi].row;
            const size_t cslot = (size_t)(ple_mix_hash(row) & CACHE_MASK);
            cache_tag[cslot] = row + 1;
            std::memcpy(cache_data.data() + cslot * rb, unique_raw.data() + gi * rb, rb);
        }
    }
#endif

    ~Impl() {
        wait();
#ifdef _WIN32
        if (!io_workers.empty()) {
            {
                std::lock_guard<std::mutex> lk(job_mu);
                job_stop = true;
            }
            job_cv.notify_all();
            for (auto& th : io_workers)
                if (th.joinable()) th.join();
        }
        for (HANDLE h : handles)
            if (h != INVALID_HANDLE_VALUE) CloseHandle(h);
#endif
    }
};

Q4PleReader::Q4PleReader() = default;
Q4PleReader::~Q4PleReader() = default;

void Q4PleReader::init(const Q4Config& c, const Q4Weights& w, int threads) {
    cfg_ = &c;
    w_ = &w;
    direct_ok_ = false;
    impl_.reset();
    if (!w.ple_table.data || w.ple_table.row_bytes == 0) return;

    const char* ev = std::getenv("QW_PLE_DIRECT");
    if (ev && std::atoi(ev) == 0) return;

#ifdef _WIN32
    if (w.ple_file_path.empty()) return;
    // Only use parallel random-access file I/O for large tables (>= 64 MiB); tiny test fixtures stay in mmap.
    uint64_t max_row = 0;
    for (int h = 0; h < c.ple_heads(); h++) max_row = std::max(max_row, c.ple_offsets[h] + c.ple_sizes[h]);
    if (max_row * (uint64_t)w.ple_table.row_bytes < (64ull << 20)) return;

    auto imp = std::make_unique<Impl>();
    imp->row_bytes = w.ple_table.row_bytes;
    imp->file_offset = w.ple_file_offset;
    imp->max_row = std::max<uint64_t>(1, max_row);

    const int hw = (int)std::thread::hardware_concurrency();
    const int n_handles = std::clamp(std::max(threads, hw > 0 ? std::min(hw, 32) : threads), 1, 32);
    const std::filesystem::path fpath(w.ple_file_path);
    imp->handles.reserve((size_t)n_handles);
    for (int i = 0; i < n_handles; i++) {
        HANDLE h = CreateFileW(fpath.c_str(), GENERIC_READ,
                               FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                               nullptr, OPEN_EXISTING, FILE_FLAG_RANDOM_ACCESS, nullptr);
        if (h == INVALID_HANDLE_VALUE) return;
        imp->handles.push_back(h);
    }

    LARGE_INTEGER li{};
    if (!GetFileSizeEx(imp->handles[0], &li) || li.QuadPart <= 0) return;
    imp->file_size = (uint64_t)li.QuadPart;

    imp->cache_tag.assign(Impl::CACHE_SIZE, 0);
    imp->cache_data.resize(Impl::CACHE_SIZE * imp->row_bytes);
    imp->start_workers();
    impl_ = std::move(imp);
    direct_ok_ = true;
    if (std::getenv("QW_PROFILE"))
        std::fprintf(stderr, "[ple] parallel random-access I/O enabled (%d handles, row=%zu B, cache=%zu rows = %.1f MB)\n",
                     n_handles, w.ple_table.row_bytes, Impl::CACHE_SIZE,
                     (double)(Impl::CACHE_SIZE * w.ple_table.row_bytes) / 1048576.0);
#else
    (void)threads;
#endif
}

void Q4PleReader::embed_batch(ThreadPool& pool, const int* toks, int pos0, int n, float* out_base) {
    wait_async();
    if (!cfg_ || !w_ || !w_->ple_table.data || n <= 0) return;
    const Q4Config& c = *cfg_;
    const Q4Weights& w = *w_;
    if (!direct_ok_ || !impl_) {
        pool.parallel_for(n, [&](int64_t b, int64_t e) {
            for (int64_t t = b; t < e; t++) q4_ple_embed(c, w, toks, pos0 + (int)t, out_base + (size_t)t * c.hidden);
        }, 1);
        return;
    }
#ifdef _WIN32
    impl_->run(c, w, toks, pos0, n, out_base, &pool);
#endif
}

void Q4PleReader::start_async(const int* toks, int pos0, int n, float* out_base) {
    wait_async();
    if (!cfg_ || !w_ || !w_->ple_table.data || n <= 0 || !direct_ok_ || !impl_) return;
#ifdef _WIN32
    impl_->async_busy = true;
    impl_->async_thread = std::thread([this, toks, pos0, n, out_base] {
        impl_->run(*cfg_, *w_, toks, pos0, n, out_base, nullptr);
    });
#else
    (void)toks; (void)pos0; (void)out_base;
#endif
}

void Q4PleReader::wait_async() {
    if (impl_) impl_->wait();
}

bool Q4PleReader::async_active() const {
    return impl_ && impl_->async_busy;
}
