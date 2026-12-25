#include "ds41.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <unordered_map>
#include <vector>

#include "cpu_kernels.h"
#include "threadpool.h"

namespace {

constexpr double kPi = 3.14159265358979323846;

inline float sigmoid_f(float x) { return 1.0f / (1.0f + std::exp(-x)); }

inline float softplus_f(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return std::exp(x);
    return std::log1p(std::exp(x));
}

void rmsnorm_f32(const float* x, const float* w, int d, float eps, float* out) {
    double ss = 0.0;
    for (int i = 0; i < d; i++) ss += (double)x[i] * (double)x[i];
    const float inv = (float)(1.0 / std::sqrt(ss / (double)d + (double)eps));
    if (w) {
        for (int i = 0; i < d; i++) out[i] = x[i] * inv * w[i];
    } else {
        for (int i = 0; i < d; i++) out[i] = x[i] * inv;
    }
}

void build_rope_table(int max_ctx, int rope_dim, float base, int orig_ctx, float factor,
                      float beta_fast, float beta_slow,
                      std::vector<float>& cos_tbl, std::vector<float>& sin_tbl) {
    const int half = rope_dim / 2;
    std::vector<double> freqs(half);
    for (int i = 0; i < half; i++)
        freqs[i] = 1.0 / std::pow((double)base, (double)(2 * i) / (double)rope_dim);

    if (orig_ctx > 0 && factor > 1.0f) {
        auto corrected_dim = [&](double rot) {
            return (double)rope_dim * std::log((double)orig_ctx / (rot * 2.0 * kPi)) /
                   (2.0 * std::log((double)base));
        };
        const double low = std::max(std::floor(corrected_dim(beta_fast)), 0.0);
        const double high = std::min(std::ceil(corrected_dim(beta_slow)), (double)(rope_dim - 1));
        const double denom = std::max(high - low, 1e-3);
        for (int i = 0; i < half; i++) {
            const double ramp = std::clamp(((double)i - low) / denom, 0.0, 1.0);
            const double smooth = 1.0 - ramp;
            freqs[i] = freqs[i] / (double)factor * (1.0 - smooth) + freqs[i] * smooth;
        }
    }

    cos_tbl.resize((size_t)max_ctx * half);
    sin_tbl.resize((size_t)max_ctx * half);
    for (int p = 0; p < max_ctx; p++) {
        for (int i = 0; i < half; i++) {
            const double ang = (double)p * freqs[i];
            cos_tbl[(size_t)p * half + i] = (float)std::cos(ang);
            sin_tbl[(size_t)p * half + i] = (float)std::sin(ang);
        }
    }
}

// Adjacent-pair complex RoPE on the trailing `rope_dim` elements of a `dim`-sized vector.
inline void apply_rope_tail(float* v, int dim, int rope_dim, const float* cos_row, const float* sin_row,
                            bool inverse = false) {
    float* r = v + (dim - rope_dim);
    const int half = rope_dim / 2;
    if (!inverse) {
        for (int i = 0; i < half; i++) {
            const float a = r[2 * i], b = r[2 * i + 1];
            const float c = cos_row[i], s = sin_row[i];
            r[2 * i] = a * c - b * s;
            r[2 * i + 1] = a * s + b * c;
        }
    } else {
        for (int i = 0; i < half; i++) {
            const float a = r[2 * i], b = r[2 * i + 1];
            const float c = cos_row[i], s = sin_row[i];
            r[2 * i] = a * c + b * s;
            r[2 * i + 1] = -a * s + b * c;
        }
    }
}

// Simple LRU RAM cache for file-backed experts (Tier-2 RAM + Tier-3 SSD streaming on CPU).
class CpuExpertCache {
public:
    void init(const Ds41Config& c, const Ds41ExpertStore& store, size_t ram_mb, bool ram_set) {
        store_ = &store;
        ebytes_ = store.layout().total_bytes;
        n_experts_ = c.n_experts;
        if (!store.file_backed() || ebytes_ == 0) return;

        const size_t total_exps = (size_t)c.n_layers * (size_t)c.n_experts;
        const Ds41RamBudget rb = ds41_compute_ram_budget(ram_mb, ram_set);
        const size_t budget_bytes = (size_t)rb.budget_bytes;
        // Always keep at least top_k * 2 slots so one layer's active experts can reside simultaneously.
        const size_t min_slots = std::min<size_t>(total_exps, (size_t)std::max(16, c.top_k * 2));
        slots_ = std::min<size_t>(total_exps, budget_bytes / ebytes_);
        if (slots_ < min_slots && budget_bytes == 0) slots_ = 0;  // pure streaming mode (uses scratch)
        if (slots_ > 0) {
            data_.resize(slots_ * ebytes_);
            slot_key_.assign(slots_, -1);
            slot_stamp_.assign(slots_, 0);
        }
    }

    // Ensures all experts in `ids` for `layer` are resident (or loaded into `scratch` if slots_ == 0).
    // Returns pointers aligned to `ids` (valid until the next call to fetch_layer).
    void fetch_layer(int layer, const std::vector<int>& ids, std::vector<const uint8_t*>& ptrs) {
        ptrs.assign(ids.size(), nullptr);
        if (ids.empty()) return;

        if (slots_ == 0) {
            scratch_.resize(ids.size() * ebytes_);
            std::vector<std::pair<int, int>> reqs;
            std::vector<uint8_t*> dsts;
            reqs.reserve(ids.size());
            dsts.reserve(ids.size());
            for (size_t i = 0; i < ids.size(); i++) {
                uint8_t* dst = scratch_.data() + i * ebytes_;
                reqs.push_back({layer, ids[i]});
                dsts.push_back(dst);
                ptrs[i] = dst;
            }
            store_->read_experts_batch(reqs, dsts);
            return;
        }

        // First mark hits and pin their stamps so we never evict an expert needed by this same call.
        ++clock_;
        std::vector<size_t> miss_idx;
        std::vector<int> miss_keys;
        for (size_t i = 0; i < ids.size(); i++) {
            const int key = layer * n_experts_ + ids[i];
            auto it = key_to_slot_.find(key);
            if (it != key_to_slot_.end()) {
                const size_t s = it->second;
                slot_stamp_[s] = clock_;
                ptrs[i] = data_.data() + s * ebytes_;
                ++hits_;
            } else {
                miss_idx.push_back(i);
                miss_keys.push_back(key);
                ++misses_;
            }
        }
        if (miss_idx.empty()) return;

        // If a single call misses more experts than fit in the cache (e.g. tiny --ram-cache during prefill),
        // load the overflow into scratch_ while caching the first `slots_` ones.
        std::vector<std::pair<int, int>> reqs;
        std::vector<uint8_t*> dsts;
        reqs.reserve(miss_idx.size());
        dsts.reserve(miss_idx.size());

        size_t overflow = 0;
        for (size_t m = 0; m < miss_idx.size(); m++) {
            // Find an empty or oldest unpinned slot (stamp < clock_).
            size_t victim = slots_;
            uint64_t best_stamp = std::numeric_limits<uint64_t>::max();
            for (size_t s = 0; s < slots_; s++) {
                if (slot_key_[s] < 0) {
                    victim = s;
                    break;
                }
                if (slot_stamp_[s] < clock_ && slot_stamp_[s] < best_stamp) {
                    best_stamp = slot_stamp_[s];
                    victim = s;
                }
            }
            if (victim < slots_) {
                if (slot_key_[victim] >= 0) key_to_slot_.erase(slot_key_[victim]);
                slot_key_[victim] = miss_keys[m];
                slot_stamp_[victim] = clock_;
                key_to_slot_[miss_keys[m]] = victim;
                uint8_t* dst = data_.data() + victim * ebytes_;
                reqs.push_back({layer, ids[miss_idx[m]]});
                dsts.push_back(dst);
                ptrs[miss_idx[m]] = dst;
            } else {
                ++overflow;
            }
        }
        if (overflow > 0) {
            scratch_.resize(overflow * ebytes_);
            size_t oi = 0;
            for (size_t m = 0; m < miss_idx.size(); m++) {
                if (ptrs[miss_idx[m]] == nullptr) {
                    uint8_t* dst = scratch_.data() + oi++ * ebytes_;
                    reqs.push_back({layer, ids[miss_idx[m]]});
                    dsts.push_back(dst);
                    ptrs[miss_idx[m]] = dst;
                }
            }
        }
        store_->read_experts_batch(reqs, dsts);
    }

    uint64_t hits() const { return hits_; }
    uint64_t misses() const { return misses_; }
    size_t cached() const { return key_to_slot_.size(); }

private:
    const Ds41ExpertStore* store_ = nullptr;
    size_t ebytes_ = 0;
    size_t slots_ = 0;
    int n_experts_ = 0;
    uint64_t clock_ = 0;
    uint64_t hits_ = 0, misses_ = 0;
    std::vector<uint8_t> data_;
    std::vector<int> slot_key_;
    std::vector<uint64_t> slot_stamp_;
    std::unordered_map<int, size_t> key_to_slot_;
    std::vector<uint8_t> scratch_;
};

class Ds41CpuBackend : public Backend {
public:
    Ds41CpuBackend(const Ds41Config& c, const Ds41Weights& w, int max_ctx, int threads, const Ds41Options& opt)
        : c_(c), w_(w), max_ctx_(max_ctx), pool_(threads) {
        build_rope_table(max_ctx_, c_.rope_dim, c_.rope_theta, 0, 1.0f, 0.0f, 0.0f, win_cos_, win_sin_);
        build_rope_table(max_ctx_, c_.rope_dim, c_.compress_rope_theta, c_.rope_orig_ctx, c_.rope_factor,
                         c_.yarn_beta_fast, c_.yarn_beta_slow, comp_cos_, comp_sin_);

        // Window KV cache per layer: [window_size, head_dim]
        win_kv_.resize((size_t)c_.n_layers);
        for (int l = 0; l < c_.n_layers; l++)
            win_kv_[l].assign((size_t)c_.window_size * c_.head_dim, 0.0f);

        // Compressed KV + Indexer K caches (only allocated for kv_source_layers!)
        comp_kv_.resize((size_t)c_.n_layers);
        idx_k_cache_.resize((size_t)c_.n_layers);
        partial_kv_.resize((size_t)c_.n_layers);
        partial_sc_.resize((size_t)c_.n_layers);
        for (int l = 0; l < c_.n_layers; l++) {
            if (c_.kv_src[l] == l) {
                const int r = c_.compress_ratios[l];
                const size_t max_comp = (size_t)(max_ctx_ / r + 1);
                comp_kv_[l].assign(max_comp * c_.head_dim, 0.0f);
                idx_k_cache_[l].assign(max_comp * c_.idx_dim, 0.0f);
                if (r > 1) {
                    partial_kv_[l].assign((size_t)c_.head_dim, 0.0f);
                    partial_sc_[l].assign((size_t)c_.head_dim, 0.0f);
                }
            }
        }

        const size_t engram_mb = opt.engram_cache_mb > 0 ? opt.engram_cache_mb : 512;
        engram_reader_.init(c_, w_, engram_mb, pool_.size(), opt.force_file_io);
        expert_store_.init(c_, w_, pool_.size(), opt.force_file_io);
        expert_cache_.init(c_, expert_store_, opt.ram_cache_mb, opt.ram_cache_set);
    }

    void reset() override {
        pos_ = 0;
        history_.clear();
        for (auto& v : win_kv_) std::fill(v.begin(), v.end(), 0.0f);
        for (auto& v : partial_kv_) std::fill(v.begin(), v.end(), 0.0f);
        for (auto& v : partial_sc_) std::fill(v.begin(), v.end(), 0.0f);
    }

    int pos() const override { return pos_; }
    int max_ctx() const override { return max_ctx_; }
    const char* name() const override { return "cpu (deepseek41)"; }

    void save_state() override {
        snap_pos_ = pos_;
        snap_history_ = history_;
        snap_win_kv_ = win_kv_;
        snap_partial_kv_ = partial_kv_;
        snap_partial_sc_ = partial_sc_;
    }

    void restore_state() override {
        pos_ = snap_pos_;
        history_ = snap_history_;
        win_kv_ = snap_win_kv_;
        partial_kv_ = snap_partial_kv_;
        partial_sc_ = snap_partial_sc_;
    }

    bool cache_stats(CacheStats& s) const override {
        if (!expert_store_.file_backed()) return false;
        s.hits = expert_cache_.hits();
        s.misses = expert_cache_.misses();
        s.cached = expert_cache_.cached();
        s.experts = (unsigned long long)c_.n_layers * (unsigned long long)c_.n_experts;
        return true;
    }

    void forward(const int* tokens, int n, float* logits) override {
        if (n <= 0) return;
        if (pos_ + n > max_ctx_) throw std::runtime_error("ds41: context length exceeded");

        constexpr int CHUNK = 256;
        for (int off = 0; off < n; off += CHUNK) {
            const int nc = std::min(CHUNK, n - off);
            const bool want_logits = (off + nc == n) && (logits != nullptr);
            forward_chunk(tokens + off, nc, want_logits ? logits : nullptr);
        }
    }

private:
    void compute_hc_mixes(const float* h, const Ds41Layer& L, bool is_attn, int n,
                          std::vector<float>& pre, std::vector<float>& post, std::vector<float>& comb) {
        const int hc = c_.hc, hc_dim = c_.hc_dim(), mix_dim = c_.hc_mix_dim();
        const gq::GMat& fn = is_attn ? L.hc_attn_fn : L.hc_ffn_fn;
        const float* base = is_attn ? L.hc_attn_base.data() : L.hc_ffn_base.data();
        const float* scale = is_attn ? L.hc_attn_scale.data() : L.hc_ffn_scale.data();

        hc_norm_.resize((size_t)n * hc_dim);
        for (int t = 0; t < n; t++)
            rmsnorm_f32(h + (size_t)t * hc_dim, nullptr, hc_dim, c_.rms_eps, hc_norm_.data() + (size_t)t * hc_dim);

        hc_raw_.resize((size_t)n * mix_dim);
        gq::run_jobs(pool_, {{&fn, hc_norm_.data(), hc_raw_.data(), n}});

        pre.resize((size_t)n * hc);
        post.resize((size_t)n * hc);
        comb.resize((size_t)n * hc * hc);
        const float eps = c_.hc_eps;

        for (int t = 0; t < n; t++) {
            const float* m = hc_raw_.data() + (size_t)t * mix_dim;
            float* pr = pre.data() + (size_t)t * hc;
            float* po = post.data() + (size_t)t * hc;
            float* cb = comb.data() + (size_t)t * hc * hc;

            for (int j = 0; j < hc; j++) pr[j] = sigmoid_f(m[j] * scale[0] + base[j]) + eps;
            for (int j = 0; j < hc; j++) po[j] = 2.0f * sigmoid_f(m[j + hc] * scale[1] + base[j + hc]);

            float cmat[8][8];
            for (int j = 0; j < hc; j++) {
                float rmax = -std::numeric_limits<float>::infinity();
                for (int k = 0; k < hc; k++) {
                    cmat[j][k] = m[j * hc + k + 2 * hc] * scale[2] + base[j * hc + k + 2 * hc];
                    rmax = std::max(rmax, cmat[j][k]);
                }
                float rsum = 0.0f;
                for (int k = 0; k < hc; k++) {
                    cmat[j][k] = std::exp(cmat[j][k] - rmax);
                    rsum += cmat[j][k];
                }
                for (int k = 0; k < hc; k++) cmat[j][k] = cmat[j][k] / rsum + eps;
            }
            // First column norm
            for (int k = 0; k < hc; k++) {
                float csum = 0.0f;
                for (int j = 0; j < hc; j++) csum += cmat[j][k];
                const float inv = 1.0f / (csum + eps);
                for (int j = 0; j < hc; j++) cmat[j][k] *= inv;
            }
            // sinkhorn_iters - 1 alternating row/col norms
            for (int it = 0; it < c_.hc_sinkhorn_iters - 1; it++) {
                for (int j = 0; j < hc; j++) {
                    float rsum = 0.0f;
                    for (int k = 0; k < hc; k++) rsum += cmat[j][k];
                    const float inv = 1.0f / (rsum + eps);
                    for (int k = 0; k < hc; k++) cmat[j][k] *= inv;
                }
                for (int k = 0; k < hc; k++) {
                    float csum = 0.0f;
                    for (int j = 0; j < hc; j++) csum += cmat[j][k];
                    const float inv = 1.0f / (csum + eps);
                    for (int j = 0; j < hc; j++) cmat[j][k] *= inv;
                }
            }
            for (int j = 0; j < hc; j++)
                for (int k = 0; k < hc; k++) cb[j * hc + k] = cmat[j][k];
        }
    }

    void hc_pre_collapse(const float* h, const float* pre, int n, float* out) {
        const int H = c_.hidden, hc = c_.hc, hc_dim = c_.hc_dim();
        for (int t = 0; t < n; t++) {
            const float* ht = h + (size_t)t * hc_dim;
            const float* pt = pre + (size_t)t * hc;
            float* yt = out + (size_t)t * H;
            for (int d = 0; d < H; d++) yt[d] = pt[0] * ht[d];
            for (int s = 1; s < hc; s++) {
                const float w = pt[s];
                const float* hs = ht + (size_t)s * H;
                for (int d = 0; d < H; d++) yt[d] += w * hs[d];
            }
        }
    }

    void hc_post_expand(const float* x, const float* residual, const float* post, const float* comb, int n, float* out) {
        const int H = c_.hidden, hc = c_.hc, hc_dim = c_.hc_dim();
        for (int t = 0; t < n; t++) {
            const float* xt = x + (size_t)t * H;
            const float* rt = residual + (size_t)t * hc_dim;
            const float* po = post + (size_t)t * hc;
            const float* cb = comb + (size_t)t * hc * hc;
            float* yt = out + (size_t)t * hc_dim;
            for (int dst = 0; dst < hc; dst++) {
                float* yd = yt + (size_t)dst * H;
                const float pd = po[dst];
                for (int d = 0; d < H; d++) yd[d] = pd * xt[d];
                for (int src = 0; src < hc; src++) {
                    const float w = cb[src * hc + dst];
                    const float* rs = rt + (size_t)src * H;
                    for (int d = 0; d < H; d++) yd[d] += w * rs[d];
                }
            }
        }
    }

    void apply_engram(int l, int pos0, int n, float* h) {
        const int e_idx = c_.engram_idx_of[l];
        const Ds41Layer& L = w_.layers[l];
        const int H = c_.hidden, hc = c_.hc, hc_dim = c_.hc_dim();
        const int in_dim = c_.engram_in_dim();

        engram_rows_.resize((size_t)n * in_dim);
        engram_reader_.embed_batch(e_idx, pool_, history_.data(), pos0, n, engram_rows_.data());

        engram_kv_out_.resize((size_t)n * (hc + 1) * H);
        gq::run_jobs(pool_, {{&L.engram_kv, engram_rows_.data(), engram_kv_out_.data(), n}});

        const float inv_sqrt_d = 1.0f / std::sqrt((float)H);
        const float eps = c_.rms_eps;
        for (int t = 0; t < n; t++) {
            float* ht = h + (size_t)t * hc_dim;
            const float* kv = engram_kv_out_.data() + (size_t)t * (hc + 1) * H;
            const float* val = kv + (size_t)hc * H;
            for (int s = 0; s < hc; s++) {
                float* hs = ht + (size_t)s * H;
                const float* ks = kv + (size_t)s * H;
                const float* gs = L.engram_gate.data() + (size_t)s * H;
                double sh = 0.0, sk = 0.0, dot = 0.0;
                for (int d = 0; d < H; d++) {
                    const double hv = hs[d], kv_d = ks[d];
                    sh += hv * hv;
                    sk += kv_d * kv_d;
                    dot += hv * (double)gs[d] * kv_d;
                }
                const double rstd = (1.0 / std::sqrt(sh / (double)H + (double)eps)) *
                                    (1.0 / std::sqrt(sk / (double)H + (double)eps));
                const float sc = (float)(dot * rstd * (double)inv_sqrt_d);
                const float mag = std::sqrt(std::max(std::fabs(sc), 1e-6f));
                const float gate = sigmoid_f(std::copysign(mag, sc));
                for (int d = 0; d < H; d++) hs[d] += gate * val[d];
            }
        }
    }

    void run_attention(int l, int pos0, int n, const float* x_norm, float* out) {
        const Ds41Layer& L = w_.layers[l];
        const int H = c_.hidden, NH = c_.n_heads, HD = c_.head_dim, RD = c_.rope_dim;
        const int QLR = c_.q_lora_rank, half_rd = RD / 2;
        const int ratio = c_.compress_ratios[l];
        const int win = c_.window_size;

        const float* cos_tbl = ratio > 0 ? comp_cos_.data() : win_cos_.data();
        const float* sin_tbl = ratio > 0 ? comp_sin_.data() : win_sin_.data();

        // 1. qr = rmsnorm(wq_a(x)), wkv(x), and optionally compressor projections
        qr_.resize((size_t)n * QLR);
        kv_cur_.resize((size_t)n * HD);
        std::vector<gq::Job> jobs = {
            {&L.wq_a, x_norm, qr_.data(), n},
            {&L.wkv, x_norm, kv_cur_.data(), n},
        };
        if (c_.kv_src[l] == l) {
            comp_raw_kv_.resize((size_t)n * HD);
            jobs.push_back({&L.comp_wkv, x_norm, comp_raw_kv_.data(), n});
            if (ratio > 1) {
                comp_raw_sc_.resize((size_t)n * HD);
                jobs.push_back({&L.comp_wgate, x_norm, comp_raw_sc_.data(), n});
            }
        }
        if (c_.topk_src[l] == l) {
            idx_w_.resize((size_t)n * c_.idx_heads);
            jobs.push_back({&L.idx_proj, x_norm, idx_w_.data(), n});
        }
        gq::run_jobs(pool_, jobs);

        for (int t = 0; t < n; t++) {
            rmsnorm_f32(qr_.data() + (size_t)t * QLR, L.attn_q_a_norm.data(), QLR, c_.rms_eps,
                        qr_.data() + (size_t)t * QLR);
            rmsnorm_f32(kv_cur_.data() + (size_t)t * HD, L.attn_kv_norm.data(), HD, c_.rms_eps,
                        kv_cur_.data() + (size_t)t * HD);
            const int p = pos0 + t;
            apply_rope_tail(kv_cur_.data() + (size_t)t * HD, HD, RD,
                            cos_tbl + (size_t)p * half_rd, sin_tbl + (size_t)p * half_rd, false);
        }

        // 2. q = wq_b(qr), and optionally idx_q = idx_q_b(qr)
        q_.resize((size_t)n * NH * HD);
        std::vector<gq::Job> qjobs = {{&L.wq_b, qr_.data(), q_.data(), n}};
        if (c_.topk_src[l] == l) {
            idx_q_.resize((size_t)n * c_.idx_heads * c_.idx_dim);
            qjobs.push_back({&L.idx_q_b, qr_.data(), idx_q_.data(), n});
        }
        gq::run_jobs(pool_, qjobs);

        for (int t = 0; t < n; t++) {
            const int p = pos0 + t;
            const float* cs = cos_tbl + (size_t)p * half_rd;
            const float* sn = sin_tbl + (size_t)p * half_rd;
            for (int h = 0; h < NH; h++)
                apply_rope_tail(q_.data() + ((size_t)t * NH + h) * HD, HD, RD, cs, sn, false);
        }

        // 3. Build contiguous sliding-window buffer [n_prev + n, HD] and update ring buffer
        const int n_prev = std::min(pos0, win - 1);
        win_buf_.resize((size_t)(n_prev + n) * HD);
        for (int i = 0; i < n_prev; i++) {
            const int p_old = pos0 - n_prev + i;
            const int slot = p_old % win;
            std::memcpy(win_buf_.data() + (size_t)i * HD, win_kv_[l].data() + (size_t)slot * HD, (size_t)HD * 4);
        }
        std::memcpy(win_buf_.data() + (size_t)n_prev * HD, kv_cur_.data(), (size_t)n * HD * 4);
        for (int t = 0; t < n; t++) {
            const int slot = (pos0 + t) % win;
            std::memcpy(win_kv_[l].data() + (size_t)slot * HD, kv_cur_.data() + (size_t)t * HD, (size_t)HD * 4);
        }

        // 4. Compressor + Indexer (when ratio > 0)
        const int kv_s = c_.kv_src[l];
        const int idx_s = c_.topk_src[l];
        const int n_comp = ratio > 0 ? (pos0 + n) / ratio : 0;

        if (ratio > 0 && kv_s == l) {
            const int g_start = pos0 / ratio;
            const int g_end = (pos0 + n) / ratio;
            const int n_new = g_end - g_start;
            if (ratio == 1) {
                comp_latents_.resize((size_t)n_new * HD);
                for (int t = 0; t < n_new; t++)
                    rmsnorm_f32(comp_raw_kv_.data() + (size_t)t * HD, L.comp_norm.data(), HD, c_.rms_eps,
                                comp_latents_.data() + (size_t)t * HD);
            } else {
                // ratio == 2: carry partial odd token across chunks
                comp_latents_.resize((size_t)n_new * HD);
                int out_g = 0;
                for (int t = 0; t < n; t++) {
                    const int p = pos0 + t;
                    const float* kv_t = comp_raw_kv_.data() + (size_t)t * HD;
                    const float* sc_t = comp_raw_sc_.data() + (size_t)t * HD;
                    if ((p & 1) == 0) {
                        std::memcpy(partial_kv_[l].data(), kv_t, (size_t)HD * 4);
                        std::memcpy(partial_sc_[l].data(), sc_t, (size_t)HD * 4);
                    } else {
                        float* lat = comp_latents_.data() + (size_t)out_g++ * HD;
                        const float* kv0 = partial_kv_[l].data();
                        const float* sc0 = partial_sc_[l].data();
                        for (int d = 0; d < HD; d++) {
                            const float mx = std::max(sc0[d], sc_t[d]);
                            const float e0 = std::exp(sc0[d] - mx);
                            const float e1 = std::exp(sc_t[d] - mx);
                            const float inv = 1.0f / (e0 + e1);
                            lat[d] = (kv0[d] * e0 + kv_t[d] * e1) * inv;
                        }
                        rmsnorm_f32(lat, L.comp_norm.data(), HD, c_.rms_eps, lat);
                    }
                }
            }

            if (n_new > 0) {
                // Indexer K from pre-RoPE latent, then RoPE both idx_k and comp_kv at group start position g * ratio.
                idx_k_new_.resize((size_t)n_new * c_.idx_dim);
                gq::run_jobs(pool_, {{&L.idx_k, comp_latents_.data(), idx_k_new_.data(), n_new}});

                for (int j = 0; j < n_new; j++) {
                    const int g = g_start + j;
                    const int comp_pos = g * ratio;
                    const float* cs = cos_tbl + (size_t)comp_pos * half_rd;
                    const float* sn = sin_tbl + (size_t)comp_pos * half_rd;

                    float* ik_dst = idx_k_cache_[l].data() + (size_t)g * c_.idx_dim;
                    rmsnorm_f32(idx_k_new_.data() + (size_t)j * c_.idx_dim, L.idx_k_norm.data(),
                                c_.idx_dim, c_.rms_eps, ik_dst);
                    apply_rope_tail(ik_dst, c_.idx_dim, RD, cs, sn, false);

                    float* ck_dst = comp_kv_[l].data() + (size_t)g * HD;
                    std::memcpy(ck_dst, comp_latents_.data() + (size_t)j * HD, (size_t)HD * 4);
                    apply_rope_tail(ck_dst, HD, RD, cs, sn, false);
                }
            }
        }

        if (ratio > 0 && idx_s == l) {
            const int K = std::min(c_.idx_topk, n_comp);
            shared_topk_k_ = K;
            shared_topk_.assign((size_t)n * std::max(1, K), -1);
            if (n_comp > 0) {
                const int IH = c_.idx_heads, ID = c_.idx_dim;
                const float iw_scale = 1.0f / std::sqrt((float)(ID * IH));
                for (int t = 0; t < n; t++) {
                    const int p = pos0 + t;
                    const float* cs = cos_tbl + (size_t)p * half_rd;
                    const float* sn = sin_tbl + (size_t)p * half_rd;
                    for (int h = 0; h < IH; h++) {
                        apply_rope_tail(idx_q_.data() + ((size_t)t * IH + h) * ID, ID, RD, cs, sn, false);
                        idx_w_[(size_t)t * IH + h] *= iw_scale;
                    }
                }

                const bool is_cand_src = (c_.cand_src == l);
                const bool use_cand = (c_.cand_src >= 0 && l > c_.cand_src);
                if (is_cand_src) {
                    cand_n_comp_ = n_comp;
                    cand_mask_.assign((size_t)n * n_comp, 0);
                }

                const float* ik_all = idx_k_cache_[kv_s].data();
                pool_.parallel_for(n, [&](int64_t b, int64_t e) {
                    std::vector<float> scores((size_t)n_comp);
                    std::vector<int> ord((size_t)n_comp);
                    for (int64_t t = b; t < e; t++) {
                        const int p = pos0 + (int)t;
                        const int n_vis = (p + 1) / ratio;
                        int* out_row = shared_topk_.data() + (size_t)t * K;
                        if (n_vis <= 0) {
                            for (int j = 0; j < K; j++) out_row[j] = -1;
                            continue;
                        }
                        const float* iqt = idx_q_.data() + (size_t)t * IH * ID;
                        const float* iwt = idx_w_.data() + (size_t)t * IH;
                        const uint8_t* cm = use_cand ? (cand_mask_.data() + (size_t)t * cand_n_comp_) : nullptr;

                        for (int c_i = 0; c_i < n_vis; c_i++) {
                            if (cm && !cm[c_i]) {
                                scores[c_i] = -std::numeric_limits<float>::infinity();
                                continue;
                            }
                            const float* ik = ik_all + (size_t)c_i * ID;
                            float tot = 0.0f;
                            for (int h = 0; h < IH; h++) {
                                const float dp = ck::dot_f32(iqt + (size_t)h * ID, ik, ID);
                                if (dp > 0.0f) tot += dp * iwt[h];
                            }
                            scores[c_i] = tot;
                        }
                        for (int c_i = n_vis; c_i < n_comp; c_i++)
                            scores[c_i] = -std::numeric_limits<float>::infinity();

                        if (is_cand_src) {
                            const int bs = c_.cand_block_size;
                            const int n_blk = (n_comp + bs - 1) / bs;
                            std::vector<std::pair<float, int>> bscores((size_t)n_blk);
                            const int last_blk = (n_vis - 1) / bs;
                            for (int bi = 0; bi < n_blk; bi++) {
                                float mx = -std::numeric_limits<float>::infinity();
                                const int c0 = bi * bs, c1 = std::min(n_comp, c0 + bs);
                                for (int ci = c0; ci < c1; ci++) mx = std::max(mx, scores[ci]);
                                if (bi == last_blk) mx = std::numeric_limits<float>::infinity();
                                bscores[bi] = {mx, bi};
                            }
                            const int kb = std::min(c_.cand_topk_blocks, n_blk);
                            std::partial_sort(bscores.begin(), bscores.begin() + kb, bscores.end(),
                                              [](const auto& a, const auto& b2) {
                                                  return a.first != b2.first ? a.first > b2.first : a.second < b2.second;
                                              });
                            uint8_t* dst_cm = cand_mask_.data() + (size_t)t * n_comp;
                            for (int j = 0; j < kb; j++) {
                                if (std::isinf(bscores[j].first) && bscores[j].first < 0) continue;
                                const int c0 = bscores[j].second * bs;
                                const int c1 = std::min(n_comp, c0 + bs);
                                for (int ci = c0; ci < c1; ci++) dst_cm[ci] = 1;
                            }
                        }

                        std::iota(ord.begin(), ord.end(), 0);
                        std::partial_sort(ord.begin(), ord.begin() + K, ord.end(),
                                          [&](int a, int b2) {
                                              return scores[a] != scores[b2] ? scores[a] > scores[b2] : a < b2;
                                          });
                        std::sort(ord.begin(), ord.begin() + K);
                        for (int j = 0; j < K; j++) {
                            const int idx = ord[j];
                            out_row[j] = (idx < n_vis && !(std::isinf(scores[idx]) && scores[idx] < 0)) ? idx : -1;
                        }
                    }
                }, 1);
            }
        }

        // 5. Sparse Attention over [sliding window | top-k compressed KV] with attn_sink + inverse RoPE
        attn_o_.resize((size_t)n * NH * HD);
        const float attn_scale = 1.0f / std::sqrt((float)HD);
        const float* comp_ptr = (ratio > 0 && n_comp > 0) ? comp_kv_[kv_s].data() : nullptr;
        const int comp_k = (ratio > 0 && n_comp > 0) ? shared_topk_k_ : 0;

        pool_.parallel_for((int64_t)n * NH, [&](int64_t b, int64_t e) {
            std::vector<float> logits_buf((size_t)(win + std::max(comp_k, 1)));
            std::vector<const float*> val_ptrs((size_t)(win + std::max(comp_k, 1)));
            for (int64_t th = b; th < e; th++) {
                const int t = (int)(th / NH);
                const int h = (int)(th % NH);
                const float* qv = q_.data() + th * HD;
                float* ov = attn_o_.data() + th * HD;

                const int w1 = n_prev + t;
                const int w0 = std::max(0, w1 - win + 1);
                int cnt = 0;
                float mx = L.attn_sinks[h];

                for (int w = w0; w <= w1; w++) {
                    const float* kv = win_buf_.data() + (size_t)w * HD;
                    const float sc = ck::dot_f32(qv, kv, HD) * attn_scale;
                    logits_buf[cnt] = sc;
                    val_ptrs[cnt] = kv;
                    if (sc > mx) mx = sc;
                    cnt++;
                }
                if (comp_ptr && comp_k > 0) {
                    const int* cidxs = shared_topk_.data() + (size_t)t * comp_k;
                    for (int j = 0; j < comp_k; j++) {
                        const int ci = cidxs[j];
                        if (ci < 0) continue;
                        const float* kv = comp_ptr + (size_t)ci * HD;
                        const float sc = ck::dot_f32(qv, kv, HD) * attn_scale;
                        logits_buf[cnt] = sc;
                        val_ptrs[cnt] = kv;
                        if (sc > mx) mx = sc;
                        cnt++;
                    }
                }

                std::memset(ov, 0, (size_t)HD * 4);
                float sum_exp = std::exp(L.attn_sinks[h] - mx);
                for (int i = 0; i < cnt; i++) {
                    const float wgt = std::exp(logits_buf[i] - mx);
                    sum_exp += wgt;
                    const float* kv = val_ptrs[i];
                    for (int d = 0; d < HD; d++) ov[d] += wgt * kv[d];
                }
                const float inv_s = 1.0f / sum_exp;
                for (int d = 0; d < HD; d++) ov[d] *= inv_s;

                const int p = pos0 + t;
                apply_rope_tail(ov, HD, RD, cos_tbl + (size_t)p * half_rd, sin_tbl + (size_t)p * half_rd, true);
            }
        }, 1);

        // 6. Block-diagonal grouped wo_a -> wo_b
        const int OG = c_.o_groups, OLR = c_.o_lora_rank, GIN = c_.o_group_in();
        oa_in_.resize((size_t)OG * n * GIN);
        oa_out_.resize((size_t)OG * n * OLR);
        for (int t = 0; t < n; t++) {
            const float* src = attn_o_.data() + (size_t)t * NH * HD;
            for (int g = 0; g < OG; g++)
                std::memcpy(oa_in_.data() + ((size_t)g * n + t) * GIN, src + (size_t)g * GIN, (size_t)GIN * 4);
        }

        std::vector<gq::GMat> wo_a_mats((size_t)OG);
        std::vector<gq::Job> oajobs;
        oajobs.reserve((size_t)OG);
        for (int g = 0; g < OG; g++) {
            wo_a_mats[g] = L.wo_a;
            wo_a_mats[g].data = L.wo_a.row((int64_t)g * OLR);
            wo_a_mats[g].rows = OLR;
            oajobs.push_back({&wo_a_mats[g], oa_in_.data() + (size_t)g * n * GIN,
                              oa_out_.data() + (size_t)g * n * OLR, n});
        }
        gq::run_jobs(pool_, oajobs);

        oa_cat_.resize((size_t)n * OG * OLR);
        for (int t = 0; t < n; t++) {
            float* dst = oa_cat_.data() + (size_t)t * OG * OLR;
            for (int g = 0; g < OG; g++)
                std::memcpy(dst + (size_t)g * OLR, oa_out_.data() + ((size_t)g * n + t) * OLR, (size_t)OLR * 4);
        }

        gq::run_jobs(pool_, {{&L.wo_b, oa_cat_.data(), out, n}});
    }

    void run_moe(int l, int n, const float* x_norm, float* out) {
        const Ds41Layer& L = w_.layers[l];
        const int H = c_.hidden, NE = c_.n_experts, TK = c_.top_k, MI = c_.moe_inter;
        const float lim_sh = c_.swiglu_clamp_shexp[l];
        const float lim_ex = c_.swiglu_clamp_exp[l];

        // 1. Router + Shared expert gate/up (fused SwiGLU with clamp)
        router_logits_.resize((size_t)n * NE);
        sh_mid_.resize((size_t)n * MI);
        gq::run_jobs(pool_, {
            {&L.router, x_norm, router_logits_.data(), n},
            {&L.sh_gate, x_norm, sh_mid_.data(), n, nullptr, &L.sh_up, lim_sh},
        });
        // Shared expert down -> out
        gq::run_jobs(pool_, {{&L.sh_down, sh_mid_.data(), out, n}});

        // 2. Top-k routing (sqrt(softplus) + noaux_tc bias)
        route_ids_.resize((size_t)n * TK);
        route_w_.resize((size_t)n * TK);
        std::vector<float> scores((size_t)NE);
        std::vector<int> ord((size_t)NE);
        for (int t = 0; t < n; t++) {
            const float* rl = router_logits_.data() + (size_t)t * NE;
            if (c_.expert_gating_func == 1) {
                float mx = *std::max_element(rl, rl + NE);
                float sum = 0.0f;
                for (int e = 0; e < NE; e++) { scores[e] = std::exp(rl[e] - mx); sum += scores[e]; }
                for (int e = 0; e < NE; e++) scores[e] /= sum;
            } else if (c_.expert_gating_func == 2) {
                for (int e = 0; e < NE; e++) scores[e] = sigmoid_f(rl[e]);
            } else {
                for (int e = 0; e < NE; e++) scores[e] = std::sqrt(softplus_f(rl[e]));
            }

            std::iota(ord.begin(), ord.end(), 0);
            std::partial_sort(ord.begin(), ord.begin() + TK, ord.end(), [&](int a, int b2) {
                const float sa = scores[a] + L.exp_bias[a];
                const float sb = scores[b2] + L.exp_bias[b2];
                return sa != sb ? sa > sb : a < b2;
            });

            float wsum = 0.0f;
            for (int k = 0; k < TK; k++) {
                const int eid = ord[k];
                route_ids_[(size_t)t * TK + k] = eid;
                route_w_[(size_t)t * TK + k] = scores[eid];
                wsum += scores[eid];
            }
            const float inv = (c_.norm_topk_prob && TK > 1) ? (c_.route_scale / (wsum + 1e-20f)) : c_.route_scale;
            for (int k = 0; k < TK; k++) route_w_[(size_t)t * TK + k] *= inv;
        }

        // 3. Group tokens by active expert
        struct TokRef { int tok; float w; };
        std::vector<std::vector<TokRef>> by_exp((size_t)NE);
        for (int t = 0; t < n; t++)
            for (int k = 0; k < TK; k++)
                by_exp[(size_t)route_ids_[(size_t)t * TK + k]].push_back({t, route_w_[(size_t)t * TK + k]});

        std::vector<int> active;
        active.reserve((size_t)NE);
        for (int e = 0; e < NE; e++)
            if (!by_exp[e].empty()) active.push_back(e);

        // Fetch active experts from Tier-2 RAM cache / Tier-3 NVMe SSD if file-backed
        std::vector<const uint8_t*> exp_ptrs;
        if (expert_store_.file_backed()) expert_cache_.fetch_layer(l, active, exp_ptrs);

        // 4. Execute routed experts in batched jobs (capped per wave so memory stays bounded)
        constexpr size_t MAX_WAVE = 32;
        for (size_t a0 = 0; a0 < active.size(); a0 += MAX_WAVE) {
            const size_t a1 = std::min(active.size(), a0 + MAX_WAVE);
            const size_t nw = a1 - a0;

            std::vector<gq::GMat> gates(nw), ups(nw), downs(nw);
            std::vector<int> counts(nw), offs(nw + 1, 0);
            for (size_t i = 0; i < nw; i++) {
                const int e = active[a0 + i];
                counts[i] = (int)by_exp[e].size();
                offs[i + 1] = offs[i] + counts[i];
                if (expert_store_.file_backed()) {
                    expert_store_.views_from_buf(l, exp_ptrs[a0 + i], gates[i], ups[i], downs[i]);
                } else {
                    gates[i] = L.ex_gate.slice(e);
                    ups[i] = L.ex_up.slice(e);
                    downs[i] = L.ex_down.slice(e);
                }
            }
            const int tot_tok = offs[nw];
            ex_x_.resize((size_t)tot_tok * H);
            ex_mid_.resize((size_t)tot_tok * MI);
            ex_out_.resize((size_t)tot_tok * H);

            for (size_t i = 0; i < nw; i++) {
                const auto& refs = by_exp[active[a0 + i]];
                for (int r = 0; r < counts[i]; r++)
                    std::memcpy(ex_x_.data() + (size_t)(offs[i] + r) * H,
                                x_norm + (size_t)refs[r].tok * H, (size_t)H * 4);
            }

            std::vector<gq::Job> up_jobs(nw), dn_jobs(nw);
            for (size_t i = 0; i < nw; i++) {
                up_jobs[i] = {&gates[i], ex_x_.data() + (size_t)offs[i] * H,
                              ex_mid_.data() + (size_t)offs[i] * MI, counts[i], nullptr, &ups[i], lim_ex};
                dn_jobs[i] = {&downs[i], ex_mid_.data() + (size_t)offs[i] * MI,
                              ex_out_.data() + (size_t)offs[i] * H, counts[i]};
            }
            gq::run_jobs(pool_, up_jobs);
            // Match inference_model.py: scale activation by routing weight before down-proj (linear, equivalent either way)
            for (size_t i = 0; i < nw; i++) {
                const auto& refs = by_exp[active[a0 + i]];
                for (int r = 0; r < counts[i]; r++) {
                    const float wgt = refs[r].w;
                    float* m = ex_mid_.data() + (size_t)(offs[i] + r) * MI;
                    for (int d = 0; d < MI; d++) m[d] *= wgt;
                }
            }
            gq::run_jobs(pool_, dn_jobs);

            for (size_t i = 0; i < nw; i++) {
                const auto& refs = by_exp[active[a0 + i]];
                for (int r = 0; r < counts[i]; r++) {
                    const float* src = ex_out_.data() + (size_t)(offs[i] + r) * H;
                    float* dst = out + (size_t)refs[r].tok * H;
                    for (int d = 0; d < H; d++) dst[d] += src[d];
                }
            }
        }
    }

    void forward_chunk(const int* tokens, int n, float* logits) {
        const int pos0 = pos_;
        history_.insert(history_.end(), tokens, tokens + n);
        const int H = c_.hidden, hc = c_.hc, hc_dim = c_.hc_dim();

        // 1. Token embeddings -> broadcast across hc residual streams
        h_.resize((size_t)n * hc_dim);
        res_.resize((size_t)n * hc_dim);
        for (int t = 0; t < n; t++) {
            float* dst0 = h_.data() + (size_t)t * hc_dim;
            gq::dequant_row(w_.embed.type, w_.embed.row(tokens[t]), H, dst0);
            for (int s = 1; s < hc; s++) std::memcpy(dst0 + (size_t)s * H, dst0, (size_t)H * 4);
        }

        // Initial pre_mix = [1, 0, 0, 0]
        pre_prev_.assign((size_t)n * hc, 0.0f);
        for (int t = 0; t < n; t++) pre_prev_[(size_t)t * hc] = 1.0f;

        sub_in_.resize((size_t)n * H);
        sub_out_.resize((size_t)n * H);

        for (int l = 0; l < c_.n_layers; l++) {
            const Ds41Layer& L = w_.layers[l];

            // Engram (runs before hc_attn on multi-stream h)
            if (c_.engram_idx_of[l] >= 0) apply_engram(l, pos0, n, h_.data());

            // Attention sublayer
            std::memcpy(res_.data(), h_.data(), (size_t)n * hc_dim * 4);
            compute_hc_mixes(h_.data(), L, true, n, attn_pre_, attn_post_, attn_comb_);
            hc_pre_collapse(h_.data(), pre_prev_.data(), n, sub_in_.data());
            for (int t = 0; t < n; t++)
                rmsnorm_f32(sub_in_.data() + (size_t)t * H, L.attn_norm.data(), H, c_.rms_eps,
                            sub_in_.data() + (size_t)t * H);
            run_attention(l, pos0, n, sub_in_.data(), sub_out_.data());
            hc_post_expand(sub_out_.data(), res_.data(), attn_post_.data(), attn_comb_.data(), n, h_.data());

            // FFN / MoE sublayer
            std::memcpy(res_.data(), h_.data(), (size_t)n * hc_dim * 4);
            compute_hc_mixes(h_.data(), L, false, n, ffn_pre_, ffn_post_, ffn_comb_);
            pre_prev_ = ffn_pre_;
            hc_pre_collapse(h_.data(), attn_pre_.data(), n, sub_in_.data());
            for (int t = 0; t < n; t++)
                rmsnorm_f32(sub_in_.data() + (size_t)t * H, L.ffn_norm.data(), H, c_.rms_eps,
                            sub_in_.data() + (size_t)t * H);
            run_moe(l, n, sub_in_.data(), sub_out_.data());
            hc_post_expand(sub_out_.data(), res_.data(), ffn_post_.data(), ffn_comb_.data(), n, h_.data());
        }

        pos_ += n;

        if (logits) {
            // Collapse final token with last FFN's pre_mix -> output_norm -> lm_head
            const int last = n - 1;
            std::vector<float> final_h(H);
            hc_pre_collapse(h_.data() + (size_t)last * hc_dim, pre_prev_.data() + (size_t)last * hc, 1, final_h.data());
            rmsnorm_f32(final_h.data(), w_.output_norm.data(), H, c_.rms_eps, final_h.data());
            gq::run_jobs(pool_, {{&w_.output, final_h.data(), logits, 1}});
        }
    }

    const Ds41Config& c_;
    const Ds41Weights& w_;
    int max_ctx_ = 0;
    int pos_ = 0;
    ThreadPool pool_;

    std::vector<int> history_;
    std::vector<float> win_cos_, win_sin_, comp_cos_, comp_sin_;
    std::vector<std::vector<float>> win_kv_;
    std::vector<std::vector<float>> comp_kv_, idx_k_cache_;
    std::vector<std::vector<float>> partial_kv_, partial_sc_;

    // Snapshot for save_state / restore_state
    int snap_pos_ = 0;
    std::vector<int> snap_history_;
    std::vector<std::vector<float>> snap_win_kv_, snap_partial_kv_, snap_partial_sc_;

    // Shared indexer state across layers within one chunk
    int shared_topk_k_ = 0;
    std::vector<int> shared_topk_;
    int cand_n_comp_ = 0;
    std::vector<uint8_t> cand_mask_;

    // NVMe + RAM storage engines
    Ds41EngramReader engram_reader_;
    Ds41ExpertStore expert_store_;
    CpuExpertCache expert_cache_;

    // Reusable scratch buffers
    std::vector<float> h_, res_, sub_in_, sub_out_;
    std::vector<float> hc_norm_, hc_raw_;
    std::vector<float> pre_prev_, attn_pre_, attn_post_, attn_comb_, ffn_pre_, ffn_post_, ffn_comb_;
    std::vector<float> engram_rows_, engram_kv_out_;
    std::vector<float> qr_, q_, kv_cur_, win_buf_, attn_o_, oa_in_, oa_out_, oa_cat_;
    std::vector<float> comp_raw_kv_, comp_raw_sc_, comp_latents_, idx_k_new_, idx_q_, idx_w_;
    std::vector<float> router_logits_, sh_mid_, ex_x_, ex_mid_, ex_out_;
    std::vector<int> route_ids_;
    std::vector<float> route_w_;
};

}  // namespace

std::unique_ptr<Backend> make_ds41_cpu_backend(const Ds41Config& cfg, const Ds41Weights& w, int max_ctx,
                                               int threads, const Ds41Options& opt) {
    return std::make_unique<Ds41CpuBackend>(cfg, w, max_ctx, threads, opt);
}
