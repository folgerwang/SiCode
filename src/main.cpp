// qwen: local inference for Qwen MoE models with CPU and Vulkan backends: Qwen3.8-Flash-Next from a GGUF
// (UD-Q4_K_XL by default) and Qwen3.5/3.6 from FP8 safetensors.
#include <algorithm>
#include <chrono>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "backend.h"
#include "ds41.h"
#include "gguf.h"
#include "json.h"
#include "model.h"
#include "qwen4.h"
#include "safetensors.h"
#include "tokenizer.h"

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#endif

namespace {

// Search the most recent tokens for a continuation of the current suffix.
// The verifier checks these proposals against trunk logits like MTP proposals.
int suffix_draft(const std::vector<int>& history, int limit, int* out) {
    constexpr int min_match = 4, max_match = 32, search_window = 4096;
    const int size = static_cast<int>(history.size());
    int best = min_match - 1, continuation = -1;
    for (int end = size - 1; end >= std::max(min_match, size - search_window); --end) {
        int matched = 0;
        while (matched < std::min(end, max_match) &&
               history[end - 1 - matched] == history[size - 1 - matched]) ++matched;
        if (matched > best) {
            best = matched;
            continuation = end;
            if (best == max_match) break;
        }
    }
    if (continuation < 0) return 0;
    const int count = std::min(limit, size - continuation);
    std::copy_n(history.begin() + continuation, count, out);
    return count;
}

struct Options {
    std::string model_dir = "models/Qwen3.8-Flash-Next-GGUF/UD-Q4_K_XL";
    std::string backend = "cpu";
    std::string prompt;
    std::string system;
    std::string tokenize;
    std::string tokenize_file;
    std::string eval_ids, eval_logits;
    int eval_split = 0;
    int max_ctx = 0;  // 0 = the model's default: 262144 for the GGUF model, 32768 for FP8
    int max_new = 4096;
    int threads = 0;
    size_t expert_cache_mb = 0;  // 0 = auto
    bool expert_cache_set = false;
    size_t ram_cache_mb = 0;     // Tier-2 RAM expert cache (DeepSeek-V4.1, 0 = auto)
    bool ram_cache_set = false;
    size_t engram_cache_mb = 0;  // Engram hot-row RAM cache (DeepSeek-V4.1, 0 = auto)
    bool force_file_io = false;  // force file-backed expert/engram reads even on mmapped shards
    float temperature = 1.0f, top_p = 0.95f;
    int top_k = 20;
    uint64_t seed = 0;
    bool think = true;
    bool greedy = false;
    bool no_pin = false;
    int hybrid = -1;
    bool keep_think = false;
    bool drop_think = false;
    int draft = 3;  // tokens drafted per pass with the MTP head (GGUF + vulkan), 0 = off
    std::string mtp_path;
    bool hide_think = false;
    bool no_stats = false;
    bool pipe = false;
    bool stream = false;         // pipe mode: write {"delta":...} lines while generating
    std::string interrupt_file;  // pipe mode: generation stops when this file appears
    // Qwen4 chat format (chosen from the GGUF's own template): the system turn always opens with the reasoning
    // effort and carries the tool list; tool results are turns of their own.
    std::string effort = "high";  // xhigh | high | low (thinking off renders as "off")
    std::string tools;            // the rendered "# Tools ..." block, Qwen4 format only
};

void usage() {
    std::printf(
        "usage: qwen [options]\n"
        "  --model PATH         directory of *.gguf shards (or one .gguf file), or an FP8 safetensors model\n"
        "                       directory (default models/Qwen3.8-Flash-Next-GGUF/UD-Q4_K_XL)\n"
        "  --backend cpu|vulkan|cuda  inference backend (default cpu)\n"
        "  -p, --prompt TEXT    single prompt, then exit (otherwise interactive chat)\n"
        "  -f, --prompt-file F  read the single prompt from a file\n"
        "  --system TEXT        system prompt\n"
        "  --no-think           disable thinking mode\n"
        "  --effort E           reasoning effort xhigh|high|low (Qwen4 chat format only; default high)\n"
        "  --hide-think         don't print the reasoning, show thinking... (a dot every 2s) instead (/think toggles)\n"
        "  --keep-think         keep earlier turns' reasoning in the history\n"
        "  --drop-think         drop it (default: what the model's chat template does: keep for\n"
        "                       Qwen3.8-Flash-Next, drop for Qwen3.5/3.6)\n"
        "  -n N                 max new tokens per reply (default 4096)\n"
        "  --ctx N              context length (default 262144 for the GGUF model, 32768 for FP8)\n"
        "  --temp T --top-k K --top-p P --seed S --greedy\n"
        "  --threads N          CPU threads (default: all)\n"
        "  --expert-cache MB    GPU expert cache size (vulkan, default: auto)\n"
        "  --ram-cache MB       Tier-2 RAM expert cache size (deepseek41, default: auto)\n"
        "  --engram-cache MB    Engram hot-row RAM cache size (deepseek41, default: 512)\n"
        "  --draft N            tokens drafted per pass by the MTP draft head (GGUF model on vulkan, default 3,\n"
        "                       0 = off); uses the embedded head or an mtp-*.gguf above the model directory\n"
        "  --mtp FILE           use this draft head GGUF instead\n"
        "  --pipe               serve chat turns over stdin/stdout, one JSON object per line (see sicode/README.md)\n"
        "  --tokenize TEXT      print token ids and exit\n"
        "  --eval IDS           comma-separated ids or @FILE of ids: print final top-10 logits\n"
        "  --eval-logits FILE   write float32 logits predicting each of the --eval-split suffix tokens\n");
}

#ifdef _WIN32
bool read_line(std::string& out) {
    HANDLE h = GetStdHandle(STD_INPUT_HANDLE);
    DWORD mode;
    if (!GetConsoleMode(h, &mode)) return (bool)std::getline(std::cin, out);
    std::wstring w;
    wchar_t buf[1024];
    for (;;) {
        DWORD n = 0;
        if (!ReadConsoleW(h, buf, 1024, &n, nullptr) || n == 0) return false;
        w.append(buf, n);
        if (!w.empty() && w.back() == L'\n') break;
    }
    while (!w.empty() && (w.back() == L'\n' || w.back() == L'\r')) w.pop_back();
    int len = WideCharToMultiByte(CP_UTF8, 0, w.data(), (int)w.size(), nullptr, 0, nullptr, nullptr);
    out.assign(len, '\0');
    WideCharToMultiByte(CP_UTF8, 0, w.data(), (int)w.size(), out.data(), len, nullptr, nullptr);
    return true;
}
#else
bool read_line(std::string& out) { return (bool)std::getline(std::cin, out); }
#endif

class Sampler {
public:
    explicit Sampler(const Options& o) : o_(o), rng_(o.seed ? o.seed : std::random_device{}()) {}
    int sample(const float* logits, int vocab) {
        if (o_.greedy || o_.temperature <= 0) return (int)(std::max_element(logits, logits + vocab) - logits);
        const int k = std::min(o_.top_k > 0 ? o_.top_k : vocab, vocab);
        idx_.resize(vocab);
        for (int i = 0; i < vocab; i++) idx_[i] = i;
        std::partial_sort(idx_.begin(), idx_.begin() + k, idx_.end(), [&](int a, int b) { return logits[a] > logits[b]; });
        std::vector<double> p(k);
        double sum = 0;
        for (int i = 0; i < k; i++) { p[i] = std::exp((logits[idx_[i]] - logits[idx_[0]]) / o_.temperature); sum += p[i]; }
        double cum = 0;
        int cut = k;
        for (int i = 0; i < k; i++) {
            cum += p[i] / sum;
            if (cum >= o_.top_p) { cut = i + 1; break; }
        }
        std::discrete_distribution<int> dist(p.begin(), p.begin() + cut);
        return idx_[dist(rng_)];
    }

private:
    const Options& o_;
    std::mt19937_64 rng_;
    std::vector<int> idx_;
};

// Prints token bytes as they come, holding back incomplete UTF-8 sequences.
class Streamer {
public:
    void put(const std::string& bytes) {
        pending_ += bytes;
        size_t ok = complete_prefix(pending_);
        if (ok) {
            std::fwrite(pending_.data(), 1, ok, stdout);
            std::fflush(stdout);
            pending_.erase(0, ok);
        }
    }
    void flush() {
        std::fwrite(pending_.data(), 1, pending_.size(), stdout);
        std::fflush(stdout);
        pending_.clear();
    }

    // Length of the longest prefix of s that does not end inside a UTF-8 sequence.
    static size_t complete_prefix(const std::string& s) {
        size_t n = s.size(), i = n;
        // walk back over at most 3 continuation bytes to find the last lead byte
        size_t back = 0;
        while (i > 0 && back < 4 && ((uint8_t)s[i - 1] & 0xC0) == 0x80) { i--; back++; }
        if (i == 0) return back >= 4 ? n : 0;
        uint8_t lead = (uint8_t)s[i - 1];
        size_t need = lead < 0x80 ? 1 : (lead >> 5) == 6 ? 2 : (lead >> 4) == 14 ? 3 : (lead >> 3) == 30 ? 4 : 1;
        return (n - (i - 1) >= need) ? n : i - 1;
    }

private:
    std::string pending_;
};

// A JSON string literal. Bytes >= 0x80 pass through (the text is UTF-8).
std::string json_quote(const std::string& s) {
    std::string r = "\"";
    for (unsigned char c : s) {
        if (c == '"') r += "\\\"";
        else if (c == '\\') r += "\\\\";
        else if (c == '\n') r += "\\n";
        else if (c == '\r') r += "\\r";
        else if (c == '\t') r += "\\t";
        else if (c < 0x20) { char b[8]; std::snprintf(b, sizeof b, "\\u%04x", c); r += b; }
        else r += (char)c;
    }
    return r + "\"";
}

struct Turn {
    std::string text;  // everything generated, reasoning included
    int n_gen = 0;
    size_t n_prefill = 0;
    bool ended = false;  // the model closed its turn (false: token limit or context full)
    double prefill_s = 0, gen_s = 0;
    bool interrupted = false;
};

}  // namespace

int main(int argc, char** argv) {
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8);
#endif
    Options o;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", a.c_str()); std::exit(1); }
            return argv[++i];
        };
        if (a == "--model") o.model_dir = next();
        else if (a == "--backend") o.backend = next();
        else if (a == "-p" || a == "--prompt") o.prompt = next();
        else if (a == "-f" || a == "--prompt-file") {
            std::ifstream f(next(), std::ios::binary);
            if (!f) { std::fprintf(stderr, "cannot read prompt file\n"); return 1; }
            o.prompt.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
        }
        else if (a == "--system") o.system = next();
        else if (a == "--no-think") o.think = false;
        else if (a == "--effort") o.effort = next();
        else if (a == "--keep-think") o.keep_think = true;
        else if (a == "--drop-think") o.drop_think = true;
        else if (a == "--hide-think") o.hide_think = true;
        else if (a == "-n") o.max_new = std::stoi(next());
        else if (a == "--ctx") o.max_ctx = std::stoi(next());
        else if (a == "--temp") o.temperature = std::stof(next());
        else if (a == "--top-k") o.top_k = std::stoi(next());
        else if (a == "--top-p") o.top_p = std::stof(next());
        else if (a == "--seed") o.seed = std::stoull(next());
        else if (a == "--greedy") o.greedy = true;
        else if (a == "--threads") o.threads = std::stoi(next());
        else if (a == "--expert-cache") { o.expert_cache_mb = std::stoull(next()); o.expert_cache_set = true; }
        else if (a == "--ram-cache") { o.ram_cache_mb = std::stoull(next()); o.ram_cache_set = true; }
        else if (a == "--engram-cache") o.engram_cache_mb = std::stoull(next());
        else if (a == "--force-file-io") o.force_file_io = true;
        else if (a == "--draft") o.draft = std::stoi(next());
        else if (a == "--mtp") o.mtp_path = next();
        else if (a == "--no-pin") o.no_pin = true;
        else if (a == "--hybrid") o.hybrid = 1;
        else if (a == "--no-hybrid") o.hybrid = 0;
        else if (a == "--no-stats") o.no_stats = true;
        else if (a == "--pipe") o.pipe = true;
        else if (a == "--tokenize") o.tokenize = next();
        else if (a == "--tokenize-file") o.tokenize_file = next();
        else if (a == "--eval-logits") o.eval_logits = next();
        else if (a == "--eval") o.eval_ids = next();
        else if (a == "--eval-split") o.eval_split = std::stoi(next());
        else if (a == "-h" || a == "--help") { usage(); return 0; }
        else { std::fprintf(stderr, "unknown option %s\n", a.c_str()); usage(); return 1; }
    }

    try {
        // A GGUF (file or directory of shards) selects qwen4exp or deepseek41; otherwise FP8 safetensors.
        std::unique_ptr<Gguf> gguf;
        std::string gguf_arch;
        if (Gguf::is_gguf_path(o.model_dir)) {
            gguf_arch = Gguf::peek_architecture(o.model_dir);
            // DeepSeek-V4.1 UD-Q4_K_XL is 507 GB across 9 shards: keep shards > 16 GB file-backed
            // (non-mmapped) so Shards 2-8 stream via parallel NVMe handles without 507 GB working-set bloat.
            const size_t mmap_limit = (gguf_arch == "deepseek41") ? (16ULL << 30) : 0;
            gguf = std::make_unique<Gguf>(o.model_dir, mmap_limit);
            if (gguf_arch.empty()) gguf_arch = gguf->kv_str("general.architecture");
        }
        const bool is_ds41 = (gguf_arch == "deepseek41");
        const std::string state_dir = gguf ? gguf->dir() : o.model_dir;
        // Qwen3.8 preserves reasoning across turns by default; DeepSeek-V4.1 drops prior thinking by default.
        if (gguf && !is_ds41) o.keep_think = true;
        if (o.drop_think) o.keep_think = false;
        Tokenizer tok;
        if (gguf)
            tok.load_gguf(gguf->kv("tokenizer.ggml.tokens").strs, gguf->kv("tokenizer.ggml.token_type").ints,
                          gguf->kv("tokenizer.ggml.merges").strs);
        else
            tok.load(o.model_dir);
        if (!o.tokenize.empty()) {
            for (int id : tok.encode(o.tokenize)) std::printf("%d ", id);
            std::printf("\n");
            return 0;
        }
        if (!o.tokenize_file.empty()) {  // JSON array of strings -> one line of ids per string
            std::ifstream f(o.tokenize_file, std::ios::binary);
            std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
            for (auto& v : json::parse(text).arr) {
                for (int id : tok.encode(v.as_str())) std::printf("%d ", id);
                std::printf("\n");
            }
            return 0;
        }

        auto t0 = std::chrono::steady_clock::now();
        // The configs and weight views must outlive the backend, which keeps references to them.
        Config fcfg;
        ModelWeights fw;
        std::unique_ptr<SafeTensors> st;
        std::unique_ptr<Gguf> mtp;
        Q4Config qcfg;
        Q4Weights qw;
        Ds41Config dcfg;
        Ds41Weights dw;
        struct { int vocab = 0, n_layers = 0; size_t n_tensors = 0; std::vector<int> eos_ids; } cfg;
        std::unique_ptr<Backend> be;
        if (gguf && is_ds41) {
            gguf->check_complete();
            dcfg = Ds41Config::load(*gguf);
            dw.load(*gguf, dcfg);
            cfg = {dcfg.vocab, dcfg.n_layers, gguf->count(), dcfg.eos_ids};
            const int ctx = o.max_ctx ? o.max_ctx : 65536;
            Ds41Options dop;
            dop.ram_cache_mb = o.ram_cache_mb;
            dop.ram_cache_set = o.ram_cache_set;
            dop.engram_cache_mb = o.engram_cache_mb;
            dop.force_file_io = o.force_file_io;
            dop.vk.expert_cache_mb = o.expert_cache_mb;
            dop.vk.expert_cache_set = o.expert_cache_set;
            dop.vk.stats_path = o.no_stats ? "" : state_dir + "/expert_usage.bin";
            dop.vk.pin_experts = !o.no_pin;
            dop.vk.hybrid = o.hybrid;
            dop.vk.threads = o.threads;
            if (o.backend == "cpu") be = make_ds41_cpu_backend(dcfg, dw, ctx, o.threads, dop);
#ifdef QW_VULKAN
            else if (o.backend == "vulkan" || o.backend == "vk")
                be = make_ds41_vulkan_backend(dcfg, dw, ctx, dop);
#endif
            else throw std::runtime_error("unknown/unavailable backend for deepseek41: " + o.backend);
        } else if (gguf) {
            gguf->check_complete();
            qcfg = Q4Config::load(*gguf);
            qw.load(*gguf, qcfg);
            // Prefer an explicit draft head, then an embedded block, then the Hugging Face sidecar layout.
            if (o.draft > 0 && o.backend != "cpu") {
                namespace fs = std::filesystem;
                std::string mp = o.mtp_path;
                std::error_code ec;
                const fs::path up = fs::path(gguf->dir()).parent_path();
                for (const fs::path& d : {up, up / "MTP"}) {  // Qwen4-35B-A3B's repository keeps it in MTP/
                    if (!mp.empty() || qcfg.embedded_mtp) break;
                    for (auto& e : fs::directory_iterator(d, ec)) {
                        const std::string n = e.path().filename().string();
                        if (n.rfind("mtp-", 0) == 0 && e.path().extension() == ".gguf") mp = e.path().string();
                    }
                }
                if (!mp.empty()) {
                    mtp = std::make_unique<Gguf>(mp);
                    qw.load_mtp(*mtp, qcfg);
                } else if (Q4Weights::has_mtp_block(*gguf, qcfg)) {  // the draft block inside the model's own file
                    qw.load_mtp(*gguf, qcfg);
                } else {
                    std::fprintf(stderr, "[no mtp-*.gguf draft head found: speculative decoding is off]\n");
                }
            }
            cfg = {qcfg.vocab, qcfg.n_layers, gguf->count(), qcfg.eos_ids};
            const int ctx = o.max_ctx ? o.max_ctx : 262144;
            if (o.backend == "cpu") be = make_qwen4_cpu_backend(qcfg, qw, ctx, o.threads);
#ifdef QW_VULKAN
            else if (o.backend == "vulkan" || o.backend == "vk") {
                VulkanOptions vo;
                vo.expert_cache_mb = o.expert_cache_mb;
                vo.stats_path = o.no_stats ? "" : state_dir + "/expert_usage.bin";
                vo.pin_experts = !o.no_pin;
                vo.hybrid = o.hybrid;
                vo.expert_cache_set = o.expert_cache_set;
                vo.threads = o.threads;
                vo.draft = o.draft;
                be = make_qwen4_vulkan_backend(qcfg, qw, ctx, vo);
            }
#endif
#ifdef QW_CUDA
            else if (o.backend == "cuda" || o.backend == "cu") {
                VulkanOptions vo;
                vo.expert_cache_mb = o.expert_cache_mb;
                vo.stats_path = o.no_stats ? "" : state_dir + "/expert_usage.bin";
                vo.pin_experts = !o.no_pin;
                vo.hybrid = o.hybrid;
                vo.expert_cache_set = o.expert_cache_set;
                vo.threads = o.threads;
                vo.draft = o.draft;
                be = make_qwen4_cuda_backend(qcfg, qw, ctx, vo);
            }
#endif
            else throw std::runtime_error("unknown/unavailable backend: " + o.backend);
        } else {
            fcfg = Config::load(o.model_dir);
            st = std::make_unique<SafeTensors>(o.model_dir);
            fw.load(*st, fcfg);
            cfg = {fcfg.vocab, fcfg.n_layers, st->count(), fcfg.eos_ids};
            const int ctx = o.max_ctx ? o.max_ctx : 32768;
            if (o.backend == "cpu") be = make_cpu_backend(fcfg, fw, ctx, o.threads);
#ifdef QW_VULKAN
            else if (o.backend == "vulkan" || o.backend == "vk") {
                VulkanOptions vo;
                vo.expert_cache_mb = o.expert_cache_mb;
                vo.stats_path = o.no_stats ? "" : state_dir + "/expert_usage.bin";
                vo.pin_experts = !o.no_pin;
                vo.hybrid = o.hybrid;
                be = make_vulkan_backend(fcfg, fw, ctx, vo);
            }
#endif
            else throw std::runtime_error("unknown/unavailable backend: " + o.backend);
        }
        double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "[%s backend, %d layers, %zu tensors, ready in %.1fs]\n", be->name(), cfg.n_layers,
                     cfg.n_tensors, load_s);

        std::vector<float> logits(cfg.vocab);

        if (!o.eval_logits.empty() && (o.eval_ids.empty() || o.eval_split < 1))
            throw std::runtime_error("--eval-logits requires --eval IDS and a positive --eval-split");
        if (!o.eval_ids.empty()) {
            if (o.eval_ids.front() == '@') {
                std::ifstream input(o.eval_ids.substr(1));
                if (!input) throw std::runtime_error("could not open the --eval token file");
                o.eval_ids.assign(std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>());
                if (o.eval_ids.empty()) throw std::runtime_error("empty --eval token file");
            }
            std::replace(o.eval_ids.begin(), o.eval_ids.end(), ',', ' ');
            std::istringstream tokens(o.eval_ids);
            std::vector<int> ids;
            for (int id; tokens >> id;) {
                if (id < 0 || id >= cfg.vocab) throw std::runtime_error("token outside vocabulary in --eval");
                ids.push_back(id);
            }
            if (ids.empty() || !tokens.eof()) throw std::runtime_error("invalid token list in --eval");
            // prefill all but the last `eval_split` tokens, then feed those one at a time (decode path)
            if (o.eval_split < 0) throw std::runtime_error("--eval-split must be nonnegative");
            const int split = std::min<int>(o.eval_split, (int)ids.size() - 1);
            be->forward(ids.data(), (int)ids.size() - split, logits.data());
            std::ofstream dump;
            if (!o.eval_logits.empty()) {
                if (!split) throw std::runtime_error("--eval-logits requires at least two input tokens");
                dump.exceptions(std::ios::failbit | std::ios::badbit);
                dump.open(o.eval_logits, std::ios::binary);
            }
            for (int i = (int)ids.size() - split; i < (int)ids.size(); i++) {
                if (dump.is_open()) dump.write(reinterpret_cast<const char*>(logits.data()), cfg.vocab * sizeof(float));
                be->forward(&ids[i], 1, logits.data());
            }
            if (dump.is_open()) dump.close();
            std::vector<int> idx(cfg.vocab);
            for (int i = 0; i < cfg.vocab; i++) idx[i] = i;
            std::partial_sort(idx.begin(), idx.begin() + 10, idx.end(), [&](int a, int b) { return logits[a] > logits[b]; });
            for (int i = 0; i < 10; i++) std::printf("%d %.4f\n", idx[i], logits[idx[i]]);
            std::fflush(stdout);
            return 0;
        }

        Sampler sampler(o);
        const bool fmt_ds41 = is_ds41;
        const int im_end = fmt_ds41 ? tok.token_id("<｜end▁of▁sentence｜>") : tok.token_id("<|im_end|>");
        // Qwen4 chat template: "<think>" without a newline opens the reply, "<think></think>" when thinking is off,
        // and the system turn starts with "Reasoning effort is set to ...".
        bool fmt_q4 = false;
        if (gguf && !fmt_ds41)
            if (const GValue* t = gguf->find_kv("tokenizer.chat_template"); t && t->kind == GValue::Str)
                fmt_q4 = t->str.find("'Reasoning effort is set to ' + effort") != std::string::npos;
        if (fmt_ds41) std::fprintf(stderr, "[chat format: DeepSeek-V4.1]\n");
        else if (fmt_q4) std::fprintf(stderr, "[chat format: Qwen4]\n");
        std::vector<std::string> tool_results;  // pipe mode: tool turns to send before the next reply
        auto is_eos = [&](int id) { return std::find(cfg.eos_ids.begin(), cfg.eos_ids.end(), id) != cfg.eos_ids.end(); };
        auto ds41_effort_budget = [&](const std::string& e) -> std::string {
            if (e == "low" || e == "minimal") return "50";
            if (e == "max") return "100";
            return "75";
        };

        // One chat turn. The history is kept in the form the official chat template renders it: earlier
        // assistant turns appear without their <think> block. The recurrent state is snapshotted right after
        // the assistant header; once the reply is done we roll back to it and feed only the final answer.
        // `quiet` prints nothing to stdout (the pipe mode returns the text instead).
        auto run_turn = [&](const std::string& msg, bool first, bool quiet = false) -> Turn {
            std::string head;
            if (fmt_ds41) {
                if (first) {
                    head += "<｜begin▁of▁sentence｜>";
                    if (o.think || !o.system.empty() || !o.tools.empty()) {
                        head += "<｜System｜>";
                        if (o.think)
                            head += "Reasoning Effort: " + ds41_effort_budget(o.effort) +
                                    " (range 1-100, the higher the value, the more thorough the reasoning)\n\n";
                        head += o.system;
                        if (!o.tools.empty()) head += (o.system.empty() ? "" : "\n\n") + o.tools;
                    }
                }
                head += "<｜User｜>";
                bool any_u = false;
                for (const std::string& r : tool_results) {
                    if (any_u) head += "\n\n";
                    head += "<tool_result>" + r + "</tool_result>";
                    any_u = true;
                }
                if (!msg.empty() || !any_u) {
                    if (any_u) head += "\n\n";
                    head += msg;
                }
                head += "<｜Assistant｜>";
            } else {
                if (!first) head += "\n";  // newline after the previous <|im_end|>
                if (fmt_q4) {
                    if (first) {
                        head += "<|im_start|>system\nReasoning effort is set to " + (o.think ? o.effort : std::string("off")) + ".";
                        if (!o.tools.empty()) head += "\n\n" + o.tools;
                        head += "<|im_end|>\n";
                        if (!o.system.empty()) head += "<|im_start|>system\n" + o.system + "<|im_end|>\n";
                    }
                    for (const std::string& r : tool_results) head += "<|im_start|>tool\n" + r + "\n<|im_end|>\n";
                    if (tool_results.empty() || !msg.empty()) head += "<|im_start|>user\n" + msg + "<|im_end|>\n";
                } else {
                    if (first && !o.system.empty()) head += "<|im_start|>system\n" + o.system + (o.tools.empty() ? "" : "\n\n" + o.tools) + "<|im_end|>\n";
                    std::string user = msg;
                    for (const std::string& r : tool_results) user += (user.empty() ? "" : "\n") + ("<tool_response>\n" + r + "\n</tool_response>");
                    head += "<|im_start|>user\n" + user + "<|im_end|>\n";
                }
                head += "<|im_start|>assistant\n";
            }
            tool_results.clear();
            std::vector<int> ids = tok.encode(head);
            const std::vector<int> gen_prompt = tok.encode(
                fmt_ds41 ? (o.think ? "<think>" : "</think>")
                         : (fmt_q4 ? (o.think ? "<think>" : "<think></think>")
                                   : (o.think ? "<think>\n" : "<think>\n\n</think>\n\n")));
            if (be->pos() + (int)(ids.size() + gen_prompt.size()) >= be->max_ctx()) throw std::runtime_error("context full");

            auto ts = std::chrono::steady_clock::now();
            be->forward(ids.data(), (int)ids.size(), gen_prompt.empty() ? logits.data() : nullptr);
            if (!o.keep_think) be->save_state();
            if (!gen_prompt.empty()) be->forward(gen_prompt.data(), (int)gen_prompt.size(), logits.data());
            const size_t n_prefill = ids.size() + gen_prompt.size();
            double prefill_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - ts).count();
            // With hide_think, reasoning is not printed: "thinking" gets a dot every 2 seconds until </think>.
            bool hiding = o.think && o.hide_think && !quiet;
            if (o.think && !hiding && !quiet) std::printf("<think>\n");
            int dots = 0;
            bool skip_nl = false;
            auto last_dot = std::chrono::steady_clock::now();
            if (hiding) { std::printf("thinking"); std::fflush(stdout); }

            Streamer out;
            std::string text;  // generated bytes (excluding the EOS token)
            int n_gen = 0, n_passes = 0, n_drafted = 0;
            const char* suffix_option = std::getenv("QW_SUFFIX_DRAFT");
            const bool use_suffix = be->max_draft() > 0 && suffix_option && std::atoi(suffix_option) != 0;
            std::vector<int> history;
            if (use_suffix) {
                history.assign(ids.end() - std::min<size_t>(ids.size(), 4096), ids.end());
                history.insert(history.end(), gen_prompt.begin(), gen_prompt.end());
            }
            int suffix_windows = 0, suffix_accepted = 0;
            bool ended = false, interrupted = false;
            std::string spend;  // streamed bytes waiting for the rest of a UTF-8 sequence
            std::vector<float> all_logits;
            double t_draft = 0, t_verify = 0, t_accept = 0;  // seconds per stage of the speculative passes
            auto tg = std::chrono::steady_clock::now();
            // prints one generated token
            auto emit = [&](int id) {
                if (use_suffix) history.push_back(id);
                const std::string piece = tok.decode(id);
                text += piece;
                if (quiet) {
                    if (o.stream) {
                        spend += piece;
                        const size_t ok = Streamer::complete_prefix(spend);
                        if (ok) {
                            const std::string line = "{\"delta\":" + json_quote(spend.substr(0, ok)) + "}\n";
                            std::fwrite(line.data(), 1, line.size(), stdout);
                            std::fflush(stdout);
                            spend.erase(0, ok);
                        }
                    }
                    return;
                }
                if (!hiding) {
                    if (skip_nl) {  // drop the newlines between </think> and the answer
                        const size_t b = piece.find_first_not_of('\n');
                        if (b != std::string::npos) {
                            skip_nl = false;
                            out.put(piece.substr(b));
                        }
                    } else {
                        out.put(piece);
                    }
                } else {
                    const size_t p = text.find("</think>");
                    if (p != std::string::npos) {
                        hiding = false;
                        std::printf("\r%*s\r", 8 + dots, "");  // clear the "thinking..." line
                        std::string answer = text.substr(p + 8);
                        const size_t b = answer.find_first_not_of('\n');
                        if (b == std::string::npos) skip_nl = true;
                        else out.put(answer.substr(b));
                    } else if (std::chrono::steady_clock::now() - last_dot >= std::chrono::seconds(2)) {
                        last_dot = std::chrono::steady_clock::now();
                        dots++;
                        std::printf(".");
                        std::fflush(stdout);
                    }
                }
            };
            // `next` is always a token sampled from the model's own distribution at the current position. With a
            // draft head, the tokens it proposes after `next` are fed in the same pass; each one is kept exactly
            // when it equals the token sampled from the model's logits at its position, so the output is
            // distributed as without drafting.
            std::vector<int> seq(be->max_draft() + 1);
            std::vector<int> winners(seq.size());
            const bool greedy = o.greedy || o.temperature <= 0;
            int next = sampler.sample(logits.data(), cfg.vocab);
            while (n_gen < o.max_new) {
                if (is_eos(next)) { ended = next == im_end; break; }
                if (!o.interrupt_file.empty() && std::filesystem::exists(o.interrupt_file)) { interrupted = true; break; }
                emit(next);
                n_gen++;
                if (be->pos() + 2 >= be->max_ctx()) { if (!quiet) std::printf("\n[context full]"); break; }
                seq[0] = next;
                const int room = std::min(o.max_new - n_gen, be->max_ctx() - be->pos() - 3);
                auto td0 = std::chrono::steady_clock::now();
                const int limit = std::min(be->max_draft(), room);
                const int from_suffix = use_suffix && limit > 0 ? suffix_draft(history, limit, seq.data() + 1) : 0;
                const int nd = from_suffix ? from_suffix : limit > 0 ? be->draft(next, limit, seq.data() + 1) : 0;
                auto td1 = std::chrono::steady_clock::now();
                t_draft += std::chrono::duration<double>(td1 - td0).count();
                if (nd == 0) {
                    if (!(greedy && be->try_forward_greedy(next, next))) {
                        be->forward(&next, 1, logits.data());
                        next = sampler.sample(logits.data(), cfg.vocab);
                    }
                    continue;
                }
                n_passes++;
                const bool reduced = greedy &&
                    be->try_verify_greedy(seq.data(), nd + 1, winners.data());
                if (!reduced) {
                    all_logits.resize((size_t)(nd + 1) * cfg.vocab);
                    be->forward_all(seq.data(), nd + 1, all_logits.data());
                }
                auto td2 = std::chrono::steady_clock::now();
                t_verify += std::chrono::duration<double>(td2 - td1).count();
                int keep = 1;
                for (;; keep++) {
                    next = reduced ? winners[keep - 1] : sampler.sample(&all_logits[(size_t)(keep - 1) * cfg.vocab], cfg.vocab);
                    if (keep > nd || next != seq[keep] || is_eos(next)) break;
                    emit(next);
                    n_gen++;
                    n_drafted++;
                }
                be->accept(keep);
                if (from_suffix) {
                    ++suffix_windows;
                    suffix_accepted += keep - 1;
                }
                t_accept += std::chrono::duration<double>(std::chrono::steady_clock::now() - td2).count();
            }
            if (hiding) std::printf("\n[reasoning did not finish within %d tokens; raise -n]", o.max_new);
            if (!quiet) out.flush();
            double gen_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tg).count();

            if (o.keep_think) {
                // history keeps the reasoning; just close the turn if the model did not
                if (!ended) be->forward(&im_end, 1, logits.data());
            } else {
                std::string content = text;
                size_t p = content.rfind("</think>");
                if (p != std::string::npos) content = content.substr(p + 8);
                else if (o.think) content.clear();  // reasoning never finished: no answer to keep
                size_t b = content.find_first_not_of("\n");
                content = b == std::string::npos ? "" : content.substr(b);
                while (!content.empty() && std::isspace((unsigned char)content.back())) content.pop_back();
                be->restore_state();
                const std::string end_tok = fmt_ds41 ? "</think>" + content + "<｜end▁of▁sentence｜>"
                                                     : content + "<|im_end|>";
                std::vector<int> tail = tok.encode(end_tok);
                be->forward(tail.data(), (int)tail.size(), logits.data());
            }
            std::fprintf(stderr, "\n[prefill %zu tok %.1f tok/s | gen %d tok %.2f tok/s | ctx %d", n_prefill,
                         n_prefill / prefill_s, n_gen, n_gen / std::max(gen_s, 1e-9), be->pos());
            if (n_passes) std::fprintf(stderr, " | %d of %d tokens from accepted drafts, %d draft passes", n_drafted, n_gen, n_passes);
            if (suffix_windows) std::fprintf(stderr, " | %d suffix tokens accepted in %d windows", suffix_accepted, suffix_windows);
            if (n_passes && std::getenv("QW_PROFILE")) std::fprintf(stderr, " (draft %.2fs, verify %.2fs, accept %.2fs)", t_draft, t_verify, t_accept);
            std::fprintf(stderr, "]\n");
            return {text, n_gen, n_prefill, ended, prefill_s, gen_s, interrupted};
        };

        if (!o.prompt.empty()) {
            run_turn(o.prompt, true);
            return 0;
        }
        if (o.pipe) {
            // One request per stdin line, one reply per stdout line. {"op":"reset"} clears the conversation;
            // {"user":TEXT, "system":TEXT, "max_tokens":N, "think":BOOL, "stream":BOOL, "interrupt_file":PATH}
            // appends a user turn and generates the reply (system only counts on the first turn after a reset).
            // Optional: "tool_results":[TEXT...] (tool turns in the Qwen4 format, <tool_response> blocks of the user
            // turn otherwise; "user" may then be left out), "tools":TEXT (the tool list, put into the system turn),
            // "effort":"xhigh"|"high"|"low" (Qwen4 format).
            // With stream, {"delta":TEXT} lines precede the reply; generation stops early once interrupt_file exists.
            std::printf("{\"ready\":true,\"ctx\":%d,\"chat_format\":\"%s\"}\n", be->max_ctx(),
                        fmt_ds41 ? "deepseek41" : (fmt_q4 ? "qwen4" : "qwen3.8"));
            std::fflush(stdout);
            const Options base = o;
            bool first = true;
            std::string line;
            while (std::getline(std::cin, line)) {
                if (!line.empty() && line.back() == '\r') line.pop_back();
                if (line.empty()) continue;
                std::string reply;
                try {
                    const json::Value req = json::parse(line);
                    const json::Value* op = req.find("op");
                    if (op && op->as_str() == "reset") {
                        be->reset();
                        first = true;
                        reply = "{\"ok\":true}";
                    } else {
                        const json::Value* sys = req.find("system");
                        const json::Value* th = req.find("think");
                        o.system = sys ? sys->as_str() : base.system;
                        o.think = th ? th->b : base.think;
                        o.max_new = (int)req.get_int("max_tokens", base.max_new);
                        const json::Value* stm = req.find("stream");
                        const json::Value* intr = req.find("interrupt_file");
                        o.stream = stm && stm->b;
                        o.interrupt_file = intr ? intr->as_str() : "";
                        const json::Value* eff = req.find("effort");
                        const json::Value* tls = req.find("tools");
                        o.effort = eff ? eff->as_str() : base.effort;
                        o.tools = tls ? tls->as_str() : base.tools;
                        tool_results.clear();
                        if (const json::Value* tr = req.find("tool_results"))
                            for (const json::Value& v : tr->arr) tool_results.push_back(v.as_str());
                        const json::Value* usr = req.find("user");
                        const Turn t = run_turn(usr ? usr->as_str() : std::string(), first, true);
                        first = false;
                        char num[512];
                        Backend::CacheStats cs;  // all zero for a backend without an expert cache
                        be->cache_stats(cs);
                        std::snprintf(num, sizeof num, ",\"finished\":%s,\"interrupted\":%s,\"gen_tokens\":%d,\"prefill_tokens\":%zu,"
                                      "\"gen_tps\":%.2f,\"prefill_tps\":%.1f,\"ctx_used\":%d,\"ctx\":%d,"
                                      "\"expert_hits\":%llu,\"expert_misses\":%llu,\"experts_cached\":%llu,\"experts\":%llu}",
                                      t.ended ? "true" : "false", t.interrupted ? "true" : "false", t.n_gen, t.n_prefill, t.n_gen / std::max(t.gen_s, 1e-9),
                                      t.n_prefill / std::max(t.prefill_s, 1e-9), be->pos(), be->max_ctx(),
                                      cs.hits, cs.misses, cs.cached, cs.experts);
                        reply = "{\"text\":" + json_quote(t.text) + num;
                    }
                } catch (const std::exception& e) {
                    reply = "{\"error\":" + json_quote(e.what()) + "}";
                }
                std::fwrite(reply.data(), 1, reply.size(), stdout);
                std::fputc('\n', stdout);
                std::fflush(stdout);
            }
            return 0;
        }
        std::printf("Interactive chat. Commands: /reset, /think (show/hide reasoning), /exit\n");
        bool first = true;
        for (;;) {
            std::printf("\n> ");
            std::fflush(stdout);
            std::string line;
            if (!read_line(line) || line == "/exit") break;
            if (line.empty()) continue;
            if (line == "/reset") { be->reset(); first = true; std::printf("[reset]\n"); continue; }
            if (line == "/think") {
                o.hide_think = !o.hide_think;
                std::printf("[reasoning %s]\n", o.hide_think ? "hidden" : "shown");
                continue;
            }
            run_turn(line, first);
            first = false;
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
