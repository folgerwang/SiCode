#include <chrono>
#include <fstream>

#include "vk_common.h"
#include "vk_paged_kv.h"

// Runs the production writer and both readers on the buffers built by check_kv_codec.py.
int main(int argc, char** argv) try {
    if (argc != 4) throw std::runtime_error("usage: kv_codec_test BITS INPUT OUTPUT");
    const int bits = std::stoi(argv[1]);
    if (bits != 4 && bits != 8) throw std::runtime_error("expected 4 or 8 bits");
    std::ifstream in(argv[2], std::ios::binary);
    std::ofstream out(argv[3], std::ios::binary);
    in.exceptions(std::ios::badbit | std::ios::failbit);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    constexpr unsigned n = 19, heads = 2, queries = 4, dim = 256, page = 4, rope_dim = 64;
    vkc::Gpu gpu;
    auto input = [&](size_t size) {
        auto* b = gpu.create(size, vkc::Mem::HostUpload);
        in.read(reinterpret_cast<char*>(b->map), size);
        return b->addr;
    };
    auto output = [&](size_t size) {
        auto* b = gpu.create(size, vkc::Mem::HostRead);
        std::memset(b->map, 0xa5, size);
        return b;
    };
    auto k = input(n * heads * dim * 4), v = input(n * heads * dim * 4), kn = input(dim * 4);
    auto rope = input(n * rope_dim * 4), table = input(5 * 4), q = input(queries * dim * 4), mask = input(4);
    const size_t page_bytes = page * heads * 8 * (bits + 1) * 4;
    auto* dk = output(3 * page_bytes);
    auto* dv = output(3 * page_bytes);
    auto* hk = output(5 * page_bytes);
    auto* hv = output(5 * page_bytes);
    auto* ek = output(n * heads * dim * 2);
    auto* ev = output(n * heads * dim * 2);
    auto* dense = output(queries * (dim + 2) * 4);
    auto* sparse = output(dense->size);
    const std::string suffix = "_kv" + std::to_string(bits) + "_paged";
    const std::string write = "qk_norm_rope" + suffix, expand = "kv_expand_" + std::to_string(bits);
    const std::string read = "attention" + suffix, masked = "attention_qsa" + suffix;
    gpu.begin();
    gpu.dispatch(write.c_str(), vkc::PcQkRopePaged{0, k, v, 0, dk->addr, dv->addr, 0, kn, rope, 0, 0, heads, rope_dim,
        0, page, hk->addr, hv->addr, table}, n, heads);
    gpu.barrier();
    gpu.dispatch(expand.c_str(), vkc::PcKvExpand{dk->addr, dv->addr, hk->addr, hv->addr, table, ek->addr, ev->addr, n, heads, page}, 3, heads);
    gpu.dispatch(read.c_str(), vkc::PcAttnPaged{q, dk->addr, dv->addr, dense->addr, n-1, queries, heads, n, 1,
        1.f / 16, hk->addr, hv->addr, table, page}, 1, queries);
    gpu.dispatch(masked.c_str(), vkc::PcAttnQsaPaged{q, dk->addr, dv->addr, sparse->addr, n-1, queries, heads, n, 1,
        1.f / 16, mask, page, 1, hk->addr, hv->addr, table, page}, 1, queries);
    gpu.submit_wait();
    for (auto* b : {dk, dv, hk, hv, ek, ev, dense, sparse}) out.write(reinterpret_cast<const char*>(b->map), b->size);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
