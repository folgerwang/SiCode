// Push constants shared by the paged KV shaders, Vulkan backend and codec verification.
#pragma once
#include <cstdint>

namespace vkc {

struct PcQkRopePaged {
    uint64_t qg, k, v, q_out, kcache, vcache, qn, kn, rope;
    uint32_t pos, n_heads, n_kv, rope_dim;
    float eps;
    uint32_t kv_blk;
    uint64_t hkcache, hvcache, blk_table;
};

struct PcKvExpand {
    uint64_t k, v, hk, hv, table, out_k, out_v;
    uint32_t tokens, heads, page;
};

struct PcAttnPaged {
    uint64_t q, kcache, vcache, part;
    uint32_t pos, n_heads, n_kv, chunk, n_split;
    float scale;
    uint64_t hkcache, hvcache, blk_table;
    uint32_t kv_blk;
};

struct PcAttnQsaPaged {
    uint64_t q, kcache, vcache, part;
    uint32_t pos, n_heads, n_kv, chunk, n_split;
    float scale;
    uint64_t mask;
    uint32_t cr, mask_words;
    uint64_t hkcache, hvcache, blk_table;
    uint32_t kv_blk;
};

}  // namespace vkc
