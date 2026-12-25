#!/usr/bin/env python3
"""Generate a tiny synthetic multi-shard DeepSeek-V4.1-Flash ("deepseek41") GGUF fixture.

Exercises every mechanism of the real 748B UD-Q4_K_XL GGUF:
  - 3-shard layout: shard 1 (metadata + dense Q8_0/F32), shard 2 (MXFP4 routed MoE experts),
    shard 3 (Q8_0 multi-layer Engram table)
  - F32, Q8_0, and MXFP4 (GGML_TYPE_MXFP4 = 39) exact ggml block formats
  - mHC (4 streams, 20-iter Sinkhorn-Knopp, lagged pre-mix)
  - Multi-layer Engram at layers [1, 3] with token_map (including dead tokens = -1)
  - CSA2: layers 0-1 pure sliding window (no YaRN), layers 2-3 2:1 compressed KV (YaRN + gate),
    layers 4-5 1:1 compressed KV (YaRN + two-level candidate block selection from layer 4 -> 5)
  - MoE: 16 MXFP4 routed experts (top-4, sqrt(softplus) + bias, scale 1.5) + 1 Q8_0 shared expert,
    with SwiGLU clamp = 10.0
"""
import argparse
import math
import os
import struct
import numpy as np

# GGUF types
T_U32, T_I32, T_F32, T_BOOL, T_STR, T_ARR, T_U64 = 4, 5, 6, 7, 8, 9, 10
GGML_F32, GGML_Q8_0, GGML_MXFP4 = 0, 8, 39

KVALUES_MXFP4 = np.array([0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12], dtype=np.int8)


def e8m0_to_f32_half(e: np.ndarray) -> np.ndarray:
    e_u32 = e.astype(np.uint32)
    bits = np.where(e_u32 < 2, np.uint32(0x00200000) << e_u32, (e_u32 - 1) << 23)
    return bits.view(np.float32)


def quantize_q8_0(arr: np.ndarray) -> bytes:
    x = np.ascontiguousarray(arr, dtype=np.float32)
    assert x.shape[-1] % 32 == 0
    blocks = x.reshape(-1, 32)
    amax = np.max(np.abs(blocks), axis=1)
    d = (amax / 127.0).astype(np.float16)
    d_f32 = d.astype(np.float32)
    inv = np.where(d_f32 > 0, 1.0 / d_f32, 0.0)
    q = np.clip(np.round(blocks * inv[:, None]), -127, 127).astype(np.int8)
    out = np.empty((blocks.shape[0], 34), dtype=np.uint8)
    out[:, :2] = d.view(np.uint8).reshape(-1, 2)
    out[:, 2:] = q.view(np.uint8)
    return out.tobytes()


def quantize_mxfp4(arr: np.ndarray) -> bytes:
    """Exact ggml MXFP4 encoder matching dequantize_row_mxfp4 (lo nibbles = 0..15, hi = 16..31)."""
    x = np.ascontiguousarray(arr, dtype=np.float32)
    assert x.shape[-1] % 32 == 0
    blocks = x.reshape(-1, 32)
    nb = blocks.shape[0]

    # Pick shared E8M0 exponent so max(|x|) <= 12 * e8m0_to_f32_half(e) = 6 * 2^(e-127)
    amax = np.max(np.abs(blocks), axis=1)
    # 2^(e - 127) >= amax / 6 -> e = ceil(log2(amax / 6)) + 127
    safe = np.maximum(amax / 6.0, 2.0 ** -126)
    e = np.clip(np.ceil(np.log2(safe)).astype(np.int32) + 127, 2, 254).astype(np.uint8)
    e = np.where(amax == 0, np.uint8(0), e)
    d = e8m0_to_f32_half(e)
    inv = np.where(d > 0, 1.0 / d, 0.0)
    scaled = blocks * inv[:, None]  # target in [-12, +12]

    # Nearest codebook entry among 0..15 (prefer code 0 over 8 for zero)
    grid = KVALUES_MXFP4.astype(np.float32)
    # shape [nb, 32, 16]
    diff = np.abs(scaled[:, :, None] - grid[None, None, :])
    # discourage negative zero (code 8)
    diff[:, :, 8] += 1e-3
    codes = np.argmin(diff, axis=2).astype(np.uint8)  # [nb, 32]
    lo = codes[:, :16]
    hi = codes[:, 16:]
    qs = lo | (hi << 4)

    out = np.empty((nb, 17), dtype=np.uint8)
    out[:, 0] = e
    out[:, 1:] = qs
    return out.tobytes()


def write_str(buf: bytearray, s: str):
    b = s.encode("utf-8")
    buf += struct.pack("<Q", len(b)) + b


def add_kv(buf: bytearray, key: str, vtype: int, val):
    write_str(buf, key)
    buf += struct.pack("<I", vtype)
    if vtype == T_STR:
        write_str(buf, val)
    elif vtype == T_U32:
        buf += struct.pack("<I", int(val))
    elif vtype == T_I32:
        buf += struct.pack("<i", int(val))
    elif vtype == T_F32:
        buf += struct.pack("<f", float(val))
    elif vtype == T_BOOL:
        buf += struct.pack("<B", 1 if val else 0)
    elif vtype == T_U64:
        buf += struct.pack("<Q", int(val))
    elif vtype == T_ARR:
        et, arr = val
        buf += struct.pack("<IQ", et, len(arr))
        if et == T_STR:
            for s in arr:
                write_str(buf, s)
        elif et == T_U32:
            buf += struct.pack(f"<{len(arr)}I", *[int(v) for v in arr])
        elif et == T_I32:
            buf += struct.pack(f"<{len(arr)}i", *[int(v) for v in arr])
        elif et == T_U64:
            buf += struct.pack(f"<{len(arr)}Q", *[int(v) for v in arr])
        elif et == T_F32:
            buf += struct.pack(f"<{len(arr)}f", *[float(v) for v in arr])
        else:
            raise ValueError(et)
    else:
        raise ValueError(vtype)


def write_gguf_shard(path: str, kvs: list, tensors: list, alignment: int = 32):
    """tensors: list of (name, ggml_dims, ggml_type, raw_bytes)."""
    hdr = bytearray()
    hdr += b"GGUF"
    hdr += struct.pack("<IQQ", 3, len(tensors), len(kvs))
    for k, vt, val in kvs:
        add_kv(hdr, k, vt, val)

    offset = 0
    offsets = []
    for name, dims, gtype, raw in tensors:
        write_str(hdr, name)
        hdr += struct.pack("<I", len(dims))
        for d in dims:
            hdr += struct.pack("<Q", int(d))
        hdr += struct.pack("<IQ", gtype, offset)
        offsets.append(offset)
        pad = (alignment - (len(raw) % alignment)) % alignment
        offset += len(raw) + pad

    pad_hdr = (alignment - (len(hdr) % alignment)) % alignment
    hdr += b"\x00" * pad_hdr

    with open(path, "wb") as f:
        f.write(hdr)
        for (_, _, _, raw) in tensors:
            f.write(raw)
            pad = (alignment - (len(raw) % alignment)) % alignment
            if pad:
                f.write(b"\x00" * pad)


def generate(out_dir: str, seed: int = 42):
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(seed)

    # Compact architecture exercising every single DS41 feature
    n_layers = 6
    dim = 256
    vocab = 512
    n_heads = 8
    head_dim = 64
    rope_dim = 16
    q_lora_rank = 64
    o_groups = 4
    o_lora_rank = 32
    window_size = 6
    compress_ratios = [0, 0, 2, 2, 1, 1]
    kv_sources = [2, 4]
    idx_sources = [2, 4, 5]
    cand_src = 4
    cand_block_size = 2
    cand_topk_blocks = 3
    idx_heads = 4
    idx_dim = 32
    idx_topk = 4
    hc = 4
    hc_sinkhorn_iters = 20
    hc_eps = 1e-6
    norm_eps = 1e-20
    n_experts = 16
    top_k = 4
    moe_inter = 128
    route_scale = 1.5
    swiglu_limit = 10.0

    # Multi-layer Engram at layers [1, 3]
    engram_layers = [1, 3]
    ple_ngram = 4
    ple_per_gram = 4
    ple_dim = 32
    ple_heads = (ple_ngram - 1) * ple_per_gram  # 12
    engram_in_dim = ple_heads * ple_dim  # 384
    engram_pad_id = 2

    # Prime bucket sizes per head across both Engram layers
    primes = [
        101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151, 157,
        163, 167, 173, 179, 181, 191, 193, 197, 199, 211, 223, 227,
    ]
    offsets = []
    cur_off = 0
    for pr in primes:
        offsets.append(cur_off)
        cur_off += pr
    engram_total_rows = cur_off
    layer_multipliers = [
        76632096046245, 4839876093313, 35959672319349, 73987337458391,
        67716810739261, 51510806800915, 30921347202721, 82619226485591,
    ]
    # Token map with a few dead tokens (-1) to test blocked propagation
    token_map = [i % 400 for i in range(vocab)]
    token_map[0] = -1  # BOS is dead
    token_map[1] = -1  # EOS is dead
    token_map[7] = -1  # extra dead token in mid-sequence

    # Minimal GPT-2 byte-level tokenizer vocab (8 special tokens + all 256 single-byte tokens + filler)
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = list(bs)
    n_ext = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n_ext)
            n_ext += 1
    byte_tokens = [chr(cs[bs.index(b)]) for b in range(256)]
    tokens = ["<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>", "<｜▁pad▁｜>",
              "<｜System｜>", "<｜User｜>", "<｜Assistant｜>", "<think>", "</think>"] + byte_tokens
    for i in range(len(tokens), vocab):
        tokens.append(f"t{i}")
    token_types = [3] * 8 + [1] * (vocab - 8)
    merges = []

    def randn(shape, scale=0.08):
        return (rng.standard_normal(shape) * scale).astype(np.float32)

    shard1_tensors = []  # dense Q8_0 + F32
    shard2_tensors = []  # MXFP4 routed MoE experts
    shard3_tensors = []  # Q8_0 Engram table

    def add_f32(lst, name, arr):
        a = np.ascontiguousarray(arr, dtype=np.float32)
        dims = list(reversed(a.shape))  # ggml order
        lst.append((name, dims, GGML_F32, a.tobytes()))

    def add_q8(lst, name, arr):
        a = np.ascontiguousarray(arr, dtype=np.float32)
        dims = list(reversed(a.shape))
        lst.append((name, dims, GGML_Q8_0, quantize_q8_0(a)))

    def add_mxfp4(lst, name, arr):
        a = np.ascontiguousarray(arr, dtype=np.float32)
        dims = list(reversed(a.shape))
        lst.append((name, dims, GGML_MXFP4, quantize_mxfp4(a)))

    # Global tensors
    add_q8(shard1_tensors, "token_embd.weight", randn((vocab, dim), 0.25))
    add_f32(shard1_tensors, "output_norm.weight", 1.0 + randn((dim,), 0.05))
    add_q8(shard1_tensors, "output.weight", randn((vocab, dim), 0.10))

    # Engram table in shard 3
    add_q8(shard3_tensors, "per_layer_token_embd.weight", randn((engram_total_rows, ple_dim), 0.2))

    # Per-layer tensors
    for l in range(n_layers):
        b = f"blk.{l}."
        mix_dim = (2 + hc) * hc
        hc_dim = hc * dim

        add_f32(shard1_tensors, b + "hc_attn_fn.weight", randn((mix_dim, hc_dim), 0.05))
        add_f32(shard1_tensors, b + "hc_attn_base.weight", randn((mix_dim,), 0.2))
        add_f32(shard1_tensors, b + "hc_attn_scale.weight", np.array([0.2, 0.2, 0.2], dtype=np.float32))
        add_f32(shard1_tensors, b + "hc_ffn_fn.weight", randn((mix_dim, hc_dim), 0.05))
        add_f32(shard1_tensors, b + "hc_ffn_base.weight", randn((mix_dim,), 0.2))
        add_f32(shard1_tensors, b + "hc_ffn_scale.weight", np.array([0.2, 0.2, 0.2], dtype=np.float32))

        if l in engram_layers:
            add_q8(shard1_tensors, b + "engram_kv.weight", randn((dim * (hc + 1), engram_in_dim), 0.08))
            add_f32(shard1_tensors, b + "engram_gate.weight", 1.0 + randn((hc, dim), 0.1))

        add_f32(shard1_tensors, b + "attn_norm.weight", 1.0 + randn((dim,), 0.05))
        add_f32(shard1_tensors, b + "attn_sinks.weight", randn((n_heads,), 0.5))
        add_q8(shard1_tensors, b + "attn_q_a.weight", randn((q_lora_rank, dim), 0.10))
        add_f32(shard1_tensors, b + "attn_q_a_norm.weight", 1.0 + randn((q_lora_rank,), 0.05))
        add_q8(shard1_tensors, b + "attn_q_b.weight", randn((n_heads * head_dim, q_lora_rank), 0.10))
        add_q8(shard1_tensors, b + "attn_kv.weight", randn((head_dim, dim), 0.10))
        add_f32(shard1_tensors, b + "attn_kv_a_norm.weight", 1.0 + randn((head_dim,), 0.05))
        # wo_a stored as 2D [o_groups * o_lora_rank, o_group_in] matching real UD-Q4_K_XL
        group_in = (n_heads * head_dim) // o_groups
        add_q8(shard1_tensors, b + "attn_output_a.weight", randn((o_groups * o_lora_rank, group_in), 0.10))
        add_q8(shard1_tensors, b + "attn_output_b.weight", randn((dim, o_groups * o_lora_rank), 0.10))

        if l in kv_sources:
            add_q8(shard1_tensors, b + "attn_compressor_kv.weight", randn((head_dim, dim), 0.10))
            add_f32(shard1_tensors, b + "attn_compressor_norm.weight", 1.0 + randn((head_dim,), 0.05))
            if compress_ratios[l] > 1:
                add_q8(shard1_tensors, b + "attn_compressor_gate.weight", randn((head_dim, dim), 0.15))
            add_q8(shard1_tensors, b + "indexer.attn_k.weight", randn((idx_dim, head_dim), 0.12))
            add_f32(shard1_tensors, b + "indexer.k_norm.weight", 1.0 + randn((idx_dim,), 0.05))

        if l in idx_sources:
            add_q8(shard1_tensors, b + "indexer.attn_q_b.weight", randn((idx_heads * idx_dim, q_lora_rank), 0.12))
            add_q8(shard1_tensors, b + "indexer.proj.weight", randn((idx_heads, dim), 0.12))

        add_f32(shard1_tensors, b + "ffn_norm.weight", 1.0 + randn((dim,), 0.05))
        add_f32(shard1_tensors, b + "ffn_gate_inp.weight", randn((n_experts, dim), 0.15))
        add_f32(shard1_tensors, b + "exp_probs_b.bias", randn((n_experts,), 0.1))

        # Slightly larger weights on layer 0 shared & routed gate/up to trigger SwiGLU clamp=10.0!
        sc_ffn = 1.1 if l == 0 else 0.10
        add_q8(shard1_tensors, b + "ffn_gate_shexp.weight", randn((moe_inter, dim), sc_ffn))
        add_q8(shard1_tensors, b + "ffn_up_shexp.weight", randn((moe_inter, dim), sc_ffn))
        add_q8(shard1_tensors, b + "ffn_down_shexp.weight", randn((dim, moe_inter), 0.08))

        # Routed experts in shard 2 (MXFP4)
        add_mxfp4(shard2_tensors, b + "ffn_gate_exps.weight", randn((n_experts, moe_inter, dim), sc_ffn))
        add_mxfp4(shard2_tensors, b + "ffn_up_exps.weight", randn((n_experts, moe_inter, dim), sc_ffn))
        add_mxfp4(shard2_tensors, b + "ffn_down_exps.weight", randn((n_experts, dim, moe_inter), 0.08))

    total_tensors = len(shard1_tensors) + len(shard2_tensors) + len(shard3_tensors)

    p = "deepseek41."
    kvs_shard1 = [
        ("general.architecture", T_STR, "deepseek41"),
        ("general.name", T_STR, "tiny-deepseek41-test"),
        ("split.count", T_U32, 3),
        ("split.no", T_U32, 0),
        ("split.tensors.count", T_U32, total_tensors),
        (p + "block_count", T_U32, n_layers),
        (p + "context_length", T_U32, 2048),
        (p + "embedding_length", T_U32, dim),
        (p + "attention.head_count", T_U32, n_heads),
        (p + "attention.head_count_kv", T_U32, 1),
        (p + "attention.key_length", T_U32, head_dim),
        (p + "attention.value_length", T_U32, head_dim),
        (p + "attention.q_lora_rank", T_U32, q_lora_rank),
        (p + "attention.output_group_count", T_U32, o_groups),
        (p + "attention.output_lora_rank", T_U32, o_lora_rank),
        (p + "attention.sliding_window", T_U32, window_size),
        (p + "attention.layer_norm_rms_epsilon", T_F32, norm_eps),
        (p + "attention.compress_ratios", T_ARR, (T_U32, compress_ratios)),
        (p + "attention.kv_source_layers", T_ARR, (T_U32, kv_sources)),
        (p + "attention.indexer.source_layers", T_ARR, (T_U32, idx_sources)),
        (p + "attention.indexer.head_count", T_U32, idx_heads),
        (p + "attention.indexer.key_length", T_U32, idx_dim),
        (p + "attention.indexer.top_k", T_U32, idx_topk),
        (p + "attention.indexer.candidate_source_layer", T_I32, cand_src),
        (p + "attention.indexer.candidate_block_size", T_U32, cand_block_size),
        (p + "attention.indexer.candidate_top_k_blocks", T_U32, cand_topk_blocks),
        (p + "rope.dimension_count", T_U32, rope_dim),
        (p + "rope.freq_base", T_F32, 10000.0),
        (p + "attention.compress_rope_freq_base", T_F32, 160000.0),
        (p + "rope.scaling.type", T_STR, "yarn"),
        (p + "rope.scaling.factor", T_F32, 16.0),
        (p + "rope.scaling.original_context_length", T_U32, 65536),
        (p + "rope.scaling.yarn_beta_fast", T_F32, 32.0),
        (p + "rope.scaling.yarn_beta_slow", T_F32, 1.0),
        (p + "hyper_connection.count", T_U32, hc),
        (p + "hyper_connection.sinkhorn_iterations", T_U32, hc_sinkhorn_iters),
        (p + "hyper_connection.epsilon", T_F32, hc_eps),
        (p + "expert_count", T_U32, n_experts),
        (p + "expert_shared_count", T_U32, 1),
        (p + "expert_used_count", T_U32, top_k),
        (p + "expert_feed_forward_length", T_U32, moe_inter),
        (p + "expert_gating_func", T_U32, 4),
        (p + "expert_weights_norm", T_BOOL, True),
        (p + "expert_weights_scale", T_F32, route_scale),
        (p + "swiglu_clamp_exp", T_ARR, (T_F32, [swiglu_limit] * n_layers)),
        (p + "swiglu_clamp_shexp", T_ARR, (T_F32, [swiglu_limit] * n_layers)),
        (p + "embedding_length_per_layer_input", T_U32, ple_dim),
        (p + "ple.layers", T_ARR, (T_U32, engram_layers)),
        (p + "ple.ngram_size", T_U32, ple_ngram),
        (p + "ple.heads_per_ngram", T_U32, ple_per_gram),
        (p + "ple.head_offsets", T_ARR, (T_U64, offsets)),
        (p + "ple.head_vocab_sizes", T_ARR, (T_U64, primes)),
        (p + "ple.layer_multipliers", T_ARR, (T_U64, layer_multipliers)),
        (p + "engram.pad_token_id", T_U32, engram_pad_id),
        (p + "engram.token_map", T_ARR, (T_I32, token_map)),
        ("tokenizer.ggml.model", T_STR, "gpt2"),
        ("tokenizer.ggml.bos_token_id", T_U32, 0),
        ("tokenizer.ggml.eos_token_id", T_U32, 1),
        ("tokenizer.ggml.padding_token_id", T_U32, 2),
        ("tokenizer.ggml.tokens", T_ARR, (T_STR, tokens)),
        ("tokenizer.ggml.token_type", T_ARR, (T_I32, token_types)),
        ("tokenizer.ggml.merges", T_ARR, (T_STR, merges)),
    ]

    kvs_shard2 = [("split.count", T_U32, 3), ("split.no", T_U32, 1), ("split.tensors.count", T_U32, total_tensors)]
    kvs_shard3 = [("split.count", T_U32, 3), ("split.no", T_U32, 2), ("split.tensors.count", T_U32, total_tensors)]

    s1 = os.path.join(out_dir, "tiny-ds41-00001-of-00003.gguf")
    s2 = os.path.join(out_dir, "tiny-ds41-00002-of-00003.gguf")
    s3 = os.path.join(out_dir, "tiny-ds41-00003-of-00003.gguf")
    write_gguf_shard(s1, kvs_shard1, shard1_tensors)
    write_gguf_shard(s2, kvs_shard2, shard2_tensors)
    write_gguf_shard(s3, kvs_shard3, shard3_tensors)
    print(f"Wrote 3-shard tiny deepseek41 GGUF to {out_dir} ({total_tensors} tensors):")
    for pth in (s1, s2, s3):
        print(f"  {os.path.basename(pth)}: {os.path.getsize(pth) / 1048576:.2f} MiB")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir", nargs="?", default="build/tiny_ds41")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    generate(args.out_dir, args.seed)
