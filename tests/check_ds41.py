#!/usr/bin/env python3
"""Verify qwen.exe DeepSeek-V4.1 ("deepseek41") CPU & 3-tier Vulkan backends against a standalone
Python reference implementing deepseek-ai/DeepSeek-V4.1-Flash inference/model.py & engram.py verbatim.
"""
import argparse
import glob
import math
import os
import struct
import subprocess
import sys
import tempfile
import numpy as np

from make_tiny_ds41_gguf import KVALUES_MXFP4, e8m0_to_f32_half, generate

GGML_F32, GGML_Q8_0, GGML_MXFP4 = 0, 8, 39
SCALARS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


def load_gguf_dir(path: str):
    files = sorted(glob.glob(os.path.join(path, "*.gguf")))
    kv = {}
    tensors = {}
    for fp in files:
        with open(fp, "rb") as f:
            data = f.read()
        pos = 0
        assert data[:4] == b"GGUF"
        pos += 4
        ver, nt, nkv = struct.unpack_from("<IQQ", data, pos)
        pos += 20

        def rd_str():
            nonlocal pos
            n = struct.unpack_from("<Q", data, pos)[0]
            pos += 8
            s = data[pos : pos + n].decode("utf-8")
            pos += n
            return s

        def rd_val(t):
            nonlocal pos
            if t == 8:
                return rd_str()
            if t == 9:
                et, n = struct.unpack_from("<IQ", data, pos)
                pos += 12
                if et == 8:
                    return [rd_str() for _ in range(n)]
                fmt = SCALARS[et]
                sz = struct.calcsize(fmt)
                out = list(struct.unpack_from(f"<{n}{fmt[1]}", data, pos))
                pos += n * sz
                return out
            fmt = SCALARS[t]
            v = struct.unpack_from(fmt, data, pos)[0]
            pos += struct.calcsize(fmt)
            return v

        align = 32
        for _ in range(nkv):
            k = rd_str()
            t = struct.unpack_from("<I", data, pos)[0]
            pos += 4
            v = rd_val(t)
            if k == "general.alignment":
                align = v
            if k not in kv:
                kv[k] = v

        infos = []
        for _ in range(nt):
            name = rd_str()
            nd = struct.unpack_from("<I", data, pos)[0]
            pos += 4
            dims = list(struct.unpack_from(f"<{nd}Q", data, pos))
            pos += 8 * nd
            gtype, off = struct.unpack_from("<IQ", data, pos)
            pos += 12
            infos.append((name, dims, gtype, off))

        base = (pos + align - 1) // align * align
        for name, dims, gtype, off in infos:
            numel = 1
            for d in dims:
                numel *= d
            shape = tuple(reversed(dims))
            if gtype == GGML_F32:
                arr = np.frombuffer(data, dtype=np.float32, count=numel, offset=base + off).copy().reshape(shape)
            elif gtype == GGML_Q8_0:
                nb = numel // 32
                raw = np.frombuffer(data, dtype=np.uint8, count=nb * 34, offset=base + off).reshape(nb, 34)
                d = raw[:, :2].copy().view(np.float16).astype(np.float32)
                q = raw[:, 2:].view(np.int8).astype(np.float32)
                arr = (q * d).reshape(shape)
            elif gtype == GGML_MXFP4:
                nb = numel // 32
                raw = np.frombuffer(data, dtype=np.uint8, count=nb * 17, offset=base + off).reshape(nb, 17)
                d = e8m0_to_f32_half(raw[:, 0])[:, None]
                qs = raw[:, 1:]
                lo = KVALUES_MXFP4[qs & 0x0F].astype(np.float32)
                hi = KVALUES_MXFP4[qs >> 4].astype(np.float32)
                arr = (np.concatenate([lo, hi], axis=1) * d).reshape(shape)
            else:
                raise ValueError(f"unsupported gtype {gtype} for {name}")
            tensors[name] = arr
    return kv, tensors


def rmsnorm(x: np.ndarray, w: np.ndarray | None, eps: float) -> np.ndarray:
    x64 = x.astype(np.float64)
    rstd = 1.0 / np.sqrt(np.mean(x64 * x64, axis=-1, keepdims=True) + eps)
    y = (x64 * rstd).astype(np.float32)
    return y if w is None else (y * w)


def sigmoid(x: np.ndarray) -> np.ndarray:
    return (1.0 / (1.0 + np.exp(-x.astype(np.float64)))).astype(np.float32)


def silu(x: np.ndarray) -> np.ndarray:
    return x * sigmoid(x)


def softplus(x: np.ndarray) -> np.ndarray:
    x64 = x.astype(np.float64)
    return np.where(x64 > 20.0, x64, np.log1p(np.exp(np.minimum(x64, 20.0)))).astype(np.float32)


def precompute_rope(seqlen, rope_dim, base, orig_ctx, factor, beta_fast, beta_slow):
    half = rope_dim // 2
    freqs = 1.0 / (base ** (np.arange(0, rope_dim, 2, dtype=np.float64) / rope_dim))
    if orig_ctx > 0 and factor > 1.0:
        def cdim(rot):
            return rope_dim * math.log(orig_ctx / (rot * 2.0 * math.pi)) / (2.0 * math.log(base))
        low = max(math.floor(cdim(beta_fast)), 0)
        high = min(math.ceil(cdim(beta_slow)), rope_dim - 1)
        ramp = np.clip((np.arange(half, dtype=np.float64) - low) / max(high - low, 1e-3), 0.0, 1.0)
        smooth = 1.0 - ramp
        freqs = freqs / factor * (1.0 - smooth) + freqs * smooth
    ang = np.outer(np.arange(seqlen, dtype=np.float64), freqs)
    return np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)


def apply_rope(x: np.ndarray, cos: np.ndarray, sin: np.ndarray, rope_dim: int, inverse: bool = False) -> np.ndarray:
    y = x.copy()
    tail = y[..., -rope_dim:]
    a = tail[..., 0::2].copy()
    b = tail[..., 1::2].copy()
    # Broadcast cos/sin over head axis if present
    c = cos if y.ndim == 2 else cos[:, None, :]
    s = sin if y.ndim == 2 else sin[:, None, :]
    if not inverse:
        tail[..., 0::2] = a * c - b * s
        tail[..., 1::2] = a * s + b * c
    else:
        tail[..., 0::2] = a * c + b * s
        tail[..., 1::2] = -a * s + b * c
    return y


def hc_mixes_ref(h: np.ndarray, fn: np.ndarray, scale: np.ndarray, base: np.ndarray,
                 hc: int, iters: int, eps: float, norm_eps: float):
    # h: [L, hc, D]
    L = h.shape[0]
    flat = h.reshape(L, -1)
    mixes = rmsnorm(flat, None, norm_eps) @ fn.T  # [L, (2+hc)*hc]
    pre = sigmoid(mixes[:, :hc] * scale[0] + base[:hc]) + eps
    post = 2.0 * sigmoid(mixes[:, hc : 2 * hc] * scale[1] + base[hc : 2 * hc])
    comb = (mixes[:, 2 * hc :] * scale[2] + base[2 * hc :]).reshape(L, hc, hc)
    # Row softmax + eps
    comb = comb - np.max(comb, axis=-1, keepdims=True)
    comb = np.exp(comb)
    comb = comb / np.sum(comb, axis=-1, keepdims=True) + eps
    # First col norm
    comb = comb / (np.sum(comb, axis=-2, keepdims=True) + eps)
    for _ in range(iters - 1):
        comb = comb / (np.sum(comb, axis=-1, keepdims=True) + eps)
        comb = comb / (np.sum(comb, axis=-2, keepdims=True) + eps)
    return pre, post, comb


def reference_forward(kv: dict, T: dict, token_ids: list[int]) -> np.ndarray:
    """Returns logits [L, vocab] for every position using official inference/model.py equations."""
    p = "deepseek41."
    n_layers = kv[p + "block_count"]
    dim = kv[p + "embedding_length"]
    n_heads = kv[p + "attention.head_count"]
    head_dim = kv[p + "attention.key_length"]
    rope_dim = kv[p + "rope.dimension_count"]
    o_groups = kv[p + "attention.output_group_count"]
    o_lora_rank = kv[p + "attention.output_lora_rank"]
    win = kv[p + "attention.sliding_window"]
    eps = kv[p + "attention.layer_norm_rms_epsilon"]
    compress_ratios = kv[p + "attention.compress_ratios"]
    kv_sources = set(kv[p + "attention.kv_source_layers"])
    idx_sources = set(kv[p + "attention.indexer.source_layers"])
    idx_heads = kv[p + "attention.indexer.head_count"]
    idx_dim = kv[p + "attention.indexer.key_length"]
    idx_topk = kv[p + "attention.indexer.top_k"]
    cand_src = kv[p + "attention.indexer.candidate_source_layer"]
    cand_bs = kv[p + "attention.indexer.candidate_block_size"]
    cand_kb = kv[p + "attention.indexer.candidate_top_k_blocks"]
    hc = kv[p + "hyper_connection.count"]
    hc_iters = kv[p + "hyper_connection.sinkhorn_iterations"]
    hc_eps = kv[p + "hyper_connection.epsilon"]
    top_k = kv[p + "expert_used_count"]
    route_scale = kv[p + "expert_weights_scale"]
    clamp_exp = kv[p + "swiglu_clamp_exp"]
    clamp_shexp = kv[p + "swiglu_clamp_shexp"]

    engram_layers = kv[p + "ple.layers"]
    ple_ngram = kv[p + "ple.ngram_size"]
    ple_per_gram = kv[p + "ple.heads_per_ngram"]
    ple_heads = (ple_ngram - 1) * ple_per_gram
    ple_mult = kv[p + "ple.layer_multipliers"]
    ple_offs = kv[p + "ple.head_offsets"]
    ple_sizes = kv[p + "ple.head_vocab_sizes"]
    engram_pad = kv[p + "engram.pad_token_id"]
    token_map = kv[p + "engram.token_map"]

    L = len(token_ids)
    w_cos, w_sin = precompute_rope(L, rope_dim, kv[p + "rope.freq_base"], 0, 1.0, 0.0, 0.0)
    c_cos, c_sin = precompute_rope(
        L, rope_dim, kv[p + "attention.compress_rope_freq_base"],
        kv[p + "rope.scaling.original_context_length"], kv[p + "rope.scaling.factor"],
        kv[p + "rope.scaling.yarn_beta_fast"], kv[p + "rope.scaling.yarn_beta_slow"],
    )

    emb = T["token_embd.weight"][token_ids]  # [L, dim]
    h = np.repeat(emb[:, None, :], hc, axis=1)  # [L, hc, dim]
    pre_mix = np.zeros((L, hc), dtype=np.float32)
    pre_mix[:, 0] = 1.0

    shared_comp_kv = None
    shared_idx_k = None
    shared_topk = None
    shared_cand = None

    for l in range(n_layers):
        b = f"blk.{l}."

        # Engram
        if l in engram_layers:
            mod = engram_layers.index(l)
            pad_c = token_map[engram_pad]
            mult = ple_mult[mod * ple_ngram : (mod + 1) * ple_ngram]
            primes = ple_sizes[mod * ple_heads : (mod + 1) * ple_heads]
            offs = ple_offs[mod * ple_heads : (mod + 1) * ple_heads]
            rows_idx = np.zeros((L, ple_heads), dtype=np.int64)
            for pos in range(L):
                ct = []
                blocked = False
                for s in range(ple_ngram):
                    tid = token_ids[pos - s] if pos - s >= 0 else -1
                    c = token_map[tid] if 0 <= tid < len(token_map) else -1
                    if c < 0:
                        blocked = True
                    ct.append(pad_c if blocked else c)
                rolling = (ct[0] * mult[0]) & 0xFFFFFFFFFFFFFFFF
                for o in range(1, ple_ngram):
                    rolling ^= (ct[o] * mult[o]) & 0xFFFFFFFFFFFFFFFF
                    for hh in range(ple_per_gram):
                        col = (o - 1) * ple_per_gram + hh
                        rows_idx[pos, col] = (rolling % primes[col]) + offs[col]
            e_emb = T["per_layer_token_embd.weight"][rows_idx].reshape(L, -1)
            ekv = e_emb @ T[b + "engram_kv.weight"].T
            ekey = ekv[:, : hc * dim].reshape(L, hc, dim)
            eval_ = ekv[:, hc * dim :]
            egate = T[b + "engram_gate.weight"]  # [hc, dim]
            rh = 1.0 / np.sqrt(np.mean(h.astype(np.float64) ** 2, axis=-1) + eps)
            rk = 1.0 / np.sqrt(np.mean(ekey.astype(np.float64) ** 2, axis=-1) + eps)
            dot = np.sum(h.astype(np.float64) * egate[None, :, :] * ekey.astype(np.float64), axis=-1) * rh * rk * (dim ** -0.5)
            dot32 = dot.astype(np.float32)
            gate = sigmoid(np.copysign(np.sqrt(np.maximum(np.abs(dot32), 1e-6)), dot32))
            h = h + gate[:, :, None] * eval_[:, None, :]

        # Attention mHC
        residual = h.copy()
        attn_pre, attn_post, attn_comb = hc_mixes_ref(
            h, T[b + "hc_attn_fn.weight"], T[b + "hc_attn_scale.weight"], T[b + "hc_attn_base.weight"],
            hc, hc_iters, hc_eps, eps,
        )
        x = np.sum(pre_mix[:, :, None] * h, axis=1)
        x = rmsnorm(x, T[b + "attn_norm.weight"], eps)

        # Attention
        ratio = compress_ratios[l]
        cos, sin = (c_cos, c_sin) if ratio > 0 else (w_cos, w_sin)
        qr = rmsnorm(x @ T[b + "attn_q_a.weight"].T, T[b + "attn_q_a_norm.weight"], eps)
        q = apply_rope((qr @ T[b + "attn_q_b.weight"].T).reshape(L, n_heads, head_dim), cos, sin, rope_dim, False)
        kv_win = apply_rope(rmsnorm(x @ T[b + "attn_kv.weight"].T, T[b + "attn_kv_a_norm.weight"], eps), cos, sin, rope_dim, False)

        if ratio > 0:
            n_comp = L // ratio
            if l in kv_sources:
                if ratio == 1:
                    lat = rmsnorm(x @ T[b + "attn_compressor_kv.weight"].T, T[b + "attn_compressor_norm.weight"], eps)
                else:
                    cutoff = L - (L % ratio)
                    ck = (x[:cutoff] @ T[b + "attn_compressor_kv.weight"].T).reshape(n_comp, ratio, head_dim)
                    cs = (x[:cutoff] @ T[b + "attn_compressor_gate.weight"].T).reshape(n_comp, ratio, head_dim)
                    cs = cs - np.max(cs, axis=1, keepdims=True)
                    cw = np.exp(cs)
                    cw = cw / np.sum(cw, axis=1, keepdims=True)
                    lat = rmsnorm(np.sum(ck * cw, axis=1), T[b + "attn_compressor_norm.weight"], eps)
                g_pos = np.arange(n_comp) * ratio
                ik = rmsnorm(lat @ T[b + "indexer.attn_k.weight"].T, T[b + "indexer.k_norm.weight"], eps)
                shared_idx_k = apply_rope(ik, cos[g_pos], sin[g_pos], rope_dim, False)
                shared_comp_kv = apply_rope(lat, cos[g_pos], sin[g_pos], rope_dim, False)

            if l in idx_sources:
                iq = apply_rope((qr @ T[b + "indexer.attn_q_b.weight"].T).reshape(L, idx_heads, idx_dim), cos, sin, rope_dim, False)
                iw = (x @ T[b + "indexer.proj.weight"].T) * ((idx_dim * idx_heads) ** -0.5)
                # [L, idx_heads, n_comp]
                sc = np.einsum("lhd,cd->lhc", iq, shared_idx_k)
                sc = np.sum(np.maximum(sc, 0.0) * iw[:, :, None], axis=1)  # [L, n_comp]
                vis = (np.arange(1, L + 1) // ratio)[:, None]
                sc = np.where(np.arange(n_comp)[None, :] < vis, sc, -np.inf)

                if l == cand_src:
                    n_blk = (n_comp + cand_bs - 1) // cand_bs
                    pad_w = n_blk * cand_bs - n_comp
                    sp = np.pad(sc, ((0, 0), (0, pad_w)), constant_values=-np.inf).reshape(L, n_blk, cand_bs)
                    bmax = np.max(sp, axis=-1)
                    last_blk = (vis[:, 0] - 1) // cand_bs
                    for ti in range(L):
                        if vis[ti, 0] > 0:
                            bmax[ti, last_blk[ti]] = np.inf
                    kb = min(cand_kb, n_blk)
                    mask = np.zeros((L, n_comp), dtype=bool)
                    for ti in range(L):
                        ord_b = np.argsort(-bmax[ti], kind="stable")[:kb]
                        for bi in ord_b:
                            if bmax[ti, bi] > -np.inf:
                                mask[ti, bi * cand_bs : min(n_comp, (bi + 1) * cand_bs)] = True
                    shared_cand = mask
                elif 0 <= cand_src < l:
                    sc = np.where(shared_cand, sc, -np.inf)

                K = min(idx_topk, n_comp)
                topk = np.full((L, K), -1, dtype=np.int32)
                for ti in range(L):
                    ord_c = np.sort(np.argsort(-sc[ti], kind="stable")[:K])
                    for j, ci in enumerate(ord_c):
                        if ci < vis[ti, 0] and sc[ti, ci] > -np.inf:
                            topk[ti, j] = ci
                shared_topk = topk

        # Sparse Attention over window + compressed
        scale = head_dim ** -0.5
        sinks = T[b + "attn_sinks.weight"]
        attn_o = np.zeros((L, n_heads, head_dim), dtype=np.float32)
        for ti in range(L):
            w0 = max(0, ti - win + 1)
            kvs = [kv_win[w0 : ti + 1]]
            if ratio > 0 and shared_topk is not None:
                cidxs = [ci for ci in shared_topk[ti] if ci >= 0]
                if cidxs:
                    kvs.append(shared_comp_kv[cidxs])
            Kcat = np.concatenate(kvs, axis=0)  # [M, head_dim]
            logits = (q[ti] @ Kcat.T) * scale  # [n_heads, M]
            mx = np.maximum(np.max(logits, axis=-1), sinks)
            ex = np.exp(logits - mx[:, None])
            denom = np.sum(ex, axis=-1) + np.exp(sinks - mx)
            attn_o[ti] = (ex @ Kcat) / denom[:, None]

        attn_o = apply_rope(attn_o, cos, sin, rope_dim, True)
        wo_a = T[b + "attn_output_a.weight"].reshape(o_groups, o_lora_rank, -1)
        oa = np.einsum("lgd,grd->lgr", attn_o.reshape(L, o_groups, -1), wo_a).reshape(L, -1)
        attn_out = oa @ T[b + "attn_output_b.weight"].T

        h = attn_post[:, :, None] * attn_out[:, None, :] + np.einsum("lsd,lsx->ldx", attn_comb, residual)

        # FFN / MoE mHC
        residual = h.copy()
        ffn_pre, ffn_post, ffn_comb = hc_mixes_ref(
            h, T[b + "hc_ffn_fn.weight"], T[b + "hc_ffn_scale.weight"], T[b + "hc_ffn_base.weight"],
            hc, hc_iters, hc_eps, eps,
        )
        pre_mix = ffn_pre
        x = np.sum(attn_pre[:, :, None] * h, axis=1)
        x = rmsnorm(x, T[b + "ffn_norm.weight"], eps)

        # Shared expert
        sh_g = x @ T[b + "ffn_gate_shexp.weight"].T
        sh_u = x @ T[b + "ffn_up_shexp.weight"].T
        if clamp_shexp[l] > 0:
            sh_g = np.minimum(sh_g, clamp_shexp[l])
            sh_u = np.clip(sh_u, -clamp_shexp[l], clamp_shexp[l])
        y = (silu(sh_g) * sh_u) @ T[b + "ffn_down_shexp.weight"].T

        # Routed experts
        rl = x @ T[b + "ffn_gate_inp.weight"].T
        scores = np.sqrt(softplus(rl))
        biased = scores + T[b + "exp_probs_b.bias"][None, :]
        eg_all = T[b + "ffn_gate_exps.weight"]
        eu_all = T[b + "ffn_up_exps.weight"]
        ed_all = T[b + "ffn_down_exps.weight"]
        for ti in range(L):
            ids = np.argsort(-biased[ti], kind="stable")[:top_k]
            w = scores[ti, ids].copy()
            w = w / (np.sum(w) + 1e-20) * route_scale
            for k_i, eid in enumerate(ids):
                g = x[ti] @ eg_all[eid].T
                u = x[ti] @ eu_all[eid].T
                if clamp_exp[l] > 0:
                    g = np.minimum(g, clamp_exp[l])
                    u = np.clip(u, -clamp_exp[l], clamp_exp[l])
                y[ti] += (w[k_i] * silu(g) * u) @ ed_all[eid].T

        h = ffn_post[:, :, None] * y[:, None, :] + np.einsum("lsd,lsx->ldx", ffn_comb, residual)

    final_x = rmsnorm(np.sum(pre_mix[:, :, None] * h, axis=1), T["output_norm.weight"], eps)
    return final_x @ T["output.weight"].T


def run_qwen_logits(exe: str, model_dir: str, ids: list[int], split: int, extra_args: list[str], vocab: int) -> np.ndarray:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".bin") as tf:
        out_path = tf.name
    try:
        cmd = [
            exe, "--model", model_dir,
            "--eval", ",".join(str(x) for x in ids),
            "--eval-split", str(split),
            "--eval-logits", out_path,
            "--ctx", "128",
            *extra_args,
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"Command failed ({res.returncode}): {' '.join(cmd)}\nSTDERR:\n{res.stderr}\nSTDOUT:\n{res.stdout}")
        logits = np.fromfile(out_path, dtype=np.float32).reshape(split, vocab)
        return logits, res.stdout, res.stderr
    finally:
        if os.path.exists(out_path):
            os.remove(out_path)


def check_pair(label: str, got: np.ndarray, ref: np.ndarray, tol: float):
    diff = np.abs(got - ref)
    max_d = float(np.max(diff))
    mean_d = float(np.mean(diff))
    got_top1 = np.argmax(got, axis=-1)
    ref_top1 = np.argmax(ref, axis=-1)
    mismatches = int(np.sum(got_top1 != ref_top1))
    ok = (max_d <= tol) and (mismatches == 0)
    status = "PASS" if ok else "FAIL"
    print(f"[{status}] {label:48s} max|d|={max_d:.6f} mean|d|={mean_d:.6f} top1={len(ref_top1)-mismatches}/{len(ref_top1)}")
    if not ok:
        for i in range(len(ref_top1)):
            if got_top1[i] != ref_top1[i] or np.max(diff[i]) > tol:
                print(f"       step {i}: ref_top1={ref_top1[i]} ({ref[i, ref_top1[i]]:.4f}) got_top1={got_top1[i]} ({got[i, got_top1[i]]:.4f}) max_d={np.max(diff[i]):.6f}")
        sys.exit(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", default="build/Release/qwen.exe")
    ap.add_argument("--fixture", default="build/tiny_ds41")
    ap.add_argument("--vulkan", action="store_true", help="also test Vulkan & 3-tier VRAM+RAM+SSD cache")
    args = ap.parse_args()

    generate(args.fixture, seed=42)
    kv, T = load_gguf_dir(args.fixture)
    vocab = len(kv["tokenizer.ggml.tokens"])

    # 25 tokens including BOS (0 = dead), mid-sequence dead token (7), and long enough to trigger:
    # window wraparound (win=6), ratio-2 (12 groups) + ratio-1 (25 groups), candidate blocks (bs=2, kb=3),
    # multi-layer Engram [1, 3], SwiGLU clamp=10.0, and odd+even decode transitions!
    ids = [0, 12, 34, 56, 78, 90, 123, 7, 45, 67, 89, 101, 202, 303, 404, 15, 26, 37, 48, 59, 70, 81, 92, 103, 114]
    ref_all = reference_forward(kv, T, ids)  # [25, vocab]
    # Note: --eval-logits dumps logits predicting each of the `split` suffix tokens, i.e., positions [L-split-1 .. L-2]
    split = 8
    ref_split = ref_all[len(ids) - split - 1 : len(ids) - 1]

    # 1. CPU in-memory vs Python reference (prefill 17 + decode 8)
    cpu_mem, _, _ = run_qwen_logits(args.exe, args.fixture, ids, split, ["--backend", "cpu"], vocab)
    check_pair("CPU (mmapped) vs PyTorch/NumPy ref (17+8)", cpu_mem, ref_split, tol=2e-3)

    # 2. CPU different prefill/decode split (prefill 10 + decode 15 -> exercises odd/even chunk parity!)
    split2 = 15
    ref_split2 = ref_all[len(ids) - split2 - 1 : len(ids) - 1]
    cpu_sp2, _, _ = run_qwen_logits(args.exe, args.fixture, ids, split2, ["--backend", "cpu"], vocab)
    check_pair("CPU split invariance (10+15) vs ref", cpu_sp2, ref_split2, tol=2e-3)

    # 3. CPU file-backed SSD streaming with small RAM cache (forces LRU eviction!)
    cpu_ssd_lru, _, _ = run_qwen_logits(
        args.exe, args.fixture, ids, split,
        ["--backend", "cpu", "--force-file-io", "--ram-cache", "1", "--engram-cache", "1"], vocab,
    )
    check_pair("CPU file-backed + 1MB RAM LRU vs mmapped", cpu_ssd_lru, cpu_mem, tol=1e-6)

    # 4. CPU file-backed pure SSD streaming (--ram-cache 0)
    cpu_ssd_0, _, _ = run_qwen_logits(
        args.exe, args.fixture, ids, split,
        ["--backend", "cpu", "--force-file-io", "--ram-cache", "0"], vocab,
    )
    check_pair("CPU file-backed pure SSD (0MB RAM) vs mmapped", cpu_ssd_0, cpu_mem, tol=1e-6)

    if args.vulkan:
        # 5. Vulkan all-VRAM vs CPU (FP16 coop GEMM + FP16 KV cache vs FP32 CPU -> tol=0.01, exact top-1)
        vk_all, _, _ = run_qwen_logits(
            args.exe, args.fixture, ids, split,
            ["--backend", "vulkan", "--no-stats"], vocab,
        )
        check_pair("Vulkan (all-VRAM) vs CPU (17+8)", vk_all, cpu_mem, tol=1e-2)

        # 6. Vulkan different split (prefill 10 + decode 15)
        vk_sp2, _, _ = run_qwen_logits(
            args.exe, args.fixture, ids, split2,
            ["--backend", "vulkan", "--no-stats"], vocab,
        )
        check_pair("Vulkan split invariance (10+15) vs CPU", vk_sp2, cpu_sp2, tol=1e-2)

        # 7. Vulkan 3-tier VRAM + RAM + SSD stress test (1MB VRAM + 1MB RAM + file-backed SSD!)
        vk_3tier, _, _ = run_qwen_logits(
            args.exe, args.fixture, ids, split,
            ["--backend", "vulkan", "--no-stats", "--force-file-io",
             "--expert-cache", "1", "--ram-cache", "1", "--engram-cache", "1"], vocab,
        )
        check_pair("Vulkan 3-tier (1MB VRAM + 1MB RAM + SSD) vs CPU", vk_3tier, cpu_mem, tol=1e-2)

        # 8. Vulkan 0MB VRAM + 1MB RAM + SSD (all routed experts stream from RAM/SSD!)
        vk_0vram, _, _ = run_qwen_logits(
            args.exe, args.fixture, ids, split,
            ["--backend", "vulkan", "--no-stats", "--force-file-io",
             "--expert-cache", "0", "--ram-cache", "1"], vocab,
        )
        check_pair("Vulkan (0MB VRAM + 1MB RAM + SSD) vs CPU", vk_0vram, cpu_mem, tol=1e-2)

        # 9. Vulkan 0MB VRAM + 0MB RAM + pure SSD streaming!
        vk_pure_ssd, _, _ = run_qwen_logits(
            args.exe, args.fixture, ids, split,
            ["--backend", "vulkan", "--no-stats", "--force-file-io",
             "--expert-cache", "0", "--ram-cache", "0"], vocab,
        )
        check_pair("Vulkan (0MB VRAM + 0MB RAM + pure SSD) vs CPU", vk_pure_ssd, cpu_mem, tol=1e-2)

        # 10. Long prefill (48 tokens > DECODE_HYBRID_MAX=32) exercising GPU INT8 MMQ Ping-Pong streaming!
        ids_long = [0] + [(i * 37 + 11) % 500 + 3 for i in range(51)]
        ids_long[15] = 7  # dead token mid-prompt
        split_long = 4
        cpu_long, _, _ = run_qwen_logits(
            args.exe, args.fixture, ids_long, split_long, ["--backend", "cpu"], vocab,
        )
        vk_long_vram, _, _ = run_qwen_logits(
            args.exe, args.fixture, ids_long, split_long,
            ["--backend", "vulkan", "--no-stats"], vocab,
        )
        check_pair("Vulkan MMQ prefill (48+4, all-VRAM) vs CPU", vk_long_vram, cpu_long, tol=5e-2)

        vk_long_3tier, _, _ = run_qwen_logits(
            args.exe, args.fixture, ids_long, split_long,
            ["--backend", "vulkan", "--no-stats", "--force-file-io",
             "--expert-cache", "1", "--ram-cache", "1", "--engram-cache", "1"], vocab,
        )
        check_pair("Vulkan MMQ prefill 3-tier (1M/1M/SSD) vs VRAM", vk_long_3tier, vk_long_vram, tol=5e-3)

        vk_long_00, _, _ = run_qwen_logits(
            args.exe, args.fixture, ids_long, split_long,
            ["--backend", "vulkan", "--no-stats", "--force-file-io",
             "--expert-cache", "0", "--ram-cache", "0"], vocab,
        )
        check_pair("Vulkan MMQ prefill (0M/0M/pure SSD) vs VRAM", vk_long_00, vk_long_vram, tol=5e-3)

    print("ALL DEEPSEEK-V4.1 CHECKS PASSED!")


if __name__ == "__main__":
    main()
