// GGUF weight codecs for the q4_* matmul shaders (one per pipeline). All rows are a whole number of blocks.
//   C_Q8   planar Q8_0: int8 [rows][cols] at w, one f32 scale per 32 weights at s
//   C_Q4K  native Q4_K super-blocks (144 bytes / 256 weights)
//   C_Q5K  native Q5_K super-blocks (176 bytes / 256 weights)
//   C_Q51  native Q5_1 blocks (24 bytes / 32 weights)
//   C_Q6K  Q6_K repacked to 212 bytes / 256 weights (the native 210-byte blocks are not 4-byte aligned)
//   C_MXFP4 native MXFP4 blocks (17 bytes / 32 weights: e8m0 byte + 16 nibble bytes)
//   C_F32  plain floats
// decode8(w, s, cols, row, u, a0, a1) returns weights [8u, 8u + 8) of `row`.

// Branchless ALU decode for doubled OCP E2M1 grid {0,1,2,3,4,6,8,12, 0,-1,-2,-3,-4,-6,-8,-12}
// (zero memory/LUT spills: 0xC8643210 packs unsigned magnitudes at 4 bits each).
int mxfp4_val(uint n) {
    int v = int((0xC8643210u >> ((n & 7u) * 4u)) & 15u);
    int s = -int(n >> 3u);
    return (v ^ s) - s;
}

float e8m0_to_f32_half(uint e) {
    uint bits = e < 2u ? (0x00200000u << e) : ((e - 1u) << 23u);
    return uintBitsToFloat(bits);
}

uint load_u32_unaligned(U32 W, uint byteOff) {
    uint wi = byteOff >> 2u;
    uint bo = (byteOff & 3u) * 8u;
    if (bo == 0u) return W.v[wi];
    return (W.v[wi] >> bo) | (W.v[wi + 1u] << (32u - bo));
}

vec4 mxfp4x4(uint q, uint sh) {
    return vec4(
        float(mxfp4_val((q >> (sh +  0u)) & 15u)),
        float(mxfp4_val((q >> (sh +  8u)) & 15u)),
        float(mxfp4_val((q >> (sh + 16u)) & 15u)),
        float(mxfp4_val((q >> (sh + 24u)) & 15u)));
}

uint mxfp4x4_i8(uint q, uint sh) {
    uint b0 = uint(mxfp4_val((q >> (sh +  0u)) & 15u)) & 0xFFu;
    uint b1 = uint(mxfp4_val((q >> (sh +  8u)) & 15u)) & 0xFFu;
    uint b2 = uint(mxfp4_val((q >> (sh + 16u)) & 15u)) & 0xFFu;
    uint b3 = uint(mxfp4_val((q >> (sh + 24u)) & 15u)) & 0xFFu;
    return b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
}

// four 4-bit fields of w, `sh` bits into each byte
vec4 nib4(uint w, uint sh) { return vec4((uvec4(w) >> (uvec4(0u, 8u, 16u, 24u) + sh)) & 15u); }
// bits [b, b + 4) of w as 0.0 / 16.0 (the fifth bit of a 5-bit weight)
vec4 hi4(uint w, uint b) { return vec4((uvec4(w) >> (uvec4(0u, 1u, 2u, 3u) + b)) & 1u) * 16.0; }
vec4 i8x4(uint w) { return vec4(ivec4(uvec4(w << 24, w << 16, w << 8, w)) >> ivec4(24)); }

// K-quant 6-bit (scale, min) pair j from the 12 packed bytes in words sc[0..2]
uint kbyte(uvec3 sc, uint i) { return (sc[i >> 2] >> ((i & 3u) * 8u)) & 0xFFu; }
uvec2 scale_min(uvec3 sc, uint j) {
    if (j < 4u) return uvec2(kbyte(sc, j) & 63u, kbyte(sc, j + 4u) & 63u);
    const uint b = kbyte(sc, j + 4u);
    return uvec2((b & 15u) | ((kbyte(sc, j - 4u) >> 6) << 4), (b >> 4) | ((kbyte(sc, j) >> 6) << 4));
}

void decode8(uint64_t w, uint64_t s, uint cols, uint row, uint u, out vec4 a0, out vec4 a1) {
#if defined(C_Q8)
    const uvec2 wv = U2(w).v[row * (cols >> 3) + u];
    const float sc = F32(s).v[row * (cols >> 5) + (u >> 2)];
    a0 = i8x4(wv.x) * sc;
    a1 = i8x4(wv.y) * sc;
#elif defined(C_F32)
    F4 W = F4(w);
    const uint b = row * (cols >> 2) + u * 2u;
    a0 = W.v[b];
    a1 = W.v[b + 1u];
#elif defined(C_Q6K)
    // Q6_K repacked to 4-byte alignment (212 bytes / 256 weights, see repack_q6k): d (f16) + pad | 16 int8 scales |
    // 128 bytes of low nibbles | 64 bytes of high 2-bit pairs. Weight i of a half h = i / 128, r = i % 128, quarter
    // q = r / 32, l = r % 32: low nibble of ql[64h + 32(q & 1) + l] (high nibble when q >= 2), bits 2q of
    // qh[32h + l], scale sc[8h + 2q + l / 16], value (q6 - 32) * d * sc.
    U32 W = U32(w);
    const uint b = (row * (cols >> 8) + (u >> 5)) * 53u;
    const uint i0 = (u & 31u) * 8u, h = i0 >> 7, qt = (i0 >> 5) & 3u, l = i0 & 31u;
    const uint si = h * 8u + qt * 2u + (l >> 4);
    const float sc = unpackHalf2x16(W.v[b]).x * float(int(W.v[b + 1u + (si >> 2)] << (24u - (si & 3u) * 8u)) >> 24);
    const uint ql = b + 5u + ((h * 64u + (qt & 1u) * 32u + l) >> 2), qh = b + 37u + ((h * 32u + l) >> 2);
    const uvec4 nsh = uvec4(0u, 8u, 16u, 24u) + (qt >> 1) * 4u, hsh = uvec4(0u, 8u, 16u, 24u) + qt * 2u;
    a0 = (vec4(((uvec4(W.v[ql]) >> nsh) & 15u) | (((uvec4(W.v[qh]) >> hsh) & 3u) << 4)) - 32.0) * sc;
    a1 = (vec4(((uvec4(W.v[ql + 1u]) >> nsh) & 15u) | (((uvec4(W.v[qh + 1u]) >> hsh) & 3u) << 4)) - 32.0) * sc;
#elif defined(C_MXFP4)
    U32 W = U32(w);
    const uint blk = row * (cols >> 5u) + (u >> 2u);
    const uint b = blk * 17u;
    const uint e = (W.v[b >> 2u] >> ((b & 3u) * 8u)) & 0xFFu;
    const float d = e8m0_to_f32_half(e);
    const uint half_ = (u >> 1u) & 1u, part = u & 1u, sh = half_ * 4u;
    const uint q0 = load_u32_unaligned(W, b + 1u + part * 8u);
    const uint q1 = load_u32_unaligned(W, b + 1u + part * 8u + 4u);
    a0 = mxfp4x4(q0, sh) * d;
    a1 = mxfp4x4(q1, sh) * d;
#elif defined(C_Q51)
    // block: d, m (f16) | qh (u32) | 16 bytes of nibbles; weights 0..15 are the low nibbles, 16..31 the high ones
    U32 W = U32(w);
    const uint b = (row * (cols >> 5) + (u >> 2)) * 6u, h = (u >> 1) & 1u, part = u & 1u;
    const vec2 dm = unpackHalf2x16(W.v[b]);
    const uint qh = W.v[b + 1u], hb = h * 16u + part * 8u;
    a0 = (nib4(W.v[b + 2u + part * 2u], h * 4u) + hi4(qh, hb)) * dm.x + dm.y;
    a1 = (nib4(W.v[b + 3u + part * 2u], h * 4u) + hi4(qh, hb + 4u)) * dm.x + dm.y;
#else
    // super-block: d, dmin (f16) | 12 bytes of 6-bit scales/mins | [Q5_K: 32 bytes of high bits] | 128 bytes
    // of nibbles. Sub-block j (32 weights) uses the low (j even) or high (j odd) nibbles of bytes [32 (j/2), +32).
#if defined(C_Q5K)
    const uint WORDS = 44u, QS = 12u;
#else
    const uint WORDS = 36u, QS = 4u;
#endif
    U32 W = U32(w);
    const uint b = (row * (cols >> 8) + (u >> 5)) * WORDS, j = (u >> 2) & 7u, half_ = ((u >> 1) & 1u) * 4u + (u & 1u) * 2u;
    const vec2 dd = unpackHalf2x16(W.v[b]);
    const uvec2 sm = scale_min(uvec3(W.v[b + 1u], W.v[b + 2u], W.v[b + 3u]), j);
    const float A = dd.x * float(sm.x), O = -dd.y * float(sm.y);
    const uint q = b + QS + (j >> 1) * 8u + half_, sh = (j & 1u) * 4u;
    a0 = nib4(W.v[q], sh);
    a1 = nib4(W.v[q + 1u], sh);
#if defined(C_Q5K)
    // bit j of high-bit byte l belongs to weight l of sub-block j
    const uvec4 bit = uvec4(0u, 8u, 16u, 24u) + j;
    a0 += vec4((uvec4(W.v[b + 4u + half_]) >> bit) & 1u) * 16.0;
    a1 += vec4((uvec4(W.v[b + 5u + half_]) >> bit) & 1u) * 16.0;
#endif
    a0 = a0 * A + O;
    a1 = a1 * A + O;
#endif
}
