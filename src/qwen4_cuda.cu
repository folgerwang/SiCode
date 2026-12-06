// CUDA compute backend for the qwen4exp architecture (Qwen3.8-Flash-Next GGUF).
//
// Stage 1: clean, numerically exact CUDA port of qwen4_vk.cpp using pinned host memory,
// dedicated CUDA streams, native GGUF weight codecs, hybrid VRAM-cache + CPU AVX-512 MoE,
// dynamic FP16 KV caches, QSA sparse attention, PLE n-gram embeddings, and MTP speculative decoding.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <cublas_v2.h>
#include <math_constants.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <mutex>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <future>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "cpu_kernels.h"
#include "expert_predictor.h"
#include "qwen4.h"
#include "qwen4_qsa.h"

uint64_t qw_system_free_vram(const char* device_name);  // vram_query.cpp: over all processes, 0 = unknown
void qw_release_mapped_pages(const void*, size_t);
uint64_t qw_available_ram();                            // vram_query.cpp: physical RAM free or in the file cache, 0 = unknown

#define CUDA_CHECK(x)                                                                                               \
    do {                                                                                                            \
        cudaError_t err_ = (x);                                                                                     \
        if (err_ != cudaSuccess)                                                                                    \
            throw std::runtime_error(std::string("CUDA error: ") + cudaGetErrorString(err_) + " at " #x);           \
    } while (0)

namespace {

constexpr int NMAX = 16384;         // max tokens per forward chunk (streamed experts, see qwen4_vk.cpp)
constexpr int NSMALL = 1024;        // max tokens per chunk when the CPU computes the uncached experts
constexpr int STREAM_MIN = 1024;    // prompts from this many tokens are read with streamed experts
constexpr int NT = 8;
constexpr int GEMM_MIN = 9;
constexpr int EXPERT_GEMM_MIN = 33;
constexpr int ATT_PART_MAX = 2048;
constexpr int MAX_FILLS = 64;
constexpr int WIDE_ROWS = 512;       // one block per row for few-row matrices over a wide input (see qwen4_vk.cpp)
constexpr uint32_t FILL_MARGIN = 2;
constexpr int KV_START = 16384;
constexpr size_t VRAM_MARGIN = 2048ull << 20;
constexpr size_t CHUNK = 1ull << 30;
constexpr size_t STAGING = 256ull << 20;
constexpr float DRAFT_P_MIN = 0.5f;

enum class Codec { Q8, F32, Q51, Q4K, Q5K, Q6K };

struct ExpertEntry {
    uint64_t base;
    uint32_t start, count;
};
static_assert(sizeof(ExpertEntry) == 16, "ExpertEntry layout");

struct AttnDynParams {
    uint32_t pos, chunk, n_split;
};

// =============================================================================================
// Device math & warp helpers
// =============================================================================================
__device__ __forceinline__ float d_silu(float x) { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ float d_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float d_softplus(float x) {
    if (x > 20.0f) return x;
    const float e = expf(x);
    return e < 0.01f ? e * (1.0f - e * (0.5f - e * (1.0f / 3.0f))) : logf(1.0f + e);
}

__device__ __forceinline__ float4 f4_add(float4 a, float4 b) { return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w); }
__device__ __forceinline__ float4 f4_mad(float4 a, float s, float4 b) {
    return make_float4(fmaf(a.x, s, b.x), fmaf(a.y, s, b.y), fmaf(a.z, s, b.z), fmaf(a.w, s, b.w));
}
__device__ __forceinline__ float4 f4_scale_add(float4 a, float s, float o) {
    return make_float4(fmaf(a.x, s, o), fmaf(a.y, s, o), fmaf(a.z, s, o), fmaf(a.w, s, o));
}
__device__ __forceinline__ float f4_dot(float4 a, float4 b) { return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w; }

__device__ __forceinline__ float warp_sum(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 16));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));
    return v;
}

__device__ __forceinline__ uint32_t warp_min_u32(uint32_t v) {
    v = min(v, __shfl_xor_sync(0xFFFFFFFFu, v, 16));
    v = min(v, __shfl_xor_sync(0xFFFFFFFFu, v, 8));
    v = min(v, __shfl_xor_sync(0xFFFFFFFFu, v, 4));
    v = min(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));
    v = min(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));
    return v;
}

__device__ __forceinline__ float2 unpack_h2(uint32_t u) {
    __half2 h;
    memcpy(&h, &u, 4);
    return __half22float2(h);
}

__device__ __forceinline__ uint32_t pack_h2(float a, float b) {
    __half2 h = __floats2half2_rn(a, b);
    uint32_t u;
    memcpy(&u, &h, 4);
    return u;
}

// =============================================================================================
// GGUF weight codecs (matches shaders/q4_codec.glsl)
// =============================================================================================
__device__ __forceinline__ float4 nib4(uint32_t w, uint32_t sh) {
    return make_float4((float)((w >> sh) & 15u), (float)((w >> (8u + sh)) & 15u), (float)((w >> (16u + sh)) & 15u),
                       (float)((w >> (24u + sh)) & 15u));
}

__device__ __forceinline__ float4 hi4(uint32_t w, uint32_t b) {
    return make_float4((float)((w >> b) & 1u) * 16.0f, (float)((w >> (b + 1u)) & 1u) * 16.0f,
                       (float)((w >> (b + 2u)) & 1u) * 16.0f, (float)((w >> (b + 3u)) & 1u) * 16.0f);
}

__device__ __forceinline__ float4 i8x4(uint32_t w) {
    return make_float4((float)(int8_t)(w & 0xFFu), (float)(int8_t)((w >> 8u) & 0xFFu),
                       (float)(int8_t)((w >> 16u) & 0xFFu), (float)(int8_t)((w >> 24u) & 0xFFu));
}

__device__ __forceinline__ uint32_t kbyte(uint32_t s0, uint32_t s1, uint32_t s2, uint32_t i) {
    const uint32_t word = (i >> 2) == 0u ? s0 : ((i >> 2) == 1u ? s1 : s2);
    return (word >> ((i & 3u) * 8u)) & 0xFFu;
}

__device__ __forceinline__ uint2 scale_min(uint32_t s0, uint32_t s1, uint32_t s2, uint32_t j) {
    if (j < 4u) return make_uint2(kbyte(s0, s1, s2, j) & 63u, kbyte(s0, s1, s2, j + 4u) & 63u);
    const uint32_t b = kbyte(s0, s1, s2, j + 4u);
    return make_uint2((b & 15u) | ((kbyte(s0, s1, s2, j - 4u) >> 6) << 4),
                      (b >> 4) | ((kbyte(s0, s1, s2, j) >> 6) << 4));
}

template <Codec C>
__device__ __forceinline__ void decode8(uint64_t w, uint64_t s, uint32_t cols, uint32_t row, uint32_t u, float4& a0, float4& a1) {
    if constexpr (C == Codec::Q8) {
        const uint2 wv = reinterpret_cast<const uint2*>(w)[row * (cols >> 3) + u];
        const float sc = reinterpret_cast<const float*>(s)[row * (cols >> 5) + (u >> 2)];
        a0 = f4_scale_add(i8x4(wv.x), sc, 0.0f);
        a1 = f4_scale_add(i8x4(wv.y), sc, 0.0f);
    } else if constexpr (C == Codec::F32) {
        const float4* W = reinterpret_cast<const float4*>(w);
        const uint32_t b = row * (cols >> 2) + u * 2u;
        a0 = W[b];
        a1 = W[b + 1u];
    } else if constexpr (C == Codec::Q6K) {
        // Q6_K repacked to 212 bytes (gq::repack_q6k_row): d | scales[16] | ql[128] | qh[64]; see C_Q6K in
        // shaders/q4_codec.glsl for the bit layout
        const uint32_t* W = reinterpret_cast<const uint32_t*>(w);
        const uint32_t b = (row * (cols >> 8) + (u >> 5)) * 53u;
        const uint32_t i0 = (u & 31u) * 8u, h = i0 >> 7, qt = (i0 >> 5) & 3u, l = i0 & 31u;
        const uint32_t si = h * 8u + qt * 2u + (l >> 4);
        const float sc = unpack_h2(W[b]).x * (float)((int32_t)(W[b + 1u + (si >> 2)] << (24u - (si & 3u) * 8u)) >> 24);
        const uint32_t ql = b + 5u + ((h * 64u + (qt & 1u) * 32u + l) >> 2), qh = b + 37u + ((h * 32u + l) >> 2);
        const uint32_t nsh = (qt >> 1) * 4u, hsh = qt * 2u;
        auto q6 = [&](uint32_t lo, uint32_t hi, uint32_t k) {
            return (float)(int)((((lo >> (8u * k + nsh)) & 15u) | (((hi >> (8u * k + hsh)) & 3u) << 4))) - 32.0f;
        };
        const uint32_t l0 = W[ql], l1 = W[ql + 1u], h0 = W[qh], h1 = W[qh + 1u];
        a0 = make_float4(q6(l0, h0, 0) * sc, q6(l0, h0, 1) * sc, q6(l0, h0, 2) * sc, q6(l0, h0, 3) * sc);
        a1 = make_float4(q6(l1, h1, 0) * sc, q6(l1, h1, 1) * sc, q6(l1, h1, 2) * sc, q6(l1, h1, 3) * sc);
    } else if constexpr (C == Codec::Q51) {
        const uint32_t* W = reinterpret_cast<const uint32_t*>(w);
        const uint32_t b = (row * (cols >> 5) + (u >> 2)) * 6u;
        const uint32_t h = (u >> 1) & 1u, part = u & 1u;
        const float2 dm = unpack_h2(W[b]);
        const uint32_t qh = W[b + 1u], hb = h * 16u + part * 8u;
        a0 = f4_scale_add(f4_add(nib4(W[b + 2u + part * 2u], h * 4u), hi4(qh, hb)), dm.x, dm.y);
        a1 = f4_scale_add(f4_add(nib4(W[b + 3u + part * 2u], h * 4u), hi4(qh, hb + 4u)), dm.x, dm.y);
    } else {
        constexpr uint32_t WORDS = (C == Codec::Q5K) ? 44u : 36u;
        constexpr uint32_t QS = (C == Codec::Q5K) ? 12u : 4u;
        const uint32_t* W = reinterpret_cast<const uint32_t*>(w);
        const uint32_t b = (row * (cols >> 8) + (u >> 5)) * WORDS;
        const uint32_t j = (u >> 2) & 7u;
        const uint32_t half_ = ((u >> 1) & 1u) * 4u + (u & 1u) * 2u;
        const float2 dd = unpack_h2(W[b]);
        const uint2 sm = scale_min(W[b + 1u], W[b + 2u], W[b + 3u], j);
        const float A = dd.x * (float)sm.x, O = -dd.y * (float)sm.y;
        const uint32_t q = b + QS + (j >> 1) * 8u + half_, sh = (j & 1u) * 4u;
        a0 = nib4(W[q], sh);
        a1 = nib4(W[q + 1u], sh);
        if constexpr (C == Codec::Q5K) {
            const uint32_t h0 = W[b + 4u + half_], h1 = W[b + 5u + half_];
            a0.x += (float)((h0 >> j) & 1u) * 16.0f;
            a0.y += (float)((h0 >> (8u + j)) & 1u) * 16.0f;
            a0.z += (float)((h0 >> (16u + j)) & 1u) * 16.0f;
            a0.w += (float)((h0 >> (24u + j)) & 1u) * 16.0f;
            a1.x += (float)((h1 >> j) & 1u) * 16.0f;
            a1.y += (float)((h1 >> (8u + j)) & 1u) * 16.0f;
            a1.z += (float)((h1 >> (16u + j)) & 1u) * 16.0f;
            a1.w += (float)((h1 >> (24u + j)) & 1u) * 16.0f;
        }
        a0 = f4_scale_add(a0, A, O);
        a1 = f4_scale_add(a1, A, O);
    }
}

// =============================================================================================
// Matvec / small-batch kernel (matches shaders/q4_matmul.comp)
// =============================================================================================
template <Codec C, bool Expert, bool SwiGLU, int Rows = NT>
__global__ void q4_matmul_kernel(uint64_t a0_ptr, uint64_t a1_ptr, uint64_t a2_ptr, uint64_t a3_ptr, uint64_t x_ptr,
                                 uint64_t y_ptr, uint32_t p0, uint32_t p1, uint32_t p2, uint32_t p3, uint32_t rows,
                                 uint32_t cols, uint32_t n_or_xmode, uint32_t x_stride, uint32_t y_stride,
                                 uint32_t post, float post_scale) {
    const uint32_t team = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 8u + team;
    if (row >= rows) return;
    const uint32_t chunks = cols / 16u;

    uint64_t w1, s1, w2, s2;
    uint32_t nt, out0;
    uint32_t xrow[Rows];

    if constexpr (Expert) {
        const ExpertEntry en = reinterpret_cast<const ExpertEntry*>(a0_ptr)[blockIdx.y];
        nt = en.count;
        out0 = en.start;
        w1 = en.base + p0;
        s1 = en.base + p1;
        w2 = en.base + p2;
        s2 = en.base + p3;
        const uint32_t* toks = reinterpret_cast<const uint32_t*>(a1_ptr);
#pragma unroll
        for (uint32_t t = 0; t < Rows; t++)
            xrow[t] = t < nt ? (n_or_xmode == 0u ? toks[en.start + t] : en.start + t) : 0u;
    } else {
        const uint32_t t0 = blockIdx.y * Rows;
        nt = min((uint32_t)Rows, n_or_xmode - t0);
        out0 = t0;
        w1 = a0_ptr;
        s1 = a1_ptr;
        w2 = a2_ptr;
        s2 = a3_ptr;
#pragma unroll
        for (uint32_t t = 0; t < Rows; t++)
            xrow[t] = t0 + t;
    }

    float acc1[Rows], acc2[Rows];
#pragma unroll
    for (uint32_t t = 0; t < Rows; t++) {
        acc1[t] = 0.0f;
        acc2[t] = 0.0f;
    }

    for (uint32_t c = lane; c < chunks; c += 32u) {
        float4 a0, a1, a2, a3;
        decode8<C>(w1, s1, cols, row, c * 2u, a0, a1);
        decode8<C>(w1, s1, cols, row, c * 2u + 1u, a2, a3);
        float4 b0, b1, b2, b3;
        if constexpr (SwiGLU) {
            decode8<C>(w2, s2, cols, row, c * 2u, b0, b1);
            decode8<C>(w2, s2, cols, row, c * 2u + 1u, b2, b3);
        }
#pragma unroll
        for (uint32_t t = 0; t < Rows; t++) {
            if (t >= nt) break;
            const float4* xs = reinterpret_cast<const float4*>(x_ptr + (uint64_t)xrow[t] * x_stride * 4u);
            const float4 x0 = __ldg(&xs[c * 4u]), x1 = __ldg(&xs[c * 4u + 1u]);
            const float4 x2 = __ldg(&xs[c * 4u + 2u]), x3 = __ldg(&xs[c * 4u + 3u]);
            acc1[t] += f4_dot(a0, x0) + f4_dot(a1, x1) + f4_dot(a2, x2) + f4_dot(a3, x3);
            if constexpr (SwiGLU) {
                acc2[t] += f4_dot(b0, x0) + f4_dot(b1, x1) + f4_dot(b2, x2) + f4_dot(b3, x3);
            }
        }
    }

#pragma unroll
    for (uint32_t t = 0; t < Rows; t++) {
        if (t >= nt) break;
        float r = warp_sum(acc1[t]);
        if constexpr (SwiGLU) r = d_silu(r) * warp_sum(acc2[t]);
        if (lane == 0u) {
            if constexpr (!Expert) {
                if (post == 1u) r = d_silu(r * post_scale);
            }
            reinterpret_cast<float*>(y_ptr + (uint64_t)(out0 + t) * y_stride * 4u)[row] = r;
        }
    }
}

// =============================================================================================
// On-the-fly Q8_1 activation quantization + __dp4a int8 matvec (for Codec::Q8, n <= NT)
// =============================================================================================
__global__ void quantize_x_q8_kernel(const float* x, int8_t* xq, float* xs, uint32_t cols, uint32_t x_stride) {
    // 1 warp (32 lanes) per 32-element block; grid = (cols / 32, n)
    const uint32_t blk = blockIdx.x, t = blockIdx.y, lane = threadIdx.x;
    const float v = x[(uint64_t)t * x_stride + blk * 32u + lane];
    const float amax = warp_max(fabsf(v));
    const float sc = amax > 0.0f ? amax / 127.0f : 0.0f;
    const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
    xq[(uint64_t)t * cols + blk * 32u + lane] = (int8_t)__float2int_rn(v * inv);
    if (lane == 0u) xs[(uint64_t)t * (cols >> 5) + blk] = sc;
}

template <bool Expert, bool SwiGLU>
__global__ void q4_matmul_q8_dp4a_kernel(uint64_t a0_ptr, uint64_t a1_ptr, uint64_t a2_ptr, uint64_t a3_ptr,
                                         const int8_t* xq, const float* xs, uint64_t y_ptr, uint32_t p0, uint32_t p1,
                                         uint32_t p2, uint32_t p3, uint32_t rows, uint32_t cols, uint32_t n_or_xmode,
                                         uint32_t y_stride, uint32_t post, float post_scale) {
    // 1 warp (32 lanes) per row, 8 rows per block (256 threads). Each lane processes 32-element Q8 blocks
    // (strided by 32 blocks = 1024 elements) using 8x __dp4a per block (4x int4 loads).
    const uint32_t team = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 8u + team;
    if (row >= rows) return;
    const uint32_t nblk = cols >> 5;

    uint64_t w1, s1, w2, s2;
    uint32_t nt, out0;
    uint32_t xrow[NT];

    if constexpr (Expert) {
        const ExpertEntry en = reinterpret_cast<const ExpertEntry*>(a0_ptr)[blockIdx.y];
        nt = en.count;
        out0 = en.start;
        w1 = en.base + p0;
        s1 = en.base + p1;
        w2 = en.base + p2;
        s2 = en.base + p3;
        const uint32_t* toks = reinterpret_cast<const uint32_t*>(a1_ptr);
#pragma unroll
        for (uint32_t t = 0; t < NT; t++)
            xrow[t] = t < nt ? (n_or_xmode == 0u ? toks[en.start + t] : en.start + t) : 0u;
    } else {
        const uint32_t t0 = blockIdx.y * NT;
        nt = min((uint32_t)NT, n_or_xmode - t0);
        out0 = t0;
        w1 = a0_ptr;
        s1 = a1_ptr;
        w2 = a2_ptr;
        s2 = a3_ptr;
#pragma unroll
        for (uint32_t t = 0; t < NT; t++) xrow[t] = t0 + t;
    }

    const int4* W1 = reinterpret_cast<const int4*>(w1) + (uint64_t)row * (cols >> 4);
    const float* S1 = reinterpret_cast<const float*>(s1) + (uint64_t)row * nblk;
    const int4* W2 = SwiGLU ? (reinterpret_cast<const int4*>(w2) + (uint64_t)row * (cols >> 4)) : nullptr;
    const float* S2 = SwiGLU ? (reinterpret_cast<const float*>(s2) + (uint64_t)row * nblk) : nullptr;

    float acc1[NT], acc2[NT];
#pragma unroll
    for (uint32_t t = 0; t < NT; t++) {
        acc1[t] = 0.0f;
        acc2[t] = 0.0f;
    }

    for (uint32_t b = lane; b < nblk; b += 32u) {
        const int4 w1a = __ldg(&W1[b * 2u]), w1b = __ldg(&W1[b * 2u + 1u]);
        const float sc1 = __ldg(&S1[b]);
        int4 w2a, w2b;
        float sc2 = 0.0f;
        if constexpr (SwiGLU) {
            w2a = __ldg(&W2[b * 2u]);
            w2b = __ldg(&W2[b * 2u + 1u]);
            sc2 = __ldg(&S2[b]);
        }
#pragma unroll
        for (uint32_t t = 0; t < NT; t++) {
            if (t >= nt) break;
            const int4* X = reinterpret_cast<const int4*>(xq + (uint64_t)xrow[t] * cols);
            const int4 xa = __ldg(&X[b * 2u]), xb = __ldg(&X[b * 2u + 1u]);
            const float xsc = __ldg(&xs[(uint64_t)xrow[t] * nblk + b]);
            int s = 0;
            s = __dp4a(w1a.x, xa.x, s);
            s = __dp4a(w1a.y, xa.y, s);
            s = __dp4a(w1a.z, xa.z, s);
            s = __dp4a(w1a.w, xa.w, s);
            s = __dp4a(w1b.x, xb.x, s);
            s = __dp4a(w1b.y, xb.y, s);
            s = __dp4a(w1b.z, xb.z, s);
            s = __dp4a(w1b.w, xb.w, s);
            acc1[t] = fmaf((float)s, sc1 * xsc, acc1[t]);
            if constexpr (SwiGLU) {
                int s2i = 0;
                s2i = __dp4a(w2a.x, xa.x, s2i);
                s2i = __dp4a(w2a.y, xa.y, s2i);
                s2i = __dp4a(w2a.z, xa.z, s2i);
                s2i = __dp4a(w2a.w, xa.w, s2i);
                s2i = __dp4a(w2b.x, xb.x, s2i);
                s2i = __dp4a(w2b.y, xb.y, s2i);
                s2i = __dp4a(w2b.z, xb.z, s2i);
                s2i = __dp4a(w2b.w, xb.w, s2i);
                acc2[t] = fmaf((float)s2i, sc2 * xsc, acc2[t]);
            }
        }
    }

#pragma unroll
    for (uint32_t t = 0; t < NT; t++) {
        if (t >= nt) break;
        float r = warp_sum(acc1[t]);
        if constexpr (SwiGLU) r = d_silu(r) * warp_sum(acc2[t]);
        if (lane == 0u) {
            if constexpr (!Expert) {
                if (post == 1u) r = d_silu(r * post_scale);
            }
            reinterpret_cast<float*>(y_ptr + (uint64_t)(out0 + t) * y_stride * 4u)[row] = r;
        }
    }
}

template <Codec C, bool Pair = false>
__global__ void q4_matmul_wide_kernel(uint64_t w1, uint64_t s1, uint64_t x_ptr, uint64_t y_ptr, uint32_t rows,
                                      uint32_t cols, uint32_t n, uint32_t x_stride, uint32_t y_stride, uint32_t post,
                                      float post_scale, uint64_t w_alt = 0, uint64_t y_alt = 0) {
    if constexpr (Pair)
        if (blockIdx.z) {
            w1 = w_alt;
            y_ptr = y_alt;
        }
    __shared__ float red[NT][8];
    const uint32_t tid = threadIdx.x, sg = tid >> 5, lane = tid & 31u;
    const uint32_t row = blockIdx.x;
    if (row >= rows) return;
    const uint32_t chunks = cols / 16u;
    const uint32_t t0 = blockIdx.y * NT;
    const uint32_t nt = min((uint32_t)NT, n - t0);

    float acc[NT];
#pragma unroll
    for (uint32_t t = 0; t < NT; t++) acc[t] = 0.0f;

    for (uint32_t c = tid; c < chunks; c += 256u) {
        float4 a0, a1, a2, a3;
        decode8<C>(w1, s1, cols, row, c * 2u, a0, a1);
        decode8<C>(w1, s1, cols, row, c * 2u + 1u, a2, a3);
#pragma unroll
        for (uint32_t t = 0; t < NT; t++) {
            if (t >= nt) break;
            const float4* xs = reinterpret_cast<const float4*>(x_ptr + (uint64_t)(t0 + t) * x_stride * 4u);
            const float4 x0 = xs[c * 4u], x1 = xs[c * 4u + 1u], x2 = xs[c * 4u + 2u], x3 = xs[c * 4u + 3u];
            acc[t] += f4_dot(a0, x0) + f4_dot(a1, x1) + f4_dot(a2, x2) + f4_dot(a3, x3);
        }
    }
#pragma unroll
    for (uint32_t t = 0; t < NT; t++) {
        if (t >= nt) break;
        const float r = warp_sum(acc[t]);
        if (lane == 0u) red[t][sg] = r;
    }
    __syncthreads();
    if (sg == 0u && lane < nt) {
        float tot = 0.0f;
#pragma unroll
        for (uint32_t i = 0; i < 8u; i++) tot += red[lane][i];
        if (post == 1u) tot = d_silu(tot * post_scale);
        reinterpret_cast<float*>(y_ptr + (uint64_t)(t0 + lane) * y_stride * 4u)[row] = tot;
    }
}

__global__ void q4_matmul_wide_q8_dp4a_kernel(uint64_t w1, uint64_t s1, const int8_t* xq, const float* xs,
                                              uint64_t y_ptr, uint32_t rows, uint32_t cols, uint32_t nt,
                                              uint32_t y_stride, uint32_t post, float post_scale) {
    __shared__ float red[NT][8];
    const uint32_t tid = threadIdx.x, sg = tid >> 5, lane = tid & 31u;
    const uint32_t row = blockIdx.x;
    if (row >= rows) return;
    const uint32_t nblk = cols >> 5;
    const int4* W1 = reinterpret_cast<const int4*>(w1) + (uint64_t)row * (cols >> 4);
    const float* S1 = reinterpret_cast<const float*>(s1) + (uint64_t)row * nblk;

    float acc[NT];
#pragma unroll
    for (uint32_t t = 0; t < NT; t++) acc[t] = 0.0f;

    for (uint32_t b = tid; b < nblk; b += 256u) {
        const int4 w1a = W1[b * 2u], w1b = W1[b * 2u + 1u];
        const float sc1 = S1[b];
#pragma unroll
        for (uint32_t t = 0; t < NT; t++) {
            if (t >= nt) break;
            const int4* X = reinterpret_cast<const int4*>(xq + (uint64_t)t * cols);
            const int4 xa = X[b * 2u], xb = X[b * 2u + 1u];
            const float xsc = xs[(uint64_t)t * nblk + b];
            int s = 0;
            s = __dp4a(w1a.x, xa.x, s); s = __dp4a(w1a.y, xa.y, s);
            s = __dp4a(w1a.z, xa.z, s); s = __dp4a(w1a.w, xa.w, s);
            s = __dp4a(w1b.x, xb.x, s); s = __dp4a(w1b.y, xb.y, s);
            s = __dp4a(w1b.z, xb.z, s); s = __dp4a(w1b.w, xb.w, s);
            acc[t] = fmaf((float)s, sc1 * xsc, acc[t]);
        }
    }
#pragma unroll
    for (uint32_t t = 0; t < NT; t++) {
        if (t >= nt) break;
        const float r = warp_sum(acc[t]);
        if (lane == 0u) red[t][sg] = r;
    }
    __syncthreads();
    if (sg == 0u && lane < nt) {
        float tot = 0.0f;
#pragma unroll
        for (uint32_t i = 0; i < 8u; i++) tot += red[lane][i];
        if (post == 1u) tot = d_silu(tot * post_scale);
        reinterpret_cast<float*>(y_ptr + (uint64_t)lane * y_stride * 4u)[row] = tot;
    }
}

// =============================================================================================
// Tensor Core WMMA GEMM kernel (64x64x32, 8 warps = 256 threads, pure-FP16 smem, 2 blocks/SM)
// =============================================================================================
template <Codec C, bool Expert, bool SwiGLU>
__global__ void __launch_bounds__(256, 2) q4_gemm_wmma_kernel(
    uint64_t a0_ptr, uint64_t a1_ptr, uint64_t a2_ptr, uint64_t a3_ptr,
    uint64_t x_ptr, uint64_t y_ptr, uint32_t p0, uint32_t p1, uint32_t p2, uint32_t p3,
    uint32_t rows, uint32_t cols, uint32_t n_or_xmode, uint32_t x_stride,
    uint32_t y_stride, uint32_t post, float post_scale) {
    using namespace nvcuda;
    constexpr uint32_t BM = 64, BN = 64, BK = 32, LDA = BK + 8, LDC = BM + 4;
    __shared__ __align__(16) __half Ws[BM * LDA];
    __shared__ __align__(16) __half Ws2[SwiGLU ? BM * LDA : 1];
    __shared__ __align__(16) __half Xs[BN * LDA];
    __shared__ float Cs[32 * LDC];  // 18.5 KB dense / 23.5 KB SWIGLU -> 2 blocks/SM in 48 KB

    const uint32_t tid = threadIdx.x, sg = tid >> 5;
    const uint32_t r0 = blockIdx.x * BM;

    uint64_t w1, s1, w2, s2;
    uint32_t ntok, out0;
    const uint32_t lr = tid / 4u, lk = (tid % 4u) * 8u;
    uint32_t xrow;
    bool tok_ok;

    if constexpr (Expert) {
        const ExpertEntry en = reinterpret_cast<const ExpertEntry*>(a0_ptr)[blockIdx.y];
        ntok = en.count;
        out0 = en.start;
        w1 = en.base + p0;
        s1 = en.base + p1;
        w2 = en.base + p2;
        s2 = en.base + p3;
        tok_ok = lr < ntok;
        const uint32_t* toks = reinterpret_cast<const uint32_t*>(a1_ptr);
        xrow = tok_ok ? (n_or_xmode == 0u ? toks[en.start + lr] : en.start + lr) : 0u;
    } else {
        const uint32_t t0 = blockIdx.y * BN;
        ntok = min(BN, n_or_xmode - t0);
        out0 = t0;
        w1 = a0_ptr;
        s1 = a1_ptr;
        w2 = a2_ptr;
        s2 = a3_ptr;
        tok_ok = lr < ntok;
        xrow = t0 + lr;
    }

    const uint32_t wrow = r0 + lr;
    const float4* xs = reinterpret_cast<const float4*>(x_ptr + (uint64_t)xrow * x_stride * 4u);

    const uint32_t rb = sg >> 1, tb_half = sg & 1u, tb0 = tb_half * 2u;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2], acc2[2];
#pragma unroll
    for (int j = 0; j < 2; j++) {
        wmma::fill_fragment(acc[j], 0.0f);
        if constexpr (SwiGLU) wmma::fill_fragment(acc2[j], 0.0f);
    }

    auto store_h8 = [](__half* dst, float4 a, float4 b) {
        auto bits = [](__half2 v) { return __half_as_ushort(v.x) | ((uint32_t)__half_as_ushort(v.y) << 16); };
        uint4 packed = make_uint4(bits(__floats2half2_rn(a.x, a.y)), bits(__floats2half2_rn(a.z, a.w)),
                                  bits(__floats2half2_rn(b.x, b.y)), bits(__floats2half2_rn(b.z, b.w)));
        *reinterpret_cast<uint4*>(dst) = packed;
    };

    auto load_tile = [&](uint32_t k0, float4& a, float4& b, float4& a2, float4& b2, float4& x0, float4& x1) {
        decode8<C>(w1, s1, cols, wrow, (k0 + lk) >> 3, a, b);
        if constexpr (SwiGLU) decode8<C>(w2, s2, cols, wrow, (k0 + lk) >> 3, a2, b2);
        x0 = make_float4(0, 0, 0, 0);
        x1 = make_float4(0, 0, 0, 0);
        if (tok_ok) {
            x0 = __ldg(&xs[(k0 + lk) / 4u]);
            x1 = __ldg(&xs[(k0 + lk) / 4u + 1u]);
        }
    };

    float4 ca, cb, ca2, cb2, cx0, cx1;
    if (cols > 0u) {
        load_tile(0u, ca, cb, ca2, cb2, cx0, cx1);
        store_h8(&Ws[lr * LDA + lk], ca, cb);
        if constexpr (SwiGLU) store_h8(&Ws2[lr * LDA + lk], ca2, cb2);
        store_h8(&Xs[lr * LDA + lk], cx0, cx1);
        __syncthreads();
    }

    for (uint32_t k0 = 0; k0 < cols; k0 += BK) {
        const bool has_next = (k0 + BK) < cols;
        float4 na, nb, na2, nb2, nx0, nx1;
        if (has_next) load_tile(k0 + BK, na, nb, na2, nb2, nx0, nx1);

#pragma unroll
        for (uint32_t kk = 0; kk < BK; kk += 16u) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa, fa2;
            wmma::load_matrix_sync(fa, &Ws[rb * 16u * LDA + kk], LDA);
            if constexpr (SwiGLU) wmma::load_matrix_sync(fa2, &Ws2[rb * 16u * LDA + kk], LDA);
#pragma unroll
            for (int j = 0; j < 2; j++) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
                wmma::load_matrix_sync(fb, &Xs[(tb0 + j) * 16u * LDA + kk], LDA);
                wmma::mma_sync(acc[j], fa, fb, acc[j]);
                if constexpr (SwiGLU) wmma::mma_sync(acc2[j], fa2, fb, acc2[j]);
            }
        }
        if (has_next) {
            __syncthreads();
            store_h8(&Ws[lr * LDA + lk], na, nb);
            if constexpr (SwiGLU) store_h8(&Ws2[lr * LDA + lk], na2, nb2);
            store_h8(&Xs[lr * LDA + lk], nx0, nx1);
            __syncthreads();
        }
    }

#pragma unroll
    for (uint32_t j = 0; j < 2u; j++) {
        if constexpr (SwiGLU) {
            for (int i = 0; i < acc[j].num_elements; i++) acc[j].x[i] = d_silu(acc[j].x[i]) * acc2[j].x[i];
        }
        if (ntok == BN && post == 0 && y_stride % 8 == 0) {
            float* dst = (float*)y_ptr + size_t(out0 + (tb0 + j) * 16) * y_stride + r0 + rb * 16;
            wmma::store_matrix_sync(dst, acc[j], y_stride, wmma::mem_col_major);
            continue;
        }
        wmma::store_matrix_sync(&Cs[tb_half * 16u * LDC + rb * 16u], acc[j], LDC, wmma::mem_col_major);
        __syncthreads();
        for (uint32_t i = tid; i < BM * 32u; i += 256u) {
            const uint32_t lt = i / BM, r = i % BM;
            const uint32_t t = (lt < 16u) ? (lt + j * 16u) : (32u + (lt - 16u) + j * 16u);
            if (t < ntok) {
                float v = Cs[lt * LDC + r];
                if constexpr (!Expert) {
                    if (post == 1u) v = d_silu(v * post_scale);
                }
                reinterpret_cast<float*>(y_ptr + (uint64_t)(out0 + t) * y_stride * 4u)[r0 + r] = v;
            }
        }
        __syncthreads();
    }
}

// =============================================================================================
// Tiled GEMM kernel (matches shaders/q4_gemm.comp: 64x64x32, 256 threads)
// =============================================================================================
template <Codec C, bool Expert, bool SwiGLU>
__global__ void q4_gemm_kernel(uint64_t a0_ptr, uint64_t a1_ptr, uint64_t a2_ptr, uint64_t a3_ptr,
                               uint64_t x_ptr, uint64_t y_ptr, uint32_t p0, uint32_t p1, uint32_t p2, uint32_t p3,
                               uint32_t rows, uint32_t cols, uint32_t n_or_xmode, uint32_t x_stride, uint32_t y_stride,
                               uint32_t post, float post_scale) {
    constexpr uint32_t BM = 64, BN = 64, BK = 32;
    __shared__ float Ws[BK][BM];
    __shared__ float Ws2[SwiGLU ? BK : 1][SwiGLU ? BM : 1];
    __shared__ float Xs[BK][BN];

    const uint32_t tid = threadIdx.x, ty = tid / 16u, tx = tid % 16u;
    const uint32_t r0 = blockIdx.x * BM;

    uint64_t w1, s1, w2, s2;
    uint32_t ntok, out0;
    const uint32_t lr = tid / 4u, lk = (tid % 4u) * 8u;
    uint32_t xrow;
    bool tok_ok;

    if constexpr (Expert) {
        const ExpertEntry en = reinterpret_cast<const ExpertEntry*>(a0_ptr)[blockIdx.y];
        ntok = en.count;
        out0 = en.start;
        w1 = en.base + p0;
        s1 = en.base + p1;
        w2 = en.base + p2;
        s2 = en.base + p3;
        tok_ok = lr < ntok;
        const uint32_t* toks = reinterpret_cast<const uint32_t*>(a1_ptr);
        xrow = tok_ok ? (n_or_xmode == 0u ? toks[en.start + lr] : en.start + lr) : 0u;
    } else {
        const uint32_t t0 = blockIdx.y * BN;
        ntok = min(BN, n_or_xmode - t0);
        out0 = t0;
        w1 = a0_ptr;
        s1 = a1_ptr;
        w2 = a2_ptr;
        s2 = a3_ptr;
        tok_ok = lr < ntok;
        xrow = t0 + lr;
    }

    const uint32_t wrow = r0 + lr;
    const float4* xs = reinterpret_cast<const float4*>(x_ptr + (uint64_t)xrow * x_stride * 4u);

    float4 acc[4], acc2[4];
#pragma unroll
    for (uint32_t i = 0; i < 4u; i++) {
        acc[i] = make_float4(0, 0, 0, 0);
        acc2[i] = make_float4(0, 0, 0, 0);
    }

    for (uint32_t k0 = 0; k0 < cols; k0 += BK) {
        float4 a, b;
        decode8<C>(w1, s1, cols, wrow, (k0 + lk) >> 3, a, b);
        Ws[lk + 0u][lr] = a.x; Ws[lk + 1u][lr] = a.y; Ws[lk + 2u][lr] = a.z; Ws[lk + 3u][lr] = a.w;
        Ws[lk + 4u][lr] = b.x; Ws[lk + 5u][lr] = b.y; Ws[lk + 6u][lr] = b.z; Ws[lk + 7u][lr] = b.w;
        if constexpr (SwiGLU) {
            float4 a2, b2;
            decode8<C>(w2, s2, cols, wrow, (k0 + lk) >> 3, a2, b2);
            Ws2[lk + 0u][lr] = a2.x; Ws2[lk + 1u][lr] = a2.y; Ws2[lk + 2u][lr] = a2.z; Ws2[lk + 3u][lr] = a2.w;
            Ws2[lk + 4u][lr] = b2.x; Ws2[lk + 5u][lr] = b2.y; Ws2[lk + 6u][lr] = b2.z; Ws2[lk + 7u][lr] = b2.w;
        }
        float4 x0 = make_float4(0, 0, 0, 0), x1 = make_float4(0, 0, 0, 0);
        if (tok_ok) {
            x0 = xs[(k0 + lk) / 4u];
            x1 = xs[(k0 + lk) / 4u + 1u];
        }
        Xs[lk + 0u][lr] = x0.x; Xs[lk + 1u][lr] = x0.y; Xs[lk + 2u][lr] = x0.z; Xs[lk + 3u][lr] = x0.w;
        Xs[lk + 4u][lr] = x1.x; Xs[lk + 5u][lr] = x1.y; Xs[lk + 6u][lr] = x1.z; Xs[lk + 7u][lr] = x1.w;
        __syncthreads();

#pragma unroll
        for (uint32_t k = 0; k < BK; k++) {
            const float4 av = reinterpret_cast<const float4*>(&Ws[k][ty * 4u])[0];
            const float4 bv = reinterpret_cast<const float4*>(&Xs[k][tx * 4u])[0];
            acc[0] = f4_mad(bv, av.x, acc[0]);
            acc[1] = f4_mad(bv, av.y, acc[1]);
            acc[2] = f4_mad(bv, av.z, acc[2]);
            acc[3] = f4_mad(bv, av.w, acc[3]);
            if constexpr (SwiGLU) {
                const float4 av2 = reinterpret_cast<const float4*>(&Ws2[k][ty * 4u])[0];
                acc2[0] = f4_mad(bv, av2.x, acc2[0]);
                acc2[1] = f4_mad(bv, av2.y, acc2[1]);
                acc2[2] = f4_mad(bv, av2.z, acc2[2]);
                acc2[3] = f4_mad(bv, av2.w, acc2[3]);
            }
        }
        __syncthreads();
    }

    auto lane_val = [](float4 v, uint32_t j) -> float { return j == 0 ? v.x : (j == 1 ? v.y : (j == 2 ? v.z : v.w)); };
#pragma unroll
    for (uint32_t j = 0; j < 4u; j++) {
        const uint32_t tok = tx * 4u + j;
        if (tok >= ntok) break;
        float* y = reinterpret_cast<float*>(y_ptr + (uint64_t)(out0 + tok) * y_stride * 4u);
#pragma unroll
        for (uint32_t i = 0; i < 4u; i++) {
            float r = lane_val(acc[i], j);
            if constexpr (SwiGLU) r = d_silu(r) * lane_val(acc2[i], j);
            if constexpr (!Expert) {
                if (post == 1u) r = d_silu(r * post_scale);
            }
            y[r0 + ty * 4u + i] = r;
        }
    }
}

// =============================================================================================
// Hyper-connections, PLE, RMSNorm, Conv1d, DeltaNet, Attention, MoE kernels
// =============================================================================================
__global__ void q4_hc_norm_kernel(const float* x, const float* w, float* out, uint32_t dim, uint32_t hc, float eps) {
    __shared__ float red[8];
    const uint32_t t = blockIdx.x, s = blockIdx.y, tid = threadIdx.x;
    const float* xr = x + (uint64_t)(t * hc + s) * dim;
    float ss = 0.0f;
    for (uint32_t i = tid; i < dim; i += 256u) ss += xr[i] * xr[i];
    ss = warp_sum(ss);
    if ((tid & 31u) == 0u) red[tid >> 5] = ss;
    __syncthreads();
    float tot = 0.0f;
    for (uint32_t i = 0; i < 8u; i++) tot += red[i];
    const float r = rsqrtf(tot / (float)dim + eps);
    float* o = out + (uint64_t)(t * hc + s) * dim;
    const float* wr = w + (uint64_t)s * dim;
    for (uint32_t i = tid; i < dim; i += 256u) o[i] = xr[i] * r * wr[i];
}

// An optional hc_combine of the block before (inj_in, blk), the norm, and this stream's part of the mixer's
// injection logits, inj_out[t][s][j] = sum_d winj[j][s][d] * out[t][s][d] (the logit of stream j is the sum of the
// parts over s): three launches in one (see HC_STEP in shaders/q4_hc.comp). hc <= 4, dim <= 4096.
__global__ void q4_hc_step_kernel(float* x, const float* w, float* out, const float* winj, float* inj_out,
                                  const float* inj_in, const float* blk, uint32_t dim, uint32_t hc, float eps) {
    __shared__ float red[8];
    __shared__ float redj[4][8];
    const uint32_t t = blockIdx.x, s = blockIdx.y, tid = threadIdx.x;
    float* xr = x + (uint64_t)(t * hc + s) * dim;
    float* o = out + (uint64_t)(t * hc + s) * dim;
    const float* wr = w + (uint64_t)s * dim;
    float coef = 0.0f;
    if (inj_in) {
        float lg = 0.0f;
        for (uint32_t k = 0; k < hc; k++) lg += inj_in[(t * hc + k) * hc + s];
        coef = 2.0f * d_sigmoid(lg / (float)hc);
    }
    float xv[16], wv[16], bv[16], wj[4][16];
#pragma unroll
    for (uint32_t k = 0; k < 16u; k++) {
        const uint32_t i = tid + 256u * k;
        const bool ok = i < dim;
        xv[k] = ok ? xr[i] : 0.0f;
        wv[k] = ok ? wr[i] : 0.0f;
        bv[k] = ok && inj_in ? blk[(uint64_t)t * dim + i] : 0.0f;
#pragma unroll
        for (uint32_t j = 0; j < 4u; j++)
            wj[j][k] = winj && j < hc && ok ? winj[(uint64_t)j * hc * dim + (uint64_t)s * dim + i] : 0.0f;
    }
    float ss = 0.0f;
#pragma unroll
    for (uint32_t k = 0; k < 16u; k++) {
        xv[k] += coef * bv[k];
        ss += xv[k] * xv[k];
    }
    if (inj_in) {
#pragma unroll
        for (uint32_t k = 0; k < 16u; k++) {
            const uint32_t i = tid + 256u * k;
            if (i < dim) xr[i] = xv[k];
        }
    }
    ss = warp_sum(ss);
    if ((tid & 31u) == 0u) red[tid >> 5] = ss;
    __syncthreads();
    float tot = 0.0f;
    for (uint32_t i = 0; i < 8u; i++) tot += red[i];
    const float r = rsqrtf(tot / (float)dim + eps);
    float pj[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (uint32_t k = 0; k < 16u; k++) {
        const uint32_t i = tid + 256u * k;
        const float v = xv[k] * r * wv[k];
        if (i < dim) o[i] = v;
#pragma unroll
        for (uint32_t j = 0; j < 4u; j++) pj[j] += wj[j][k] * v;
    }
    if (winj) {
#pragma unroll
        for (uint32_t j = 0; j < 4u; j++) {
            const float rj = warp_sum(pj[j]);
            if ((tid & 31u) == 0u) redj[j][tid >> 5] = rj;
        }
        __syncthreads();
        if (tid < hc) {
            float tj = 0.0f;
            for (uint32_t i = 0; i < 8u; i++) tj += redj[tid][i];
            inj_out[(t * hc + s) * hc + tid] = tj;
        }
    }
}

__global__ void q4_hc_mix_kernel(const float* xnorm, const float* gate, float* out, uint32_t dim, uint32_t hc) {
    const uint32_t d = blockIdx.x * 256u + threadIdx.x, t = blockIdx.y;
    if (d >= dim) return;
    const float* xs = xnorm + (uint64_t)t * hc * dim;
    const float* g = gate + (uint64_t)t * hc * dim;
    float acc = 0.0f;
    for (uint32_t s = 0; s < hc; s++) acc += xs[s * dim + d] * d_sigmoid(g[s * dim + d]);
    out[(uint64_t)t * dim + d] = acc / (float)hc;
}

__global__ void q4_hc_combine_kernel(float* x, const float* inj, const float* blk, uint32_t dim, uint32_t hc) {
    const uint32_t d = blockIdx.x * 256u + threadIdx.x, t = blockIdx.y;
    if (d >= dim) return;
    float* xr = x + (uint64_t)t * hc * dim;
    const float bv = blk[(uint64_t)t * dim + d];
    for (uint32_t s = 0; s < hc; s++)
        xr[s * dim + d] += 2.0f * d_sigmoid(inj[t * hc + s] / (float)hc) * bv;
}

__global__ void q4_hc_cat_kernel(const float* e, const float* h, float* out, uint32_t dim, uint32_t hc) {
    const uint32_t d = blockIdx.x * 256u + threadIdx.x, r = blockIdx.y;
    if (d >= 2u * dim) return;
    out[(uint64_t)r * 2u * dim + d] = d < dim ? e[(uint64_t)(r / hc) * dim + d] : h[(uint64_t)r * dim + (d - dim)];
}

__global__ void add_rmsnorm_kernel(float* x, const float* delta, const float* w, float* out, uint32_t dim, float eps) {
    __shared__ float red[8];
    const uint32_t t = blockIdx.x, tid = threadIdx.x;
    float* xr = x + (uint64_t)t * dim;
    float ss = 0.0f;
    for (uint32_t i = tid; i < dim; i += 256u) {
        float v = xr[i];
        if (delta) {
            v += delta[(uint64_t)t * dim + i];
            xr[i] = v;
        }
        ss += v * v;
    }
    ss = warp_sum(ss);
    if ((tid & 31u) == 0u) red[tid >> 5] = ss;
    __syncthreads();
    float tot = 0.0f;
    for (uint32_t i = 0; i < 8u; i++) tot += red[i];
    const float r = rsqrtf(tot / (float)dim + eps);
    float* o = out + (uint64_t)t * dim;
    for (uint32_t i = tid; i < dim; i += 256u) o[i] = xr[i] * r * (1.0f + w[i]);
}

__global__ void q4_ple_gate_kernel(const float* key_b, const float* val_b, const float* x_b, const float* wk_b,
                                   const float* wq_b, const float* wc_b, float* gated_b, float* pad_b, uint32_t D,
                                   uint32_t hc, uint32_t hist, float eps) {
    __shared__ float red[3][8];
    auto wg_sum = [&](float v, uint32_t slot) {
        v = warp_sum(v);
        if ((threadIdx.x & 31u) == 0u) red[slot][threadIdx.x >> 5] = v;
        __syncthreads();
        float tot = 0.0f;
        for (uint32_t i = 0; i < 8u; i++) tot += red[slot][i];
        return tot;
    };
    const uint32_t t = blockIdx.x, s = blockIdx.y, tid = threadIdx.x;
    const uint64_t row = (uint64_t)(t * hc + s) * D, wrow = (uint64_t)s * D;
    const float* key = key_b + row;
    const float* x = x_b + row;
    const float* value = val_b + (uint64_t)t * D;
    const float* wk = wk_b + wrow;
    const float* wq = wq_b + wrow;
    const float* wc = wc_b + wrow;
    float sk = 0.0f, sq = 0.0f;
    for (uint32_t i = tid; i < D; i += 256u) {
        sk += key[i] * key[i];
        sq += x[i] * x[i];
    }
    const float rk = rsqrtf(wg_sum(sk, 0u) / (float)D + eps);
    const float rq = rsqrtf(wg_sum(sq, 1u) / (float)D + eps);
    float dp = 0.0f;
    for (uint32_t i = tid; i < D; i += 256u) dp += key[i] * wk[i] * x[i] * wq[i];
    const float d = wg_sum(dp, 2u) * rk * rq * rsqrtf((float)D);
    const float sgn = d > 0.0f ? 1.0f : (d < 0.0f ? -1.0f : 0.0f);
    const float g = d_sigmoid(sgn * sqrtf(fmaxf(fabsf(d), 1e-6f)));
    __syncthreads();
    float sv = 0.0f;
    for (uint32_t i = tid; i < D; i += 256u) {
        const float v = g * value[i];
        sv += v * v;
    }
    const float rv = rsqrtf(wg_sum(sv, 0u) / (float)D + eps);
    float* gated = gated_b + row;
    float* pad = pad_b + (uint64_t)((hist + t) * hc + s) * D;
    for (uint32_t i = tid; i < D; i += 256u) {
        const float v = g * value[i];
        gated[i] = v;
        pad[i] = v * rv * wc[i];
    }
}

__global__ void q4_ple_conv_kernel(float* x, const float* gated, const float* pad, const float* w, uint32_t width,
                                   uint32_t kernel, uint32_t dil, uint32_t hist) {
    const uint32_t ch = blockIdx.x * 256u + threadIdx.x, t = blockIdx.y;
    if (ch >= width) return;
    float acc = 0.0f;
    for (uint32_t k = 0; k < kernel; k++)
        acc += w[ch * kernel + k] * pad[(uint64_t)(hist + t - (kernel - 1u - k) * dil) * width + ch];
    const uint64_t i = (uint64_t)t * width + ch;
    x[i] += gated[i] + d_silu(acc);
}

template <bool Snap>
__global__ void conv1d_kernel(float* data, const float* w, float* state, uint32_t n, uint32_t channels, uint64_t snap,
                              uint32_t snap_stride) {
    constexpr uint32_t K = 4;
    const uint32_t ch = blockIdx.x * 256u + threadIdx.x;
    if (ch >= channels) return;
    float wk[K], hist[K - 1];
#pragma unroll
    for (uint32_t k = 0; k < K; k++) wk[k] = w[ch * K + k];
#pragma unroll
    for (uint32_t k = 0; k < K - 1; k++) hist[k] = state[k * channels + ch];
    for (uint32_t t = 0; t < n; t++) {
        const uint32_t idx = t * channels + ch;
        const float in_ = data[idx];
        float acc = wk[K - 1] * in_;
#pragma unroll
        for (uint32_t k = 0; k < K - 1; k++) acc += wk[k] * hist[k];
#pragma unroll
        for (uint32_t k = 0; k < K - 2; k++) hist[k] = hist[k + 1];
        hist[K - 2] = in_;
        data[idx] = d_silu(acc);
        if constexpr (Snap) {
            if (t + 1u < n) {
                float* sn = reinterpret_cast<float*>(snap + (uint64_t)t * snap_stride);
#pragma unroll
                for (uint32_t k = 0; k < K - 1; k++) sn[k * channels + ch] = hist[k];
            }
        }
    }
#pragma unroll
    for (uint32_t k = 0; k < K - 1; k++) state[k * channels + ch] = hist[k];
}

template <bool Snap>
__global__ void deltanet_tiled_kernel(const float* qkv, const float* a, const float* b, const float* neg_a,
                                      const float* dt_bias, float* state, float* out_, uint32_t n, uint32_t conv_dim,
                                      uint32_t key_dim, uint32_t n_v_heads, uint32_t ratio, uint64_t snap,
                                      uint32_t snap_stride) {
    constexpr uint32_t KD = 128, DV = 128, VS = 16, KG = 8, KPER = KD / KG;
    __shared__ float qs[KD], ks[KD], part[KG][VS], dsh[VS], red[8];

    const uint32_t h = blockIdx.x, vs = blockIdx.y, tid = threadIdx.x;
    const uint32_t col = tid % VS, kg = tid / VS;
    const uint32_t kh = h % (n_v_heads / ratio), vcol = vs * VS + col;
    float* st = state + (uint64_t)h * KD * DV;
    float S[KPER];
#pragma unroll
    for (uint32_t i = 0; i < KPER; i++) S[i] = st[(kg * KPER + i) * DV + vcol];
    const float negA = neg_a[h], dtb = dt_bias[h];
    const float qscale = rsqrtf((float)KD);

    for (uint32_t t = 0; t < n; t++) {
        const float* row = qkv + (uint64_t)t * conv_dim;
        const float qv = row[kh * KD + tid], kv_ = row[key_dim + kh * KD + tid];
        const float sq = warp_sum(qv * qv), sk = warp_sum(kv_ * kv_);
        if ((tid & 31u) == 0u) {
            red[tid >> 5] = sq;
            red[4u + (tid >> 5)] = sk;
        }
        __syncthreads();
        float nq = 0.0f, nk = 0.0f;
        for (uint32_t i = 0; i < 4u; i++) {
            nq += red[i];
            nk += red[4u + i];
        }
        qs[tid] = qv * rsqrtf(nq + 1e-6f) * qscale;
        ks[tid] = kv_ * rsqrtf(nk + 1e-6f);
        __syncthreads();

        const float beta = d_sigmoid(b[t * n_v_heads + h]);
        const float decay = expf(negA * d_softplus(a[t * n_v_heads + h] + dtb));
        float p = 0.0f;
#pragma unroll
        for (uint32_t i = 0; i < KPER; i++) {
            S[i] *= decay;
            p += S[i] * ks[kg * KPER + i];
        }
        part[kg][col] = p;
        __syncthreads();
        if (kg == 0u) {
            float kvm = 0.0f;
#pragma unroll
            for (uint32_t g = 0; g < KG; g++) kvm += part[g][col];
            dsh[col] = (row[2u * key_dim + h * DV + vcol] - kvm) * beta;
        }
        __syncthreads();
        const float d = dsh[col];
        p = 0.0f;
#pragma unroll
        for (uint32_t i = 0; i < KPER; i++) {
            S[i] += ks[kg * KPER + i] * d;
            p += S[i] * qs[kg * KPER + i];
        }
        part[kg][col] = p;
        __syncthreads();
        if (kg == 0u) {
            float o = 0.0f;
#pragma unroll
            for (uint32_t g = 0; g < KG; g++) o += part[g][col];
            out_[(uint64_t)t * n_v_heads * DV + h * DV + vcol] = o;
        }
        __syncthreads();
        if constexpr (Snap) {
            if (t + 1u < n) {
                float* sn = reinterpret_cast<float*>(snap + (uint64_t)t * snap_stride + (uint64_t)h * KD * DV * 4u);
#pragma unroll
                for (uint32_t i = 0; i < KPER; i++) sn[(kg * KPER + i) * DV + vcol] = S[i];
            }
        }
    }
#pragma unroll
    for (uint32_t i = 0; i < KPER; i++) st[(kg * KPER + i) * DV + vcol] = S[i];
}

__global__ void gated_norm_sigmoid_kernel(float* o, const float* z, const float* w, uint32_t n_heads, float eps) {
    __shared__ float red[4];
    const uint32_t t = blockIdx.x, h = blockIdx.y, tid = threadIdx.x;
    const uint32_t idx = (t * n_heads + h) * 128u + tid;
    const float v = o[idx];
    const float ss = warp_sum(v * v);
    if ((tid & 31u) == 0u) red[tid >> 5] = ss;
    __syncthreads();
    float tot = 0.0f;
    for (uint32_t i = 0; i < 4u; i++) tot += red[i];
    const float g = d_sigmoid(z[idx]);
    o[idx] = v * rsqrtf(tot / 128.0f + eps) * w[tid] * g;
}

__global__ void qk_norm_rope_kv16_kernel(const float* qg, const float* k, const float* v, float* q_out,
                                         uint32_t* kcache, uint32_t* vcache, const float* qn, const float* kn,
                                         const float* rope, uint32_t pos_val, const AttnDynParams* dyn,
                                         uint32_t n_heads, uint32_t n_kv, uint32_t rope_dim, float eps) {
    constexpr uint32_t D = 256;
    __shared__ float sh[D], sk[D], red[8];
    const uint32_t pos = dyn ? dyn->pos : pos_val;
    const uint32_t t = blockIdx.x, hh = blockIdx.y, d = threadIdx.x;
    const bool is_q = hh < n_heads;
    const uint32_t h = is_q ? hh : hh - n_heads;
    const float x = is_q ? qg[(t * n_heads + h) * 2u * D + d] : k[(t * n_kv + h) * D + d];
    const float ss = warp_sum(x * x);
    if ((d & 31u) == 0u) red[d >> 5] = ss;
    __syncthreads();
    float tot = 0.0f;
    for (uint32_t i = 0; i < 8u; i++) tot += red[i];
    const float w = (is_q ? qn : kn)[d];
    float y = x * rsqrtf(tot / (float)D + eps) * (1.0f + w);
    sh[d] = y;
    __syncthreads();
    const uint32_t p = pos + t, half_ = rope_dim / 2u;
    if (d < rope_dim) {
        const uint32_t i = d % half_;
        const float* rp = rope + (uint64_t)p * rope_dim;
        const float c = rp[2u * i], s = rp[2u * i + 1u];
        y = d < half_ ? sh[d] * c - sh[d + half_] * s : sh[d] * c + sh[i] * s;
    }
    sk[d] = y;
    __syncthreads();
    if (is_q) {
        q_out[(t * n_heads + h) * D + d] = y;
    } else if ((d & 1u) == 0u) {
        const uint64_t ci = ((uint64_t)(p * n_kv + h) * D + d) / 2u;
        const uint64_t vi = (uint64_t)(t * n_kv + h) * D + d;
        kcache[ci] = pack_h2(y, sk[d + 1u]);
        vcache[ci] = pack_h2(v[vi], v[vi + 1u]);
    }
}

template <bool Qsa>
__global__ void attention_kv16_kernel(const float* q, const uint8_t* kcache, const uint8_t* vcache, float* part,
                                      uint32_t pos_val, uint32_t n_heads, uint32_t n_kv, uint32_t chunk_val,
                                      uint32_t n_split, const AttnDynParams* dyn, float scale,
                                      const uint32_t* mask_base, uint32_t cr, uint32_t mask_words) {
    constexpr uint32_t D = 256, PART = D + 2;
    __shared__ float sm[8], sl[8], sacc[8][D];

    const uint32_t pos = dyn ? dyn->pos : pos_val;
    const uint32_t chunk = dyn ? dyn->chunk : chunk_val;
    const uint32_t t = blockIdx.x, h = blockIdx.y, z = blockIdx.z;
    const uint32_t tid = threadIdx.x, sg = tid >> 5, lane = tid & 31u;
    const uint32_t kvh = h / (n_heads / n_kv), len = pos + t + 1u;
    const uint32_t jb = z * chunk, je = min(len, jb + chunk);
    const float4* q4 = reinterpret_cast<const float4*>(q + (uint64_t)(t * n_heads + h) * D);
    const float4 qa = f4_scale_add(q4[lane * 2u], scale, 0.0f);
    const float4 qb = f4_scale_add(q4[lane * 2u + 1u], scale, 0.0f);

    float m = -1e30f, l = 0.0f;
    float4 oa = make_float4(0, 0, 0, 0), ob = make_float4(0, 0, 0, 0);
    const uint32_t* mask = Qsa ? (mask_base + (uint64_t)t * mask_words) : nullptr;
    const uint32_t tail = Qsa ? ((len / cr) * cr) : 0u;

    for (uint32_t j = jb + sg; j < je; j += 8u) {
        if constexpr (Qsa) {
            const uint32_t blk = j / cr;
            if (j < tail && (mask[blk >> 5] & (1u << (blk & 31u))) == 0u) continue;
        }
        const uint64_t off = (uint64_t)(j * n_kv + kvh) * (D * 2u);
        const uint4 kw = reinterpret_cast<const uint4*>(kcache + off)[lane];
        const uint4 vw = reinterpret_cast<const uint4*>(vcache + off)[lane];
        const float2 k0 = unpack_h2(kw.x), k1 = unpack_h2(kw.y), k2 = unpack_h2(kw.z), k3 = unpack_h2(kw.w);
        const float2 v0 = unpack_h2(vw.x), v1 = unpack_h2(vw.y), v2 = unpack_h2(vw.z), v3 = unpack_h2(vw.w);
        const float4 ka = make_float4(k0.x, k0.y, k1.x, k1.y), kb = make_float4(k2.x, k2.y, k3.x, k3.y);
        const float4 va = make_float4(v0.x, v0.y, v1.x, v1.y), vb = make_float4(v2.x, v2.y, v3.x, v3.y);
        const float s = warp_sum(f4_dot(qa, ka) + f4_dot(qb, kb));
        const float mn = fmaxf(m, s), corr = expf(m - mn), p = expf(s - mn);
        l = l * corr + p;
        oa = f4_mad(va, p, f4_scale_add(oa, corr, 0.0f));
        ob = f4_mad(vb, p, f4_scale_add(ob, corr, 0.0f));
        m = mn;
    }

    if (lane == 0u) {
        sm[sg] = m;
        sl[sg] = l;
    }
    sacc[sg][lane * 8u + 0u] = oa.x; sacc[sg][lane * 8u + 1u] = oa.y;
    sacc[sg][lane * 8u + 2u] = oa.z; sacc[sg][lane * 8u + 3u] = oa.w;
    sacc[sg][lane * 8u + 4u] = ob.x; sacc[sg][lane * 8u + 5u] = ob.y;
    sacc[sg][lane * 8u + 6u] = ob.z; sacc[sg][lane * 8u + 7u] = ob.w;
    __syncthreads();

    float M = -1e30f;
    for (uint32_t i = 0; i < 8u; i++) if (sl[i] > 0.0f) M = fmaxf(M, sm[i]);
    float L = 0.0f, o = 0.0f;
    for (uint32_t i = 0; i < 8u; i++) {
        const float c = sl[i] > 0.0f ? expf(sm[i] - M) : 0.0f;
        L += sl[i] * c;
        o += sacc[i][tid] * c;
    }
    float* pout = part + (uint64_t)((t * n_heads + h) * n_split + z) * PART;
    pout[2u + tid] = o;
    if (tid == 0u) {
        pout[0] = M;
        pout[1] = L;
    }
}

__global__ void attn_combine_kernel(const float* part_base, const float* qg, float* out_, uint32_t n_heads, uint32_t n_split) {
    constexpr uint32_t D = 256, PART = D + 2;
    const uint32_t t = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    const float* part = part_base + (uint64_t)(t * n_heads + h) * n_split * PART;
    float M = -1e30f;
    for (uint32_t z = 0; z < n_split; z++)
        if (part[z * PART + 1u] > 0.0f) M = fmaxf(M, part[z * PART]);
    float L = 0.0f, o = 0.0f;
    for (uint32_t z = 0; z < n_split; z++) {
        const float l = part[z * PART + 1u];
        if (l <= 0.0f) continue;
        const float c = expf(part[z * PART] - M);
        L += l * c;
        o += part[z * PART + 2u + d] * c;
    }
    const float gate = qg[(t * n_heads + h) * 2u * D + D + d];
    out_[(t * n_heads + h) * D + d] = (o / L) * d_sigmoid(gate);
}

__global__ void moe_route_kernel(const float* logits, uint32_t* sel, float* selw, uint32_t n_experts, uint32_t top_k,
                                 uint32_t* host_ids, const float* input, float* host_input, int hidden) {
    if (host_input)
        for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
            size_t j = size_t(blockIdx.x) * hidden + i;
            host_input[j] = input[j];
        }
    constexpr uint32_t PER = 4;
    __shared__ float s_val[8];
    __shared__ uint32_t s_idx[8];

    auto block_max = [&](float v) {
        v = warp_max(v);
        if ((threadIdx.x & 31u) == 0u) s_val[threadIdx.x >> 5] = v;
        __syncthreads();
        float r = s_val[0];
        for (uint32_t i = 1; i < 8u; i++) r = fmaxf(r, s_val[i]);
        __syncthreads();
        return r;
    };
    auto block_sum = [&](float v) {
        v = warp_sum(v);
        if ((threadIdx.x & 31u) == 0u) s_val[threadIdx.x >> 5] = v;
        __syncthreads();
        float r = 0.0f;
        for (uint32_t i = 0; i < 8u; i++) r += s_val[i];
        __syncthreads();
        return r;
    };

    const uint32_t t = blockIdx.x, tid = threadIdx.x, E = n_experts;
    const float* lg = logits + (uint64_t)t * E;
    float p[PER];
    float mx = -1e30f;
#pragma unroll
    for (uint32_t j = 0; j < PER; j++) {
        const uint32_t e = tid + 256u * j;
        p[j] = e < E ? lg[e] : -1e30f;
        mx = fmaxf(mx, p[j]);
    }
    mx = block_max(mx);
    float s = 0.0f;
#pragma unroll
    for (uint32_t j = 0; j < PER; j++) {
        const uint32_t e = tid + 256u * j;
        p[j] = e < E ? expf(p[j] - mx) : 0.0f;
        s += p[j];
    }
    s = block_sum(s);
#pragma unroll
    for (uint32_t j = 0; j < PER; j++) p[j] = (tid + 256u * j) < E ? p[j] / s : -1.0f;

    float chosen_p = 0.0f, total = 0.0f;
    uint32_t chosen_e = 0u;
    for (uint32_t k = 0; k < top_k; k++) {
        float bv = -1.0f;
        uint32_t bi = 0xFFFFFFFFu;
#pragma unroll
        for (uint32_t j = 0; j < PER; j++)
            if (p[j] > bv) {
                bv = p[j];
                bi = tid + 256u * j;
            }
        const float m = warp_max(bv);
        const uint32_t mi = warp_min_u32(bv == m ? bi : 0xFFFFFFFFu);
        if ((tid & 31u) == 0u) {
            s_val[tid >> 5] = m;
            s_idx[tid >> 5] = mi;
        }
        __syncthreads();
        float M = s_val[0];
        uint32_t I = s_idx[0];
        for (uint32_t i = 1; i < 8u; i++)
            if (s_val[i] > M || (s_val[i] == M && s_idx[i] < I)) {
                M = s_val[i];
                I = s_idx[i];
            }
        __syncthreads();
#pragma unroll
        for (uint32_t j = 0; j < PER; j++)
            if (tid + 256u * j == I) p[j] = -1.0f;
        if (tid == k) {
            chosen_p = M;
            chosen_e = I;
        }
        total += M;
    }
    if (tid < top_k) {
        selw[t * top_k + tid] = chosen_p / total;
        sel[t * top_k + tid] = chosen_e;
        if (host_ids)
            host_ids[t * top_k + tid] = chosen_e;
    }
}

__global__ void moe_combine_hc_kernel(float* x, const float* inj, const float* sgate, const float* sy,
                                      const float* ey, const __half* cy16, const uint32_t* row_ids, const float* selw,
                                      uint32_t dim, uint32_t hc, uint32_t top_k, uint32_t gpu_rows, uint32_t inj_parts) {
    const uint32_t d = blockIdx.x * 256u + threadIdx.x, t = blockIdx.y;
    if (d >= dim) return;
    float blk = d_sigmoid(sgate[t]) * sy[(uint64_t)t * dim + d];
    const uint32_t base = t * top_k;
    for (uint32_t k = 0; k < top_k; k++) {
        const uint32_t r = row_ids[base + k];
        const float w = selw[base + k];
        const float v = (r < gpu_rows) ? ey[(uint64_t)r * dim + d]
                                       : __half2float(cy16[(uint64_t)(r - gpu_rows) * dim + d]);
        blk += w * v;
    }
    float* xr = x + (uint64_t)t * hc * dim;
    for (uint32_t s = 0; s < hc; s++) {
        float lg;
        if (inj_parts) {  // per-stream parts [t][k][s] written by q4_hc_step_kernel
            lg = 0.0f;
            for (uint32_t k = 0; k < hc; k++) lg += inj[(t * hc + k) * hc + s];
        } else {
            lg = inj[t * hc + s];
        }
        xr[s * dim + d] += 2.0f * d_sigmoid(lg / (float)hc) * blk;
    }
}

// =============================================================================================
// Host helpers & Backend
// =============================================================================================
uint32_t groups(uint32_t n, uint32_t per) { return (n + per - 1) / per; }
size_t align256(size_t v) { return (v + 255) & ~size_t(255); }

void unpack_q8_row(const uint8_t* src, int cols, uint8_t* w, float* s) {
    for (int j = 0; j < cols; j += 32, src += 34) {
        uint16_t h;
        std::memcpy(&h, src, 2);
        s[j / 32] = ck::half_to_f32(h);
        std::memcpy(w + j, src + 2, 32);
    }
}

size_t expert_part_bytes(const gq::GMat& m) {
    if (m.type == GType::Q8_0) return align256((size_t)m.rows * m.cols) + align256((size_t)m.rows * (m.cols / 32) * 4);
    if (m.type == GType::Q6_K) return align256((size_t)m.rows * gq::q6k_row_bytes(m.cols));
    return align256(m.nbytes());
}

#include "qwen4_cuda_prompt.cuh"

void check_blas(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("cuBLAS call failed with status " + std::to_string((int)status));
}
bool enabled(const char* variable, bool fallback) {
    const char* value = std::getenv(variable);
    return value ? std::atoi(value) != 0 : fallback;
}
bool native_expert_layout(GType type) { return type != GType::Q8_0 && type != GType::Q6_K; }
struct QsaUpdate {
    int layer;
    bool projected = false;
};
struct CM {
    uint64_t w = 0, s = 0;
    int rows = 0, cols = 0;
    bool q8 = false, q6k = false;  // neither: f32
};
struct CHc {
    uint64_t norm = 0;
    CM down, up, inject;
    bool has_inject = false;
};

struct CLayer {
    CHc hc_attn, hc_ffn;
    CM index_q, index_k;
    uint64_t index_q_norm = 0, index_k_norm = 0;
    CM q, k, v, o;
    uint64_t qn = 0, kn = 0;
    CM qkv, z, out, alpha, beta;
    uint64_t conv = 0, neg_a = 0, dt_bias = 0, lnorm = 0;
    CM ple_key, ple_value;
    uint64_t ple_wk = 0, ple_wq = 0, ple_wc = 0, ple_conv = 0;
    CM router, sgate, sh_gate, sh_up, sh_down;
    uint32_t off_up = 0, off_down = 0, s_gate = 0, s_up = 0, s_down = 0;
    size_t slot_size = 0;
    int cls = 0;
    Codec cu = Codec::Q4K, cd = Codec::Q8;
};

class CudaArena {
public:
    ~CudaArena() {
        for (void* p : chunks_) cudaFree(p);
    }
    uint64_t alloc(size_t size) {
        size = align256(size);
        if (size > CHUNK) {
            void* p = nullptr;
            CUDA_CHECK(cudaMalloc(&p, size));
            chunks_.push_back(p);
            allocated_ += size;
            return reinterpret_cast<uint64_t>(p);
        }
        if (!cur_ || used_ + size > CHUNK) {
            void* p = nullptr;
            CUDA_CHECK(cudaMalloc(&p, CHUNK));
            chunks_.push_back(p);
            cur_ = reinterpret_cast<uint8_t*>(p);
            used_ = 0;
            allocated_ += CHUNK;
        }
        uint64_t addr = reinterpret_cast<uint64_t>(cur_ + used_);
        used_ += size;
        return addr;
    }
    size_t allocated() const { return allocated_; }

private:
    std::vector<void*> chunks_;
    uint8_t* cur_ = nullptr;
    size_t used_ = 0, allocated_ = 0;
};

class Qwen4Cuda final : public Backend {
public:
    Qwen4Cuda(const Q4Config& c, const Q4Weights& w, int max_ctx, const VulkanOptions& opt)
        : c_(c), w_(w), max_ctx_(max_ctx), opt_(opt), cpu_(expert_threads(opt.threads)), qsa_(c, w, max_ctx, cpu_) {
        if (c.head_dim != 256 || c.lin_k_dim != 128 || c.lin_v_dim != 128 || c.conv_kernel != 4 || c.hidden % 256 ||
            c.n_experts > 1024 || c.rope_dim > 256)
            throw std::runtime_error("model dimensions not supported by the CUDA kernels");
        int dev = 0;
        CUDA_CHECK(cudaGetDevice(&dev));
        cudaSetDeviceFlags(cudaDeviceScheduleSpin);  // low-latency sync on WDDM/Linux
        cudaDeviceProp prop{};
        CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
        std::fprintf(stderr, "[cuda] %s | SM %d.%d | SMs %d | VRAM %.1f GB\n", prop.name, prop.major, prop.minor,
                     prop.multiProcessorCount, prop.totalGlobalMem / 1073741824.0);
        CUDA_CHECK(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
        CUDA_CHECK(cudaStreamCreateWithFlags(&copy_stream_, cudaStreamNonBlocking));
        CUDA_CHECK(cudaEventCreateWithFlags(&route_done_, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&fill_done_, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&chain_done_, cudaEventDisableTiming));

        const bool ada = std::strcmp(prop.name, "NVIDIA GeForce RTX 4090") == 0;
        route_handoff_ = prop.canMapHostMemory && enabled("QW_ROUTE_HANDOFF", ada);
        shared_arena_ = enabled("QW_SHARED_ARENA", ada);
        gpu_select_ = enabled("QW_GPU_SELECT", ada);
        draft_vocab_ =
            std::getenv("QW_DRAFT_VOCAB") ? std::max(0, std::atoi(std::getenv("QW_DRAFT_VOCAB"))) : (ada ? 65536 : 0);
        prompt_fast_ = enabled("QW_CUDA_PROMPT", true) && prop.major >= 8;
        project_qsa_ = prompt_fast_ && enabled("QW_PROJECT_QSA", false);
        // GPU sparse selection trades some lower-ranked logit fidelity for prompt throughput.
        sparse_ = prompt_fast_ && enabled("QW_SPARSE_PROMPT", false) && prop.sharedMemPerBlock >= 48 * 1024;
        tune_prompt_cache_ = ada && c.hidden == 2560 && c.n_layers == 48 && c.n_experts == 512;
        if (prompt_fast_) {
            check_blas(cublasCreate(&blas_));
            check_blas(cublasSetStream(blas_, stream_));
        }
        use_dp4a_ = std::getenv("QW_DP4A") != nullptr;
        use_graph_ = std::getenv("QW_GRAPH") != nullptr;
        if (const char* ev = std::getenv("QW_PROFILE")) sync_head_ = std::atoi(ev) == 2;
        draft_ = w.has_mtp ? std::max(0, std::min(opt.draft, NT - 1)) : 0;
        mtp_steps_ = draft_;
        if (const char* suffix = std::getenv("QW_SUFFIX_DRAFT"); suffix && draft_)
            draft_ = std::clamp(std::atoi(suffix), draft_, NT - 1);
        if (const char* tp = std::getenv("QW_TRACE")) trace_ = std::fopen(tp, "ab");

        size_t free_b = 0, total_b = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
        const uint64_t nvml_free = qw_system_free_vram(prop.name);
        sys_free0_ = nvml_free ? std::min<size_t>(free_b, (size_t)nvml_free) : free_b;
        if (const char* lim = std::getenv("QW_VRAM_LIMIT_MB")) {
            const size_t cap = ((size_t)std::max(0ll, std::atoll(lim)) << 20) + VRAM_MARGIN;
            sys_free0_ = sys_free0_ ? std::min(sys_free0_, cap) : cap;
        }

        upload_weights();
        alloc_state();
        setup_experts();
        if (const char* ev = std::getenv("QW_STREAM_MIN")) stream_min_ = std::max(0, std::atoi(ev));  // 0 = off
        if (const char* ev = std::getenv("QW_STREAM_CHUNK")) stream_chunk_ = std::max(1, std::min(NMAX, std::atoi(ev)));
        if (const char* ev = std::getenv("QW_STREAM_THREADS")) stream_threads_ = std::max(1, std::atoi(ev));
        build_arena();
        reset();
        warm_experts();
    }

    ~Qwen4Cuda() override {
        if (filling_) fills_landed();  // the repack threads write into the staging buffer
        if (stream_thread_.joinable()) { stream_synced(INT_MAX); stream_thread_.join(); }
        cudaDeviceSynchronize();
        if (std::getenv("QW_GPU_PROFILE"))
            std::fprintf(stderr, "[cuda] sparse attention batches %llu\n", (unsigned long long)sparse_batches_);
        if (blas_)
            cublasDestroy(blas_);
        std::fprintf(stderr, "[cuda] expert lookups: %llu on the GPU (cached), %llu on the CPU; %llu cache fills\n",
                     (unsigned long long)hits_, (unsigned long long)misses_, (unsigned long long)fills_);
        std::fprintf(stderr, "[cuda] %llu experts computed on the CPU; %llu lookups left out (QW_TAIL_SKIP=%d)\n",
                     (unsigned long long)cpu_exp_n_, (unsigned long long)skipped_, tail_skip_);
        if (xcopied_)
            std::fprintf(stderr, "[cuda] %llu more lookups on the GPU from experts copied for one layer; %llu experts copied inside a layer "
                                 "(%.0f%% of a layer's missed experts on average)\n",
                         (unsigned long long)direct_, (unsigned long long)xcopied_, xfrac_n_ ? 100.0 * xfrac_sum_ / xfrac_n_ : 0.0);
        if (streamed_)
            std::fprintf(stderr, "[cuda] prompt reading: %llu lookups on experts streamed to the GPU (%.1f GB sent); "
                                 "%.2fs waiting for them, %.2fs giving the VRAM back to the cache\n",
                         (unsigned long long)streamed_, stream_bytes_ / 1073741824.0, t_swait_, t_sback_);
        if (std::getenv("QW_PROFILE")) {
            std::fprintf(stderr, "[cuda] moe time: %.2fs waiting for the GPU, %.2fs CPU experts, %.2fs cache fills\n",
                         t_gpu_, t_cpu_, t_fill_);
            std::fprintf(stderr, "[cuda] pass tail (output head and final wait): %.2fs trunk, %.2fs draft\n",
                         t_tail_, t_mtail_);
        }
        save_stats();
        if (trace_) std::fclose(trace_);
        if (pred_ready_) {
            if (pred_job_.valid()) pred_job_.get();
            pred_.save();
        }
        for (auto& [k, g] : pre_moe_graphs_) cudaGraphExecDestroy(g);
        for (auto& [k, g] : shared_graphs_) cudaGraphExecDestroy(g);
        for (void* p : dev_bufs_) cudaFree(p);
        for (void* p : host_bufs_) cudaFreeHost(p);
        if (route_done_) cudaEventDestroy(route_done_);
        if (fill_done_) cudaEventDestroy(fill_done_);
        if (chain_done_) cudaEventDestroy(chain_done_);
        if (stream_) cudaStreamDestroy(stream_);
        if (copy_stream_) cudaStreamDestroy(copy_stream_);
    }

    static int expert_threads(int requested) {
        if (requested > 0) return requested;
        const int hw = (int)std::thread::hardware_concurrency();
        return std::max(1, hw >= 16 ? hw / 2 : hw - 2);
    }

    void warm_experts() {
        auto t0 = std::chrono::steady_clock::now();
        std::vector<int> keys;
        for (int k = 0; k < (int)n_keys(); k++)
            if (where_[k].first < 0) keys.push_back(k);
        std::stable_sort(keys.begin(), keys.end(), [&](int a, int b) { return usage_[a] > usage_[b]; });
        std::atomic<size_t> next{0}, bytes{0};
        std::atomic<unsigned> sink{0};
        cpu_.parallel_for(cpu_.size(), [&](int64_t, int64_t) {
            unsigned sum = 0;
            size_t done = 0;
            for (size_t i; (i = next.fetch_add(1)) < keys.size();) {
                const int l = keys[i] / c_.n_experts, e = keys[i] % c_.n_experts;
                for (const gq::GMat* st : {&w_.layers[l].ex_gate, &w_.layers[l].ex_up, &w_.layers[l].ex_down}) {
                    if (shared_arena_ && arena_ready_ && native_expert_layout(st->type))
                        continue;
                    const gq::GMat m = st->slice(e);
                    for (size_t o = 0; o < m.nbytes(); o += 4096) sum += m.data[o];
                    done += m.nbytes();
                }
            }
            sink += sum;
            bytes += done;
        });
        std::fprintf(stderr, "[cuda] touched %.1f GB of experts in RAM in %.1fs\n", bytes / 1073741824.0,
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    }

    void reset() override {
        prefer_window_reuse_ = false;
        pos_ = 0;
        CUDA_CHECK(cudaMemsetAsync(conv_state_, 0, conv_state_sz_, stream_));
        CUDA_CHECK(cudaMemsetAsync(rec_state_, 0, rec_state_sz_, stream_));
        CUDA_CHECK(cudaMemsetAsync(ple_state_, 0, ple_state_sz_, stream_));
        if (draft_) CUDA_CHECK(cudaMemsetAsync(hlast_, 0, hlast_sz_, stream_));
        for (int i = 0; i < 20000 && cudaStreamQuery(stream_) == cudaErrorNotReady; i++) {}
        CUDA_CHECK(cudaStreamSynchronize(stream_));
    }

    int pos() const override { return pos_; }
    int max_ctx() const override { return max_ctx_; }
    const char* name() const override { return "cuda"; }
    bool cache_stats(CacheStats& s) const override {
        s.hits = hits_;
        s.misses = misses_;
        s.cached = 0;
        for (const auto& pool : slots_)
            for (const Slot& sl : pool) s.cached += sl.key >= 0;
        s.experts = n_keys();
        return true;
    }

    void save_state() override {
        CUDA_CHECK(cudaMemcpyAsync(conv_saved_, conv_state_, conv_state_sz_, cudaMemcpyDeviceToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(rec_saved_, rec_state_, rec_state_sz_, cudaMemcpyDeviceToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(ple_saved_, ple_state_, ple_state_sz_, cudaMemcpyDeviceToDevice, stream_));
        if (draft_) CUDA_CHECK(cudaMemcpyAsync(hlast_saved_, hlast_, hlast_sz_, cudaMemcpyDeviceToDevice, stream_));
        for (int i = 0; i < 20000 && cudaStreamQuery(stream_) == cudaErrorNotReady; i++) {}
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        saved_pos_ = pos_;
    }

    void restore_state() override {
        CUDA_CHECK(cudaMemcpyAsync(conv_state_, conv_saved_, conv_state_sz_, cudaMemcpyDeviceToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(rec_state_, rec_saved_, rec_state_sz_, cudaMemcpyDeviceToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(ple_state_, ple_saved_, ple_state_sz_, cudaMemcpyDeviceToDevice, stream_));
        if (draft_) CUDA_CHECK(cudaMemcpyAsync(hlast_, hlast_saved_, hlast_sz_, cudaMemcpyDeviceToDevice, stream_));
        for (int i = 0; i < 20000 && cudaStreamQuery(stream_) == cudaErrorNotReady; i++) {}
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        pos_ = saved_pos_;
    }

    void forward(const int* tokens, int n, float* logits) override { forward_output(tokens, n, logits, nullptr); }
    bool try_forward_greedy(int token, int& winner) override {
        if (!gpu_select_)
            return false;
        forward_output(&token, 1, nullptr, &winner);
        return true;
    }
    int stream_batch(int remaining, int limit) const {
        if (remaining <= limit)
            return remaining;
        // A second streamed pass reads all layers' missed experts again. Give it
        // enough tokens to hide those transfers. A small CPU-only tail is cheaper to keep.
        if (remaining % limit < stream_min_)
            return limit;
        const int passes = 1 + (remaining - 1) / limit;
        const int average = 1 + (remaining - 1) / passes;
        return std::min(limit, ((average + NSMALL - 1) / NSMALL) * NSMALL);
    }
    void forward_output(const int* tokens, int n, float* logits, int* winner) {
        check_tokens(tokens, n);
        const bool long_first_prompt = pos_ == 0 && n >= 2048 && tune_prompt_cache_;
        for (int done = 0; done < n;) {
            const int rem = n - done, p0 = pos_;
            bool stream = stream_min_ > 0 && rem >= stream_min_;
            int m = stream ? stream_batch(rem, stream_chunk_) : std::min(NSMALL, rem);
            if (stream) {  // the largest chunk whose buffers the expert cache can lend
                int cap = (m + NSMALL - 1) / NSMALL * NSMALL;
                while (cap >= NSMALL && !stream_prepare(cap)) cap -= NSMALL;
                stream = cap >= NSMALL;
                m = stream ? stream_batch(rem, std::min(m, cap)) : std::min(NSMALL, rem);
            }
            forward_chunk(tokens + done, m, done + m == n ? logits : nullptr, false, stream,
                          done + m == n ? winner : nullptr);
            if (draft_)  // keep the draft block's KV cache in step
                for (int o = 0; o < m; o += NSMALL)
                    mtp_run(tokens + done + o, std::min(NSMALL, m - o), p0 + o, nullptr, true, true, o);
            done += m;
        }
        if (long_first_prompt) {
            for (auto& count : recent_)
                count = std::min(count, 4u);
            prefer_window_reuse_ = true;
        }
        if (sreg_[0] || sreg_[1] || acts_cap_ > NSMALL) stream_give_back();
    }

    int max_draft() const override { return draft_; }

    int draft(int token, int n, int* out) override {
        n = std::min({n, mtp_steps_, max_ctx_ - pos_ - 2});
        int cnt = 0;
        mlogits_.resize(c_.vocab);
        for (int k = 0; k < n; k++) {
            const int width = draft_vocab_ && token < draft_vocab_ ? std::min(c_.vocab, draft_vocab_) : c_.vocab;
            mtp_run(&token, 1, pos_ + k, mlogits_.data(), k == 0, false, 0, width);
            int best;
            const TokenWinner winner = gpu_select_ ? *reinterpret_cast<TokenWinner*>(hlog_) : TokenWinner{};
            if (gpu_select_ && std::isfinite(winner.sum) && std::abs(winner.sum - 1.0 / DRAFT_P_MIN) > 1e-4) {
                if (1.0 / winner.sum < DRAFT_P_MIN)
                    break;
                best = winner.id;
            } else {
                if (gpu_select_)
                    CUDA_CHECK(
                        cudaMemcpy(mlogits_.data(), (void*)logits_, width * sizeof(float), cudaMemcpyDeviceToHost));
                best = int(std::max_element(mlogits_.begin(), mlogits_.begin() + width) - mlogits_.begin());
                double sum = 0;
                for (int i = 0; i < width; i++)
                    sum += std::exp(double(mlogits_[i] - mlogits_[best]));
                if (1.0 / sum < DRAFT_P_MIN)
                    break;
            }
            out[cnt++] = token = best;
        }
        return cnt;
    }

    void forward_all(const int* tokens, int n, float* logits) override {
        if (n < 1 || n > draft_ + 1) throw std::runtime_error("forward_all: bad token count");
        check_tokens(tokens, n);
        spec_pos0_ = pos_;
        spec_toks_.assign(tokens, tokens + n);
        forward_chunk(tokens, n, logits, true);
    }

    bool try_verify_greedy(const int* tokens, int n, int* winners) override {
        if (!gpu_select_)
            return false;
        if (n < 1 || n > draft_ + 1)
            throw std::runtime_error("bad verification window");
        check_tokens(tokens, n);
        spec_pos0_ = pos_;
        spec_toks_.assign(tokens, tokens + n);
        forward_chunk(tokens, n, nullptr, true, false, winners);
        return true;
    }

    void accept(int keep) override {
        const int n = (int)spec_toks_.size();
        if (keep < 1 || keep > n) throw std::runtime_error("accept: bad count");
        if (keep < n) {
            CUDA_CHECK(cudaMemcpyAsync(conv_state_, conv_snap_ + (size_t)(keep - 1) * conv_state_sz_, conv_state_sz_,
                                       cudaMemcpyDeviceToDevice, stream_));
            CUDA_CHECK(cudaMemcpyAsync(rec_state_, rec_snap_ + (size_t)(keep - 1) * rec_state_sz_, rec_state_sz_,
                                       cudaMemcpyDeviceToDevice, stream_));
            if (ple_hist_)
                CUDA_CHECK(cudaMemcpyAsync(ple_state_,
                                           reinterpret_cast<uint8_t*>(ppad_) + (size_t)keep * c_.hc_dim() * 4,
                                           (size_t)ple_hist_ * c_.hc_dim() * 4, cudaMemcpyDeviceToDevice, stream_));
        for (int i = 0; i < 20000 && cudaStreamQuery(stream_) == cudaErrorNotReady; i++) {}
        CUDA_CHECK(cudaStreamSynchronize(stream_));
            pos_ = spec_pos0_ + keep;
        }
        mtp_run(spec_toks_.data(), keep, spec_pos0_, nullptr, true, true);
        spec_toks_.clear();
    }

private:
    void check_tokens(const int* tokens, int n) const {
        if (pos_ + n > max_ctx_) throw std::runtime_error("context overflow");
        for (int t = 0; t < n; t++)
            if (tokens[t] < 0 || tokens[t] >= c_.vocab) throw std::runtime_error("token id out of range");
    }

    uint8_t* dev_alloc(size_t sz, bool may_fail = false) {
        void* p = nullptr;
        cudaError_t e = cudaMalloc(&p, sz);
        if (e != cudaSuccess) {
            if (may_fail) return nullptr;
            throw std::runtime_error("CUDA device allocation failed (" + std::to_string(sz >> 20) + " MB): " +
                                     cudaGetErrorString(e));
        }
        dev_bufs_.push_back(p);
        dev_alloc_bytes_ += sz;
        dev_sizes_[p] = sz;
        return reinterpret_cast<uint8_t*>(p);
    }

    void dev_free(void* p) {
        if (!p) return;
        auto it = dev_sizes_.find(p);
        if (it != dev_sizes_.end()) {
            dev_alloc_bytes_ -= it->second;
            dev_sizes_.erase(it);
        }
        dev_bufs_.erase(std::find(dev_bufs_.begin(), dev_bufs_.end(), p));
        cudaFree(p);
    }

    uint8_t* host_alloc(size_t sz) {
        void* p = nullptr;
        CUDA_CHECK(cudaMallocHost(&p, sz));
        host_bufs_.push_back(p);
        return reinterpret_cast<uint8_t*>(p);
    }

    size_t allocated_device() const { return arena_.allocated() + dev_alloc_bytes_; }

    size_t vram_left() const {
        size_t free_b = 0, total_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
        const size_t own = allocated_device();
        if (sys_free0_) free_b = std::min(free_b, sys_free0_ > own ? sys_free0_ - own : 0);
        return free_b > VRAM_MARGIN ? free_b - VRAM_MARGIN : 0;
    }

    CM up_dense(const gq::GMat& m, bool force_f32 = false) {
        CM g;
        g.rows = m.rows;
        g.cols = m.cols;
        if (m.cols % 32) throw std::runtime_error("matrix width not a multiple of 32");
        g.q8 = m.type == GType::Q8_0 && !force_f32;
        g.q6k = m.type == GType::Q6_K && !force_f32 && m.rows > WIDE_ROWS && m.rows % 64 == 0 && m.cols % 256 == 0;
        const size_t nb = (size_t)m.cols / 32,
                     row_bytes = g.q8 ? (size_t)m.cols : g.q6k ? gq::q6k_row_bytes(m.cols) : (size_t)m.cols * 4;
        g.w = arena_.alloc((size_t)m.rows * row_bytes);
        if (g.q8) g.s = arena_.alloc((size_t)m.rows * nb * 4);
        const int batch = std::max<int>(1, (int)(((size_t)48 << 20) / row_bytes));
        std::vector<uint8_t> wbuf;
        std::vector<float> sbuf;
        for (int r0 = 0; r0 < m.rows; r0 += batch) {
            const int nr = std::min(batch, m.rows - r0);
            wbuf.resize((size_t)nr * row_bytes);
            sbuf.resize((size_t)nr * nb);
            cpu_.parallel_for(nr, [&](int64_t b, int64_t e) {
                for (int64_t r = b; r < e; r++) {
                    if (g.q8) unpack_q8_row(m.row(r0 + r), m.cols, &wbuf[(size_t)r * row_bytes], &sbuf[(size_t)r * nb]);
                    else if (g.q6k) gq::repack_q6k_row(m.row(r0 + r), m.cols, &wbuf[(size_t)r * row_bytes]);
                    else gq::dequant_row(m.type, m.row(r0 + r), m.cols, (float*)&wbuf[(size_t)r * row_bytes]);
                }
            }, 16);
            CUDA_CHECK(cudaMemcpy(reinterpret_cast<void*>(g.w + (size_t)r0 * row_bytes), wbuf.data(), wbuf.size(),
                                  cudaMemcpyHostToDevice));
            if (g.q8)
                CUDA_CHECK(cudaMemcpy(reinterpret_cast<void*>(g.s + (size_t)r0 * nb * 4), sbuf.data(), sbuf.size() * 4,
                                      cudaMemcpyHostToDevice));
        }
        return g;
    }

    uint64_t up_f32(const std::vector<float>& v) {
        uint64_t p = arena_.alloc(v.size() * 4);
        CUDA_CHECK(cudaMemcpy(reinterpret_cast<void*>(p), v.data(), v.size() * 4, cudaMemcpyHostToDevice));
        return p;
    }

    CM up_row(const std::vector<float>& v) {
        CM g;
        g.rows = 1;
        g.cols = (int)v.size();
        g.w = up_f32(v);
        return g;
    }

    CHc up_hc(const Q4Hc& h) {
        CHc g;
        g.norm = up_f32(h.norm);
        g.down = up_dense(h.down);
        g.up = up_dense(h.up);
        g.has_inject = h.inject.data != nullptr;
        if (g.has_inject) g.inject = up_dense(h.inject);
        return g;
    }

    uint64_t up_norm_minus1(std::vector<float> v) {
        for (float& x : v) x -= 1.0f;
        return up_f32(v);
    }

    void upload_weights() {
        auto t0 = std::chrono::steady_clock::now();
        output_ = up_dense(w_.output);
        hc_head_ = up_hc(w_.hc_head);
        int nf = 0, nl = 0, nq = 0;
        const int n_blocks = c_.n_layers + (draft_ ? 1 : 0);
        if (draft_) {
            mtp_eh_ = up_dense(w_.mtp_eh);
            mtp_enorm_ = up_norm_minus1(w_.mtp_enorm);
            mtp_hnorm_ = up_f32(w_.mtp_hnorm);
            mtp_head_ = up_hc(w_.mtp_head);
        }
        for (int l = 0; l < n_blocks; l++) {
            const Q4Layer& W = w_.layers[l];
            CLayer g;
            g.hc_attn = up_hc(W.hc_attn);
            g.hc_ffn = up_hc(W.hc_ffn);
            if (W.full_attn) {
                slot_.push_back(nf++);
                if ((sparse_ || project_qsa_) && W.compress > 0 && qsa_.needs_select(l, 0, max_ctx_) &&
                    c_.idx_dim == 128 && c_.idx_heads == 4 && c_.rope_dim <= 128 && c_.n_heads / c_.n_kv_heads <= 16 &&
                    c_.hidden >= 640 && c_.n_heads * c_.head_dim * 2 >= 512) {
                    g.index_q = up_dense(W.idx_q);
                    g.index_k = up_dense(W.idx_k);
                    g.index_q_norm = up_f32(W.idx_q_norm);
                    g.index_k_norm = up_f32(W.idx_k_norm);
                }
                g.q = up_dense(W.q); g.k = up_dense(W.k); g.v = up_dense(W.v); g.o = up_dense(W.o);
                g.qn = up_norm_minus1(W.q_norm);
                g.kn = up_norm_minus1(W.k_norm);
            } else {
                slot_.push_back(nl++);
                g.qkv = up_dense(W.qkv); g.z = up_dense(W.z); g.out = up_dense(W.out);
                g.alpha = up_dense(W.alpha); g.beta = up_dense(W.beta);
                g.conv = up_f32(W.conv1d);
                g.neg_a = up_f32(W.ssm_a);
                g.dt_bias = up_f32(W.dt_bias);
                g.lnorm = up_f32(W.ssm_norm);
            }
            qsa_slot_.push_back(W.full_attn && W.compress > 0 ? nq++ : -1);
            if (W.ple) {
                g.ple_key = up_dense(W.ple_key); g.ple_value = up_dense(W.ple_value);
                g.ple_wk = up_f32(W.ple_norm_key); g.ple_wq = up_f32(W.ple_norm_query); g.ple_wc = up_f32(W.ple_norm_conv);
                g.ple_conv = up_f32(W.ple_conv1d);
            }
            g.router = up_dense(W.router);
            g.sgate = up_row(W.shared_gate);
            const bool sq8 = W.sh_gate.type == GType::Q8_0 && W.sh_up.type == GType::Q8_0;
            g.sh_gate = up_dense(W.sh_gate, !sq8);
            g.sh_up = up_dense(W.sh_up, !sq8);
            g.sh_down = up_dense(W.sh_down);
            L_.push_back(g);
        }
        const int half = c_.rope_dim / 2;
        std::vector<float> rope((size_t)max_ctx_ * c_.rope_dim);
        for (int p = 0; p < max_ctx_; p++)
            for (int i = 0; i < half; i++) {
                float inv = (float)(1.0 / std::pow((double)c_.rope_theta, (2.0 * i) / c_.rope_dim));
                float ang = (float)p * inv;
                rope[(size_t)p * c_.rope_dim + 2 * i] = std::cos(ang);
                rope[(size_t)p * c_.rope_dim + 2 * i + 1] = std::sin(ang);
            }
        rope_ = up_f32(rope);
        std::fprintf(stderr, "[cuda] dense weights uploaded in %.1fs\n",
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    }

    void alloc_state() {
        const int H = c_.hidden, HC = c_.hc_dim(), TK = c_.top_k;
        const int n_lin = (int)std::count(c_.is_full_attn.begin(), c_.is_full_attn.end(), false);
        const int n_full = (int)L_.size() - n_lin;

        ple_hist_ = c_.ple_ngram > 0 ? (c_.ple_kernel - 1) * c_.ple_ngram : 0;
        int max_blocks = 1;
        for (size_t l = 0; l < L_.size(); l++)
            if (w_.layers[l].compress > 0) max_blocks = std::max(max_blocks, max_ctx_ / w_.layers[l].compress + 1);
        mask_words_ = (max_blocks + 31) / 32;
        toks_.assign(max_ctx_, 0);

        alloc_acts(NSMALL);
        logits_ = arena_.alloc((size_t)c_.vocab * 4 * (draft_ + 1));

        const size_t max_qcols = (size_t)std::max({HC, 2 * H, c_.lin_value_dim(), c_.n_heads * c_.head_dim,
                                                   c_.shared_inter, c_.moe_inter});
        xq_ = arena_.alloc((size_t)NT * max_qcols);
        xs_ = arena_.alloc((size_t)NT * (max_qcols / 32) * 4);
        d_attn_params_ = arena_.alloc(sizeof(AttnDynParams));
        h_attn_params_ = reinterpret_cast<AttnDynParams*>(host_alloc(sizeof(AttnDynParams)));

        const size_t ne = (size_t)NMAX * TK;
        htab_toks_ = align256(ne * sizeof(ExpertEntry));
        htab_comb_ = align256(htab_toks_ + ne * 4);
        dtab_ = arena_.alloc(htab_comb_ + ne * 8);
        if (enabled("QW_GPU_ROUTE", false)) {
            route_slots_ = (uint64_t*)host_alloc(c_.n_experts * sizeof(uint64_t));
            route_device_slots_ = arena_.alloc(c_.n_experts * sizeof(uint64_t));
        }

        n_kv_slots_ = n_full;
        const char* ks = std::getenv("QW_KV_START");
        kv_cap_ = std::min(max_ctx_, ks ? std::max(1, std::atoi(ks)) : KV_START);
        const size_t kv = (size_t)n_full * kv_cap_ * c_.n_kv_heads * c_.head_dim * 2;
        kv_bytes_ = 2 * kv;
        kcache_ = dev_alloc(std::max<size_t>(kv, 256));
        vcache_ = dev_alloc(std::max<size_t>(kv, 256));

        conv_state_sz_ = std::max<size_t>((size_t)n_lin * (c_.conv_kernel - 1) * c_.conv_dim() * 4, 256);
        rec_state_sz_ = std::max<size_t>((size_t)n_lin * c_.lin_v_heads * c_.lin_k_dim * c_.lin_v_dim * 4, 256);
        ple_state_sz_ = std::max<size_t>((size_t)ple_hist_ * HC * 4, 256);
        conv_state_ = dev_alloc(conv_state_sz_);
        rec_state_ = dev_alloc(rec_state_sz_);
        ple_state_ = dev_alloc(ple_state_sz_);
        conv_saved_ = dev_alloc(conv_state_sz_);
        rec_saved_ = dev_alloc(rec_state_sz_);
        ple_saved_ = dev_alloc(ple_state_sz_);
        if (draft_) {
            hme_ = host_alloc((size_t)NSMALL * H * 4);
            hlast_sz_ = (size_t)HC * 4;
            hlast_ = dev_alloc(hlast_sz_);
            hlast_saved_ = dev_alloc(hlast_sz_);
            conv_snap_ = dev_alloc(conv_state_sz_ * draft_);
            rec_snap_ = dev_alloc(rec_state_sz_ * draft_);
        }
        if (!reserve_prompt_host(NSMALL))
            throw std::runtime_error("out of pinned memory for the prompt");
        hcy_ = host_alloc((size_t)NSMALL * TK * H * 2);
        htab_ = host_alloc(htab_comb_ + ne * 4);
        if (gpu_select_) {
            partial_winners_ = arena_.alloc((draft_ + 1) * groups(c_.vocab, 1024) * sizeof(TokenWinner));
            winners_ = arena_.alloc((draft_ + 1) * sizeof(TokenWinner));
        }
        hlog_ = host_alloc((size_t)c_.vocab * 4 * (draft_ + 1));
        staging_ = host_alloc(STAGING);
    }

    // The per-token activations for chunks of up to `cap` tokens, laid out from `base` (0: only the size).
    // Buffers that only the CPU-expert path and the draft block use stay at NSMALL rows.
    size_t layout_acts(uint64_t base, int cap) {
        const int H = c_.hidden, HC = c_.hc_dim(), TK = c_.top_k;
        const size_t n = (size_t)cap, sm = (size_t)std::min(cap, NSMALL);
        size_t off = 0;
        auto bytes = [&](size_t b) {
            const uint64_t p = base + off;
            off += align256(b);
            return p;
        };
        auto act = [&](size_t floats) { return bytes(floats * 4); };
        x_ = act(n * HC);
        xnorm_ = act(n * HC);
        gate_ = act(n * HC);
        lo_ = act(n * c_.hc_rank);
        inj_ = act(n * c_.hc * c_.hc);  // room for the per-stream parts of the fused step
        inj2_ = act(n * c_.hc * c_.hc);
        inj_cur_ = inj_;
        xn_ = act(n * H);
        mix_ = act(n * H);
        qkv_ = act(n * c_.conv_dim());
        z_ = act(n * c_.lin_value_dim());
        a_ = act(n * c_.lin_v_heads);
        b_ = act(n * c_.lin_v_heads);
        core_ = act(n * c_.lin_value_dim());
        qg_ = act(n * c_.n_heads * c_.head_dim * 2);
        kb_ = act(n * c_.n_kv_heads * c_.head_dim);
        vb_ = act(n * c_.n_kv_heads * c_.head_dim);
        qo_ = act(n * c_.n_heads * c_.head_dim);
        att_ = act(n * c_.n_heads * c_.head_dim);
        part_ = act(std::max<size_t>(ATT_PART_MAX, n) * c_.n_heads * (c_.head_dim + 2));
        sact_ = act(n * c_.shared_inter);
        sy_ = act(n * H);
        sgate_ = act(n);
        act_ = act(n * TK * c_.moe_inter);
        ey_ = act(n * TK * H);
        cy16_ = bytes(sm * TK * H * 2);
        rlogits_ = act(n * c_.n_experts);
        selw_ = act(n * TK);
        comb_ = bytes(n * TK * 4);
        sel_ = bytes(n * TK * 4);
        dmask_ = bytes(n * mask_words_ * 4);
        if (draft_) {
            mx_ = act(sm * HC);
            mh_ = act(sm * HC);
            mcat_ = act(sm * HC * 2);
            men_ = act(sm * H);
            memb_ = act(sm * H);
        }
        if (ple_hist_) {
            emb_ = act(n * H);
            pkey_ = act(n * HC);
            pval_ = act(n * H);
            pgated_ = act(n * HC);
            ppad_ = act((n + ple_hist_) * HC);
        }
        return off;
    }
    // (Re)allocates the activations; the device must be idle, and their contents are lost. The VRAM comes out
    // of the expert cache when the card has none left. Captured graphs hold the old addresses.
    int host_cap_ = 0;
    uint32_t* mapped_ids_ = nullptr;
    float* mapped_input_ = nullptr;
    bool route_handoff_ = false;
    uint64_t* route_slots_ = nullptr;
    uint64_t route_device_slots_ = 0;
    bool reserve_prompt_host(int cap) {
        if (cap <= host_cap_)
            return true;
        const size_t n = cap, h = c_.hidden;
        const size_t layers = std::count_if(qsa_slot_.begin(), qsa_slot_.end(), [](int i) { return i >= 0; });
        struct Buffer {
            uint8_t*& ptr;
            size_t bytes;
            uint8_t* next = nullptr;
        };
        Buffer buffers[] = {{hx_, n * c_.hc_dim() * 4},
                            {hemb_, n * h * 4},
                            {hsel_, n * c_.top_k * 4},
                            {hxn_, n * h * 4},
                            {hqsa_, std::max<size_t>(256, layers * n * h * 4)},
                            {hmask_, n * mask_words_ * 4}};
        for (auto& b : buffers) {
            if (cudaHostAlloc(&b.next, b.bytes, cudaHostAllocPortable | (route_handoff_ ? cudaHostAllocMapped : 0)) !=
                cudaSuccess) {
                cudaGetLastError();
                for (auto& a : buffers)
                    if (a.next)
                        cudaFreeHost(a.next);
                return false;
            }
        }
        for (auto& b : buffers) {
            if (b.ptr) {
                host_bufs_.erase(std::find(host_bufs_.begin(), host_bufs_.end(), b.ptr));
                CUDA_CHECK(cudaFreeHost(b.ptr));
            }
            b.ptr = b.next;
            host_bufs_.push_back(b.ptr);
        }
        if (route_handoff_) {
            CUDA_CHECK(cudaHostGetDevicePointer(&mapped_ids_, hsel_, 0));
            CUDA_CHECK(cudaHostGetDevicePointer(&mapped_input_, hxn_, 0));
        }
        host_cap_ = cap;
        return true;
    }

    void alloc_acts(int cap) {
        if (acts_) dev_free(acts_);
        acts_ = nullptr;
        const size_t need = layout_acts(0, cap);
        while (vram_left() < need && release_expert_chunk()) {}
        while (!(acts_ = dev_alloc(need, true)))
            if (!release_expert_chunk()) throw std::runtime_error("out of VRAM for the activations");
        acts_size_ = need;
        layout_acts(reinterpret_cast<uint64_t>(acts_), cap);
        acts_cap_ = cap;
        qx_valid_ = false;
        for (auto* m : {&pre_moe_graphs_, &shared_graphs_}) {
            for (auto& [k, g] : *m) cudaGraphExecDestroy(g);
            m->clear();
        }
    }

    // The expert arena (see qwen4_vk.cpp): every expert once more in pinned host memory, in slot layout.
    // QW_ARENA=0 turns it off, QW_ARENA=1 skips the RAM check.
    void build_arena() {
        const char* ev = std::getenv("QW_ARENA");
        if (ev && std::atoi(ev) == 0) return;
        auto t0 = std::chrono::steady_clock::now();
        const int E = c_.n_experts;
        size_t total = 0;
        for (const CLayer& g : L_) total += g.slot_size * E;
        if (!ev) {
            const uint64_t avail = qw_available_ram();
            size_t mapped = total;
            if (shared_arena_) {
                mapped = 0;
                // CPU kernels read planar Q8 and repacked Q6 experts from the original GGUF.
                size_t largest_layer = 0;
                for (size_t l = 0; l < L_.size(); l++) {
                    largest_layer = std::max(largest_layer, L_[l].slot_size * E);
                    const Q4Layer& w = w_.layers[l];
                    for (auto* matrix : {&w.ex_gate, &w.ex_up, &w.ex_down})
                        if (!native_expert_layout(matrix->type))
                            mapped += matrix->nbytes() * E;
                }
                mapped += largest_layer; // current source layer during arena construction
            }
            if (avail < total + mapped + (8ull << 30)) {
                std::fprintf(stderr, "[cuda] no expert arena: it needs %.0f GB of free RAM beside the model file, %.0f GB are free\n",
                             total / 1073741824.0, avail / 1073741824.0);
                return;
            }
        }
        for (int l = 0; l < (int)L_.size(); l++) {
            void* p = nullptr;
            if (cudaMallocHost(&p, L_[l].slot_size * E) != cudaSuccess) {
                cudaGetLastError();
                for (uint8_t* a : xarena_) {
                    host_bufs_.erase(std::find(host_bufs_.begin(), host_bufs_.end(), (void*)a));
                    cudaFreeHost(a);
                }
                xarena_.clear();
                std::fprintf(stderr, "[cuda] no pinned memory for the expert arena (layer %d)\n", l);
                return;
            }
            host_bufs_.push_back(p);
            uint8_t* b = reinterpret_cast<uint8_t*>(p);
            xarena_.push_back(b);
            cpu_.parallel_for(E, [&](int64_t i0, int64_t i1) {
                for (int64_t e = i0; e < i1; e++) write_expert(l * E + (int)e, b + (size_t)e * L_[l].slot_size);
            }, 1);
            if (shared_arena_) {
                const auto& layer = w_.layers[l];
                for (auto* m : {&layer.ex_gate, &layer.ex_up, &layer.ex_down})
                    if (native_expert_layout(m->type))
                        qw_release_mapped_pages(m->data, m->nbytes() * E);
            }
        }
        // All layers have a complete packed copy before CPU jobs are redirected.
        arena_ready_ = true;
        std::fprintf(stderr, "[cuda] expert arena: %.1f GB in pinned host memory, filled in %.1fs\n", total / 1073741824.0,
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        if (const char* dv = std::getenv("QW_DIRECT")) {
            direct_limit_set_ = true;
            xdirect_max_ = std::clamp(std::atoi(dv), 0, 64);
        }
        if (const char* dv = std::getenv("QW_DIRECT_FRAC")) {
            xdirect_frac_ = (float)std::atof(dv);
            xdirect_tune_ = false;
        }
        if (xdirect_max_ > 0) {
            size_t ss = 0;
            for (const CLayer& g : L_) ss = std::max(ss, g.slot_size);
            xscratch_ = dev_alloc(ss * xdirect_max_, true);
        }
    }

    // ---- long prompts: experts streamed to the card (see qwen4_vk.cpp for the reasoning) -----------
    bool stream_prepare(int cap) {
        if (sreg_[0] && sreg_[1] && acts_cap_ >= cap) return true;
        size_t ss = 0, cache = 0;
        for (int l = 0; l < c_.n_layers; l++) ss = std::max(ss, L_[l].slot_size);
        for (size_t k = 0; k < slots_.size(); k++) cache += slots_[k].size() * cls_size_[k];
        const size_t region = ss * c_.n_experts;
        size_t need = (sreg_[0] ? 0 : region) + (sreg_[1] ? 0 : region);
        if (acts_cap_ < cap) {
            need += layout_acts(0, cap) - acts_size_;
            layout_acts(reinterpret_cast<uint64_t>(acts_), acts_cap_);  // the size query moved the pointers
        }
        if (need > vram_left() + cache || !reserve_prompt_host(cap))
            return false; // the caller tries a smaller chunk
        borrowing_ = true;
        if (acts_cap_ < cap) alloc_acts(cap);
        for (uint8_t*& b : sreg_) {
            if (b) continue;
            while (vram_left() < region && release_expert_chunk()) {}
            while (!(b = dev_alloc(region, true)))
                if (!release_expert_chunk()) throw std::runtime_error("out of VRAM for the expert stream");
        }
        borrowing_ = false;
        if (xarena_.empty())
            for (uint8_t*& b : sstage_)
                if (!b) b = host_alloc(region);
        return true;
    }
    void stream_begin() {
        const int E = c_.n_experts, NL = c_.n_layers;
        stream_list_.assign(NL, {});
        stream_idx_.assign(L_.size() * E, -1);
        for (int l = 0; l < NL; l++)
            for (int e = 0; e < E; e++)
                if (where_[l * E + e].first < 0) {
                    stream_idx_[l * E + e] = (int)stream_list_[l].size();
                    stream_list_[l].push_back(e);
                }
        stream_synced_ = stream_landed_ = -1;
        stream_on_ = true;
        stream_thread_ = std::thread([this] { stream_run(); });
    }
    // The stream thread: layer l is repacked into its pinned staging buffer, copied on the copy stream once the
    // trunk has finished layer l - 2 (which used the same region), and layer l + 1 is repacked meanwhile.
    void stream_run() {
        const int NL = c_.n_layers, E = c_.n_experts;
        if (!xarena_.empty()) {  // straight from the arena: one copy per run of neighbouring experts
            for (int l = 0; l < NL; l++) {
                {
                    std::unique_lock<std::mutex> lk(stream_mu_);
                    stream_cv_.wait(lk, [&] { return stream_synced_ >= l - 1; });
                }
                const size_t ss = L_[l].slot_size;
                const std::vector<int>& list = stream_list_[l];
                for (size_t i = 0; i < list.size();) {
                    size_t j = i + 1;
                    while (j < list.size() && list[j] == list[j - 1] + 1) j++;
                    cudaMemcpyAsync(sreg_[l & 1] + i * ss, xarena_[l] + (size_t)list[i] * ss, (j - i) * ss,
                                    cudaMemcpyHostToDevice, copy_stream_);
                    i = j;
                }
                stream_bytes_ += list.size() * ss;
                cudaStreamSynchronize(copy_stream_);
                {
                    std::lock_guard<std::mutex> lk(stream_mu_);
                    stream_landed_ = l;
                }
                stream_cv_.notify_all();
            }
            return;
        }
        std::vector<std::thread> workers;
        auto repack = [&](int l) {
            const std::vector<int>& list = stream_list_[l];
            stream_next_.store(0);
            const size_t nt = std::min<size_t>((size_t)stream_threads_, list.size());
            for (size_t t = 0; t < nt; t++)
                workers.emplace_back([this, l, E, &list] {
                    uint8_t* dst = sstage_[l & 1];
                    const size_t ss = L_[l].slot_size;
                    for (size_t i; (i = stream_next_.fetch_add(1)) < list.size();)
                        write_expert(l * E + list[i], dst + i * ss);
                });
        };
        auto join = [&] {
            for (auto& w : workers) w.join();
            workers.clear();
        };
        repack(0);
        for (int l = 0; l < NL; l++) {
            join();
            {
                std::unique_lock<std::mutex> lk(stream_mu_);
                stream_cv_.wait(lk, [&] { return stream_synced_ >= l - 1; });
            }
            const size_t bytes = stream_list_[l].size() * L_[l].slot_size;
            if (bytes) cudaMemcpyAsync(sreg_[l & 1], sstage_[l & 1], bytes, cudaMemcpyHostToDevice, copy_stream_);
            stream_bytes_ += bytes;
            if (l + 1 < NL) repack(l + 1);
            cudaStreamSynchronize(copy_stream_);
            {
                std::lock_guard<std::mutex> lk(stream_mu_);
                stream_landed_ = l;
            }
            stream_cv_.notify_all();
        }
        join();
    }
    // The trunk has synced after routing layer l: everything of the layers before it has run.
    void stream_synced(int l) {
        {
            std::lock_guard<std::mutex> lk(stream_mu_);
            stream_synced_ = l;
        }
        stream_cv_.notify_all();
    }
    void stream_wait(int l) {
        auto t0 = std::chrono::steady_clock::now();
        std::unique_lock<std::mutex> lk(stream_mu_);
        stream_cv_.wait(lk, [&] { return stream_landed_ >= l; });
        t_swait_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }
    void stream_end() {
        stream_thread_.join();
        stream_on_ = false;
    }
    // The prompt has been read: the regions and the large activations go, the cache buffers that were released
    // for them come back and take the hottest experts that are not cached.
    void stream_give_back() {
        auto t0 = std::chrono::steady_clock::now();
        for (uint8_t*& b : sreg_) {
            if (b) dev_free(b);
            b = nullptr;
        }
        if (acts_cap_ > NSMALL) alloc_acts(NSMALL);
        for (auto [k, cnt] : borrowed_) {
            const size_t size = cnt * cls_size_[k];
            if (vram_left() < size) continue;
            uint8_t* b = dev_alloc(size, true);
            if (!b) continue;
            for (size_t i = 0; i < cnt; i++) slots_[k].push_back({b, i * cls_size_[k], -1, 0});
        }
        borrowed_.clear();
        std::vector<std::pair<int, int>> todo;  // (key, slot)
        for (size_t k = 0; k < slots_.size(); k++) {
            std::vector<int> empty, cand;
            for (int i = 0; i < (int)slots_[k].size(); i++)
                if (slots_[k][i].key < 0) empty.push_back(i);
            if (empty.empty()) continue;
            for (int key = 0; key < (int)n_keys(); key++)
                if (L_[key / c_.n_experts].cls == (int)k && where_[key].first < 0) cand.push_back(key);
            const size_t nf = std::min(empty.size(), cand.size());
            std::partial_sort(cand.begin(), cand.begin() + nf, cand.end(), [&](int a, int b) {
                if (heat(a) != heat(b)) return heat(a) > heat(b);
                return usage_[a] != usage_[b] ? usage_[a] > usage_[b] : a < b;
            });
            for (size_t i = 0; i < nf; i++) {
                slots_[k][empty[i]].key = cand[i];
                where_[cand[i]] = {(int)k, empty[i]};
                todo.push_back({cand[i], empty[i]});
            }
        }
        // repacked on all threads straight into a pinned staging buffer, a buffer's worth at a time
        uint8_t* st = sstage_[0];
        size_t st_size = 0;
        for (int l = 0; l < c_.n_layers; l++) st_size = std::max(st_size, L_[l].slot_size * c_.n_experts);
        for (size_t i = 0; st && i < todo.size();) {
            std::vector<size_t> offs;
            size_t used = 0;
            while (i + offs.size() < todo.size()) {
                const size_t ss = L_[todo[i + offs.size()].first / c_.n_experts].slot_size;
                if (used + ss > st_size) break;
                offs.push_back(used);
                used += ss;
            }
            cpu_.parallel_for((int64_t)offs.size(), [&](int64_t b, int64_t e) {
                for (int64_t j = b; j < e; j++) write_expert(todo[i + j].first, st + offs[j]);
            }, 1);
            for (size_t j = 0; j < offs.size(); j++) {
                const int key = todo[i + j].first;
                const Slot& sl = slots_[where_[key].first][todo[i + j].second];
                CUDA_CHECK(cudaMemcpyAsync(sl.buf + sl.off, st + offs[j], L_[key / c_.n_experts].slot_size,
                                           cudaMemcpyHostToDevice, copy_stream_));
            }
            CUDA_CHECK(cudaStreamSynchronize(copy_stream_));
            i += offs.size();
        }
        t_sback_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }

    size_t n_keys() const { return L_.size() * c_.n_experts; }
    uint64_t slot_addr(std::pair<int, int> cs) const {
        return reinterpret_cast<uint64_t>(slots_[cs.first][cs.second].buf) + slots_[cs.first][cs.second].off;
    }

    static bool to_codec(GType t, Codec& out) {
        switch (t) {
            case GType::Q4_K: out = Codec::Q4K; return true;
            case GType::Q5_K: out = Codec::Q5K; return true;
            case GType::Q8_0: out = Codec::Q8; return true;
            case GType::Q5_1: out = Codec::Q51; return true;
            case GType::Q6_K: out = Codec::Q6K; return true;
            default: return false;
        }
    }

    static void write_part(const gq::GMat& m, uint8_t* d, uint32_t s_off_rel) {
        if (m.type == GType::Q6_K) {
            for (int r = 0; r < m.rows; r++) gq::repack_q6k_row(m.row(r), m.cols, d + (size_t)r * gq::q6k_row_bytes(m.cols));
            return;
        }
        if (m.type != GType::Q8_0) {
            std::memcpy(d, m.data, m.nbytes());
            return;
        }
        float* s = reinterpret_cast<float*>(d + s_off_rel);
        for (int r = 0; r < m.rows; r++)
            unpack_q8_row(m.row(r), m.cols, d + (size_t)r * m.cols, s + (size_t)r * (m.cols / 32));
    }

    void write_expert(int key, uint8_t* d) const {
        const int l = key / c_.n_experts, e = key % c_.n_experts;
        const Q4Layer& W = w_.layers[l];
        const CLayer& g = L_[l];
        if (shared_arena_ && arena_ready_) {
            std::memcpy(d, xarena_[l] + size_t(e) * g.slot_size, g.slot_size);
            return;
        }
        write_part(W.ex_gate.slice(e), d, g.s_gate);
        write_part(W.ex_up.slice(e), d + g.off_up, g.s_up - g.off_up);
        write_part(W.ex_down.slice(e), d + g.off_down, g.s_down - g.off_down);
    }

    bool release_expert_chunk() {
        size_t k = 0;
        for (size_t i = 1; i < slots_.size(); i++)
            if (slots_[i].size() > slots_[k].size()) k = i;
        if (slots_.empty() || slots_[k].empty()) return false;
        uint8_t* b = slots_[k].back().buf;
        size_t cnt = 0;
        while (!slots_[k].empty() && slots_[k].back().buf == b) {
            if (slots_[k].back().key >= 0) where_[slots_[k].back().key] = {-1, -1};
            slots_[k].pop_back();
            cnt++;
        }
        if (borrowing_) borrowed_.push_back({(int)k, cnt});
        dev_free(b);
        return true;
    }

    void ensure_kv(int tokens) {
        if (tokens <= kv_cap_) return;
        const int cap = (int)std::min<int64_t>(max_ctx_, std::max<int64_t>(2ll * kv_cap_, tokens));
        const size_t per = (size_t)c_.n_kv_heads * c_.head_dim * 2;
        const size_t size = (size_t)n_kv_slots_ * cap * per;
        uint8_t* nb[2] = {nullptr, nullptr};
        for (uint8_t*& b : nb) {
            while (vram_left() < size && release_expert_chunk()) {}
            while (!(b = dev_alloc(size, true)))
                if (!release_expert_chunk()) throw std::runtime_error("out of VRAM growing the K/V caches");
        }
        for (int s = 0; s < n_kv_slots_; s++) {
            CUDA_CHECK(cudaMemcpyAsync(nb[0] + (size_t)s * cap * per, kcache_ + (size_t)s * kv_cap_ * per,
                                       (size_t)kv_cap_ * per, cudaMemcpyDeviceToDevice, stream_));
            CUDA_CHECK(cudaMemcpyAsync(nb[1] + (size_t)s * cap * per, vcache_ + (size_t)s * kv_cap_ * per,
                                       (size_t)kv_cap_ * per, cudaMemcpyDeviceToDevice, stream_));
        }
        if (filling_) fills_landed();
        for (int i = 0; i < 20000 && cudaStreamQuery(stream_) == cudaErrorNotReady; i++) {}
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        dev_free(kcache_);
        dev_free(vcache_);
        kcache_ = nb[0];
        vcache_ = nb[1];
        kv_cap_ = cap;
        // Invalidate attention CUDA graphs because kcache_/vcache_ pointers changed
        for (auto it = pre_moe_graphs_.begin(); it != pre_moe_graphs_.end();) {
            if ((it->first >> 56) == 1ull) {
                cudaGraphExecDestroy(it->second);
                it = pre_moe_graphs_.erase(it);
            } else {
                ++it;
            }
        }
        size_t n_slots = 0;
        for (auto& s : slots_) n_slots += s.size();
        std::fprintf(stderr, "[cuda] K/V caches grown to %d tokens (%.1f GB); %zu expert slots cached\n", cap,
                     2 * size / 1073741824.0, n_slots);
    }

    void setup_experts() {
        for (int l = 0; l < (int)L_.size(); l++) {
            const Q4Layer& W = w_.layers[l];
            CLayer& g = L_[l];
            if (!to_codec(W.ex_gate.type, g.cu) || !to_codec(W.ex_down.type, g.cd) ||
                W.ex_gate.type != W.ex_up.type || W.ex_gate.type == GType::Q5_1)
                throw std::runtime_error(std::string("layer ") + std::to_string(l) + ": unsupported expert quantization");
            auto planar_w = [](const gq::GMat& m) { return (uint32_t)align256((size_t)m.rows * m.cols); };
            const gq::GMat ga = W.ex_gate.slice(0), ua = W.ex_up.slice(0), da = W.ex_down.slice(0);
            size_t o = 0;
            g.s_gate = (uint32_t)o + (ga.type == GType::Q8_0 ? planar_w(ga) : 0);
            o += expert_part_bytes(ga);
            g.off_up = (uint32_t)o;
            g.s_up = (uint32_t)o + (ua.type == GType::Q8_0 ? planar_w(ua) : 0);
            o += expert_part_bytes(ua);
            g.off_down = (uint32_t)o;
            g.s_down = (uint32_t)o + (da.type == GType::Q8_0 ? planar_w(da) : 0);
            o += expert_part_bytes(da);
            g.slot_size = o;
            auto it = std::find(cls_size_.begin(), cls_size_.end(), o);
            g.cls = (int)(it - cls_size_.begin());
            if (it == cls_size_.end()) cls_size_.push_back(o);
        }
        usage_.assign(n_keys(), 0);
        recent_.assign(n_keys(), 0);
        if (const char* ev = std::getenv("QW_EMA")) ema_ = (float)std::atof(ev);
        if (const char* ev = std::getenv("QW_EMA_MARGIN")) ema_margin_ = (float)std::atof(ev);
        heat_.assign(n_keys(), 0.f);
        use_pred_ = std::getenv("QW_PRED") != nullptr;
        if (const char* ev = std::getenv("QW_PRED_MARGIN")) pred_margin_ = (float)std::atof(ev);
        load_stats();

        const size_t own = allocated_device(), left = vram_left();
        size_t budget = opt_.expert_cache_set ? (size_t)opt_.expert_cache_mb << 20 : left;
        budget = std::min(budget, left);
        std::fprintf(stderr, "[cuda] VRAM: %.1f GB free at start, %.1f GB dense weights and state, %.1f GB K/V caches "
                             "for the first %d tokens of context, %.1f GB left for experts\n",
                     sys_free0_ / 1073741824.0, (own - kv_bytes_) / 1073741824.0, kv_bytes_ / 1073741824.0, kv_cap_,
                     left / 1073741824.0);

        const size_t nc = cls_size_.size();
        std::vector<size_t> cls_keys(nc, 0);
        size_t total = 0;
        for (int l = 0; l < (int)L_.size(); l++) {
            cls_keys[L_[l].cls] += c_.n_experts;
            total += L_[l].slot_size * c_.n_experts;
        }
        // With a trained usage profile, choose size-class quotas for the experts
        // preload() would prefer if all slots shared a single byte budget.
        std::vector<size_t> profiled_slots;
        const char* profile = std::getenv("QW_CLASS_PROFILE");
        if (profile && std::atoi(profile) &&
            std::any_of(usage_.begin(), usage_.end(), [](uint64_t n) { return n != 0; })) {
            std::vector<int> keys(n_keys());
            std::iota(keys.begin(), keys.end(), 0);
            std::stable_sort(keys.begin(), keys.end(), [&](int a, int b) { return usage_[a] > usage_[b]; });
            profiled_slots.resize(nc);
            size_t remaining = budget;
            for (int key : keys) {
                const size_t cls = L_[key / c_.n_experts].cls;
                if (cls_size_[cls] <= remaining) {
                    ++profiled_slots[cls];
                    remaining -= cls_size_[cls];
                }
            }
        }
        slots_.resize(nc);
        size_t n_slots = 0, slot_bytes = 0;
        for (size_t k = 0; k < nc; k++) {
            const double share = (double)(cls_size_[k] * cls_keys[k]) / (double)total;
            const size_t want = profiled_slots.empty()
                                    ? std::min<size_t>(cls_keys[k], (size_t)(budget * share / cls_size_[k]))
                                    : profiled_slots[k];
            const size_t per_chunk = CHUNK / cls_size_[k];
            while (slots_[k].size() < want) {
                const size_t cnt = std::min(per_chunk, want - slots_[k].size());
                uint8_t* b = dev_alloc(cnt * cls_size_[k], true);
                if (!b) break;
                for (size_t i = 0; i < cnt; i++) slots_[k].push_back({b, i * cls_size_[k], -1, 0});
            }
            n_slots += slots_[k].size();
            slot_bytes += slots_[k].size() * cls_size_[k];
        }
        where_.assign(n_keys(), {-1, -1});
        fresh_.assign(n_keys(), 0);
        std::fprintf(stderr, "[cuda] expert cache: %zu slots = %.1f GB of VRAM (%.0f%% of %zu experts, %.1f GB); "
                             "%d CPU threads compute the rest from RAM\n",
                     n_slots, slot_bytes / 1073741824.0, 100.0 * n_slots / n_keys(), n_keys(), total / 1073741824.0,
                     cpu_.size());
        preload();
    }

    void preload() {
        std::vector<int> order(n_keys());
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
            const int ea = a % c_.n_experts, eb = b % c_.n_experts;
            return usage_[a] != usage_[b] ? usage_[a] > usage_[b] : ea < eb;
        });
        auto t0 = std::chrono::steady_clock::now();
        std::vector<size_t> used(slots_.size(), 0);
        std::vector<std::pair<int, int>> todo;
        for (int key : order) {
            const int k = L_[key / c_.n_experts].cls;
            if (used[k] == slots_[k].size()) continue;
            const int sidx = (int)used[k]++;
            slots_[k][sidx].key = key;
            where_[key] = {k, sidx};
            todo.push_back({key, sidx});
        }
        const size_t batch = std::max<size_t>(1, (STAGING / 2) / cls_size_[0] / 2);
        std::vector<std::vector<uint8_t>> tmp(batch);
        for (size_t i = 0; i < todo.size(); i += batch) {
            const size_t cnt = std::min(batch, todo.size() - i);
            cpu_.parallel_for((int64_t)cnt, [&](int64_t b, int64_t e) {
                for (int64_t j = b; j < e; j++) {
                    tmp[j].resize(L_[todo[i + j].first / c_.n_experts].slot_size);
                    write_expert(todo[i + j].first, tmp[j].data());
                }
            });
            for (size_t j = 0; j < cnt; j++) {
                const Slot& sl = slots_[where_[todo[i + j].first].first][todo[i + j].second];
                CUDA_CHECK(cudaMemcpyAsync(sl.buf + sl.off, tmp[j].data(), tmp[j].size(), cudaMemcpyHostToDevice, copy_stream_));
            }
            CUDA_CHECK(cudaStreamSynchronize(copy_stream_));
        }
        std::fprintf(stderr, "[cuda] preloaded %zu experts (%s) in %.1fs\n", todo.size(),
                     std::any_of(usage_.begin(), usage_.end(), [](uint64_t u) { return u > 0; }) ? "by usage stats" : "uniform",
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    }

    struct FillJob {
        int key, cls, slot;
        size_t staging_off, bytes;
    };

    void plan_fill(int key, size_t& staging_used, std::vector<FillJob>& jobs) {
        const int k = L_[key / c_.n_experts].cls;
        auto& sl = slots_[k];
        int v = -1;
        for (int i = 0; i < (int)sl.size(); i++) {
            if (sl[i].key < 0) { v = i; break; }
            if (sl[i].tick == tick_) continue;
            if (v < 0 || heat(sl[i].key) < heat(sl[v].key)) v = i;
        }
        if (v < 0) return;
        if (sl[v].key >= 0) {
            if (heat(key) < heat(sl[v].key) + fill_margin()) return;
            where_[sl[v].key] = {-1, -1};
        }
        if (staging_used + cls_size_[k] > STAGING) {  // cap to single staging buffer (256 MB >= 64 experts)
            if (sl[v].key >= 0) where_[sl[v].key] = {k, v};
            return;
        }
        jobs.push_back({key, k, v, staging_used, cls_size_[k]});
        fresh_[key] = 1;
        staging_used += cls_size_[k];
        sl[v].key = key;
        sl[v].tick = tick_;
        where_[key] = {k, v};
        fills_++;
    }

    // Starts the upload of the repacked cache fills on the copy stream.
    void start_fill_copies() {
        fill_job_.get();
        for (const FillJob& fj : fill_jobs_) {
            const Slot& sl = slots_[fj.cls][fj.slot];
            CUDA_CHECK(cudaMemcpyAsync(sl.buf + sl.off, staging_ + fj.staging_off, fj.bytes, cudaMemcpyHostToDevice,
                                       copy_stream_));
        }
        CUDA_CHECK(cudaEventRecord(fill_done_, copy_stream_));
    }
    // The cache fills planned before the last pass are in their slots (blocks until they are).
    void fills_landed() {
        if (fill_job_.valid()) start_fill_copies();
        CUDA_CHECK(cudaEventSynchronize(fill_done_));
        for (const FillJob& fj : fill_jobs_) fresh_[fj.key] = 0;
        fill_jobs_.clear();
        filling_ = false;
    }

    void load_stats() {
        if (opt_.stats_path.empty()) return;
        std::ifstream f(opt_.stats_path, std::ios::binary);
        if (!f) return;
        std::vector<uint64_t> v(n_keys(), 0);
        f.read((char*)v.data(), v.size() * 8);
        if ((size_t)f.gcount() >= (size_t)c_.n_layers * c_.n_experts * 8) usage_ = v;
    }
    void save_stats() {
        if (opt_.stats_path.empty()) return;
        std::ofstream f(opt_.stats_path, std::ios::binary);
        f.write((const char*)usage_.data(), usage_.size() * 8);
    }

    // ---- kernel launch wrappers ---------------------------------------------------------------
    void ensure_qx(uint64_t x, int n, int cols, int x_stride) {
        if (!use_graph_ && qx_valid_ && qx_x_ == x && qx_n_ == n && qx_cols_ == cols && qx_stride_ == x_stride) return;
        quantize_x_q8_kernel<<<dim3(cols >> 5, n), 32, 0, stream_>>>(
            reinterpret_cast<const float*>(x), reinterpret_cast<int8_t*>(xq_), reinterpret_cast<float*>(xs_),
            cols, x_stride);
        qx_valid_ = true;
        qx_x_ = x; qx_n_ = n; qx_cols_ = cols; qx_stride_ = x_stride;
    }

    void mat(const CM& m, uint64_t x, uint64_t y, int n, int x_stride, uint32_t post = 0, float post_scale = 0.0f) {
        if (y == qx_x_) qx_valid_ = false;
        if (n >= GEMM_MIN && m.rows % 64 == 0) {
            dim3 grid(groups(m.rows, 64), groups(n, 64));
            if (m.q8)
                q4_gemm_wmma_kernel<Codec::Q8, false, false><<<grid, 256, 0, stream_>>>(
                    m.w, m.s, 0, 0, x, y, 0, 0, 0, 0, m.rows, m.cols, n, x_stride, m.rows, post, post_scale);
            else if (m.q6k)
                q4_gemm_wmma_kernel<Codec::Q6K, false, false><<<grid, 256, 0, stream_>>>(
                    m.w, 0, 0, 0, x, y, 0, 0, 0, 0, m.rows, m.cols, n, x_stride, m.rows, post, post_scale);
            else
                q4_gemm_wmma_kernel<Codec::F32, false, false><<<grid, 256, 0, stream_>>>(
                    m.w, 0, 0, 0, x, y, 0, 0, 0, 0, m.rows, m.cols, n, x_stride, m.rows, post, post_scale);
        } else if (use_dp4a_ && m.q8 && n <= NT) {
            ensure_qx(x, n, m.cols, x_stride);
            if (m.rows <= WIDE_ROWS && m.cols >= 2048) {
                q4_matmul_wide_q8_dp4a_kernel<<<m.rows, 256, 0, stream_>>>(
                    m.w, m.s, reinterpret_cast<const int8_t*>(xq_), reinterpret_cast<const float*>(xs_), y,
                    m.rows, m.cols, n, m.rows, post, post_scale);
            } else {
                dim3 grid(groups(m.rows, 8), 1);
                q4_matmul_q8_dp4a_kernel<false, false><<<grid, 256, 0, stream_>>>(
                    m.w, m.s, 0, 0, reinterpret_cast<const int8_t*>(xq_), reinterpret_cast<const float*>(xs_), y, 0, 0,
                    0, 0, m.rows, m.cols, n, m.rows, post, post_scale);
            }
        } else if (!m.q6k && m.rows <= WIDE_ROWS && m.cols >= 2048) {
            dim3 grid(m.rows, groups(n, NT));
            if (m.q8)
                q4_matmul_wide_kernel<Codec::Q8><<<grid, 256, 0, stream_>>>(
                    m.w, m.s, x, y, m.rows, m.cols, n, x_stride, m.rows, post, post_scale);
            else
                q4_matmul_wide_kernel<Codec::F32><<<grid, 256, 0, stream_>>>(
                    m.w, 0, x, y, m.rows, m.cols, n, x_stride, m.rows, post, post_scale);
        } else {
            dim3 grid(groups(m.rows, 8), groups(n, NT));
            if (m.q8) {
                auto launch = [&]<int Rows>() {
                    q4_matmul_kernel<Codec::Q8, false, false, Rows><<<grid, 256, 0, stream_>>>(
                        m.w, m.s, 0, 0, x, y, 0, 0, 0, 0, m.rows, m.cols, n, x_stride, m.rows, post, post_scale);
                };
                switch (n) {
                case 1:
                    launch.template operator()<1>();
                    break;
                case 2:
                    launch.template operator()<2>();
                    break;
                case 3:
                    launch.template operator()<3>();
                    break;
                case 4:
                    launch.template operator()<4>();
                    break;
                default:
                    launch.template operator()<NT>();
                    break;
                }
            } else if (m.q6k)
                q4_matmul_kernel<Codec::Q6K, false, false><<<grid, 256, 0, stream_>>>(
                    m.w, 0, 0, 0, x, y, 0, 0, 0, 0, m.rows, m.cols, n, x_stride, m.rows, post, post_scale);
            else
                q4_matmul_kernel<Codec::F32, false, false><<<grid, 256, 0, stream_>>>(
                    m.w, 0, 0, 0, x, y, 0, 0, 0, 0, m.rows, m.cols, n, x_stride, m.rows, post, post_scale);
        }
    }

    void mat_swiglu(const CM& g, const CM& u, uint64_t x, uint64_t y, int n) {
        if (y == qx_x_) qx_valid_ = false;
        if (n >= GEMM_MIN && g.rows % 64 == 0) {
            dim3 grid(groups(g.rows, 64), groups(n, 64));
            if (g.q8)
                q4_gemm_wmma_kernel<Codec::Q8, false, true><<<grid, 256, 0, stream_>>>(
                    g.w, g.s, u.w, u.s, x, y, 0, 0, 0, 0, g.rows, g.cols, n, g.cols, g.rows, 0, 0.0f);
            else
                q4_gemm_wmma_kernel<Codec::F32, false, true><<<grid, 256, 0, stream_>>>(
                    g.w, 0, u.w, 0, x, y, 0, 0, 0, 0, g.rows, g.cols, n, g.cols, g.rows, 0, 0.0f);
        } else if (use_dp4a_ && g.q8 && n <= NT) {
            ensure_qx(x, n, g.cols, g.cols);
            dim3 grid(groups(g.rows, 8), 1);
            q4_matmul_q8_dp4a_kernel<false, true><<<grid, 256, 0, stream_>>>(
                g.w, g.s, u.w, u.s, reinterpret_cast<const int8_t*>(xq_), reinterpret_cast<const float*>(xs_), y, 0, 0,
                0, 0, g.rows, g.cols, n, g.rows, 0, 0.0f);
        } else {
            dim3 grid(groups(g.rows, 8), groups(n, NT));
            if (g.q8)
                q4_matmul_kernel<Codec::Q8, false, true><<<grid, 256, 0, stream_>>>(
                    g.w, g.s, u.w, u.s, x, y, 0, 0, 0, 0, g.rows, g.cols, n, g.cols, g.rows, 0, 0.0f);
            else
                q4_matmul_kernel<Codec::F32, false, true><<<grid, 256, 0, stream_>>>(
                    g.w, 0, u.w, 0, x, y, 0, 0, 0, 0, g.rows, g.cols, n, g.cols, g.rows, 0, 0.0f);
        }
    }

    template <bool SwiGLU>
    void dispatch_expert(Codec codec, bool gemm, uint64_t tab, uint64_t tk, uint64_t x, uint64_t y, uint32_t woff1,
                         uint32_t soff1, uint32_t woff2, uint32_t soff2, uint32_t rows, uint32_t cols, uint32_t x_stride,
                         uint32_t y_stride, uint32_t x_mode, uint32_t ne) {
        const uint32_t rpw = gemm ? 64u : 8u;
        dim3 grid(groups(rows, rpw), ne);
        auto launch = [&](auto tag) {
            constexpr Codec C = decltype(tag)::value;
            if (gemm)
                q4_gemm_wmma_kernel<C, true, SwiGLU><<<grid, 256, 0, stream_>>>(
                    tab, tk, 0, 0, x, y, woff1, soff1, woff2, soff2, rows, cols, x_mode, x_stride, y_stride, 0, 0.0f);
            else
                q4_matmul_kernel<C, true, SwiGLU><<<grid, 256, 0, stream_>>>(
                    tab, tk, 0, 0, x, y, woff1, soff1, woff2, soff2, rows, cols, x_mode, x_stride, y_stride, 0, 0.0f);
        };
        switch (codec) {
            case Codec::Q4K: launch(std::integral_constant<Codec, Codec::Q4K>{}); break;
            case Codec::Q5K: launch(std::integral_constant<Codec, Codec::Q5K>{}); break;
            case Codec::Q8: launch(std::integral_constant<Codec, Codec::Q8>{}); break;
            case Codec::Q51: launch(std::integral_constant<Codec, Codec::Q51>{}); break;
            case Codec::Q6K: launch(std::integral_constant<Codec, Codec::Q6K>{}); break;
            default: throw std::runtime_error("unsupported expert codec");
        }
    }

    // combine: first add the block output mix_ into the streams with the logits of the mixer before (hc_combine).
    void hc_mix(const CHc& h, uint64_t x, int n, bool combine = false) {
        qx_valid_ = false;
        const int H = c_.hidden, HC = c_.hc_dim();
        const uint64_t inj_in = inj_cur_, inj_out = inj_cur_ == inj_ ? inj2_ : inj_;
        // decode: the combine, the norm and the injection logits in one launch
        const bool fuse = hc_fuse_ && !use_graph_ && n < GEMM_MIN && c_.hc <= 4 && H <= 4096 && !(h.has_inject && h.inject.q8);
        if (fuse) {
            q4_hc_step_kernel<<<dim3(n, c_.hc), 256, 0, stream_>>>(
                reinterpret_cast<float*>(x), reinterpret_cast<const float*>(h.norm), reinterpret_cast<float*>(xnorm_),
                h.has_inject ? reinterpret_cast<const float*>(h.inject.w) : nullptr, reinterpret_cast<float*>(inj_out),
                combine ? reinterpret_cast<const float*>(inj_in) : nullptr, reinterpret_cast<const float*>(mix_),
                H, c_.hc, c_.rms_eps);
            if (h.has_inject) { inj_cur_ = inj_out; inj_parts_ = true; }
            mat(h.down, xnorm_, lo_, n, HC, 1, 1.0f / c_.hc);
        } else {
            if (combine && inj_parts_) throw std::runtime_error("hyper-connection mixers of one block differ in format");
            if (combine) hc_combine(x, n);
            q4_hc_norm_kernel<<<dim3(n, c_.hc), 256, 0, stream_>>>(
                reinterpret_cast<const float*>(x), reinterpret_cast<const float*>(h.norm),
                reinterpret_cast<float*>(xnorm_), H, c_.hc, c_.rms_eps);
            mat(h.down, xnorm_, lo_, n, HC, 1, 1.0f / c_.hc);
            if (h.has_inject) {
                mat(h.inject, xnorm_, inj_out, n, HC);
                inj_cur_ = inj_out;
                inj_parts_ = false;
            }
        }
        qx_valid_ = false;
        mat(h.up, lo_, gate_, n, c_.hc_rank);
        q4_hc_mix_kernel<<<dim3(groups(H, 256), n), 256, 0, stream_>>>(
            reinterpret_cast<const float*>(xnorm_), reinterpret_cast<const float*>(gate_),
            reinterpret_cast<float*>(xn_), H, c_.hc);
        qx_valid_ = false;
    }

    void hc_combine(uint64_t x, int n) {
        q4_hc_combine_kernel<<<dim3(groups(c_.hidden, 256), n), 256, 0, stream_>>>(
            reinterpret_cast<float*>(x), reinterpret_cast<const float*>(inj_cur_),
            reinterpret_cast<const float*>(mix_), c_.hidden, c_.hc);
    }

    void ple(int l, int n) {
        qx_valid_ = false;
        const CLayer& g = L_[l];
        const int H = c_.hidden, HC = c_.hc_dim();
        const size_t hb = (size_t)ple_hist_ * HC * 4;
        mat(g.ple_key, emb_, pkey_, n, H);
        mat(g.ple_value, emb_, pval_, n, H);
        CUDA_CHECK(cudaMemcpyAsync(reinterpret_cast<void*>(ppad_), ple_state_, hb, cudaMemcpyDeviceToDevice, stream_));
        q4_ple_gate_kernel<<<dim3(n, c_.hc), 256, 0, stream_>>>(
            reinterpret_cast<const float*>(pkey_), reinterpret_cast<const float*>(pval_),
            reinterpret_cast<const float*>(x_), reinterpret_cast<const float*>(g.ple_wk),
            reinterpret_cast<const float*>(g.ple_wq), reinterpret_cast<const float*>(g.ple_wc),
            reinterpret_cast<float*>(pgated_), reinterpret_cast<float*>(ppad_), H, c_.hc, ple_hist_, c_.rms_eps);
        q4_ple_conv_kernel<<<dim3(groups(HC, 256), n), 256, 0, stream_>>>(
            reinterpret_cast<float*>(x_), reinterpret_cast<const float*>(pgated_),
            reinterpret_cast<const float*>(ppad_), reinterpret_cast<const float*>(g.ple_conv),
            HC, c_.ple_kernel, c_.ple_ngram, ple_hist_);
        CUDA_CHECK(cudaMemcpyAsync(ple_state_, reinterpret_cast<uint8_t*>(ppad_) + (size_t)n * HC * 4, hb,
                                   cudaMemcpyDeviceToDevice, stream_));
    }

    void select_tokens(int n, int width) {
        int tiles = groups(width, 1024);
        reduce_logits<false><<<dim3(tiles, n), 256, 0, stream_>>>((const float*)logits_, nullptr,
                                                                  (TokenWinner*)partial_winners_, width);
        reduce_logits<true><<<dim3(1, n), 256, 0, stream_>>>(nullptr, (const TokenWinner*)partial_winners_,
                                                             (TokenWinner*)winners_, tiles);
        CUDA_CHECK(
            cudaMemcpyAsync(hlog_, (void*)winners_, size_t(n) * sizeof(TokenWinner), cudaMemcpyDeviceToHost, stream_));
    }

    bool prompt_projection(const CM& m, uint64_t x, uint64_t y, int n, bool packed = false) {
        const size_t count = size_t(m.rows) * m.cols, inputs = size_t(n) * m.cols;
        if (!prompt_fast_ || n < 512 || m.q6k || m.cols % 32 || m.rows % 16 ||
            count > size_t(acts_cap_) * c_.top_k * c_.hidden * 2 ||
            inputs > size_t(acts_cap_) * c_.top_k * c_.moe_inter * 2) {
            mat(m, x, y, n, m.cols);
            return false;
        }
        if (!packed)
            pack_prompt_half<<<groups((uint32_t)inputs, 256), 256, 0, stream_>>>((const float*)x, nullptr, nullptr,
                                                                                 (half*)act_, (int)inputs);
        pack_prompt_half<<<groups((uint32_t)count, 256), 256, 0, stream_>>>(
            (const float*)m.w, m.q8 ? (const int8_t*)m.w : nullptr, (const float*)m.s, (half*)ey_, (int)count);
        const float one = 1, zero = 0;
        check_blas(cublasGemmEx(blas_, CUBLAS_OP_T, CUBLAS_OP_N, m.rows, n, m.cols, &one, (void*)ey_, CUDA_R_16F,
                                m.cols, (void*)act_, CUDA_R_16F, m.cols, &zero, (void*)y, CUDA_R_32F, m.rows,
                                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        return true;
    }

    void deltanet(int l, int n, bool snap) {
        const CLayer& g = L_[l];
        const int s = slot_[l], H = c_.hidden;
        bool packed = prompt_projection(g.qkv, xn_, qkv_, n);
        packed = prompt_projection(g.z, xn_, z_, n, packed);
        if (n <= NT && H >= 2048 && !g.alpha.q8 && !g.alpha.q6k && !g.beta.q8 && !g.beta.q6k &&
            g.alpha.rows == g.beta.rows && g.alpha.cols == H && g.beta.cols == H && g.alpha.rows <= WIDE_ROWS) {
            q4_matmul_wide_kernel<Codec::F32, true><<<dim3(g.alpha.rows, 1, 2), 256, 0, stream_>>>(
                g.alpha.w, 0, xn_, a_, g.alpha.rows, H, n, H, g.alpha.rows, 0, 1, g.beta.w, b_);
        } else {
            packed = prompt_projection(g.alpha, xn_, a_, n, packed);
            prompt_projection(g.beta, xn_, b_, n, packed);
        }
        const size_t cs = (size_t)(c_.conv_kernel - 1) * c_.conv_dim() * 4;
        const size_t rs = (size_t)c_.lin_v_heads * c_.lin_k_dim * c_.lin_v_dim * 4;
        const bool prompt =
            prompt_fast_ && !snap && n >= 512 && size_t(n) * c_.conv_dim() <= size_t(acts_cap_) * c_.top_k * H;
        if (prompt) {
            prepare_recurrence<<<dim3(n, 2 * c_.lin_k_heads + c_.lin_v_heads), 128, 0, stream_>>>(
                (const float*)qkv_, (const float*)g.conv, (const float*)(conv_state_ + s * cs), (float*)ey_, (float*)a_,
                (float*)b_, (const float*)g.neg_a, (const float*)g.dt_bias, n, c_.lin_k_heads, c_.lin_v_heads);
            CUDA_CHECK(cudaMemcpyAsync(conv_state_ + s * cs, (float*)qkv_ + size_t(n - 3) * c_.conv_dim(), cs,
                                       cudaMemcpyDeviceToDevice, stream_));
            prompt_recurrence<<<dim3(c_.lin_v_heads, 4), 128, 0, stream_>>>(
                (float*)ey_, (float*)a_, (float*)b_, (float*)(rec_state_ + s * rs), (float*)core_, n, c_.lin_k_heads,
                c_.lin_v_heads);
        } else {
            const uint64_t cs_snap = snap ? reinterpret_cast<uint64_t>(conv_snap_ + s * cs) : 0;
            if (snap)
                conv1d_kernel<true><<<groups(c_.conv_dim(), 256), 256, 0, stream_>>>(
                    reinterpret_cast<float*>(qkv_), reinterpret_cast<const float*>(g.conv),
                    reinterpret_cast<float*>(conv_state_ + s * cs), n, c_.conv_dim(), cs_snap,
                    (uint32_t)conv_state_sz_);
            else
                conv1d_kernel<false><<<groups(c_.conv_dim(), 256), 256, 0, stream_>>>(
                    reinterpret_cast<float*>(qkv_), reinterpret_cast<const float*>(g.conv),
                    reinterpret_cast<float*>(conv_state_ + s * cs), n, c_.conv_dim(), 0, 0);

            const uint64_t rs_snap = snap ? reinterpret_cast<uint64_t>(rec_snap_ + s * rs) : 0;
            if (snap)
                deltanet_tiled_kernel<true><<<dim3(c_.lin_v_heads, c_.lin_v_dim / 16), 128, 0, stream_>>>(
                    reinterpret_cast<const float*>(qkv_), reinterpret_cast<const float*>(a_),
                    reinterpret_cast<const float*>(b_), reinterpret_cast<const float*>(g.neg_a),
                    reinterpret_cast<const float*>(g.dt_bias), reinterpret_cast<float*>(rec_state_ + s * rs),
                    reinterpret_cast<float*>(core_), n, c_.conv_dim(), c_.lin_key_dim(), c_.lin_v_heads,
                    c_.lin_v_heads / c_.lin_k_heads, rs_snap, (uint32_t)rec_state_sz_);
            else
                deltanet_tiled_kernel<false><<<dim3(c_.lin_v_heads, c_.lin_v_dim / 16), 128, 0, stream_>>>(
                    reinterpret_cast<const float*>(qkv_), reinterpret_cast<const float*>(a_),
                    reinterpret_cast<const float*>(b_), reinterpret_cast<const float*>(g.neg_a),
                    reinterpret_cast<const float*>(g.dt_bias), reinterpret_cast<float*>(rec_state_ + s * rs),
                    reinterpret_cast<float*>(core_), n, c_.conv_dim(), c_.lin_key_dim(), c_.lin_v_heads,
                    c_.lin_v_heads / c_.lin_k_heads, 0, 0);
        }
        gated_norm_sigmoid_kernel<<<dim3(n, c_.lin_v_heads), 128, 0, stream_>>>(
            reinterpret_cast<float*>(core_), reinterpret_cast<const float*>(z_),
            reinterpret_cast<const float*>(g.lnorm), c_.lin_v_heads, c_.rms_eps);
        qx_valid_ = false;
        prompt_projection(g.out, core_, mix_, n);
    }

    template <class Fn>
    void run_graph(std::unordered_map<uint64_t, cudaGraphExec_t>& cache, uint64_t key, Fn&& record) {
        auto it = cache.find(key);
        if (it == cache.end()) {
            cudaGraph_t graph = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));
            record();
            CUDA_CHECK(cudaStreamEndCapture(stream_, &graph));
            cudaGraphExec_t exec = nullptr;
            CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
            cudaGraphDestroy(graph);
            it = cache.emplace(key, exec).first;
        }
        CUDA_CHECK(cudaGraphLaunch(it->second, stream_));
    }

    void finish_index_updates(const std::vector<QsaUpdate>& updates, int n, int pos) {
        for (auto u : updates) {
            const float* host = (float*)hqsa_ + size_t(qsa_slot_[u.layer]) * host_cap_ * c_.hidden;
            qsa_.update(u.layer, u.projected ? nullptr : host, n, pos, u.projected ? host : nullptr);
        }
    }

    void attention(int l, int n, int pos, std::vector<QsaUpdate>& deferred, const AttnDynParams* dyn = nullptr,
                   int fixed_splits = 0, bool kv_only = false) {
        const CLayer& g = L_[l];
        const int H = c_.hidden, AD = c_.n_heads * c_.head_dim;
        const size_t kv = (size_t)slot_[l] * kv_cap_ * c_.n_kv_heads * c_.head_dim * 2;
        auto project = [&] {
            if (!kv_only)
                mat(g.q, xn_, qg_, n, H);
            mat(g.k, xn_, kb_, n, H);
            mat(g.v, xn_, vb_, n, H);
            qk_norm_rope_kv16_kernel<<<dim3(n, (kv_only ? 0 : c_.n_heads) + c_.n_kv_heads), 256, 0, stream_>>>(
                reinterpret_cast<const float*>(qg_), reinterpret_cast<const float*>(kb_),
                reinterpret_cast<const float*>(vb_), reinterpret_cast<float*>(qo_),
                reinterpret_cast<uint32_t*>(kcache_ + kv), reinterpret_cast<uint32_t*>(vcache_ + kv),
                reinterpret_cast<const float*>(g.qn), reinterpret_cast<const float*>(g.kn),
                reinterpret_cast<const float*>(rope_), pos, dyn, kv_only ? 0 : c_.n_heads, c_.n_kv_heads, c_.rope_dim,
                c_.rms_eps);
        };
        bool masked = false, selected = false, qkv_started = false;
        if (qsa_slot_[l] >= 0) {
            const int cr = w_.layers[l].compress, top = qsa_.top_blocks(l), blocks = (pos + n) / cr;
            const bool select = !dyn && !kv_only && qsa_.needs_select(l, pos, n);
            const size_t scratch = size_t(acts_cap_) * c_.top_k * c_.hidden;
            selected = sparse_ && select && n >= 2048 && pos % cr == 0 && g.index_q_norm && top > 0 &&
                       size_t(blocks) * 128 <= size_t(acts_cap_) * AD &&
                       size_t(n) * top <= size_t(acts_cap_) * c_.top_k * c_.moe_inter && size_t(blocks) * 4 <= scratch;
            float* host = (float*)hqsa_ + size_t(qsa_slot_[l]) * host_cap_ * H;
            if (selected) {
                ++sparse_batches_;
                mat(g.index_q, xn_, qg_, n, H);
                mat(g.index_k, xn_, kb_, n, H);
                CUDA_CHECK(cudaMemcpyAsync(host, (void*)kb_, size_t(n) * 128 * 4, cudaMemcpyDeviceToHost, stream_));
                if (pos)
                    CUDA_CHECK(cudaMemcpyAsync((void*)qo_, qsa_.pooled_keys(l), size_t(pos / cr) * 128 * 4,
                                               cudaMemcpyHostToDevice, stream_));
                prepare_index<<<dim3(n, 5), 128, 0, stream_>>>((float*)qg_, (float*)kb_, (float*)qo_,
                                                               (float*)g.index_q_norm, (float*)g.index_k_norm,
                                                               (float*)rope_, pos, n, cr, c_.rope_dim, c_.rms_eps);
                const int batch = int(std::min<size_t>(n, scratch / (4 * size_t(blocks))));
                const float one = 1, zero = 0;
                for (int t = 0; t < n; t += batch) {
                    int m = std::min(batch, n - t);
                    check_blas(cublasSgemm(blas_, CUBLAS_OP_T, CUBLAS_OP_N, blocks, m * 4, 128, &one, (float*)qo_, 128,
                                           (float*)qg_ + size_t(t) * 512, 128, &zero, (float*)ey_, blocks));
                    select_blocks<<<m, 256, 0, stream_>>>((float*)ey_, blocks, (unsigned*)act_ + size_t(t) * top,
                                                          pos + t, cr, top);
                }
                deferred.push_back({l, true});
            } else {
                const bool projected = project_qsa_ && select && n >= GEMM_MIN && g.index_q_norm;
                const size_t keys = size_t(n) * c_.idx_dim;
                if (projected) {
                    mat(g.index_k, xn_, kb_, n, H);
                    mat(g.index_q, xn_, qg_, n, H);
                    CUDA_CHECK(cudaMemcpyAsync(host, (void*)kb_, keys * 4, cudaMemcpyDeviceToHost, stream_));
                    CUDA_CHECK(cudaMemcpyAsync(host + keys, (void*)qg_, keys * c_.idx_heads * 4, cudaMemcpyDeviceToHost,
                                               stream_));
                } else {
                    CUDA_CHECK(cudaMemcpyAsync(host, (void*)xn_, size_t(n) * H * 4, cudaMemcpyDeviceToHost, stream_));
                }
                if (select) {
                    if (n >= 128 || projected) {
                        CUDA_CHECK(cudaEventRecord(route_done_, stream_));
                        project();
                        qkv_started = true;
                        CUDA_CHECK(cudaEventSynchronize(route_done_));
                    } else {
                        CUDA_CHECK(cudaStreamSynchronize(stream_));
                    }
                    std::vector<std::vector<int>> blocks_by_token;
                    qsa_.update(l, projected ? nullptr : host, n, pos, projected ? host : nullptr);
                    qsa_.select(l, projected ? nullptr : host, n, pos, blocks_by_token,
                                projected ? host + keys : nullptr, (uint32_t*)hmask_, mask_words_);
                    CUDA_CHECK(cudaMemcpyAsync((void*)dmask_, hmask_, size_t(n) * mask_words_ * 4,
                                               cudaMemcpyHostToDevice, stream_));
                    masked = true;
                } else if (!dyn)
                    deferred.push_back({l});
            }
        }
        if (!qkv_started)
            project();

        if (kv_only)
            return;
        if (selected || (prompt_fast_ && n >= 128 && (!masked || project_qsa_) && !dyn)) {
            if (selected)
                prompt_attention<true><<<dim3(n, c_.n_kv_heads), 128, 0, stream_>>>(
                    (float*)qo_, (half*)(kcache_ + kv), (half*)(vcache_ + kv), (float*)qg_, (float*)att_,
                    (unsigned*)act_, n, pos, c_.n_heads, c_.n_kv_heads, w_.layers[l].compress, qsa_.top_blocks(l));
            else if (masked)
                prompt_attention<false, true><<<dim3(groups(n, 16), c_.n_heads), 128, 0, stream_>>>(
                    (float*)qo_, (half*)(kcache_ + kv), (half*)(vcache_ + kv), (float*)qg_, (float*)att_,
                    (unsigned*)dmask_, n, pos, c_.n_heads, c_.n_kv_heads, w_.layers[l].compress, mask_words_);
            else
                prompt_attention<false><<<dim3(groups(n, 16), c_.n_heads), 128, 0, stream_>>>(
                    (float*)qo_, (half*)(kcache_ + kv), (half*)(vcache_ + kv), (float*)qg_, (float*)att_, nullptr, n,
                    pos, c_.n_heads, c_.n_kv_heads, 1, 0);
            qx_valid_ = false;
            mat(g.o, att_, mix_, n, AD);
            return;
        }
        const int maxlen = pos + n;
        int splits = fixed_splits ? fixed_splits : (n <= NT ? (maxlen + 255) / 256 : (maxlen + 1023) / 1024);
        if (!fixed_splits) splits = std::max(1, std::min(splits, std::min(64, ATT_PART_MAX / n)));
        const int chunk = (maxlen + splits - 1) / splits;
        const float scale = 1.0f / std::sqrt((float)c_.head_dim);
        if (masked)
            attention_kv16_kernel<true><<<dim3(n, c_.n_heads, splits), 256, 0, stream_>>>(
                reinterpret_cast<const float*>(qo_), kcache_ + kv, vcache_ + kv, reinterpret_cast<float*>(part_), pos,
                c_.n_heads, c_.n_kv_heads, chunk, splits, nullptr, scale, reinterpret_cast<const uint32_t*>(dmask_),
                w_.layers[l].compress, mask_words_);
        else
            attention_kv16_kernel<false><<<dim3(n, c_.n_heads, splits), 256, 0, stream_>>>(
                reinterpret_cast<const float*>(qo_), kcache_ + kv, vcache_ + kv, reinterpret_cast<float*>(part_), pos,
                c_.n_heads, c_.n_kv_heads, chunk, splits, dyn, scale, nullptr, 0, 0);

        attn_combine_kernel<<<dim3(n, c_.n_heads), 256, 0, stream_>>>(
            reinterpret_cast<const float*>(part_), reinterpret_cast<const float*>(qg_), reinterpret_cast<float*>(att_),
            c_.n_heads, splits);
        qx_valid_ = false;
        mat(g.o, att_, mix_, n, AD);
    }

    void moe_route_and_copy(int l, int n) {
        const CLayer& g = L_[l];
        const int H = c_.hidden, TK = c_.top_k, E = c_.n_experts;
        mat(g.router, xn_, rlogits_, n, H);
        const bool mapped = route_handoff_ && n <= NT;
        moe_route_kernel<<<n, 256, 0, stream_>>>(reinterpret_cast<const float*>(rlogits_),
                                                 reinterpret_cast<uint32_t*>(sel_), reinterpret_cast<float*>(selw_), E,
                                                 TK, mapped ? mapped_ids_ : nullptr, (const float*)xn_,
                                                 mapped ? mapped_input_ : nullptr, H);
        if (mapped)
            return;
        CUDA_CHECK(cudaMemcpyAsync(hsel_, reinterpret_cast<void*>(sel_), (size_t)n * TK * 4, cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaMemcpyAsync(hxn_, reinterpret_cast<void*>(xn_), (size_t)n * H * 4, cudaMemcpyDeviceToHost, stream_));
    }

    void moe(int l, int n, uint64_t x_addr, bool route_already_queued = false) {
        const CLayer& g = L_[l];
        const Q4Layer& W = w_.layers[l];
        const int H = c_.hidden, TK = c_.top_k, E = c_.n_experts, I = c_.moe_inter;
        // Run router + route + host readbacks FIRST and record route_done_, then enqueue the shared expert
        // behind it so the GPU executes the shared expert while the CPU computes uncached routed experts.
        if (!route_already_queued) moe_route_and_copy(l, n);
        const bool plan =
            route_slots_ && !stream_on_ && !xscratch_ && !filling_ && tail_skip_ == 0 && n <= NT && n * TK <= 128;
        if (plan) {
            for (int e = 0; e < E; ++e) {
                auto loc = where_[l * E + e];
                route_slots_[e] = loc.first < 0 ? 0 : slot_addr(loc);
            }
            CUDA_CHECK(cudaMemcpyAsync((void*)route_device_slots_, route_slots_, E * sizeof(uint64_t),
                                       cudaMemcpyHostToDevice, stream_));
            plan_expert_rows<<<1, 128, 0, stream_>>>((uint32_t*)sel_, (uint64_t*)route_device_slots_,
                                                     (ExpertEntry*)dtab_, (uint32_t*)(dtab_ + htab_toks_), n * TK, TK);
        }
        CUDA_CHECK(cudaEventRecord(route_done_, stream_));

        if (use_graph_ && n <= NT) {
            const uint64_t skey = ((uint64_t)l << 8) | (uint64_t)n;
            run_graph(shared_graphs_, skey, [&] {
                mat(g.sgate, xn_, sgate_, n, H);
                mat_swiglu(g.sh_gate, g.sh_up, xn_, sact_, n);
                qx_valid_ = false;
                mat(g.sh_down, sact_, sy_, n, c_.shared_inter);
            });
        } else {
            mat(g.sgate, xn_, sgate_, n, H);
            mat_swiglu(g.sh_gate, g.sh_up, xn_, sact_, n);
            qx_valid_ = false;
            mat(g.sh_down, sact_, sy_, n, c_.shared_inter);
        }

        auto tp0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 20000 && cudaEventQuery(route_done_) == cudaErrorNotReady; i++) {}
        CUDA_CHECK(cudaEventSynchronize(route_done_));
        auto tp1 = std::chrono::steady_clock::now();
        const bool st = stream_on_ && l < c_.n_layers;  // the uncached experts of this layer are streamed
        if (st) stream_synced(l);
        const uint64_t sbase = st ? reinterpret_cast<uint64_t>(sreg_[l & 1]) : 0;
        if (filling_) {
            if (fill_job_.valid() && fill_repacked_.load(std::memory_order_acquire)) start_fill_copies();
            if (!fill_job_.valid() && cudaEventQuery(fill_done_) == cudaSuccess) fills_landed();
        }

        const uint32_t* sel = reinterpret_cast<const uint32_t*>(hsel_);
        if (trace_) {
            const uint32_t h[3] = {1, (uint32_t)l, (uint32_t)n};
            std::fwrite(h, 4, 3, trace_);
            std::fwrite(sel, 4, (size_t)n * TK, trace_);
        }
        per_.resize(E);
        for (auto& p : per_) p.clear();
        for (int i = 0; i < n * TK; i++) per_[sel[i]].push_back(i);

        const bool gemm = n >= EXPERT_GEMM_MIN && I % 64 == 0 && H % 64 == 0;
        const uint32_t chunk = gemm ? 64 : NT;
        ExpertEntry* ent = reinterpret_cast<ExpertEntry*>(htab_);
        uint32_t* toks = reinterpret_cast<uint32_t*>(htab_ + htab_toks_);
        uint32_t* comb = reinterpret_cast<uint32_t*>(htab_ + htab_comb_);
        uint32_t ne = 0, row = 0;
        cpu_experts_.clear();
        const bool direct = xscratch_ && !st && !victims_.empty();
        const bool skip = tail_skip_ > 0 && !st;
        if (skip) xskip_.assign(E, 0);
        xskip_idx_.clear();
        xcopies_.clear();
        xmiss_.clear();
        for (int e = 0; e < E; e++) {
            if (per_[e].empty()) continue;
            const int key = l * E + e;
            usage_[key] += per_[e].size();
            recent_[key] += (uint32_t)per_[e].size();
            if (ema_ > 0) heat_[key] += (float)per_[e].size();
            if (use_pred_) pass_used_.push_back({key, (uint32_t)per_[e].size()});
            if (skip && where_[key].first < 0) {
                bool tail = true;
                for (int i : per_[e]) if (i % TK + 1 < tail_skip_) { tail = false; break; }
                if (tail) { xskip_[e] = 1; continue; }
            }
            if (!direct) continue;
            if (where_[key].first < 0) xmiss_.push_back(e);
            else slots_[where_[key].first][where_[key].second].tick = tick_;
        }
        const bool xd = direct && !xmiss_.empty();
        if (xd) {  // the hottest missed experts of the layer go to the card now (see qwen4_vk.cpp)
            xbase_.assign(E, 0);
            const size_t nd = std::min<size_t>((size_t)direct_limit(n),
                                               (size_t)(std::clamp(xdirect_frac_, 0.f, 1.f) * xmiss_.size() + 0.5f));
            std::partial_sort(xmiss_.begin(), xmiss_.begin() + nd, xmiss_.end(), [&](int a, int b) {
                if (prefer_window_reuse_ && per_[a].size() != per_[b].size())
                    return per_[a].size() > per_[b].size();
                const float ha = heat(l * E + a), hb = heat(l * E + b);
                return ha != hb ? ha > hb : a < b;
            });
            const int k = g.cls;
            auto& sl = slots_[k];
            uint32_t nscratch = 0;
            for (size_t i = 0; i < nd; i++) {
                const int e = xmiss_[i], key = l * E + e;
                int v = -1;
                while (vnext_[k] < victims_[k].size()) {  // the coldest slot not used in this pass
                    const int c = victims_[k][vnext_[k]];
                    if (sl[c].tick != tick_) { v = c; break; }
                    vnext_[k]++;
                }
                if (v >= 0 && (sl[v].key < 0 || heat(key) >= heat(sl[v].key) + fill_margin())) {
                    if (sl[v].key >= 0) where_[sl[v].key] = {-1, -1};
                    sl[v].key = key;
                    sl[v].tick = tick_;
                    where_[key] = {k, v};
                    vnext_[k]++;
                    fills_++;
                    xcopies_.push_back({sl[v].buf + sl[v].off, e});
                } else {
                    if (nscratch >= (uint32_t)xdirect_max_)
                        continue;
                    xbase_[e] = reinterpret_cast<uint64_t>(xscratch_) + (uint64_t)nscratch * g.slot_size;
                    xcopies_.push_back({xscratch_ + (size_t)nscratch * g.slot_size, e});
                    nscratch++;
                }
            }
            xcopied_ += xcopies_.size();
        }
        for (int e = 0; e < E; e++) {
            if (per_[e].empty()) continue;
            const int key = l * E + e;
            uint64_t base;
            if (skip && xskip_[e]) {
                if (!direct) pending_.push_back(key);
                skipped_ += per_[e].size();
                xskip_idx_.insert(xskip_idx_.end(), per_[e].begin(), per_[e].end());
                continue;
            }
            if (xd && where_[key].first < 0 && xbase_[e]) {
                direct_ += per_[e].size();
                base = xbase_[e];
            } else if (where_[key].first < 0) {
                if (!direct) pending_.push_back(key);
                if (!st) {
                    misses_ += per_[e].size();
                    cpu_experts_.push_back(e);
                    continue;
                }
                streamed_ += per_[e].size();
                base = sbase + (uint64_t)stream_idx_[key] * g.slot_size;
            } else {
                slots_[where_[key].first][where_[key].second].tick = tick_;
                if (filling_ && fresh_[key]) {  // still on its way to the card: the CPU computes it this once
                    misses_ += per_[e].size();
                    cpu_experts_.push_back(e);
                    continue;
                }
                hits_ += per_[e].size();
                base = slot_addr(where_[key]);
            }
            for (size_t i0 = 0; i0 < per_[e].size(); i0 += chunk) {
                const uint32_t cnt = (uint32_t)std::min<size_t>(chunk, per_[e].size() - i0);
                ent[ne++] = {base, row, cnt};
                for (uint32_t j = 0; j < cnt; j++) {
                    const int i = per_[e][i0 + j];
                    toks[row + j] = (uint32_t)(i / TK);
                    comb[i] = row + j;
                }
                row += cnt;
            }
        }
        const uint32_t gpu_rows = row;
        if (st) stream_wait(l);

        // GPU: upload entries + toks and launch cached experts right away so they overlap with CPU experts
        for (const XCopy& c : xcopies_)
            CUDA_CHECK(cudaMemcpyAsync(c.dst, xarena_[l] + (size_t)c.e * g.slot_size, g.slot_size, cudaMemcpyHostToDevice, stream_));
        if (ne) {
            if (!plan) {
                CUDA_CHECK(cudaMemcpyAsync(reinterpret_cast<void*>(dtab_), htab_, ne * sizeof(ExpertEntry),
                                           cudaMemcpyHostToDevice, stream_));
                CUDA_CHECK(cudaMemcpyAsync(reinterpret_cast<void*>(dtab_ + htab_toks_), htab_ + htab_toks_,
                                           gpu_rows * 4, cudaMemcpyHostToDevice, stream_));
            }
            dispatch_expert<true>(g.cu, gemm, dtab_, dtab_ + htab_toks_, xn_, act_, 0, g.s_gate, g.off_up, g.s_up,
                                  I, H, H, I, 0, ne);
            dispatch_expert<false>(g.cd, gemm, dtab_, dtab_ + htab_toks_, act_, ey_, g.off_down, g.s_down, 0, 0,
                                   H, I, I, H, 1, ne);
        }

        if (xd) CUDA_CHECK(cudaEventRecord(chain_done_, stream_));

        // CPU: compute uncached experts directly from mmapped GGUF; pack output to fp16 for 2x less PCIe traffic
        size_t rows_cpu = 0;
        for (int e : cpu_experts_) rows_cpu += per_[e].size();
        cpu_exp_n_ += cpu_experts_.size();
        if (rows_cpu) {
            const float* xn = reinterpret_cast<const float*>(hxn_);
            cg_.resize(rows_cpu * I);
            if (!paired_experts_)
                cu_.resize(rows_cpu * I);
            cx_.resize(rows_cpu * H);
            cy_f32_.resize(rows_cpu * H);
            cmats_.resize(cpu_experts_.size() * 3);
            std::vector<gq::Job> jobs;
            size_t r = 0;
            for (size_t a = 0; a < cpu_experts_.size(); a++) {
                const int e = cpu_experts_[a], cnt = (int)per_[e].size();
                cmats_[a * 3] = W.ex_gate.slice(e);
                cmats_[a * 3 + 1] = W.ex_up.slice(e);
                cmats_[a * 3 + 2] = W.ex_down.slice(e);
                if (shared_arena_ && arena_ready_) {
                    const uint8_t* base = xarena_[l] + size_t(e) * g.slot_size;
                    if (native_expert_layout(W.ex_gate.type))
                        cmats_[a * 3].data = base;
                    if (native_expert_layout(W.ex_up.type))
                        cmats_[a * 3 + 1].data = base + g.off_up;
                    if (native_expert_layout(W.ex_down.type))
                        cmats_[a * 3 + 2].data = base + g.off_down;
                }
                const float* x = xn + (size_t)(per_[e][0] / TK) * H;
                if (cnt > 1) {
                    for (int j = 0; j < cnt; j++)
                        std::memcpy(&cx_[(r + j) * H], xn + (size_t)(per_[e][j] / TK) * H, (size_t)H * 4);
                    x = &cx_[r * H];
                }
                for (int j = 0; j < cnt; j++) comb[per_[e][j]] = gpu_rows + (uint32_t)(r + j);
                jobs.push_back({&cmats_[a * 3], x, &cg_[r * I], cnt});
                if (paired_experts_)
                    jobs.back().up = &cmats_[a * 3 + 1];
                else
                    jobs.push_back({&cmats_[a * 3 + 1], x, &cu_[r * I], cnt});
                r += cnt;
            }
            gq::run_jobs(cpu_, jobs);
            if (!paired_experts_)
                cpu_.parallel_for((int64_t)cg_.size(),
                                  [&](int64_t b, int64_t e2) {
                                      for (int64_t i = b; i < e2; i++)
                                          cg_[i] = ck::silu(cg_[i]) * cu_[i];
                                  },
                                  4096);
            jobs.clear();
            r = 0;
            for (size_t a = 0; a < cpu_experts_.size(); a++) {
                const int cnt = (int)per_[cpu_experts_[a]].size();
                jobs.push_back({&cmats_[a * 3 + 2], &cg_[r * I], cy_f32_.data() + r * H, cnt});
                r += cnt;
            }
            gq::run_jobs(cpu_, jobs);
            uint16_t* cy16 = reinterpret_cast<uint16_t*>(hcy_);
            cpu_.parallel_for((int64_t)rows_cpu, [&](int64_t b, int64_t e2) {
                ck::f32_to_f16_vec(cy_f32_.data() + (size_t)b * H, cy16 + (size_t)b * H, (size_t)(e2 - b) * H);
            }, 1);
        }
        t_gpu_ += std::chrono::duration<double>(tp1 - tp0).count();
        t_cpu_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - tp1).count();
        if (xd) {
            if (xdirect_tune_) {
                const bool done = cudaEventQuery(chain_done_) == cudaSuccess;
                xdirect_frac_ = std::max(0.05f, std::min(0.95f, xdirect_frac_ + (done ? 0.02f : -0.01f)));
            }
            xfrac_sum_ += xdirect_frac_;
            xfrac_n_++;
        }

        size_t rows_up = rows_cpu;
        if (!xskip_idx_.empty()) {  // the lookups left out read a row of zeros behind the CPU rows
            std::memset(hcy_ + rows_cpu * H * 2, 0, (size_t)H * 2);
            for (int i : xskip_idx_) comb[i] = gpu_rows + (uint32_t)rows_cpu;
            rows_up++;
        }
        if (rows_up)
            CUDA_CHECK(cudaMemcpyAsync(reinterpret_cast<void*>(cy16_), hcy_, (size_t)rows_up * H * 2,
                                       cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(reinterpret_cast<void*>(comb_), htab_ + htab_comb_, (size_t)n * TK * 4,
                                   cudaMemcpyHostToDevice, stream_));
        moe_combine_hc_kernel<<<dim3(groups(H, 256), n), 256, 0, stream_>>>(
            reinterpret_cast<float*>(x_addr), reinterpret_cast<const float*>(inj_cur_),
            reinterpret_cast<const float*>(sgate_), reinterpret_cast<const float*>(sy_),
            reinterpret_cast<const float*>(ey_), reinterpret_cast<const __half*>(cy16_),
            reinterpret_cast<const uint32_t*>(comb_), reinterpret_cast<const float*>(selw_),
            H, c_.hc, TK, gpu_rows, inj_parts_ ? 1u : 0u);
    }

    void forward_chunk(const int* tokens, int n, float* logits, bool spec, bool stream = false,
                       int* winners = nullptr) {
        if (filling_) fills_landed();
        ensure_kv(pos_ + n);
        const int H = c_.hidden, HC = c_.hc_dim();
        float* hx = reinterpret_cast<float*>(hx_);
        for (int t = 0; t < n; t++) toks_[pos_ + t] = tokens[t];
        if (trace_) {
            const uint32_t h[3] = {0, (uint32_t)pos_, (uint32_t)n};
            std::fwrite(h, 4, 3, trace_);
            std::fwrite(tokens, 4, (size_t)n, trace_);
        }
        cpu_.parallel_for(n, [&](int64_t b, int64_t e) {
            for (int64_t t = b; t < e; t++) {
                float* x = hx + (size_t)t * HC;
                gq::dequant_row(w_.embed.type, w_.embed.row(tokens[t]), H, x);
                for (int s = 1; s < c_.hc; s++) std::memcpy(x + (size_t)s * H, x, H * sizeof(float));
                if (ple_hist_) q4_ple_embed(c_, w_, toks_.data(), pos_ + (int)t,
                                            reinterpret_cast<float*>(hemb_) + (size_t)t * H);
            }
        }, 4);

        if (use_pred_) {
            auto tq0 = std::chrono::steady_clock::now();
            if (!pred_ready_) {
                const char* pf = std::getenv("QW_PRED_FILE");
                pred_.init(n_keys(), usage_, pf ? pf : opt_.stats_path.empty() ? "" : opt_.stats_path + ".pred");
                pred_ready_ = true;
            }
            if (pred_job_.valid()) pred_job_.get();
            t_pred_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - tq0).count();
        }
        {
            const size_t nf = std::min<size_t>(MAX_FILLS, pending_.size());
            std::partial_sort(pending_.begin(), pending_.begin() + nf, pending_.end(),
                              [&](int a, int b) { return heat(a) != heat(b) ? heat(a) > heat(b) : a < b; });
            auto tf0 = std::chrono::steady_clock::now();
            size_t staging_used = 0;
            std::vector<FillJob> fjobs;
            fjobs.reserve(nf);
            for (size_t i = 0; i < nf; i++)
                if (where_[pending_[i]].first < 0) plan_fill(pending_[i], staging_used, fjobs);
            if (!fjobs.empty()) {
                // The repack into pinned staging (RAM-bound, like the CPU experts) runs on its own threads
                // during the pass, whose trunk thread mostly waits for the GPU; moe() then starts one async DMA
                // copy per expert on copy_stream_. Until those have landed the CPU computes these experts.
                fill_jobs_ = std::move(fjobs);
                fill_repacked_.store(false, std::memory_order_relaxed);
                fill_job_ = std::async(std::launch::async, [this] {
                    const auto& jobs = fill_jobs_;
                    std::thread half([&] {
                        for (size_t j = 1; j < jobs.size(); j += 2) write_expert(jobs[j].key, staging_ + jobs[j].staging_off);
                    });
                    for (size_t j = 0; j < jobs.size(); j += 2) write_expert(jobs[j].key, staging_ + jobs[j].staging_off);
                    half.join();
                    fill_repacked_.store(true, std::memory_order_release);
                });
                filling_ = true;
            }
            t_fill_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - tf0).count();
            pending_.clear();
        }
        if (use_pred_ && !pass_used_.empty()) {
            pred_job_ = std::async(std::launch::async, [this, used = std::move(pass_used_)] { pred_.step(used); });
            pass_used_.clear();
        }
        if (stream) {  // the copy stream is the expert stream's for this pass
            if (filling_) fills_landed();
            stream_begin();
        }
        tick_++;
        if (ema_ > 0) {
            const float k = 1.f - 1.f / ema_;
            for (float& h : heat_) h *= k;
        }
        if (xscratch_ && !stream) {  // the slots this pass may refill: the coldest of each class
            victims_.resize(slots_.size());
            vnext_.assign(slots_.size(), 0);
            const size_t want = (size_t)direct_limit(n) * (L_.size() + 1);
            for (size_t k = 0; k < slots_.size(); k++) {
                std::vector<int>& v = victims_[k];
                v.resize(slots_[k].size());
                std::iota(v.begin(), v.end(), 0);
                const size_t nv = std::min(want, v.size());
                auto cold = [&](int i) { return slots_[k][i].key < 0 ? -1.f : heat(slots_[k][i].key); };
                std::partial_sort(v.begin(), v.begin() + nv, v.end(), [&](int a, int b) { return cold(a) < cold(b); });
                v.resize(nv);
            }
        } else {
            victims_.clear();
        }

        CUDA_CHECK(cudaMemcpyAsync(reinterpret_cast<void*>(x_), hx_, (size_t)n * HC * 4, cudaMemcpyHostToDevice, stream_));
        if (ple_hist_)
            CUDA_CHECK(cudaMemcpyAsync(reinterpret_cast<void*>(emb_), hemb_, (size_t)n * H * 4, cudaMemcpyHostToDevice, stream_));

        std::vector<QsaUpdate> deferred;
        const bool snap = spec && n > 1;
        const int maxlen = pos_ + n;
        int attn_splits = n <= NT ? (maxlen + 255) / 256 : (maxlen + 1023) / 1024;
        attn_splits = std::max(1, std::min(attn_splits, std::min(64, ATT_PART_MAX / n)));
        if (use_graph_ && n <= NT) {
            h_attn_params_->pos = (uint32_t)pos_;
            h_attn_params_->chunk = (uint32_t)((maxlen + attn_splits - 1) / attn_splits);
            h_attn_params_->n_split = (uint32_t)attn_splits;
            CUDA_CHECK(cudaMemcpyAsync(reinterpret_cast<void*>(d_attn_params_), h_attn_params_, sizeof(AttnDynParams),
                                       cudaMemcpyHostToDevice, stream_));
        }
        for (int l = 0; l < c_.n_layers; l++) {
            const CLayer& g = L_[l];
            const bool can_graph = use_graph_ && n <= NT && (!w_.layers[l].full_attn || !qsa_.needs_select(l, pos_, n));
            if (can_graph) {
                if (w_.layers[l].full_attn && qsa_slot_[l] >= 0)
                    deferred.push_back({l});
                const uint64_t gkey = w_.layers[l].full_attn
                                          ? ((1ull << 56) | ((uint64_t)l << 24) | ((uint64_t)n << 16) | (uint64_t)attn_splits)
                                          : ((0ull << 56) | ((uint64_t)l << 16) | ((uint64_t)n << 1) | (snap ? 1ull : 0ull));
                run_graph(pre_moe_graphs_, gkey, [&] {
                    if (w_.layers[l].ple) ple(l, n);
                    hc_mix(g.hc_attn, x_, n);
                    if (w_.layers[l].full_attn)
                        attention(l, n, pos_, deferred, reinterpret_cast<const AttnDynParams*>(d_attn_params_), attn_splits);
                    else
                        deltanet(l, n, snap);
                    hc_mix(g.hc_ffn, x_, n, true);
                    moe_route_and_copy(l, n);
                });
                moe(l, n, x_, true);
            } else {
                if (w_.layers[l].ple) ple(l, n);
                hc_mix(g.hc_attn, x_, n);
                if (w_.layers[l].full_attn) attention(l, n, pos_, deferred);
                else deltanet(l, n, snap);
                hc_mix(g.hc_ffn, x_, n, true);
                moe(l, n, x_, false);
            }
        }

        const int n_out = spec ? n : 1;
        if (sync_head_) CUDA_CHECK(cudaStreamSynchronize(stream_));
        auto tt0 = std::chrono::steady_clock::now();
        if (logits || winners) {
            hc_mix(hc_head_, x_ + (uint64_t)(n - n_out) * HC * 4, n_out);
            mat(output_, xn_, logits_, n_out, H);
            if (winners)
                select_tokens(n_out, c_.vocab);
            else
                CUDA_CHECK(cudaMemcpyAsync(hlog_, reinterpret_cast<void*>(logits_), (size_t)c_.vocab * 4 * n_out,
                                           cudaMemcpyDeviceToHost, stream_));
        }
        for (int i = 0; i < 20000 && cudaStreamQuery(stream_) == cudaErrorNotReady; i++) {}
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        t_tail_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - tt0).count();
        if (stream) stream_end();
        if (winners)
            for (int i = 0; i < n_out; i++)
                winners[i] = reinterpret_cast<TokenWinner*>(hlog_)[i].id;
        if (logits) std::memcpy(logits, hlog_, (size_t)c_.vocab * 4 * n_out);
        finish_index_updates(deferred, n, pos_);
        pos_ += n;
    }

    // x_off: the rows are a part of a longer trunk pass, starting at its row x_off.
    void mtp_run(const int* toks, int n, int p0, float* logits, bool from_trunk, bool commit, int x_off = 0,
                 int width = 0) {
        if (filling_) fills_landed();
        ensure_kv(std::min(max_ctx_, p0 + n + 1));
        const int H = c_.hidden, HC = c_.hc_dim(), l = c_.n_layers;
        const CLayer& g = L_[l];
        float* he = reinterpret_cast<float*>(hme_);
        cpu_.parallel_for(n, [&](int64_t b, int64_t e) {
            for (int64_t t = b; t < e; t++) gq::dequant_row(w_.embed.type, w_.embed.row(toks[t]), H, he + (size_t)t * H);
        }, 16);

        CUDA_CHECK(cudaMemcpyAsync(reinterpret_cast<void*>(memb_), hme_, (size_t)n * H * 4, cudaMemcpyHostToDevice, stream_));
        if (from_trunk && x_off > 0) {
            CUDA_CHECK(cudaMemcpyAsync(reinterpret_cast<void*>(mh_), reinterpret_cast<uint8_t*>(x_) + (size_t)(x_off - 1) * HC * 4,
                                       (size_t)n * HC * 4, cudaMemcpyDeviceToDevice, stream_));
        } else if (from_trunk) {
            CUDA_CHECK(cudaMemcpyAsync(reinterpret_cast<void*>(mh_), hlast_, (size_t)HC * 4, cudaMemcpyDeviceToDevice, stream_));
            if (n > 1)
                CUDA_CHECK(cudaMemcpyAsync(reinterpret_cast<uint8_t*>(mh_) + (size_t)HC * 4, reinterpret_cast<void*>(x_),
                                           (size_t)(n - 1) * HC * 4, cudaMemcpyDeviceToDevice, stream_));
        } else {
            CUDA_CHECK(cudaMemcpyAsync(reinterpret_cast<void*>(mh_), reinterpret_cast<void*>(mx_), (size_t)HC * 4,
                                       cudaMemcpyDeviceToDevice, stream_));
        }
        if (commit)
            CUDA_CHECK(cudaMemcpyAsync(hlast_, reinterpret_cast<uint8_t*>(x_) + (size_t)(x_off + n - 1) * HC * 4, (size_t)HC * 4,
                                       cudaMemcpyDeviceToDevice, stream_));

        std::vector<QsaUpdate> deferred;
        const bool can_graph = !commit && use_graph_ && n <= NT && !qsa_.needs_select(l, p0, n);
        if (can_graph) {
            const int maxlen = p0 + n;
            int attn_splits = std::max(1, std::min((maxlen + 255) / 256, std::min(64, ATT_PART_MAX / n)));
            h_attn_params_->pos = (uint32_t)p0;
            h_attn_params_->chunk = (uint32_t)((maxlen + attn_splits - 1) / attn_splits);
            h_attn_params_->n_split = (uint32_t)attn_splits;
            CUDA_CHECK(cudaMemcpyAsync(reinterpret_cast<void*>(d_attn_params_), h_attn_params_, sizeof(AttnDynParams),
                                       cudaMemcpyHostToDevice, stream_));
            if (qsa_slot_[l] >= 0)
                deferred.push_back({l});
            const uint64_t gkey = (1ull << 56) | ((uint64_t)l << 24) | ((uint64_t)n << 16) | (uint64_t)attn_splits;
            run_graph(pre_moe_graphs_, gkey, [&] {
                add_rmsnorm_kernel<<<n, 256, 0, stream_>>>(
                    reinterpret_cast<float*>(memb_), nullptr, reinterpret_cast<const float*>(mtp_enorm_),
                    reinterpret_cast<float*>(men_), H, c_.rms_eps);
                q4_hc_norm_kernel<<<dim3(n, c_.hc), 256, 0, stream_>>>(
                    reinterpret_cast<const float*>(mh_), reinterpret_cast<const float*>(mtp_hnorm_),
                    reinterpret_cast<float*>(xnorm_), H, c_.hc, c_.rms_eps);
                q4_hc_cat_kernel<<<dim3(groups(2 * H, 256), n * c_.hc), 256, 0, stream_>>>(
                    reinterpret_cast<const float*>(men_), reinterpret_cast<const float*>(xnorm_),
                    reinterpret_cast<float*>(mcat_), H, c_.hc);
                qx_valid_ = false;
                mat(mtp_eh_, mcat_, mx_, n * c_.hc, 2 * H);
                hc_mix(g.hc_attn, mx_, n);
                attention(l, n, p0, deferred, reinterpret_cast<const AttnDynParams*>(d_attn_params_), attn_splits);
                hc_mix(g.hc_ffn, mx_, n, true);
                moe_route_and_copy(l, n);
            });
            moe(l, n, mx_, true);
        } else {
            add_rmsnorm_kernel<<<n, 256, 0, stream_>>>(
                reinterpret_cast<float*>(memb_), nullptr, reinterpret_cast<const float*>(mtp_enorm_),
                reinterpret_cast<float*>(men_), H, c_.rms_eps);
            q4_hc_norm_kernel<<<dim3(n, c_.hc), 256, 0, stream_>>>(
                reinterpret_cast<const float*>(mh_), reinterpret_cast<const float*>(mtp_hnorm_),
                reinterpret_cast<float*>(xnorm_), H, c_.hc, c_.rms_eps);
            q4_hc_cat_kernel<<<dim3(groups(2 * H, 256), n * c_.hc), 256, 0, stream_>>>(
                reinterpret_cast<const float*>(men_), reinterpret_cast<const float*>(xnorm_),
                reinterpret_cast<float*>(mcat_), H, c_.hc);
            qx_valid_ = false;
            mat(mtp_eh_, mcat_, mx_, n * c_.hc, 2 * H);
            hc_mix(g.hc_attn, mx_, n);
            attention(l, n, p0, deferred, nullptr, 0, commit);
            if (!commit) {
                hc_mix(g.hc_ffn, mx_, n, true);
                moe(l, n, mx_, false);
            }
        }

        if (sync_head_) CUDA_CHECK(cudaStreamSynchronize(stream_));
        auto tt0 = std::chrono::steady_clock::now();
        if (logits) {
            hc_mix(mtp_head_, mx_ + (uint64_t)(n - 1) * HC * 4, 1);
            CM head = output_;
            head.rows = width;
            mat(head, xn_, logits_, 1, H);
            if (gpu_select_)
                select_tokens(1, width);
            else
                CUDA_CHECK(cudaMemcpyAsync(hlog_, reinterpret_cast<void*>(logits_), (size_t)width * 4,
                                           cudaMemcpyDeviceToHost, stream_));
        }
        for (int i = 0; i < 20000 && cudaStreamQuery(stream_) == cudaErrorNotReady; i++) {}
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        t_mtail_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - tt0).count();
        if (logits && !gpu_select_)
            std::memcpy(logits, hlog_, (size_t)width * 4);
        finish_index_updates(deferred, n, p0);
    }

    const Q4Config& c_;
    const Q4Weights& w_;
    int max_ctx_;
    size_t sys_free0_ = 0, kv_bytes_ = 0;
    int kv_cap_ = 0, n_kv_slots_ = 0;
    VulkanOptions opt_;
    int pos_ = 0, saved_pos_ = 0;

    cublasHandle_t blas_ = nullptr;
    bool shared_arena_ = false, arena_ready_ = false, gpu_select_ = false, prompt_fast_ = false, sparse_ = false;
    bool project_qsa_ = false;
    uint64_t sparse_batches_ = 0;
    bool tune_prompt_cache_ = false, prefer_window_reuse_ = false;
    bool paired_experts_ = enabled("QW_PAIRED_EXPERTS", false);
    int draft_vocab_ = 0, mtp_steps_ = 0;
    uint64_t partial_winners_ = 0, winners_ = 0;
    cudaStream_t stream_ = nullptr, copy_stream_ = nullptr;
    cudaEvent_t route_done_ = nullptr, fill_done_ = nullptr;
    CudaArena arena_;
    std::vector<void*> dev_bufs_, host_bufs_;
    std::unordered_map<void*, size_t> dev_sizes_;
    size_t dev_alloc_bytes_ = 0;

    ThreadPool cpu_;
    QsaIndexer qsa_;

    std::vector<CLayer> L_;
    CM output_;
    CHc hc_head_;

    int draft_ = 0, spec_pos0_ = 0;
    std::vector<int> spec_toks_;
    std::vector<float> mlogits_;
    CM mtp_eh_;
    CHc mtp_head_;
    uint64_t mtp_enorm_ = 0, mtp_hnorm_ = 0, mx_ = 0, mh_ = 0, mcat_ = 0, men_ = 0, memb_ = 0;
    uint8_t* hme_ = nullptr;
    uint8_t* hlast_ = nullptr;
    uint8_t* hlast_saved_ = nullptr;
    size_t hlast_sz_ = 0;
    uint8_t* conv_snap_ = nullptr;
    uint8_t* rec_snap_ = nullptr;
    uint64_t rope_ = 0;
    std::vector<int> slot_, qsa_slot_, toks_;
    int ple_hist_ = 0, mask_words_ = 1;

    // activations
    uint64_t x_ = 0, xnorm_ = 0, gate_ = 0, lo_ = 0, inj_ = 0, xn_ = 0, mix_ = 0;
    // the injection logits live in inj_ and inj2_ in turn (see qwen4_vk.cpp); QW_HC_FUSE=0 keeps the separate steps
    uint64_t inj2_ = 0, inj_cur_ = 0;
    bool inj_parts_ = false;
    bool hc_fuse_ = !(std::getenv("QW_HC_FUSE") && std::atoi(std::getenv("QW_HC_FUSE")) == 0);
    uint64_t qkv_ = 0, z_ = 0, a_ = 0, b_ = 0, core_ = 0;
    uint64_t qg_ = 0, kb_ = 0, vb_ = 0, qo_ = 0, att_ = 0, part_ = 0;
    uint64_t sact_ = 0, sy_ = 0, sgate_ = 0, act_ = 0, ey_ = 0, cy16_ = 0;
    uint64_t rlogits_ = 0, selw_ = 0, comb_ = 0, sel_ = 0, logits_ = 0, dmask_ = 0, dtab_ = 0, xq_ = 0, xs_ = 0;
    uint64_t d_attn_params_ = 0;
    AttnDynParams* h_attn_params_ = nullptr;
    uint64_t emb_ = 0, pkey_ = 0, pval_ = 0, pgated_ = 0, ppad_ = 0;
    std::vector<uint8_t> fresh_;        // per key: filled in this pass, upload not known to be finished
    std::vector<FillJob> fill_jobs_;    // this pass's cache fills, until they have landed
    bool filling_ = false;              // cache fills are being repacked or uploaded
    std::future<void> fill_job_;        // the repack; valid until the upload has been started
    std::atomic<bool> fill_repacked_{false};
    bool use_dp4a_ = false, use_graph_ = true, qx_valid_ = false;
    uint64_t qx_x_ = 0;
    int qx_n_ = 0, qx_cols_ = 0, qx_stride_ = 0;
    std::unordered_map<uint64_t, cudaGraphExec_t> pre_moe_graphs_, shared_graphs_;

    uint8_t *kcache_ = nullptr, *vcache_ = nullptr;
    uint8_t *conv_state_ = nullptr, *rec_state_ = nullptr, *ple_state_ = nullptr;
    uint8_t *conv_saved_ = nullptr, *rec_saved_ = nullptr, *ple_saved_ = nullptr;
    size_t conv_state_sz_ = 0, rec_state_sz_ = 0, ple_state_sz_ = 0;

    uint8_t *hx_ = nullptr, *hemb_ = nullptr, *hsel_ = nullptr, *hlog_ = nullptr;
    uint8_t *hqsa_ = nullptr, *hmask_ = nullptr, *hxn_ = nullptr, *htab_ = nullptr, *hcy_ = nullptr, *staging_ = nullptr;
    size_t htab_toks_ = 0, htab_comb_ = 0;

    // experts
    struct Slot { uint8_t* buf = nullptr; size_t off = 0; int key = -1; uint64_t tick = 0; };
    std::vector<std::vector<Slot>> slots_;
    std::vector<size_t> cls_size_;
    std::vector<std::pair<int, int>> where_;
    std::vector<int> pending_;
    std::vector<std::vector<int>> per_;
    std::vector<int> cpu_experts_;
    std::vector<float> cg_, cu_, cx_, cy_f32_;
    std::vector<gq::GMat> cmats_;
    std::vector<uint64_t> usage_;
    std::vector<uint32_t> recent_;
    std::vector<float> heat_;
    float ema_ = 0, ema_margin_ = 2.5f;
    ExpertPredictor pred_;
    bool use_pred_ = false, pred_ready_ = false;
    float pred_margin_ = 1.f;
    double t_pred_ = 0;
    std::future<void> pred_job_;
    std::vector<std::pair<int, uint32_t>> pass_used_;
    float heat(int key) const { return use_pred_ ? pred_.score(key) : ema_ > 0 ? heat_[key] : (float)recent_[key]; }
    float fill_margin() const { return use_pred_ ? pred_margin_ : ema_ > 0 ? ema_margin_ : (float)FILL_MARGIN; }
    FILE* trace_ = nullptr;
    double t_gpu_ = 0, t_cpu_ = 0, t_fill_ = 0;
    double t_tail_ = 0, t_mtail_ = 0;  // end of a trunk / draft pass: output head and the final wait
    // Long prompts (stream_prepare .. stream_give_back), as in qwen4_vk.cpp
    int stream_min_ = STREAM_MIN, stream_chunk_ = NMAX, stream_threads_ = 12;
    uint8_t* acts_ = nullptr;                    // the activations, sized for acts_cap_ tokens
    size_t acts_size_ = 0;
    int acts_cap_ = 0;
    uint8_t* sreg_[2] = {nullptr, nullptr};    // VRAM regions, layer l uses sreg_[l & 1]
    uint8_t* sstage_[2] = {nullptr, nullptr};    // their pinned staging buffers
    bool borrowing_ = false, stream_on_ = false;
    std::vector<std::pair<int, size_t>> borrowed_;
    std::vector<std::vector<int>> stream_list_;
    std::vector<int> stream_idx_;
    std::thread stream_thread_;
    std::atomic<size_t> stream_next_{0};
    std::mutex stream_mu_;
    std::condition_variable stream_cv_;
    int stream_synced_ = -1, stream_landed_ = -1;
    uint64_t streamed_ = 0, stream_bytes_ = 0;
    double t_swait_ = 0, t_sback_ = 0;
    bool sync_head_ = false;           // QW_PROFILE=2: wait before the output head, so the tails time only it
    uint64_t tick_ = 0, hits_ = 0, misses_ = 0, fills_ = 0;
    // The expert arena and the copies of missed experts inside a layer: see qwen4_vk.cpp (build_arena, moe).
    std::vector<uint8_t*> xarena_;            // per layer: all its experts in slot layout, pinned host memory
    uint8_t* xscratch_ = nullptr;
    int xdirect_max_ = 16;
    int direct_limit(int rows) const {
        if (!direct_limit_set_ && tune_prompt_cache_ && rows >= 128 && rows < STREAM_MIN)
            return std::clamp(rows / 4, xdirect_max_, 128);
        return xdirect_max_;
    }
    bool direct_limit_set_ = false;
    float xdirect_frac_ = 0.4f;
    bool xdirect_tune_ = true;
    double xfrac_sum_ = 0;
    uint64_t xfrac_n_ = 0;
    cudaEvent_t chain_done_ = nullptr;        // after the layer's expert kernels
    std::vector<std::vector<int>> victims_;   // per class: the coldest slots at the start of the pass, coldest first
    std::vector<size_t> vnext_;
    std::vector<uint64_t> xbase_;             // per expert of the layer: address in the scratch region, or 0
    std::vector<int> xmiss_;
    struct XCopy { uint8_t* dst; int e; };
    std::vector<XCopy> xcopies_;
    uint64_t direct_ = 0, xcopied_ = 0;
    // QW_TAIL_SKIP=N, off by default: missed experts routed only at rank N or lower are left out (see qwen4_vk.cpp)
    int tail_skip_ = std::getenv("QW_TAIL_SKIP") ? std::atoi(std::getenv("QW_TAIL_SKIP")) : 0;
    std::vector<uint8_t> xskip_;
    std::vector<int> xskip_idx_;
    uint64_t skipped_ = 0, cpu_exp_n_ = 0;    // lookups left out; experts (not lookups) computed on the CPU
};

}  // namespace

std::unique_ptr<Backend> make_qwen4_cuda_backend(const Q4Config& cfg, const Q4Weights& w, int max_ctx,
                                                 const VulkanOptions& opt) {
    return std::make_unique<Qwen4Cuda>(cfg, w, max_ctx, opt);
}
