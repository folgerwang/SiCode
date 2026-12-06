// Long-prompt CUDA kernels. The host borrows the MoE intermediates while the experts are idle.
__global__ void pack_prompt_half(const float* x, const int8_t* quant, const float* scales, half* out, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        out[i] = __float2half_rn(quant ? float(quant[i]) * scales[i / 32] : x[i]);
}

// One row per query head or complete compressed key block. CPU decode uses the same RMS and RoPE convention.
__global__ void prepare_index(float* q, const float* raw, float* pooled, const float* qnorm, const float* knorm,
                              const float* rope, int pos, int n, int cr, int rd, float eps) {
    int t = blockIdx.x, h = blockIdx.y, i = threadIdx.x;
    bool key = h == 4;
    int p = key ? pos + t * cr : pos + t;
    if (key && (t + 1) * cr > n)
        return;
    float* dst = key ? pooled + (p / cr) * 128 : q + (t * 4 + h) * 128;
    float x = 0;
    if (key) {
        for (int j = 0; j < cr; ++j)
            x += raw[(t * cr + j) * 128 + i] / cr;
    } else
        x = dst[i];
    __shared__ float sums[4], normed[128];
    float sum = warp_sum(x * x);
    if (!(i & 31))
        sums[i / 32] = sum;
    __syncthreads();
    x *= rsqrtf((sums[0] + sums[1] + sums[2] + sums[3]) / 128 + eps) * (key ? knorm : qnorm)[i];
    normed[i] = x;
    __syncthreads();
    if (i < rd) {
        int j = i % (rd / 2);
        float c = rope[p * rd + 2 * j], s = rope[p * rd + 2 * j + 1];
        x = i < rd / 2 ? normed[j] * c - normed[j + rd / 2] * s : normed[j + rd / 2] * c + normed[j] * s;
    }
    dst[i] = x;
}

// Stable top-k on the nonnegative sum of the four rectified index-head scores.
__global__ void select_blocks(float* scores, int stride, unsigned* ids, int pos, int cr, int top) {
    int t = blockIdx.x, lane = threadIdx.x, count = (pos + t + 1) / cr;
    if (count <= top)
        return;
    float* row = scores + size_t(t) * 4 * stride;
    for (int b = lane; b < count; b += 256)
        row[b] = fmaxf(row[b], 0.f) + fmaxf(row[stride + b], 0.f) + fmaxf(row[2 * stride + b], 0.f) +
                 fmaxf(row[3 * stride + b], 0.f);
    __shared__ unsigned hist[256], above[256], equal[256], threshold, left;
    if (!lane) {
        threshold = 0;
        left = top;
    }
    __syncthreads();
    unsigned prefix = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[lane] = 0;
        __syncthreads();
        for (int b = lane; b < count; b += 256) {
            unsigned v = __float_as_uint(row[b]);
            if ((v & prefix) == threshold)
                atomicAdd(hist + ((v >> shift) & 255), 1u);
        }
        __syncthreads();
        if (!lane)
            for (int k = 255; k >= 0; --k) {
                if (left <= hist[k]) {
                    threshold |= unsigned(k) << shift;
                    break;
                }
                left -= hist[k];
            }
        prefix |= 255u << shift;
        __syncthreads();
    }
    int width = (count + 255) / 256, first = lane * width, end = min(count, first + width);
    unsigned a = 0, e = 0;
    for (int b = first; b < end; b++) {
        unsigned v = __float_as_uint(row[b]);
        a += v > threshold;
        e += v == threshold;
    }
    above[lane] = a;
    equal[lane] = e;
    __syncthreads();
    if (!lane) {
        a = e = 0;
        for (int l = 0; l < 256; l++) {
            unsigned x = above[l], y = equal[l];
            above[l] = a;
            equal[l] = e;
            a += x;
            e += y;
        }
    }
    __syncthreads();
    e = equal[lane];
    unsigned dst = t * top + above[lane] + min(e, left);
    for (int b = first; b < end; b++) {
        unsigned v = __float_as_uint(row[b]);
        if (v > threshold || (v == threshold && e++ < left))
            ids[dst++] = b;
    }
}

// A tile holds 16 consecutive queries for dense attention or the query heads sharing one KV head and block list.
// Each warp accumulates 64 output channels, rescaling the running softmax when its maximum changes.
template <bool Selected, bool Masked = false>
__global__ void prompt_attention(const float* query, const half* keys, const half* values, const float* gate,
                                 float* output, const unsigned* ids, int n, int pos, int heads, int kvheads, int cr,
                                 int top) {
    namespace wm = nvcuda::wmma;
    using Acc = wm::fragment<wm::accumulator, 16, 16, 16, float>;
    using A = wm::fragment<wm::matrix_a, 16, 16, 16, half, wm::row_major>;
    using KT = wm::fragment<wm::matrix_b, 16, 16, 16, half, wm::col_major>;
    using V = wm::fragment<wm::matrix_b, 16, 16, 16, half, wm::row_major>;
    __shared__ __align__(32) half q[16][256], kv[64][256], prob[16][64];
    __shared__ __align__(32) float tile[16][64], scale[16], denom[16];
    __shared__ int phy[64];
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32, group = heads / kvheads;
    const int t0 = Selected ? blockIdx.x : blockIdx.x * 16, head = blockIdx.y;
    const int kvh = Selected ? head : head / group;
    int len = pos + t0 + 1, blocks = Selected ? len / cr : 0, chosen = min(blocks, top);
    int end = Selected ? chosen * cr + len % cr : pos + min(t0 + 16, n);
    for (int i = tid; i < 16 * 256; i += 128) {
        int r = i / 256, t = Selected ? t0 : min(t0 + r, n - 1), h = Selected ? head * group + min(r, group - 1) : head;
        q[r][i % 256] = __float2half_rn(query[(size_t(t) * heads + h) * 256 + i % 256] * (1.f / 16));
    }
    Acc output_tiles[4];
    float maxv[4], norm[4];
    for (int j = 0; j < 4; j++) {
        wm::fill_fragment(output_tiles[j], 0.f);
        maxv[j] = -1e30f;
        norm[j] = 0;
    }
    __syncthreads();
    for (int k0 = 0; k0 < end; k0 += 64) {
        if (tid < 64) {
            int k = k0 + tid, p = k;
            if (Selected && k < end && blocks > top)
                p = (k / cr < top ? ids[t0 * top + k / cr] : blocks) * cr + k % cr;
            phy[tid] = k < end ? p : 0;
        }
        __syncthreads();
        for (int i = tid; i < 64 * 32; i += 128)
            reinterpret_cast<uint4*>(kv)[i] =
                reinterpret_cast<const uint4*>(keys)[(size_t(phy[i / 32]) * kvheads + kvh) * 32 + i % 32];
        __syncthreads();
        Acc score;
        wm::fill_fragment(score, 0.f);
        for (int k = 0; k < 256; k += 16) {
            A a;
            KT b;
            wm::load_matrix_sync(a, &q[0][k], 256);
            wm::load_matrix_sync(b, &kv[warp * 16][k], 256);
            wm::mma_sync(score, a, b, score);
        }
        wm::store_matrix_sync(&tile[0][warp * 16], score, 64, wm::mem_row_major);
        __syncthreads();
        for (int j = 0; j < 4; j++) {
            int r = warp * 4 + j, limit = Selected ? end : min(end, pos + t0 + r + 1);
            auto visible = [&](int k) {
                if (k >= limit)
                    return false;
                if constexpr (Masked) {
                    int b = k / cr;
                    return b >= limit / cr || (ids[size_t(min(t0 + r, n - 1)) * top + b / 32] & (1u << (b % 32))) != 0;
                }
                return true;
            };
            float a = visible(k0 + lane) ? tile[r][lane] : -1e30f;
            float b = visible(k0 + lane + 32) ? tile[r][lane + 32] : -1e30f;
            float mx = fmaxf(maxv[j], warp_max(fmaxf(a, b))), corr = expf(maxv[j] - mx);
            float p = a > -1e30f ? expf(a - mx) : 0.f, z = b > -1e30f ? expf(b - mx) : 0.f;
            maxv[j] = mx;
            norm[j] = norm[j] * corr + warp_sum(p + z);
            prob[r][lane] = __float2half_rn(p);
            prob[r][lane + 32] = __float2half_rn(z);
            if (!lane) {
                scale[r] = corr;
                denom[r] = norm[j];
            }
        }
        __syncthreads();
        for (int i = tid; i < 256; i += 128)
            tile[i / 16][i % 16] = scale[i / 16];
        for (int i = tid; i < 64 * 32; i += 128)
            reinterpret_cast<uint4*>(kv)[i] =
                reinterpret_cast<const uint4*>(values)[(size_t(phy[i / 32]) * kvheads + kvh) * 32 + i % 32];
        __syncthreads();
        Acc factor;
        wm::load_matrix_sync(factor, &tile[0][0], 64, wm::mem_row_major);
        for (int j = 0; j < 4; j++)
            for (int i = 0; i < factor.num_elements; i++)
                output_tiles[j].x[i] *= factor.x[i];
        for (int k = 0; k < 64 && k0 + k < end; k += 16) {
            A a;
            wm::load_matrix_sync(a, &prob[0][k], 64);
            for (int j = 0; j < 4; j++) {
                V b;
                wm::load_matrix_sync(b, &kv[k][warp * 64 + j * 16], 256);
                wm::mma_sync(output_tiles[j], a, b, output_tiles[j]);
            }
        }
        __syncthreads();
    }
    for (int j = 0; j < 4; j++) {
        wm::store_matrix_sync(&tile[0][warp * 16], output_tiles[j], 64, wm::mem_row_major);
        __syncthreads();
        for (int i = tid; i < 1024; i += 128) {
            int r = i / 64, t = Selected ? t0 : t0 + r, h = Selected ? head * group + r : head;
            if (t >= n || (Selected && r >= group))
                continue;
            int col = (i % 64) / 16 * 64 + j * 16 + i % 16;
            size_t base = (size_t(t) * heads + h) * 256;
            output[base + col] = tile[r][i % 64] / denom[r] * d_sigmoid(gate[base * 2 + 256 + col]);
        }
        __syncthreads();
    }
}

// Convert token-major convolution outputs into head-major normalized Q/K and convolved V for recurrence.
__global__ void prepare_recurrence(const float* raw, const float* weights, const float* history, float* prepared,
                                   float* a, float* b, const float* neg_a, const float* bias, int n, int kh, int vh) {
    int t = blockIdx.x, head = blockIdx.y, i = threadIdx.x, ch = head * 128 + i, channels = (2 * kh + vh) * 128;
    float sum = raw[t * channels + ch] * weights[ch * 4 + 3];
    for (int j = 0; j < 3; j++)
        sum += weights[ch * 4 + j] * (t + j < 3 ? history[(t + j) * channels + ch] : raw[(t + j - 3) * channels + ch]);
    float v = d_silu(sum);
    if (head < 2 * kh) {
        __shared__ float sq[4];
        float w = warp_sum(v * v);
        if (!(i & 31))
            sq[i / 32] = w;
        __syncthreads();
        v *= rsqrtf(sq[0] + sq[1] + sq[2] + sq[3] + 1e-6f);
        if (head < kh)
            v *= rsqrtf(128.f);
    } else if (!i) {
        int h = head - 2 * kh, j = t * vh + h;
        a[j] = expf(neg_a[h] * d_softplus(a[j] + bias[h]));
        b[j] = d_sigmoid(b[j]);
    }
    prepared[(head * n + t) * 128 + i] = v;
}

// Each CTA keeps a 128-by-32 strip of one head's recurrent state in registers across the prompt.
__global__ void prompt_recurrence(const float* prepared, const float* alpha, const float* beta, float* state,
                                  float* output, int n, int kh, int vh) {
    int h = blockIdx.x, i = threadIdx.x, g = i / 32, lane = i % 32, col = blockIdx.y * 32 + lane;
    __shared__ float qs[16][128], ks[16][128], vs[16][32], aa[16], bb[16], proj[4][32], out[4][32];
    float reg[32];
    float* s = state + (h * 128 + g * 32) * 128 + col;
#pragma unroll
    for (int k = 0; k < 32; k++)
        reg[k] = s[k * 128];
    for (int t0 = 0; t0 < n; t0 += 16) {
        int count = min(16, n - t0);
        for (int t = 0; t < count; t++) {
            qs[t][i] = prepared[((h % kh) * n + t0 + t) * 128 + i];
            ks[t][i] = prepared[((kh + h % kh) * n + t0 + t) * 128 + i];
        }
        for (int j = i; j < count * 32; j += 128)
            vs[j / 32][j % 32] = prepared[((2 * kh + h) * n + t0 + j / 32) * 128 + blockIdx.y * 32 + j % 32];
        if (i < count) {
            aa[i] = alpha[(t0 + i) * vh + h];
            bb[i] = beta[(t0 + i) * vh + h];
        }
        __syncthreads();
        for (int t = 0; t < count; t++) {
            float value = 0;
#pragma unroll
            for (int k = 0; k < 32; k++)
                value = fmaf(reg[k], ks[t][g * 32 + k], value);
            proj[g][lane] = value;
            __syncthreads();
            float dec = aa[t],
                  diff = (vs[t][lane] - dec * (proj[0][lane] + proj[1][lane] + proj[2][lane] + proj[3][lane])) * bb[t];
            float dot = 0;
#pragma unroll
            for (int k = 0; k < 32; k++) {
                reg[k] = fmaf(reg[k], dec, ks[t][g * 32 + k] * diff);
                dot = fmaf(reg[k], qs[t][g * 32 + k], dot);
            }
            out[g][lane] = dot;
            __syncthreads();
            if (!g)
                output[((t0 + t) * vh + h) * 128 + col] = out[0][lane] + out[1][lane] + out[2][lane] + out[3][lane];
        }
        __syncthreads();
    }
#pragma unroll
    for (int k = 0; k < 32; k++)
        s[k * 128] = reg[k];
}

// sum is the softmax denominator relative to peak; draft confidence is its reciprocal.
struct TokenWinner {
    float peak, sum;
    int id;
};
__device__ TokenWinner merge_winners(TokenWinner a, TokenWinner b) {
    if (!b.sum)
        return a;
    if (!a.sum)
        return b;
    if (b.peak > a.peak || (b.peak == a.peak && b.id < a.id)) {
        TokenWinner tmp = a;
        a = b;
        b = tmp;
    }
    a.sum += b.sum * expf(b.peak - a.peak);
    return a;
}
template <bool Final>
__global__ void reduce_logits(const float* logits, const TokenWinner* parts, TokenWinner* dst, int width) {
    int row = blockIdx.y, i = threadIdx.x;
    TokenWinner w = {-CUDART_INF_F, 0.f, 0};
    int start = Final ? 0 : blockIdx.x * 1024, end = Final ? width : min(start + 1024, width);
    for (int j = start + i; j < end; j += 256) {
        TokenWinner v = Final ? parts[row * width + j] : TokenWinner{logits[row * width + j], 1.f, j};
        w = merge_winners(w, v);
    }
    __shared__ TokenWinner partial[256];
    partial[i] = w;
    __syncthreads();
    for (int step = 128; step; step >>= 1) {
        if (i < step)
            partial[i] = merge_winners(partial[i], partial[i + step]);
        __syncthreads();
    }
    if (!i)
        dst[row * gridDim.x + blockIdx.x] = partial[0];
}

// One input route per lane. Match the CPU packing order (expert, then input row).
__global__ void plan_expert_rows(const uint32_t* ids, const uint64_t* slots, ExpertEntry* entries, uint32_t* tokens,
                                 int count, int top) {
    __shared__ unsigned expert[128];
    int i = threadIdx.x;
    expert[i] = i < count && slots[ids[i]] ? ids[i] : ~0u;
    __syncthreads();
    unsigned e = expert[i];
    __shared__ unsigned first[128];
    unsigned offset = 0;
    for (int j = 0; j < i; j++)
        offset += expert[j] == e;
    first[i] = e != ~0u && !offset;
    __syncthreads();
    if (e == ~0u)
        return;
    unsigned start = 0, rows = 0, entry = 0;
    for (int j = 0; j < count; j++) {
        start += expert[j] < e;
        rows += expert[j] == e;
        entry += expert[j] < e && first[j];
    }
    // A single token can select an expert only once, so rows is at most NT.
    tokens[start + offset] = i / top;
    if (!offset)
        entries[entry] = {slots[e], start, rows};
}
