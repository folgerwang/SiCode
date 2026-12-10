// Quantized routed-expert prompt GEMM. Each warp computes 16 weight rows by
// 32 tokens, accumulating each 32-element integer dot at its own block scale.
__global__ void mmq_quantize(const float* x, uint32_t* codes, float2* meta, uint32_t blocks) {
    const uint32_t block = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (block >= blocks)
        return;
    const float v = x[size_t(block) * 32 + lane], peak = warp_max(fabsf(v));
    const float d = peak / 127.f;
    const int q = peak > 0 ? max(-127, min(127, __float2int_rn(v * (127.f / peak)))) : 0;
    const float sum = warp_sum(float(q));
    const uint32_t b = uint32_t(q) & 255u;
    const uint32_t packed =
        b | (__shfl_xor_sync(~0u, b, 1) << 8) | (__shfl_xor_sync(~0u, b, 2) << 16) | (__shfl_xor_sync(~0u, b, 3) << 24);
    if (!(lane & 3))
        codes[size_t(block) * 8 + lane / 4] = packed;
    if (!lane)
        meta[block] = make_float2(d, d * sum);
}

struct MmqWeight {
    uint32_t low, high;
    float2 dm;
};

// One lane loads four adjacent codes from each half of a 32-element block.
template <Codec C>
__device__ __forceinline__ MmqWeight mmq_weight(const uint32_t* w, const float* scales, int row, int blocks, int group,
                                                int quarter) {
    const int k = C == Codec::Q6K ? group / 2 : group, block = row * blocks + k;
    MmqWeight out;
    if constexpr (C == Codec::Q8) {
        out.dm = make_float2(scales[block], 0.f);
        out.low = w[block * 8 + quarter];
        out.high = w[block * 8 + quarter + 4];
    } else if constexpr (C == Codec::Q6K) {
        // Each half-block has a signed scale. Zero the other 16 lanes in this MMA.
        const int half = group % 2, j = k % 8, h = j / 4, part = j % 4, si = 2 * j + half;
        w += (block / 8) * 53;
        const int scale = int(int8_t(w[1 + si / 4] >> (8 * (si % 4))));
        out.dm = make_float2(unpack_h2(w[0]).x * scale, 0.f);
        const int word = quarter + 4 * half;
        const uint32_t lo = w[5 + h * 16 + (part % 2) * 8 + word], hi = w[37 + h * 8 + word];
        const uint32_t u = ((lo >> ((part / 2) * 4)) & 0x0f0f0f0fu) | (((hi >> (part * 2)) & 0x03030303u) << 4);
        const uint32_t codes = ((u | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
        out.low = half ? 0 : codes;
        out.high = half ? codes : 0;
    } else if constexpr (C == Codec::Q51) {
        w += block * 6;
        out.dm = unpack_h2(w[0]);
        const uint32_t lo = w[2 + quarter], highbits = w[1] >> (quarter * 4);
        auto expand = [](uint32_t h) {
            return ((h & 1u) << 4) | ((h & 2u) << 11) | ((h & 4u) << 18) | ((h & 8u) << 25);
        };
        out.low = (lo & 0x0f0f0f0fu) | expand(highbits);
        out.high = ((lo >> 4) & 0x0f0f0f0fu) | expand(highbits >> 16);
    } else {
        constexpr int words = C == Codec::Q5K ? 44 : 36, qs = C == Codec::Q5K ? 12 : 4;
        w += (block / 8) * words;
        const int j = k % 8, shift = (j % 2) * 4;
        float2 dm = unpack_h2(w[0]);
        uint2 sm = scale_min(w[1], w[2], w[3], j);
        out.dm = make_float2(dm.x * sm.x, -dm.y * sm.y);
        const int i = qs + (j / 2) * 8 + quarter;
        out.low = (w[i] >> shift) & 0x0f0f0f0fu;
        out.high = (w[i + 4] >> shift) & 0x0f0f0f0fu;
        if constexpr (C == Codec::Q5K) {
            out.low |= ((w[4 + quarter] >> j) & 0x01010101u) << 4;
            out.high |= ((w[8 + quarter] >> j) & 0x01010101u) << 4;
        }
    }
    return out;
}

__device__ __forceinline__ void mmq_mma(float (&acc)[4], const MmqWeight& a, const MmqWeight& b, uint32_t x0,
                                        uint32_t x1, float2 t0, float2 t1) {
#if __CUDA_ARCH__ >= 800
    int r[4];
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {0,0,0,0};"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
        : "r"(a.low), "r"(b.low), "r"(a.high), "r"(b.high), "r"(x0), "r"(x1));
    acc[0] += r[0] * (a.dm.x * t0.x) + a.dm.y * t0.y;
    acc[1] += r[1] * (a.dm.x * t1.x) + a.dm.y * t1.y;
    acc[2] += r[2] * (b.dm.x * t0.x) + b.dm.y * t0.y;
    acc[3] += r[3] * (b.dm.x * t1.x) + b.dm.y * t1.y;
#endif
}

template <Codec C, bool Gate>
__global__ void mmq_expert(const ExpertEntry* table, const uint32_t* tokens, const uint32_t* x, const float2* meta,
                           float* y, uint32_t woff1, uint32_t soff1, uint32_t woff2, uint32_t soff2, int rows,
                           int blocks) {
    const ExpertEntry e = table[blockIdx.y];
    constexpr int tile_blocks = 4, tile_rows = 64;
    // Separate the two four-byte fragments consumed by each MMA lane.
    struct Tile {
        uint32_t low[tile_blocks][tile_rows][4], high[tile_blocks][tile_rows][4];
        float2 dm[tile_blocks][tile_rows];
    };
    __shared__ Tile weights, inputs;
    __shared__ Tile second;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, q = lane % 4;
    const int row0 = blockIdx.x * tile_rows, rr = (warp / 2) * 16 + lane / 4, row = row0 + rr;
    const int token0 = (warp % 2) * 32;
    float gate[4][4] = {}, up[4][4] = {};
    constexpr int groups_per_block = C == Codec::Q6K ? 2 : 1;
    const int steps = blocks * groups_per_block;
    for (int base = 0; base < steps; base += tile_blocks) {
        for (int item = threadIdx.x; item < tile_blocks * tile_rows * 4; item += blockDim.x) {
            const int r = item / 16, sub = (item / 4) % 4, part = item % 4, k = base + sub;
            if (k >= steps)
                continue;
            uint32_t t = e.start + min(uint32_t(r), e.count - 1);
            if constexpr (Gate)
                t = tokens[t];
            const size_t xb = size_t(t) * blocks + k / groups_per_block;
            inputs.low[sub][r][part] = x[xb * 8 + part];
            inputs.high[sub][r][part] = x[xb * 8 + part + 4];
            if (!part)
                inputs.dm[sub][r] = meta[xb];
            const MmqWeight a = mmq_weight<C>((const uint32_t*)(e.base + woff1), (const float*)(e.base + soff1),
                                              row0 + r, blocks, k, part);
            weights.low[sub][r][part] = a.low;
            weights.high[sub][r][part] = a.high;
            if (!part)
                weights.dm[sub][r] = a.dm;
            if constexpr (Gate) {
                const MmqWeight b = mmq_weight<C>((const uint32_t*)(e.base + woff2), (const float*)(e.base + soff2),
                                                  row0 + r, blocks, k, part);
                second.low[sub][r][part] = b.low;
                second.high[sub][r][part] = b.high;
                if (!part)
                    second.dm[sub][r] = b.dm;
            }
        }
        __syncthreads();
        for (int sub = 0; sub < min(tile_blocks, steps - base); ++sub) {
            MmqWeight a{weights.low[sub][rr][q], weights.high[sub][rr][q], weights.dm[sub][rr]};
            MmqWeight b{weights.low[sub][rr + 8][q], weights.high[sub][rr + 8][q], weights.dm[sub][rr + 8]};
            MmqWeight a2, b2;
            if constexpr (Gate) {
                a2 = {second.low[sub][rr][q], second.high[sub][rr][q], second.dm[sub][rr]};
                b2 = {second.low[sub][rr + 8][q], second.high[sub][rr + 8][q], second.dm[sub][rr + 8]};
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int t = token0 + j * 8;
                if (t >= e.count)
                    break;
                const uint32_t x0 = inputs.low[sub][t + lane / 4][q], x1 = inputs.high[sub][t + lane / 4][q];
                const float2 t0 = inputs.dm[sub][t + 2 * q], t1 = inputs.dm[sub][t + 2 * q + 1];
                mmq_mma(gate[j], a, b, x0, x1, t0, t1);
                if constexpr (Gate)
                    mmq_mma(up[j], a2, b2, x0, x1, t0, t1);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#pragma unroll
        for (int v = 0; v < 4; ++v) {
            const int t = token0 + j * 8 + q * 2 + (v % 2);
            if (t < e.count) {
                float z = gate[j][v];
                if constexpr (Gate)
                    z = d_silu(z) * up[j][v];
                y[size_t(e.start + t) * rows + row + (v / 2) * 8] = z;
            }
        }
    }
}
