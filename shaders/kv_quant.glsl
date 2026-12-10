// Each 32-feature group starts with (step, minimum) in FP16, followed by packed unsigned codes.
const uint KV_LEVELS = (1u << KV_BITS) - 1u;
const uint KV_WORDS = 1u + KV_BITS;

void kvRead8(uint64_t address, uint row, uint lane, out vec4 a, out vec4 b) {
    uint group = (row * 8u + lane / 4u) * KV_WORDS;
    vec2 dm = unpackHalf2x16(U32(address).v[group]);
    uint index = group + 1u + (lane % 4u) * (KV_BITS / 4u);
    uint low = U32(address).v[index];
#if KV_BITS == 4
    uint high = low >> 16;
#else
    uint high = U32(address).v[index + 1u];
#endif
    uvec4 shifts = uvec4(0, 1, 2, 3) * KV_BITS;
    a = vec4((uvec4(low) >> shifts) & KV_LEVELS) * dm.x + dm.y;
    b = vec4((uvec4(high) >> shifts) & KV_LEVELS) * dm.x + dm.y;
}
