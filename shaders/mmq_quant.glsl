// Four consecutive lanes contribute one word; every fourth lane writes it.
uint quantWord(float v, out float scale, out float scaledSum) {
    float peak = subgroupMax(abs(v));
    scale = peak / 127.0;
    int q = peak == 0.0 ? 0 : int(roundEven(v * (127.0 / peak)));
    q = clamp(q, -127, 127);
    int sum = subgroupAdd(q);
    uint byteVal = uint(q) & 255u;
    scaledSum = scale * float(sum);
    return byteVal | subgroupShuffleXor(byteVal, 1u) << 8 | subgroupShuffleXor(byteVal, 2u) << 16 |
           subgroupShuffleXor(byteVal, 3u) << 24;
}
