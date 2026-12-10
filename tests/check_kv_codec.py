"""Compare the Vulkan KV writer, expansion and direct attention to NumPy. Pass the kv_codec_test executable."""
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

n, heads, dim, page = 19, 2, 256, 4
host = 1 << 31
table = np.array([2, host, 0, host, 1], dtype=np.uint32)
rng = np.random.default_rng(3204)
k = rng.choice([-1, 1], size=(n, heads, dim)).astype(np.float32)  # RMS exactly one
v = rng.standard_normal(k.shape).astype(np.float32)
v[:, :, :32] = -1.75                         # constant groups
v[:, :, 32:64] = 0                           # all zero
v[:, :, 64] = 30                             # positive outlier
v[:, :, 96] = -35                            # negative outlier
v[:, :, 128:160] *= 0.0001                   # small FP16 scales
v[:, :, 160:192] = np.arange(32) % 16 - 7   # all 4-bit codes, signed range
v[:, :, 192:196] = (0, 255, 12.5, 13.5)     # nearest-even ties in 8-bit groups
v[:, :, 196:224] = 1
kn = rng.uniform(-0.5, 1, dim).astype(np.float32)
rope = np.zeros((n, 32, 2), dtype=np.float32)
rope[::2, :, 0] = 1
rope[1::2, :, 1] = 1
q = rng.standard_normal((4, dim)).astype(np.float32)
mask = np.array([0b0101], np.uint32)
normalized = k * (1 + kn)
left, right = normalized[1::2, :, :32].copy(), normalized[1::2, :, 32:64].copy()
normalized[1::2, :, :32], normalized[1::2, :, 32:64] = -right, left

def reference(values, bits):
    groups = values.reshape(n, heads, 8, 32)
    lo, hi = groups.min(-1), groups.max(-1)
    levels = (1 << bits) - 1
    step = (hi - lo) / levels
    codes = np.rint((groups - lo[..., None]) / np.where(step == 0, 1, step)[..., None]).astype(np.uint32)
    dm = np.stack([step, lo], axis=-1).astype('<f2')
    words = np.empty((n, heads, 8, bits + 1), dtype='<u4')
    words[..., 0] = dm.view('<u4')[..., 0]
    for word in range(bits):
        width = 32 // bits
        packed = codes[..., word * width:(word + 1) * width] << (np.arange(width, dtype=np.uint32) * bits)
        words[..., word + 1] = np.bitwise_or.reduce(packed, axis=-1)
    dm = dm.astype(np.float32)
    reconstructed = dm[..., 1, None] + codes.astype(np.float32) * dm[..., 0, None]
    return words, reconstructed.reshape(values.shape)

def expected_pages(words, bits):
    shape = (page, heads, 8, bits + 1)
    device = np.full((3, *shape), 0xa5a5a5a5, dtype='<u4')
    backing = np.full((5, *shape), 0xa5a5a5a5, dtype='<u4')
    for t in range(n):
        block, offset = divmod(t, page)
        entry = table[block]
        if entry & host:
            backing[block, offset] = words[t]
        else:
            device[entry, offset] = words[t]
    return device, backing

exe = Path(sys.argv[1]).resolve()
with tempfile.TemporaryDirectory() as folder:
    src, dst = (Path(folder) / name for name in ('inputs', 'outputs'))
    with src.open('wb') as f:
        for array in (k, v, kn, rope, table, q, mask):
            array.tofile(f)
    for bits in (8, 4):
        subprocess.run([exe, str(bits), src, dst], check=True)
        kw, keys = reference(normalized, bits)
        vw, values = reference(v, bits)
        dk, hk = expected_pages(kw, bits)
        dv, hv = expected_pages(vw, bits)
        with dst.open('rb') as f:
            for want in (dk, dv, hk, hv, keys.astype('<f2'), values.astype('<f2')):
                actual = np.fromfile(f, dtype=want.dtype, count=want.size).reshape(want.shape)
                np.testing.assert_array_equal(actual, want)
            for use_mask in (False, True):
                partial = np.fromfile(f, dtype='<f4', count=4 * 258).reshape(4, 258)
                keep = [t for t in range(n) if not use_mask or t >= n // page * page or int(mask[0]) & (1 << (t // page))]
                for h in range(4):
                    scores = keys[keep, h // 2].astype(np.float64) @ q[h] / 16
                    probs = np.exp(scores - scores.max())
                    wanted = probs @ values[keep, h // 2] / probs.sum()
                    np.testing.assert_allclose(partial[h, 2:] / partial[h, 1], wanted, atol=2e-5, rtol=2e-5)
            assert f.read() == b''
        print(f'INT{bits}: packed K/V, untouched slots, FP16 expansion, dense and masked attention passed')
