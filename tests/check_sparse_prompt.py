"""Check sparse attention and paged KV against contiguous KV, including split-prefill decode."""
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile

root = Path(__file__).resolve().parents[1]
exe = Path(sys.argv[1]) if len(sys.argv) > 1 else root / ("build/Release/qwen.exe" if os.name == "nt" else "build/qwen")
with tempfile.TemporaryDirectory(dir=root / "build") as directory:
    model = Path(directory) / "sparse.gguf"
    subprocess.run([sys.executable, root / "tests/make_tiny_gguf.py", model, "--sparse-prompt"], check=True)
    rng = random.Random(74)
    for n, chunk, tail in [(2189, 4096, 0), (4099, 2048, 3), (257, 128, 5)]:
        ids = ",".join(str(rng.randrange(512)) for _ in range(n))
        logits = {}
        full_logits = {}
        cases = [(16, "0", 0), (16, "1", 0)]
        cases += [(bits, "1", pages) for bits in (16, 8, 4) for pages in (8192, 128)]
        for bits, sparse, pages in cases:
            env = dict(os.environ, QW_SPARSE_PROMPT=sparse, QW_STREAM_CHUNK=str(chunk),
                       QW_STREAM_MIN="1024", QW_TAIL_SKIP="0", QW_GPU_PROFILE="1",
                       QW_KV_BITS=str(bits), QW_KV_PAGED=str(int(pages > 0)), QW_KV_PAGES=str(pages), QW_KV_START="63")
            # Compare the paged default against explicit INT8 with forced spills. Also test the contiguous default.
            if (bits == 8 and pages == 8192) or (pages == 0 and sparse == "0"):
                env.pop("QW_KV_BITS")
            dump = Path(directory) / "tail.logits"
            dump_args = ["--eval-logits", dump] if tail and bits < 16 else []
            run = subprocess.run([exe, "--model", model, "--backend", "vulkan", "--no-stats",
                                  "--eval", ids, "--eval-split", str(tail), "--ctx", str(n), "--draft", "0", *dump_args],
                                 env=env, capture_output=True, text=True)
            if "Validation Error:" in run.stdout + run.stderr:
                raise AssertionError(run.stdout + run.stderr)
            if run.returncode:
                raise RuntimeError(f"Vulkan exited with {run.returncode}\n{run.stderr}")
            if n >= 2048 and sparse == "1" and "attention_coop_selected " not in run.stderr and "attention_coop_selected_paged " not in run.stderr:
                if "tensor cores (coop matrix f16): no" in run.stderr:
                    sys.exit("GPU cooperative matrices unavailable; sparse path untested")
                raise AssertionError(f"sparse attention did not run for {n=}, {bits=}, {pages=}\n{run.stderr}")
            assert ("staged sparse prompt KV:" in run.stderr) == (n >= 2048 and bits == 16 and pages == 128)
            if bits < 16:
                if n >= 2048:
                    assert f"kv_expand_{bits} " in run.stderr
                if tail:
                    assert f"attention_qsa_kv{bits}_paged " in run.stderr
                    full_logits[bits, pages] = dump.read_bytes()
                    assert len(full_logits[bits, pages]) == tail * 512 * 4
            rows = [line.split() for line in run.stdout.splitlines() if line and line[0].isdigit()]
            assert len(rows) == 10
            logits[bits, sparse, pages] = [(int(t), float(v)) for t, v in rows]
        reference, contiguous = logits[16, "0", 0], logits[16, "1", 0]
        difference = max(abs(dict(reference)[token] - score) for token, score in contiguous[:5])
        assert contiguous[0][0] == reference[0][0] and difference < 0.01
        for pages in (8192, 128):
            actual = logits[16, "1", pages]
            paged_delta = max(abs(dict(contiguous)[token] - score) for token, score in actual[:5])
            assert actual[0][0] == contiguous[0][0] and paged_delta < 0.001
        for bits, tolerance in ((8, 0.01), (4, 0.10)):
            resident, spilled = (logits[bits, "1", pages] for pages in (8192, 128))
            if tail:
                assert full_logits[bits, 8192] == full_logits[bits, 128], (n, bits, "full-vocabulary tail logits differ")
            assert resident == spilled, (n, bits, resident, spilled)
            delta = max(abs(dict(contiguous)[token] - value) for token, value in resident[:5])
            assert resident[0][0] == contiguous[0][0] and delta < tolerance, (n, bits, delta)
            print(f"{n} tokens, INT{bits}: resident and spilled logits match; top-five max drift from FP16 {delta:.5f}")
            if n == 257:
                # Force the direct packed reader across prefill and decode, including host pages.
                scalar_env = dict(env, QW_KV_BITS=str(bits), QW_NO_COOP="1", QW_KV_PAGED="1", QW_KV_PAGES="128")
                scalar = subprocess.run([exe, "--model", model, "--backend", "vulkan", "--no-stats", "--eval", ids,
                                         "--eval-split", str(tail), "--ctx", str(n), "--draft", "0"],
                                        env=scalar_env, capture_output=True, text=True, check=True)
                assert "Validation Error:" not in scalar.stdout + scalar.stderr
                assert f"kv_expand_{bits} " not in scalar.stderr and f"attention_qsa_kv{bits}_paged " in scalar.stderr
                rows = [line.split() for line in scalar.stdout.splitlines() if line and line[0].isdigit()]
                assert len(rows) == 10 and int(rows[0][0]) == resident[0][0]
                assert max(abs(dict(resident)[int(t)] - float(v)) for t, v in rows[:5]) < 0.01

        print(f"{n} tokens, {tail} decode steps: resident and spilled KV match contiguous KV; top token {contiguous[0][0]}")
