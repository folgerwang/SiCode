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
    for n, chunk, tail in [(2189, 4096, 0), (4099, 2048, 3)]:
        ids = ",".join(str(rng.randrange(512)) for _ in range(n))
        logits = []
        for sparse, pages in (("0", 0), ("1", 0), ("1", 8192), ("1", 128)):
            env = dict(os.environ, QW_SPARSE_PROMPT=sparse, QW_STREAM_CHUNK=str(chunk),
                       QW_STREAM_MIN="1024", QW_TAIL_SKIP="0", QW_GPU_PROFILE="1",
                       QW_KV_PAGED=str(int(pages > 0)), QW_KV_PAGES=str(pages), QW_KV_START="63")
            run = subprocess.run([exe, "--model", model, "--backend", "vulkan", "--no-stats",
                                  "--eval", ids, "--eval-split", str(tail), "--ctx", str(n), "--draft", "0"],
                                 env=env, capture_output=True, text=True)
            if run.returncode:
                raise RuntimeError(f"Vulkan exited with {run.returncode}\n{run.stderr}")
            if sparse == "1" and "attention_coop_selected " not in run.stderr and "attention_coop_selected_paged " not in run.stderr:
                if "tensor cores (coop matrix f16): no" in run.stderr:
                    sys.exit("GPU cooperative matrices unavailable; sparse path untested")
                raise AssertionError("sparse attention did not run")
            assert ("staged sparse prompt KV:" in run.stderr) == (pages == 128)
            rows = [line.split() for line in run.stdout.splitlines() if line and line[0].isdigit()]
            assert len(rows) == 10
            logits.append([(int(t), float(v)) for t, v in rows])
        reference, contiguous, resident, spilled = logits
        difference = max(abs(dict(reference)[token] - score) for token, score in contiguous[:5])
        assert contiguous[0][0] == reference[0][0] and difference < 0.01
        for actual in (resident, spilled):
            paged_delta = max(abs(dict(contiguous)[token] - score) for token, score in actual[:5])
            assert actual[0][0] == contiguous[0][0] and paged_delta < 0.001
        print(f"{n} tokens, {tail} decode steps: resident and spilled KV match contiguous KV; top token {contiguous[0][0]}")
