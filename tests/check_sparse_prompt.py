"""Compare GPU block selection and attention against the CPU-indexed path on the same backend."""
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import tempfile

root = Path(__file__).resolve().parents[1]
exe = root / ("build/Release/qwen.exe" if os.name == "nt" else "build/qwen")
backend = sys.argv[1] if len(sys.argv) > 1 else "vulkan"
if backend not in ("cuda", "vulkan"):
    if Path(backend).is_file():
        # The paged-KV suite also accepts a specific build of the Vulkan executable.
        raise SystemExit(subprocess.call([sys.executable, root / "tests/check_paged_kv.py", backend]))
    raise SystemExit("usage: check_sparse_prompt.py [cuda|vulkan|path-to-qwen]")
with tempfile.TemporaryDirectory(dir=root / "build") as directory:
    model = Path(directory) / "sparse.gguf"
    subprocess.run([sys.executable, root / "tests/make_tiny_gguf.py", model, "--sparse-prompt"], check=True)
    rng = random.Random(74)
    for n, chunk, tail in [(2189, 4096, 0), (4099, 2048, 3)]:
        ids = ",".join(str(rng.randrange(512)) for _ in range(n))
        logits = []
        for sparse in ("0", "1"):
            env = dict(os.environ, QW_SPARSE_PROMPT=sparse, QW_STREAM_CHUNK=str(chunk),
                       QW_STREAM_MIN="1024", QW_TAIL_SKIP="0", QW_GPU_PROFILE="1")
            if sparse == "0":
                if backend == "vulkan" and env.get("QW_ATTN_I8") == "1":
                    env["QW_KV_PAGED"] = "0"  # compare the contiguous INT8 kernel against its FP16 reference
                env["QW_ATTN_I8"] = "0"
            elif backend == "vulkan" and env.get("QW_ATTN_I8") == "1":
                env["QW_KV_START"] = "63"
            run = subprocess.run([exe, "--model", model, "--backend", backend, "--no-stats",
                                  "--eval", ids, "--eval-split", str(tail), "--ctx", str(n), "--draft", "0"],
                                 env=env, capture_output=True, text=True)
            if run.returncode:
                raise RuntimeError(f"{backend} exited with {run.returncode}\n{run.stderr}")
            if sparse == "1" and backend == "cuda" and not re.search(r"sparse attention batches [1-9]", run.stderr):
                raise AssertionError("CUDA sparse attention did not run")
            shader = "attention_coop_selected_i8" if int(env.get("QW_ATTN_I8", "0")) else "attention_coop_selected"
            if sparse == "1" and backend == "vulkan" and shader + " " not in run.stderr:
                shared = re.search(r"shared mem (\d+) KB", run.stderr)
                if ("INT8 KV cache: unavailable" in run.stderr or "tensor cores (coop matrix f16): no" in run.stderr or
                        "copy engine: no" in run.stderr or (shared and int(shared[1]) < 48)):
                    print("SKIP: device does not support the streamed sparse attention path")
                    sys.exit(0)
                raise AssertionError("sparse attention did not run")
            rows = [line.split() for line in run.stdout.splitlines() if line and line[0].isdigit()]
            assert len(rows) == 10
            logits.append([(int(t), float(v)) for t, v in rows])
        reference, actual = logits
        difference = max(abs(dict(reference)[token] - score) for token, score in actual[:5])
        print(f"{n} tokens, {tail} decode steps, top token {actual[0][0]}, max top-five difference {difference:.5f}")
        assert actual[0][0] == reference[0][0] and difference < 0.01
