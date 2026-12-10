"""Compare both streamed expert paths, including partial tiles and decode after a split."""
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import tempfile

root = Path(__file__).resolve().parents[1]
exe = root / ("build/Release/qwen.exe" if os.name == "nt" else "build/qwen")


def compare(backend, model, ids):
    for chunk, tail in [(1024, 0), (251, 3)]:
        results = []
        for enabled in ("0", "1"):
            env = dict(os.environ, QW_MMQ=enabled, QW_GPU_PROFILE="1", QW_STREAM_MIN="32",
                       QW_STREAM_CHUNK=str(chunk), QW_TAIL_SKIP="0", QW_SPARSE_PROMPT="0")
            args = [exe, "--model", model, "--backend", backend, "--no-stats", "--eval", ids,
                    "--eval-split", str(tail), "--ctx", "1024", "--draft", "0"]
            run = subprocess.run(args, env=env, capture_output=True, text=True)
            if run.returncode:
                raise RuntimeError(run.stderr)
            if enabled == "1" and "streamed expert MMQ: unavailable" in run.stderr:
                print(f"SKIP {backend}: device or kernel image lacks the required integer matrix support")
                return
            if backend == "cuda":
                match = re.search(r"MMQ expert products (\d+)", run.stderr)
                assert match and (int(match[1]) > 0) == (enabled == "1"), run.stderr
            elif enabled == "1":
                if env.get("QW_MMQ_PACK") == "1":
                    assert "mmq_pack_routes " in run.stderr and "_swiglu_packed " in run.stderr, run.stderr
                for codec in ("q4k_swiglu", "q5k_swiglu", "q8_swiglu", "q6k_swiglu",
                              "q4k ", "q51 ", "q6k ", "q8 "):
                    assert "mmq_expert_" + codec in run.stderr, codec
            else:
                assert "mmq_expert_" not in run.stderr, run.stderr
            rows = [(int(t), float(v)) for t, v in re.findall(r"^(\d+) ([-\d.]+)$", run.stdout, re.M)]
            assert len(rows) == 10
            results.append(rows)
        ref, actual = results
        error = max(abs(v - dict(ref)[token]) for token, v in actual[:5])
        print(f"{backend} chunk {chunk}, decode tail {tail}: top1 {actual[0][0]}, max top-five change {error:.5f}")
        assert ref[0][0] == actual[0][0] and error < .02


with tempfile.TemporaryDirectory(dir=root / "build") as directory:
    model = Path(directory) / "mmq.gguf"
    subprocess.run([sys.executable, root / "tests/make_tiny_gguf.py", model, "--mmq"], check=True)
    rng = random.Random(93)
    ids = ",".join(str(rng.randrange(512)) for _ in range(779))
    for name in sys.argv[1:] or ["vulkan", "cuda"]:
        if name not in ("vulkan", "cuda"):
            raise SystemExit("usage: check_mmq.py [vulkan] [cuda]")
        compare(name, model, ids)
