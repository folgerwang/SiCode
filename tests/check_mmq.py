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


def check_demand_copies(model):
    # One token selects every expert once in this fixture. The next pass must fetch
    # all of them after routing if the prefetcher requires two prior selections.
    outputs = []
    for arena in ("0", "1"):
        env = dict(os.environ, QW_ARENA=arena, QW_STREAM_MIN="1", QW_STREAM_CHUNK="1", QW_TAIL_SKIP="0")
        dump = model.parent / ("demand-" + arena)
        args = [exe, "--model", model, "--backend", "vulkan", "--expert-cache", "0", "--draft", "0",
                "--no-stats", "--eval", "5,17,8,102,19", "--eval-split", "2", "--eval-logits", dump]
        result = subprocess.run(args, env=env, capture_output=True, text=True, check=True)
        if "copy engine: no" in result.stderr:
            return
        if arena == "1" and "NVIDIA GeForce RTX 5090" in result.stderr:
            assert "streamed expert bytes copied after routing:" in result.stderr, result.stderr
        outputs.append(dump.read_bytes())
    assert len(outputs[0]) == 2 * 512 * 4 and outputs[0] == outputs[1]
    print("Demand-copied and fully prefetched experts produce identical logits")


with tempfile.TemporaryDirectory(dir=root / "build") as directory:
    model = Path(directory) / "mmq.gguf"
    subprocess.run([sys.executable, root / "tests/make_tiny_gguf.py", model, "--mmq"], check=True)
    rng = random.Random(93)
    ids = ",".join(str(rng.randrange(512)) for _ in range(779))
    for name in sys.argv[1:] or ["vulkan", "cuda"]:
        if name not in ("vulkan", "cuda"):
            raise SystemExit("usage: check_mmq.py [vulkan] [cuda]")
        compare(name, model, ids)
        if name == "vulkan":
            check_demand_copies(model)
