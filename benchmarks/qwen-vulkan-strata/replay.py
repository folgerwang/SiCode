"""Replay the five single-request benchmarks using local model and engine files."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import threading
import time

HERE = Path(__file__).resolve().parent
CASES = ["extract", "code", "lookup4k", "lookup9k", "review"]
ORDERS = [
    ["extract", "lookup9k", "review", "code", "lookup4k"],
    ["lookup4k", "code", "review", "lookup9k", "extract"],
    ["review", "extract", "lookup4k", "code", "lookup9k"],
]


def prompt_bytes(case, soccer_repo):
    if case != "review":
        return (HERE / "prompts" / f"{case}.txt").read_bytes()
    task = (HERE / "prompts/review-task.txt").read_text(encoding="utf8").rstrip("\n")
    manifest = json.loads((HERE / "prompts/review-sources.json").read_text())
    chunks = [task, "BEGIN SOURCE EXCERPTS (paths relative to repository root)"]
    for path, spec in manifest["working_tree_files"].items():
        lines = (soccer_repo / path).read_text(encoding="utf-8-sig").splitlines()
        for first, last in spec["ranges"]:
            chunks.append(f"--- {path}, lines {first}-{last} ---\n" + "\n".join(lines[first-1:last]))
    return "\n\n".join([*chunks, "END SOURCE EXCERPTS", task]).encode()


def run_strata(command, ids, cap, out, err, env):
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err, env=env) as proc:
        timer = threading.Timer(480, proc.kill)
        timer.start()
        try:
            for line in proc.stdout:
                out.write(line)
                if line.startswith(b"READY"):
                    proc.stdin.write(f"GEN {cap} {','.join(ids)}\n".encode())
                    proc.stdin.flush()
                if line.startswith((b"DONE", b"ERR")):
                    proc.stdin.write(b"QUIT\n")
                    proc.stdin.close()
                    break
            if proc.wait(timeout=60):
                raise RuntimeError(f"Strata exited with {proc.returncode}. See {err.name}")
        finally:
            timer.cancel()


def measure(engine, case, rep, args, shards, ids, cap, env):
    stem = args.output / f"{case}-{engine}-{rep}"
    stats = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.free,utilization.gpu",
                                     "--format=csv,noheader,nounits"], text=True).strip()
    start = time.monotonic()
    with stem.with_suffix(".out").open("wb") as out, stem.with_suffix(".log").open("wb") as err:
        if engine in ("vk12", "cuda"):
            shutil.copyfile(HERE / "profiles/vk-prior.bin", shards[0].parent / "expert_usage.bin")
            backend = "cuda" if engine == "cuda" else "vulkan"
            exe = args.cuda if engine == "cuda" else args.vulkan
            cmd = [exe, "--model", shards[0].parent, "--backend", backend, "--threads", "12",
                   "--mtp", args.vulkan_mtp, "--draft", "3", "--greedy", "--no-think", "--expert-cache",
                   "11264", "-n", str(cap), "-f", args.output / f"{case}.txt"]
            subprocess.run(cmd, stdout=out, stderr=err, timeout=480, check=True,
                           env=dict(env, QW_SUFFIX_DRAFT="1", QW_CLASS_PROFILE="1"))
        else:
            profile = args.output / "strata-active.bin"
            shutil.copyfile(HERE / "profiles/strata-prior.bin", profile)
            cmd = [args.strata, "--serve", "--pack", args.strata_pack, "--native", shards[0],
                   "--ple-gguf", shards[-1], "--expert-profile", profile, "--expert-cache", "2958",
                   "--spec", "4", "--spec-min-p", "0.5", "--kv", "int8", "--kv-resident", "32768",
                   "--mtp", args.strata_mtp, "--max-context", "262144", "--prefill", "auto", "--pool-workers", "15"]
            run_strata(cmd, ids, cap, out, err, env)
    process_s = time.monotonic() - start
    if engine in ("vk12", "cuda"):
        log = stem.with_suffix(".log").read_text(errors="replace")
        m = re.search(r"prefill (\d+) tok ([\d.]+) tok/s \| gen (\d+) tok ([\d.]+) tok/s", log)
        cache = re.search(r"slots = ([\d.]+) GB of VRAM", log)
        if not (m and cache and (engine == "cuda" or "expert arena: 74.6 GB" in log)):
            raise ValueError(f"Unexpected {engine} configuration or timings in {stem}.log")
        n, pp, g, dt = map(float, m.groups())
        prompt_s, generation_s, cache_gib = n / pp, g / dt, float(cache[1])
    else:
        log = stem.with_suffix(".out").read_text()
        m = re.search(r"^DONE (\d+) (\d+) ([\d.]+) ([\d.]+)", log, re.M)
        cache = re.search(r"expert_cache_mib=(\d+)", log)
        if not (m and cache and "REUSED 0" in log and "engine=0.1.50" in log):
            raise ValueError(f"Unexpected Strata configuration or timings in {stem}.out")
        g, n, pm, gm = map(float, m.groups())
        prompt_s, generation_s, cache_gib = pm / 1000, gm / 1000, int(cache[1]) / 1024
    if n != len(ids) or not 0 < g <= cap or abs(cache_gib - 11) > 0.01:
        raise ValueError(f"Unexpected token count or expert cache in {stem}")
    row = dict(case=case, engine=engine, rep=rep, input=int(n), output=int(g), gpu_before=stats,
               cache_gib=cache_gib, prefill_tps=n/prompt_s, decode_tps=g/generation_s,
               prompt_s=prompt_s, generation_s=generation_s, request_s=prompt_s+generation_s, process_s=process_s)
    stem.with_suffix(".json").write_text(json.dumps(row, indent=2))
    print(f"{case} {engine} #{rep}: {row['request_s']:.2f} s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    backend = parser.add_mutually_exclusive_group(required=True)
    backend.add_argument("--cuda", type=Path, help="CUDA-enabled qwen executable")
    backend.add_argument("--vulkan", type=Path, help="Vulkan-enabled qwen executable")
    for arg in ("strata", "weights", "strata-pack", "strata-mtp", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--mtp", "--vulkan-mtp", dest="vulkan_mtp", type=Path, required=True)
    parser.add_argument("--cuda-sparse", action="store_true", help="Use the opt-in GPU sparse selector on CUDA")
    parser.add_argument("--soccer-repo", type=Path, help="SoccerRanking checkout for the review prompt")
    parser.add_argument("--cases", choices=CASES, nargs="+", default=CASES)
    parser.add_argument("--repetitions", choices=(1, 2, 3), type=int, default=3)
    args = parser.parse_args()
    if "review" in args.cases and not args.soccer_repo:
        parser.error("--soccer-repo is required for the review case")
    if args.cuda_sparse and not args.cuda:
        parser.error("--cuda-sparse requires --cuda")
    manifest = json.loads((HERE / "results.json").read_text())["manifest"]
    prompts = {case: prompt_bytes(case, args.soccer_repo) for case in args.cases}
    for case, data in prompts.items():
        if hashlib.sha256(data).hexdigest() != manifest[case]["sha256"]:
            parser.error(f"{case} prompt differs from the recorded benchmark")
    inputs = sorted(args.weights.glob("Qwen3.8-Flash-Next-UD-Q4_K_XL-*-of-00004.gguf"))
    if len(inputs) != 4:
        parser.error("--weights must contain the four UD-Q4_K_XL GGUF shards")
    args.output.mkdir(parents=True, exist_ok=False)
    weights = args.output / "weights"
    weights.mkdir()
    shards = []
    for src in inputs:
        dst = weights / src.name
        os.link(src, dst)
        shards.append(dst)
    ids = {}
    for case, data in prompts.items():
        (args.output / f"{case}.txt").write_bytes(data)
        template = args.output / f"{case}-template.json"
        template.write_text(json.dumps([f"<|im_start|>user\n{data.decode()}<|im_end|>\n<|im_start|>assistant\n",
                                        "<think>\n\n</think>\n\n"]), encoding="utf8")
        ids[case] = subprocess.check_output([args.cuda or args.vulkan, "--model", weights, "--tokenize-file", template]).decode().split()
        if len(ids[case]) != manifest[case]["input_tokens"]:
            parser.error(f"Unexpected tokenization for {case}")
    env = {k:v for k,v in os.environ.items() if not k.startswith(("QW_", "STRATA_"))}
    env.update(QW_DIRECT_FRAC="0.40", QW_TAIL_SKIP="0", STRATA_ROUTE_TAIL_SKIP="0", PYTHONUTF8="1")
    if args.cuda_sparse:
        env["QW_SPARSE_PROMPT"] = "1"
    for rep, order in enumerate(ORDERS[:args.repetitions], 1):
        for case in order:
            if case in prompts:
                backend = "cuda" if args.cuda else "vk12"
                engines = [backend, "strata"] if (CASES.index(case) + rep) % 2 else ["strata", backend]
                for engine in engines:
                    measure(engine, case, rep, args, shards, ids[case], manifest[case]["output_cap"], env)


if __name__ == "__main__":
    main()
