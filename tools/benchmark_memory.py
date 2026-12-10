"""Measure one fresh Flash-Next request to a qwen --pipe or Strata --serve process."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import threading
import time

import psutil


def snapshot(process=None):
    memory = psutil.virtual_memory()
    sample = {"total_bytes": memory.total, "available_bytes": memory.available}
    if process is not None:
        try:
            sample["process_rss_bytes"] = process.memory_info().rss
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    return sample


def phase_snapshot(process=None):
    sample = snapshot(process)
    try:
        disks = psutil.disk_io_counters()
        if disks:
            sample["system_disk_read_bytes"] = disks.read_bytes
    except (OSError, RuntimeError, NotImplementedError, psutil.Error):
        pass
    return sample


def gpu_inventory():
    if not shutil.which("nvidia-smi"):
        return None
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,uuid,driver_version,memory.total,memory.free",
             "--format=csv"], capture_output=True, text=True, timeout=10, check=True)
        return result.stdout.strip().splitlines()
    except (OSError, subprocess.SubprocessError):
        return None


def engine_stats(log, protocol, transcript):
    def match(pattern, cast=float):
        found = re.search(pattern, log)
        return cast(found[1]) if found else None

    if protocol == "strata":
        info_line = re.search(r"^INFO (.*)$", transcript, re.M)
        info = dict(re.findall(r"(\w+)=(\S+)", info_line[1])) if info_line else {}
        largest_chunk = re.search(r"^DONE .*\bchunk=(\d+)", transcript, re.M)
        reused = re.search(r"^REUSED (\d+)", transcript, re.M)
        ple = match(r"--ple-io (\w+) chosen", str)
        if "PLE table locked in RAM" in log:
            ple = "ram"
        if "experts via mmap" in log:
            expert_source = "mmap"
        elif "expert arena: cudaHostRegister" in log:
            expert_source = "resident arena"
        else:
            expert_source = None
        return {
            "expert_source": expert_source,
            "host_expert_arena_gib": int(info["arena_mib"]) / 1024 if "arena_mib" in info else None,
            "ple_policy": ple,
            "ple_resident_gib": match(r"--ple-io ram chosen.*?table is ([\d.]+) GiB"),
            "gpu_expert_cache_gib": match(r"expert cache \d+ slots, ([\d.]+) GiB"),
            "gpu_expert_slots": match(r"expert cache (\d+) slots", int),
            "probed_host_to_device_gb_s": match(r"PCIe probe: ([\d.]+) GB/s"),
            "prefill_cap_tokens": int(info["prefill_cap"]) if "prefill_cap" in info else None,
            "reported_chunk_tokens": int(largest_chunk[1]) if largest_chunk else None,
            "reused_tokens": int(reused[1]) if reused else None,
        }
    arena = match(r"expert arena: ([\d.]+) GB in")
    expert_source = None
    if arena is not None:
        expert_source = "resident arena"
    elif "expert cache:" in log:
        expert_source = "repack"
        arena = 0
    return {
        "expert_source": expert_source,
        "host_expert_arena_gib": arena,
        "gpu_expert_cache_gib": match(r"expert cache: \d+ slots = ([\d.]+) GB"),
        "gpu_expert_slots": match(r"expert cache: (\d+) slots", int),
        "streamed_prompt_chunks": [int(n) for n in re.findall(r"streamed prompt chunk: (\d+) tokens", log)],
        "streamed_expert_gb_reported": match(r"streamed to the GPU \(([\d.]+) GB sent"),
        "expert_stream_wait_s": match(r"GB sent\); ([\d.]+)s waiting"),
    }


def request(process, protocol, prompt, ids, cap, raw, ready):
    for line in process.stdout:
        raw.write(line)
        if protocol == "strata":
            if line.startswith("ERR"):
                raise RuntimeError(line.strip())
            if line.startswith("READY"):
                ready()
                process.stdin.write(f"GEN {cap} {','.join(map(str, ids))}\n")
                process.stdin.flush()
            if line.startswith("DONE "):
                parts = line.split()
                tokens, elapsed = int(parts[2]), float(parts[3])
                if tokens != len(ids) or elapsed <= 0:
                    raise ValueError(f"Unexpected Strata timing: {line.strip()}")
                process.stdin.write("QUIT\n")
                process.stdin.flush()
                return {"prefill_tokens": tokens, "prefill_tok_s": tokens * 1000 / elapsed,
                        "gen_tokens": int(parts[1]), "prefill_s": elapsed / 1000}
        else:
            reply = json.loads(line)
            if reply.get("ready"):
                ready()
                process.stdin.write(json.dumps({"user": prompt, "think": False, "max_tokens": cap}) + "\n")
                process.stdin.flush()
            elif "error" in reply:
                raise RuntimeError(str(reply["error"]))
            elif "prefill_tokens" in reply:
                tokens, rate = reply["prefill_tokens"], reply["prefill_tps"]
                if ids and tokens != len(ids):
                    raise ValueError(f"Prompt length mismatch: {tokens} vs {len(ids)} IDs")
                return {"prefill_tokens": tokens, "prefill_tok_s": rate, "prefill_s": tokens / rate,
                        "gen_tokens": reply["gen_tokens"], "text": reply["text"]}
    raise RuntimeError("Engine exited before completing the request")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", choices=["vulkan", "cuda", "strata"], required=True)
    parser.add_argument("--prompt", type=Path, help="raw user prompt for qwen")
    parser.add_argument("--ids", type=Path, help="matching formatted token IDs, required for Strata")
    parser.add_argument("--output", type=Path, required=True, help="JSON result, with sibling .log and .out files")
    parser.add_argument("--file-cache", default="uncontrolled", help="describe how the OS file cache was prepared")
    parser.add_argument("--host-limit-gib", type=float, help="record an externally enforced host RAM limit")
    parser.add_argument("--expected-json", type=Path, help="check the entire generated answer against this JSON value")
    parser.add_argument("--tokenizer", type=Path, help="tokenizer.json for decoding Strata output IDs")
    parser.add_argument("--max-tokens", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("command", nargs=argparse.REMAINDER, help="-- followed by the complete engine command")
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command or args.max_tokens < 1 or args.timeout <= 0 or args.output.suffix != ".json":
        parser.error("provide an engine command, positive token limit and timeout, and a .json output")
    if args.host_limit_gib is not None and args.host_limit_gib <= 0:
        parser.error("--host-limit-gib must be positive")
    if (args.engine == "strata" and not args.ids) or (args.engine != "strata" and not args.prompt):
        parser.error("Strata requires --ids and qwen requires --prompt")
    prompt = args.prompt.read_text(encoding="utf-8") if args.prompt else None
    ids = [int(t) for t in args.ids.read_text().replace(",", " ").split()] if args.ids else None
    if args.ids and not ids:
        parser.error("empty token ID file")
    expected = None
    if args.expected_json:
        expected = json.loads(args.expected_json.read_text(encoding="utf-8"))
        if args.engine == "strata" and not args.tokenizer:
            parser.error("checking a Strata answer requires --tokenizer")
    tokenizer = None
    if args.tokenizer:
        from tokenizers import Tokenizer
        tokenizer = Tokenizer.from_file(str(args.tokenizer))
    out = args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    settings = ("QW_ARENA", "QW_SHARED_ARENA", "QW_MMQ", "QW_MMQ_PACK", "QW_ATTN_I8", "QW_KV_BITS", "QW_KV_PAGED", "QW_KV_PAGES", "QW_STREAM_MIN", "QW_STREAM_CHUNK",
                "QW_SPARSE_PROMPT", "QW_TAIL_SKIP", "QW_PROFILE", "STRATA_NV_CHUNK", "STRATA_PLE_AUTO_RAM",
                "STRATA_ROUTE_TAIL_SKIP", "STRATA_MMQ_KQ")
    report = {"engine": args.engine, "command": command, "platform": platform.platform(),
              "environment": {k: os.environ[k] for k in settings if k in os.environ},
              "file_cache_preparation": args.file_cache, "external_host_limit_gib": args.host_limit_gib,
              "max_tokens": args.max_tokens,
              "prompt_ids_sha256": hashlib.sha256(",".join(map(str, ids)).encode()).hexdigest() if ids else None,
              "gpu_before": gpu_inventory(), "ram_before": phase_snapshot(), "sample_interval_s": 0.25}
    started = time.monotonic()
    with out.with_suffix(".log").open("w", encoding="utf-8") as log, out.with_suffix(".out").open("w", encoding="utf-8") as raw:
        with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log,
                              text=True, encoding="utf-8", errors="replace") as proc:
            child = psutil.Process(proc.pid)
            stop = threading.Event()
            peak_rss = 0
            min_available = report["ram_before"]["available_bytes"]

            def sample():
                nonlocal peak_rss, min_available
                while not stop.is_set():
                    status = snapshot(child)
                    min_available = min(min_available, status["available_bytes"])
                    peak_rss = max(peak_rss, status.get("process_rss_bytes", 0))
                    stop.wait(report["sample_interval_s"])

            def ready():
                report["ready_s"] = time.monotonic() - started
                report["ram_ready"] = phase_snapshot(child)

            worker = threading.Thread(target=sample)
            timer = threading.Timer(args.timeout, proc.kill)
            worker.start()
            timer.start()
            try:
                report["request"] = request(proc, args.engine, prompt, ids, args.max_tokens, raw, ready)
                report["ram_response"] = phase_snapshot(child)
                proc.stdin.close()
                if proc.wait():
                    raise RuntimeError(f"{command[0]} exited with {proc.returncode}. See {log.name}")
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
                timer.cancel()
                stop.set()
                worker.join()
    report.update(elapsed_s=time.monotonic() - started, min_system_available_bytes=min_available,
                  peak_sampled_engine_rss_bytes=peak_rss, ram_after=phase_snapshot())
    transcript = out.with_suffix(".out").read_text(encoding="utf-8")
    report["engine_memory"] = engine_stats(out.with_suffix(".log").read_text(encoding="utf-8", errors="replace"),
                                           args.engine, transcript)
    if args.engine == "strata" and tokenizer:
        generated_ids = [int(t) for t in re.findall(r"^T (\d+)", transcript, re.M)]
        report["request"]["text"] = tokenizer.decode(generated_ids, skip_special_tokens=True)
    if args.expected_json:
        try:
            actual = json.loads(report["request"]["text"])
            passed = json.dumps(actual, sort_keys=True) == json.dumps(expected, sort_keys=True)
        except json.JSONDecodeError:
            passed = False
        report["quality"] = {"expected_json": expected, "passed": passed}
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"{args.engine} {report['request']['prefill_tok_s']:.0f} tok/s, "
          f"{min_available / 2**30:.1f} GiB minimum available, {peak_rss / 2**30:.1f} GiB peak sampled RSS")
    if args.expected_json and not report["quality"]["passed"]:
        raise SystemExit("Generated answer differs from the expected JSON")


if __name__ == "__main__":
    main()
