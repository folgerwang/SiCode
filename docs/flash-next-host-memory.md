# Host RAM in Flash-Next performance comparisons

The local Vulkan and CUDA backends can stream uncached experts straight from a second, GPU-readable
copy of the weights in host RAM. Without that copy they repack the mapped model weights into staging
buffers as each layer runs. For a 74.6 GiB expert arena, the automatic admission check requires about
157 GiB of **available** host RAM when it runs (twice the arena size plus 8 GiB). Installed RAM,
available host RAM and the GPU expert-cache budget describe different resources.

## RTX 5090 comparison, December 9, 2026

Qwen3.8-Flash-Next UD-Q4_K_XL processed a 21,137-token source review on Windows with a Ryzen 9
9950X3D2, four 64 GiB DIMMs, 253.7 GiB of OS-visible RAM and NVMe storage. About 215 GiB of RAM
was available before each launch. Each row gives the median of two fresh processes with no conversation
reuse and one greedy output token. File-cache state was uncontrolled. Local expert MMQ and GPU sparse
prompt selection were enabled. Vulkan and Strata used INT8 KV. CUDA used FP16 KV. The GPU expert cache
started at 19.0 GiB locally and 18.91 GiB on Strata 0.1.59. Strata kept its 26.8 GiB PLE table in RAM.

| Engine and expert source | Largest main prompt chunk | Prefill tok/s | Peak process RSS, GiB | Minimum system available, GiB | Startup to ready, s |
|---|---:|---:|---:|---:|---:|
| Vulkan, resident arena | 8,192 | 3,878 | 159.1 | 55.4 | 12.0 |
| Vulkan, repack | 8,192 | 2,230 | 88.4 | 126.8 | 11.2 |
| CUDA, resident arena | 8,192 | 2,153 | 158.9 | 55.6 | 17.3 |
| CUDA, repack | 8,192 | 1,554 | 88.2 | 127.0 | 10.3 |
| Strata, resident arena | 8,192 | 4,748 | 105.3 | 109.4 | 40.2 |
| Strata, mapped GGUF experts | 8,192 | 1,706 | 106.7 | 108.1 | 21.3 |
| Strata, resident arena and automatic chunks | 21,130 | 6,099 | 105.7 | 108.9 | 40.8 |

At the same 8K cap, the local arena raised throughput by 74% on Vulkan and 39% on CUDA, costing
about 71 GiB of additional peak working set in each case. Vulkan reported the same 179.1 GB of expert
transfers in both modes. Median time waiting for that stream fell from 3.79 s with repacking to 0.20 s
with the arena. CUDA reported 182.1 GB in both modes and its wait fell from 3.07 s to 0.02 s.

Strata's resident experts ran 2.78× as fast as its mapped GGUF experts at 8K, with similar sampled
process working sets. Its automatic larger chunk added another 28% with the resident arena. These
runs compare the engines' data paths on a machine with ample RAM. A machine that evicts mapped
pages during the prompt needs its own measurement.

For quality, all seven configurations returned the exact expected five-field JSON object on a separate
20,865-token prompt over the same source excerpts. The questions checked update behavior after a scrape
error, the database conflict key, ranking after a score-only correction, hidden-player save behavior
and the mobile server URL. The check included field types, array order and the complete response.
Individual timing runs, memory measurements and quality results are in the [benchmark data](benchmarks/flash-next-ram-2026-12-09.json).

## Collect measurements

`tools/benchmark_memory.py` uses Python and `psutil` on the benchmark host. It launches a fresh engine
for one request. It records OS-visible physical RAM and available RAM before launch, at readiness and
after the response. It samples the process RSS (working set on Windows) and system available RAM
every 250 ms through teardown. It snapshots system disk-read counters at each phase when the OS
provides them. Those counters include other processes. If testing with an externally enforced RAM
limit, record it with `--host-limit-gib`. Model loading and prompt processing have separate timers. The sibling
`.log` and `.out` files contain the engine log and protocol transcript.

For a local Vulkan run from a Windows checkout, use the raw user prompt in `review.txt`. Select CUDA
by changing both occurrences of `vulkan` to `cuda`.

```powershell
$env:QW_PROFILE = '1'
$env:QW_MMQ = '1'
$env:QW_STREAM_CHUNK = '8192'
python tools/benchmark_memory.py --engine vulkan --prompt review.txt --output build/vulkan-review.json -- build/Release/qwen.exe --model MODEL --backend vulkan --pipe --greedy --no-think --no-stats --expert-cache 19456
```

For Strata, pass the token IDs for the **same formatted prompt**, including the assistant prefix.
Use the local engine's `--tokenize-file` on the chat-template segments to produce the IDs.
The benchmark accepts whitespace- or comma-separated IDs. Supplying `--ids` to the local run also
checks its reported input length and records the same ID-file content hash after normalization.

```powershell
$env:STRATA_NV_CHUNK = '0'
python tools/benchmark_memory.py --engine strata --ids review.ids --output build/strata-review.json -- strata.exe --serve --pack PACK --native FIRST_GGUF --ple-gguf PLE_GGUF --kv int8 --prefill auto
```

Use the same prompt, output limit, GPU and comparable **actual** VRAM allocation. Supply the deployment's
expert-cache, draft and context arguments to each command. Record the effective chunk lengths from the
logs. Keep the default file-cache label `uncontrolled` unless the run prepares or verifies cache state.
Use `--file-cache` to describe that preparation. Keep separate results for cold starts and warmed runs.

Use one generated token to time prefill. For answer quality, run a second prompt to completion with
a sufficient `--max-tokens` budget. For a structured task, supply `--expected-json expected.json`.
The runner checks the complete JSON value, disregards whitespace and object-key order, writes the result,
and exits unsuccessfully on a mismatch. For Strata, also supply `--tokenizer TOKENIZER_JSON` and install
the Python `tokenizers` package. Evaluate free-form responses separately against the task requirements.

To measure the cost of repacking on the same local machine, compare automatic arena selection with
`QW_ARENA=0` at a fixed chunk cap. For Strata, compare the resident expert arena with
`--mmap-experts` while holding the PLE table policy and chunk cap fixed. Record the observed RSS
and available RAM in both cases. Mapped pages can stay in the OS file cache even after an engine exits.
This experiment changes residency policy. Measuring a physical RAM capacity or hard memory limit
requires another run under that capacity or limit, with paging and storage conditions recorded.
