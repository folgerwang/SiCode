# Host RAM in Flash-Next performance comparisons

Vulkan and CUDA can stream quantized expert weights from a GPU-readable host arena. Vulkan defaults to
sharing compatible GGUF expert layouts between the GPU and CPU. Its RAM check budgets the arena,
the native rows still needed for other formats, the largest source layer and 8 GiB of headroom.
The December 9 measurements below used the earlier duplicate-arena configuration. All RAM figures
are process working sets or OS-reported available memory as labeled.

## RTX 5090 comparison, December 17, 2026

Qwen3.8-Flash-Next UD-Q4_K_XL ran on one RTX 5090 with 32 GB of VRAM, 253.7 GiB of OS-visible RAM
and 199–205 GiB available before each process. Each entry is the median of two fresh interleaved
processes (`vulkan -> strata` in round 1, `strata -> vulkan` in round 2) with GPU timestamps off.
Both engines used identical formatted prompt IDs (verified by SHA-256), greedy generation, 32,768
resident INT8 KV tokens per layer, automatic single-pass prefill up to 32,768 tokens, and full
expert routing (`QW_TAIL_SKIP=0`, `STRATA_ROUTE_TAIL_SKIP=0`). Vulkan used its default 19.0 GiB
uniform expert cache (`6,387` slots), shared host expert arena, in-place zero-allocation cache
leasing and default INT8 expert MMQ. Strata 0.1.59 used an 18.91 GiB uniform expert cache (`6,480`
slots), `--prefill auto`, and its 26.8 GiB PLE table in RAM.

| Workload | Engine | Startup, s | Prompt tok/s | Visible decode tok/s | Prompt + decode, s | Peak process RSS, GiB |
|---|---|---:|---:|---:|---:|---:|
| Short-input long-answer, 34 -> 151 tok | Vulkan | 19.37 | 95.5 | 112.4 | 1.702 | 91.3 |
| | Strata 0.1.59 | 38.41 | 73.3 | 75.9 | 2.454 | 105.5 |
| Medium lookup, 2,949 tok | Vulkan | 18.93 | 2,376 | 63.8 | 1.492 | 91.3 |
| | Strata 0.1.59 | 36.99 | 2,283 | 55.2 | 1.637 | 105.8 |
| Long lookup, 9,282 tok | Vulkan | 19.15 | 5,551 | 62.1 | 1.930 | 91.3 |
| | Strata 0.1.59 | 35.86 | 5,364 | 55.6 | 2.126 | 105.7 |
| Source review, 20,865 -> 80 tok | Vulkan | 18.94 | 5,638 | 68.3 | 4.872 | 92.0 |
| | Strata 0.1.59 | 36.84 | 6,289 | 60.8 | 4.634 | 105.7 |

Every run parsed to the exact expected JSON object or array (`quality_pass=True`). Vulkan streamed
each long prompt in one pass (`58.8 GiB` on medium, `61.1 GiB` on lookup, `64.7 GiB` on review,
down from `106.7 GiB` and `179.1 GiB` under the earlier 8K cap) with `0.00–0.01 s` stream wait on
lookup and review and `0.00 s` cache-restoration stall. Across a separate 64-position full-vocabulary
(`248,320`-token) teacher-forced check on lookup and review with drafting disabled, top-1 tokens
agreed at all 64 positions (`64/64`), with mean KL divergence `0.003127` nats on lookup and
`0.000006` nats on review (`0.001566` nats overall). [Benchmark samples](benchmarks/flash-next-vulkan-strata-2026-12-17.csv)

## RTX 5090 comparison, December 10, 2026

Qwen3.8-Flash-Next UD-Q4_K_XL ran on one RTX 5090 with 32 GB of VRAM, 253.7 GiB of OS-visible RAM
and about 212 GiB available before each process. Each entry is the median of two fresh processes.
Both engines used the same formatted prompt IDs, greedy generation, INT8 KV, quantized expert
matrix multiplication, an 8,192-token prompt chunk cap and full routing. Vulkan used a 19.0 GiB
expert cache and its default shared arena. Strata 0.1.59 used an 18.91 GiB expert cache and kept
the PLE table in RAM. The file-cache state was uncontrolled.

| Prompt | Engine | Prompt tok/s | Visible decode tok/s | Prompt + decode, s | Peak process RSS, GiB |
|---|---|---:|---:|---:|---:|
| Lookup, 9,282 tokens | Vulkan at `6cd098b` | 3,223 | 66.7 | 3.120 | 91.1 |
| | Updated Vulkan | 3,669 | 65.2 | 2.775 | 90.8 |
| | Strata | 3,888 | 54.3 | 2.683 | 105.3 |
| Review, 20,865 tokens | Vulkan at `6cd098b` | 4,220 | 63.2 | 6.210 | 92.0 |
| | Updated Vulkan | 4,511 | 64.8 | 5.860 | 91.8 |
| | Strata | 4,826 | 58.8 | 5.683 | 105.4 |

Both engines generated the same 16-token lookup answer and 80-token review answer in every run.
Visible decode excludes the final stop token. Prompt plus decode uses engine timing after startup.
Vulkan's lookup transferred 106.7 GiB of expert weights, down from 119.4 GiB. Review still transferred
179.1 GiB and spent 0.06–0.10 s waiting for those transfers. The per-run data include the prompt ID hashes,
timings, free RAM and working sets. [Benchmark samples](benchmarks/flash-next-vulkan-strata-2026-12-10.csv)

A separate teacher-forced comparison against `6cd098b` checked the full vocabulary at 32 positions
per workload with drafting disabled. The highest-scoring token agreed at all 64 positions. Mean
KL divergence from the original Vulkan distribution was 0.0000233 nats on lookup and 0.0000002 nats
on review. The small-model MMQ, sparse attention and paged INT8/INT4 regression checks also passed.

During tuning, raising the cap to 12,288 on the original build yielded 3,398 tok/s for lookup and
3,930 tok/s for review in one run each. The shorter lookup fit in a single streamed pass. Review
copied fewer weights but ran slower. The updated comparison keeps the original cap for both inputs.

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

Strata's resident experts ran 2.78Ã— as fast as its mapped GGUF experts at 8K, with similar sampled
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
