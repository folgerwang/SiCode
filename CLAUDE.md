# Project notes for Claude

From-scratch C++ inference engine (CPU AVX-512 + Vulkan compute shaders, no ML libraries) plus SiCode, a terminal
coding assistant built on it. The README describes setup and usage; this file records what is not obvious from
the code: priorities, measured facts, dead ends and working rules.

## Priorities (set by the owner)

1. Generation speed.
2. Then VRAM use as small as possible. The machine has 192 GB of RAM, so RAM is cheap.
3. The default model is Qwen3.8-Flash-Next from Unsloth's UD-Q4_K_XL GGUF, with a 256K default context.

## Machine

- Ryzen 9 9950X3D (16 cores / 32 threads), 4 x 48 GB DDR5-5600 (dual channel), RTX 4090 24 GB (PCIe 4.0), Windows 11.
- Other programs usually hold about 9-11 GB of VRAM (LM Studio, a `llama-server.exe`, a game-preview tool). They
  belong to the owner: never close or kill them. They make benchmarks noisy (often +-15%).

## How the GGUF path works (`src/qwen4_vk.cpp`)

- Dense weights (~5.5 GB) and state live in VRAM. All 25,088 experts (74.6 GB) stay in RAM, memory-mapped from
  the GGUF; a VRAM cache holds the most used ones and the CPU computes the rest with fused AVX-512 dot kernels
  (`src/quant.cpp`). One GPU sync per layer.
- The cache adapts per session: after each pass the most used missed experts (over all layers, up to 64) replace
  the least used cached ones.
- The MTP draft head (`mtp-*.gguf`) drafts up to 3 tokens per pass; a draft is kept only if it equals the token
  sampled from the trunk's logits, so greedy output is identical with and without it.
- GGUF stores DeltaNet value heads in tiled order (key head = h % 16). The shader softplus uses a series for small
  exp(x); `log(1 + exp(x))` loses precision there.

## Measured facts (do not re-derive)

- Speed on the shared 4090: about 24-28 tok/s generation, about 120-137 tok/s prompt reading.
- The CPU expert step is the largest cost (roughly two thirds of generation), the per-layer GPU wait about one third.
- Expert kernel, 16 threads: 33 us per expert when the weights are in CPU cache, 81 us from RAM. One thread: about
  310 us either way. So with 16 threads RAM speed is the limit, with one thread arithmetic is.
- 16 threads (one per core) is the fastest setting; 32 is slower.
- A hindsight-ideal cache would serve about 56-64% of lookups at 5-6 GB, 78% at 10.5 GB, 83% at 13 GB. The
  adaptive cache gets within about 10 points of that.
- Expert weights are incompressible: 3.84-3.99 bits of entropy per 4-bit value, 7.94 per 8-bit value; zstd and
  zlib leave them at 96-100% of their size.
- Vulkan's memory budget ignores what other programs hold. Overcommitting VRAM is far slower than a small cache
  (seen: 28 -> 11 tok/s). Windows also does not count a buffer as used until it is touched.
- Router near-ties (10th vs 11th expert within ~1e-5) make CPU and GPU summation orders pick different experts;
  logits then differ by ~0.1. This is not a bug; `tests/check_gguf.py` allows 0.5 on the real model.
- Strata (github.com/Niko1221/Strata) reports 38 tok/s for this same file on a dedicated RTX 3090. Its ~160 tok/s
  on an RTX 5090 is for a 2-bit IQ2_XS pack, not UD-Q4_K_XL.

## Tried and rejected

- Pinning experts and streaming them to the GPU over PCIe on demand: 5-7 tok/s.
- A fixed 12 GB cache while other programs hold VRAM: overcommits, 14 tok/s.
- Background warm-up threads: slowed everything; warm-up is a blocking page touch at startup.
- Lossless compression of weights (zip-style, texture formats): nothing to gain, see the entropy figures.
- Predicting the next layer's experts and reading them ahead during the GPU wait: the free predictor (next
  layer's router on the current input) finds 67% of the chosen experts in its top 10 and 85% in its top 20, but
  the read-ahead gave no measurable speedup, and a trained (ridge) correction did not improve accuracy.

## Open ideas

- More VRAM for the cache is the main lever (the owner closing other GPU programs, or a card with more VRAM).
- Lossy: re-quantize the Q8_0 down matrices (1.74 MB of an expert, against 0.92 MB each for gate and up), or
  support the 2-bit / 3-bit ISTA packs (needs IQ2 / IQ3 codecs). Quality cost not measured.
- Cut the per-layer GPU wait (about 0.5 ms per layer per pass, mostly small dispatches and sync latency).
- An AVX-512 VNNI kernel would only pay off if weights were in CPU cache or with fewer threads.

## Unverified

- MTP numerics against a reference (only acceptance rate and unchanged greedy output).
- The FP8 backend after the `vk_common.h` refactor (those weights are not on this machine).
- Sparse attention (QSA) on the real model beyond 2,048 tokens; it is exact on the tiny model.
- Intermittent runs at 0.5-3 tok/s with the CPU step on about one core, seen on 2026-11-13; same binary was
  normal before and after. Cause unknown.

## Working rules

- Build: `cmake --build build --config Release --parallel`. Launch `build/Release/qwen.exe` with an absolute
  Windows path from Python.
- Tests: `python tests/check_gguf.py tiny` (CPU and Vulkan against HF transformers),
  `python tests/check_gguf.py models/Qwen3.8-Flash-Next-GGUF/UD-Q4_K_XL` (Vulkan against CPU). `QW_KV_START=8`
  forces K/V cache growth. `tests/test_tokenizer.py` needs a model folder with `tokenizer.json`.
- Benchmark with `QW_PROFILE=1`, `--greedy --no-think --no-stats`, and a prompt not used before: saved usage
  statistics from an earlier run of the same prompt inflate the cache hit rate. Repeat A/B runs; single runs
  are too noisy.
- Do not run downloaded third-party binaries (llama.cpp was denied). Use HF transformers on the tiny synthetic
  model as the reference.
- Bash heredocs turn `\\n` inside C++ string literals into real newlines. Write patch scripts with the Write tool
  or use Edit.
- Commit and push only when asked. `main` is the working branch on GitHub (`folgerwang/SiCode`).

## State on 2026-11-13

Committed to `main` with this file: the expert cache sized from the VRAM that is really free at startup less a
2 GB margin (NVML, `src/vram_query.cpp`; a fixed 6 GB where NVML is not available; `--expert-cache MB` caps it),
and K/V caches that start at 16,384 tokens and double on demand up to the context limit (taking VRAM back from
the expert cache). At the 256K default context this brought
generation from 11 to about 24 tok/s.

## Expert cache rules (2026-11-13, second machine: RTX 5090 32 GB, about 3.4 GB held by other programs)

- `QW_TRACE=path` records the tokens and expert selections of every pass (for offline replay of cache rules).
- `QW_EMA=128` ranks experts by use counts decayed over that many passes (`QW_EMA_MARGIN`, default 2.5).
- `QW_PRED=1` ranks them with a model trained while the engine runs (`src/expert_predictor.h`; margin
  `QW_PRED_MARGIN`, default 1.0, 0.6 measured better; weights in `<stats file>.pred` or `QW_PRED_FILE`). Its step
  runs on its own thread during the next pass: on the main thread it cost about 2.9 ms per pass and lost speed.
- Both are off by default. Measured on one greedy five-turn coding workload (about 2,900 generated tokens, 850
  passes), automatic 18.8 GB cache: session counts 52.1-52.6 tok/s, decayed counts 53.9-54.0, predictor 55.2
  (single run, margin 0.6). With a 15 GB cache: 46.1-46.9 against 49.8-50.0 for decayed counts.
- Cache size on that machine: 12 GB 43.4 tok/s, 15 GB 46.5, 18.8 GB 52.5.
- A fill costs about 0.17 ms of CPU repack, a CPU-computed expert lookup about 30 us.
- In replay of four short sessions, a rule that knows the future serves about 10 points more generation lookups
  from the GPU than any rule tried; the features used (decayed counts, recency, earlier-session counts, a random
  projection of the current expert mix) do not reach it.
- The engine sometimes ended without writing its `--eval` output (exit code 0, empty stdout, about a quarter of
  runs on that machine); `main.cpp` now flushes explicitly. Why the process ends that way is not known.

## SiCode 0.2.1 (2026-11-13)

- Three modes per request: local (`[l]` or no prefix), cloud (`[c]`, the cloud model alone) and mix (`[m]` or
  `[h]`, the cloud model splits the job into steps marked `[l]` and `[c]`). Before 0.2.1 `[c]` meant mix.
- The cloud model is the Claude API key or an account login through the vendor's CLI (`sicode/planners.py`):
  `claude -p` (tested, with the API key removed from its environment) or `codex exec` (replies, but its Windows
  sandbox failed with `CreateProcessWithLogonW failed: 1385` when started from a Claude Code session; unverified).
  The CLI edits files itself, so SiCode snapshots the workspace around each of its turns to show diffs and undo.
- `sicode --web` (`sicode/web.py`, page in `sicode/webui/index.html`): tasks, approvals, status bar (RAM, VRAM,
  VRAM cache rate), Settings (cloud model, local model, VRAM cap). 127.0.0.1 only, token in the URL.
- Engine additions for it: `--pipe` replies carry `expert_hits`, `expert_misses`, `experts_cached`, `experts`;
  `QW_VRAM_LIMIT_MB` caps what the process may take (SiCode's VRAM cap minus what other programs hold).
- An interrupt must always drain the engine's final reply: raising out of the delta callback once left a reply in
  the pipe and every later answer belonged to the previous question (`Engine.turn` in `sicode/worker.py`).
- The Windows wheel is built with the engine copied to `sicode/bin/qwen.exe` (git-ignored), then
  `python -m wheel tags --platform-tag win_amd64 --remove`.
- Shells started by Claude Code set `NoDefaultCurrentDirectoryInExePath`, so `cmd` there does not find a `.bat` in
  the current folder by bare name; use `.\name.bat`.

## Cache fills off the trunk thread (2026-11-30, RTX 5090 machine)

- Both GPU backends: a pass's cache fills are repacked by two extra threads while the pass runs and uploaded
  without waiting (Vulkan: the transfer-only queue, buffers created with concurrent sharing; CUDA: the copy
  stream). Until an upload has landed the CPU computes that expert (`fresh_`). Before, Vulkan repacked on one
  thread and waited for the upload (about 1.2 s of a 6.3 s run), and CUDA made its compute stream wait for it.
- Measured with a cold cache (`--no-stats`, 400 tokens, interleaved before/after runs): Vulkan 65-67 -> 75-77 and
  52 -> 61 tok/s on two prompts, CUDA 54-56 -> 59 and 46 -> 50. After a 5,679-token prompt: Vulkan 36.6 -> 43.0,
  CUDA 37.6 -> 40.7. These changes leave prompt reading as it was. With a warm cache
  there are fewer fills, so expect less.
- Runs minutes apart drift by 10% on this machine too: compare binaries in interleaved runs only.
- The repack is RAM-bound: 16 threads brought it from 0.85 s to only 0.66 s; hiding it in the GPU waits is what
  paid. It adds about 0.25 s to the CPU expert step (RAM contention, experts still in flight).
- `QW_PROFILE=1` now also prints table-building, submit and end-of-pass time (Vulkan) and the end-of-pass time
  (CUDA; `QW_PROFILE=2` waits before the output head so that only the head is timed).
- Where the rest goes (Vulkan, 400 tokens): CPU experts about 3.3 s, GPU wait 1.8 s, tables 0.03 s, submit 0.1 s,
  end of pass 0.1 s. The GPU wait is execution, not sync latency: about 25 dispatches per layer at 5-35 us each
  (`QW_GPU_PROFILE=1`; `hc_down` 28 us, expert gate/up 35 us, `dn_qkv` 35 us, the vocabulary heads 0.4-0.7 ms).
- CUDA is slower than Vulkan in generation because every kernel launch costs about 7 us on the trunk thread
  (about 1 s per 400 tokens outside the MoE timers). `QW_GRAPH=1` gains only about 1.5%. `QW_DP4A=1` gains about
  3% on Vulkan but quantizes activations to 8 bits and changes which drafts are accepted; both stay off.
- Vulkan read prompts about 20% slower than CUDA (187 against 223 tok/s) because the sparse-attention block
  selection worked directly in mapped host buffers: 5.3 s of 25 s for 5,679 tokens, 0.45 s once the layer input
  is copied out and the mask is built in ordinary memory. Interleaved afterwards: Vulkan 225, CUDA 222 tok/s.
  Do not read mapped Vulkan buffers repeatedly or modify them in place; copy.
- In prompt reading the CPU expert step is 25 s of 30 s for 5,679 tokens: nearly every expert of a layer is
  selected in a 512-token chunk, so about three quarters of them are computed on the CPU.
- Windows "shared GPU memory" during a run is about 0.8 GB: the host-visible staging and readback buffers, not
  spilled VRAM (dedicated use 29.45 of 31.8 GB).
- In VRAM experts keep their GGUF quantization, except that Q8_0 parts are stored planar with f32 scales: 36
  bytes per 32 weights against 34 in the file. f16 scales would shrink a slot by about 3%.
- The header comment of `shaders/q4_matmul.comp` describes a shared-memory tile for X that the code does not
  have (it reads X from the buffer in every lane).
- `tests/check_gguf.py tiny vulkan` reports 0.0021-0.0022 against its 0.002 bound for n=90, split 3 and 45, with
  and without these changes.

## Shader review (2026-11-30, RTX 5090, driver 610.88)

- The card and SDK are Vulkan 1.4 (device 1.4.341); the engine asks for 1.3 and glslc targets vulkan1.3. Nothing
  in 1.4 changes compute throughput, so the version is not a lever.
- Shapes: hidden 2560, 4 residual streams (hc dim 10240), hc rank 320, 512 experts (top 10, inter 640, gate/up
  Q4_K, down Q5_1 in layer 0), vocab 248,320. `QW_PROFILE=1` prints them (Vulkan).
- Decode-path matmuls already run at the card's memory bandwidth: `dn_qkv` (10240x2560 q8, 26 MB) 36 us, `dn_z`
  22 us, `dn_out` 26 us, the vocabulary head (636 MB) 0.45 ms for one token and 0.72 ms for four: 700-1,400 GB/s.
  Shader logic cannot make those faster; only smaller weights could.
- `hc_down` (320x10240 q8) was the exception at about 117 GB/s: 320 rows missed the 256-row limit of the wide
  shader and ran as 40 workgroups whose lanes walk 20 steps in series. `WIDE_ROWS = 512` moves it and the router
  (512x2560) to one workgroup per row: `hc_down` 28.8 -> 15.3 us, router 12.7 -> 9.3 us, GPU wait -9.5% on Vulkan
  and about -20% on CUDA (both measured while a second engine held most of the VRAM, so tok/s moved only 1.5%).
- The time `QW_GPU_PROFILE` gives `q4_moe_combine_hc` (15 us) includes the two host-to-device copies recorded
  before it.
- Left alone: fusing `q4_hc_combine` / the MoE combine with the next `q4_hc_norm` would save two dispatches per
  layer (about 9 us of 330 us).
- Shared-memory banks: the decode shaders keep their sums in registers and use shared memory only for 8-entry
  reductions, so bank conflicts cannot matter there. The tensor-core GEMM (prompt reading only) pads its tiles
  (row stride 40 half floats, 68 floats). By arithmetic, not measurement, its tile-fill stores still fall into 8
  of the 32 banks. The GEMM shaders are about 0.25 s of 25 s of prompt reading, so this was not pursued.
- A test binary can be built beside a running SiCode session with a second build folder
  (`cmake -S . -B build2 -DQW_VULKAN=ON -DQW_CUDA=ON`): the session keeps `build/Release/qwen.exe` open.

## Streamed experts for long prompts (2026-11-30, RTX 4090 machine, Vulkan and CUDA, not committed)

- Prompts of 1,024 tokens or more are read in chunks of up to 4,096 tokens (`NMAX`; the CPU-expert path keeps
  1,024, `NSMALL`). All uncached experts of a layer are repacked by 12 threads and copied on the copy engine
  into one of two VRAM regions while the trunk is on the layer before (`stream_run` in `src/qwen4_vk.cpp`).
  `QW_STREAM_MIN` (0 = off), `QW_STREAM_CHUNK`, `QW_STREAM_THREADS`.
- The regions (2 x 1.5 GB) and the larger activations (about 2 GB more at 4,096 tokens) are borrowed from the
  expert cache for the duration of `forward()`, then the cache buffers come back and are refilled with the
  hottest uncached experts (about 0.7 s). Generation after a long prompt measured the same as before.
- Measured, interleaved, cold cache: 6,957 tokens 191 -> 505 tok/s; 3,599 tokens 181-212 -> 503-520; 2,425
  tokens 173-179 -> 438-464; 1,273 tokens 153-157 -> 256-258; 655 tokens equal (about 142). A streamed chunk
  costs about 4.5-5 s whatever it holds (62 GB repacked and sent), so it breaks even near 650 tokens.
- Why chunk size matters: the CPU needs about 11 us per token and expert, streaming an expert costs about
  0.2 ms once. With 2,048-token chunks the same prompt read at 377 tok/s.
- Raw rates: copy to the card 24-25 GB/s (compute queue or copy engine), repack on 16 threads 11.5 GB/s.
- At 4,096 tokens the GPU is the limit (about 7.5 s of 13.8 s for 6,957 tokens; the trunk waited only 0.4 s
  for experts). Also left: the draft block's experts still go through the CPU path in 1,024-row pieces, and
  the sparse-attention selection took 1.8 s against 0.8 s with small chunks.
- Tests: `QW_STREAM_MIN=8 python tests/check_gguf.py ...` forces the path on both models and both GPU backends
  (tiny: same figures as without; real model: all within the 0.5 bound).
- Later the same day: `NMAX` is 8,192 and the chunk is the largest the expert cache can lend buffers for
  (stepping down by 1,024). 6,957 tokens in one chunk: Vulkan 604-620 tok/s, CUDA 607-621 (CUDA without
  streaming 139). 8,050 tokens 619-627, 4,794 tokens 585.
- Where the 11.5 s for 6,957 tokens go now (Vulkan): 7.7 s GPU, spread out (sparse attention 1.7 s, expert
  GEMMs 1.8 s, `dn_qkv` 0.9 s, the DeltaNet recurrence 0.9 s), 1.7 s sparse-attention selection on the CPU and
  its sync, 0.9 s the draft block's experts on the CPU, 0.9 s giving VRAM back. The transfer is no longer a limit
  (the trunk waits 0.02-0.4 s for experts).
- `QW_ARENA=1` (Vulkan only): all experts once more in host-visible memory in slot layout, so the stream is a
  plain copy with no repack. 74.6 GB of host-visible Vulkan memory is accepted by the driver. Off by default:
  27 s more at start, generation measured slower (27 against 35 tok/s), and no gain from about 2,000 tokens
  (472 against 474 tok/s at 2,425; 627 against 619 at 8,050). It helps short streamed prompts only (655 tokens
  142 -> 184 tok/s, 1,273 tokens 257 -> 347).
- The draft block's experts are streamed after the trunk pass only if all its uncached ones fit one region;
  with the Q8_0 draft head they do not, so they stay on the CPU path (Vulkan; CUDA never streams them).
- Not ported from Strata: integer tensor-core expert kernels for prompt reading, block selection for sparse
  attention on the GPU, one graph per pass with a spinning GPU kernel instead of a host wait per layer
  (generation), the GPU reading a share of the missed experts in generation, drafting from repeats of the
  context, large pages and pinned spinning workers.

## Strata, read from its source (commit 8db8753 of 2026-11-28) and run here on 2026-11-30

- Run on this machine with the owner's permission, once: release engine 0.1.70 (Windows, CUDA 13, checksum
  verified), pack made from our GGUF files with its `iq_pack.py --compat-bf16`, its MTP head, stock options
  (`--spec 4 --spec-min-p 0.5 --kv int8 --kv-resident 32768 --prefill auto`, 262,144 context, all experts in
  RAM), temperature 0, thinking off, same prompts as our runs, about 3.7 GB of VRAM held by other programs.
  Cache 4,109 experts (12.0 GB; ours 3,650), 1.25 GB of VRAM left free.
- Generation, 400 tokens: 62-72 tok/s (ours 40-46); 4,096-token coding answer 84-85 (ours 50-51); after a
  7K prompt 66-70 (ours 32-35).
- Prompt reading: 667 tokens 525-661 tok/s (ours 142), 1,285 tokens 1,076-1,105 (257), 1,855 tokens
  1,329-1,348 (367), 2,437 tokens 1,444-1,470 (438-464), 3,611 tokens 1,565-1,615 (503-520), 4,806 tokens
  1,644-1,674 (437-439), 6,957 tokens 1,549-1,605 (505). It chose one chunk of up to 29,952 tokens and a
  512-slot ring, and reported the link at 26.9 GB/s.
- An identical prompt sent again is served from its conversation cache (7 tokens read).
- It loads all experts into RAM in 45 s (71.7 GiB at 4.9 GiB/s) and was ready in about 36 s on a later start
  with the files cached; our engine is ready in 9 s.

- The 38 tok/s above is out of date. Its standard run of 2026-11-20 for UD-Q4_K_XL on a dedicated RTX 3090
  (Threadripper PRO 3945WX, Linux, `--spec 4`, int8 K/V, 131K context, warm cache, temperature 1.0, thinking
  on): generation 65-69 tok/s, prompt reading 1,384 tok/s at 4K and 2,899 at 16K. An RTX 5090 that also drives
  the display, Windows: 66-81 tok/s and 916 / 2,043 tok/s at 2.7K / 14.7K. No UD-Q4_K_XL figure on a 4090.
- Prompt reading: chunks up to 8,192 tokens (32,768 on cards over 16.5 GB), VRAM borrowed from the expert cache
  as here. Experts sit in RAM in the format the GPU reads, in memory registered with `cudaHostRegister`, so
  the copy is DMA with no repack; they pass through a ring of slots (about 0.5-1.5 GB) in a fixed order over
  all layers. Expert kernels in prompt reading are int8 tensor-core (`mma.sync`), block selection for sparse
  attention runs on the GPU, the K/V cache is int8. Below 1,024 tokens only routed experts are staged and the
  CPU takes those few tokens route to.
- Generation: one CUDA graph per verify window; per layer the GPU writes the routing to mapped host memory and
  a kernel spins on a flag until the CPU has answered (no host sync call in the layer loop). The GPU also
  reads a share of each layer's missed experts over PCIe (0.55 by default for GGUF-format packs, tuned at run
  time). Large pages, pinned worker threads that spin, one per physical core. Drafts: MTP up to 3 tokens, plus
  repeats of the context of up to 12 tokens (code edits 6-14% faster), chosen by measured cost per window.
  Cache: 96 swaps every 4 rounds by decayed counts, started from a usage profile; 700 MB VRAM reserve.
- Its own figures: a decode window runs at 35-40% of the memory-bandwidth bound; CPU expert 32-37 us on a fast
  box; cache sized to 0 MB free on Windows is 7 times slower.
- Quality against Q8_0 (same top token): UD-Q4_K_XL 93.1%, UD-IQ4_XS 88.9%, IQ3_S 87.7%, IQ3_XXS 84.5%,
  Q2_0 80.6%.
- Tried there and left off: extra slots refilled with predicted experts, overlapping the drafter with the
  verify pass (7% slower), batched DMA submission (no gain).

## Strata NVFP4 pack against this engine (2026-12-01, RTX 5090 machine)

- Strata installed at `G:\work\Strata` (engine 0.1.59, CUDA 13, started with its own `strata-nvfp4-nvfp4.json`:
  the NVFP4-GPTQ pack, experts 63.3 GiB, cache 5,433 experts / 14.0 GiB) against our `3051da5` with UD-Q4_K_XL.
  Same prompts, greedy, thinking off, cold cache, one run each; an idle second engine of ours was loaded and
  Windows had moved its VRAM out (9.2 GB in use before each run).
- Generation, 400 tokens, three prompts: Strata 113 / 97 / 120 tok/s, Vulkan 62 / 50 / 54, CUDA 56 / 43 / 49.
  After a 5,679-token prompt: Strata 91, Vulkan 44, CUDA 40.
- Reading the 5,679-token prompt: Strata 3,738 tok/s, Vulkan 927, CUDA 820 (streamed experts).
- Expert lookups served from VRAM in generation: Strata 77-82% (plus 2-3% read by the GPU over PCIe), ours 65-66%.
- The two packs are different weights (NVFP4 experts are 15% smaller), so this is not a same-file comparison.
- Same file: a Strata pack made from our UD-Q4_K_XL GGUF (`tools/iq_pack.py --compat-bf16`, 1.4 GB, in
  `G:\work\Strata-data\packs\ud-q4_k_xl`; the experts are read from the GGUF), options `--spec 4 --spec-min-p 0.5
  --kv int8 --kv-resident 32768 --prefill auto`, 262,144 context, cache 5,262 experts / 15.35 GiB. Generation,
  400 tokens, five prompts in one server session: Strata 122 / 125 / 135 / 131 / 149 tok/s; ours, a new process per
  prompt, Vulkan 80 / 69 / 71 / 65 / 75 and CUDA 64 / 53 / 55 / 53 / 61. After the 5,679-token prompt: Strata 100,
  Vulkan 55, CUDA 47. Reading that prompt: Strata 3,873 tok/s, Vulkan 1,054, CUDA 836.
- Our runs had the larger cache (the card was at 0.9 GB before them, 9.2 GB before Strata started): 75-76% of
  generation lookups from VRAM against Strata's 82-87% plus 4-6% read by the GPU over PCIe.
- Strata accepts fewer drafts per token offered (235-272 of 343-367) but offers more per pass (`--spec 4`).

## Missed experts copied inside the layer (2026-12-01, RTX 5090 machine, Vulkan and CUDA)

- The expert arena (every expert once more in host memory in slot layout: a host-visible Vulkan buffer, pinned
  memory in CUDA) is now built by default when the free RAM is at least twice the experts' size plus 8 GB.
  `QW_ARENA=0` turns it off, `QW_ARENA=1` skips the RAM check. It costs 5 s at start on Vulkan and 10.5 s on CUDA
  here, and 74.6 GB of RAM. What an earlier note says about `QW_ARENA` being off by default is out of date.
- In generation, after a layer's routing is known, the hottest of its missed experts are copied from the arena
  as part of the layer's own GPU submission and run there with the cached ones, while the CPU computes the
  rest. An expert that is hotter than the coldest cached one (same margin as before) is copied straight into
  that slot, the others into a 16-slot scratch region. This replaces the fills between passes (no repack, no
  staging) while the arena is present; the old path remains without it and after a streamed prompt.
- How many: a share of the layer's misses that follows the balance. After the CPU has finished its experts the
  backend asks whether the GPU part has finished too and moves the share up by 0.02 or down by 0.01. It settles
  near 30%. `QW_DIRECT_FRAC` fixes the share, `QW_DIRECT` caps the count per layer (0 = off).
- The usage statistics already order the preload (`expert_usage.bin` in the model folder); the benchmarks ran
  with `--no-stats`, which hides it. With them a 400-token run is about 28% faster than cold (68 -> 88 tok/s).
- Measured, 400 tokens, usage statistics from earlier sessions, one run each, card nearly free (20 GB cache):
  Vulkan 87 -> 103-108, 83 -> 98-102 and 70 -> 79-87 tok/s on three prompts; CUDA 69 -> 80 and 66 -> 78. Cold
  (`--no-stats`): Vulkan 75 -> 98 and 71 -> 91 with four copies per layer.
- The 5,679-token prompt: reading Vulkan 1,121 -> 1,476 tok/s, CUDA 890 -> 1,376 (the stream is a plain copy);
  generation after it Vulkan 57 -> 65, CUDA 49 -> 55.
- Where a Vulkan run of 3.3 s goes now: 1.6 s GPU wait, 1.8 s CPU experts (about 9% of the lookups; 83 us per
  expert, the RAM-bound figure). The GPU wait is execution: 0.35 ms per layer against 0.33 ms of shader time,
  so a single submission per pass with no host wait per layer would gain about 0.02 ms per layer on Vulkan.
  Not built for that reason. On CUDA `QW_GRAPH=1` measured 80 -> 82 and 77 -> 81 tok/s (single runs) and stays
  off.
- Not done: the CPU kernels still read the mapped GGUF, so the experts are in RAM twice. Reading the arena
  instead needs a planar Q8_0 kernel.
- Tests: the real model passes on cpu, vulkan and cuda with the new path; the tiny model as before.

## GPU-bound decode, tail skip, fused hyper-connection step (2026-12-02, RTX 5090 machine)

- Strata's log shows what the comparison had missed: its "route tail skip" is on by default
  (`STRATA_ROUTE_TAIL_SKIP=7`) and left out about 25,000 missed experts per 400-token answer, about 40% of its
  misses. Its passes take 21-24 ms all in (400 tokens in 128-136 passes), CPU pool 70-75 us per missed expert.
- `QW_TAIL_SKIP=N` (both GPU backends, off by default): a missed expert that every token of the pass routes at
  rank N or lower is left out (its lookups read a row of zeros, the weights are not renormalized). At 7, Vulkan,
  400 tokens, usage statistics, five prompts, one run each: 99 / 89 / 84 / 83 / 98 -> 128 / 113 / 100 / 99 / 124
  tok/s. Strata on the same file the day before: 122 / 125 / 135 / 131 / 149 (one warm server session).
- What it costs: next-token logits with and without it at 25 prefixes of `tests/eval_long_ids.txt` (cache
  preloaded from usage statistics, last 8 tokens fed one at a time, Vulkan): the top token changed in 4 of 25
  (margins 0.3, 1.2, 2.0, 4.0) and the top-5 logits moved by 1.1-9.4. With a cold cache 2 of 13 changed, one at a
  margin of 7. That is why it is off by default. `tests/check_gguf.py` sets `QW_TAIL_SKIP=0`.
- Decode is GPU-bound now. With every missed expert left out (`QW_TAIL_SKIP=1 QW_DIRECT=0`) a pass still takes
  20-21 ms against 23 ms with tail skip 7 and about 30 ms without: the CPU experts mostly hide behind the GPU's
  cached experts. Any share of the misses from 30% to 70% on the GPU gives the same pass time.
- `QW_GPU_PROFILE` overstates small dispatches: it waits at every submission and its per-dispatch sums do not add
  up to the wall time. A change that removed 23 us per layer by its figures showed nothing in normal runs and 6%
  in the GPU-bound test.
- A thread of a thin shader stalls on every read whose value the next instruction needs. Reading all elements
  first and using them afterwards took `q4_hc_norm` from 8.3 to 5.0 us. The same in the main matmul
  (`q4_matmul.comp`, four chunks read ahead) made it slower (`dn_qkv` 36 -> 51 us, `hc_up` 9.7 -> 19.8): those are
  throughput-bound and the extra registers cost more. In `q4_moe_combine_hc` it changed nothing.
- A workgroup runs on one of the card's 170 processor blocks. A fused shader with one 1,024-thread workgroup per
  token took 21 us; the same work as one 256-thread workgroup per (token, stream) takes 6.3 us.
- `q4_hc_step` (Vulkan) / `q4_hc_step_kernel` (CUDA), decode only: the combine of the block before, the norm and
  the injection logits in one dispatch (6.3 us against 8.3 + 7.6 + 4.1). The logits are written as per-stream
  parts into `inj_` / `inj2_` in turn and summed by the readers. `QW_HC_FUSE=0` keeps the separate steps. Not
  used with a Q8_0 injection matrix (the draft block), with `QW_GRAPH=1`, or from 9 tokens.
- Tried and dropped: up projection and mix in one shader (23 us against 13.8), threads pinned one per physical
  core (no difference), draft length 5 (about 3% better per token, within noise; 4 and 6 not better).
- Host overhead per layer is small: about 13 us recording, 13-20 us per submit, 4 us tables.
- CUDA, same prompts, before another program took the GPU: 81 / 72 / 68 / 64 / 78 tok/s without tail skip and
  87 / 74 with it on the first two. The fused step is not timed on CUDA and Strata was not rerun that day.
- Tests: with `QW_TAIL_SKIP=0` the real model passes on cpu, vulkan and cuda; the tiny model as before.

## Where a decode layer's time goes, two dead ends (2026-12-03, RTX 5090 machine, Vulkan)

- One 400-token answer, usage statistics, card free: 6,576 layer steps in 4.2 s, 0.64 ms per layer. The expert
  step (GPU chain and CPU side by side) takes 0.33 ms + 0.06 ms that the GPU chain runs on after the CPU; the
  rest of the layer on the GPU (combine, both mixers, DeltaNet or attention, router) 0.24 ms; host about 0.03 ms.
- With every miss removed (`QW_TAIL_SKIP=1 QW_DIRECT=0`) a layer takes 0.40 ms, so the missed experts cost about
  0.26 ms per layer, 40% of generation: 5.3 per layer at about 50 us each.
- A missed expert costs about 98 us on the CPU (16 threads, while copies run) and about 96 us on the copy path
  (64 us for the 3 MB copy alone, measured with 95% of the misses copied); both run at once. The expert step with
  no miss takes about 110 us on the GPU.
- `QW_PROFILE=3` prints this by number of missed experts. Its earlier version waited for the GPU chain before the
  share tuner asked whether it had finished, which drove the share to 95% (27 tok/s); fixed.
- The tuner's steps (+0.02 when the chain is done, -0.01 when not) settle where the chain is late in two thirds of
  the layers, by 40-60 us.
- Tried and dropped, prefetch: the next layer's router applied to this layer's expert input (two more dispatches,
  no measurable cost) names 28-33% of the next layer's missed experts in its first 4 uncached guesses and 43-50%
  in 8; 55% of the experts sent on that basis were used. Copying them on the transfer queue during the GPU-only
  part of the layer cut the CPU experts by 15% but slowed the compute queue by about 27 us per copy: 98 -> 91
  tok/s with 4 per layer, 86 with 8. The copy engine does not run free beside compute on this driver.
- Tried and dropped: software prefetch in the CPU expert kernel (rows 2-16 blocks ahead): CPU time unchanged or
  worse.
- The experts last used in the same layer one pass earlier name only 13-16% of the misses.
- RAM on this machine is 4 x 64 GB at 6400 (Win32_PhysicalMemory), not the 192 GB the Machine section gives for
  the 4090 machine.

## Filling the card, Qwen4-35B-A3B (2026-12-04, RTX 5090 machine)

- Fuller card, Vulkan, 400 tokens, usage statistics, two prompts, interleaved (`QW_VRAM_MARGIN_MB`, default 2048):
  2 GB margin 100-102 / 81-84 tok/s (about 7,050 cached experts), 1 GB 99-103 / 84-86, 0.5 GB 103-104 / 76-84,
  0.2 GB 90-91 / 75-76. The last gigabyte holds the coldest experts and gains nothing; at 0.2 GB the card is
  overcommitted and about 10% slower. At 0.5 GB our cache equals Strata's (7,452) and Strata is still far ahead, so
  cache size is not the gap. The margin stays at 2 GB.
- Qwen4-35B-A3B (`unsloth/Qwen4-35B-A3B-GGUF`, UD-Q4_K_XL, in `models/Qwen4-35B-A3B-GGUF`) is the same `qwen4exp`
  architecture as Flash-Next. Its converter differs: `attn_qkv_gate` = qkv rows then z rows, `ssm_beta_alpha` = beta
  then alpha, `hc_*_down_inject` = down rows then the hc injection rows (verified against the HF BF16 weights;
  beta/alpha rows past the first differ only by the tiled value-head order); the MTP block is the last block of the
  main file (`nextn_predict_layers`, Q5_K) and a Q8_0 copy is in `MTP/`, which the engine prefers; output head Q6_K;
  experts gate/up Q4_K or Q5_K, down Q5_K or Q6_K; indexer and PLE projections BF16 (uploaded as f32).
- Q6_K on the GPU is repacked to 212-byte blocks (`gq::repack_q6k_row`; the native 210 bytes are not word aligned).
- Its chat template differs from Flash-Next's: system turn "Reasoning effort is set to {xhigh|high|low|off}." plus
  the tool list, the caller's system prompt as a second system turn, reply opened by `<think>` with no newline
  (`<think></think>` when off), tool results as `<|im_start|>tool` turns. The engine picks the format from the GGUF
  template; the pipe takes `tools`, `effort` and `tool_results`, and reports `chat_format` in its ready line.
- Speed, card nearly free: Vulkan 166 tok/s generating (all 10,496 experts in VRAM, 20.8 GB), CUDA 89.
- Accuracy: short case of `tests/check_gguf.py` within 0.07 on Vulkan and CUDA; the long case (915 tokens) is 0.85
  (Vulkan) and 0.72 (CUDA) against the 0.5 bound, with the top token right. Greedy text: CUDA equals CPU for 150
  tokens, Vulkan splits from both after about 75 tokens at a near-tie (CPU logits 30.26 vs 30.07, Vulkan the other
  way by 0.15); Vulkan with and without drafts is identical. Prefixes of the long prompt deviate erratically
  (0.1-2.6, at low-confidence positions), not growing with length: this model is more sensitive than Flash-Next
  (top 8 of 256 experts against top 10 of 512); no bug found.

## Same-file decode comparison on the shared RTX 4090 (2026-12-04)

- Release build of `b2acf59` and installed Strata 0.1.50. Each observation starts a fresh process, consumes the
  same 37 token IDs and generates 400 greedy tokens with thinking off and a 262,144-token context. Prompt:
  “Write a detailed field guide for diagnosing intermittent packet loss on an office network, with numbered
  examples and a worked case study.” The reported rate excludes startup and prefill.
- Strata's pack was built with its installed `iq_pack.py --compat-bf16` from the local UD-Q4_K_XL shards. The
  expert bytes are shared. Some small projections round to BF16. Each engine used its own draft head and
  verification policy (Vulkan draft 3, Strata spec 4 with minimum probability 0.5 and int8 KV).
- Match **reported cache bytes**: Vulkan `--expert-cache 11264` gave 3,696 slots / 11.0 GiB, Strata 0.1.50
  `--expert-cache 2958` with its standard profile gave 3,775 slots / 11.00 GiB. The same numeric option
  has different units. Strata with 3,696 requested and its profile loaded allocated 13.74 GiB instead.
  Vulkan used 16 CPU threads and Strata used 15 pool workers plus the host thread.
- Vulkan's no-stats controls, in execution order (tail skip 0, 7, 7, 0): 35.77, 48.07, 52.17, 40.87 tok/s.
  The two output files at each setting matched byte for byte, and changing the setting changed the output.
  Vulkan reported 142 GiB available and disabled its expert arena. Its guard requires twice the arena size
  plus 8 GiB (about 157 GiB here). Strata registered a single 71.73 GiB expert arena for GPU reads over PCIe.
- With each engine's own profile, Vulkan started each run from a fresh copy of the same `expert_usage.bin`;
  Strata loaded its bundled `expert-profile.bin`. Two runs per cell, generation tokens/s:

  | Routing | Vulkan | Strata 0.1.50 |
  |---|---|---|
  | Full (tail skip 0) | 37.15, 40.31 | 54.2, 56.4 |
  | Skip missed experts at rank 7 or below | 48.28, 50.55 | 63.5, 63.6 |

  The full-routing runs in Strata served 11.1–11.9% of routed lookups through GPU reads over PCIe.
  These are end-to-end decode comparisons on one prompt. The generated continuations can differ.
- Holding full routing and the 11 GiB cache fixed, Strata with `--pcie-frac 0` delivered 49.9 and 53.1 tok/s.
  Its DONE counters confirmed zero PCIe expert lookups. The mean fell from 55.3 to 51.5 tok/s and remained
  above Vulkan's 38.7. The routing mix and accepted drafts differed, so the 3.8 tok/s difference is an observed
  end-to-end change, not an isolated transfer-time measurement.

## Implementation review against the installed Strata release (RTX 4090)

The engine component's BUILD.json identifies commit `1aff6d14117b` (0.1.50). Source references below use
that revision. The desktop control package and later Strata benchmarks refer to different revisions.

In this release the default PCIe mode is a GPU copy kernel. It fetches selected host blobs into staging,
rebases their pointers, then runs the grouped expert kernel. The benchmark supplied no `--pcie-mode`.
The PCIe-share control measures the contribution of this staged path. A grouped matmul reading weights
directly from host memory would be a different experiment.
[Mode selection](https://github.com/Niko1221/Strata/blob/1aff6d14117b/src/program/generate.cpp#L9258)
and [verifier staging](https://github.com/Niko1221/Strata/blob/1aff6d14117b/src/core/verify.cpp#L2133).

| Area | Vulkan at b2acf59 | Strata at 1aff6d14117b | Experiment |
|---|---|---|---|
| CPU expert work | `qwen4_vk.cpp::moe` runs grouped gate/up jobs, a separate SwiGLU pass, down jobs and a separate FP16 output pack. `quant.cpp::run_jobs` builds input sums and row schedules at each invocation. | The native gate/up fallback computes both dots and writes the activated product in the same row loop. Its UD-Q4_K_XL multi-token Q4_K CPU specialization is opt-in. | Keep the existing float dot arithmetic, pair gate/up row work and write the product directly. Pack down results to the transfer buffer as rows finish. Compare single-token and shared-expert groups against the existing path. |
| Missed-expert storage | CPU jobs slice the GGUF even when the optional GPU-readable arena is present. The arena uses native blocks for K-quants and planar Q8 with float scales. Startup also touches uncached experts in the mapped GGUF. | A single host arena holds the runtime expert blobs. CPU workers and the GPU PCIe path can address those blobs. | Make RAM backing common to CPU jobs, GPU copies, cache fills and warmup. First benchmark CPU reads from the chosen host-visible, CPU-cached memory against the mapped file. Track peak working set, hard faults and commit during load and generation before changing the memory guard. |
| Draft and verify | The CPU reads every vocabulary logit, finds the maximum and computes the draft probability with a double-precision exponential sum. Greedy trunk verification also returns all float logits. | GPU kernels reduce logits to token IDs and draft confidences. The logged draft head used 106,299 vocabulary entries. A low-confidence candidate already computed can still be verified. | Test decision placement independently from bandwidth. A full Vulkan row is 993,280 bytes. A greedy GPU reduction can keep the existing vocabulary, deterministic tie-breaking and the full-logits evaluation path. Check confidences near 0.5. |
| Cache policy | Persisted counts choose the preload; default eviction decisions use session counts starting at zero. Fills can require a CPU repack. | A supplied profile seeds the cache; the adaptive tier can swap groups asynchronously. | Replay identical routing traces at the same byte budget. Compare the existing decayed-count option, a bounded preload prior, and baseline. Report unique misses, subsequent uses per fill and actual decode time. |
| Prompt reading | Streamed experts and device FP16 cooperative-matrix kernels are already available. Sparse block selection can require a GPU wait, CPU selection and a mask upload. | The prefill implementation includes device-side sparse selection and multiple expert kernel paths. The K-quant MMQ path is gated by STRATA_MMQ_KQ in this release. | Measure cold, non-reused prompts at 2K, 4K and 8K. Port sparse selection first if the earlier profile reproduces. Match selected blocks and logits near the selection boundary. Attribute each quant type's actual dispatch before estimating gains from integer GEMM. |

Full-routing Vulkan used 9.92–10.77 s per 400-token office answer. It timed 7.78–8.49 s in multi-row
verification and 0.74–0.78 s in drafting. Single-row trunk fallback when no candidate is offered is outside
the verify timer. Backend lifetime and per-stage timers have different scopes, and GPU work overlaps CPU
experts. Normalize engine comparisons by **all** routed lookups: Strata h0's 148,561 resident hits are
59.4% of 250,080 routes, although its printed hit rate uses a 220,444-lookup denominator and reports 67.4%.

Sources:
[CPU experts](https://github.com/Niko1221/Strata/blob/1aff6d14117b/src/kernels/cpu/native_expert.cpp#L355),
[expert storage](https://github.com/Niko1221/Strata/blob/1aff6d14117b/src/core/expert_source.cpp#L5955),
[draft policy](https://github.com/Niko1221/Strata/blob/1aff6d14117b/src/core/mtp.cpp#L1684),
[verification](https://github.com/Niko1221/Strata/blob/1aff6d14117b/src/core/verify.cpp#L2129),
[quantized prompt kernels](https://github.com/Niko1221/Strata/blob/1aff6d14117b/src/prefill/moe_mmq.cu#L37).

### Draft-confidence experiment

One isolated Release binary, with a runtime switch controlling just whether the draft that crosses the
0.5 threshold is offered to the verifier before stopping. The official default discards that candidate.
Both arms used draft 3, full expert routing, the same 11 GiB cache and a fresh copy of the saved profile.
Each generated 400 tokens in a fresh process. Order was baseline / variant / variant / baseline for office
and the reverse for code.

| Prompt | Baseline tok/s | Offer the last candidate tok/s | Accepted draft tokens: baseline / variant |
|---|---|---|---|
| Office packet-loss guide | 39.31, 43.37 | 42.30, 42.84 | 237 / 249 |
| CSV parser and tests | 50.88, 51.45 | 45.97, 50.38 | 265–266 / 268 |

The variant cut office trunk iterations from 163 to 151, but averaged only 3.0% faster. On code it averaged
5.8% slower. All four office outputs were byte-identical. Three code outputs matched, and one baseline
repeat differed. This sample supports retaining the current default and timing verification windows by
width and committed tokens before introducing a different policy. Logs and the temporary harness are in
`build/draft-policy-study`.

### Fresh long-prompt comparison

`tests/very_long_prompt.txt`, the same 8,596 chat-formatted token IDs, one output token, full routing,
11 GiB expert caches and a new process for each run. Order: Vulkan, Strata, Strata, Vulkan.
Vulkan baseline: 568.9 / 574.2 input tok/s (15.11 / 14.97 s); Strata 0.1.50: 1,263.3 / 1,327.9
(6.80 / 6.47 s). Both Strata DONE records report zero reused tokens. The engine-reported prompt times
exclude model loading and include each engine's own preparation for decode.

Vulkan sent 68.7 GiB in each run and recorded 0.01 s of exposed waiting for the streamed experts.
Sparse selection took 1.25 / 1.29 s on the CPU, with a 0.78 / 0.77 s GPU wait before it. Returning
VRAM to the expert cache took 0.78 / 0.75 s. The GPU wait includes earlier queued work. Porting the
selector can remove the round trip; only an end-to-end comparison can establish how much time it saves.
Measure the GPU trunk, expert GEMMs, draft-block catch-up and cache restoration separately to account
for the remaining gap. Logs and the harness are under `build/draft-policy-study/prefill*`.

### Paired CPU expert projections on Vulkan, RTX 4090

`QW_PAIRED_EXPERTS=1` pairs a missed expert's gate/up projection jobs on one worker and applies SwiGLU
to a small row tile immediately. The separate up-output buffer and activation pass are unnecessary in
this mode. It reuses the existing quantized dot and tile arithmetic. The default remains the separate
path. The original Release executable and source snapshot are in
`backups/vulkan-before-paired-experts-20261204-220056`.

Each cell below is two fresh processes, 400 generated tokens, greedy, full routing, 16 CPU threads
and 11 GiB expert cache, with the same saved expert profile restored for each Vulkan start.
The original executable was the actual pre-change binary, verified against the backup by SHA-256.

| Prompt | Original Vulkan tok/s | Paired Vulkan tok/s | Change in mean |
|---|---|---|---|
| Office troubleshooting guide | 39.81, 43.31 | 41.07, 43.67 | +1.9% |
| CSV parser and tests | 49.69, 51.07 | 46.63, 51.85 | -2.3% |

The ranges overlap on both prompts, and routing and accepted drafts varied. Tiny-model comparisons
with zero expert cache forced the CPU path on 6, 90 and 300 tokens. Top tokens matched and the
largest reported top-five difference from the backup was 0.0002.
The real GGUF passed all four CPU-reference comparisons with the port enabled (maximum top-five
difference 0.2550, tolerance 0.5). The port and the backup produced different office continuations.
Strata 0.1.50 on the same prompts, two fresh sessions each, full routing and 11 GiB cache:
56.5 / 56.8 tok/s on office, 62.4 / 61.9 on code. Logs are in `build/paired-experts`.


### Vulkan decode routing and output selection on RTX 4090

Qwen3.8-Flash-Next UD-Q4_K_XL, 16 CPU threads, 11 GiB expert cache, greedy generation,
full routing, 400 output tokens per fresh process. The office and code prompts and the Strata
reference sessions match the preceding experiment. Each Vulkan process started from a copy of the
same expert profile. The cache can evolve differently between runs. The saved executable is in
`backups/vulkan-before-routing-20261204-222935`, alongside the revision and its working tree patch.

| Configuration | Office tok/s | CSV parser tok/s |
|---|---:|---:|
| Saved executable | 43.99, 43.77, 43.85 | 51.68, 50.72, 52.26 |
| GPU token selection | 44.26 | 52.20 |
| GPU route planning and selection | 43.43 | 52.89 |
| Shared arena, fixed 25% share and GPU selection (draft and verification only) | 43.02 | 52.71 |
| Shared arena, adaptive transfers and GPU selection | 49.16, 50.95 | 53.01, 55.88 |
| Repack at most two misses per layer into a small staging buffer (experiment only) | 39.88 | 42.35 |
| Strata 0.1.50 reference | 56.50, 56.80 | 62.40, 61.90 |

The shared 74.6 GiB arena serves both CPU expert rows and PCIe copies for compatible codecs.
Q8 CPU rows keep their original block format in the GGUF. The first adaptive office run copied
39% of distinct misses on average and computed 44,198 experts on the CPU, versus 73,895 in the
first backup run. These counters cover the whole session. Different CPU and GPU rounding and
different cache placement can change the generated continuation. The startup times for those
two office runs were 14.5 s and 12.2 s respectively. All new settings are opt-in.

In the fresh office baseline measured with `QW_WINDOW_TIMING=1`, the 163 trunk windows in the
generation interval took 20.46 ms per output token. CPU experts took 12.34, routing wait 5.83,
preparation and submission 0.82, recording commands up to the routing wait 0.49, the final GPU
wait 0.48, head recording/readback and state maintenance 0.16, embedding 0.13, other pass setup
0.11, and remaining layer work 0.10 ms/token. Draft, commit, and other work outside the trunk
are excluded. The end-to-end rate in this timing run was 43.53 tok/s.

Validation covered 64 generated tokens with every routed expert on the CPU, both GGUF and shared
expert backing, and byte-identical output from the saved executable. On the tiny fixture the GPU
planner matched the backup's ten printed logits for empty, partial and fully resident caches.
The GPU selector chose the first index for equal maxima across tiles, returned the final vocabulary
index when appropriate, and agreed with a double-precision reference on both sides of the 0.5
draft-confidence cutoff. Logs and benchmark scripts are under `build/route-select`.

The same window timers on the adaptive shared-arena configuration recorded 153 trunk windows,
17.34 ms/output token and 50.79 tok/s end to end. CPU expert work fell to 8.83 ms/token,
routing wait rose to 6.41, and table preparation plus submission took 0.76. The rest of the
trunk took 1.35 ms/token. The saved Strata office timing reported approximately 8.80, 6.82
and 0.10 ms/token respectively, with backend-specific timer boundaries.


### RTX 4090 draft cache and proposal head

The normal qwen4exp Vulkan entry point on the desktop RTX 4090 enables the shared expert arena
(subject to the RAM check), GPU token selection, and a 65,536-row draft prefix. Following a
token outside the prefix the proposal uses the full head. Trunk verification and sampled target
distributions use all 248,320 tokens. Set `QW_DRAFT_VOCAB=0` for full-vocabulary proposals.
The commit path keeps the pending trunk state, draft KV and sparse index keys. It skips the
draft query, attention output, expert computation and prompt-time transfers for those experts.

Fresh-process generation on the same GGUF with an 11 GiB expert cache, 16 CPU threads, full
routing and 400 greedy output tokens. Each run started from a copy of the same expert profile.
The backup had its fastest previously tested configuration enabled. The release used its
device defaults. GPU and CPU math and changes in verification windows can affect greedy text.

| Prompt | Previous tuned Vulkan, tok/s | New release, tok/s |
|---|---:|---:|
| Office guide | 47.08, 49.32 | 51.59, 52.72 |
| CSV parser | 53.79, 54.48 | 58.08, 60.15 |
| Chinese office guide | 43.05 | 44.48 |

The 8,596-token prefill ran at 602.1 input tok/s on the backup, 624.2
on the state-only commit build and 598.3 on the release with optional
GPU sparse index projections. Each prefill measurement used one new process and one output token.
CPU sparse block scoring and selection remain active with `QW_PROJECT_QSA=1`.

The fixed-placement 96-token output matched the backup with state-only commits and with the
proposal shortlist. Sparse index projections on the 90- and 300-token tiny-model fixtures matched
the backup's top token and five printed logits. Longer draft windows, n-gram lookup, splitting the
expert dispatch around copies, and changing the CPU/GPU work split had mixed or slower results.
The release keeps the three-token draft window and the prior expert scheduler. Raw logs and test
drivers are under `build/mtp-commit`. The prior executable, source changes and untracked shaders
are in `backups/vulkan-before-mtp-commit-20261204-230330`.

### Paged KV prefill carryover, RTX 5090 (2026-12-10)

On branch `feat/vulkan-paged-kv`, GPU-selected sparse prefill now copies runs of spilled KV pages into
idle expert-output scratch once per layer and batch. The persistent VRAM pool and page map still serve
decode. If the scratch region is too small for the logical addresses, the shader reads host pages directly.

Each fresh process read the same 20,865-token source-review prompt and generated a complete five-field
JSON answer. The RTX 5090 machine had 256 GiB installed RAM and about 212 GiB available at launch.
Vulkan used the resident expert arena, a requested 19 GiB expert cache, FP16 KV and an 8,192-token
stream chunk cap. Strata 0.1.59 used INT8 KV, an 18.91 GiB expert cache and the same chunk cap.

| Configuration | Prefill tok/s, individual runs | Peak process working set |
|---|---|---:|
| Branch tip 0ea2e63, contiguous KV | 3,906.5 | 159.0 GiB |
| Branch tip, 8K resident paged KV | 2,090.5 / 2,112.4 | 160.2 GiB |
| Branch tip, 32K resident paged KV | 3,918.3 | 159.8 GiB |
| Staged host pages, 8K resident paged KV | 3,800.4 / 3,804.2 / 3,823.6 | 160.2 GiB |
| Strata, resident experts | 4,768 (one run) | 105.4 GiB |

The final Vulkan build staged 441 MiB across the request, retained the 208 MiB KV pool and grew
host KV backing to 832 MiB. All runs matched the expected JSON. Run `python tests/check_paged_kv.py`
to compare contiguous, fully resident and forced-spill KV including split prefill and three decode
steps. The script accepts a Release executable path for isolated builds. Local raw reports and logs
are under `build/paged-carry`. The measurements cover long-prompt prefill on the 5090.

### Quantized Vulkan KV carryover, RTX 5090 (2026-12-10)

`QW_KV_BITS=8` and `4` enable group-wise affine quantization of K after normalization and RoPE,
and of V after projection. Groups contain 32 features and share an FP16 minimum and step. The
writer packs directly into the page indicated by the page table. Decode reconstructs groups in its
split-K attention shader. Tiled prompt attention expands the layer into existing expert scratch once
per batch. The paged Vulkan cache defaults to 8-bit. Set `QW_KV_BITS=16` for the FP16 baseline.

Qwen3.8-Flash-Next UD-Q4_K_XL, RTX 5090, 256 GiB installed RAM, 211.6–213.6 GiB available
at process launch. Each benchmark used a fresh process, greedy generation, 8,192 resident KV
tokens per layer and an 8,192-token stream chunk cap. The Vulkan expert cache was 19.0 GiB with
a 74.6 GiB host arena. Strata used INT8 KV, an 18.91 GiB expert cache and its native speculative
decoder. File cache was uncontrolled. Every generated answer matched the expected JSON fields.
The lookup covers 9,282 prompt tokens and the review covers 20,865.

| Cache | Lookup prefill tok/s | Review prefill tok/s (runs) | Review decode tok/s (runs) | KV pool / host backing on review | Peak review process RAM |
|---|---:|---:|---:|---:|---:|
| Vulkan FP16 | 3,030 | 3,752 / 3,842 / 3,884 | 60.2 / 60.8 / 60.5 | 208 / 832 MiB | 160.2 GiB |
| Vulkan INT8 | 3,077 | 3,869 / 3,897 / 3,872 | 65.3 / 62.8 / 65.1 | 117 / 468 MiB | 159.7 GiB |
| Vulkan INT4 | 3,067 | 3,919 / 3,874 / 3,962 | 64.3 / 62.9 / 64.3 | 65 / 260 MiB | 159.4 GiB |
| Strata INT8 | 3,805 | 4,740 | 57.9 | 3.09 GiB pinned host backing for 262,144 cells | 105.4 GiB |

At the FP16 pool's **byte budget**, 14,528 resident INT8 tokens used 207.5 MiB and reached 3,880
review tok/s, with 614 host fallbacks. At 26,176 INT4 tokens the pool used 207.7 MiB and reached
3,968 tok/s with zero host fallbacks. Each ran once and passed the five-field review. Local raw
measurements, return text, memory samples and driver settings are under `build/paged-bits`.

To reproduce the low-level checks, build the Vulkan `kv_codec_test` target and run
`python tests/check_kv_codec.py <kv_codec_test executable>`. NumPy independently constructs both
physical pools, including unused slots, and checks packed words, FP16 expansion and split-K attention
against a float64 softmax. Run `python tests/check_paged_kv.py <qwen executable>` for an
end-to-end comparison with FP16 that exercises growth, eviction, split prefill and decode.
`python tests/compare_kv_logits.py <qwen executable> <model> --case <ids-file> <suffix-length>`
compares full-vocabulary predictions across precisions along a fixed continuation. Repeat `--case`
to include more continuations. Token files accept spaces or commas. The evaluator's
`--eval-logits FILE` writes one native float32 vocabulary row per teacher-forced suffix token.

The teacher-forced comparison used the 248,320-token vocabulary, draft disabled, with the same
input IDs at every position. Code and prose each used a 2,048-token prefix and 192 continuation
tokens drawn from `src/qwen4_vk.cpp` and `README.md`. The lookup and review used their full prompt
and the FP16 answer followed by the end-of-turn token. Top-1 agreement measures whether the same
token had the highest score. KL is measured from FP16 to the compressed distribution in nats.

| Continuation | Positions | INT8 top-1 agreement | INT4 top-1 agreement | INT8 mean KL | INT4 mean KL |
|---|---:|---:|---:|---:|---:|
| C++ | 192 | 191 | 188 | 0.00119 | 0.00662 |
| Technical prose | 192 | 185 | 175 | 0.01110 | 0.03495 |
| Lookup answer | 23 | 22 | 22 | 0.00024 | 0.00145 |
| Review answer | 81 | 81 | 81 | 0.00010 | 0.00018 |
| All positions | 488 | 479 | 466 | 0.00487 | 0.01645 |

Across the 488 positions, the 95th-percentile KL was 0.02332 for INT8 and 0.07758 for INT4.
Mean target-token negative log-likelihood changed by +0.00441 and −0.00001 nats respectively.
These are four continuations, with the largest top-1 changes on prose. The 257- and 4,099-token
tiny fixtures also compared every vocabulary logit byte-for-byte between resident and spilled
caches during five and three decode steps respectively. All 117 SPIR-V modules passed
`spirv-val --target-env vulkan1.3`. Vulkan validation exposed two device feature flags required by
the cooperative shaders. The backend now requests the Vulkan memory model and device scope when
using cooperative matrices.

On the final build, the isolated codec and sparse-prompt suites passed with Khronos synchronization
validation enabled, including direct packed attention with cooperative matrices disabled. For each
compressed format, enabling and disabling speculative decoding produced byte-identical 80-token
review answers. With drafting enabled the final INT8 run verified 60 accepted draft tokens in
20 passes (1.12 s in verification), and INT4 verified 59 in 21 passes (1.13 s). FP16 accepted 59
in 21 passes (1.21 s). These acceptance counts apply to this review and its greedy decoding settings.

On integration with main, the default paged INT8 cache and Vulkan expert MMQ together processed
the 20,865-token Flash-Next review at 4,286.7 prompt tok/s and 63.37 decode tok/s in one run.
The complete answer matched the expected five-field JSON. The RTX 5090 system had 217.5 GiB
available at launch and the process peaked at 159.6 GiB. The 8,192-token pool used 117 MiB of
VRAM and host backing grew to 468 MiB. The explicit contiguous INT8 attention path and both
CUDA and Vulkan expert MMQ also passed their sparse-prompt or kernel comparisons. Local
integration logs are under `build/paged-bits`.

### Single-pass zero-allocation prefill and kernel fusions (2026-12-17)

On Windows WDDM, freeing and reallocating ~10 GiB of temporary activation and streamed-expert VRAM
buffers per long prompt plus growing 3.3 GiB of host-pinned QSA/CPU buffers added 1.26 s of
non-compute stalls on a single-pass 20.8K review. The Vulkan backend now:

- **Defaults `QW_MMQ` to `1`** when 32-lane `16x16x32` INT8 cooperative matrices and >= 38 KiB of
  shared memory are available (`QW_MMQ=0` disables), and auto-sizes `QW_KV_PAGES` to `32,768` on
  >= 24 GiB GPUs when `kv_bits_ <= 8`.
- **Pre-leases streamed-expert and 32K activation buffers (`lease_acts_`, `lease_stream_[0..1]`)
  in place** from the tail of the dominant expert-cache pool (`slots_[dom_k]` stored in reverse
  offset order so leasing pops a suffix without shifting surviving `where_` slot indices), compacts
  `reserve_prompt_host(32768)` to ~1.0 GiB by projecting QSA keys/queries onto compact host slices,
  and restores hot experts asynchronously on the transfer queue (`Gpu::async_copies_multi`),
  reducing `prep + give_back` overhead from `1,256 ms` to `< 1 ms` and raising the default streamed
  chunk cap to `32,768` tokens.
- **Fuses and vectorizes prompt kernels:** `dense_coop_hc_up_mix` (`dense_tile_gemm.comp` with
  `-DDIRECT_TILES -DHC_UP_MIX`) fuses hyper-connection `hc_up` with the 4-stream sigmoid mix in
  registers/shared memory (eliminating 163.6 GB of `gate_` DRAM traffic on a 20.8K prompt);
  `q4_hc_step` (`vec4`) runs on prompt prefill to fuse `combine + norm + hc_inject`;
  `dn_prompt_recurrence.comp` uses 4 columns/subgroup (384 workgroups) with strided conflict-free
  shared-memory `vec4` loads; `attention_prefill.comp` (`-DSELECTED`) skips inactive GQA rows,
  reuses `gathered` for query staging, and unrolls `PV`; `attn_k/v`, `router`, and `shared_down`
  reuse packed FP16 tiles / `dense_coop_direct_gemm`; and demand expert PCIe copies overlap
  shared-expert compute. All 166 SPIR-V modules pass `spirv-val --target-env vulkan1.3`.

In paired, interleaved fresh-process benchmarks against Strata 0.1.59 (`--prefill auto`, matched
~19.0 GiB uniform expert cache, 32,768 resident INT8 KV tokens, tail-skip off, 2 JSON-verified
runs per engine in `docs/benchmarks/flash-next-vulkan-strata-2026-12-17.csv`), Vulkan beat Strata
on `decode` (34 -> 151 tok: `112.4` vs. `75.9` decode tok/s, `1.702 s` vs. `2.454 s`), `medium`
(2,949 tok: `2,376` vs. `2,283` prefill tok/s, `1.492 s` vs. `1.637 s`), and `lookup` (9,282 tok:
`5,551` vs. `5,364` prefill tok/s, `1.930 s` vs. `2.126 s`), and reached `5,638` prefill tok/s and
`68.3` decode tok/s (`4.872 s` response vs. Strata's `4.634 s`, `23.82 s` vs. `41.47 s` cold launch
+ response, and `92.0 GiB` vs. `105.7 GiB` peak RSS) on the 20,865-token `review`, with `64/64`
top-1 agreement (`0.00157` nats mean KL overall, `0.000006` nats on `review`) on 64 teacher-forced
full-vocabulary positions.
