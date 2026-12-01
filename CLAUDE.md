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
