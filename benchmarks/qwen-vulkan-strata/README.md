# Qwen Vulkan versus Strata on the RTX 4090

Strata 0.1.50 finished first on four of five workloads. Vulkan won the short JSON extraction. On the 24,093-token code review, Vulkan finished in 53.60 seconds and Strata in 35.44 seconds. Both engines used Qwen3.8-Flash-Next UD-Q4_K_XL on the same RTX 4090 and Ryzen 9 9950X3D.

## Timing results

Each entry is the median of three fresh-process runs. Request time includes prompt processing and generation. The last column includes engine startup and shutdown. Paired values show Vulkan / Strata.

| Workload | Input tokens | Output tokens | Input tok/s | Output tok/s | Request (s) | Whole process (s) |
|---|---:|---:|---:|---:|---:|---:|
| Meeting JSON | 47 | 26 / 32 | 60 / 58 | 43.9 / 35.0 | 1.37 / 1.72 | 26.68 / 23.67 |
| CSV parser | 43 | 400 / 400 | 71 / 65 | 52.5 / 61.1 | 8.25 / 7.21 | 32.82 / 28.97 |
| Register lookup | 4,548 | 22 / 23 | 965 / 1,235 | 46.1 / 41.0 | 5.19 / 4.24 | 29.84 / 26.24 |
| Register lookup | 9,282 | 22 / 17 | 982 / 1,117 | 39.5 / 41.7 | 10.02 / 8.72 | 34.80 / 30.87 |
| SoccerRanking code review | 24,093 | 1,116 / 1,074 | 887 / 1,419 | 42.2 / 57.0 | 53.60 / 35.44 | 78.94 / 57.45 |

The code-review request ranged from 53.31 to 54.33 s on Vulkan and 34.79 to 36.71 s on Strata. Median prompt time was 27.16 / 16.97 s and median generation time was 26.43 / 18.50 s. An earlier pair of optimized Vulkan runs on the same prompt reached 1,062–1,064 input tok/s. The three runs here reached 880–892 input tok/s with the same executable, prompt and starting expert profile. The cause of the between-session variation remains open. All 30 observations, per-phase ranges, prompt and executable hashes, and output checks are in [results.json](results.json).

## Profiling and correctness

A separate run on each engine processed the review prompt and stopped after one generated token. DeltaNet had the largest observed difference among the following GPU regions. The engines use slightly different timer boundaries. The recurrence row is included in DeltaNet.

| GPU region | Vulkan (s) | Strata (s) |
|---|---:|---:|
| DeltaNet including projections, packing, gates and recurrence | 9.843 | 2.659 |
| DeltaNet recurrence alone | 1.668 | 0.966 |
| Attention over prompt history | 1.967 | 1.074 |
| Sparse index projections and selection | 0.488 | 0.217 |

During the sampled prompt intervals Vulkan averaged 1.01 CPU core-equivalents and 83.7% adapter utilization. Strata averaged 1.82 and 93.4%. CPU core-equivalents divide process CPU seconds by elapsed time. Adapter utilization includes desktop activity. These samples establish concurrent host and GPU activity at that resolution. They cannot assign the remaining delay to scheduling or to either graphics API. The [diagnostic logs](diagnostics/) include the region timings and a separate generation profile. A CPU build overlapped part of the generation diagnostic after the 30 timed runs finished.

Both engines returned the expected JSON keys, values and types in all 18 extraction and lookup runs. All six reviews had six numbered sections and stayed within 650 words. Vulkan produced one distinct review across three runs and Strata produced two. The parser test used a 400-token output cap to measure generation at equal length. It did not score a complete implementation.

The [integrated optimization commit](https://github.com/folgerwang/SiCode/commit/adc55ed3fb74bfa46bd4c082b850226181064a62) reproduced the benchmarked Vulkan review byte for byte in a separate run. On the integrated build, a one-token-output replay reached 688.6 input tok/s with GPU sparse attention disabled and 1,175.3 tok/s with it enabled, one run per setting. Both sparse parity checks passed. Three 90-token comparisons reached or exceeded the strict 0.002 top-five logit tolerance on both upstream and the integrated build, with identical recorded top-five scores for those inputs.

## Replay the measurements

The original system ran Windows with NVIDIA driver 616.56, 24,564 MiB reported VRAM and 189.6 GiB physical RAM. The benchmark ran one engine at a time, reset its expert profile before each request, alternated engine order and kept the OS file cache available. Vulkan used 12 CPU threads, FP16 KV, three draft tokens and an 11 GiB expert cache. Strata used 15 pool workers plus the host thread, INT8 KV, up to four speculative tokens and approximately 11 GiB of expert cache. Both used their native model and draft-head representations. The [runner](replay.py) contains the engine arguments and timing parsers.

From this directory, run the following PowerShell command with Python 3 and nvidia-smi available. Substitute the local engine, model and repository paths. Use a new output directory on the same volume as the weight shards so the runner can hard-link them and reset a private copy of the expert profile.

```powershell
python replay.py `
  --vulkan 'C:/engines/qwen.exe' --strata 'C:/engines/strata.exe' `
  --weights 'D:/models/Qwen3.8-Flash-Next/UD-Q4_K_XL' `
  --vulkan-mtp 'D:/models/Qwen3.8-Flash-Next/mtp.gguf' `
  --strata-pack 'D:/models/strata-udq4' --strata-mtp 'D:/models/mtp/rt' `
  --soccer-repo 'D:/work/SoccerRanking' --output 'D:/benchmarks/qwen-run-01'
```

The [fixtures](prompts/) include the two synthetic registers, the short prompts, and the review task and source-range manifest. The runner reconstructs the review from a local SoccerRanking checkout and checks the final prompt SHA-256 before benchmarking. To run the four bundled workloads alone, pass `--cases extract code lookup4k lookup9k` and omit `--soccer-repo`. Use `--repetitions 1` for a smoke run. Each invocation writes per-request timings, engine logs and outputs to the selected output directory. The [starting expert profiles](profiles/) match the recorded runs.
