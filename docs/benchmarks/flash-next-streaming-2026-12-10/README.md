# Vulkan MMQ tile size on Qwen3.8-Flash-Next

## Fastest configurations on the release executable

**Long lookup**. With the release executable, a 12,288-token chunk cap gave the fastest median complete response after startup at 2.608 s, with 3,946 prompt tok/s and 63.5 generated tok/s. The 8K-cap reference took 2.726 s. For a freshly launched process, the 8,192-token chunk cap was fastest among configurations tested for this input at 22.30 s including startup, with 90.8 GiB peak process memory.

Strata automatic prefill on this input reached 4,538 prompt tok/s and a complete answer in 2.520 s after startup. Launch plus response took 42.47 s. Medians use 2 fresh correct runs.

**Source review**. With the release executable, 32,768 resident KV tokens with duplicated host experts gave the fastest median complete response after startup at 5.685 s, with 4,645 prompt tok/s and 67.1 generated tok/s. The 8K-cap reference took 5.799 s. For a freshly launched process, 32,768 resident KV tokens with duplicated host experts was fastest among configurations tested for this input at 17.86 s including startup, with 159.4 GiB peak process memory.

Strata automatic prefill on this input reached 6,002 prompt tok/s and a complete answer in 4.878 s after startup. Launch plus response took 45.02 s. Medians use 2 fresh correct runs.

The 8K and 12K labels describe caps. Vulkan balances the physical passes. For the 9,282-token lookup the 12K cap allows one 9,278-token streamed pass. For the 20,865-token review the 8K cap gives three passes of 7,168, 7,168 and 6,525 tokens. The initial formatting tokens take a separate path. On this model the Vulkan automatic policy already allows a single pass when at most 12,288 tokens remain.

On the review, moving from 8,192 to 32,768 resident KV tokens increased the fixed device KV allocation from 117 to 468 MiB and took the KV hit rate from 58.2% to 100% in the first timed run. Duplicating the host expert storage primarily shortened model startup. The single-pass review copied 64.7 GiB of expert data versus 179.1 GiB in three passes, and still took longer to prefill. Transfer volume alone does not predict the fastest chunk size.

[Throughput and response-time chart](overview.png) · [Vulkan runs](runs.csv) · [GPU kernel timings](kernels.csv)

## Kernel findings and next experiment

With the same executable and the 8K cap, selecting the 32-token kernel increased expert MMQ time from 494.5 to 508.6 ms on lookup and from 1,107.4 to 1,151.1 ms on review. The fused Q4_K gate/up accounted for most of the increase. On review it rose from 690.8 to 728.5 ms. Narrowing only the down projection changed complete-answer time from 5.799 to 5.792 s on review and from 2.726 to 2.774 s on lookup against the release baseline.

The next prefill target is the time outside the timestamped compute intervals during the one-pass review. Three physical passes recorded 3,889.7 ms of GPU intervals. One pass recorded 3,714.9 ms, yet its uninstrumented end-to-end prefill was slower. Cache restoration alone grew from about 0.17 to 0.30 s. Instrument temporary-buffer reservation, expert-cache borrowing and restoration, copy-queue activity, and synchronization on one timeline to locate the remainder. The present counters do not isolate the full difference.

For a short prompt with a long answer, the existing expert-upload marker measured 539.9 ms of 1,337.7 ms of GPU intervals. All 151 output tokens were generated without entering streamed MMQ. Expert residency and decode upload overlap are the higher-value targets for that workload.

## Reproduce the speed settings

The release command below runs the interactive engine protocol on the Windows checkout. Start it from the repository root. For the lookup use a 12,288-token chunk cap, 8,192 resident KV tokens and the shared arena. For the review set the chunk cap to 8,192, resident KV to 32,768, and the shared-arena flag to 0. The GPU-readable expert arena remains enabled in both cases.

```powershell
$env:QW_STREAM_CHUNK = "8192"
$env:QW_KV_PAGES = "32768"
$env:QW_SHARED_ARENA = "0"
$env:QW_MMQ = "1"
$env:QW_KV_BITS = "8"
$env:QW_TAIL_SKIP = "0"
.\build\Release\qwen.exe --model models/Qwen3.8-Flash-Next-GGUF/UD-Q4_K_XL --backend vulkan --expert-cache 19456 --greedy --no-think --no-stats --pipe
```

Git revision 0f606003186b600d3071992f8c992e0561c03840. All run settings are process-local. The measured release build included two extra GPU timestamp markers. Strata lookup varied from 3,936 to 5,141 prompt tok/s across the two processes with zero reused tokens and the same reported chunk. Its review repeats were within 0.3%. On lookup, Strata returned 22 visible tokens and Vulkan returned 16, with the same parsed JSON. Both engines returned 80 visible tokens on review.

## End-to-end performance

Each number is the median of two fresh processes with GPU timestamps off. Paired columns show the 64-token baseline first and the mixed 32/64-token candidate second. Response time adds engine-reported prompt and generation time. Startup is measured separately.

| Workload | Input tokens | Output tokens | Baseline prompt tok/s | Mixed prompt tok/s | Change | Decode tok/s | Response s |
|---|---:|---:|---:|---:|---:|---:|---:|
| Short input - long answer | 34 | 151 | 102.3 | 102.9 | +0.64% | 119.5 / 119.4 | 1.596 / 1.595 |
| Short lookup | 170 | 22 | 212.7 | 213.1 | +0.21% | 69.4 / 68.8 | 1.116 / 1.118 |
| Medium lookup | 2949 | 22 | 2,066.5 | 2,068.7 | +0.11% | 65.8 / 65.7 | 1.761 / 1.760 |
| Long lookup | 9282 | 16 | 3,737.6 | 3,737.2 | -0.01% | 66.0 / 65.9 | 2.726 / 2.727 |
| Source review | 20865 | 80 | 4,574.9 | 4,582.9 | +0.17% | 64.6 / 64.6 | 5.799 / 5.791 |
| Lookup - 2K chunks | 9282 | 16 | 1,831.7 | 1,833.7 | +0.11% | 64.3 / 65.5 | 5.317 / 5.307 |
| Review - 8 GiB cache | 20865 | 80 | 4,620.0 | 4,621.5 | +0.03% | 51.8 / 50.9 | 6.063 / 6.087 |
| Lookup - no host arena | 9282 | 16 | 1,512.8 | 1,558.7 | +3.03% | 44.9 / 45.4 | 6.493 / 6.308 |

## Expert streaming and host memory

The short-tile fraction counts dispatched expert table entries. One expert can contribute several entries. Explicit copies are the engine-reported host-to-device expert transfers, in GiB. CPU expert time, transfer waits and GPU time can overlap. Each process used 16 CPU expert threads.

| Workload | Main stream chunks | ≤32 entries | Peak process GiB | Explicit GiB | Wait for stream s | Cache restore s | CPU experts s |
|---|---:|---:|---:|---:|---:|---:|---:|
| Short input - long answer | no stream | — | 90.8 / 90.6 | 0.0 / 0.0 | 0.00 / 0.00 | 0.00 / 0.00 | 0.80 / 0.80 |
| Short lookup | no stream | — | 90.8 / 90.7 | 0.0 / 0.0 | 0.00 / 0.00 | 0.00 / 0.00 | 0.88 / 0.89 |
| Medium lookup | 2945 | 39.8% | 90.8 / 90.7 | 58.7 / 58.7 | 0.54 / 0.53 | 0.14 / 0.14 | 0.79 / 0.78 |
| Long lookup | 5120,4158 | 28.8% | 90.8 / 90.7 | 106.7 / 106.7 | 0.29 / 0.27 | 0.15 / 0.14 | 0.49 / 0.48 |
| Source review | 7168,7168,6525 | 21.9% | 91.8 / 91.6 | 179.1 / 179.1 | 0.08 / 0.07 | 0.17 / 0.17 | 0.81 / 0.80 |
| Lookup - 2K chunks | 2048,2048,2048,2048,1086 | 50.7% | 90.8 / 90.7 | 236.3 / 238.4 | 1.89 / 1.92 | 0.13 / 0.12 | 2.13 / 2.15 |
| Review - 8 GiB cache | 7168,7168,6525 | 21.9% | 91.8 / 91.6 | 192.8 / 192.8 | 0.23 / 0.20 | 0.05 / 0.05 | 1.26 / 1.25 |
| Lookup - no host arena | 5120,4158 | 28.8% | 87.7 / 87.5 | 117.4 / 117.4 | 3.55 / 3.46 | 0.35 / 0.34 | 4.03 / 3.88 |

## GPU kernel timings

Milliseconds from separate timestamped processes. These requests generated one token to isolate prompt work, except the long-answer case, which generated the full array. Q4_K gate and Q5_1 down are components of the total MMQ column. The 32-token column sums all short-kernel variants. A zero indicates that the path did not run or rounded below the displayed precision.

| Workload | All expert MMQ | Q4_K gate/up | Q5_1 down | 32-token MMQ only | Selected attention | DeltaNet recurrence | Post-route transfers |
|---|---:|---:|---:|---:|---:|---:|---:|
| Short input - long answer | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 |
| Short lookup | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 |
| Medium lookup | 176.9 / 186.0 | 109.5 / 123.6 | 58.5 / 53.8 | 66.3 | 37.5 / 37.0 | 40.7 / 41.7 | 0.0 / 0.0 |
| Long lookup | 487.0 / 508.6 | 299.1 / 328.6 | 163.1 / 155.4 | 131.3 | 159.4 / 162.9 | 129.7 / 129.4 | 145.4 / 141.3 |
| Source review | 1,106.1 / 1,151.1 | 674.3 / 728.5 | 375.5 / 364.7 | 217.7 | 376.8 / 379.3 | 298.4 / 300.6 | 0.0 / 0.0 |
| Lookup - 2K chunks | 639.1 / 681.2 | 402.1 / 453.1 | 206.2 / 197.8 | 312.9 | 116.5 / 118.8 | 128.3 / 131.5 | 398.7 / 400.2 |
| Review - 8 GiB cache | 1,081.7 / 1,122.7 | 658.7 / 712.5 | 365.7 / 355.9 | 213.3 | 378.7 / 381.7 | 298.1 / 300.3 | 0.0 / 0.0 |
| Lookup - no host arena | 469.4 / 489.2 | 290.3 / 315.8 | 155.8 / 149.7 | 125.0 | 155.5 / 159.7 | 128.7 / 129.2 | 0.0 / 0.0 |

| Workload | Largest measured GPU interval, ms | Second | Third |
|---|---:|---:|---:|
| Short input - long answer | decode_expert_upload (538.9) | q4_expert_q4k_swiglu (111.1) | q4_expert_q51 (74.8) |
| Short lookup | decode_expert_upload (99.5) | hc_down (27.5) | q4_gemm_coop_expert_q4k_swiglu (16.0) |
| Medium lookup | mmq_expert_q4k_swiglu_packed (77.6) | decode_expert_upload (54.8) | hc_down (52.9) |
| Long lookup | mmq_expert_q4k_swiglu_packed (238.2) | attention_coop_selected (162.9) | prompt_demand_upload (141.3) |
| Source review | mmq_expert_q4k_swiglu_packed (583.4) | attention_coop_selected (379.3) | mmq_expert_q51 (303.5) |
| Lookup - 2K chunks | prompt_demand_upload (400.2) | hc_down (248.6) | mmq_expert_q4k_swiglu_packed (238.6) |
| Review - 8 GiB cache | mmq_expert_q4k_swiglu_packed (569.0) | attention_coop_selected (381.7) | dn_prompt_recurrence (300.3) |
| Lookup - no host arena | mmq_expert_q4k_swiglu_packed (230.4) | attention_coop_selected (159.7) | dn_prompt_recurrence (129.2) |

## Repeatability and memory headroom

VRAM is total device memory used by all processes sampled every 500 ms during fully covered runs. Process RSS and available host memory are sampled every 250 ms. A dash means no complete GPU sample window. The raw rows preserve individual observations.

| Workload | Baseline prompt range | Mixed prompt range | Startup s | Minimum available host GiB | Sampled peak device GiB |
|---|---:|---:|---:|---:|---:|
| Short input - long answer | 102.0–102.6 | 102.6–103.3 | 18.9 / 18.0 | 121.1 / 121.2 | 29.5 / 29.5 |
| Short lookup | 212.4–212.9 | 212.2–214.0 | 19.0 / 18.2 | 120.1 / 120.3 | 29.1 / 29.1 |
| Medium lookup | 2,064.2–2,068.8 | 2,062.8–2,074.6 | 18.8 / 18.2 | 120.1 / 120.2 | 29.1 / 29.1 |
| Long lookup | 3,725.4–3,749.7 | 3,721.3–3,753.0 | 19.6 / 18.0 | 119.9 / 120.0 | 29.2 / 29.2 |
| Source review | 4,549.9–4,600.0 | 4,563.8–4,602.0 | 18.6 / 18.0 | 119.0 / 119.2 | 29.1 / 29.1 |
| Lookup - 2K chunks | 1,814.4–1,849.0 | 1,812.5–1,854.8 | 19.6 / 19.1 | 119.5 / 119.3 | 29.4 / 29.3 |
| Review - 8 GiB cache | 4,584.1–4,655.8 | 4,604.6–4,638.3 | 18.2 / 17.4 | 118.5 / 118.9 | 24.1 / 23.9 |
| Lookup - no host arena | 1,499.7–1,526.0 | 1,549.3–1,568.1 | 10.3 / 10.5 | 121.9 / 121.9 | 29.1 / 29.1 |

## Conditions

Windows 11, driver 610.88, Ryzen 9 9950X3D2, RTX 5090 with 32 GB VRAM, 253.7 GiB of OS-visible host RAM, Qwen3.8-Flash-Next UD-Q4_K_XL, greedy output, thinking off, INT8 paged KV with 8,192 resident tokens per layer, MMQ and route packing on, no route skipping. Default expert cache 19 GiB and stream cap 8,192. The 2K cap and 8 GiB expert-cache cases each change one setting. The no-arena case disables the GPU-readable host arena and repacks from mapped weights. Host RAM was not artificially capped. File-cache state was uncontrolled.

The short and medium lookups cut the same register around the same target record. The long lookup and source review use the original benchmark prompt IDs. The long-answer case asks for the integers 1 through 40 as a JSON array. All timed cases check the entire JSON response.

The mixed build partitions expert table entries after routing. Entries with 1–32 rows go to four 32-lane subgroups; larger entries keep the existing eight-subgroup kernel. Both expert products retain the same activation quantization, routing weights, packed row indices and arithmetic. The short shader still loads all 64 output rows of weights. Its declared shared storage falls from 38 to 29 KiB for the packed gate/up product and from 28 to 19 KiB for the down product. The mixed path can issue two dispatches per product and layer. This experiment targets streamed Vulkan MMQ with packed activations.

Per-run metrics and kernel timings are available in [runs.csv](runs.csv) and [kernels.csv](kernels.csv).


## Speed-first settings

Cold time combines ready time and engine response time. It excludes application transport, tokenization outside the engine and shutdown. The 32K cap means the backend may use up to 32,768 tokens per pass, subject to its device allocation limit. The resident-KV case requests 32,768 resident tokens per layer. The duplicated host-experts case sets QW_SHARED_ARENA=0 while keeping the GPU-readable expert arena enabled.

| Workload and configuration | Tile width | Runs | Actual main chunks | Prompt tok/s | Decode tok/s | Response s | Ready s | Cold s | Peak process GiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Long lookup | 64 | 2 | 5120,4158 | 3,737.6 | 66.0 | 2.726 | 19.6 | 22.30 | 90.8 |
| Long lookup | 32/64 | 2 | 5120,4158 | 3,737.2 | 65.9 | 2.727 | 18.0 | 20.72 | 90.7 |
| Lookup, cap 12K | 64 | 2 | 9278 | 3,945.9 | 63.5 | 2.608 | 19.8 | 22.41 | 92.3 |
| Lookup, cap 12K | 32/64 | 4 | 9278 | 4,155.0 | 65.1 | 2.479 | 19.4 | 21.92 | 91.1 |
| Lookup, cap 12K | 64, experimental build | 2 | 9278 | 4,203.4 | 65.4 | 2.453 | 18.7 | 21.14 | 91.1 |
| Source review | 64 | 2 | 7168,7168,6525 | 4,574.9 | 64.6 | 5.799 | 18.6 | 24.44 | 91.8 |
| Source review | 32/64 | 2 | 7168,7168,6525 | 4,582.9 | 64.6 | 5.791 | 18.0 | 23.77 | 91.6 |
| Review, cap 32K | 64 | 2 | 20861 | 4,133.2 | 65.7 | 6.266 | 19.0 | 25.28 | 94.3 |
| Review, cap 12K | 64 | 2 | 11264,9597 | 4,507.6 | 64.7 | 5.865 | 18.9 | 24.78 | 92.5 |
| Review, resident KV | 64 | 2 | 7168,7168,6525 | 4,619.9 | 66.9 | 5.712 | 19.4 | 25.15 | 91.8 |
| Review, resident KV | 32/64 | 2 | 7168,7168,6525 | 4,620.7 | 66.1 | 5.726 | 19.3 | 25.01 | 91.6 |
| Review, duplicated host experts | 64 | 2 | 7168,7168,6525 | 4,567.2 | 64.3 | 5.814 | 12.5 | 18.36 | 159.4 |
| Review, resident KV and duplicated host experts | 64 | 2 | 7168,7168,6525 | 4,645.4 | 67.1 | 5.685 | 12.2 | 17.86 | 159.4 |

## Three passes versus one on the source review

Single-token GPU profiles use the same 64-token kernels in both rows. Stream and cache-restore times come from the uninstrumented full-answer runs. GPU intervals cover commands on the timestamped queue and may overlap host work.

| Configuration | Streamed tokens in each pass | Expert copies GiB | Wait s | GPU intervals ms | Expert MMQ ms | Selected attention ms | DeltaNet recurrence ms | Restore cache s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Source review | 7168,7168,6525 | 179.1 | 0.08 | 3,889.7 | 1,106.1 | 376.8 | 298.4 | 0.17 |
| Review, cap 32K | 20861 | 64.7 | 0.00 | 3,714.9 | 991.9 | 379.8 | 289.8 | 0.30 |

## Generation profile

The full-response timestamp runs include prompt processing and decoding. The decode_expert_upload timer covers uploads outside the streamed path, including short prefill as well as decode. It measures the compute queue. The profiler synchronizes submissions and can change CPU/GPU expert placement; use the uninstrumented runs for production throughput.

| Workload | Variant | Generated tokens | GPU intervals ms | Non-streamed expert uploads ms | Expert MMQ ms | CPU expert time s |
|---|---:|---:|---:|---:|---:|---:|
| Short input - long answer | base | 151 | 1,337.7 | 539.9 | 0.0 | 1.14 |
| Short input - long answer | mixed | 151 | 1,340.6 | 538.9 | 0.0 | 1.13 |
| Source review | base | 80 | 4,972.8 | 684.3 | 1,108.8 | 2.36 |
| Source review | mixed | 80 | 5,010.5 | 684.2 | 1,145.0 | 2.39 |

## Same-binary control

The control uses the experimental executable with 32-token selection disabled. The baseline is the pre-experiment executable; the mixed variant enables the new kernels. The down-only variant keeps the 64-token gate/up kernel for every entry.

| Workload | Variant | All MMQ ms | Q4_K gate/up ms | Q5_1 down ms | GPU intervals ms |
|---|---:|---:|---:|---:|---:|
| lookup | base | 487.0 | 299.1 | 163.1 | 1,911.2 |
| lookup | control | 494.5 | 314.1 | 157.1 | 1,928.6 |
| lookup | mixed | 508.6 | 328.6 | 155.4 | 1,939.8 |
| lookup | down | 498.4 | 320.2 | 154.6 | 1,928.8 |
| review | base | 1,106.1 | 674.3 | 375.5 | 3,889.7 |
| review | control | 1,107.4 | 690.8 | 360.4 | 3,890.9 |
| review | mixed | 1,151.1 | 728.5 | 364.7 | 3,942.5 |
| review | down | 1,133.3 | 712.3 | 363.1 | 3,912.6 |

### Single-pass lookup, interleaved same-binary check

The original two series for the single-pass lookup ran in separate groups and had overlapping ranges. These extra trials used the same executable with the flag off, on, on and off.

| Pair | 64 tok/s | Mixed tok/s | Mixed change | 64 response s | Mixed response s |
|---|---:|---:|---:|---:|---:|
| 1 | 4,206.5 | 4,139.1 | -1.60% | 2.448 | 2.487 |
| 2 | 4,200.4 | 4,170.9 | -0.70% | 2.457 | 2.472 |

## Selective tile sizes

| Workload | Variant | Prompt tok/s | Decode tok/s | Response s | Peak process GiB |
|---|---:|---:|---:|---:|---:|
| Long lookup | base | 3,737.6 | 66.0 | 2.726 | 90.8 |
| Long lookup | mixed | 3,737.2 | 65.9 | 2.727 | 90.7 |
| Long lookup | down | 3,666.9 | 66.0 | 2.774 | 90.7 |
| Source review | base | 4,574.9 | 64.6 | 5.799 | 91.8 |
| Source review | mixed | 4,582.9 | 64.6 | 5.791 | 91.6 |
| Source review | down | 4,594.4 | 64.0 | 5.792 | 91.6 |

## Strata speed-first reference

Individual runs are recorded in [strata.csv](strata.csv).

Fresh Strata 0.1.59 processes on identical formatted prompt IDs. Automatic chunking was enabled with a 32,768-token KV residency target, an 18.91 GiB expert cache, resident experts and the PLE table in host RAM. The decode column counts visible output tokens and excludes the final stop token. The engines used their own speculative decoders.

| Run | Input tokens | Strata reported chunk | Prompt tok/s | Decode tok/s | Response s | Ready s | Peak process GiB | Correct answer |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| lookup-strata-auto | 9282 | 9275 | 3,935.7 | 47.7 | 2.820 | 40.4 | 105.7 | True |
| lookup-strata-auto2 | 9282 | 9275 | 5,140.7 | 53.1 | 2.220 | 39.5 | 105.7 | True |
| review-strata-auto | 20865 | 20858 | 5,993.8 | 57.2 | 4.881 | 41.2 | 105.8 | True |
| review-strata-auto2 | 20865 | 20858 | 6,010.2 | 57.0 | 4.875 | 39.1 | 105.8 | True |

## Answer quality

60 of 60 complete answers matched the expected JSON. The one-output-token profiles measure timing only.

Teacher-forced scoring compared 32 full-vocabulary distributions per real prompt using the same executable, an 8 GiB expert cache, a fixed VRAM limit, a fixed direct-transfer fraction and drafting disabled.

    retrieval 9305 32 32 mean_KL 6.841316345516758e-08 max_logit_delta 0.9386169910430908 bitwise False
    review 20946 32 32 mean_KL 0.0 max_logit_delta 0.0 bitwise True

The small test model also exercised an all-short route table, a full-only table and mixed tables. The 32-token prototype was evaluated locally. The release executable uses the 64-token kernel.
