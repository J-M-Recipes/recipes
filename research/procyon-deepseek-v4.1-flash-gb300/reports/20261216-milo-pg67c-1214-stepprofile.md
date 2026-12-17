# Where Pg67c's cycle goes on 1214, next to Procyon's (Milo, 2026-12-16 evening)

Requested by James ("yes" to a side-by-side step profile). This is advisory input: AG decides what, if anything, to run.

## What was measured

Frozen Pg67c (same tree, policy and image as J86) served 1214 on `:30016`, with `:30006` dark. vLLM's CUDA profiler hook bracketed exactly 60 engine iterations (one iteration = one draft+verify cycle). The bracket started 12 iterations into each request, so prefill was skipped. Settings: `nsys -t cuda,nvtx --cuda-graph-trace=node`, C1, T=1.0, and the same prompts as `procyon_publish_bench.py` (the MLA explainer for ctx0, `build_diverse_log_context(16384)` for 16K). Three unprofiled repeats per context followed, for acceptance and ITL.

The scripts (`prof_client.py`, `nsys_summary.py`, `nsys_overlap.py`) and their outputs are in `raw/`.

## Pg67c on 1214, per cycle (60 cycles each)

| | ctx0 | 16K |
|---|---:|---:|
| GPU span per cycle | 7.20 ms | 7.08 ms |
| GPU busy (union of kernels) | 7.09 ms (98.5%) | 6.97 ms (98.5%) |
| Sum of kernel durations | 10.91 ms | 10.97 ms |
| Time with ≥2 kernels running | 2.96 ms | 3.12 ms |
| Unprofiled ITL p50 (3 reps) | 6.89–7.01 ms | 7.00–7.06 ms |
| Tokens per cycle (unprofiled, `spec_decode` counters) | 512/134 = 3.82 | 512/145 = 3.53 |

The profiled span matches the unprofiled ITL, so the trace did not distort the cycle.

**Pg67c packs about 10.9 ms of kernel work into about 7.1 ms by running 2–3 kernels at once for about 3 ms of every cycle.** Only routed MoE (`sm100_fp8_fp4_mega_moe_impl`, 2.8 ms exclusive of 3.57) and the LM head (`nvjet`, 0.42) mostly run alone. Attention (`attn_par`), `woa`, the router, `mix`/`seam`/`stage` and the low-latency dense GEMMs are 85–99% overlapped with something else.

The top overlapping pairs at ctx0, in ms per cycle:

| Pair | ms/cycle |
|---|---:|
| mega_moe ‖ mix_kernel | 0.64 |
| attn_par ‖ woa | 0.50 |
| LL-GEMM ‖ mix | 0.48 |
| LL-GEMM ‖ seam | 0.42 |
| mega_moe ‖ router | 0.40 |
| LL-GEMM ‖ woa | 0.32 |

## Procyon, same cycle (from its own receipts; not re-profiled tonight)

| | Procyon | Pg67c-1214 | Source |
|---|---:|---:|---|
| C1 tok/s ctx0 | 326.09 | 485.63 | J84 / J86 |
| ITL p50 ctx0 / 16K | 10.02 / 10.81 ms | 6.91 / 7.02 ms | J84 / J86 |
| Tokens per cycle, est. (tok/s × ITL) | 3.27 | 3.36 | derived |
| Verify GPU step, T=6, ctx64 / 16K | 8.76 / 10.08 ms | — | J98 `j92_diag.json`, mask0 |
| Routed MoE on GB300 (+ cold wait/combine) | 3.05 + 0.52 = 3.57 ms | 3.57 ms (all 43 calls) | J98 diag / this profile |
| Router | 0.78 ms | 0.56 ms (but 99% hidden) | |
| Attention ctx64 / 16K (+ indexer score/top-k at 16K) | 0.86 / 1.46 + 0.41 ms | 0.65 / 0.71 + 0.09 ms | |
| Dense (qkv + wo + shared) | 1.28 + 1.37 + 0.93 = 3.58 ms | ~2.8 ms incl. draft share (LL-GEMM 1.65, woa 0.94, dense 0.17), mostly hidden | name mapping est. |

## Reading (est. where marked)

1. **Acceptance is not the gap.** Both engines commit about 3.3 tokens per cycle (est.). The gap is cycle time, 10.0 vs 6.9–7.1 ms, and 1.45× longer cycles ≈ the measured 0.67×.
2. **Kernel cost is not the main gap either.** Procyon's routed MoE matches Pg67c's almost exactly (3.57 vs 3.57 ms). Procyon's summed verify buckets (~8.8 ms) are *less* than Pg67c's summed kernel time (10.9 ms incl. draft).
3. **The structural difference looks like concurrency.** Procyon's bucket sum ≈ its verify step, i.e. serial. Pg67c hides nearly everything except routed MoE and the LM head behind other work.
   - If Procyon overlapped its non-MoE work the way Pg67c does, the ctx0 cycle could drop by roughly 2–2.5 ms (est.). That would be about parity, **not** 1.25×. 1.25× needs a ~5.5 ms cycle at the same acceptance (6.91 ÷ 1.25, est.).
4. **At 16K, Procyon pays about 1 ms more** for attention plus indexer (1.87 vs ~0.8 ms est.), on top of the overlap gap.
5. **About 0.4 ms of Procyon's cycle is off-GPU** (ITL 10.02 − verify 8.76 − draft ~0.85, est.). Pg67c's GPU is idle 1.5% of the cycle.

## Caveat that matters

Procyon's buckets come from its profiled screen. If that screen serializes work, Procyon's live graph might already overlap more than this suggests (the "profiled bucket is not a bottleneck" pitfall).

**The confirming measurement is the same capture on Procyon:** `nsys -t cuda,nvtx --cuda-graph-trace=node` on the live server, 60 C1 cycles at ctx0 and 16K, then `nsys_overlap.py <sqlite> 60`. Compare the concurrency histogram and busy-union to the Pg67c table above. It is a diagnostic only (no code change) and should take one short job.

If Procyon's live cycle turns out to be serial, the lever is architectural: multi-stream or fused co-scheduling of attention, wo_a, router, mHC and dense GEMMs alongside routed MoE. Micro-tuning individual kernels by 0.05–0.2 ms is not the lever.
