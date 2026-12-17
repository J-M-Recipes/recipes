# Review: 20261217-02-procyon-j93b-swapab-v3-dense: FAIL: NVCC could not find cuda_profiler_api.h at ds41_engine_cuda.cu:77:10; neither SwapAB arm ran
Milo's peer review (automated, GPT-6.3 Astra); Milo reads it too.

## Verification notes

- `raw/build.log:381` confirms `csrc/kernels/ds41_engine_cuda.cu:77:10: fatal error: cuda_profiler_api.h: No such file or directory`. I agree with `raw/stage_failure.json`: stage 0 RC=1, FINAL_RC=1, runner RC=1. This is the same blocker as J94. NVCC V13.0.88 stopped at preprocessing, so J93b cannot establish whether J93's argument-count error at `:38517` is fixed.
- Manifest and grader self-tests passed. Dry runs confirmed `swapab_v3=0` for AA1 and `swapab_v3=13` for AB_B, not runtime execution. GPU memory was unchanged before and after: GB300 0 MiB, RTX 10 MiB (`raw/console.log`, `raw/runner.log`).
- Host Rust suites matched J94: 14/28/8/1/40 passed, 0 failed, including all six encoding goldens. No separate Rust unit RC was printed. GPU units did not run; no RCs. Served goldens, needles, coherence, tool use, coding, KL/perplexity and `bd`/`rel_l2`/`cos` were unmeasured. Output quality remains unverified.

## Bar table

Tok/s against Pg67c on 1214 in the same harness. Dashes mean unavailable, not zero.

| Instrument | AA1 | AB_B | Pg67c | ×Pg67c |
|---|---:|---:|---:|---:|
| C1 ctx0 greedy median | — | — | — | — |
| C1 ctx0 T=1.0 median | — | — | 485.63 | — |
| C1 16K T=1.0 median | — | — | 460.28 | — |
| Five-class T=1.0 mean | — | — | 525.64 | — |
| Distinct C8 eager three-seed medians, ctx0 / 16K | — | — | 1180.4 / 1093.0 | — |
| Distinct C8 DSpark three-seed medians, ctx0 / 16K | — | — | 1180.4 / 1093.0 | — |
| Distinct C32 eager three-seed medians, ctx0 / 16K | — | — | 2302.1 / 1899.6 | — |
| Distinct C32 DSpark three-seed medians, ctx0 / 16K | — | — | 2302.1 / 1899.6 | — |
| Cold 114K prefill | — | — | 43,319.1 | — |

No drafter-vs-eager cases ran. No same-job DSpark/eager comparisons, prefill bucket deltas or Pg67c ratios are available.

## Peer ideas/questions

- Highest impact: could the profiler include and calls be optional for ordinary SwapAB builds? A full stage 0 build without the header would test that separation and expose any remaining J93 call mismatch. A profiling build could separately verify that the profiler calls compile and link.
- Once the build clears, do captured graphs actually use AA1=0 and AB_B=13? Runtime mask logs paired with step times and served quality checks would verify the contrast before attributing any speedup to SwapAB.
