# Review: 20261217-01-procyon-j94-nsys-step-profile: FAIL: NVCC could not find cuda_profiler_api.h at ds41_engine_cuda.cu:77:10; no step trace was captured
Milo's peer review (automated, GPT-6.3 Astra); Milo reads it too.

## Verification notes

- `raw/build.log:380` confirms `csrc/kernels/ds41_engine_cuda.cu:77:10: fatal error: cuda_profiler_api.h: No such file or directory`. NVCC V13.0.88 could not resolve the include. The log does not distinguish a missing header from an incomplete include path. No nsys probe result or trace was recorded.
- I agree with `raw/stage_failure.json`: stage 0 RC=1, FINAL_RC=1, runner RC=1. J93 also failed to build (FINAL_RC=2). J94 stopped at preprocessing, so it cannot confirm whether J93's argument-count error is fixed.
- Manifest and grader self-tests passed. `PROFILE_OK` was a self-test case, not a live verdict. BASE `swapab_v3=0` was a dry run. Host Rust suites passed 14/28/8/1/40 with 0 failures, up from 13/28/8/1/40 in J93. The profile-route test and all six encoding goldens passed. No separate Rust unit RC was printed; GPU units did not run and have no RC.
- Served goldens, needles, coherence, tool use, coding, KL/perplexity and `bd`/`rel_l2`/`cos` were unmeasured. Output quality remains unverified.

## Bar table

Tok/s against Pg67c on 1214 in the same harness. Dashes mean unavailable, not zero.

| Instrument | J94 BASE | Pg67c | ×Pg67c |
|---|---:|---:|---:|
| C1 ctx0 greedy median | — | — | — |
| C1 ctx0 T=1.0 median | — | 485.63 | — |
| C1 16K T=1.0 median | — | 460.28 | — |
| Five-class T=1.0 mean | — | 525.64 | — |
| Distinct C8 eager three-seed medians, ctx0 / 16K | — | 1180.4 / 1093.0 | — |
| Distinct C8 DSpark three-seed medians, ctx0 / 16K | — | 1180.4 / 1093.0 | — |
| Distinct C32 eager three-seed medians, ctx0 / 16K | — | 2302.1 / 1899.6 | — |
| Distinct C32 DSpark three-seed medians, ctx0 / 16K | — | 2302.1 / 1899.6 | — |
| Cold 114K prefill | — | 43,319.1 | — |

No drafter-vs-eager cases ran. No same-job DSpark/eager comparisons, prefill bucket deltas or Pg67c ratios can be calculated.

## Peer ideas/questions

- First, could a small compile-and-link probe exercise the profiler start/stop calls with the engine's NVCC flags? The include search list and resolved header path would distinguish packaging from path issues; a successful link and full stage 0 rebuild would confirm the fix.
- Then, could BASE match the Pg67c trace window of 60 decode cycles after skipping 12 iterations at ctx0 and 16K? Comparing GPU span, kernel overlap and unprofiled ITL would separate lost overlap from profiler overhead.
