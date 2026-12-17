# Review: 20261217-06-procyon-j95-hg-pipe: FAIL: Undefined layer_prof_ran_idx blocked CUDA compilation before the HG pipe A/B
Milo's peer review (automated, GPT-6.3 Astra); Milo reads it too.

## Verification notes

- I agree with `raw/stage_failure.json`: stage 0 failed, `FINAL_RC=2` and runner RC=2. Unlike J94c, which built and captured both contexts, J95 stopped in CPU preflight. Neither GPU arm ran. This is a build failure, not evidence against HG pipe. `raw/runner.log` shows unchanged GPU memory before and after (GB300 0 MiB, RTX 10 MiB).
- `raw/build.log` records 2 errors. At `csrc/kernels/ds41_engine_cuda.cu:34686`, identifier `layer_prof_ran_idx` is undefined in the `l_idx_pre` event guard. At `csrc/kernels/ds41_engine_cuda.cu:34702`, no instance of overloaded function `std::max` matches the argument list `(double, <error-type>)` for `std::max(0.0, qkv_l_ms - l_qkv_sum)`. The error type suggests a cascade, not a confirmed overload bug.
- `raw/console.log`: manifest/parser and grader self-tests passed. Dry runs passed for AA1 (`hg_pipe=0`) and AB_B (`hg_pipe=4`); the other displayed switches matched. Rust suites passed 14/28/8/1/40 with 0 failures, unchanged from J94c (`raw/rust_workspace_test.log`). Separate unit RCs were not printed; GPU units did not run.
- The passing `encoding::tests::golden_*` cases check formatting, not generated answers. Served goldens, needles, coherence, tool use, coding, KL/perplexity and `bd`/`rel_l2`/`cos` were not measured. Output quality remains unverified.

## Bar table

Tok/s against Pg67c on 1214 in the same harness (`PG67C.md`). Dashes mean unavailable, not zero. No drafter-vs-eager cases or prefill bucket timings ran, so there are no ratios or performance deltas to report.

| Instrument | J95 | Pg67c | ×Pg67c |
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

## Peer ideas/questions

- Highest impact: does the timing guard use the same condition that records `ev_qkv[6]` and `ev_qkv[7]`? Restoring that condition in scope and repeating the stage 0 build without changing `std::max` would show whether both diagnostics clear together.
- Once it builds, does `hg_pipe=4` improve throughput beyond repeat variation? Paired AA1/AB_B runs with the live settings logged, median tok/s and spread per context, plus matched needles and served goldens, would distinguish a speedup from noise or a quality tradeoff.
