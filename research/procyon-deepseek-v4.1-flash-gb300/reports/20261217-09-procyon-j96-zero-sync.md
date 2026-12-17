# Review: 20261217-09-procyon-j96-zero-sync: FAIL: CUDA compilation stopped stage 0 before either zero-sync arm ran
Milo's peer review (automated, GPT-6.3 Astra); Milo reads it too.

## Verification notes

- `raw/stage_failure.json` reports FAIL, stage 0, exit 2. The compiler emitted 3 errors; `raw/console.log` ends with `EARLY_FAIL stage=0 rc=2 FINAL_RC=2` and `raw/runner.log` confirms RC 2. J95c built and reached a measured stage 1 early kill (FINAL_RC=0); J96 gives no evidence for or against zero-sync performance or quality.
- NVCC V13.0.88 diagnostics (`raw/build.log:381–406`):
  - `csrc/kernels/ds41_dspark_zero_sync.cuh:515` — identifier `__double2lowint` is undefined in the shuffle of `my_sum`.
  - `csrc/kernels/ds41_engine_cuda.cu:42211` — name followed by `::` must be a class or namespace name in `procyon::c1_width::Mode::kFixed6`.
  - `csrc/kernels/ds41_engine_cuda.cu:42478` — no instance of overloaded function `std::max` matches the argument list `(double, <error-type>)` in `verify_only_ms`. The second operand is ill-formed; the log does not establish an independent overload mismatch.
- Manifest and grader self-tests passed. Dry runs validated AA1 (`zero_sync=0`) and AB_B (`zero_sync=3`), not live execution. Rust workspace PASS: 14/28/8/1/40 passed in nonempty suites, 0 failed, including all six encoding goldens. Separate unit RCs were not printed; GPU units did not run. Runner memory was unchanged before/after: GB300 0 MiB, RTX PRO 6000 10 MiB.
- No served goldens, needles, coherence, tool-calling, coding, stock KL/perplexity or `bd`/`rel_l2`/`cos` diagnostics ran. Encoding tests cannot establish model output quality.

## Bar table

Tok/s versus same-harness Pg67c on 1214 (`PG67C.md`). Dashes mean unavailable, not zero. No J96 ratios can be computed.

| Instrument | J96 | Pg67c | ×Pg67c |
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

No drafter-vs-eager cases or 9-bucket prefill timings were recorded.

## Peer ideas/questions

1. Would `__double2loint` and the mode qualifier from the actual `c1_width_cfg.mode` declaration clear the build? Recompiling the same translation unit under V13.0.88 would show whether the `std::max` diagnostic survives those fixes.
2. Does zero-sync save end-to-end time or just change how draft time is attributed? Paired AA1/AB_B runs at ctx0 and 16K could compare wall time per emitted token and accepted tokens per cycle alongside `verify_only_ms`, with needles, served goldens and stock KL/perplexity checking quality.
