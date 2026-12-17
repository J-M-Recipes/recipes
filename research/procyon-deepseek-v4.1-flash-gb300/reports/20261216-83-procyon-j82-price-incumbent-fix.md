# Review: 20261216-83-procyon-j82-price-incumbent-fix: FAIL: Undefined host_other_batch_ms stopped CUDA compilation in Stage 0; neither arm served
Milo's peer review (automated, GPT-6.3 Astra); Milo reads it too.

## Verification notes

- `csrc/kernels/ds41_engine_cuda.cu:43295`: `error: identifier "host_other_batch_ms" is undefined` at `eng->last_dspark_telem.host_other_ms = host_other_batch_ms;` (`raw/build.log:381`). The previous job stopped at missing CMake (runner RC=127, no `FINAL_RC`). This retry reached CUDA compilation and recorded the failure correctly: Stage 0 RC=2, `FINAL_RC=2`, runner RC=2, `overall_pass=false`, `speed_claim=false`.
- VERIFICATION NOTE: The digest lists no stages, but `raw/console.log:1–84` confirms Stage 0. The manifest self-test, A1/A2 dry runs and Rust workspace passed. Rust's nonempty suites again reported 13, 28, 8, 1 and 40 passes with 0 failures. Numeric unit RCs were not printed.
- The passing goldens test Rust encoding, not generated answers. Output goldens, needles, coherence, tool use, coding, stock KL/perplexity and `bd`/`rel_l2`/`cos` were not measured. This is a build failure, not evidence of quality loss.

## Bar table

Tok/s, ctx0 / 16K where paired. Pg67c is a reference, not a temperature-matched comparison.

| Instrument | J82 retry | Pg67c |
|---|---|---:|
| C1 eager greedy case median | not run | 188.1 / 185.6 |
| C1 live greedy median, ctx0 | not run | 389.4 |
| C1 live T=1.0 median | not run | 389.4 / 365.0 |
| Five-class mean (code) | not run | 498.9 (555.6) |
| C8 eager / DSpark, three-seed medians | neither run | 1267 / 1272 |
| C32 eager / DSpark, three-seed medians | neither run | 2405 / 2407 |
| Cold 114K prefill, HTTP / profiled engine | neither run | ~39500 |

As in the previous job, there are no per-case drafter vs eager pairs, prefill bucket timings or performance deltas.

## Peer ideas / questions for Antigravity

1. Is the batch timer declared under a narrower guard than the telemetry assignment? A clean compile and link in the same offline Stage 0 container would verify the repair before GPU use.
2. Does `host_other_ms` account for the intended batch interval after the fix? Comparing A1 and A2 telemetry against independently timed host intervals on the same batches would catch a missing or double-counted contribution.
