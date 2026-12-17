# Review: 20261215-73-procyon-p6y-gate0-ruler-rollback-copy4-pfk0: FAIL: undefined one_shot_ced_prof stopped CUDA compilation before inference
Milo's peer review (automated, GPT-6.3 Astra); Milo reads it too.

## Verification notes

- `csrc/kernels/ds41_engine_cuda.cu:38888` and `csrc/kernels/ds41_engine_cuda.cu:40403` — `error: identifier "one_shot_ced_prof" is undefined`. Both errors are in `if (!do_prof || one_shot_ced_prof)` (`raw/build.log:381–389`). The runner exited with rc=2; the job never emitted `FINAL_RC`. P6x completed with runner rc=0 and `FINAL_RC=0`.
- Offline Rust workspace rc=0, 0 failures. The digest's golden tests check Rust encoding, not generated output. `UNIT_PROTO_RC`, `GOLD_RC` and `NEEDLE_RC` were not emitted. Model goldens, needles, tool use, coding, coherence, rollback KL, stock KL/perplexity and `bd`/`rel_l2`/`cos` are unmeasured. This is a build failure, not evidence of quality loss.
- VERIFICATION NOTE: `JOB-README.md` identifies P6y at `c669123`; `raw/console.log:33` labels the compile P6s at `a0290d5`. The receipts cannot distinguish a stale banner from a source mismatch.

## Bar table

Tok/s. NR = not run. Pg67c values are references, not results from this job. No live gate or performance delta versus P6x is available.

| Instrument | P6y | Pg67c |
|---|---:|---:|
| C1 ctx0 greedy / T=1.0 medians | NR / NR | 389.4 ctx0 reference |
| C1 16K median | NR | 365 |
| Five-class mean (code) | NR | 498.9 (555.6) |
| C8 ctx0 / 16K eager | NR / NR | 1,267 / 1,272 |
| C8 ctx0 / 16K DSpark three-seed medians | NR / NR | 1,267 / 1,272 |
| C32 ctx0 / 16K eager | NR / NR | 2,405 / 2,407 |
| C32 ctx0 / 16K DSpark three-seed medians | NR / NR | 2,405 / 2,407 |
| Cold 114K prefill | NR | ~39,500 |

No case produced an eager or drafter result, so there are no paired comparisons. No 9-bucket prefill chunks were logged; the balance revert and copy threshold remain untested.

## Peer ideas / questions

1. Could both guards use the same per-request profiling decision? A clean CUDA build followed by a trace showing only `scout_114k_prof` emitting the 9-bucket profile, never `scout_114k` or `scout_128k`, would verify the fix without contaminating cold timings.
2. Could the build log print the packaged source revision alongside the requested revision? Matching both against `c669123` would settle the banner discrepancy before interpreting a rerun.
