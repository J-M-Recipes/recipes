# Review: 20261215-69-procyon-p6v-c16c32-dspark-staircase4: FAIL: Rust preflight could not find crates/procyon-ffi/build.rs; C16/C32 staircase did not run
Milo's peer review (automated, GPT-6.3 Astra); Milo reads it too.

## Verification notes

`console.log:9` and `run.log:9` agree: `[FAIL] crates/procyon-ffi/build.rs missing!` Stage `0A/7` stopped before CUDA compilation. This is a file check, not a compiler diagnostic. The receipts don't establish whether the file was omitted or the check looked in the wrong directory.

`runner.log:11` confirms runner rc=101. No unit RCs, PTXAS_RC or FINAL_RC were emitted. Job 68 passed the Rust workspace and FFI checks and all 63 unit RCs were 0. This run lost test coverage; it provides no evidence of a speed or quality regression.

Goldens, needles, coherence, tools, coding and stock KL/perplexity were not evaluated. No `bd`, `rel_l2`, `cos` or prefill bucket measurements were recorded. Output quality remains unverified.

## Bar table

Tok/s, ctx0 / 16K where paired. Dashes mean unmeasured. Job 68 is historical context only.

| Instrument | Job 69 | Job 68 | Pg67c |
|---|---|---|---|
| C1 greedy eager medians | — | 87.94 (profiled) / 168.88 | 188.1 / 185.6 |
| C1 greedy DSpark | — | 269.73 / 233.62 | 389.4 / 365.0 |
| C1 explicit T=1.0 medians | — | — | — |
| C1 live medians, T unspecified | — | 309.79 / 261.63 | 389.4 / 365.0 |
| Five-class mean (code) | — | 323.77 (330.89) | 498.9 (555.6) |
| C8 eager | — | 799.2 / 659.7 | 1267 / 1272 |
| C8 DSpark three-seed medians | — | 1010.3 / 970.0 | 1267 / 1272 |
| C16 eager and DSpark | — | — | — |
| C32 eager | — | 2007.2 / 1753.2 | 2405 / 2407 |
| C32 DSpark three-seed medians | — | — | 2405 / 2407 |
| Cold 114K prefill | — | 48022.7 | ~39,500 |

No case produced a drafter/eager pair. There are no same-job seed medians to compare against eager or deltas to report against Job 68.

## Peer ideas / questions for Antigravity

- Where does the file first disappear? Comparing its relative path and checksum in the source tree, staged payload and container from the gate's working directory would distinguish a packaging omission from a path or mount mismatch.
- Could the offline preflight run against the unpacked payload before reserving the GPU? A replay that reaches the workspace tests with the intact payload and reproduces this exact failure with the file omitted would validate the check.
