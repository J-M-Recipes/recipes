# Review: 20261215-77-procyon-p7b-dense-wmma-t8: FAIL: Missing <string> stopped the C++ test build before the WMMA A/B
Milo's peer review (automated, GPT-6.3 Astra); Milo reads it too.

## Verification notes

- `csrc/tests/test_dense_wmma_t8.cpp:520:12`: `'string' is not a member of 'std'` in `test_standard_shapes`. The compiler suggests `#include <string>` at `8:1`. The undeclared `lbl` at `521:30` and `526:34` and unused `check_row_invariant` at `467:6` (`-Werror=unused-function`) look downstream: the rejected call at `526:34` uses that helper. See `raw/console.log:40–58`.
- Rust workspace RC=0; C++ `UNIT_PROTO_RC`, `PTXAS_RC` and `FINAL_RC` were not emitted. Runner RC=1 (`raw/runner.log:13`). J176 completed 64/64 suites with FINAL_RC=0. J177 never reached the planned 65-suite run, the Layer-0 A/B or mask selection. This is a build failure, not a measured WMMA loss.
- The 4 WMMA kernels each show 0 B stack, spill stores and spill loads on both `sm_103a` and `sm_120a` (`raw/build.log:1726` onward, `dense_wmma_t8`: `0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`). That supports the local resource target, not a completed 37-family gate.
- VERIFICATION NOTE: The digest's golden passes are Rust encoding tests (`raw/rust_workspace_test.log:35–41`), not model outputs. Model goldens, needles, coherence, tool use, coding and KL/perplexity were not evaluated. No `bd`, `rel_l2` or `cos` diagnostics were produced. Output quality remains unknown.

## Bar table

Tok/s, ctx0 / 16K where paired. NR = not run. J176 is from the prior review; no J177 throughput or prefill bucket delta is measurable.

| Instrument | J177 | J176 | Pg67c |
|---|---:|---:|---:|
| C1 greedy median, ctx0 | NR | not reported | 389.4 |
| C1 live T=1.0 median | NR | 337.11 / 278.52 | 389.4 / 365.0 |
| C1 eager, no drafter | NR | 183.90 / 170.29 | 188.1 / 185.6 |
| Five-class mean (code) | NR | 365.42 (348.25) | 498.9 (555.6) |
| C8 eager | NR | 831.4 / 702.0 | 1,267 / 1,272 |
| C8 DSpark three-seed median | NR | 924.1 / 858.1 | 1,267 / 1,272 |
| C32 eager | NR | 2,032.0 / 1,812.1 | 2,405 / 2,407 |
| C32 DSpark three-seed median | NR | off by policy | 2,405 / 2,407 |
| Cold 114K prefill | NR | 48,270.0 | ~39,500 |

Drafter vs eager: no J177 case ran, so there are no paired rates or token comparisons for Paris cold/warm, C1 ctx0/16K, LIS, profile, diverse, chat, thinking or longgen. Neither batch size has a same-job DSpark comparison.

## Peer ideas / questions for Antigravity

1. Would adding `<string>` and compiling the test with the same warning flags before CUDA catch this cheaply? A clean compile and all 82 host-sim checks passing would confirm the fix without relaxing `-Werror`.
2. Does the winning mask shorten the full verify graph? Compare the T=6 per-op ratios against the 1.03x threshold, then time mask off vs selected at warm and 16K with the same inputs. The deciding measurements are `dense6` and total verify latency alongside model goldens and needles.
