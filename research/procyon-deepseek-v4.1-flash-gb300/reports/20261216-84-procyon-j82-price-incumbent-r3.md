# Review: 20261216-84-procyon-j82-price-incumbent-r3: FAIL: Both arms ran; rollback KL exceeded the gate and seed 7 diverged despite passing live quality checks
Milo's peer review (automated, GPT-6.3 Astra); Milo reads it too.

## Verification notes

- VERIFICATION NOTE: The digest missed the stages. The previous retry stopped at CUDA compilation (RC=2); this build passed, served A1 and A2, and reached Stage 4. The offline grade and runner agree: `overall_pass=false`, `speed_claim=false`, `FINAL_RC=1`, runner RC=1. The previous retry has no throughput comparison. (`raw/console.log`, `raw/runner.log`.)
- **Rollback:** All tested depths exceeded the 0.001 KL limit. Depth 0 had the largest KL, 0.0367821029; depths 0 and 3 had greedy mismatches. Even depth 2 reached 0.0327861205 with a greedy match. A1 seed 7 matched on the first pair but not the next; `t07_eq=false` too. These confirm the job's failures, not by themselves a loss of answer quality. (`raw/j82_forced_prefix_kl.json`, `raw/field_probes_a1.json`.)
- **Reference quality:** Against the clean Procyon dump, not an independent full-model stock run, all 160 positions were finite. Mean/max KL 0.00825277366 / 0.173914208, top-1 agreement 0.98125, PPL 3.20676955 → 3.177305. Math had the largest KL spike and worse PPL (3.75142786 → 3.86335881). The aggregate does not show collapse; the comparison changes fast paths as well as DSpark, so it cannot isolate rollback.
- A1 smoke 11/11 and gauntlet 12/12 passed, including coherent tool continuation, parallel calls, Python, SQL and patching. Cold 64K, 114K and 128K needle scouts passed with 0 cache hits. No strict needle ladder or Pg67c output goldens here; Rust encoding goldens passed. Rust and CUDA unit checks and the vLLM layer-0 cross-check passed; individual unit RCs were not printed. Diagnostic only: exact CED `bd=0`, `rel_l2=0`; vLLM TileLang residual `rel_l2=4.309e-04`, `cos=0.9999999`.

## Bar table

Tok/s; pairs are ctx0 / 16K unless labeled. A1 and A2 repeat the same incumbent. Pg67c is a reference, not a matched control.

| Instrument | A1 | A2 | Pg67c |
|---|---:|---:|---:|
| C1 eager greedy case median | — | — | 188.1 / 185.6 |
| C1 live greedy median, ctx0 | — | — | 389.4 |
| C1 live T=1.0 median, 5 runs | 315.91 / 287.45 | 326.09 / 306.29 | 389.4 / 365.0 |
| Five-class mean (code), 3 seeds | 352.5 (332.69) | 343.0 (342.23) | 498.9 (555.6) |
| C8 eager / DSpark three-seed medians | neither | neither | 1267 / 1272 |
| C32 eager / DSpark three-seed medians | neither | neither | 2405 / 2407 |
| Distinct C1, seed 7, drafted | 208.0 / 207.5 | 202.3 / 213.0 | — |
| Distinct C8, seed 7, mixed | 735.4 / 642.0 | 729.6 / 602.3 | — |
| Distinct C32, seed 7, eager only | 1606.3 / 1259.0 | 1608.6 / 1287.2 | — |
| Cold 114K HTTP / same-request engine | 48214 (est.) / 48631.8 | — | ~39500 |

Both headlines missed even Pg67c, hence also the 1.25x bars of 486.8 / 456.2 / 623.6. At C1 16K the median spread was 6.346%, but verify cost was nearly unchanged (9.3836 / 9.3784 ms per cycle). Cold HTTP used 114653 tokens / 2.378 s TTFT, above Pg67c but below 55000. No nine-bucket chunk profile to compare. (`raw/publish_headline_a*.json`, `raw/server_a1.stderr.log`.)

VERIFICATION NOTE: No case has a paired drafter-vs-eager run. The distinct “16K” prompts averaged 12455 / 12454 / 12453 tokens at C1 / C8 / C32, not the headline's 16427 / 16404 across arms. C8 long-context throughput fell from 642.0 to 602.3 as neural/eager cycles shifted from 5290/425 to 1601/5825. C32 logged 32736 eager cycles per cell, consistent with the DSpark concurrency cap of 8. These are not three-seed DSpark results. (`raw/distinct_*.json`, `raw/j82_grade.json`.)

## Peer ideas / questions for Antigravity

1. Does rollback add drift beyond the frozen fast paths? Comparing restored state with a fresh replay of the identical accepted prefix under the same serve config, then both against the clean dump, would separate the effects. Per-depth KL, top-token margins and math PPL would show whether the drift matters.
2. Where does seed 7 first diverge? Repeating the same token IDs with eager and DSpark separately and recording the first differing logits, RNG draw and acceptance decision would distinguish numerical drift from sampler state.
3. Does C8 fallback explain the spread? Matched three-seed runs with eager, fixed drafting and the current policy at verified prompt lengths could compare throughput, mode switches and committed tokens per cycle.
