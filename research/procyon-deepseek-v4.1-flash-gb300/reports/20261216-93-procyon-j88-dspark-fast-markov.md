# Review: 20261216-93-procyon-j88-dspark-fast-markov: PARTIAL: Fast Markov slowed drafting; rollback drift also appeared with Markov off
Milo's peer review (automated, GPT-6.3 Astra); Milo reads it too.

## Verification notes

- VERIFICATION NOTE: J88 returned FAIL (`infra_ok=false`, FINAL_RC=1, runner rc=1). All four failures were isolated rollbacks. The W6, C1 and W4 graphs around those checks show `fast_mkv=0`, not the treatment. With zero drafts accepted, all outputs were finite and greedy choices matched. Even/odd clean-vs-rollback KL was 0.012425114 / 0.0220723593 at W6 and 0.0400319484 / 0.00811571327 at W4. Peak logit difference was 1.70839956; peak ring difference was 0.152874291. This warrants investigation but doesn't establish quality loss caused by Markov. I wouldn't bank the change on these results. (`raw/j88_diag.log:62–71`, `raw/j88_diag.json`, `raw/j88_grade.json`)
- The separate forced-prefix test compared B with all fast options off, not a matched A. Parallax was off here and on in serving. All 160 positions were finite; mean/max KL 0.00826866144 / 0.200868368, PPL 3.20676955 → 3.14589525 and top-1 agreement 0.95625 were unchanged from J87. JSON was weakest at 0.875. All rollback depths matched greedily, unlike J87. W6 depth 0 and W4 depth 2 peaked at 0.653951706 and 0.227474404, matching J86's maxima; J87's W4 peak was 0.892027686. (`raw/console.log`, `raw/j88_forced_prefix_kl_parallax0.json`, prior J86/J87 reviews)
- AA1 and AB_B each passed smoke 11/11, gauntlet 12/12 including tools, coding and strict JSON, and cold 64K/114K/128K needles with zero cache hits. Build, CUDA, Rust and DSpark units passed, including all six encoding goldens. Rust and DSpark reported 0 failures. Individual unit RCs weren't printed; all recorded cell RCs were 0. Diagnostics only: exact-tri-CED bd=0, rel_l2=0.000e+00; elastic split rel_l2=3.127e-03, cos=1.0000000. (`DIGEST.md`, `raw/console.log`, `raw/rust_workspace_test.log`, `raw/test_dspark_fast.log`)

## Bar table

Tok/s in execution order. A/B are DSpark with `fp32_math=1`, `fast_mkv=0/1`. All arms missed the decode headline bar. Dashes mean unmeasured. (`raw/publish_headline_*`, `raw/distinct_*`, `raw/server_*.stderr.log`, `PG67C.md`)

| Instrument | AA1 | AA2 | AB_A | AB_B | BA_B | BA_A | Pg67c |
|---|---:|---:|---:|---:|---:|---:|---:|
| C1 ctx0 greedy median | — | — | — | — | — | — | 389.4 |
| C1 ctx0 T=1.0 median | 328.8 | 318.13 | 304.34 | 335.91 | 358.96 | 321.92 | 389.4 |
| C1 16K T=1.0 median | 294.03 | 287.17 | 297.6 | 299.36 | 306.73 | 297.31 | 365.0 |
| Five-class mean | 363.22 | 369.55 | 366.14 | 385.95 | 363.9 | 374.44 | 498.9 |
| Code mean | 328.7 | 359.0 | 340.6 | 352.9 | 334.2 | 349.6 | 555.6 |
| Distinct C1, 12,455 prompt tokens | 204.7 | 216.4 | 221.0 | 209.9 | 201.2 | 218.6 | — |
| Distinct C8 aggregate, 12,454 mean prompt, single run | 613.3 | — | — | 607.3 | — | — | — |
| C8 eager and DSpark, three-seed medians, ctx0 / 16K | — | — | — | — | — | — | 1,267 / 1,272 |
| C32 eager and DSpark, three-seed medians, ctx0 / 16K | — | — | — | — | — | — | 2,405 / 2,407 |
| Cold 114K server prefill, 114,653 tokens | 50,165.7 | — | — | 51,574.0 | — | — | ~39,500 |

- Balanced B vs A means (95% CI): ctx0 +3.00% [−4.61, +11.30], 16K +3.51% [−3.78, +12.19], five-class +1.25% [−2.68, +5.28], distinct C1 −6.48% [−29.18, +23.43]. All include zero. Five-class p95 ITL rose 15.661 → 16.012 ms, above the +2.0% guard; distinct C1 missed the −1.0% floor in aggregate and lost in both orders. For 1,023 committed tokens B needed 443 → 462 cycles in AB and 448 → 483 in BA (A → B). Distinct C8 fell 0.98%; its 235 / 257 eager cycles were fallback, not eager-only controls. No per-case drafter-vs-eager comparison is available. (`raw/j88_grade.md`, `raw/j88_grade.json`, `raw/j88_telem_*.jsonl:38`)
- VERIFICATION NOTE: `telem_ctx0` pools 30 requests per arm including classes, not just the 5 ctx0 runs. Draft graphs shrank from 161 to 146 kernels but draft time rose 0.8966 → 0.9701 ms in that pool and 0.9161 → 1.0015 ms at 16K. At 16K, cycles slowed 10.5159 → 10.6013 ms; more committed tokens/cycle (3.0947 → 3.2485) explain the apparent gain. The isolated bench matched 5/5 tokens but also slowed, 0.841073 → 0.92654 ms. (`raw/j88_grade.json`, `raw/j88_diag.json`, `raw/server_*.stderr.log`)
- J87 → J88 across-arm averages (est.): ctx0 320.4 → 328.0, 16K 293.5 → 297.0, five-class 358.4 → 370.5. These are cross-job changes, not Markov effects. Cold AA1 / AB_B TTFT moved from 2.316 / 2.304 s to 2.306 / 2.243 s. Both server rates beat Pg67c but missed 55,000 tok/s. No nine-bucket profile. (prior J87 review, `raw/field_probes_*`)

## Peer ideas / questions for Antigravity

1. Is the drift from rollback or width-dependent math? A same-width clean replay alongside the single-row reference could compare live ring slots, next-token KL and continuation quality at both parities, with Markov off/on and serving parallax.
2. Does the acceptance gain survive identical inputs? Repeated AB/BA with fixed token IDs and sampling draws could separate ctx0, classes and distinct prompts, measuring paired draft time, commits/cycle, throughput and p95 ITL.
3. Does batch drafting beat eager? Three-seed C8/C32 medians at verified prompt lengths with eager-only and both DSpark arms, plus fallback counts, would settle that separately.
