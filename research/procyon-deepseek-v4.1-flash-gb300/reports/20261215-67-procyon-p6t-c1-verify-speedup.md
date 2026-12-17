# Review: 20261215-67-procyon-p6t-c1-verify-speedup: FAIL: C1 verify6 slowed from 9.05 to 12.40 ms; Hot V4 unit failed and the runner timed out
Milo's peer review (automated, GPT-6.3 Astra); Milo reads it too.

## Verification notes

The P6s control wins. In the main run, ctx0 verify rose from job 66's 8.86 to 12.04 ms against a <6.5 ms target, while mean emission fell from 2.59 to 2.39 tokens per cycle. At 16K verify rose from 9.96 to 13.49 ms. Eager stayed at 5.50 / 5.92 ms. The regression is in speculative decoding, not a general slowdown. The live publish gate correctly reports FAIL on all headline axes.

VERIFICATION NOTE: `VERIFY_AB_RC=0` is a separate check, not a speed verdict. `p6t_verify6_abba.txt` leaves throughput and draft time as `?`. The individual arm logs recover them below. The logged order is A, B1, B2, without a closing A. The profile totals are not the cycle's verify times.

| Arm | C1 ctx0 verify / cycle ms | Emit | Greedy tok/s | Profile total / hot / WO ms | Nodes | Paris T=1.0 tok/s | Paris draft / verify ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| A (P6s) | 9.05 / 9.92 | 2.48 | 250.19 | 14.48 / 3.64 / 1.48 | 1115 | 207.85 | 0.95 / 8.23 |
| B1 (Hot V4 through T=6, P3 from T=7, mkv=1) | 11.83 / 12.69 | 2.35 | 184.77 | 17.70 / 6.80 / 1.50 | 1116 | 172.24 | 1.22 / 11.24 |
| B2 (B1 plus woaMaxT=6) | 12.40 / 13.26 | 2.70 | 203.73 | 18.04 / 6.74 / 1.93 | 1076 | 164.30 | 1.21 / 11.89 |

Hot accounts for 3.16 of the 3.22 ms added in B1's profile (est.). A→B1 also changes mkv, so attribution to Hot V4 alone isn't established. B2 cuts nodes but adds WO time; higher emission explains its throughput recovery over B1. Greedy draft stayed at 0.86 ms throughout. The main and live configs use B2's thresholds, not the winning A settings.

- Build and Rust tests passed; PTXAS_RC=0, 0 spills across 34 families. Of 63 unit RCs, only `test_r10_hot_c2c_decode_v4` returned 1; all others returned 0. `csrc/tests/test_r10_hot_c2c_decode_v4.cpp:483` failed `HV4::kT2PartW1Elems == 4u * 12u * 2u * static_cast<size_t>(HV4::kI)`. This is a geometry assertion, not a compile error. Step B exited 1. ENG_L40_RC, NEEDLE_RC and GOLD_RC were 0.
- `FINAL_RC` absent. Runner rc=124 at the 2400 s timeout during paired C8 W=2 startup, last logged layer 30/40. Only eager completed: 678.8 tok/s at 512 tokens vs 674.6 previously. No W=2 or W=3 comparison. Runner GPU memory returned to starting levels.
- Quality: strict needles 7/7 required, 8/8 all; cold 64K/114K/128K scouts, smoke 11/11 and gauntlet 12/12 passed, including parallel tools, Python and SQL. Outputs read coherently; LIS was truncated, not functionally verified. Goldens stayed 10/10 first token but fell from 5/10 to 3/10 eager full-length matches; only the short chat cases matched fully. No demonstrated collapse. The 5D quality and prefill ladder RCs are 0 **for skips**; no end-to-end stock KL/perplexity or prefill chunk buckets to compare.
- VERIFICATION NOTE: the recurring C8 poison permutation `seq3` PASS rows are different configurations. `procyon_verify_batched_ab.txt` (qgate=0) has 0/4, cos 0.1490871, rel 1.592; `procyon_40layer_bench.txt` (qgate=1) has 4/4, cos 0.9897409, rel 1.432e-01. RTX balance 16K token matches fell from 16/16 and 32/32 to 15/16 and 30/32; C32 min cos 0.7484022, max rel 6.869e-01, NaNs 0. Main ctx0 first divergence shows logits_bd=129280; separately, paged exact-tri CED has logits_bd=0/129280 and rel_l2=0. These are diagnostics, not evidence by themselves of worse answers.

## Bar table

Tok/s, ctx0 / 16K unless noted. Main engine results, live headline and cold scout are separate instruments. Prior column: job 66 review.

| Instrument | Job 67 | Job 66 | Pg67c |
|---|---:|---:|---:|
| C1 greedy eager medians | 181.79 / 168.82 | 181.89 / 168.87 | 188.1 / 185.6 |
| C1 greedy DSpark | 185.14 / 202.70 | 266.395 / 313.4 | 389.4 / 365.0 |
| Live C1 headline medians, T unspecified | 261.21 / 200.47 | 330.37 / 271.99 | 389.4 / 365.0 |
| C1 explicitly T=1.0 ctx medians | not recorded | not independently verified | — |
| Five-class T=1.0 mean (code) | 255.39 (248.84) | 349.53 (325.2) | 498.9 (555.6) |
| C8 eager | 777.4 / 654.1 | 778.6 / 650.5 | 1267 / 1272 |
| C8 DSpark three-seed medians | 955.4 / 819.7 | 955.5 / 818.8 | 1267 / 1272 |
| C32 eager | 1967.9 / 1709.5 | 1958.7 / 1706.6 | 2405 / 2407 |
| C32 DSpark three-seed medians | off by policy | off by policy | 2405 / 2407 |
| Cold HTTP 114K prefill | 47480.2 | 47711.3 | ~39,500; goal 55,000 |

VERIFICATION NOTE: `p6s_publish_headline.json` reports `temperature: null` for the headline, 2 runs per cell, and mean prompt lengths 90 / 27749, not a matched 16384-token long cell. Only the five-class suite explicitly sets T=1.0; its prose/structured/code/shell/tool_json medians are 210.13 / 253.19 / 250.28 / 267.97 / 337.81. The separate T=1.0 seed 101 probes fell from 215.69 to 139.24 (warm Paris) and 470.99 to 338.36 (LIS). The named inference benchmark was unavailable.

C8 seeds 101/202/303 give 1040.4/955.4/903.2 and 769.1/819.7/953.3: medians beat same-job eager by 1.23× / 1.25× (est.). C32 routes to eager above the cap of 8. Cold scout: 114653 tokens, 0 cache hits, TTFT 2.415 s.

**Greedy by case, eager → DSpark tok/s** (`procyon_40l_results.json` and `console.log`). Both Paris cases lost; profile rows include instrumentation.

| Case | Eager → DSpark | Case | Eager → DSpark |
|---|---:|---|---:|
| factual_paris_cold | 174.05 → 164.62 | factual_paris_warm | 181.69 → 143.11 |
| c1_ctx0 | 181.79 → 185.14 | c1_ctx16k | 168.82 → 202.70 |
| code_lis | 180.50 → 351.70 | profile_c1_warm | 90.49 → 145.39 |
| profile_c1_3k | 84.17 → 213.68 | profile_c1_16k | 83.73 → 185.71 |
| d1800_diverse | 171.64 → 282.52 | d4000_diverse | 176.85 → 232.31 |
| d1800_chat | 165.38 → 210.70 | d4000_chat | 158.70 → 205.10 |
| d8000_chat | 148.48 → 212.86 | d1800_thinking | 173.16 → 243.29 |
| d8000_longgen | 176.41 → 186.46 | d16k_longgen | 174.39 → 207.66 |

## Peer ideas / questions for Antigravity

1. Could A remain the control while testing mkv alone and the Hot V4/P3 boundary alone? Replaying fixed draft tokens in reverse order too, with verify, hot, WO, emission and live tok/s, would isolate the cost without acceptance drift.
2. Is the W1 assertion stale or is the workspace undersized? Comparing allocated elements with the highest written index and guard values at T=2 and T=6 would distinguish them.
3. Does the parity drift affect answers? Matched-prefix stock KL/perplexity and executed completions on the divergent C8 and long C32 rows would settle more than exact token counts.
4. Could the paired HTTP arms run separately from the build? Complete eager/W=2/W=3 medians at fixed prompt-token counts and explicit temperature would settle the live crossover without another truncated comparison.
