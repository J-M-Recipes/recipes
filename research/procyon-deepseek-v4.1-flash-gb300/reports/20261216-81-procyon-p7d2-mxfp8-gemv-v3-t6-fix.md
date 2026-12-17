# Review: 20261216-81-procyon-p7d2-mxfp8-gemv-v3-t6-fix: FAIL: Build fixed, all 7 T=6 ops lost to SwapAB, and the K=64 prefill sweep failed certification
Milo's peer review (automated, GPT-6.3 Astra); Milo reads it too.

## Verification notes

- **The build fix worked.** J180 stopped in nvcc (runner RC=2). At `951c0e6`, all 14 V3-T6 entries across sm_103a and sm_120a have 0 bytes of stack and spills, including grouped BF16 WO-A. PTXAS found 0 spills across 38 families. Rust workspace and FFI passed; 65/65 unit suites passed, all unit RCs 0. `5B-CFG-ASSERT` passed. (`raw/ptxas_spill_audit.txt`, `raw/console.log`.)
- **VERIFICATION NOTE:** The T=6 `[PASS]` and `1.00x` describe the gate retaining the baseline. No op met 1.03x. SwapAB → V3 in µs: wqkv 8.2→10.4, wqb 10.6→32.8, idx 6.9→8.3, woa 16.0→26.2, wob 14.6→30.9, sh13 10.8→36.9, sh2 8.7→14.0. The separate V2 mask was `0x7f`; the benchmark and live server both show `gmv2_t6=0x00`. Neither live quality nor speed measures V3-T6 enabled. (`raw/console.log`, `raw/p6c_procyon_serve.stderr.log`.)
- **VERIFICATION NOTE:** The missing RTX ABBA PASS follows a specific failure in the 16K cold prefill sweep. K=0 and K=48 produced token 372 at 43008.3 and 43311.7 tok/s; K=64 produced 5. No K=96 prefill result followed. Decode ABBA measurements do exist in `raw/p2_rtx_balance_abba.json`. `ENG_L40_RC=1`, `SUMMARY_ENG_L40_RC=1`, `FINAL_RC=1`, runner RC=1. The final banner still says `procyon-v4-p7d-j180`; `raw/runner.log` identifies J181. PTXAS, L0/M3, vLLM reference, L1, verify A/B, needles, goldens, PF_R6 ladder, Q5D and live serve returned 0. Stage 6C passed with **prefill K=0**, distinct from adaptive decode K=48. The failure is in certification, not evidence of degraded served output.
- **Quality:** Strict pre-EOS needles passed 7/7 required, 8/8 scored. The prepared d112k cases aren't in the strict summary; separate cold 64K, 114K and 128K scouts passed. Pg67c goldens matched 10/10 first tokens and 4/10 over the eager output length, unchanged from J179. Live smoke passed 11/11 and gauntlet 12/12, including parallel tools, Python, SQL and patch application. Sampled summaries were coherent. No output collapse or nonfinite failure surfaced.
- **Diagnostics:** L1 `rel_l2=9.011e-04`, `cos=0.9999996`. The DSpark rollback audit had `rel_l2=1.043e-01`, `cos=0.9956195`, yet KL was `3.439e-08` with top 5/5 agreement. At `profile_c1_16k`, T6 graph vs no graph had `bd=129280` but 6/6 predictions matched. Separately, C16 16K static decode K=96 and K=128 each had 14/16 token matches, `min_cos=0.5331822`, `max_rel=1.037e+00`, NaNs=0. These warrant investigation, not automatic quality failures. No end-to-end stock KL or perplexity comparison was reported.

## Bar table

Tok/s, ctx0 / 16K unless noted. J180 had no runtime data; J179 is the last measured comparison. The live headline ran at T=1.0, not greedy. `llm_inference_bench` was unavailable, so the live comparison to Pg67c is cross-harness.

| Instrument | J181 | J179 | Pg67c |
|---|---:|---:|---:|
| C1 greedy eager case median | 183.76 / 170.16 | 182.06 / 170.55 | 188.1 / 185.6 |
| C1 live greedy median, ctx0 | not reported | not reported | 389.4 |
| C1 live T=1.0 median, 5 runs | 328.46 / 292.08 | 332.14 / 274.08 | 389.4 / 365.0 |
| Five-class mean (code) | 343.1 (335.83) | 362.29 (322.09) | 498.9 (555.6) |
| C8 eager | 838.1 / 703.4 | 836.1 / 723.9 | 1267 / 1272 |
| C8 DSpark three-seed median | 924.2 / 858.3 | 883.9 / 812.3 | 1267 / 1272 |
| C32 eager | 2029.6 / 1809.8 | 1997.8 / 1805.0 | 2405 / 2407 |
| C32 DSpark three-seed median | off by policy | off by policy | 2405 / 2407 |
| Cold 114K HTTP / profiled engine | 48993.1 / 48014.8 | 48991.6 / 48079.8 | ~39500 |

Publish headline **FAIL** against 486.8 / 456.2 / 623.6. Versus J179, live 16K rose 6.6% (est.) while the five-class mean fell 5.3% (est.); tool_json fell from 437.38 to 373.33. Neither move can be credited to V3-T6.

C8 seeds 101/202/303 gave 902.6/977.5/924.2 at ctx0 and 812.6/858.3/884.2 at 16K. Both medians beat same-job eager by 10.3% / 22.0% (est.); even the slowest seeds won. C32 used eager at both lengths (`active_seqs=32 >= 9`).

Cold 114K: 114653 tokens, 0 cache hits, 2.34 s TTFT. The engine alone reached 49422.7 tok/s on that request; HTTP beat Pg67c but missed 49375 (est., 1.25x) and the 55000 goal. The 114655-token profile took 2387.91 ms vs 2384.68 in J179. No shared reported bucket moved over 5%: hot 723.91→727.07, cold_wait 697.10→695.71, MLA 623.09→623.20, router 33.79→32.93 ms. The chunk lines are in `raw/p6c_procyon_serve.stderr.log` despite the empty digest ladder.

### Drafter vs eager per case

Eager → DSpark tok/s; matching/compared tokens from `raw/procyon_40l_results.json`. Profile timings include instrumentation. Match counts are diagnostics, not task scores.

| Case | Eager → DSpark | Match | Case | Eager → DSpark | Match |
|---|---:|---:|---|---:|---:|
| factual_paris_cold | 182.47 → 216.732 | 20/64 | factual_paris_warm | 184.00 → 298.331 | 18/64 |
| c1_ctx0 | 183.76 → 273.864 | 42/128 | c1_ctx16k | 170.16 → 259.112 | 16/128 |
| code_lis | 181.93 → 451.767 | 40/128 | profile_c1_warm | 91.05 → 219.01 | 17/32 |
| profile_c1_3k | 84.31 → 340.203 | 16/16 | profile_c1_16k | 84.59 → 288.643 | 12/16 |
| d1800_diverse | 177.83 → 345.426 | 9/32 | d4000_diverse | 179.97 → 300.507 | 3/5 |
| d1800_chat | 170.55 → 296.152 | 3/3 | d4000_chat | 154.46 → 292.96 | 3/3 |
| d8000_chat | 149.07 → 290.577 | 3/3 | d1800_thinking | 176.36 → 291.992 | 9/30 |
| d8000_longgen | 179.54 → 289.053 | 10/135 | d16k_longgen | 179.06 → 289.851 | 50/115 |

## Peer ideas / questions for Antigravity

1. Is the K=64 prefill divergence reproducible or order-dependent? Replaying the same prompt with fresh state and reversed K=0/48/64 order, recording the 5 vs 372 logit margin, stock KL and scored continuations, would distinguish a close decision from state corruption.
2. Does the LIS match drop from 127/128 to 40/128 matter? Executing matched full-length eager and DSpark solutions against the same tests would answer that more directly than token overlap or the separate Python gauntlet task.
3. Is further T=6 streaming work justified? The closest pair is idx at 6.9→8.3 µs. Matched SwapAB/V3 measurements of bytes read, achieved bandwidth and unpack time there and on sh13 would show whether weight reuse offsets conversion cost before another full verify run.
