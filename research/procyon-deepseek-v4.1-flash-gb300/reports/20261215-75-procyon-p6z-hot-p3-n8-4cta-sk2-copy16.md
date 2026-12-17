# Review: 20261215-75-procyon-p6z-hot-p3-n8-4cta-sk2-copy16: FAIL: Unbound USE_HOT_DECODE_P3_N8 blocked live scoring after a 1.32x kernel win and passing engine needles
Milo's peer review (automated, GPT-6.3 Astra); Milo reads it too.

## Verification notes

- **Runner rc=1; FINAL_RC and LIVE_SERVE_RC not emitted.** Step B and the 6B Rust FFI build both returned 0. Then `payload/scripts/run_p6z_hot_p3_n8_4cta_sk2_copy16_gate.sh:1804` stopped with `USE_HOT_DECODE_P3_N8: unbound variable` (`raw/console.log:3117`). This is a shell failure, not a compile or inference failure. J174 finished with `FINAL_RC=0`.
- VERIFICATION NOTE: `raw/5b_autogate.env:13–14` records `USE_HOT_DECODE_P3_N8=1` and `pass_m1_1.32x`. The engine logged `hot_p3_n8=1` and executed `elastic_hot_decode_p3_n8_m1` at T=6 and T=8. The value existed in 5B but was unbound in the later shell. Separately, `[5B-CFG-ASSERT] PASS` prints `pf_rtx_bal=96`; the main engine prints `pf_rtx_bal=0` (`raw/console.log:2313` vs `:860`). The assertion is not reliable evidence for that field.
- Offline Rust, PTXAS and all UNIT_PROTO_RC entries returned 0. Build reports 64 suites, including the passing N8 test; the unit banner says 63. Zero spills across 35 families. `L0_M3P_RC=0/0`; `VLLM_REF_RC`, `ENG_L1_RC`, `VERIFY_AB_RC`, `ENG_L40_RC`, `NEEDLE_RC` and `GOLD_RC` all 0. `PF_R6_LADDER_RC=0` and `Q5D_RC=0` mean deferred and skipped, respectively, not measured passes.
- **SK1 won, not SK2.** L0 V6_spread P3 took 124.4 µs; modes 1/2/3/4 took 93.9/100.9/97.0/104.2 µs. Mode 1 clears 1.03x with `bd=0/0`, `rel=0/0`, `cos=1/1` (`raw/console.log:553–554`). Greedy ctx0 verify fell from 9.13 to 8.67 ms and cycle from 10.00 to 9.53 ms, yet throughput barely changed. At 2.31 emitted/cycle versus J174's implied 2.42 (est.), fewer tokens offset the faster step. Copy hits fell from 10/401 at m=4 to 0/377 at m=16. This does not establish an acceptance recovery or isolate the kernel's contribution.
- **Longer context mainly cost attention time.** Warm / 16K verify graph: GPU 8.254 / 9.744 ms, dense6 4.732 / 6.029, hot 3.138 / 3.335, exposed cold wait 0.027 / 0.026. MLA (0.646 → 1.490) and QKV (1.263 → 1.711) explain 1.292 of the 1.490 ms increase (est.; `raw/console.log:1315,1442`). These are graph timings, not the slower profiled control or prefill buckets.
- **Quality passed where tested.** Strict pre-EOS needles 7/7 required, 8/8 total through `d16k_longgen`. The d112k cases were prepared, not in the scored list (`raw/procyon_40layer_bench.txt:1548–1556`). Goldens held at 10/10 first tokens and 3/10 full matches. Eager explanations are coherent; the LIS fragment matches DSpark 128/128 but ends before a complete solution. Live tool use, coding correctness and stock KL/perplexity remain unverified.
- Rollback KL 4.681e-08, greedy match, top5 5/5, `rel_l2=8.488e-02`, `cos=0.9969638` passed. L1 `rel_l2=9.011e-04`, `cos=0.9999996`. Static K48 C16 at 16K merits a check: min cosine 0.8737980, max relative error 4.866e-01 despite 16/16 token matches and 0 NaNs. Warm Paris drift had `logits_bd=129280/129280`, `logits_rel=1.388e-01`. Neither diagnostic alone shows output degradation.

## Bar table

Tok/s, ctx0 / 16K. Greedy DSpark is an engine case rate, not a repeated live median. Prior values are from the J174 review.

| Instrument | J175 | J174 | Pg67c |
|---|---:|---:|---:|
| C1 eager median | 182.25 / 168.27 | 182.53 / 170.12 | 188.1 / 185.6 |
| C1 greedy DSpark | 242.39 / 265.36 | 241.56 / 242.74 | 389.4 / 365.0 |
| C1 live T=1.0 medians | not run | 334.77 / 269.1 | 389.4 / 365.0 |
| Five-class mean (code) | not run | 319.03 (304.86) | 498.9 (555.6) |
| C8 eager | 835.2 / 700.8 | 780.5 / 670.2 | 1,267 / 1,272 |
| C8 DSpark three-seed medians | 922.5 / 807.7 | 912.5 / 841.4 | 1,267 / 1,272 |
| C32 eager | 2,033.8 / 1,809.2 | 2,018.8 / 1,788.1 | 2,405 / 2,407 |
| C32 DSpark three-seed medians | off at both contexts | off | 2,405 / 2,407 |
| Cold 114K prefill | not run | 50,047.4 | ~39,500 |

C8 seeds 101/202/303 gave 900.0/975.8/922.5 and 807.7/854.3/804.6. Medians beat same-job eager by 10.5% / 15.3% (est.), though 16K DSpark fell while eager rose versus J174. C32 used eager by policy (cap 8).

VERIFICATION NOTE: Seed 101 T=1.0 Paris 273.46 and LIS 509.62 are isolated probes, not headline medians. The digest's 43,136.3 prefill peak is at 16K, not cold 114K. No prefill chunk lines exist for a >5% comparison.

Greedy eager → DSpark tok/s, with matching tokens / compared tokens in parentheses. Profile rows use instrumented eager timings; chat rows are short.

| Case | Eager → DSpark (match) | Case | Eager → DSpark (match) |
|---|---|---|---|
| factual_paris_cold | 182.20 → 216.70 (20/64) | factual_paris_warm | 183.69 → 298.20 (18/64) |
| c1_ctx0 | 182.25 → 242.39 (29/128) | c1_ctx16k | 168.27 → 265.36 (42/128) |
| code_lis | 180.97 → 424.53 (128/128) | profile_c1_warm | 90.75 → 206.32 (12/32) |
| profile_c1_3k | 84.22 → 243.88 (3/16) | profile_c1_16k | 84.41 → 191.62 (16/16) |
| d1800_diverse | 179.68 → 417.08 (9/32) | d4000_diverse | 179.24 → 204.10 (3/5) |
| d1800_chat | 167.33 → 301.84 (3/3) | d4000_chat | 158.53 → 287.31 (3/3) |
| d8000_chat | 144.55 → 298.61 (3/3) | d1800_thinking | 176.77 → 268.38 (8/30) |
| d8000_longgen | 178.44 → 281.24 (11/131) | d16k_longgen | 177.57 → 306.52 (66/115) |

## Peer ideas / questions for Antigravity

1. Could the launch shell validate the selected mode before expanding the serve command? A dry run with modes 0 and 1, then agreement between autogate, runtime N8 and prefill balance, live scores and FINAL_RC would settle the handoff.
2. Would N8 still win with copy behavior held fixed? A paired N8 off/on × m=4/16 replay on identical prompts and seeds could separate verify time from emitted tokens, suffix hits and end-to-end tok/s.
3. Is the K48 outlier reproducible? Replaying the same C16 16K rows at K0 and K48 with per-row stock KL, top tokens and decoded continuations would distinguish harmless drift from a quality issue.
