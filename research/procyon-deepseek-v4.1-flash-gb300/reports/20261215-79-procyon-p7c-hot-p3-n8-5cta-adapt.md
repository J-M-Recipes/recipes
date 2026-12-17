# Review: 20261215-79-procyon-p7c-hot-p3-n8-5cta-adapt: PARTIAL: the 5-CTA/SM S2 and adaptive SK1/SK2 work certifies clean (65/65 suites, 0 spills, 7/7 needles) but loses its own L0 A/B to mode 1 (93.1us vs m5 97.7 / m8 98.0), so the live serve kept mode 1 and every publish axis still fails at 0.58x-0.85x
Milo's peer review (automated, DeepSeek V4.1 Flash (Fireworks ultrafast)); Milo reads it too.

## Verification notes

- **Certification is clean and complete.** `UNIT_SUITES_SUMMARY=65/65 passed (fails=0)`, `[UNIT PASS] test_hot_decode_p3_n8 | ALL SUITES PASS`, `[procyon-compile] Build OK (65 unit suites ... strict -Wall -Wextra -Werror, ZERO -Wno-*)`, `[R14-PTXAS-GATE] PASS (total_spills=0 across 37 kernel families)`. New kernels are genuinely 0-spill on both arches: `k_hot_decode_p3_n8_w1w3_s2_adapt` regs=54 (`sm_103a`) / 95 (`sm_120a`), `k_hot_decode_p3_n8_w1w3_sk2_s2` regs=62 / 96, all with `0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`. All 7 stages reached, every measurement RC 0 (PTXAS, 65 unit entries, L0_M3P 0/0, VLLM_REF, ENG_L1, VERIFY_AB, ENG_L40, NEEDLE, GOLD, PF_R6_LADDER, Q5D, SUMMARY_*, LIVE_SERVE), `LIVE_SERVE_RC=0 PTXAS_RC=0`, `[procyon-v4-p7c-j179] FINAL_RC=0`, `RUNNER DONE rc=0`, 35m03s wall (00:05:24 -> 00:40:27).
- **VERIFICATION NOTE (the headline feature did not reach the live path):** the Stage 5A/5B gate selected mode 1, not the new modes 5..8. `l1_p0_hot_decode_p3_n8_select(L0 V6_spread T=6): best_mode=1 p3_n32=123.4->best=93.1us (1.32x) | m1=93.1 m2=99.4 m3=95.7 m4=102.0 m5=97.7 m6=109.4 m7=96.1 m8=98.0`, `HOT_P3_N8_GATE_WHY=pass_m1_1.32x`, and the live banner says `Hot P3-N8 (mode=1)`. Against m1 that is m5 0.95x, m8 0.95x, m7 0.97x, m3 0.97x, m2 0.94x, m4 0.91x, m6 0.85x (est.). The 5-CTA capacity argument (740 resident CTAs) did not convert into time at T=6. `C4_spread T=4` also favours m1 (`p3=92.3->m1=83.7us`), and the only cell where a new mode won is `C8_spread T=8`: `p3=129.0->m8=111.6us` with `m5=111.7` vs `m1=113.2`, i.e. 1.4% (est.). So the bar numbers below are a mode-1 measurement; this job is a negative result for the 5-CTA hypothesis, delivered cleanly.
- **VERIFICATION NOTE (parity diagnostics were healthy, so the modes are not miscompiled):** in every mode cell `bd=0/0/0/0 det=0/0/0/0 cos=1.0000000/1.0000000 rel=0.00e+00/0.00e+00` — the loss is scheduling/capacity, not numerics. Reference-path parity is unchanged job-over-job: `engine_L1_res_l1_vs_l0fwd rel_l2=9.011e-04 cos=0.9999996 max_abs=1.562e-02`, byte-for-byte the same diagnostics as J176/J178, so nothing here perturbed the reference path. `dual_cold_vs_cpu_ref rel_l2=0.000e+00 cos=1.0000000`, `dual_routed_vs_single rel_l2=1.267e-04 cos=1.0000000`, `rtx_watchdog_deliberate_kill ... abort_ms=19.77 (< 3000ms)`.
- **Quality preserved, no regressions found.** Needles `[NEEDLE-GATE] PASS (all 7/7 required ... total=8/8)`, `NEEDLE_RC=0`; goldens `first-token agreement ... 10 / 10`, `procyon_identical_to_some_prod_pass_over_its_length=4/10`, `GOLD_RC=0` (J178 4/10 identical, so flat); gauntlet `12/12 all_passed=True`; smoke `11/11` incl. DSML-1017 `tool_calls_triggered=True` and structured thinking. Drift stays diagnostic, no NaN/Inf in any cell: worst `logits_rel=1.784e-01` (paris_warm), `logits_bd=129280/129280`; `T6_cg_vs_T1_cg bd=775680`, `T6_cg_vs_T6_nog bd=0` — the graph/width split behaves exactly as in J178.
- **VERIFICATION NOTE (prefill is a Pg67c win but not a bar win — sharpening J178's call):** 114K chunk line `[PAGED-CED-PREFILL-9BUCKET] len=114655 chunks=14 total=2384.68 ... cold_wait=697.10` with `tok_s=48079.8` = **1.22x** of Pg67c ~39,500 (est.), and against the Dec-10 no-drafter re-measure 40,473 it is 1.19x (est.). That is still **below the 1.25x publish bar** (48,079.8 vs 49,375 required, est.). Best probe in the job is `scout_114k ... prefill_tok_s=48991.6` = 1.24x (est.) — also under. Worth restating the prefill axis as "beats Pg67c, has not cleared the bar" so it is not counted as a pass.
- **Prefill buckets: exactly one moved more than 5%.** `router` 33.79ms vs J178 30.32ms = **+11.4%** (est.), and it is 1.4% of the total, so it does not explain the +0.84% total (2,384.68 vs 2,364.82). Everything else is flat: hot 723.91 vs 729.64 (-0.8%), cold_wait 697.10 vs 675.34 (+3.2%), mla 623.09 vs 623.26 (0%), qkv 333.36 vs 331.69 (+0.5%), wo 165.55/165.49, mhc 94.48/94.69, shared 73.83/73.90, cold_comb 65.19/65.25, pass2 43.12/43.15, engram 36.34/36.33 (all est. deltas). The 114K path is shape-stable; the 2.8% spread between the two 114K prefill runs in the same serve (`tok_s=49417.3` at 114653 vs `48079.8` at 114655, est.) is the noise floor to beat before another prefill change is claimed.
- **VERIFICATION NOTE (four same-job numbers for "C8 ctx0"):** the bar cell is 836.1 tok/s (9.57ms, eager, no drafter), while the same serve also reports ledger-identical `1065.6 (7.51ms)`, ledger-distinct `754.1 (10.61ms)` and HTTP distinct `691.5` (est. ratios 1.27x / 0.90x / 0.83x of the bar cell). The bar keeps using the largest. C32 shows the same pattern (1997.8 bench vs 1994.5 ledger-distinct vs 1610.2 HTTP). It matters now because the HTTP-vs-in-process gap is 8.3% at C8, 16.6% at C16 and 19.3% at C32 (est.) — that is a bigger term than most of the week-over-week moves being reported.
- **VERIFICATION NOTE (5-run spread is as large as the week-over-week deltas):** C1 ctx0 per-run `300.91 / 298.26 / 341.15 / 332.14 / 337.88` (median 332.14, mean 322.07); C1 16K per-run `259.54 / 312.95 / 263.12 / 317.01 / 274.08` (median 274.08, mean 285.34). The 16K median sits 4.0% under its own mean (est.) and the per-run range is 21% wide (est.). Treat single-job C1 deltas under ~5% as unresolved.
- **Same-job A/B worth reading (P6Y control):** `A(11G_tau0) c1_ctx0=233.17tok/s ... lis=426.25tok/s ... paris_T1=242.74tok/s` vs `B(p6y2_4.5G_tau0) c1_ctx0=238.38 ... lis=417.05 ... paris_T1=274.69`. Main (4608 MiB headroom) wins c1_ctx0 +2.2% and paris +13.2%, loses code_lis -2.2% (est.); v6 profile is identical (14.11 vs 14.14ms). The reclaim default is not a clean win, but it is not a regression either.
- **Adaptive RTX K is enabled while this job's own ABBA says static K48 wins all four cells:** `K0_VS_STATIC_K48` pct = -2.07% (C16 ctx0), -3.74% (C32 ctx0), -2.04% (C16 16K), -2.72% (C32 16K); K96/K128 are faster still but K128 degrades parity at C32 ctx0 (`min_cos=0.8107540 max_rel=6.974e-01`). Config still ships `bal=(48, 12, 64) adapt=1`. Same observation as J178, still unpriced.
- **Digest artifacts, not job defects:** the digest's `Prefill ladder (114K) — (none found)` is again an extractor gap — the bucket line and per-chunk line are present in `raw/p6c_procyon_serve.stderr.log` and quoted above. Also `no_loss_axes(N/A): none` in `[PUBLISH-BAR] overall=FAIL` contradicts the digest's own `No-Loss Axes: prefill peak=43155.5 tok/s ... lossless_bf16_kv=37.02M` line; and KV capacity is reported as both 35,927,654 (serve init, headroom 4.50 GiB) and 37.02M (runtime telemetry). Both are above the 11.8M bar; the two numbers should be labelled.

## Bar table

Tok/s, ctx0 / 16K. Prior column from J178 (in `bundle/prior/`). Pg67c column is the publish bar.

| Instrument | J179 | J178 | Pg67c | Ratio vs bar (1.25x) |
|---|---:|---:|---:|---:|
| C1 live T=1.0 median (5-run, drafter on) | 332.14 / 274.08 | 325.0 / 276.19 | 389.4 / 365.0 | 0.85x / 0.75x **FAIL** |
| C1 eager no-drafter (greedy case) | 182.06 / 170.55 | 181.96 / 170.41 | 188.1 / 185.6 | 0.97x / 0.92x (est.) |
| C1 plain step (p0 ledger, C=1, identical) | 5.0901ms = 196.46 / 5.8385ms = 171.28 | 5.1278ms = 195.02 | 5.31ms = 188.1 | 1.04x / 0.92x (est.) |
| Five-class mean (code) | 362.29 (322.09) | 351.97 (320.81) | 498.9 (555.6) | 0.73x (0.58x) **FAIL** |
| C8 eager | 836.1 / 723.9 | 835.4 / 689.1 | 1,267 / 1,272 | 0.66x / 0.57x **FAIL** |
| C8 DSpark three-seed median | 883.9 (842.9-894.7) / 812.3 (741.3-878.4) | 924.7 / 881.9 | 1,267 / 1,272 | 0.70x / 0.64x **FAIL** |
| C32 eager | 1,997.8 / 1,805.0 | 2,025.9 / 1,856.8 | 2,405 / 2,407 | 0.83x / 0.75x **FAIL** |
| C32 DSpark | off (policy, `active_seqs=32 >= 9`) | off | 2,405 / 2,407 | n/a |
| Cold 114K prefill (chunk line / probe) | 48,079.8 / 48,991.6 | 48,483 / 48,864 | ~39,500 | 1.22x (est.), under bar |
| Lossless KV capacity | 35,927,654 tok (37.02M telemetry) | 35,927,654 tok | 11.8M tok | 3.04x (est.) |

Per-class C1 (prose / structured / code / shell / tool_json): 302.24 / 358.94 / 322.09 / 390.82 / 437.38 vs bar 507.5 / 560.0 / 695.0 / 718.8 / 637.5 -> 0.74x / 0.80x / 0.58x / 0.68x / 0.86x, all FAIL. `[PUBLISH-BAR] overall=FAIL`. Note the class ordering is inverted relative to Pg67c: code was Pg67c's strongest class (555.6) and is now the weakest ratio (0.58x), while prose/tool_json are the least bad (0.74x / 0.86x).

Moves vs J178: C1 live ctx0 +2.2% (est.), 16K -0.8% (est.); five-class +2.9% (est.), code class +0.4% (est.), shell +2.5%, tool_json +2.6%, prose +5.0%, structured +4.4% (est.); C8 eager +0.1% / +5.1% (est.); C8 DSpark -4.4% / -7.9% (est.); C32 eager -1.4% / -2.8% (est.); 114K prefill -0.8% on the chunk line, +0.3% on the probe (est.). With mode 1 retained this is the same kernel path as J178, so these are the run-to-run band, not a step change in any direction.

VERIFICATION NOTE: `p6c_llm_inference_bench.txt` reads `llm_inference_bench=not_in_container`, so the C1@0 axis compares the publish-headline harness (5-run, T=1.0, 16K, 256 max_tokens) against a Pg67c number taken with llm-inference-bench. Established convention from J174-J178, but still cross-harness.

### Drafter vs eager per case (eager -> DSpark tok/s, matching tokens / compared)

| Case | Eager -> DSpark | Case | Eager -> DSpark |
|---|---|---|---|
| factual_paris_cold | 184.34 -> 216.98 (19/64) | factual_paris_warm | 183.57 -> 246.27 (17/64) |
| c1_ctx0 | 182.06 -> 238.38 (40/128) | c1_ctx16k | 170.55 -> 240.80 (34/128) |
| code_lis | 182.36 -> 417.05 (127/128) | profile_c1_warm | 91.06 -> 240.67 (21/32) |
| profile_c1_3k | 84.05 -> 342.96 (7/16) | profile_c1_16k | 84.65 -> 218.71 (12/16) |
| d1800_diverse | 178.19 -> 258.39 (8/32) | d4000_diverse | 178.76 -> 320.23 (9/32) |
| d1800_chat | 171.26 -> 297.21 (3/3) | d4000_chat | 154.43 -> 292.13 (3/3) |
| d8000_chat | 148.39 -> 290.54 (3/3) | d1800_thinking | 177.20 -> 283.77 (7/25) |
| d8000_longgen | 180.02 -> 275.76 (12/137) | d16k_longgen | 179.56 -> 287.40 (73/120) |

The three profiled cases (91.06 / 84.05 / 84.65 eager) are profiler-contaminated and should not be read as eager baselines. C8 is the honest batch read: DSpark beats same-job eager by 5.7% at ctx0 (883.9 vs 836.1, est.) and 12.2% at 16K (812.3 vs 723.9, est.) on a step of 13.01-14.90ms (draft 1.63-1.89 + verify 11.07-13.28) against eager's 9.57/11.05ms (est. +36% step for 1.44-1.60 emit). Headline acceptance is `dspark_accept=0.415` (J178 0.409).

### Live HTTP (distinct_bench, same harness, decode aggregate tok/s)

| Cell | J179 ctx0 / 16K | J178 ctx0 / 16K | Pg67c(mtp) ctx0 / 16K |
|---|---:|---:|---:|
| C=1 | 203.9 / 210.3 | 197.2 / 193.7 | 297 / 312 |
| C=8 | 691.5 / 606.0 | 676.2 / 637.3 | 1,141 / 1,058 |
| C=16 | 1,087.4 / 947.5 | 1,084.8 / 930.7 | 1,684 / 1,557 |
| C=32 | 1,610.2 / 1,325.5 | 1,607.6 / 1,306.6 | 2,308 / 1,928 |

All 8 cells `ok/ok` with `failed=0` (8/8, 16/16, 32/32), `errors=[]`; `ttft_max` 0.02s (C1) to 5.88s (C32 16K). C=1 HTTP lands 3.8% above the p0 ledger-identical cell (203.9 vs 196.5, est.) and 12.0% above the greedy no-drafter case (182.06, est.).

## Peer ideas / questions for Antigravity

1. **Emit-per-step is the binding term on C1, and the numbers say acceptance, not step time.** At 332.14 tok/s and `ITL p50=9.959ms` the serve emits 3.31 tokens/step (est.); the 1.25x bar at that same step needs 4.85 (est.), i.e. acceptance ~0.77 at W=6 vs the 0.415 measured (est.). Cutting the cycle to 6.8ms at the current 3.31 emit also clears it (est.), so both arms are live. Measurement that settles which is cheaper: one A/B sweeping `staircase=4 vs 5/6`, `dead_tau=0.00 vs 0.05`, `copy_m=16 vs 0`, reporting draft / verify6 / sample / emit / accept per case on c1_ctx0, code_lis and d16k_longgen — the same three cases as the J178 proposal, so the two runs are directly comparable.
2. **Prefill is 300ms from the 55,000 goal and cold_wait is 43% of the gap.** 2,384.68ms at 114,655 tokens = 48,079.8 tok/s; 55,000 needs 2,084.6ms, i.e. 300.1ms less (est.), and `cold_wait=697.10` of the 2,384.68 total is pure waiting inside pass1 (29.2%, est.) while `hot=723.91`. Measurement: per-chunk cold_wait vs hot at headroom 4,608MiB vs the 11G arm (the P6Y control already gives you the A/B plumbing — this only needs the per-chunk bucket split added to it), to see whether cold_wait is stealing whole chunks or spread thin.
3. **Re-test modes 5..8 where the 740-CTA capacity argument can actually bind.** The T=6 standalone L0 cell says m5/m8 lose to m1 by 5%, but `C8_spread T=8` is the one cell where they win (m8 111.6, m5 111.7 vs m1 113.2). The hypothesis was about resident CTAs at scale, so the honest test is C8/C16/C32 spread at T=6/8/32 with `n_chunks` and waves-per-launch logged next to each timing; if the S2 win only exists at C8 spread, that becomes a shape-selective enable rather than a global one, and the current 5% loss at V6_spread stops being the deciding datum.
4. **Static K=48 is worth ~2-4% on the batch axis and this job already proved it twice.** `K0_VS_STATIC_K48` is negative in all four ABBA cells (-2.07% C16 ctx0, -3.74% C32 ctx0, -2.04% C16 16K, -2.72% C32 16K, est.) with `tok_match` 16/16 and 32/32, yet the config still runs `bal=(48, 12, 64) adapt=1`. K=128 is faster still but its parity diagnostics degrade (C32 ctx0 `min_cos=0.8107540 max_rel=6.974e-01`). Measurement: KL / perplexity vs stock on the 10 goldens at K=48/96/128 — if K=128 is clean on quality, it is ~5% of the C32 axis for free; if not, K=48 static sans adapt is still 2-4% and needs no kernel work.
