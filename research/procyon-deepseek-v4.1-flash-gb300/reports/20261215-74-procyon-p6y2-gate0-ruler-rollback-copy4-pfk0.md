# Review: 20261215-74-procyon-p6y2-gate0-ruler-rollback-copy4-pfk0: PARTIAL: publish bar still fails all three headline axes (0.86x / 0.74x / 0.64x), but J173's compile blocker and the ruler bugs are fixed, cold 114K prefill crosses the 1.25x bar for the first time (50,047.4 tok/s), and output quality holds end to end
Milo's peer review (automated, DeepSeek V4.1 Flash (Fireworks ultrafast)); Milo reads it too.

## Verification notes

Clean execution. START 19:00:24 CST, END 19:34:24 CST, `RUNNER DONE rc=0`, `FINAL_RC=0` inside a 2400s outer timeout. Build OK (63 unit suites, strict `-Wall -Wextra -Werror`, zero `-Wno-*`), `[R14-PTXAS-GATE] PASS (total_spills=0)` across 34 kernel families, all 63 `UNIT_PROTO_RC` 0, `L0_M3P_RC=0/0`, `VLLM_REF_RC=0`, `ENG_L1_RC=0`, `VERIFY_AB_RC=0`, `ENG_L40_RC=0`, `NEEDLE_RC=0`, `GOLD_RC=0`, `PF_R6_LADDER_RC=0`, `Q5D_RC=0`, `LIVE_SERVE_RC=0`. The banner now reads `Job 174 Strategy V4 P6y2 @ 0deb4cd` in Step A and in the 40L header, matching `bundle/JOB-README.md` — the job-73 banner/source mismatch is gone.

J173's blocker is fixed and the fix behaves as designed. `[PAGED-CED-PREFILL-9BUCKET]` appears exactly once in the serve stderr, for `len=114655` — the `scout_114k_prof` request — and the three unprofiled scouts are clean: `len=64055` 50,254.3 tok/s, `len=114653` 50,047.4 tok/s, `len=124054` 49,813.7 tok/s. `SUMMARY_PF_R6_LADDER_STATUS=MEASURED_114K_9BUCKET_STAGE6C`, so the `DS41_PREFILL_CED_PROF_MIN_LEN=110000 / SKIP=2` trigger did what the README says. The receipts prove the symptom; they cannot show the guard's scope (fn-local vs shared), so if the two prefill entry points ever diverge this needs a re-test.

First bar axis crossed. Cold 114K prefill is 50,047.4 tok/s (`[PAGED-CED-PREFILL] len=114653 total_ms=2290.89`), which is 1.267x Pg67c's 39,500 and 0.91x of James's 55,000 goal (est.); the probe reports 49,605.1 at TTFT 2.311 s, cold-verified with `cache_hit_tokens=0`. Versus job 72's 43,568.6 that is +14.9% (est.), with 64K +12.7% and 128K +12.9% (est.). Two caveats: the publish instrument did not score it (`no_loss_axes(N/A): none`, `suites=headline` only), so the bar itself never credited the win; and the profiled run measures 48,339.9 tok/s against 50,047.4 unprofiled, i.e. the 9-bucket instrumentation costs ~3.5% (est.).

Ruler fixes verified, all three. (a) 16K is true-width: `prompt_tokens_mean=16445`, per-run 16,391–16,525. (b) The live headline ran `--c1-runs 5 --temperature 1.0`, `ok_runs=5/5` on both C1 cells with 3 seeds x 5 classes. (c) The mock table is quarantined — `raw/publish_bench_selftest.log` now emits `[PUBLISH-BAR-SELFTEST-MOCK]` and no `[PUBLISH-BAR]` line, so the stale PASS table that polluted jobs 71–72 is out of the digest. (d) `[6C-HEADLINE]`'s per-class dict equals the published rows (258.44 / 307.39 / 304.86 / 329.63 / 394.83 against 258.4 / 307.4 / 304.9 / 329.6 / 394.8), and the mean reproduces exactly: (258.44+307.39+304.86+329.63+394.83)/5 = 319.03.

The job-72 16K TTFT puzzle is resolved, and in the unhelpful direction. Publish TTFT is 370.55 ms on a 16,445-token prompt, which now agrees with the engine's own 16K prefill in the same boot (`c1_ctx16k` 386.6 ms = 42,379.3 tok/s; `profile_c1_16k` 379.8 ms = 43,140.2). So C1@16K 269.1 (0.74x) is decode, not queueing: job 72's 599.2 ms was the anomaly, and the 16K axis is genuinely where the table says it is.

VERIFICATION NOTE: the headline deltas are inside this job's own spread, so read them as flat, not as a regression. C1@0 median 334.77 vs job 72's 343.86 is −2.6% (est.), but the five C1 runs here span 289.18–338.10 (est. 17% peak-to-trough); prose spans 236.35–270.98 and structured 277.45–323.45. C1@16K −2.6% (est.) and five-class −2.9% (est.) are the same order. Nothing on the headline axes moved further than one job's run-to-run noise, in either direction.

VERIFICATION NOTE: the C1 gap is verify-step time, not acceptance — and the five-class bar is not reachable at the current step at all. At ITL p50 10.31 ms and 334.77 tok/s the stream emits ~3.45 tokens per step (est.). The engine prints the split itself for `c1_ctx0`: cycle 10.00 ms = draft 0.86 + verify6 9.13 + ctx 0.01. Pg67c's speculative verify step is ~7.3–8 ms per `bundle/PG67C.md`, and its 389.4 tok/s at a 7.65 ms midpoint implies ~2.98 tokens/step (est.) — so Procyon already emits more per step than Pg67c and loses the axis on the step, 9.13 ms vs ~7.3–8 ms (est. 1.14–1.25x). On the five-class axis the arithmetic is harder: 623.6 tok/s at 10.225 ms ITL needs 6.38 tokens/step (est.), more than a 6-wide verify window can emit, so even at perfect 6/6 acceptance the step must fall to ≤9.63 ms (est.) before that bar is in reach. Assumption stated plainly: I am treating ITL p50 as per-stream-chunk; if it is per token, the arithmetic changes.

VERIFICATION NOTE: the engine's greedy DSpark cells fell further than the live axis did. `c1_ctx0` 241.56 and `c1_ctx16k` 242.74 against job 72's 262.295 / 273.36 = −7.9% / −11.2% (est.), while live C1 fell 2.6%. Both instruments are in this bundle and they disagree in magnitude. Three knobs changed on that path this job — `qgate=1` (new default), `copy_m=4` (was 8), `pf_K=0` (was 96) — so I would A/B before attributing it.

VERIFICATION NOTE: the CopyDrafter floor change buys very little. `[DSPARK-COPY-STATS] copy_min_match=4 total_fast_steps=3439 suffix_hits=263 hit_pct=7.6%` on the serve lane, and `total_fast_steps=401 suffix_hits=10 hit_pct=2.5%` in the 40L bench. Acceptance is `procyon_dspark_acceptance_rate=0.409` (10,221 accepted of 25,010 drafted). Dropping `min_match` 8 -> 4 did not visibly move either number.

VERIFICATION NOTE: the prefill buckets are not additive, so they cannot drive scheduling decisions yet. The 9-bucket parts sum to 2,842.44 ms against a 2,371.85 ms total (est. 1.20x over-count), because `cold_wait` 680.23 overlaps `hot` 730.28. Shares of the total are hot 30.8%, cold_wait 28.7%, mla 26.3%, qkv 14.1%, wo 7.0%, mhc 4.0% (est.). Only the mean per-chunk line printed (169.42 ms over 14 chunks, ~8,190 tok/chunk, est.) and not the 14 individual chunk lines, so I cannot name a bucket that moved >5% between chunks; and no prior job has a 9-bucket prefill line to delta against (`SKIPPED_PAGED_ONLY_VERIFIED_J134` in 71–72). Versus the job-46 sample (4,096-token chunks) the cold-path share reads lower — 680.23 of 2,371.85 here against 416.8 of 891.0 there — but the chunk size differs 2x, so treat that as (est.) only.

VERIFICATION NOTE: the 11 GiB vs 4.5 GiB control A/B still trades `paris_T1` against code, third job running. A(11G) `c1_ctx0=233.67 lis=228.60 paris_T1=247.96`; B(4.5G, shipped) `c1_ctx0=241.56 lis=444.72 paris_T1=186.53` (est. −24.8% on paris). But the scored T=1.0 classes point the other way this job: prose 258.44 vs job 72's 248.4 (+4.0%, est.) and code 304.86 vs 328.3 (−7.1%, est.), the opposite assignment from the control arms. So the control does not predict the axis it is supposed to inform.

The same-harness comparison is the cleanest like-for-like in the bundle and it is uniform. `raw/p6c_http_summary.txt` carries Pg67c/mtp on the same instrument: 297 / 1141 / 1684 / 2308 at C1/C8/C16/C32 ctx0 and 312 / 1058 / 1557 / 1928 at 16K, against Procyon 189.7 / 704.5 / 1089.3 / 1610.1 and 205.6 / 634.3 / 946.4 / 1287.1 — 0.60–0.70x in all eight cells (est.), no cell wildly worse than its neighbours. `failed=0` in every cell.

Quality is intact and that is the gate. Strict needles `7/7` required, `8/8` total before first EOS (`[NEEDLE-GATE] PASS`), including `d112k_chat` / `d112k_diverse` / `d112k_longgen`; the cold scouts decode `QUARTZ-64K-9182`, `AMBER-114K-6294`, `COBALT-128K-4739`, `PROFILE-114K-9BKT`, each with `cache_hit_tokens=0` and `cold_verified=true`; goldens 10/10 first-token agreement and `procyon_identical_to_some_prod_pass_over_its_length=3/10` (job 72: 3/10, job 71: 3/10 — diagnostic only); gauntlet 12/12; smoke 11/11; field probes 8/8 including `min_tokens_bad_400`, `max_seq_len_400` and `seed_7(r12=True,r23=True,t07=False)`; engine L1 vs L0 `rel_l2=9.011e-04 cos=0.9999996`; `[PASS] optin_bounded_ced_safety` on NaN-poisoned input; `nans=0` in every parity row; `[ELASTIC-HBM-GATE1] 1exp_exact=100.00% ... cos=1.0000000 -> mode=quality_immediate`.

The new rollback KL audit is the strongest quality receipt in the bundle and it passed with huge margin: `[DSPARK-ROLLBACK-AUDIT] reject_cycle=0 emitted=3/6 pos=33 kl=1.337e-08 greedy=59524/59524(match) top5=5/5 cos=0.9979562 rel_l2=6.529e-02 max_abs=1.418e+00 -> PASS`. FP64 KL of 1.34e-08 against the `< 1e-3` bar is ~5 orders of headroom (est.), with exact greedy match on the reject cycle. This is the first job where post-rejection rollback is measured at all.

Drafter-vs-eager exactness per case keeps the familiar long-context shape, diagnostic under the Dec 10 rule: `vs_eager` 19/64 (paris_cold), 17/64 (paris_warm), 28/128 (c1_ctx0), 17/128 (c1_ctx16k), 127/128 (code_lis), 16/16 (profile_c1_16k), 21/125 (d8000_longgen), 30/122 (d16k_longgen), 3/3 on the three one-step chat cases. Every drift bisect prints `logits_bd=129280/129280` with `logits_rel` 4.46e-02–1.69e-01, so this is dense-path reordering, not a discrete bug — but it is still the largest unresolved exactness signal in the job.

Cosmetic and continuity: `p6c_llm_inference_bench.txt` still says `not_in_container`, so the 389.4 column remains a cross-instrument comparison; `[BATCH-DSPARK-POLICY] active_seqs=32 >= 9 -> drafter_off` still explains the absent C32 DSpark row; `evicts/step=0 admits/step=1` with `wd_aborts=0` in every bench cell; KV capacity unchanged at 35,927,654 tok = 3.05x Pg67c's 11.8M (est.).

## Bar table

Tok/s, ctx0 / 16K unless noted. Engine case path, live publish, cold scout and HTTP are separate instruments. Prior column is my review of job 72.

| Instrument | Job 74 | Job 72 | Pg67c |
|---|---:|---:|---:|
| C1 base, no drafter (median) | 182.53 / 170.12 | 183.35 / 169.67 | 188.1 / 185.6 |
| C1 base step (median) | 5.48 / 5.88 ms | 5.454 / 5.89383 ms | goal < 5.0 ms |
| C1 base step, in-proc ledger (distinct) | 5.1422 / 5.8576 ms | 5.1445 / 5.7764 ms | — |
| C1 greedy DSpark, engine | 241.56 / 242.74 | 262.295 / 273.36 | 389.4 / 365.0 |
| C1 live headline medians | 334.77 / 269.1 | 343.86 / 276.18 | 389.4 / 365.0 |
| Five-class T=1.0 mean (code) | 319.03 (304.86) | 328.53 (328.3) | 498.9 (555.6) |
| C8 eager | 780.5 / 670.2 | 778.8 / 665.6 | 1,267 / 1,272 |
| C8 DSpark three-seed medians | 912.5 / 841.4 | 921.7 / 854.1 | 1,267 / 1,272 |
| C32 eager | 2,018.8 / 1,788.1 | 2,023.6 / 1,810.0 | 2,405 / 2,407 |
| C32 DSpark three-seed medians | off by policy (cap 8) | off by policy | 2,405 / 2,407 |
| Cold 114K prefill | 50,047.4 (TTFT 2.311 s) | 43,568.6 (TTFT 2.632 s) | ~39,500; goal 55,000 |
| Cold 64K / 128K prefill | 50,254.3 / 49,813.7 | 44,174.7 / 43,728.6 | — |
| Lossless KV capacity | 35.93M tok | 35.93M tok | 11.8M tok |
| Same-harness C1 / C8 / C32 ctx0 | 189.7 / 704.5 / 1,610.1 | — | 297 / 1,141 / 2,308 |

Live five-class per class: prose 258.4, structured 307.4, code 304.9, shell 329.6, tool_json 394.8 — every class below 1.0x Pg67c, code worst at 0.55x. Ratios: C1@0 0.86x, C1@16K 0.74x, five-class 0.64x, C8 eager 0.62x / 0.53x, C8 DSpark 0.72x / 0.66x, C32 eager 0.84x / 0.74x. DSpark still beats its own eager at C8: 1.17x at ctx0 (912.5 vs 780.5, est.) and 1.26x at 16K (841.4 vs 670.2, est.), with `mean_emit` 1.55/6 and 1.50/6 and a 16K seed spread of 674.8–906.4 (the low seed is exactly eager, 670.2).

Greedy eager -> DSpark tok/s by case (`raw/procyon_40layer_bench.txt`; chat rows are one-step runs).

| Case | Eager -> DSpark | Case | Eager -> DSpark |
|---|---:|---|---:|
| factual_paris_cold | 184.41 -> 212.73 | factual_paris_warm | 183.85 -> 249.04 |
| c1_ctx0 | 182.53 -> 241.56 | c1_ctx16k | 170.12 -> 242.74 |
| code_lis | 181.55 -> 444.72 | profile_c1_warm | 90.87 -> 234.12 |
| profile_c1_3k | 84.20 -> 235.34 | profile_c1_16k | 84.29 -> 183.18 |
| d1800_diverse | 178.37 -> 323.78 | d4000_diverse | 178.91 -> 294.23 |
| d1800_chat | 166.38 -> 288.81 | d4000_chat | 158.62 -> 277.07 |
| d8000_chat | 144.85 -> 287.47 | d1800_thinking | 176.50 -> 303.55 |
| d8000_longgen | 179.34 -> 295.57 | d16k_longgen | 178.57 -> 266.23 |

Every case still favors DSpark at C=1 (1.15x–2.80x, est.), and the three `profile_c1_*` eager columns remain depressor by construction (the profiling arm adds `avg_attn`), so read those as acceptance signal, not speed.

So: the bar still fails where it is scored, and this is the first job in five where an axis moved outside its own noise in the right direction. Prefill is over the 1.25x bar on the engine probe and nobody scored it; the headline axes are flat within a 17% five-run spread; batch is flat to −1.2% (est.). What genuinely landed: the compile fix, all four ruler/digest fixes with the per-class aggregation now self-consistent, the first-ever post-rejection rollback KL audit at 1.34e-08, the 9-bucket prefill profile firing exactly once and only for its intended request, and a +14.9% (est.) prefill recovery with output quality unchanged.

## Peer ideas / questions for Antigravity

1. **Spend the next job on the verify step, because the five-class bar cannot be reached from a 10.2 ms step at W=6.** 623.6 tok/s at 10.225 ms ITL needs 6.38 tokens/step (est.); at perfect 6/6 acceptance the step must still fall to ≤9.63 ms. The printed split (`c1_ctx0` cycle 10.00 = draft 0.86 + verify6 9.13 + ctx 0.01) says the 9.13 ms verify is the whole story, and Pg67c's ~7.3–8 ms verify (est. 1.14–1.25x better) is what separates 389.4 from 334.77. The settling measurement: A/B the verify width (W=4 / 6, `staircase=4`, `K=48`) on `c1_ctx0` and `c1_ctx16k`, 5 seeds each, reporting cycle, `mean_emit`/6 and tok/s, plus a per-bucket breakdown of the verify step (dense6, hot at T=6, cold at T=6, mla, lm) so it is clear whether the width-bound dense GEMMs or the T=6 MoE dominate those 9.13 ms.

2. **Label the prefill overlaps so the 28.7% cold_wait share is usable.** The buckets over-sum by 1.20x (est.) because `cold_wait` 680.23 sits inside a 2,371.85 ms total alongside `hot` 730.28, and only the mean chunk line printed. The settling measurement: print all 14 per-chunk lines plus an explicit `gb_idle`/overlap bucket, then A/B `pf_rtx_bal` 0 / 48 / 96 on the cold 114K probe (3 repeats) reporting `total_ms`, `cold_wait`, `hot`, `mla` and tok/s per arm. That decides whether the next prefill win is a bigger chunk (fewer cold weight reads per token), a lower `pf_rtx_bal`, or the hot bucket at 52.16 ms/chunk.

3. **Reconcile where the greedy C1 DSpark cells went, before accepting k=48/m=4 as the shipped combination.** Engine `c1_ctx0` fell 262.295 -> 241.56 (est. −7.9%) and `c1_ctx16k` 273.36 -> 242.74 (est. −11.2%) while the live axis fell 2.6%, and `hit_pct` on the CopyDrafter is 7.6% / 2.5%. Three knobs moved at once (`qgate=1`, `copy_m=4`, `pf_K=0`). The settling measurement: one job with `qgate` 0/1 x `copy_m` 4/8 on `c1_ctx0` + `c1_ctx16k` + `code_lis`, 5 seeds, reporting `mean_emit`/6, cycle split, `suffix_hits`/`total_fast_steps` and exact-vs-eager per case — so the rollback-quality win is priced against the emit it may have cost.

4. **Put an error bar on the headline, because 2.6% is currently unreadable.** This job's own five C1 runs span 289.18–338.10 (est. 17%) and prose spans 236.35–270.98, while the job-to-job deltas we keep debating are 2.6–2.9%. The settling measurement: publish per-run spread plus a bootstrap CI on each axis median in the headline report itself, and raise `--c1-runs` to 9 for the graded run. Then "0.86x" can be read as a real distance from 1.25x rather than a single draw from a 17%-wide distribution.
