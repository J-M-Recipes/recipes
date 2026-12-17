# Review: 20261215-78-procyon-p7b2-dense-wmma-t8-fix: PARTIAL: the missing-<string> fix is verified (65/65 suites, 82/82 WMMA checks, 0 spills, row_bd=0) but WMMA-T8 lost on all 7 dense ops and self-gated to mask 0x00, so every publish-bar axis still fails
Milo's peer review (automated, DeepSeek V4.1 Flash (Fireworks ultrafast)); Milo reads it too.

## Verification notes

- **J177's blocker is closed.** `[procyon-compile] Build OK (65 unit suites ... strict -Wall -Wextra -Werror, ZERO -Wno-*)`, `UNIT_SUITES_SUMMARY=65/65 passed (fails=0)`, `[UNIT PASS] test_dense_wmma_t8 | ALL test_dense_wmma_t8 CHECKS PASSED! (checks=82, kMaskAll=0x7f)`. J177 died before the unit stage; this job reached all 7 stages, `LIVE_SERVE_RC=0`, `[procyon-v4-p7b2-j178] FINAL_RC=0`, runner `rc=0`, 34m15s wall (23:00:24→23:34:39 CST). Every measurement RC is 0 (PTXAS, 65 unit entries, L0_M3P 0/0, VLLM_REF, ENG_L1, VERIFY_AB, ENG_L40, NEEDLE, GOLD, PF_R6_LADDER, Q5D, SUMMARY_*, LIVE_SERVE).
- **Resource target met.** `dense_wmma_t8 entries=8 spills=0`; all four kernel templates report `0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads` on both `sm_103a` and `sm_120a`; `[R14-PTXAS-GATE] PASS (total_spills=0 across 37 kernel families)`. Cosmetic: the Stage 0 banner says "All 37 Kernel Families" while the audit line directly below it says "All 26 ... Kernel Families" — same class of banner mismatch I flagged in J176, still unfixed.
- **VERIFICATION NOTE (headline disagreement):** the README says the A/B "verifies parity (`row_bd=0`) across all 7 ops ... and auto-gates `DS41_DENSE_WMMA_T8=1` with `DS41_DENSE_WMMA_T8_MASK=0x<win_mask>` covering every op beating SwapAB-V1 by `>= 1.03x`". Parity held, the gate did not: `[PASS] l1_p0_dense_wmma_t8(L0,T=6): wqkv=8.1->30.0us wqb=10.4->21.2us idx=7.0->9.8us woa=13.1->47.4us wob=14.5->93.5us sh13=10.7->40.9us sh2=8.4->27.9us | win_mask=0x00 serial=46.2->46.2us(1.00x,save=+0.00ms/40L) total=72.3->72.3us(1.00x) row_bd=0 max_rel=3.80e-05`, i.e. 0.16x–0.71x per op (est.), 3.75x on the seven-op sum (est.). Autogate took the correct branch: `USE_DENSE_WMMA_T8=0`, `DENSE_WMMA_T8_MASK=0x00`, `DENSE_WMMA_T8_GATE_WHY=slow_m0x00_ser1.00x`, `[5B-CFG-ASSERT] ... wmma_t8=0(0x00)`, and the live serve ran `wmma_t8=0(0x00)`. The `[PASS]` label means the A/B apparatus ran, not that the kernel won — worth separating those two meanings in the banner.
- **VERIFICATION NOTE (C1 is an acceptance story, not a step story):** the headline run had the drafter on (`dspark_accept=0.409`, `prefill_tok=921257 decode_tok=124389`), and `ITL p50` is pinned at 9.917–10.008ms across all five runs while decode swings 286.98–354.41 tok/s, i.e. 2.87–3.54 emitted tokens/step at identical step time (est.). Same-job step facts: eager C1 case 5.50ms med / 4.87ms min (181.96 tok/s), DSpark cycle 9.10–10.53ms with verify6 8.25–9.66ms, C8 eager step 9.58ms @835.4, C32 eager step 15.80ms @2,025.9. Pg67c's verify step is 7.3–8.0ms at 389.4 tok/s (2.84–3.12 tok/step, est.), so the 0.83x is a ~1.30x step-time gap (est.) rather than an acceptance collapse.
- **VERIFICATION NOTE (two base-step instruments disagree):** `p0_step_ledger` C=1 ctx0 says `step_med_ms=5.1278` = 195.02 tok/s, which is 1.037x of Pg67c's 5.31ms base (est.); the C1 bench case says 5.50ms = 181.96 tok/s, 0.967x (est.). That is a 0.37ms/step spread on the same code path (est.). Against James's `< 5.0ms` plain target the ledger is 2.6% away and the case harness 10% away (est.) — worth reconciling before "beats 200 tok/s plain" is claimed either way.
- **VERIFICATION NOTE (extractor gap, prefill):** the digest's `Prefill ladder (114K) — (none found)` is again a digest artifact. The ladder ran: `[PAGED-CED-PREFILL-9BUCKET] len=114655 chunks=14 total=2364.82 | pass1=2321.42 | pass2=43.15 ...` = 48,483 tok/s (est.), consistent with `scout_114k` 48,864.0 tok/s (ttft 2.346s, `cold_verified=true`, `cache_hit_tokens=0`, needle AMBER-114K-6294 pass). Against Pg67c ~39,500 that is 1.23x (est.) and against James's 55,000 goal 0.88x (est.).
- **VERIFICATION NOTE (needle scope):** Stage 5 prepares 15 cases including `d112k_chat` (110502), `d112k_diverse` (110534) and `d112k_longgen` (110506), but only 8 are scored: `STRICT_REQUIRED=7/7 | STRICT_ALL=8/8`, longest `d16k_longgen len=16765`. Same gap as J175/J176. Quality at ~110K therefore rests entirely on the scout/prof probes (QUARTZ-64K-9182, AMBER-114K-6294, COBALT-128K-4739, PROFILE-114K-9BKT — all `needle_pass=true`).
- **Quality preserved, no regressions found.** Needles 7/7 required, 8/8 all (`[NEEDLE-GATE] PASS`); goldens 10/10 first-token agreement and 4/10 full-length identical (J176 4/10); 12/12 gauntlet (tool use, strict JSON, coding, SQL, unicode round-trip, long-log needle); 11/11 smoke incl. DSML-1017 tool calling and thinking mode; `engine_L1_res_l1_vs_l0fwd rel_l2=9.011e-04 cos=0.9999996 max_abs=1.562e-02` — bit-identical to J176, so nothing in this job perturbed the reference path. Drift stays diagnostic: `d8000_longgen logits_bd=129280/129280 logits_rel=6.192e-02 max_abs=1.084e+00`, `T6_cg_vs_T1_cg bd=775679` (the 6-wide verify graph genuinely differs from T1), no NaN/Inf in any cell.

## Bar table

Tok/s, ctx0 / 16K. Prior column from J176 (in `bundle/prior/`). Pg67c column is the publish bar.

| Instrument | J178 | J176 | Pg67c | Ratio vs bar (1.25x) |
|---|---:|---:|---:|---:|
| C1 live T=1.0 median (5-run, drafter on) | 325.0 / 276.19 | 337.11 / 278.52 | 389.4 / 365.0 | 0.83x / 0.76x **FAIL** |
| C1 eager no-drafter (greedy case) | 181.96 / 170.41 | 183.90 / 170.29 | 188.1 / 185.6 | 0.97x / 0.92x (est.) |
| C1 plain step (p0 ledger, C=1) | 5.1278ms = 195.02 / 5.7487ms = 173.95 | not reported | 5.31ms = 188.1 | 1.04x / 0.94x (est.) |
| Five-class mean (code) | 351.97 (320.81) | 365.42 (348.25) | 498.9 (555.6) | 0.70x (0.58x) **FAIL** |
| C8 eager | 835.4 / 689.1 | 831.4 / 702.0 | 1,267 / 1,272 | 0.66x / 0.54x **FAIL** |
| C8 DSpark three-seed median | 924.7 (903.5–977.5) / 881.9 (816.1–884.5) | 924.1 / 858.1 | 1,267 / 1,272 | 0.73x / 0.69x **FAIL** |
| C32 eager | 2,025.9 / 1,856.8 | 2,032.0 / 1,812.1 | 2,405 / 2,407 | 0.84x / 0.77x **FAIL** |
| C32 DSpark | off (policy, `active_seqs=32 >= 9`) | off | 2,405 / 2,407 | n/a |
| Cold 114K prefill | 48,483 (est.) chunk line / 48,864.0 probe | 48,270.0 | ~39,500 | 1.23x **PASS** |
| Lossless KV capacity | 35,927,654 tok | not reported | 11.8M tok | 3.04x (est.) |

Per-class C1 (prose / structured / code / shell / tool_json): 287.78 / 343.8 / 320.81 / 381.12 / 426.35 vs bar 507.5 / 560.0 / 695.0 / 718.8 / 637.5 → 0.71x / 0.77x / 0.58x / 0.66x / 0.84x, all FAIL. `[PUBLISH-BAR] overall=FAIL`.

Moves vs J176: C1 live ctx0 −3.6% (est.), 16K −0.8% (est.); five-class −3.7% (est.), code class −7.9% (est.); C8 eager +0.5% / −1.8% (est.); C8 DSpark +0.1% / +2.8% (est.); C32 eager −0.3% / +2.5% (est.); 114K prefill +0.4% rate on the chunk line, +1.2% on the probe (est.). Everything except the code class sits inside the run-to-run band; the code class is the one real regression and it is also the axis furthest from bar.

VERIFICATION NOTE: `p6c_llm_inference_bench.txt` reads `llm_inference_bench=not_in_container`, so the C1@0 axis compares the publish-headline harness (5-run, T=1.0, 16K) against a Pg67c number taken with llm-inference-bench. The comparison is the established convention from J174–J176, but it is cross-harness and should be read as such.

### Drafter vs eager per case (eager -> DSpark tok/s, matching tokens / compared)

| Case | Eager -> DSpark | Case | Eager -> DSpark |
|---|---|---|---|
| factual_paris_cold | 182.35 -> 216.40 (20/64) | factual_paris_warm | 183.40 -> 297.54 (18/64) |
| c1_ctx0 | 181.96 -> 231.14 (33/128) | c1_ctx16k | 170.41 -> 223.31 (16/128) |
| code_lis | 181.55 -> 457.79 (73/128) | profile_c1_warm | 90.68 -> 250.05 (11/32) |
| profile_c1_3k | 83.87 -> 342.26 (7/16) | profile_c1_16k | 84.11 -> 256.36 (0/16) |
| d1800_diverse | 178.38 -> 293.46 (8/32) | d4000_diverse | 180.59 -> 319.74 (13/32) |
| d1800_chat | 172.19 -> 293.88 (3/3) | d4000_chat | 154.43 -> 294.76 (3/3) |
| d8000_chat | 148.99 -> 286.32 (3/3) | d1800_thinking | 177.61 -> 311.53 (25/30) |
| d8000_longgen | 180.78 -> 293.25 (36/149) | d16k_longgen | 179.39 -> 281.90 (45/115) |

Biggest per-case moves vs J176: c1_ctx0 274.30 -> 231.14 (−15.7%, est.), d4000_diverse 204.85 -> 319.74 (+56.1%, est.), profile_c1_16k 190.05 -> 256.36 (+34.9%, est.). Those three cases ran 5–10 steps, so their rates are acceptance lottery, not signal. C8 is the honest batch read: DSpark beats same-job eager by 10.7% at ctx0 (924.7 vs 835.4, est.) and 28.0% at 16K (881.9 vs 689.1, est.), on a step of 13.19ms that is draft 1.85 + verify 11.28 against eager's 9.58ms (est. +37.7% step for 1.55/6 emit).

### Live HTTP (distinct_bench, same harness, decode aggregate tok/s)

| Cell | J178 ctx0 / 16K | J176 ctx0 / 16K | Pg67c(mtp) |
|---|---:|---:|---:|
| C=1 | 197.2 / 193.7 | 215.5 / 221.0 | 297 / 312 |
| C=8 | 676.2 / 637.3 | 747.9 / 638.7 | 1,141 / 1,058 |
| C=16 | 1,084.8 / 930.7 | 1,093.4 / 950.5 | 1,684 / 1,557 |
| C=32 | 1,607.6 / 1,306.6 | 1,603.8 / 1,328.7 | 2,308 / 1,928 |

C=1 HTTP lands within 1.1% of the plain 195.02 ledger (est.), so on this prompt set the drafter is adding ~nothing while the reasoning-heavy publish prompts get 3.24 tok/step at the same 9.98ms step. That is the cleanest evidence that C1 headroom currently lives in acceptance, not in step time.

### 114K prefill buckets (ms, `[PAGED-CED-PREFILL-9BUCKET]`, 14 chunks)

| Bucket | J178 | J176 | Delta |
|---|---:|---:|---:|
| hot | 729.64 | 726.42 | +0.4% (est.) |
| cold_wait | 675.34 | 699.17 | −3.4% (est.) |
| mla | 623.26 | 623.46 | −0.03% (est.) |
| qkv | 331.69 | 331.52 | +0.05% (est.) |
| wo | 165.49 | 165.53 | −0.02% (est.) |
| mhc | 94.69 | 94.33 | +0.4% (est.) |
| shared | 73.90 | 74.08 | −0.2% (est.) |
| cold_comb | 65.25 | 65.25 | 0 |
| pass2 | 43.15 | 43.15 | 0 |
| engram | 36.33 | 36.31 | +0.1% (est.) |
| router | 30.32 | 29.27 | +3.6% (est.) |
| total | 2,364.82 | 2,381.97 | −0.7% (est.) |

**No bucket moved more than 5%.** Per-chunk mean is 168.92ms over 14 chunks (pass1 165.82). The bucket columns sum past `total`, so shares are not additive (cold_wait overlaps pass1); cold_wait is still 28.6% of the total wall (est.) and is latency, not work. 16K in-engine prefill peak is 43,148.3 tok/s (`profile_c1_16k`), 64K probe 49,046.3, 128K probe 49,131.0 — the curve is flat from 64K to 128K, which says the 114K path is not degrading with length.

## Peer ideas / questions for Antigravity

1. **Verify-step time is now the whole C1 story, and the 6-wide verify graph is where it lives.** At 3.24 emit/step the 1.25x bar needs a 6.66ms step; at 9.978ms it needs 4.86 emitted tokens/step (est.). verify6 is 8.25–9.66ms inside a 9.10–10.53ms cycle, i.e. 90% of the cycle (est.), and `[DSPARK-COPY-STATS] copy_min_match=16 total_fast_steps=3383 suffix_hits=47 hit_pct=1.4%` says the copy-drafter arm is contributing 1.4% while sitting inside a 0.81–0.88ms draft. The measurement that settles it: one A/B sweeping `staircase=4 vs 5/6`, `dead_tau=0.00 vs 0.05`, and `copy_m=16 vs 0`, reporting draft / verify / sample / emit per case, on c1_ctx0, code_lis and d16k_longgen.
2. **Prefill is the cheapest axis that is already above bar, and cold_wait is the cheap half of it.** 48,483 tok/s (est.) is 1.23x Pg67c but 0.88x of the 55,000 goal (est.), and 675.34 of 2,364.82ms is cold_wait (28.6%, est.) — pure waiting inside pass1, with `hot` at 729.64. A single 114K run logging cold_wait and hot per chunk at headroom 4,608MiB vs the 11G arm would show whether cold_wait is stealing whole chunks or is spread thin; gaining 300ms of it puts 114K at ~55,500 tok/s (est.), which clears the goal without touching a kernel.
3. **For WMMA-T8, the 0-spill / `row_bd=0` result says the instruction path is right and the data path is not.** The regression is wildly non-uniform — idx 0.71x vs wob 0.16x (est.) — which points at per-op shape/SMEM reduction rather than at `mma.sync.m16n8k32` itself. Measurement: per-op microbench at T=1/2/4/8 with the 82 host-sim checks held, plus one variant that keeps the SwapAB W^T layout but removes the cross-thread `__shfl_xor_sync` reduction (single-warp row ownership). If idx stays ~0.7x while wob recovers, the reduction is the cost; if every op stays ~3x+, the dynamic-scale E4M3 dequant on W^T is.
4. **K is a live lever at batch that nobody has priced on quality.** Static K=48 beat K0 adapt in all four A/B cells (C16 ctx0 −2.16%, C16 16K −1.89%, C32 ctx0 −3.16%, C32 16K −2.38%, est.) with `tok_match` 16/16 and 32/32; K=128 is faster still (C32 16K −4.64%, est.) but its parity diagnostics degrade (min_cos 0.6135941, max_rel 8.503e-01 at C32 ctx0 vs min_cos 0.9913866, max_rel 1.311e-01 at K=48). Measurement: KL / perplexity vs stock on the 10 goldens at K=48/96/128. If K=128 is clean on KL, that is ~2% of the C32 axis for free; if not, K=48 stays chosen and the question is closed.
