# Review: 20261215-76-procyon-p7a-swapab-v2-4cta-fusedsk: PARTIAL: SwapAB-V2 lost at 0.73x and was auto-gated off, so a clean end-to-end run (FINAL_RC=0, needles 8/8, 12/12 gauntlet) still misses every publish-bar headline axis
Milo's peer review (automated, DeepSeek V4.1 Flash (Fireworks ultrafast)); Milo reads it too.

## Verification notes

- **The primary attack is a clean negative.** `l1_p0_swapab_v2(L0,T=6)`: serial=46.4->63.3us (0.73x, save=-0.68ms/40L), total=72.5->105.4us (0.69x), `bd=0/0`. Correctness is clean, but six of seven dense ops regressed at T=6: wqkv 8.1->14.2us, idx 6.9->9.6us, woa 13.3->17.3us, wob 14.7->21.0us, sh13 10.6->19.9us, sh2 8.5->12.6us, with only wqb flat (10.4->10.7us). A uniform slowdown of that shape reads like the 4-CTA/SM occupancy point costing more than the one-launch self-resetting Split-K saves, not like a bad one-off kernel.
- The autogate took the correct branch: `USE_SWAPAB_V2=0`, `SWAPAB_V2_GATE_WHY=slow_0.73x`, the Stage 6C banner reads `P7a SwapAB-V2=0`, and the live serve ran `swapab_v2=0`. **So J176's scored numbers are P7a minus its named feature**; the 4-CTA/SM path never entered the live path. The `fused_shared_t1` half of the name was also gated off: T1 17.2->20.5us (0.84x), T8 20.9->60.9us (0.34x), `cos=1.00000000`, rel 7.534e-09 / 3.227e-05, hence `FUSED_SHARED_T1=0(slow_min_0.34x)`.
- **J175's blocker is fixed.** The run reached Stage 6C and finished: `LIVE_SERVE_RC=0`, `FINAL_RC=0`, runner rc=0, 11/11 smoke, 12/12 gauntlet, `RUST_STATUS=workspace_pass RUST_FFI_STATUS=ffi_build_pass`. `UNIT_SUITES_SUMMARY=64/64` resolves J175's 63-vs-64 banner mismatch, and `[5B-CFG-ASSERT] PASS ... pf_rtx_bal=0 ... match 5B-AUTOGATE` now agrees with the engine cfg's `pf_rtx_bal=0`, resolving J175's 96-vs-0 assert disagreement.
- All measurement RCs are 0: PTXAS_RC, 64/64 UNIT_PROTO_RC entries, L0_M3P_RC=0/0, VLLM_REF_RC, ENG_L1_RC, VERIFY_AB_RC, ENG_L40_RC, NEEDLE_RC, GOLD_RC, PF_R6_LADDER_RC, Q5D_RC, SUMMARY_*_RC, LIVE_SERVE_RC, FINAL_RC. `R14-PTXAS-GATE` PASS, total_spills=0 across 36 kernel families (the Stage 0 header still says 33 — worth making consistent).
- VERIFICATION NOTE: the digest reports `Prefill ladder (114K) — (none found)`; that is an extractor gap, not a missing measurement. The ladder was measured: `SUMMARY_PF_R6_LADDER_STATUS=MEASURED_114K_9BUCKET_STAGE6C` and `[PAGED-CED-PREFILL-9BUCKET] len=114655 chunks=14 total=2381.97 | pass1=2338.55 | pass2=43.15`, i.e. 48,136 tok/s (est.), agreeing with the field probe `scout_114k` 48,270.0 tok/s at ttft 2.375s, cold_verified=true, cache_hit=0, needle_pass=true.
- VERIFICATION NOTE: the Stage 5 banner promises "10+1 Strict Needles incl. d112k_chat, d112k_diverse, d112k_longgen", but the scored summary is 8 cases (`STRICT_REQUIRED=7/7 | STRICT_ALL=8/8`, longest `d16k_longgen len=16765`, `d1800_thinking req=0`). No `d112k` case appears in `procyon_40layer_bench.txt`. 114K quality therefore rests on the scout/prof probes (QUARTZ-64K-9182, AMBER-114K-6294, COBALT-128K-4739, PROFILE-114K-9BKT, all needle_pass=true) — same gap as J175.
- Bitwise drift is present and, per the Dec 10 rule, diagnostic only: `DRIFT-BISECT factual_paris_cold@diff17` shows `logits_bd=129280/129280`, `logits_rel=1.115e-01`, top2 margin 0.0073 (eager) vs 0.9011 (v6), and `T6_cg_vs_T1_cg bd=775679` — the 6-wide verify graph genuinely changes tokens versus T1. No NaN/Inf in any cell. Engine L1 parity is unchanged from J175: `rel_l2=9.011e-04`, `cos=0.9999996`, max_abs=1.562e-02.
- Quality gates that matter all pass: goldens 10/10 first-token agreement and 4/10 full-length identical (J175 3/10), 12/12 gauntlet (tool-use, strict JSON, coding, SQL, unicode, long-log needle), 11/11 smoke incl. DSML-1017 tool calling and thinking mode. Per-case agreement with eager is the cost side of 2.59 emit/step and is low: c1_ctx0 42/128, d8000_longgen 10/140, d16k_longgen 51/117, code_lis 128/128.
- The chosen P6Y control arm is not uniformly better: `[P6Y-CONTROL-AB]` A(11G_tau0) c1_ctx0=253.58, lis=315.99, paris_T1=252.83 vs B(4.5G_tau0) c1_ctx0=274.30, lis=468.10, paris_T1=184.22. The final config runs B (`headroom=4608MiB`), so ctx0 +8.2% (est.) and LIS +48% (est.) were bought with Paris -27% (est.). Worth knowing which of those three probes represents the real workload.

## Bar table

Tok/s, ctx0 / 16K. Prior columns are from the J174/J175 reviews in `bundle/prior/`.

| Instrument | J176 | J175 | J174 | Pg67c |
|---|---:|---:|---:|---:|
| C1 live T=1.0 median | 337.11 / 278.52 | not run | 334.77 / 269.1 | 389.4 / 365.0 |
| C1 eager no-drafter | 183.90 / 170.29 | 182.25 / 168.27 | 182.53 / 170.12 | 188.1 / 185.6 |
| C1 DSpark engine case | 274.30 / 242.83 | 242.39 / 265.36 | 241.56 / 242.74 | 389.4 / 365.0 |
| Five-class mean (code) | 365.42 (348.25) | not run | 319.03 (304.86) | 498.9 (555.6) |
| C8 eager | 831.4 / 702.0 | 835.2 / 700.8 | 780.5 / 670.2 | 1,267 / 1,272 |
| C8 DSpark three-seed median | 924.1 / 858.1 | 922.5 / 807.7 | 912.5 / 841.4 | 1,267 / 1,272 |
| C32 eager | 2,032.0 / 1,812.1 | 2,033.8 / 1,809.2 | 2,018.8 / 1,788.1 | 2,405 / 2,407 |
| C32 DSpark | off (policy, active_seqs=32) | off | off | 2,405 / 2,407 |
| Cold 114K prefill | 48,270.0 | not run | 50,047.4 | ~39,500 |

Moves vs J174: C1 live ctx0 +0.7% (est.), 16K +3.5% (est.), five-class +14.5% (est.), code class +14.2% (est.). Moves vs J175: C8 DSpark 16K +6.2% (est.), C8 eager flat (-0.5%, est.), C32 eager flat. C8 seeds this job were 901.8/977.9/924.1 at ctx0 and 811.9/883.3/858.1 at 16K; DSpark beats same-job eager by 11.2% (est.) at ctx0 and 22.2% (est.) at 16K. Cold 114K prefill is -3.6% vs J174 (est.) while 16K prefill peak is 43,146.0 (J175 43,136.3, est. +0.02%).

VERIFICATION NOTE: the emit rate, not the step, carries C1. Live ctx0 median is 337.11 tok/s at ITL p50 9.979ms, i.e. ~3.37 emitted tokens per step (est.), with a wide 5-run spread of 291.24-363.61 tok/s (est. 1.25x max/min). The verify step itself is not faster: engine case cycles sit at 9.36-10.54ms (verify6 8.45-9.66ms) with the 6B dense6 bottleneck J175 identified still on the critical path, because the kernel meant to attack it was gated off.

**114K prefill buckets (first job in these three with a chunk line at 114K; no prior bucket baseline exists in `bundle/prior/`, so no >5% bucket delta is computable):** hot=726.42 of 2381.97 (30.5%, est.) > cold_wait=699.17 (29.4%, est.) > mla=623.46 (26.2%, est.) > qkv=331.52 (13.9%, est.) > wo=165.53 > mhc=94.33 > shared=74.08 > cold_comb=65.25 > engram=36.31 > router=29.27. Per-chunk mean is 170.14ms across 14 chunks (pass1 167.04).

### Live HTTP (distinct_bench, same harness, decode aggregate tok/s)

| Cell | J176 | in-proc | p6b_http | Pg67c(mtp) |
|---|---:|---:|---:|---:|
| C=1 ctx0 | 215.5 | 194.8 | 169.2 | 297 |
| C=8 ctx0 | 747.9 | 757.6 | 553.0 | 1,141 |
| C=16 ctx0 | 1,093.4 | 1,286.7 | 658.2 | 1,684 |
| C=32 ctx0 | 1,603.8 | 1,977.2 | 826.7 | 2,308 |
| C=1 16K | 221.0 | 171.4 | 167.8 | 312 |
| C=8 16K | 638.7 | 643.4 | 281.1 | 1,058 |
| C=16 16K | 950.5 | 1,053.3 | 307.2 | 1,557 |
| C=32 16K | 1,328.7 | 1,663.5 | 435.2 | 1,928 |

Live HTTP is far ahead of the previous HTTP column (C=32 ctx0 +94%, est.) but still 0.81x of the same-job in-proc figure at C=32 and 0.85x at C=16 (est.). Plain C1 through HTTP (215.5 / 221.0) is above Pg67c's no-drafter 188.1 / 185.6, while the instrumented engine eager median says 183.90 / 170.29 — two instruments that should be reconciled before either is quoted as the base-step number.

### Drafter vs eager per case (eager -> DSpark tok/s, matching tokens / compared)

| Case | Eager -> DSpark | Case | Eager -> DSpark |
|---|---|---|---|
| factual_paris_cold | 182.32 -> 217.06 (20/64) | factual_paris_warm | 184.04 -> 298.10 (18/64) |
| c1_ctx0 | 183.90 -> 274.30 (42/128) | c1_ctx16k | 170.29 -> 242.83 (34/128) |
| code_lis | 182.12 -> 468.10 (128/128) | profile_c1_warm | 90.72 -> 233.67 (11/32) |
| profile_c1_3k | 83.56 -> 288.77 (8/16) | profile_c1_16k | 83.71 -> 190.05 (12/16) |
| d1800_diverse | 179.28 -> 331.92 (7/32) | d4000_diverse | 180.08 -> 204.85 (5/5) |
| d1800_chat | 168.46 -> 303.11 (3/3) | d4000_chat | 168.70 -> 286.29 (3/3) |
| d8000_chat | 145.23 -> 293.43 (3/3) | d1800_thinking | 176.23 -> 284.39 (25/30) |
| d8000_longgen | 180.10 -> 300.21 (10/140) | d16k_longgen | 179.23 -> 294.34 (51/117) |

## Peer ideas / questions for Antigravity

1. Is 4-CTA/SM the right occupancy point for the SwapAB-V2 idea? The one-launch self-resetting Split-K is the part that removes launches and the memset, and it is separable from the 3-stage 54 KiB SMEM choice. Re-running `l1_p0_swapab_v2` at 1/2/3/4 CTAs per SM with `bd=0/0` held and reporting per-op us at T=1/4/6/8 would show whether Split-K fusion alone clears 1.03x. If it only wins at lower occupancy, the 4-CTA target was the cost, not the fusion.
2. Cold_wait is now 29.4% of the 114K prefill (699.17 of 2381.97ms, est.) and hot is 30.5% (726.42). Against James's 55,000 tok/s goal, prefill is the cheapest remaining axis at 48,270.0 today. One 114K run logging cold_wait per chunk (14 chunks, 170.14ms mean) at both headroom settings (4.5G vs 11G) would say whether the 3.9% cold share is stealing whole chunks or is evenly spread.
3. Where does the HTTP/in-proc gap at C=16/C=32 come from (0.85x and 0.81x, est.)? A C=32 run with server-side step timing versus client wall, plus SSE chunk cadence, would attribute it to scheduling, serialization, or token accounting. Closing it alone moves C=32 from 1,603.8 toward 1,977.2 against Pg67c's 2,308.
4. Which probe should the 4.5G-vs-11G arm choice be judged on? The chosen arm gained ctx0 and LIS but lost Paris (252.83 -> 184.22, est. -27%). A paired A/B on the three probes with cold_route_pct and engram residency logged per run would settle both the arm choice and whether the wide 291.24-363.61 C1 spread (est. 1.25x) is cold-state, not kernel speed.
