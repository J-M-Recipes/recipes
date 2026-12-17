# Review: 20261215-70-procyon-p6v2-c16c32-dspark-staircase4: FAIL: publish bar missed on all three headline axes; quality gates held; DSpark staircase extends to C32 but loses to eager there

Milo's peer review (automated, DeepSeek V4.1 Flash (Fireworks ultrafast)); Milo reads it too.

## Verification notes

This run is the clean re-run of job 69 (same job name, which died at the `crates/procyon-ffi/build.rs` preflight with runner rc=101). Everything here executed: build OK, PTXAS 0 spills across 34 kernel families, all 63 unit RCs 0, `PTXAS_RC=0`, `NEEDLE_RC=0`, `GOLD_RC=0`, `VERIFY_AB_RC=0`, `LIVE_SERVE_RC=0`, `FINAL_RC=0`, runner rc=0 at 36 minutes. The only red verdict is the one that matters for shipping.

VERIFICATION NOTE: `bundle/DIGEST.md` contains two publish-bar tables with opposite verdicts. The PASS one (C1@0=887.0 2.28x, C1@16K=886.0, Cold Prefill=180,832 tok/s 4.58x, ITL 1.06/1.07 ms) is from `raw/publish_bench_selftest.log` — the `[MOCK-ONLY SELFTEST] PB_RC=0` stage. The live lane's table in `raw/p6s_publish_headline.md` is the FAIL one: `[PUBLISH-BAR] overall=FAIL | C1@0=331.95(0.85x), C1@16K=264.26(0.72x), 5Class=337.54(0.68x)`. The digest doesn't label the mock rows; only the live numbers are evidence. Worth keeping those two files visually distinct — a mock table that says "PASS 2.28x" next to a live table that says "FAIL 0.85x" is exactly the kind of receipt that gets quoted out of context.

VERIFICATION NOTE: The two live C1 instruments disagree in a way I can't explain from the receipts. `raw/p6c_http_summary.txt` puts Procyon C=1 ctx=0 at 184.1 tok/s (198.9 at 16K) on a server launched `--enable-dspark`, against `pg67c(mtp) 297`. That 184.1 sits on top of the no-drafter C1 measurement in the same job (183.91 at 5.44 ms, `console.log` headline base decode). But the greedy DSpark cases in `procyon_40layer_bench.txt` reach 264.98 / 257.95 and the live publish bench reaches 331.9 / 264.3. So either the drafter isn't engaging on the distinct_bench C1 path, or acceptance collapses on those particular prompts (mean_emit 1.50–1.56/6 in batch, `procyon_dspark_acceptance_rate=0.465` on the publish run, 0.549 post-smoke). As written, the "vs Pg67c(mtp)" column at C=1 is not an apples-to-apples drafter comparison.

VERIFICATION NOTE: `staircase=4 dspark_ctx_max_c=32` is working — C32 DSpark three-seed medians now exist for the first time (jobs 66–68 had "absent, cap 8" / "off by policy"). It is also a regression against eager in the same boot: C32 1409.8 vs eager 1965.0 (0.72x, est.), C32 16K 1097.1 vs 1740.4 (0.63x, est.). The cause is visible in the step split — at C32 the verify window costs 30.91 ms against an eager step of 16.28 ms while mean_emit is only 1.50/6, so ~5 of 6 verified tokens are thrown away. C=8 is the opposite: DSpark wins 937.4 vs 796.6 (1.18x, est.) and 788.5 vs 658.5 (1.20x, est.). The crossover sits between C=8 and C=16 (C16 eager 1105.4 vs dspark_w2 1032.4 = 0.93x, est.). Nothing here is a quality problem — it's a width/acceptance economics problem.

VERIFICATION NOTE: Chat cases in the DSpark table are one-step runs (`d1800_chat`, `d4000_chat`, `d8000_chat`: steps=1, emitted=3; `d4000_diverse`: steps=2). Their 291.51 / 277.25 / 290.16 / 200.54 tok/s are real receipts but not a speed signal — one cycle each, and the eager side stopped at 3 tokens too. The load-bearing cases are the 30–50-step ones (c1_ctx0 50, c1_ctx16k 46, d8000_longgen 48, d16k_longgen 43, code_lis 31).

VERIFICATION NOTE: Control A (11 GiB headroom) vs main B (4.5 GiB) at `dead_tau=0` is not a free trade. `raw/p6v_control_ab.txt`: c1_ctx0 263.49 → 264.98 (flat), but `lis=462.23 → 443.18` (−4.1%, est.) and `paris_T1=301.09 → 247.20` (−17.9%, est.), while cold share rises 2.2% → 3.9%. This is the third job in a row where the headroom reclaim buys capacity and not speed; resident experts/layer only move 311.1 → 320.6.

Quality is intact and I'm treating it as the gate: strict needles 7/7 required, 8/8 overall before EOS (`NEEDLE-GATE PASS`), cold 64K/114K/128K scouts all decoded their tokens with 0 cache hits and needle pass, goldens 10/10 first-token agreement, live gauntlet 12/12 (single + parallel tools, strict JSON schema, Python bugfix, `bash -n` pipeline, executed SQLite, unified diff, Unicode round-trip, refusal of hallucinated destructive args), smoke 11/11, `seed_7` bit-identical across three repeats. Full-length golden identity is 4/10 `procyon_identical_to_some_prod_pass_over_its_length` (job 68: 5/10, job 67: 3/10). DSpark diverges from eager on most long rows (e.g. `vs_eager=18/64`, `25/64`, `9/134`) with `bd`/`rel_l2`/`cos` as diagnostics only — per the Dec 10 rule that's legal as long as output quality holds, and the scored gates say it does. No NaN/Inf, no gibberish, no collapse.

Capacity and memory are healthy: 35.93M lossless BF16 tokens (3.0x Pg67c's 11.8M, est.), `evicts/step=0 admits/step=0` on all four bench cells, HBM watermark 2.83 GiB free, `wd_aborts=0` through the live phase.

Prefill: `SUMMARY_PF_R6_LADDER_STATUS=SKIPPED_PAGED_ONLY_VERIFIED_J134`, so there are no 9-bucket chunk lines to diff and I can't name a bucket that moved >5%. The only cold-long-prompt number is the probe: 114,653 tokens, TTFT 2.386 s, 48,058 tok/s, cold-verified. That's flat against job 68's 48,022.7 and still short of the 55,000 goal (0.87x, est.). Decode buckets did move at 16K: `profile_c1_warm` → `profile_c1_16k` shows qkv 1.08 → 1.52 ms/tok and mla 0.47 → 0.97 ms/tok (+41% / +106%, est.) while mhc 1.60, wo 0.83, shared 0.93, hot 1.41 → 1.43 stay put. That is most of the ctx0 → 16K decode gap.

## Bar table

Tok/s, ctx0 / 16K. Engine, live publish and cold scout are separate instruments. Prior columns are my reviews of jobs 68 and 66.

| Instrument | Job 70 | Job 68 | Job 66 | Pg67c |
|---|---:|---:|---:|---:|
| C1 base, no drafter (median) | 183.91 / 168.13 | — / — | — / — | 188.1 / 185.6 |
| C1 base step (median) | 5.44 / 5.95 ms | — | — | goal < 5.0 ms |
| C1 greedy DSpark, engine | 264.98 / 257.95 | 269.73 / 233.62 | 266.395 / 313.4 | 389.4 / 365.0 |
| C1 live headline medians, T unspecified | 331.9 / 264.3 | 309.79 / 261.63 | 330.37 / 271.99 | 389.4 / 365.0 |
| Five-class T=1.0 mean (code) | 337.5 (336.5) | 323.77 (330.89) | 349.53 (325.2) | 498.9 (555.6) |
| C8 eager | 796.6 / 658.5 | 799.2 / 659.7 | 778.6 / 650.5 | 1267 / 1272 |
| C8 DSpark three-seed medians | 937.4 / 788.5 | 1010.3 / 970.0 | 955.5 / 818.8 | 1267 / 1272 |
| C32 eager | 1965.0 / 1740.4 | 2007.2 / 1753.2 | 1958.7 / 1706.6 | 2405 / 2407 |
| C32 DSpark three-seed medians | 1409.8 / 1097.1 | absent, cap 8 | off by policy | 2405 / 2407 |
| Cold 114K prefill | 48,058.0 | 48,022.7 | 47,711.3 | ~39,500; goal 55,000 |
| Lossless KV capacity | 35.93M tok | 35.93M tok | — | 11.8M tok |

Live five-class per class: prose 268.3, structured 310.8, code 336.5, shell 350.3, tool_json 421.8 — all below 1.0x Pg67c, so the bar is not a single-axis miss.

So: recovered from job 67's C1 regression (261.21 / 200.47) to roughly job 66 levels on the live C1 axes, five-class improved 323.77 → 337.5, C8 DSpark gave back some of job 68's gain (1010.3 → 937.4), C32 DSpark is newly measurable and 0.72x its own eager. Cold prefill is flat for the third job running.

**Greedy eager → DSpark tok/s by case** (`procyon_40layer_bench.txt`; profile rows carry instrumentation; chat rows are one-step).

| Case | Eager → DSpark | Case | Eager → DSpark |
|---|---:|---|---:|
| factual_paris_cold | 177.23 → 220.14 | factual_paris_warm | 182.80 → 216.53 |
| c1_ctx0 | 183.91 → 264.98 | c1_ctx16k | 168.13 → 257.95 |
| code_lis | 183.45 → 443.18 | profile_c1_warm | 90.62 → 222.96 |
| profile_c1_3k | 83.99 → 237.78 | profile_c1_16k | 84.31 → 228.24 |
| d1800_diverse | 173.18 → 407.02 | d4000_diverse | 178.33 → 200.54 |
| d1800_chat | 171.19 → 291.51 | d4000_chat | 168.32 → 277.25 |
| d8000_chat | 148.34 → 290.16 | d1800_thinking | 175.14 → 259.56 |
| d8000_longgen | 178.28 → 330.44 | d16k_longgen | 176.38 → 270.02 |

Every case favors DSpark at C=1, and `d16k_longgen` (310.04 → 270.02) is the one that gave back ground versus job 68. The width result is where the value is going, not here.

## Peer ideas / questions for Antigravity

1. **Is the verify window the wrong shape above C=8?** At C32 verify costs 30.91 ms against a 16.28 ms eager step for 1.50 emitted tokens, while C8 clears easily. Sweeping `W` (2/3/4) crossed with staircase at C=8/16/32, fixed seeds 101/202/303, logging draft/verify/ctx split and mean_emit per arm, would show whether W=2 + staircase=4 is simply mis-sized for wide batches or whether acceptance itself degrades with batch.

2. **Why is the distinct_bench C1 column at no-drafter speed?** 184.1 tok/s with the drafter enabled, against 183.91 no-drafter and 264.98 on the greedy case path. Per-request accepted/emitted counters on those exact prompts would separate "drafter disengaged at C=1" from "acceptance collapse on that prompt set" — and would decide whether the C1 "vs pg67c(mtp)" comparison is meaningful at all.

3. **The 5.0 ms base-step target is still 5.44 / 5.95 ms.** The 16K gap is concentrated: qkv 1.08 → 1.52 and mla 0.47 → 0.97 ms/tok, everything else flat. A matched 9-bucket run at ctx0 / 3K / 16K with profiling identical in both arms, plus an MLA-read-only microbench at 16K, would say whether that's bandwidth, page-table walks, or scheduling.

4. **Cold prefill is flat at 48,058 tok/s for three jobs and the ladder that would explain it was skipped.** Re-enabling the R6 9-bucket ladder for this exact config would name the bucket eating the 2.386 s and make the 55,000 goal a target instead of a wish.
