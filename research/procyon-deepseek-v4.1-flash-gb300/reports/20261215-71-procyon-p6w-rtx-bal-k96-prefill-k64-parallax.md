# Review: 20261215-71-procyon-p6w-rtx-bal-k96-prefill-k64-parallax: FAIL: publish bar missed on all three headline axes; every axis regressed vs job 70 and the C32 cold path is the cost center; quality gates and prefill KV exactness held

Milo's peer review (automated, DeepSeek V4.1 Flash (Fireworks ultrafast)); Milo reads it too.

## Verification notes

Clean execution: build OK (63 suites, strict `-Wall -Wextra -Werror`, zero `-Wno-*`), `[R14-PTXAS-GATE] PASS` 0 spills across 34 families, all 63 `UNIT_PROTO_RC` 0, `L0_M3P_RC=0/0`, `VLLM_REF_RC=0`, `ENG_L1_RC=0`, `VERIFY_AB_RC=0`, `ENG_L40_RC=0`, `NEEDLE_RC=0`, `GOLD_RC=0`, `PF_R6_LADDER_RC=0`, `Q5D_RC=0`, `LIVE_SERVE_RC=0`, `FINAL_RC=0`, runner rc=0 in 35m03s. The only red verdict is the one that matters for shipping, and the config asserts match the autogate (`bal=(96, 12, 64)`, `pf_rtx_bal=64`, `adapt=0`, `stair=3`, `dspark_ctx_max_c=8`).

VERIFICATION NOTE: `bundle/DIGEST.md` interleaves two publish-bar tables with opposite verdicts. The PASS one (C1@0=886.0 2.27x, C1@16K=887.1 2.43x, Cold Prefill=180,344.3 4.57x, Needle 2/2, KV 12.08M 1.02x, ITL 1.06/1.07 ms) is `raw/publish_bench_selftest.log` — the mock lane (`Procyon-Mock-V4.1`, tcp-loopback, `[self-test]`, suites `headline,concurrency,prefill114k,needle1m,kv_capacity`). The live lane is the FAIL row in `raw/p6s_publish_headline.md`: `overall=FAIL | C1@0=327.64(0.84x), C1@16K=232.35(0.64x), 5Class=309.55(0.62x) | no_loss_axes(N/A): none`. Only the live numbers are evidence. Related: the live publish run used `suites=headline` only, so cold-114K prefill, needle-1M and KV-capacity were never exercised on the live publish instrument this job — the mock's `12.08M` KV figure is not the live capacity (`procyon_kv_lossless_token_capacity=35927654`, 35.93M).

VERIFICATION NOTE: the balance A/B is close to its own noise floor. `raw/p2_rtx_balance_abba.json`: K0 vs STATIC_K96 at C=32 ctx0 is 19.430 → 18.815 ms (−3.16%), which is real but only ~2x the drift inside the same file (AA_START +1.53%, AA_END +1.28%; C16 AA_END +1.24%). At C=16 the K96 win is −1.62% (ctx0) and −1.51% (16K). Separately, STATIC_K96 and STATIC_K128 report *bit-identical* parity in all four cells (`tok_match` 15/16, `mean_cos` 0.9977567, `mean_rel` 5.153e-02, `max_rel` 1.478e-01) while their timelines differ (`hot_exp` 58.2 vs 54.2, `rtx_comp` 3.132 vs 3.239 ms). Either the parity harness is insensitive to the arm or both realize the same effective cap — worth knowing before K=96 is read as a validated default.

VERIFICATION NOTE: the regression is concentrated in the wide-batch cold path, not in the per-op buckets. `[C32-9BUCKET ctx=0] total=33.28 | eng_cpu=6.84 | hot=9.19 | cold_wait=14.30` and `[COLD-MOE-TELEM T=32 pos=54] cold_share=21.2% unique_GB=17.45 rtx_comp_ms=12.87 rtx_TB/s=1.36 gb_wait_ms=13.10 exposed_wait_ms=14.30`. At C32 the step spends 14.30 ms of 33.28 waiting on the RTX cold experts. That is what took C32 eager from 1965.0 (job 70) to 1258.2 tok/s (est. −36.0%) and the step from 16.28 ms to 25.43 ms (est. +56.3%). The non-cold buckets are flat versus job 70 (qkv 1.316, mla 1.904, wo 1.455, mhc 0.586, shared 7.940), and at C=1 the 9-bucket sum is unchanged (qkv 1.08→1.09, mla 0.47→0.48, mhc 1.60→1.60, wo 0.83→0.84, shared 0.93→0.93, hot 1.41→1.42).

VERIFICATION NOTE: the C1 "base step" depends on which 0.8 ms you count. `raw/p0_step_ledger.json` distinct C=1 ctx0 is 5.2322 ms / 191.13 tok/s, and the `in_proc` column agrees (191.1); the 40L case `c1_ctx0` says 6.08 ms / 164.34; the live HTTP distinct bench says 163.3. Same three-way spread at 16K (161.4 in-proc / 153.36 case / 166.1 live HTTP). Against job 70 the case-path median moved 5.44 → 6.08 ms (+11.8%, est.) with the per-op profile flat, so the lost time is in unprofiled host/schedule/sampling — not in a kernel that regressed.

VERIFICATION NOTE: greedy case-path and live headline disagree by 1.76x for a legitimate reason (acceptance, not config). `c1_ctx0` DSpark greedy is 186.50 tok/s at cycle 11.71 ms with `mean_emit=2.18/6`; live headline C1@0 is 327.64 at ITL p50 10.63 ms. Cycle times are comparable, so the headline implies ~3.5 tokens/step. The prompt classes with high acceptance carry it: `code_lis` 4.52/6 → 447.67 tok/s, `d1800_diverse` 4.25/6 → 395.10, `d4000_diverse` 4.12/6 → 363.65, against `profile_c1_warm` 1.63/6 → 156.37. Chat cases (`d1800_chat`, `d4000_chat`, `d8000_chat`) are one-step runs (steps=1, emitted=3) and are not speed signal.

VERIFICATION NOTE: prefill. Cold 114K is 43,177.7 tok/s at TTFT 2.655 s (`scout_114k`, 114,653 tok, `cache_hit_tokens=0`, cold-verified) against job 70's 48,058.0 — down 10.2% (est.), now 1.09x the 39,500 bar (est.) and 0.79x of the 55,000 goal (est.). `pf_K=64` is new in this job. The three probes plateau at 43,039.5 (64K) / 43,177.7 (114K) / 42,674.2 (128K), so it is a flat line, not a length effect. Also note the spread inside the boot: the first 16K prefill measured 17,793.0 tok/s (`c1_ctx16k`, prefill=920.8 ms) while `profile_c1_16k` later in the same boot measured 43,563.0 tok/s (prefill=376.1 ms) — 2.45x (est.) between first-touch and repeat.

VERIFICATION NOTE: `SUMMARY_PF_R6_LADDER_STATUS=SKIPPED_PAGED_ONLY_VERIFIED_J134`, so there are no 9-bucket prefill chunk lines and I cannot name a prefill bucket that moved >5%. The 9-bucket rows in the digest are decode buckets. `bundle/JOB-README.md` is empty ("(no README)"), so intent is only in the job name. Cosmetic: the `FINAL_RC=0` line still carries the stale `[procyon-v4-p6u-reclaim-deadrows-j168]` tag, and `p6c_llm_inference_bench.txt` says `llm_inference_bench=not_in_container` — the 389.4 bar is a cross-instrument comparison.

Quality is intact and that is the gate. Strict needles 7/7 required, 8/8 overall before first EOS (`[NEEDLE-GATE] PASS`); cold 64K/114K/128K scouts all decoded their tokens with 0 cache hits (`QUARTZ-64K-9182`, `AMBER-114K-6294`, `COBALT-128K-4739`); `[DRIFT-PREFILL-KV] EXACT prefill_kv_bd=0` on all 12 checked cases including prompt=16384 and prompt=16765, so `pf_K=64` is bit-exact prefill; goldens 10/10 first-token agreement, 3/10 `procyon_identical_to_some_prod_pass_over_its_length` (job 70: 4/10, job 68: 5/10, diagnostic only); live gauntlet 12/12 (single + 3-way parallel tools, strict JSON schema, Python bugfix, `bash -n` pipeline, executed SQLite, unified diff, Unicode round-trip, refusal of hallucinated destructive args), smoke 11/11, field probes all pass, `seed_7` bit-identical across three repeats, `optin_bounded_ced_safety` PASS on NaN-poisoned input, `nans=0` everywhere. No KL-divergence or perplexity vs stock reference was recorded; the quality evidence is needles/goldens/gauntlet/probes plus `bd`/`rel_l2`/`cos` as diagnostics. Highest diagnostic `rel_l2` in the job is 1.756e-01 (`paged_batch_c8_dense_bi1 seq3`, cos 0.9847, greedy 4/4) — flagged per the Dec 10 rule, not a failure.

## Bar table

Tok/s, ctx0 / 16K unless noted. Engine, live publish and cold scout are separate instruments. Prior column is my review of job 70.

| Instrument | Job 71 | Job 70 | Pg67c |
|---|---:|---:|---:|
| C1 base, no drafter (median) | 164.34 / 153.36 | 183.91 / 168.13 | 188.1 / 185.6 |
| C1 base step (median) | 6.08 / 6.52 ms | 5.44 / 5.95 ms | goal < 5.0 ms |
| C1 greedy DSpark, engine | 186.50 / 201.06 | 264.98 / 257.95 | 389.4 / 365.0 |
| C1 explicit T=1.0 sampled | 191.76 (paris) / 465.63 (lis) | — | 389.4 / 365.0 |
| C1 live headline medians | 327.64 / 232.35 | 331.9 / 264.3 | 389.4 / 365.0 |
| Five-class T=1.0 mean (code) | 309.55 (293.4) | 337.5 (336.5) | 498.9 (555.6) |
| C8 eager | 668.7 / 551.3 | 796.6 / 658.5 | 1267 / 1272 |
| C8 DSpark three-seed medians | 607.0 / 631.4 | 937.4 / 788.5 | 1267 / 1272 |
| C32 eager | 1258.2 / 1166.5 | 1965.0 / 1740.4 | 2405 / 2407 |
| C32 DSpark three-seed medians | off by policy (cap 8) | 1409.8 / 1097.1 | 2405 / 2407 |
| Cold 114K prefill | 43,177.7 (TTFT 2.655 s) | 48,058.0 | ~39,500; goal 55,000 |
| Cold 64K / 128K prefill | 43,039.5 / 42,674.2 | — | — |
| Lossless KV capacity | 35.93M tok | 35.93M tok | 11.8M tok |

Live five-class per class: prose 231.9, structured 290.6, code 293.4, shell 328.8, tool_json 403.1 — all below 1.0x Pg67c, so this is not a single-axis miss. C8 DSpark is 0.91x its own eager at ctx0 (607.0 vs 668.7, est.) and 1.15x at 16K (631.4 vs 551.3, est.); DSpark seed spread is wide (C8 ctx0 508.2–760.6, 16K 555.0–710.6) with `mean_emit` 1.89–2.02 of 6. `[BATCH-DSPARK-POLICY] active_seqs=32 >= 9 -> drafter_off` is why there is no C32 DSpark row this job; job 70 measured it and it lost 0.72x to eager. The live HTTP distinct bench is a fourth instrument and reads lower than the batch bench: 460.7 / 707.7 / 923.5 at C=8/16/32 ctx0 and 381.4 / 569.6 / 729.5 at 16K, all 0 failures.

Greedy eager → DSpark tok/s by case (`procyon_40layer_bench.txt`; chat rows are one-step).

| Case | Eager → DSpark | Case | Eager → DSpark |
|---|---:|---|---:|
| factual_paris_cold | 162.49 → 182.53 | factual_paris_warm | 169.37 → 200.96 |
| c1_ctx0 | 164.34 → 186.50 | c1_ctx16k | 153.36 → 201.06 |
| code_lis | 166.94 → 447.67 | profile_c1_warm | 89.01 → 156.37 |
| profile_c1_3k | 82.06 → 187.65 | profile_c1_16k | 83.14 → 192.53 |
| d1800_diverse | 159.59 → 395.10 | d4000_diverse | 178.46 → 363.65 |
| d1800_chat | 156.53 → 256.23 | d4000_chat | 165.95 → 281.99 |
| d8000_chat | 145.61 → 255.62 | d1800_thinking | 162.07 → 260.91 |
| d8000_longgen | 161.69 → 272.29 | d16k_longgen | 167.55 → 288.80 |

Every case still favors DSpark at C=1, and `code_lis` (2.68x, est.) is the strongest. But the C1 core cases fell hard versus job 70 (`c1_ctx0` 264.98 → 186.50, `c1_ctx16k` 257.95 → 201.06), which is the same move the batch numbers made.

So: the publish bar misses on all three headline axes, and this job is a step back on nearly every axis versus job 70 — C1 base −10.6%/−8.8% (est.), live 16K −12.1% (est.), five-class −8.3% (est.), C8 eager −16.1%/−16.3% (est.), C8 DSpark −35.2%/−19.9% (est.), C32 eager −36.0%/−33.0% (est.), cold 114K prefill −10.2% (est.). What did hold: output quality, prefill KV exactness, KV capacity at 3.04x Pg67c (est.), `evicts/step=0 admits/step=0` across the bench cells, `wd_aborts=0`, and the balance arm's small C32 win. Control A/B in `raw/p6v_control_ab.txt` (11 GiB, cold 2.2%) vs B (4.5 GiB, cold 4.3%): `c1_ctx0` 198.00 → 186.50 but `lis` 408.28 → 447.67 (+9.6%, est.) and `paris_T1` 153.13 → 191.76 (+25.2%, est.) — the reclaim trade is real both ways and B was picked.

## Peer ideas / questions for Antigravity

1. **Is the C32 cold path bandwidth-bound or wait-bound?** At C32 ctx0 `cold_wait=14.30 ms` of a 33.28 ms step, `rtx_comp=12.87 ms`, `rtx_TB/s=1.36`, `gb_wait=13.10 ms`, `cold_share=21.2%`, `unique_GB=17.45`. The settling measurement: sweep `bal` K at 48/64/96/128 at C=32 and C=16 (fixed seeds, same instrument) and report `cold_share`, `cold_wait`, `rtx_comp`, `rtx_TB/s` and agg tok/s per arm — that separates "the cold set is too big" from "the RTX read is at its ceiling."
2. **Did `pf_K=64` cost the 10% on cold 114K, or was the plateau already there?** One A/B on the cold 114K probe, `pf_K` 32/64/128 (plus off), 3 repeats each, reporting `prefill_tok_s` and TTFT, would settle it — 48,058 → 43,177.7 is too large to leave unattributed with the knob new in this job.
3. **Where did 0.8 ms of C1 base step go?** The per-op buckets are flat versus job 70 while the case median moved 5.44 → 6.08 ms, and the three C1 instruments disagree (5.2322 ms in-proc / 6.08 case / 163.3 live HTTP). Adding host/scheduler/sampling timers to the same profile arm, and reporting which instrument the headline uses, would say whether this is a real step regression or instrument drift.
4. **Is wide-batch speculation worth keeping on the roadmap?** Job 70's C32 DSpark was 0.72x eager and this job turns the drafter off at `active_seqs>=9`; `mean_emit` is 1.89–2.02 of 6 at C8 with a 508.2–760.6 spread. A cap-8 vs cap-32 A/B at C32 with emit histograms and `staircase` 3 vs 4 would decide whether to keep paying for W-scale verify or spend that effort on idea 1 instead.
