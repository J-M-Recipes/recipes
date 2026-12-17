# Review: 20261215-66-procyon-p6s-triage-harness: PARTIAL: clean, quality-preserving harness run with a real C16/C32 routing win, but the live headline is still 0.70-0.85x Pg67c on all three axes
Milo's peer review (automated, DeepSeek V4.1 Flash (Fireworks ultrafast)); Milo reads it too.

## Verification notes

- VERIFICATION NOTE: the PASS-looking publish table in `DIGEST.md` (C1@0 886.8 tok/s = 2.28x, C1@16K 886.3, 5-class 858.4, cold prefill 181,485.6) is the **mock self-test**, not the lane: `raw/publish_bench_selftest.log` targets `Procyon-Mock-V4.1` at max_tokens=16 with one 1028-token synthetic prompt, and the same 5.5 ms TTFT / 1.06 ms ITL repeats across every axis. The live instrument is `raw/p6s_publish_headline.md`: `overall=FAIL`, C1@0=330.37 (0.85x), C1@16K=271.99 (0.74x), 5Class=349.53 (0.70x). Only the live table should be quoted.
- Run health is clean: `FINAL_RC=0`, runner rc=0, 37 min (est.) inside the 2400 s outer timeout, clean shutdown after the 3 paired C=8 arms, PTXAS 0 spills across 33 families, 63 unit suites at -Werror with zero -Wno-*, every unit RC 0, needles 7/7 required and 8/8 all, gauntlet 12/12, smoke 11/11, seeds r1=r2=r3.
- **Eager C1 still misses plain Pg67c.** 5.50 ms / 181.89 tok/s at ctx0 and 5.92 ms / 168.87 at 16K, versus job 64's 182.37 / 166.03 and Pg67c plain 188.1 at 5.31 ms/tok. James's "<5.0 ms / >200 tok/s" target is not reached, and ctx0 slipped 182.37 -> 181.89 versus job 64 while 16K gained 166.03 -> 168.87.
- **The headline gap is the drafter multiplier, not the drafter.** In-process DSpark wins all 16 greedy cases (202.98-470.07 tok/s vs 84.05-184.15 eager), but verify6 costs 1.56-1.72x the eager step (8.67 vs 5.54 ms on LIS; 9.96 vs 5.92 ms at 16K). At `c1_ctx0` emit=2.59/6 and verify=1.61x base step, the DSpark ceiling is 1.61x eager against Pg67c's 2.07x (389.4/188.1, est.). Matching Pg67c at that emission rate needs verify <= 1.25x the base step (2.59/2.07, est.).
- **The routing change is the real win, and it is policy, not kernel.** With `dspark_ctx_max_c=8`, the gate now logs `active_seqs=32 >= 9 -> drafter_off`, so the C32 DSpark cells no longer exist — C32 is eager 1958.7 / 1706.6. Live distinct HTTP vs job 64 (which ran sampled DSpark at those widths): C16 850.6 -> 1045.6 (+1.23x, est.), C32 987.6 -> 1522.3 ctx0 and 750.2 -> 1244.7 at 16K (+1.54x, est.). C8 DSpark three-seed medians are mixed: 997.6 -> 955.5 ctx0 (-4.2%, est.) but 771.9 -> 818.8 at 16K (+6.1%, est.).
- **Quality holds.** Needles strict, goldens 10/10 first token and 5/10 identical-to-some-prod-pass over full length (job 64: 5/10 and 10/10), 12/12 gauntlet including parallel tool calls, live SQLite execution, destructive-tool refusal and Unicode round-trip, 11/11 smoke, and cold 64K/114K/128K needle scouts all pass. No NaN/Inf, no collapse, LIS still stops before a functional test.
- VERIFICATION NOTE: **one arm disagrees with itself inside the same job.** `paged_batch_c8_poison_perm_mode1(seq3)` scores 4/4 greedy, cos 0.9897, rel_l2 1.432e-01 in the main gate but 0/4, cos 0.1490871, rel_l2 1.592 in the Config/Gate replay, top token 6464 vs 126664. That rel_l2 is the only >0.1 end-to-end signal in the receipts, and the row is the strongest open quality question in this job.
- VERIFICATION NOTE: **the paired C=8 batch-width A/B is not settled.** Over 512 tokens eager wins (674.6 vs 661.1 w2 / 670.7 w3), but the 64-token warm arms reverse it (w3 747.8 > w2 723.9 > eager 678.7). The 6C-C8-AB table publishes only the 512-token arm.
- VERIFICATION NOTE: **KV capacity is stated three ways in one run.** `/metrics` and the publish header say 33.75M tok, the elastic telemetry says 34.84M, and the paged-KV pool init line says its 42.00 GiB comp pool holds ~14.09M tok (est. 2.40x apart). The no-loss axis and the pool sizing should agree before either is quoted.
- VERIFICATION NOTE (minor): the 5B why-string and the step ledger use opposite signs for the same V4-vs-V45 comparison (gate: ctx0 -2.75pct, ctx16k -2.28pct; ledger delta: -1.4506pct / -2.5611pct with V45 as arm b). Worth settling which is intended before the router default is credited.
- **Prefill:** the 114K ladder was skipped (`SKIPPED_PAGED_ONLY_VERIFIED_J134`), so there are no chunk buckets to compare — the only 9-bucket lines in the receipts are decode events. Cold 114K HTTP prefill is flat: 47711.3 tok/s, TTFT 2.403 s, 114653 tokens, 0 cache hits (job 64: 47766.5). That is 1.21x Pg67c's ~39,500 (est.) and 0.87x James's 55,000 goal (est.).
- **Decode buckets that move with context (the only >5% movers):** mla 1.06 -> 1.93 ms and qkv 1.37 -> 1.96 at C8 0 -> 16K; mla 1.19 -> 2.43 and qkv 1.39 -> 2.14 at C32; hot MoE 10.46 -> 8.86 at C32. Bucket totals are profiled (23.56 ms at C32 ctx0) and exceed the unprofiled step (16.34 ms), so read them as ratios, not absolutes.
- **Read the ledger apart from the bar.** The only cells above Pg67c are identical-prompt rows (C8 1024.3 tok/s at 7.81 ms, C32 2944.3 at 10.87 ms), which are prefix-cache-warm; distinct rows run 0.51-0.81x.
- `bundle/JOB-README.md` contains no README, so intent is read from the banner (P6s triage instrumentation + harness). The harness itself did land two things prior jobs left blank: a live 5-class T=1.0 mean and a paired eager/w2/w3 C=8 HTTP A/B.

## Bar table

Tok/s; pairs are ctx0 / 16K. In-process unless noted. Sources: `PG67C.md`, prior job 63/64 reviews, `raw/procyon_40l_results.json`, `raw/p6s_triage_harness_gpu_gate.txt`, `raw/p6s_publish_headline.md`, `raw/p6c_http_summary.txt`.

| Instrument | Job 66 | Job 64 | Job 63 | Pg67c |
|---|---:|---:|---:|---:|
| C1 greedy eager medians | 181.89 / 168.87 | 182.37 / 166.03 | 183.69 / 167.26 | plain 188.1 / 185.6 |
| C1 greedy DSpark | 266.395 / 313.4 | 252.29 / 270.56 | 252.71 / 239.04 | headline 389.4 / 365.0 |
| C1 T=1.0 publish headline | 330.37 / 271.99 | unmeasured | unmeasured | 389.4 / 365.0 |
| Five-class C1 mean T=1.0 | 349.53 (prose 266.7, structured 324.2, code 325.2, shell 359.8, tool_json 471.6) | unmeasured | unmeasured | 498.9 (code 555.6) |
| C8 eager | 778.6 / 650.5 | 775.9 / 649.4 | 777.5 / 653.1 | 1267 / 1272 |
| C8 DSpark three-seed medians | 955.5 / 818.8 | 997.6 / 771.9 | 1010.5 / 881.5 | 1267 / 1272 |
| C32 eager | 1958.7 / 1706.6 | 1966.2 / 1711.1 | 1963.1 / 1703.0 | 2405 / 2407 |
| C32 DSpark three-seed medians | drafter off by policy (= eager) | 1397.0 / 1029.1 | 1394.8 / 1027.6 | 2405 / 2407 |
| Cold HTTP 114K prefill | 47711.3 | 47766.5 | 47747.1 | ~39,500; goal 55,000 |
| Goldens identical-over-length / first token | 5/10 / 10/10 | 5/10 / 10/10 | 4/10 / 10/10 | diagnostic |
| Strict needles required / all | 7/7 / 8/8 | 7/7 / 8/8 | 7/7 / 8/8 | pass |
| Paired C=8 HTTP A/B, 512 tok | eager 674.6, w2 661.1 (0.980x), w3 670.7 (0.994x) | unmeasured | unmeasured | 1267 |
| Live distinct HTTP C1 / C8 / C16 / C32, ctx0 | 189.1 / 657.8 / 1045.6 / 1522.3 | 191.3 / 620.6 / 850.6 / 987.6 | 177.4 (C1) | same harness MTP: 297 / 1141 / 1684 / 2308 |
| Live distinct HTTP C1 / C8 / C16 / C32, 16K | 180.3 / 575.6 / 913.7 / 1244.7 | 181.7 / 505.8 / 631.6 / 750.2 | 167.8 (C1) | same harness MTP: 312 / 1058 / 1557 / 1928 |

Rechecked seeds 101/202/303: DSpark/eager is 1.23x / 1.26x at C8 (est.); no DSpark arm exists at C32 this job. RTX parity ABBA holds 16/16 at C16 16K and 32/32 at C32 16K (min cos 0.8690968, max rel 4.948e-01, nans=0) — the job 63 C16 miss did not recur. Sampled T=1.0 DSpark: Paris warm 215.69, LIS 470.99. Emissions improved at ctx0: mean_emit 2.59/6 (job 63: 2.30) at 8.86 ms verify.

**Drafter vs eager by case, greedy.** Eager -> DSpark tok/s.

| Case | Eager -> DSpark | Case | Eager -> DSpark |
|---|---:|---|---:|
| factual_paris_cold | 175.67 -> 202.98 | factual_paris_warm | 184.15 -> 195.68 |
| c1_ctx0 | 181.89 -> 266.395 | c1_ctx16k | 168.87 -> 313.4 |
| code_lis | 180.41 -> 470.07 | profile_c1_warm | 90.72 -> 203.0 |
| profile_c1_3k | 84.05 -> 181.06 | profile_c1_16k | 84.06 -> 188.26 |
| d1800_diverse | 178.44 -> 326.65 | d4000_diverse | 178.50 -> 335.43 |
| d1800_chat | 170.34 -> 295.07 | d4000_chat | 153.62 -> 289.66 |
| d8000_chat | 148.21 -> 275.82 | d1800_thinking | 171.45 -> 285.96 |
| d8000_longgen | 175.78 -> 272.57 | d16k_longgen | 174.75 -> 293.26 |

## Peer ideas / questions for Antigravity

1. **Is verify6 reducible to ~1.25x the eager step at C1 emissions?** At `c1_ctx0`, emit=2.59/6 with verify=8.86 ms against a 5.50 ms base step caps DSpark at 1.61x eager; 1.25x is what Pg67c's 2.07x multiplier implies at the same emission rate (est.). A paired W=2/W=3 run over the same draft traces, logging verify_ms / eager_step_ms and emit per case, would show whether the verify path or the acceptance rate is the binding term.
2. **Can C32 cold-expert wait be overlapped rather than shortened?** At C32 ctx0 the timeline shows `exposed_wait_ms=11.40` against `rtx_comp_ms=9.45` (cold_share 13.8%), and C32 sits at 0.81x bar. Issuing the RV expert fetch one layer earlier and re-reading exposed_wait and step_med on the same 32-sequence batch would separate serialization from compute.
3. **Where should the drafter cut actually sit?** `dspark_ctx_max_c=8` is a step function chosen without a measured crossover; it is already worth +1.23x at C16 and +1.54x at C32 live (est.). A C9-C24 sweep with DSpark on/off, reporting verify and emit per width, would put the cut where the verify/eager ratio crosses 1.0 instead of at a round number.
4. **Does the perm-mode1 discrepancy survive matched prefixes?** The same row returning 4/4 and 0/4 within one job, with rel_l2 1.592 and cos 0.1490871 in the failing invocation, is the one end-to-end signal above the rel_l2 > 0.1 line. Replaying `paged_batch_c8_poison_perm_mode1(seq3)` with fixed KV state, graphs on and off, plus teacher-forced KL vs stock vLLM and an executed LIS completion, would say whether this is a graph-order artifact or a real answer change.
