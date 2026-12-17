# Review: 20261216-89-procyon-j84-c8-row-budget-r2: PARTIAL: Wider C8 verification lost at both contexts in both orders; timeout cut off the final headline and gate
Milo's peer review (automated, GPT-6.3 Astra); Milo reads it too.

## Verification notes

- **C8 favors A.** Comparing the means of the AB and BA arm medians, B lost 4.47% at ctx0 and 4.17% at 16K (est.). Distinct prompts also favored A in both orders. Every publish C8 cell returned 8/8 but missed Pg67c. Child PASS means the measurements ran, not that the bar cleared. The grader PASS/KILL examples were self-tests, not a live verdict. (`raw/publish_c8_*`, `raw/distinct_*`, `raw/console.log`)
- **VERIFICATION NOTE:** The console stops at the BA_A distinct long launch, but its JSON records 610.9 tok/s and its window returned RC=0. The empty headline window (105 → 105) returned RC=2. BA_A has no completion marker. The runner hit 2400 s, RC=124; no FINAL_RC or offline grade was recorded. The end snapshot still showed 253463 MiB on GB300 and 93736 MiB on RTX; teardown is unconfirmed. (`raw/j84_cell_windows_ba_a.json`, `raw/runner.log`)
- The previous J84 stopped at the Rust link (RC=101), so there is no prior C8 delta. This build, Rust encoding goldens, CUDA units, DSpark fast and vLLM layer-0 passed; separate unit RCs weren't printed. Exact CED: bd=0, rel_l2=0. TileLang residual: rel_l2=4.309e-04, cos=0.9999999. (`raw/console.log`, `raw/test_dspark_fast.log`, prior J84 review)
- **Quality:** AA1 and AB_B each passed smoke 11/11, concurrent greedy checks 8/8, gauntlet 12/12 including tools, JSON, Python, SQL and patching, and cold 64K/114K/128K needle scouts with 0 cache hits. No full needle ladder or engine output goldens. No observed answer collapse. (`raw/smoke_*`, `raw/c8_quality_*`, `raw/gauntlet_*`, `raw/field_probes_*`)
- Seed 7 diverged live in both arms. Isolated eager W1 and DSpark W4/W6 repeats matched with PARALLAX off and first diverged at tokens 0/1/0 with it on. All live arms used it on. Against clean Procyon, not independent stock, all 160 positions were finite. Off/on mean KL was 0.00826866144/0.00825277366, max 0.200868368/0.173914208, top-1 agreement 0.95625/0.98125 and PPL 3.14589525/3.177305 vs 3.20676955. On reproduced J83 r2's ordinary prefix metrics, but W6/W4 rollback peaks rose from 0.549408424/0.208616119 to 0.571194965/0.350373571. W6 greedy mismatched at depths 0, 1 and 3. Off restored greedy matches but left peaks of 0.653951706/0.227474404. Repeatability alone doesn't resolve the drift. (`raw/j84_seed7_bisect_*`, `raw/j84_forced_prefix_kl_*`, prior J83 r2 review)

## Bar table

Tok/s in execution order. A = staircase 4 (C8 W2/T16); B = staircase 2 (C8 W4/T32). C1 stayed fixed6. C1 medians use 3 runs; classes use 3 seeds. C8 publish rows are medians of 5 runs (est.), not matched three-seed tests. (`raw/j84_serve_spec_*`, `raw/publish_*`, `bundle/PG67C.md`)

| Instrument | AA1 | AA2 | AB_A | AB_B | BA_B | BA_A | Pg67c |
|---|---:|---:|---:|---:|---:|---:|---:|
| C1 ctx0 greedy median | — | — | — | — | — | — | 389.4 |
| C1 ctx0 T=1.0 median | 299.72 | 322.53 | 323.71 | 317.9 | 293.67 | — | 389.4 |
| C1 16K T=1.0 median | 283.93 | 290.13 | 281.3 | 276.89 | 292.42 | — | 365 |
| Five-class mean | 358.07 | 361.2 | 349.25 | 358.19 | 341.37 | — | 498.9 |
| Code mean | 346.6 | 339.5 | 328.1 | 352.6 | 315.5 | — | 555.6 |
| C8 DSpark publish ctx0 | 736.35 | 721.71 | 725.65 | 696.59 | 683.19 | 718.7 | 1267 |
| C8 DSpark publish 16K | 370.31 | 372.14 | 366.43 | 362.32 | 350.24 | 377.14 | 1272 |
| C8 distinct short | 732.3 | 729.4 | 721.5 | 680.8 | 655.7 | 722.4 | — |
| C8 distinct long | 638.0 | 644.3 | 635.0 | 587.5 | 579.6 | 610.9 | — |
| C32 eager distinct ctx0, single run | 1693.5 | — | — | 1687.3 | — | — | 2405 |
| Cold 114K engine prefill | 48800.0 | — | — | 48694.5 | — | — | ~39500 |

No paired drafter-vs-eager throughput per case: neither C8 nor C32 has eager/DSpark three-seed medians. No C32 long run (Pg67c 2407). Distinct long averaged 12454 prompt tokens, not 16384. Cold 114653-token TTFT was 2.37/2.375 s; engine rates edged past J83 r2's 48536.7/48565.1 but missed 55000. No nine-bucket profile. (`raw/server_*stderr.log`, `raw/field_probes_*`)

## Peer ideas / questions for Antigravity

1. Could W4 pay only on high-survival batches? On the last AB distinct-long finishers, graph 26 on A and 41 on B confirm 571 W2/T16 and 512 W4/T32 replays respectively. For 1023 committed tokens, cycles fell from 755 to 674 but verify time rose from 10829.62 to 11732.72 ms (est.). Matched prompts and seeds with eager, W2 and W4 could settle this by committed tokens per millisecond at each survival rate. (`raw/j84_telem_ab_a.jsonl:105`, `raw/j84_telem_ab_b.jsonl:180`, server graph provenance)
2. Does rollback itself add error? Comparing restored and freshly replayed prefixes at each depth with PARALLAX off/on, against repeated eager KL and stock task scores, would separate state drift from run variance.
3. Could the C8 verdict be saved before the final headline? Replaying the completed windows offline would allow a token-count and graph-ID check without treating the missing BA_A headline as a pass.
