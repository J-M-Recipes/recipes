# Review: 20261216-87-procyon-j83-c1-cost-aware-width-r2: FAIL: Cost-aware width showed no C1 gain; rollback KL exceeded the gate despite verified W4 execution
Milo's peer review (automated, GPT-6.3 Astra); Milo reads it too.

## Verification notes

- The previous J83 attempt stopped at compile (RC=2). This build passed, all six live arms completed with cell RCs of 0, and the offline grader returned FAIL (`infra_ok=false`). FINAL_RC=1; runner RC=1. Rust, CUDA units, DSpark fast and the vLLM layer-0 check passed; individual unit RCs weren't printed. Diagnostics: exact CED `bd=0`, `rel_l2=0`; TileLang residual `rel_l2=4.309e-04`, `cos=0.9999999`. (`raw/console.log`, `raw/test_dspark_fast.log`, `raw/runner.log`.)
- VERIFICATION NOTE: The grader reports zero provenance in every arm, but server stderr contains `[J82-GRAPH-PROVENANCE]`. Joining the headline graph histograms to `kind=verify4 C=1 W=4 T=4` accounts for every W4 cycle: AB_B IDs 13/16/18 have 264/136/2 hits, matching 402; BA_B IDs 8/10/15 have 236/139/6, matching 381. The grader also reports 0 cycles for AB_B distinct long, while `raw/j83_telem_ab_b.jsonl:64` records 618, with W1/W4/W6 counts 250/207/161. These are reporting gaps, not evidence that W4 failed to run. (`raw/j83_grade.json`, `raw/server_*stderr.log`.)
- VERIFICATION NOTE: The short calibration is present at ctx64, not the requested ctx0. W1/W4/W6 have matching physical widths and distinct graph IDs 1/3/5 there and 6/7/8 at ctx16384. The short costs reached B, but this does not establish a ctx0 measurement. (`raw/j83_width_calib.json`, `raw/j83_serve_spec_AB_B.json`.)
- **Rollback remains unresolved.** Against the job's 0.001 limit, W6 peaked at 0.549408424 KL at depth 1, with greedy mismatches at depths 0–2. W4 peaked at 0.208616119 at depth 2 despite matching every greedy check. J82's reported maximum was 0.0367821029; the expanded oracle isn't a controlled policy comparison. On the ordinary forced prefix, all 160 positions were finite and unchanged from J82 in aggregate: mean/max KL 0.00825277366/0.173914208, top-1 agreement 0.98125, PPL 3.20676955 → 3.177305. This compares with clean Procyon, not independent stock logits. (`raw/j82_forced_prefix_kl.json`, `raw/j83_prefix_compare.log`.)
- **Live quality:** AA1 and AB_B each passed smoke 11/11, gauntlet 12/12 including tools, Python, SQL and patching, and cold 64K/114K/128K needle scouts with 0 cache hits. Rust encoding goldens passed; no engine output goldens or full needle ladder. Seed 7 repeats diverged in both arms and in isolated eager W1, W4 and W6 at token indices 0/1/0 respectively. This isn't specific to drafting. Neither nonidentity nor the live results establish a loss of answer quality. (`raw/field_probes_*`, `raw/gauntlet_*`, `raw/j83_seed7_bisect.json`.)

## Bar table

Tok/s. A = fixed6, B = cost_aware. Columns follow execution order. C1 medians use 5 runs; class means use 5 seeds. (`raw/publish_headline_*`, `raw/distinct_*`, `bundle/PG67C.md`.)

| Instrument | AA1 | AA2 | AB_A | AB_B | BA_B | BA_A | Pg67c |
|---|---:|---:|---:|---:|---:|---:|---:|
| C1 ctx0 greedy median | — | — | — | — | — | — | 389.4 |
| C1 ctx0 T=1.0 median | 325.51 | 312.3 | 324.95 | 313.52 | 327.22 | 313.95 | 389.4 |
| C1 16K T=1.0 median | 283.16 | 294.2 | 283.7 | 276.37 | 284.58 | 280.11 | 365.0 |
| Five-class mean | 359.63 | 349.8 | 347.29 | 346.43 | 349.75 | 353.87 | 498.9 |
| Code mean | 345.5 | 321.3 | 328.6 | 321.8 | 331.9 | 337.1 | 555.6 |
| Distinct C1 short / long | 202.0 / 209.2 | 204.3 / 204.9 | 198.8 / 206.4 | 203.9 / 194.4 | 187.0 / 196.6 | 200.2 / 218.1 | — |
| C8 eager / DSpark three-seed medians | — | — | — | — | — | — | 1267 ctx0; 1272 long |
| C32 eager / DSpark three-seed medians | — | — | — | — | — | — | 2405 ctx0; 2407 long |
| Cold 114K engine prefill | 48536.7 | — | — | 48565.1 | — | — | ~39500 |

No case has a paired drafter-vs-eager throughput run. Both policies missed Pg67c and the 1.25x headline bars. Balanced A → B means were 322.701 → 322.145 at ctx0 (−0.17%), 284.287 → 280.689 at 16K (−1.27%) and 350.578 → 348.088 across classes (−0.71%). All reported 95% intervals include zero; A/A spreads were 4.142%, 3.824% and 2.771%. The C1 median direction reverses with order. (`raw/j83_grade.md`, `raw/j83_grade.json`.)

Distinct long used 12455 prompt tokens, not 16384. B lost in both orders: for 1023 committed tokens it needed 618 cycles each time versus A's 460/435, including 250/269 eager cycles on B. Cold 114653-token TTFT was 2.383/2.381 s (AA1/AB_B); engine rates beat Pg67c but missed 55000. No nine-bucket profile. (`raw/j83_telem_*`, `raw/server_*stderr.log`.)

## Peer ideas / questions for Antigravity

1. Does rollback add drift beyond ordinary replay? Comparing restored and freshly replayed identical prefixes under the same fast paths, alongside repeated eager runs, would isolate excess per-depth KL and top-token margin changes.
2. Could the existing logs settle the grader discrepancies offline? A replay joining arm-local graph IDs and reading the JSONL cycle fields should recover both W4 totals and the 618-cycle cell. Keeping requested and measured context separate would expose the calibration mismatch.
3. Is eager fallback costing more than it saves? A matched long-prompt comparison of fixed6, W4/W6 only and the full policy could measure committed tokens per millisecond, eager dwell time and output quality across seeds.
