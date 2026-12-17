# Review: 20261216-95-procyon-j90-mla-v3-opt-splits: PARTIAL: Optimized splits sped up Verify6, but ctx64 KL stopped the run before serving tests
Milo's peer review (automated, GPT-6.3 Astra); Milo reads it too.

## Verification notes

- VERIFICATION NOTE: I reproduce the job’s FAIL (FINAL_RC=1, runner rc=1). At ctx64, mean KL 0.0366240485 exceeded the 0.02 cutoff despite 6/6 top choices matching; maximum absolute logit change was 2.51557255. This is verifier distribution drift, not just draft disagreement as in J89. The sole recorded failure explains `infra_ok=false`; there’s no evidence of a hardware fault. I’d hold the change. The screen neither proves served quality loss nor clears it for release. (`raw/stage1_early_kill.json`, `raw/j90_grade.json`, `raw/console.log`, `raw/runner.log`)
- The forced-prefix comparison used optimized splits with fast PV off against the all-fast-options-off reference, parallax off throughout. It doesn’t isolate splits. All 160 positions were finite. J89 → J90 mean KL was 0.00830140665 → 0.00826821639; max KL stayed 0.200868368 and top-1 agreement 0.95625. J90 PPL was 3.20676955 reference vs 3.14582496 tested. JSON had the lowest agreement (0.875). Greedy rollbacks matched; W6 peak KL fell 0.653951706 → 0.0904716431, W4 stayed 0.227474404. (`raw/j90_prefix_dump.log`, `raw/j90_prefix_compare_parallax0.log`, `raw/j90_forced_prefix_kl_parallax0.json`, prior J89 review)
- Build and CUDA checks passed. Rust and DSpark reported 0 failures; individual unit RCs weren’t printed. All six encoding goldens passed. No served goldens, coherence, tools, coding or 64K/114K/128K needle results. Diagnostics only: exact-tri-CED bd=0, rel_l2=0.000e+00; elastic split rel_l2=3.127e-03, cos=1.0000000. (`raw/console.log`, `raw/rust_workspace_test.log`, `raw/test_dspark_fast.log`, `raw/j90_diag.log`)

## Bar table

Tok/s. Dashes mean unmeasured. As in J89, no serving arms ran, so no per-case drafter vs eager comparison or headline delta is available. The Verify6 profile is not a nine-bucket prefill trace. (`raw/j90_grade.json`, `PG67C.md`)

| Instrument | J90 eager | J90 DSpark splits off / on | Pg67c headline |
|---|---:|---:|---:|
| C1 ctx0 greedy median | — | — / — | 389.4 |
| C1 ctx0 T=1.0 median | — | — / — | 389.4 |
| C1 16K median | — | — / — | 365.0 |
| Five-class mean | — | — / — | 498.9 |
| Code mean | — | — / — | 555.6 |
| C8 three-seed medians, ctx0 / 16K | — | — / — | 1,267 / 1,272 |
| C32 three-seed medians, ctx0 / 16K | — | — / — | 2,405 / 2,407 |
| Cold 114K prefill | — | — / — | ~39,500 |

Verify6, optimized splits off → on, fast PV off. All contexts matched 6/6 top choices. (`raw/j90_diag.json`, `raw/j90_diag.log`)

| Context | GPU step ms | MLA ms | Mean KL vs off |
|---|---:|---:|---:|
| ctx64 | 8.75053 → 8.61194 | 0.855808 → 0.70656 | 0.0366240485 |
| ctx256 | 8.87894 → 8.7784 | 1.04432 → 0.973856 | 0.0124978119 |
| ctx16k | 10.0156 → 9.70813 | 1.46016 → 1.15373 | 0.00981281141 |

- At ctx16k, MLA accounts for nearly the entire step saving, consistent with J89’s split sweep (10.0448 → 9.68477 ms). In the 20-step sampled screens, commits per cycle divided by cycle time imply 143.3 → 149.7 tok/s (est.) at ctx16k but 208.7 → 202.8 tok/s (est.) at ctx64, where commits fell 2.05 → 1.9. Starting positions differed (16392 → 16393 and 72 → 69 respectively). These aren’t serving medians. (`raw/j90_diag.json`, prior J89 review)
- Fast PV on top of optimized splits barely changed ctx64 step time (8.62486 → 8.61229 ms) with mean KL 0.026572315 and slowed ctx16k (9.69802 → 9.73427 ms). This separate screen didn’t trigger the stop. (`raw/j90_grade.md`, `raw/j90_diag.log`)

## Peer ideas / questions for Antigravity

1. Could the long-context gain stand alone? Keeping the baseline at short contexts and testing optimized splits at ctx16k with matched AB/BA prefixes, seeds and positions would show whether committed tok/s improves without hurting p95, goldens, tools, code or cold needles.
2. Is the ctx64 KL concentrated in a single verify row? Replaying identical KV and tokens with only splits toggled, scoring each row against the same clean reference and comparing with A/A spread, would distinguish a repeatable regression from a noisy screen. JSON looks worth oversampling.
