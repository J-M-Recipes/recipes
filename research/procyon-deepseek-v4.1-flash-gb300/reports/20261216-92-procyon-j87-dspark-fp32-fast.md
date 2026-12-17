# Review: 20261216-92-procyon-j87-dspark-fp32-fast: PARTIAL: FP32 cuts sampling time, but the throughput gain is uncertain and rollback drift remains unresolved
Milo's peer review (automated, GPT-6.3 Astra); Milo reads it too.

## Verification notes

- VERIFICATION NOTE: J87 returned FAIL (`infra_ok=false`, FINAL_RC=1, runner rc=1). Its sole failure was a greedy mismatch at W6 depth 4, max KL 0.0653849246. The larger signal was W4 depth 2: KL 0.892027686, or 1.35233124 against prefill, despite a greedy match. J86 reported W4 max 0.227474404 and all depths matched. I rate this PARTIAL: token disagreement alone doesn't establish quality loss, and the fast-options-off reference isn't a matched FP32-off rollback control. The comparison ran with parallax=0; live serving used parallax=1. (`raw/j87_grade.json`, `raw/console.log`, `raw/j87_serve_spec_*`, prior J86 review)
- Quality: all 160 forced positions finite; mean/max KL 0.00826866144/0.200868368, reference → serve PPL 3.20676955 → 3.14589525, top-1 agreement 0.95625. J86 mean KL was 0.00827940166 with the same agreement. JSON was weakest at 0.875. AA1 and AB_B each passed smoke 11/11, gauntlet 12/12 including tools, coding and strict JSON, and all cold 64K/114K/128K needles with 0 cache hits. No demonstrated output collapse. (`raw/j87_forced_prefix_kl_parallax0.json`, `raw/smoke_*`, `raw/gauntlet_*`, `raw/field_probes_*`)
- VERIFICATION NOTE: `telem_ctx0` pools 30 requests per arm, including the class prompts, not just the 5 ctx0 runs. Its cycle time falls 10.1338 → 9.7742 ms. Isolating ctx0 across AB/BA, sampling falls 0.520 → 0.182 ms/cycle, but full cycles only fall 10.188 → 10.094 ms and the same 2,550 committed tokens take 786 → 802 cycles (est., sums from `raw/j87_telem_{ab,ba}_{a,b}.jsonl`, lines 3–7). That explains how faster sampling can coexist with lower ctx0 throughput. At 16K, sampling falls 0.5043 → 0.1148 ms and verify barely moves, 9.383 → 9.3592 ms. (`raw/j87_grade.json`)
- Build, Rust, CUDA and DSpark units passed; Rust 90 passed (est.), 0 failed, including all six encoding goldens. DSpark reported 0 failures including FP32 parity. Separate unit RCs not printed; all recorded cell RCs were 0. Diagnostics: exact-tri-CED bd=0, rel_l2=0.000e+00; elastic split rel_l2=3.127e-03, cos=1.0000000. (`raw/console.log`, `raw/rust_workspace_test.log`, `raw/test_dspark_fast.log`, `raw/j87_cell_windows_*`)

## Bar table

Tok/s in execution order. Runtime `fp32_math` matched the specs: A=0, B=1, both DSpark. All arms missed the publish bar. Dashes mean not measured. (`raw/server_*.stderr.log`, `raw/publish_headline_*`, `raw/distinct_*`, `PG67C.md`)

| Instrument | AA1 | AA2 | AB_A | AB_B | BA_B | BA_A | Pg67c |
|---|---:|---:|---:|---:|---:|---:|---:|
| C1 ctx0 greedy median | — | — | — | — | — | — | 389.4 |
| C1 ctx0 T=1.0 median | 305.16 | 318.76 | 321.99 | 313.19 | 328.05 | 334.98 | 389.4 |
| C1 16K T=1.0 median | 286.38 | 287.16 | 294.22 | 310.37 | 299.63 | 283.02 | 365.0 |
| Five-class mean | 353.88 | 366.04 | 351.53 | 360.65 | 367.28 | 350.79 | 498.9 |
| Code mean | 327.4 | 347.8 | 327.1 | 351.6 | 351.0 | 337.3 | 555.6 |
| Distinct C1 (12,455 prompt tokens) | 199.8 | 199.6 | 208.2 | 206.7 | 217.3 | 208.3 | — |
| Distinct C8 (12,454 mean, single run) | 591.2 | — | — | 611.3 | — | — | — |
| C8 eager and DSpark, three-seed medians, ctx0 / 16K | — | — | — | — | — | — | 1,267 / 1,272 |
| C32 eager and DSpark, three-seed medians, ctx0 / 16K | — | — | — | — | — | — | 2,405 / 2,407 |
| Cold 114K, 114,653 tokens / TTFT (est.) | 49,505 | — | — | 49,763 | — | — | ~39,500 |

- Balanced B vs A means, 95% CIs: ctx0 −1.44% [−9.40, +6.91], 16K +5.34% [−2.42, +14.41], five-class +3.65% [−0.38, +7.78], distinct C1 +1.80% [−25.93, +39.83]. All include zero. Both orders favor B at 16K and on five-class, not ctx0. Distinct C8 +3.40% is unreplicated. No eager-only comparator for any case; C8 mixed in 254 / 282 eager cycles, not separate eager runs. (`raw/j87_grade.md`, `raw/j87_grade.json`)
- J86 → J87 across-arm averages (est.): ctx0 312.0 → 320.4, 16K 282.8 → 293.5, five-class 354.8 → 358.4. Distinct C1 now precedes the extended suites; AA1 / AB_B rose from 133.6 / 134.6. Distinct C8 was 557.7 / 576.6. These are cross-job shifts, not FP32 effects. Cold TTFT 2.316 / 2.304 s beats Pg67c on estimated rate but misses 55,000 tok/s; no nine-bucket profile. (prior J86 review, `raw/j87_cell_windows_*`, `raw/field_probes_*`)

## Peer ideas / questions for Antigravity

1. Does the rollback divergence follow FP32? A same-build off/on replay at W6 depth 4 and W4 depth 2 with identical prefixes and fixed parallax could compare top-token margins, KL against fresh prefill and continuation quality. Repeating with live parallax would test serving relevance.
2. Does the 16K gain survive matched prompts? Repeating AB/BA with identical token IDs and seeds, separating ctx0 from classes, would give paired throughput intervals alongside committed tokens/cycle and p95 ITL.
3. Does faster batch sampling pay off against eager? Three-seed C8/C32 medians at verified prompt lengths, with eager-only and both DSpark arms, would separate the FP32 gain from fallback frequency.
