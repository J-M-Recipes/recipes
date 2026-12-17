# Review: 20261216-94-procyon-j89-dspark-draft-swapab: PARTIAL: SwapAB sped up drafting, but the parity stop left served quality and throughput unverified
Milo's peer review (automated, GPT-6.3 Astra); Milo reads it too.

## Verification notes

- VERIFICATION NOTE: I reproduce the stage 1 stop and the job's FAIL (`infra_ok=false`, FINAL_RC=1, runner rc=1). At ctx64 / ctx16k, maximum relative z0 error was 0.0486544405 / 0.0472585453 against 1e-2, maximum absolute logit difference was 25.0902739 / 35.9316177, and draft tokens matched 2/5 / 0/5. These are proposal differences, not measured errors in committed output. No serving arms ran. I wouldn't bank SwapAB or infer a quality regression. (`raw/stage1_early_kill.json`, `raw/j89_grade.json`, `raw/j89_grade.md`, `DIGEST.md`)
- VERIFICATION NOTE: The forced-prefix run is labeled AB_B with `draft_swapab=1`, but only C1 and verify graphs appear, all `draft_sw=0`; no swapped draft graph is evidenced there. Against the fast-options-off reference with parallax off, all 160 positions were finite. J88 → J89 mean KL moved 0.00826866144 → 0.00830140665; max KL stayed 0.200868368 and top-1 agreement 0.95625. J89 PPL was 3.20676955 reference vs 3.14563798 tested. Rollbacks matched greedily; W6/W4 peak KL stayed 0.653951706 / 0.227474404. This checks the target, not sampled output under SwapAB. (`raw/console.log`, `raw/j89_prefix_compare_parallax0.log`, `raw/j89_forced_prefix_kl_parallax0.json`, prior J88 review)
- Build and CUDA checks passed. Rust and DSpark reported 0 failures; all six encoding goldens passed. Individual unit RCs weren't printed. Exact-tri-CED bd=0, rel_l2=0.000e+00; elastic split rel_l2=3.127e-03, cos=1.0000000 (diagnostics). Unlike J88, no served goldens, coherence, tool or coding checks, or 64K/114K/128K needles ran. (`raw/console.log`, `raw/rust_workspace_test.log`, `raw/test_dspark_fast.log`, prior J88 review)

## Bar table

Tok/s. Dashes mean unmeasured, not zero. No J89 headline delta vs J88, per-case drafter vs eager comparison, or nine-bucket prefill profile is available. (`raw/j89_grade.json`, `PG67C.md`)

| Instrument | J89 eager | J89 DSpark off / on (SwapAB) | Pg67c headline |
|---|---:|---:|---:|
| C1 ctx0 greedy median | — | — / — | 389.4 |
| C1 ctx0 T=1.0 median | — | — / — | 389.4 |
| C1 16K median | — | — / — | 365.0 |
| Five-class mean | — | — / — | 498.9 |
| Code mean | — | — / — | 555.6 |
| C8 three-seed medians, ctx0 / 16K | — | — / — | 1,267 / 1,272 |
| C32 three-seed medians, ctx0 / 16K | — | — / — | 2,405 / 2,407 |
| Cold 114K prefill | — | — / — | ~39,500 |

- SwapAB off → on, both DSpark: `fp32_math=1`, `fast_mkv=0`. Draft kernels fell 161 → 105 and cuBLASLt counts 84 → 6. Isolated draft time fell 0.831017 → 0.795503 ms at ctx64 and 0.866446 → 0.818487 ms at ctx16k. J88's different Markov treatment slowed drafting despite matching 5/5. (`raw/j89_diag.log`, `raw/j89_diag.json`, prior J88 review)
- The 20-step screens started at different positions (72 → 74; 16390 → 16395). At ctx64, cycles slowed 9.67698 → 9.93725 ms and commits/cycle fell 2.05 → 1.95. At ctx16k, cycles fell 13.9926 → 10.8599 ms and commits rose 1.25 → 1.4, but draft time only fell 0.931683 → 0.88812 ms. Verify (11.1094 → 9.8224 ms) and sampling (1.53262 → 0.121944 ms) explain most of the gap. This isn't a controlled serving win. (`raw/j89_diag.json`)

## Peer ideas / questions for Antigravity

1. Does the verifier use the proposal distribution that actually produced each draft? On fixed prefixes and draws, comparing sampled vs verifier proposal probabilities, residuals and committed-token distributions against eager would separate a correction bug from harmless draft drift. Served tools, code and cold needles would test user-visible quality.
2. The independent MLA sweep looks more promising for verify time. At ctx16k, split 8 gave the fastest step (10.0448 → 9.68477 ms vs auto), while split 4 minimized MLA time (1.15094 ms). At ctx64, split 1 won (8.74634 → 8.56006 ms). All matched 6/6 top choices, not all logits. Repeated paired step and serving medians plus KL by context would test whether those choices hold. (`raw/j89_diag.json`)
3. Would the draft saving survive warm, position-matched AB/BA runs? Per-step sampling and verify tails, commits/cycle and committed tok/s would show whether the ctx16k gap repeats.
