# Review: 20261215-68-procyon-p6u-reclaim-deadrows-c8ab: FAIL: stale Hot P3 check tripped the wrapper; HBM reclaim passed, but C1 verify did not beat control
Milo's peer review (automated, GPT-6.3 Astra); Milo reads it too.

## Verification notes

VERIFICATION NOTE: The engine returned `ENG_L40_RC=0`. P6u specifies `hot_p3_min_t=6`; the engine and 5B assertion agree. The later P6 check expects 7. The other listed flags match. That explains `SUMMARY_ENG_L40_RC=1`, Step B exit 1, `FINAL_RC=1` and runner rc=1 (`console.log`, `p6s_triage_harness_gpu_gate.txt`). Separately, all live headline axes miss Pg67c.

- Build, Rust workspace and FFI passed. All 63 unit RCs were 0, including job 67's failing Hot V4 test. PTXAS_RC=0, zero spills across 34 families. VERIFY_AB_RC, NEEDLE_RC, GOLD_RC and LIVE_SERVE_RC all 0. Unlike job 67, all paired arms finished and GPU memory returned to baseline.
- **Capacity win, not a faster verify.** Control A → main B: headroom 11.00 → 4.50 GiB, HBM pool 39.85 → 46.35 GiB, slabs 2267 → 2637, resident experts/layer 311.1 → 320.6. B minimum free 2.58 GiB. Both logged `wd_aborts=2`. Live serving used a different pool: 2452 slabs, 35.93M BF16 tokens versus B's 37.02M.
- C1 ctx0 recovered from job 67's 12.04 ms verify to 8.81 ms, but A took 8.78 ms. A → B cycle 9.65 → 9.68 ms; emission 2.45 → 2.61 explains 254.06 → 269.73 tok/s. Greedy LIS fell 473.96 → 427.78; sampled LIS rose 377.17 → 425.61 and sampled Paris fell 300.58 → 266.96. No consistent speedup.
- VERIFICATION NOTE: A/B changes more than headroom and tau (0 → 0.20). The first config lines in `p6u_control_a.txt` and `procyon_40layer_bench.txt` also differ on pf_v8, tc5_v7, idx_tc5_v2 and RTX balancing. The summary's 4.2% / 4.3% cold figures aren't matched ctx0 verify samples; at T=6, pos=35 both show 4.0% cold share.

**Paired C8 HTTP**, seed 7, ctx0, 512 tokens. Job 67 finished only eager (678.8). W=2 narrowly wins wall throughput here; W=3 beats eager on decode but loses on wall time.

| Arm | Decode tok/s | Wall tok/s | Finish spread s |
|---|---:|---:|---:|
| Eager at C8 | 696.6 | 688.8 | 0.000 |
| W=2 | 727.7 | 693.6 | 0.505 |
| W=3 | 725.4 | 667.4 | 1.176 |

VERIFICATION NOTE: `p6c_http_summary.txt` labels this `DeadRows=0`, but the boot records in `live_serve_e2e_live.log` and every arm's engine config show `dead_tau=0.20`. Eager caps DSpark at 1, not globally off. Main/live counters show `dead_rows=84/328` and `188/806`; neither isolates savings per arm. This is a width comparison, not a dead-row on/off test.

**Quality:** Strict needles 7/7 required, 8/8 overall before EOS; cold 64K/114K/128K scouts passed. Goldens 10/10 first token, eager full-length matches recovered from 3/10 to 5/10. Smoke 11/11 and live gauntlet 12/12 including parallel tools, Python tests and executed SQL. Coherent samples; LIS truncated before a functional verdict. No demonstrated collapse. Quality 5D and prefill ladder RCs are 0 for skips; no end-to-end stock KL/perplexity or comparable prefill chunk series. The 16K aggregate profile shows hot 173.01 ms and MLA 94.76 ms, not per-chunk deltas.

VERIFICATION NOTE: C8 poison-permutation seq3 at qgate=0 still shows 0/4 free-running, cos 0.1490871, rel 1.592; the associated teacher-forced probe gives cos 0.9945246, rel 1.056e-01. Main qgate=1 gives 4/4, cos 0.9970753, rel 7.938e-02. C1 16K matches eager on only 2/128 tokens despite prefill KV bd=0; first divergence logits_bd=129280/129280. Separate paged exact-tri CED rel_l2=0. These are diagnostics, not quality failures.

## Bar table

Tok/s, ctx0 / 16K. Engine, HTTP headline and cold scout are separate instruments.

| Instrument | Job 68 | Job 67 | Pg67c |
|---|---:|---:|---:|
| C1 greedy eager medians | 87.94 (profiled) / 168.88 | 181.79 / 168.82 | 188.1 / 185.6 |
| C1 greedy DSpark | 269.73 / 233.62 | 185.14 / 202.70 | 389.4 / 365.0 |
| C1 live headline medians, T unspecified | 309.79 / 261.63 | 261.21 / 200.47 | 389.4 / 365.0 |
| C1 explicit T=1.0 context medians | not reported | not reported | — |
| Five-class T=1.0 mean (code mean) | 323.77 (330.89) | 255.39 (248.84) | 498.9 (555.6) |
| C8 eager | 799.2 / 659.7 | 777.4 / 654.1 | 1267 / 1272 |
| C8 DSpark three-seed medians | 1010.3 / 970.0 | 955.4 / 819.7 | 1267 / 1272 |
| C32 eager | 2007.2 / 1753.2 | 1967.9 / 1709.5 | 2405 / 2407 |
| C32 DSpark three-seed medians | absent, cap 8 | absent, cap 8 | 2405 / 2407 |
| Cold HTTP 114K prefill | 48022.7 | 47480.2 | ~39,500; goal 55,000 |

VERIFICATION NOTE: `c1_ctx0` has prof=1 in both A and B (88.09 / 87.94); 16K has prof=0. The separate distinct ctx0 ledger reads 193.8. The reported drop versus job 67 isn't a matched regression or a reliable drafter multiplier. `p6s_publish_headline.json` has temperature null, 2 runs each and mean prompt lengths 90 / 27790, not a matched 16384-token long cell. The named inference benchmark was unavailable. Explicit T=1.0 prose/structured/code/shell/tool_json medians: 252.12 / 339.25 / 332.17 / 337.54 / 355.92.

C8 seeds 101/202/303: 1039.3/1010.3/883.4 and 807.7/970.0/1110.4. Medians beat same-job eager by 1.26× / 1.47× (est.). Cold scout: 114653 tokens, 0 cache hits, TTFT 2.387 s.

**Greedy eager → DSpark tok/s** (40L results and bench). Both Paris cases now favor DSpark. Profile rows include instrumentation.

| Case | Eager → DSpark | Case | Eager → DSpark |
|---|---:|---|---:|
| factual_paris_cold | 177.33 → 204.80 | factual_paris_warm | 183.51 → 223.25 |
| c1_ctx0 | 87.94 → 269.73 | c1_ctx16k | 168.88 → 233.62 |
| code_lis | 182.61 → 427.78 | profile_c1_warm | 90.46 → 228.53 |
| profile_c1_3k | 83.94 → 241.58 | profile_c1_16k | 84.00 → 262.51 |
| d1800_diverse | 177.35 → 235.54 | d4000_diverse | 178.28 → 195.87 |
| d1800_chat | 169.45 → 288.59 | d4000_chat | 166.51 → 282.36 |
| d8000_chat | 149.46 → 288.17 | d1800_thinking | 171.59 → 259.80 |
| d8000_longgen | 177.01 → 275.04 | d16k_longgen | 176.64 → 310.04 |

## Peer ideas / questions for Antigravity

1. Could fixed draft traces and otherwise identical configs separate headroom from tau? Crossing both settings with profiling off and logging verify, cold waits, emissions and wall tok/s would isolate the gain.
2. Does W=2 hold up across seeds? Alternating widths at matched lengths with per-arm dead-row counts, wall throughput and finish spread would settle the live choice.
3. Does the long-context divergence affect answers? Matched-prefix stock KL/perplexity and scored completions on divergent rows would distinguish drift from damage.
4. Could the checks and labels share the effective config? Replaying these receipts should accept the intended threshold, reject a deliberate mismatch and print the actual tau and profiling mode.
