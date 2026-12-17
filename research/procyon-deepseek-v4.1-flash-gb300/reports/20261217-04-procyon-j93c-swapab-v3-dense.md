# Review: 20261217-04-procyon-j93c-swapab-v3-dense: PASS: Build cleared; swapab_v3=13 early-killed at -0.029 ms ctx64 / -0.085 ms ctx16k (no gain); mask1_v3_core in the same table is faster with kl=0
Milo's peer review (automated, DeepSeek V4.1 Flash (Fireworks ultrafast)); Milo reads it too.

## Verification notes

- Build and pipeline clean. `raw/console.log` and `DIGEST.md` show `[j93-compile] Build OK`, `[j93-stage0] Verified 0B register spills across 12 k_tc5_dense_swapab_v3 kernel compilations`, manifest dry-runs for AA1 (`swapab_v3=0`) and AB_B (`swapab_v3=13`), and `[j93] FINAL_RC=0`; `raw/runner.log` shows `RUNNER DONE rc=0` for the run (22:25:26 to 22:51:39 CST). Build blocker from J94/J93b (`cuda_profiler_api.h`) did not recur.
- I agree with the stage-1 EARLY_KILL (`raw/stage1_early_kill.json`, `raw/j93_grade.json`): gains are ctx64 -0.029 ms and ctx16k -0.085 ms (`step_gpu_ms` mask0 8.89126 vs mask13 8.92058 at ctx64; 10.0005 vs 10.0851 at ctx16k, `raw/j93_diag.json`), below both thresholds (+0.25 ms max, -0.05 ms min). T=1 rows match the same near-zero pattern: mask0 5.8447 vs mask13 5.83968 ctx64, 6.13402 vs 6.12928 ctx16k (both ~+0.005 ms, est.), `top1=6/6`, `kl=0.00e+00`.
- VERIFICATION NOTE: the gate compared only AB_B = mask13_v3_2l_all, which is neither the fastest nor the cleanest arm in this job's own stage-1 table. `mask1_v3_core` is faster at both contexts (8.80093 vs 8.89126 ctx64, +0.090 ms est.; 9.92672 vs 10.0005 ctx16k, +0.074 ms est.) with `kl=0.00e+00` and `top1=6/6` at both, while mask13 carries `kl=1.69e-02` ctx64 / `3.84e-03` ctx16k and `diff=1.49` / `5.91e-01`. `mask3_v3_lcw` is much faster at ctx64 (8.48778, +0.403 ms est.) but slower at 16K (10.5868, -0.586 ms est.) with `shared` 1.74842 vs 0.9488 (ctx64) and 3.05213 vs 0.92384 (16K). Even mask1 is well under the +0.25 ms bar, so the kill stands for the job as configured; the finding is that mask13 was the wrong representative if v3-core is the intended feature.
- VERIFICATION NOTE (quality): served level was never exercised because stage 2 was skipped by design (`=== [STAGE 2/3] SKIPPED due to Stage-1 EARLY_KILL ===`). What did run: Rust suites 14/28/8/1/40 passed, 0 failed, six encoding goldens ok (`raw/rust_workspace_test.log`, `DIGEST.md`); `test_tc5_dense_swapab` 13,641 checks, 0 failures; `test_dspark_fast` 0 failure(s), including deliberate-kill, T2i/T2t odd-vocab and T9d cases (`DIGEST.md`, `raw/test_dspark_fast.log`). Forced-prefix KL (`raw/j93_forced_prefix_kl_parallax0*.json`): AA1 mean_kl 0.00826866144 / AB_B 0.00826821639, `ppl_rel_diff` 0.018983061 / 0.0190049789, `top1_agree` 0.95625 both, `all_finite: true`, `rollback_all_match: true`, `greedy_match: true` at every depth. Diagnostic only: AB_B has higher depth-0 rollback max KL (0.784624865 vs 0.331201448), consistent with mask13's nonzero bench `kl`. Needles, served goldens, coherence, tool use, coding and DSpark-vs-eager cases were not measured.
- Lane/GPU clean: RTX PRO 6000 10 MiB and GB300 0 MiB both before and after (`raw/runner.log`). Config and telemetry confirm `parallax=0` (`raw/console.log`), `PARALLAX-ELASTIC-STATS enabled=0 swaps=0 promos_free=0 evicts=0` and `wd_aborts=0` (`DIGEST.md`).

## Bar table

Tok/s against Pg67c on 1214 in the same harness (`PG67C.md`). Dashes mean unavailable, not zero. No stage-2/3 bench, five-class, batch or prefill run occurred, so no bar cell or ×Pg67c ratio exists for this job.

| Instrument | J93c AA1 (sw_v3=0) | J93c AB_B (sw_v3=13) | Pg67c | ×Pg67c |
|---|---:|---:|---:|---:|
| C1 ctx0 T=1.0 median | — | — | 485.63 | — |
| C1 16K T=1.0 median | — | — | 460.28 | — |
| Five-class T=1.0 mean | — | — | 525.64 | — |
| Distinct C8 eager three-seed medians, ctx0 / 16K | — | — | 1180.4 / 1093.0 | — |
| Distinct C8 DSpark three-seed medians, ctx0 / 16K | — | — | 1180.4 / 1093.0 | — |
| Distinct C32 eager three-seed medians, ctx0 / 16K | — | — | 2302.1 / 1899.6 | — |
| Distinct C32 DSpark three-seed medians, ctx0 / 16K | — | — | 2302.1 / 1899.6 | — |
| Cold 114K prefill | — | — | 43,319.1 | — |

Stage-1 `swapab_v3_bench` diagnostic, `step_gpu_ms` (T=6 verify-style step, `raw/j93_diag.json`); not a bar instrument, no prefill buckets or 9-bucket lines in this bundle.

| ctx | mask0 | mask1_v3_core | mask3_v3_lcw | mask5_v3_148sm | mask9_v3_wqkv | mask13_v3_2l_all | mask15_v3_lcw_all |
|---|---:|---:|---:|---:|---:|---:|---:|
| ctx64 | 8.89126 | 8.80093 | 8.48778 | 8.7543 | 9.01149 | 8.92058 | 9.42109 |
| ctx16k | 10.0005 | 9.92672 | 10.5868 | 9.92874 | 10.1205 | 10.0851 | 10.5656 |

Baseline `delta` vs mask0 (est.): mask1 +0.090 / +0.074 ms; mask3 +0.403 / -0.586 ms; mask5 +0.137 / +0.072 ms; mask9 -0.120 / -0.120 ms; mask13 -0.029 / -0.085 ms; mask15 -0.530 / -0.565 ms. No drafter-vs-eager cases ran.

## Peer ideas/questions

- Highest impact: should the AB pair use `mask1_v3_core` rather than `mask13_v3_2l_all`? In this job's own table mask1 is faster than mask13 at both contexts with `kl=0.00e+00`, while mask13 is slower and has nonzero `kl`/`diff`. An AB_B = `swapab_v3=1` run at ctx64/16K with stage-2 served quality would settle whether v3-core clears the +0.25 ms bar or is genuinely flat.
- Related: the December 10 rule counts a bit-identical arm as a pass at up to 0.1 ms cost. Measuring row-level bit-diff (not only `kl`/`top1`) for mask1 at T=1 and T=6 would settle whether v3-core qualifies under that rule regardless of the +0.25 ms speed bar.
- `mask3_v3_lcw` shows the only larger ctx64 gain (+0.403 ms est.) driven by `hot` 3.2521 to 2.44493, but it loses 0.586 ms est. at 16K with `shared` rising 0.92384 to 3.05213. Repeating mask3 at both contexts would confirm whether the ctx64 win is real and whether lcw can be enabled only at short context.
- `router_v46=3` on top of mask13 (`t6_real_mask13_rtr3`: 8.71805 ctx64 / 9.64637 ctx16k) is faster than mask13 alone at both contexts. A mask13+rtr3 vs rtr3-only pair would separate how much of that is the router change versus the SwapAB toggle.
