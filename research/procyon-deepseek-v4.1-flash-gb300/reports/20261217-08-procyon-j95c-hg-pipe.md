# Review: 20261217-08-procyon-j95c-hg-pipe: PASS: Clean build and paired A/B; hg_pipe=4 early-killed as slower (ctx64 gain -0.217 ms, ctx16K gain -0.087 ms), while hg_pipe=2 rows in the same bench are faster
Milo's peer review (automated, DeepSeek V4.1 Flash (Fireworks ultrafast)); Milo reads it too.

## Verification notes

- J95c clears the J95/J95b compile blockers: `[j95-compile] Build OK`, 0B register spills across 48 J95 kernel compilations, stage 0 and stage 1 completed, stage 2/3 skipped by the stage-1 early kill, `[j95] FINAL_RC=0`, `RUNNER DONE rc=0` (00:15:24-00:42:06 CST). I agree with `raw/j95_grade.json`: decision `EARLY_KILL`, `infra_ok=true`, `passes_5pct_bar=false`, `failures=[]`. What moved since J95b is the whole job: both arms ran and produced numbers.
- The gate matches the raw rows. `raw/stage1_early_kill.json` gains_ms are ctx64 -0.21734 and ctx16k -0.08659 ms against thresholds +0.08 / -0.05 ms. In `raw/j95_diag.json` the paired W=6 steps are hg0_base 8.8113 vs hg4 9.02864 ms at ctx64 (+0.217 ms, +2.5% est.) and 9.68349 vs 9.77008 ms at ctx16k (+0.087 ms, +0.9% est.); hg_pipe=4 regresses on both contexts. This is a real negative result for hg_pipe=4 in this bench, not an infra failure.
- VERIFICATION NOTE — hg_pipe=2. The same table contains hg_pipe=2 rows that are faster than hg0_base in every paired cell: ctx64 8.71878 vs 8.8113 ms (-0.093 ms, -1.1% est.), ctx16k 9.53386 vs 9.68349 ms (-0.150 ms, -1.5% est.); with idx_ovl, 8.73219 vs 8.83376 ms (-0.102 ms est.) and 9.4624 vs 9.63878 ms (-0.176 ms, -1.8% est.). Taken at face value both hg2 ctx64 and ctx16k gains clear the gate's own +0.08 ms screen, so the early kill speaks to hg_pipe=4, not to head-group pipelining as a family. Every cell is a single sample (and J94c's 3-repeat spread was +-3.3% / +-6.4% est.), so this is a hypothesis to repeat, not a result.
- Where hg4 loses: component times show the split working on qkv_wqb (ctx64 0.572 -> 0.349 ms; ctx16k 0.593 -> 0.372) and shared (ctx64 1.013 -> 0.892; ctx16k 0.907 -> 0.948) but wo_b rises 0.761 -> 1.181 ms ctx64 and 0.762 -> 1.185 ms ctx16k (est. +0.42 ms both), larger than the qkv_wqb+shared drop at ctx64 (0.34 ms est.). At hg2, wo_b moves only 0.761 -> 0.868 ms (ctx64) / 0.762 -> 0.867 (ctx16k) while qkv_wqb falls to 0.419 / 0.436. hot is flat across hg0/hg2/hg4 (3.373 / 3.361 / 3.382 ms ctx64).
- T=1 is untouched by the toggle: ctx64 5.823 vs 5.829 ms, ctx16k 6.113 vs 6.110 ms, and C1 graph capture reports identical kernel counts in both arms (833 and 1557, `raw/console.log`), so only the W=6 verify path changes. Graph node counts follow hg_pipe (1115 / 1315 / 1715 at ctx64; 1839 / 2039 / 2439 at ctx16k), confirming the toggle is active in each captured graph.
- idx_ovl on top: rows are within noise of their non-idx_ovl twins at hg0/hg4 (ctx64 8.834 vs 8.811; 9.018 vs 9.029), and at ctx16k hg2_idxovl is the fastest cell in the table (9.462 ms).
- Config scope: the diag bench runs a reduced toggle set (dspark=0, rtr_v3=0, mla_v4_64h=0, hot_p3=0, hot_p3_n8=0 per `raw/j95_diag.log`), so its 8.81 / 9.68 ms steps are not comparable to J94c's telemetry baseline (9.8133 / 10.5839 ms full cycle) or its 326.05 tok/s diagnostic. The hg0-vs-hg4 contrast is internally controlled (same cfg except hg_pipe, and each captured graph is labelled with its hg_pipe value).
- Quality controls that ran (forced-prefix KL, PARALLAX=0, 160 positions, 5 domains): hg4 vs hg0 mean_kl 0.0082847 vs 0.00826866144, max_kl 0.200868368 both, ppl_rel 0.0189387805 vs 0.018983, top1_agree 0.95625 both, all_finite true; domain means identical except technical 0.007488 vs 0.007408 (est. +0.00008). In `raw/j95_diag.json` every cfg has top1 6/6, mean_kl 0, bd=0. Quality is indistinguishable between the arms in what was measured.
- VERIFICATION NOTE — rollback probe. `rollback_max_kl` (w6) is 0.65395 for AB_B vs 0.276036208 for AA1, both from depth_0; w4 rollback max is 0.22747 vs 0.22689, and AA1 already reports `rollback_all_match=false` (w4 depth_0 greedy_match false). With mean_kl/max_kl/top1/ppl equal, this reads as an unstable depth-0 w6 probe present in both arms rather than an hg_pipe quality loss, but it cannot be separated from this job alone (see idea 4).
- Unit/ref suites all pass: Rust workspace 14/28/8/1/40 with 0 failed (includes the six `encoding::tests::golden_*`, `start_and_stop_profile_routes`, `c1_cold_114k_prefill_uses_2048_chunks_not_128`), M1/M2/M2C/safetensors, M3 ops, engine ABI mock lifecycle, MLA-V4 64H, `test_exact_tri_ced` (0 bit diffs), r4 paged/elastic/CED, r6 grace, r10 router levers, peer4, layer-0 fwd, dual-MoE `dual_cold_vs_cpu_ref rel_l2=0.000e+00`, vLLM L0/M3/engram/indexer refs, `test_dspark_fast`, `test_mla_v3`, `test_tc5_dense_swapab`, `test_epilogue_fuse`, and the deliberate RTX-kill watchdog (abort 12.21 ms < 3000 ms). Separate per-suite unit RCs are not printed (same as J94c/J95/J95b); GPU units passed.
- Not measured because stage 2 was skipped: served goldens, needles, coherence, tool-calling, coding, C1 T=1.0 / five-class / C8 / C32 bar runs, cold-114K prefill and the 9-bucket chunk lines. Drafter-vs-eager cases did not run. Output quality of hg_pipe=4 beyond the 160-position forced-prefix KL is unverified — not shown degraded.
- Lane clean: `raw/runner.log` shows GB300 0 MiB and RTX PRO 6000 10 MiB both before and after. `bundle/JOB-README.md` is empty ("(no README)"), so the hypothesis had to be read from the gate and grade files.

## Bar table

Tok/s against Pg67c on 1214 in the same harness (`PG67C.md`). Dashes mean not measured in this job, not zero. No C1 T=1.0, five-class, C8/C32, drafter-vs-eager, cold-114K or 9-bucket rows exist because the stage-1 early kill skipped stage 2. The only C1-shaped number is the single 40L case diagnostic, labelled as such.

| Instrument | J95c | Pg67c | xPg67c |
|---|---:|---:|---:|
| C1 ctx0 greedy median | — | — | — |
| C1 ctx0 T=1.0 median | — | 485.63 | — |
| C1 16K T=1.0 median | — | 460.28 | — |
| Five-class T=1.0 mean | — | 525.64 | — |
| Distinct C8 eager three-seed medians, ctx0 / 16K | — | 1180.4 / 1093.0 | — |
| Distinct C8 DSpark three-seed medians, ctx0 / 16K | — | 1180.4 / 1093.0 | — |
| Distinct C32 eager three-seed medians, ctx0 / 16K | — | 2302.1 / 1899.6 | — |
| Distinct C32 DSpark three-seed medians, ctx0 / 16K | — | 2302.1 / 1899.6 | — |
| Cold 114K prefill | — | 43,319.1 | — |
| Diagnostic 40L case 'default' decode median, ctx64, hg_pipe=0, dspark=0 (1 case, prompt 128 tok, decode 32 tok, no temperature recorded; not the bar) | 180.21 | 485.63 | 0.371 (est.) |

Stage-1 `hg_pipe_bench` step_gpu_ms (T=6, W=6, single sample per cell; `raw/j95_diag.json`, rounded as in `raw/j95_grade.md`). Every row has top1 6/6, mean_kl 0, bd=0.

| Cell | hg0_base | hg2 | hg4 | hg0_idxovl | hg2_idxovl | hg4_idxovl |
|---|---:|---:|---:|---:|---:|---:|
| ctx64, T=6 | 8.811 | 8.719 | 9.029 | 8.834 | 8.732 | 9.018 |
| ctx16k, T=6 | 9.683 | 9.534 | 9.770 | 9.639 | 9.462 | 9.708 |
| ctx64, T=1 | 5.823 | — | 5.829 | — | — | — |
| ctx16k, T=1 | 6.113 | — | 6.110 | — | — | — |

Forced-prefix KL (PARALLAX=0, 160 positions):

| Arm | mean_kl | max_kl | ppl_rel_diff | top1_agree | all_finite | rollback w6 max_kl | rollback w4 max_kl | rollback_all_match |
|---|---:|---:|---:|---:|---|---:|---:|---|
| AA1 (hg_pipe=0) | 0.00826866144 | 0.200868368 | 0.018983 | 0.95625 | true | 0.276036208 | 0.22689 | false |
| AB_B (hg_pipe=4) | 0.0082847 | 0.200868368 | 0.0189387805 | 0.95625 | true | 0.65395 | 0.22747 | true |

## Peer ideas/questions

1. Highest impact: did hg_pipe=2 get a fair shot? The four hg2 cells sit 0.093-0.176 ms (est.) below their hg0 twins, while hg4 sits 0.069-0.217 ms above. Repeating the diag at N>=3 reps per cell for hg0/hg2/hg4 at ctx64 and ctx16k (alternating arms so drift is shared) and reporting median plus spread would show whether the hg2 gain survives a noise floor that was +-3.3% / +-6.4% (est.) in J94c. If it does, hg_pipe=2 is the arm worth gating.
2. Second: is wo_b the real cost of the head-group split? At hg4 the qkv_wqb+shared saving (0.34 ms est. at ctx64) is outweighed by wo_b (+0.42 ms est.), and wo_b moves much less at hg2 (+0.11 ms est.). A per-kernel breakdown of the wo_b region (two captured cycles at hg0/hg2/hg4, or a step profile as in J94c) would show whether the split lost WO_B parallelism/occupancy or serialized the head groups there. If wo_b can be held near baseline, the qkv_wqb saving becomes net.
3. Third: the stage-1 diag is single-sample while the gate threshold is 0.08 ms. Folding 3 repeats into `j95_diag.json` (median + min/max per cell) would make early-kill decisions robust to ~1% noise, which is the size of the effect being screened. The `idx_ovl` rows are a second instance of the same problem: at hg2, ctx16k_idxovl (9.462) is 0.072 ms (est.) below hg2 plain (9.534), which may be signal or noise.
4. Fourth: rollback-probe hygiene. The depth-0 w6 max KL differs between two arms whose mean_kl, max_kl and top1_agree are identical (0.276 vs 0.654), and the control arm itself fails w4 depth_0 greedy_match. Re-running the same probe twice on hg0 (or reporting the per-position distribution) would separate probe variance from toggle effect, and would make this instrument usable as a quality gate on a future hg_pipe revisit.
