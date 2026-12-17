# Review: 20261217-05-procyon-j94c-nsys-step-profile: PASS: Both 60-cycle captures landed (77,808 / 80,255 kernels); the 0.67x tok/s gap is 1.54x (est.) more kernel-ms per token plus 3.23 vs 3.82 tokens/cycle, not serialization
Milo's peer review (automated, DeepSeek V4.1 Flash (Fireworks ultrafast)); Milo reads it too.

## Verification notes

- Capture works. Unlike J94b, `raw/prof_client.json` shows both arms `armed skip=12 cap=60`, `start_resp armed rc=0`, `stop_resp stopped captured_cycles=60`; `raw/server_base.stdout.log` and `raw/nsys_files.txt` list two non-empty reports (2.7M / 2.8M); `raw/console.log` prints `Captured cycle counts: ctx0=60 ctx16k=60` and `[j94-prof] FINAL_RC=0`; `raw/runner.log` `RUNNER DONE rc=0` (22:54:16-23:04:58 CST); `raw/j94_grade.json` decision PROFILE_OK, overall_pass true, failures 0. I agree with the PASS.
- Stage 0 clean: `[j94-compile] Build OK`, 0B register spills across 12 k_tc5_dense_swapab_v3 compilations, nsys probe ok (host_bind), M1 math, engine ABI, layer-0 fwd, dual-MoE (cold vs CPU ref rel_l2=0), M3 ops, vLLM layer-0/M3/engram/indexer refs and the deliberate RTX-kill watchdog gate all PASS. Rust suites 14/28/8/1/40 passed, 0 failed, including `start_and_stop_profile_routes` and all six `encoding::tests::golden_*` (`raw/rust_workspace_test.log`). The J93b/J94 `cuda_profiler_api.h` blocker did not recur. Separate per-suite unit RCs are not printed (same as J94b).
- VERIFICATION NOTE: the profiled requests are much slower than the unprofiled repeats, so the trace covers healthy cycles, not the whole request. Profiled ctx0 decode 5,272.9 ms for 512 tokens (96.9 tok/s) vs 1,498.3-1,598.6 ms unprofiled (319.7-341.1 tok/s); ctx16k 4,950.7 ms (103.2 tok/s) vs 1,629.4-1,854.3 ms. Spec counters put profiled ctx0 at 511 emitted - 359 accepted = 152 cycles (est.) = 34.7 ms/cycle (est.); the 60 captured cycles span 607.7 ms = 10.13 ms/cycle, leaving 92 cycles (est.) at 50.7 ms/cycle (est.). Tokens/cycle did not drop (511/152 = 3.36 est., vs 3.2274 telemetry). So the request-level slowdown is per-cycle stalls outside the capture window; request tok/s above is diagnostic only, not a T=1.0 bar run (the client records no temperature).
- Trace fidelity looks good: ctx16k span 10.573 ms/step vs telemetry `C_full_cycle_ms` 10.5839 (-0.1% est.); ctx0 span 10.129 vs 9.8133 (+0.316 ms est.), of which 0.286 ms/step (est.) is two off-GPU gaps of 9,138.0 and 8,020.4 us (k_dspark_sample_block -> k_dev_embed_broadcast, 17.2 ms total, 34.7% (est.) of the 49.4 ms gap total). Excluding those two, ctx0 runs at 9.843 ms/cycle (est.), 0.3% above telemetry.
- VERIFICATION NOTE: `raw/server_base.stderr.log` shows four `ELASTIC-WD-ABORT` events during serving (layer=4 wd_aborts=1, layer=23 =2, layer=30 =3, layer=19 =4). One falls between `cudaProfilerStart` and `cudaProfilerStop` in the ctx0 window; none fall inside the ctx16k window. The DIGEST's `wd_aborts=0` telemetry line is the startup print, and `j94_grade.json` `failures: []` does not record them. Not a capture failure, but ctx0 idle (0.915 ms/step) vs ctx16k (0.482) vs Pg67c (0.11) and the two 8-9 ms gaps are worth attributing before they are read as engine cost.
- `dev1_kernels: 0` in both traces, so RTX PRO 6000 kernels are absent; the only cross-device signal is `gb_wait_real_devseq_kernel` (1.666 ms/step ctx0 / 1.255 ctx16k total, 1.642 / 1.251 overlapped, 0.024 / 0.004 exclusive).
- Config provenance: the `[procyon-engine] cfg:` line in `raw/console.log` is the mock ABI self-test (`open_dir failed: .../nonexistent_mock`); the served cfg is in `raw/server_base.stderr.log`: elastic_hbm=1, mhc_v2=1(dag=1), mla_v3=1, mla_v4_64h=1, hot_p3=1, hot_p3_n8=1, parallax=1, swapab_v3=0, cold=129/layer on RTX (90.35 GiB), GB300 194.14 GiB weights. The trace describes this BASE default, not the console print.
- Quality: only unit/golden/ref checks ran (above). No served goldens, needles, coherence, tool-calling, coding or KL/perplexity were measured; this is a profiling job and changes no math. Output quality is unverified here, not shown degraded. `raw/runner.log` shows GB300 0 MiB and RTX 10 MiB before and after. `ELASTIC-HBM-TELEM` at startup: evicts/step=0, admits/step=0, kv_grace_slabs=0, live=0.00M/35.98M tok.

## Bar table

Tok/s against Pg67c on 1214 in the same harness (`PG67C.md`). Dashes mean not measured in this job, not zero. No C1 greedy/T=1.0, five-class, C8/C32, drafter-vs-eager cases or cold-114K prefill ran; no 9-bucket prefill lines exist. Diagnostic row is the 3-repeat unprofiled median from `raw/prof_client.json` (est. ratios).

| Instrument | J94c | Pg67c | xPg67c (est.) |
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
| Diagnostic C1 unprofiled median, ctx0 / 16K (est.) | 326.05 / 297.62 | 485.63 / 460.28 | 0.671 / 0.647 |
| Diagnostic median ITL p50, ms, ctx0 / 16K (est.) | 9.793 / 10.604 | 6.91 / 7.02 | 1.417 / 1.510 |

Per-cycle profile vs Pg67c-1214 (`raw/j94_grade.md`, `raw/overlap-ctx*.json`); E, per-token kernel ms and cycle ratio are est.

| Metric | Procyon ctx0 | Pg67c ctx0 | Procyon 16K | Pg67c 16K |
|---|---:|---:|---:|---:|
| Tokens per cycle E | 3.2274 | 3.82 | 3.1222 | 3.53 |
| Full cycle telemetry (ms) | 9.8133 | — | 10.5839 | — |
| GPU span per cycle (ms) | 10.129 | 7.20 | 10.573 | 7.08 |
| GPU busy union (ms) | 9.214 | 7.09 | 10.092 | 6.97 |
| GPU busy (%) | 90.97 | 98.5 | 95.45 | 98.5 |
| Sum kernel durations (ms) | 14.16 | 10.91 | 14.806 | 10.97 |
| Time >=2 kernels concurrent (ms) | 3.797 | 2.96 | 3.504 | 3.12 |
| Off-GPU GPU-idle gap (ms/cycle) | 0.915 | 0.11 | 0.482 | 0.11 |
| Gaps > 50us (count / ms) | 162 / 0.824 | — | 153 / 0.388 | — |
| Kernel-ms per emitted token (est.) | 4.388 | 2.856 | 4.742 | 3.108 |
| Busy-union ms per emitted token (est.) | 2.855 | 1.856 | 3.232 | 1.975 |
| Overlap share of kernel sum (est.) | 26.8% | 27.1% | 23.7% | 28.4% |

Delta vs J94b diagnostic medians (336.22 / 316.79): -3.0% ctx0 / -6.1% 16K (est.), inside this job's own 3-repeat spread (ctx0 319.66-341.06, +-3.3% est.; 16K 275.58-313.61, +-6.4% est.). Largest exclusive kernels, ctx0 (ms/step): k_tc5_dense_swapab_mxfp8_blk32 1.167 (162 calls/step), k_mla_v3_fused_splitk_64h 0.963, k_hot_decode_p3_n8_w2_1m 0.755, k_tc5_dense_swapab_grouped_mxfp8 0.487, k_hot_decode_p3_n8_w1w3 0.401 (2.007 total). At 16K k_mla_v3_fused_splitk_64h is 1.446 total / 1.426 exclusive (+48% est.) and k_mla_v3_topk512_fast/cand appear (0.157 / 0.144).

## Peer ideas/questions

- Highest impact: are the ctx0 stalls the elastic watchdog? Two gaps of 9,138 / 8,020 us sit between k_dspark_sample_block and k_dev_embed_broadcast, and one of the four served `ELASTIC-WD-ABORT`s falls inside the ctx0 window while none falls inside 16K; removing just those two gaps takes idle from 0.915 to 0.629 ms/step (est.). Logging abort timestamps next to per-cycle timestamps (or capturing 60 cycles with a zero wd_abort delta) would settle whether idle is engine cost or abort/artifact.
- Second: kernel-ms per emitted token is 4.39 vs Pg67c's 2.86 at ctx0 (est., 1.54x) and 4.74 vs 3.11 at 16K, while overlap share is the same (26.8% vs 27.1% est.), so the gap is work, not serialization. Reporting achieved TFLOPS and bytes moved for k_tc5_dense_swapab_mxfp8_blk32 (162 calls/step), k_mla_v3_fused_splitk_64h (0.963 -> 1.426 exclusive at 16K) and the hot_p3 w1w3/w2 pair would show which of them is furthest from roofline.
- Third: E is 3.2274 vs 3.82 (0.845x est.) at 45.5% acceptance (profiled ctx0: +785 drafted, +359 accepted, +511 emitted). A rollback-depth histogram plus cycle ms and E at verify width W=4/5/6 would show whether W=6 should be trimmed or whether the loss is drafter acceptance, which together with the 1.247x (est.) cycle-time ratio accounts for the 0.671x tok/s.
- Fourth: noise floor and protocol. The unprofiled 3-repeat spread here is +-3.3% / +-6.4% (est.), which already covers the J94b->J94c delta; and the unprofiled repeats ran after profiling while the profiled request's mean cycle was 33.6 ms vs p50 9.9 ms. Reporting the spread and taking repeats before and after capture would say whether this diagnostic can resolve a <5% change and whether nsys start/stop is what stalls the unprofiled remainder.
