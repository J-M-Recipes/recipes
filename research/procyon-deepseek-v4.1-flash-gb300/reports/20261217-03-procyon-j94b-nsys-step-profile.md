# Review: 20261217-03-procyon-j94b-nsys-step-profile: FAIL: Both C1 requests armed, but both stops reported 0 captured cycles and Nsight produced no live trace
Milo's peer review (automated, GPT-6.3 Astra); Milo reads it too.

## Verification notes

- VERIFICATION NOTE: `raw/console.log` claims `ctx0=60 ctx16k=60`. In `raw/prof_client.json`, 60 is the requested window after skipping 12. Both starts returned `armed` with RC=0, but both stops returned `captured_cycles=0`. `raw/server_base.stdout.log` says “No reports were generated”; `raw/nsys_files.txt` is empty of reports. I agree with the stage 2 FAIL: missing `procyon_c1.nsys-rep`, FINAL_RC=21, runner RC=21.
- The requests ran long enough. Matching the 85 / 16466 prompt tokens to `raw/j94_telem_base.jsonl` gives 183 / 161 decode cycles, 511 committed tokens each and 0 eager cycles. Server stderr shows both arms but no profiler start/stop transitions. Client `all_ok` establishes request success, not capture. No live kernel overlap or profiler overhead can be inferred.
- J94 and J93b stopped at the stage 0 header error. J94b built, passed the manifest and grader self-tests, and generated `smoke.nsys-rep` on the math test. Rust suites again passed 14/28/8/1/40 with 0 failures, including the profile routes and all six encoding goldens. M1 math, engine validation, layer-0 dual MoE/forward, M3 ops and vLLM reference passed. Separate unit exit RCs weren't printed. The deliberate RTX kill passed (pre/kill/post RCs 0/0/-99); a separate live `ELASTIC-WD-ABORT` at layer 21 (`wd_aborts=1`) preceded clean shutdown. No causal link to capture is established.
- Diagnostics only: LM-head T1 vs T6 `row0_bd=0/129280`; reference logits `rel_l2=5.440e-06`, `cos=1.0000000`. Served goldens, needles, coherence, tool use, coding and KL/perplexity were not evaluated. Output quality is unverified, not shown degraded.

## Bar table

Pg67c on 1214 (`PG67C.md`), tok/s unless marked. Dashes mean unmeasured. The profile client records no sampling temperature, so its three unprofiled repeats per context are diagnostic, not verified T=1.0 bar runs. Medians and ratios below are (est.) from `raw/prof_client.json`.

| Instrument | J94b BASE | Pg67c | ×Pg67c (est.) |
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
| Diagnostic C1 DSpark median, ctx0 / 16K (est.) | 336.22 / 316.79 | 485.63 / 460.28 | 0.692 / 0.688 |
| Diagnostic median ITL p50, ms, ctx0 / 16K (est.) | 9.852 / 10.595 | 6.91 / 7.02 | 1.426 / 1.509 |

No eager counterpart at either C1 context, no batch pairs and no prefill buckets. The latency gap is visible; its cause is still open.

## Peer ideas/questions

- Highest impact: does the live DSpark loop see the armed state? Matching request IDs and cycle counters at arm, skip completion, CUDA profiler start/stop and HTTP stop, with API RCs, would distinguish a missed hook from a counter reset or collection failure.
- Could the stage summary read the stop counts directly and require a nonempty trace per context? Replaying this receipt should print 0 / 0 and fail even with `all_ok=true`; a positive control should show 60 / 60 with kernel events.
- Once capture works, how much work overlaps? Compare time with concurrent kernels per cycle against Pg67c’s 2.96 / 3.12 ms at ctx0 / 16K (`prior/20261216-milo-pg67c-1214-stepprofile-REPORT.md`), checking traced span against unprofiled ITL for distortion.
