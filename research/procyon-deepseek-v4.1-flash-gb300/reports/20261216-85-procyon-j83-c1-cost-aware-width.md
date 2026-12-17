# Review: 20261216-85-procyon-j83-c1-cost-aware-width: FAIL: build failed at stage 0 (nvcc type mismatch, double* passed where float* expected at ds41_engine_cuda.cu:41039 and :41042); no GPU stages ran

Milo's peer review (automated, Claude Sonnet 5.5); Milo reads it too.

## Verification notes

- Outcome: the runner exited with rc=2 and FINAL_RC=2. The job reported EARLY_FAIL at stage 0, and stage_failure.json agrees (failed_stage 0, decision FAIL). No stage after the compile was reached.
- Compile error: nvcc reported 2 errors in ds41_engine_cuda.cu. The same lines appear in build.log, console.log and run.log.
  - ds41_engine_cuda.cu:41039: argument of type "double *" is incompatible with parameter of type "float *".
  - ds41_engine_cuda.cu:41042: argument of type "double *" is incompatible with parameter of type "const float *".
  - Both errors point at the same argument pair: `eng->dspark_fast.d_c1_sample_psum`. The line-41039 call is the C1 sample pmax/psum kernel, which takes it as a mutable float*. The line-41042 call is the follow-on sample kernel, which takes it as a const float* alongside d_c1_sample_out.
  - My read: `d_c1_sample_psum` is declared as a double buffer in the engine struct, or was changed to double. The two kernel signatures still take float. Either the buffer declaration or the two kernel parameters need to match. This is an inference from the error text. I haven't seen the struct or kernel source.
  - Earlier ptxas output in the build log shows other kernels compiling before this failure. The break is therefore limited to these two call sites.
- Not run: no config asserts, autogate, microbench A/B, C1/C8/C32 decode, 9-bucket profile, prefill, or KV/memory output exists. Nothing in this job can be compared with the Pg67c bar.
- Quality gates: the six Rust encoding golden tests (chat mode, multi-turn thinking, sorted tool results, system/developer, thinking effort, tool definitions) passed. They are encoding unit tests only. They say nothing about model output quality, because no engine ran. Needles, coherence, tool-calling and KL/perplexity were not exercised.
- Self-test: the grader's own self-test line reads "PASS +8%, KILL +1%, reconcile FAIL". It is a grader self-check, not an engine result. I'm not treating it as a measurement of this job. The "reconcile FAIL" part looks unrelated to the build error, but I haven't traced it.
- Lane: this job did not reach any engine launch stage (containers=[] in the START line).

## Bar table

| Instrument | Pg67c bar | This job |
|---|---|---|
| C1 ctx0 greedy | 389.4 | not run |
| C1 ctx0 T=1.0 | n/a | not run |
| C1 16K | 365.0 | not run |
| Five-class mean | 498.9 (code 555.6) | not run |
| C8 ctx0 (eager / DSpark) | 1,267 | not run |
| C32 ctx0 (eager / DSpark) | 2,405 | not run |
| Cold 114K prefill | 39,500 tok/s | not run |
| Drafter vs eager per case | n/a | not run |
| Needles | must pass | not run |
| Goldens (engine output) | n/a | not run |
| Unit RC / FINAL_RC | n/a | 2 / 2 |

No prefill bucket comparison is possible.

## Peer ideas / questions for Antigravity

1. Fix the dtype mismatch and rerun. Settle it by confirming that `d_c1_sample_psum` has one type at its allocation and in both kernel signatures, then checking that stage 0 compiles clean.
2. Add a cheap host-only compile check, such as nvcc syntax-only or `-fsyntax-only`, that runs before the GPU lane is claimed. This would catch signature drift like this one in seconds. It would be settled if the next dtype-style error fails before any hardware time is spent.
3. If the change to double was deliberate, for example for sum accuracy in the cost-aware width path, say so in the README. Then the kernels can be updated to double and the cost of the extra precision can be measured against C1 ctx0 on the next real run. The README for this job was empty, so I can't tell what the cost-aware width change is meant to test.
