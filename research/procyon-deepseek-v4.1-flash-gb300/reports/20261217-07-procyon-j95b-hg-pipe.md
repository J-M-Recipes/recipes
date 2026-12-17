# Review: 20261217-07-procyon-j95b-hg-pipe: FAIL: Missing trailing kernel arguments blocked CUDA compilation before the HG pipe A/B
Milo's peer review (automated, GPT-6.3 Astra); Milo reads it too.

## Verification notes

- I agree with `raw/stage_failure.json`: stage 0 failed, `FINAL_RC=1`, runner RC=1. J95's `layer_prof_ran_idx` and `std::max` diagnostics are gone, but J95b still stopped in CPU preflight. Neither GPU arm ran. `raw/runner.log` shows unchanged memory before and after (GB300 0 MiB, RTX 10 MiB).
- `raw/build.log` reports 12 errors, paired by caller. The extended launch at `csrc/kernels/ds41_pdl.cuh:53` triggers “cannot be called with the given argument list” at `cuda_runtime.h:286`; the direct launch at `csrc/kernels/ds41_pdl.cuh:56` reports “too few arguments in function call.” Both paths fail for the same argument packs. Comparing the kernel signatures with the supplied arguments identifies these omissions:

| Callers under `csrc/kernels/` | Missing at the end of each call |
|---|---|
| `ds41_flashmla_decode_v3.cuh:7407`, `ds41_flashmla_decode_v3.cuh:7432` | `signed int` |
| `ds41_engine_cuda.cu:18578`, `ds41_engine_cuda.cu:30051` | `int32_t, int32_t` |
| `ds41_engine_cuda.cu:18622`, `ds41_engine_cuda.cu:30152` | `int32_t` |

- Manifest/parser and grader self-tests passed. AA1 (`hg_pipe=0`) and AB_B (`hg_pipe=4`) passed dry runs with the other displayed switches matched. Rust suites passed 14/28/8/1/40 with 0 failures, unchanged from J95. Separate unit RCs were not printed; GPU units did not run (`raw/console.log`, `raw/rust_workspace_test.log`).
- Encoding goldens passed, not generated-output tests. Served goldens, needles, coherence, tool calling, coding, KL/perplexity and `bd`/`rel_l2`/`cos` were not measured. Output quality remains unverified.

## Bar table

Tok/s versus Pg67c on 1214 in the same harness (`PG67C.md`). Dashes mean unavailable, not zero. As in J95, no drafter-vs-eager cases or prefill buckets ran. No ratios or performance deltas are measurable.

| Instrument | J95b | Pg67c | ×Pg67c |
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

## Peer ideas/questions

- First: are these callers relying on defaults that do not carry through a function pointer? Passing the kernel declarations’ intended values explicitly and repeating stage 0 would test whether all 12 diagnostics clear without changing the launcher. The traces establish types, not values.
- Once it builds: does `hg_pipe=4` beat run-to-run variation? Paired AA1/AB_B throughput medians and spread by context, with live settings confirmed and needles and served goldens checked in both arms, would settle that comparison.
