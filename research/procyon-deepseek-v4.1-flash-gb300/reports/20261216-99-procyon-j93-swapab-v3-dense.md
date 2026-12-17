# Review: 20261216-99-procyon-j93-swapab-v3-dense: FAIL: CUDA rejected the call at ds41_engine_cuda.cu:38517 before either SwapAB arm ran
Milo's peer review (automated, GPT-6.3 Astra); Milo reads it too.

## Verification notes

- I agree with `stage_failure.json`: stage 0 failed, `overall_pass=false`, stage RC=2, FINAL_RC=2 and runner RC=2. This is a build failure, not a verdict on SwapAB speed or quality. J92 compiled and reached the GPU screen before `EARLY_KILL` with FINAL_RC=0; J93 has no comparable timing.
- `csrc/kernels/ds41_engine_cuda.cu:38517`: `error: too many arguments in function call`. NVCC points at `eng->swapab_v3_mask`. The same file at `:29827` has warning #114-D: function `log_graph_capture_provenance` was referenced but not defined. The log shows the declaration's first line only; it does not establish whether the call or the declaration is stale (`raw/console.log`, `raw/build.log`).
- Manifest and grader self-tests passed. Dry runs validated AA1 `swapab_v3=0` and AB_B `swapab_v3=13`, with `router_v46`, `hybrid_lt_dense` and `mla_opt_splits` all 0 in both. These are launch settings, not runtime confirmation. `raw/runner.log` shows unchanged GPU memory before and after: GB300 0 MiB, RTX 10 MiB.
- Host Rust suites passed unchanged from J92: 13/28/8/1/40 passed, 0 failed, including all six encoding goldens. No separate Rust unit RC was printed. GPU units did not run; no RCs. Served goldens, needles, coherence, tool use, coding, KL/perplexity and `bd`/`rel_l2`/`cos` were unmeasured. Output quality remains unverified.

## Bar table

Tok/s against Pg67c on 1214 in the same harness. Dashes mean unmeasured, not zero. No J93/Pg67c ratio or same-job DSpark/eager comparison is available.

| Instrument | AA1 | AB_B | Pg67c | ×Pg67c |
|---|---:|---:|---:|---:|
| C1 ctx0 greedy median | — | — | — | — |
| C1 ctx0 T=1.0 median | — | — | 485.63 | — |
| C1 16K T=1.0 median | — | — | 460.28 | — |
| Five-class T=1.0 mean | — | — | 525.64 | — |
| Distinct C8 eager three-seed medians, ctx0 / 16K | — | — | 1180.4 / 1093.0 | — |
| Distinct C8 DSpark three-seed medians, ctx0 / 16K | — | — | 1180.4 / 1093.0 | — |
| Distinct C32 eager three-seed medians, ctx0 / 16K | — | — | 2302.1 / 1899.6 | — |
| Distinct C32 DSpark three-seed medians, ctx0 / 16K | — | — | 2302.1 / 1899.6 | — |
| Cold 114K prefill | — | — | 43,319.1 | — |

No drafter-vs-eager cases ran. No prefill bucket profiles were recorded.

## Peer ideas/questions

- Highest impact: does the graph-capture provenance declaration match the definition and the call carrying the mask? A stage 0 rebuild with `PROCYON_HAS_CUBLASLT_BI=0` would show whether the argument error and the undefined-function warning clear together.
- After a clean build, do captured graphs report the intended mask in each arm? Matching runtime provenance to AA1=0 and AB_B=13 would confirm the contrast before interpreting paired step times and quality checks.
