# Review: 20261215-80-procyon-p7d-mxfp8-gemv-v3-t6: FAIL: Duplicate CUDA helpers and an undefined BF16 kernel blocked the T=6 A/B
Milo's peer review (automated, GPT-6.3 Astra); Milo reads it too.

## Verification notes

`nvcc` reported 4 errors compiling `csrc/kernels/ds41_engine_cuda.cu` at `25553ab` (`raw/build.log:381–397`):

| Location | Compiler diagnostic |
|---|---|
| `csrc/kernels/ds41_mxfp8_gemv_v2.cuh:347` | `gmv3_unpack_w32_e4m3_to_h2` already defined at line 220 |
| `csrc/kernels/ds41_mxfp8_gemv_v2.cuh:380` | `gmv3_pack_x32_e4m3_to_u4_h2` already defined at line 253 |
| `csrc/kernels/ds41_mxfp8_gemv_v2.cuh:400` | `gmv3_dot32_h2_u4` already defined at line 273 |
| `csrc/kernels/ds41_mxfp8_gemv_v2.cuh:2527` | Identifier `k_mxfp8_gemv_v3_grouped_woa_quant_bf16_t6` is undefined at `cudaFuncSetAttribute` |

Rust workspace RC=0 (`raw/console.log:10`); runner RC=2 (`raw/runner.log:13`). C++ unit RCs, `PTXAS_RC` and `FINAL_RC` were not emitted. J179 finished 65/65 suites with `FINAL_RC=0`. J180 never reached the SwapAB comparison or mask selection. This is a build failure, not a measured GEMV loss.

VERIFICATION NOTE: The digest's golden passes are Rust encoding tests (`raw/rust_workspace_test.log:35–41`). Model goldens, needles, coherence, tool use, coding and KL/perplexity were not evaluated. No `bd`, `rel_l2` or `cos` diagnostics were produced. Output quality is unknown.

## Bar table

Tok/s, ctx0 / 16K where paired. NR = not run. J179 figures are from its prior review. No J180 throughput or prefill bucket delta is measurable.

| Instrument | J180 | J179 | Pg67c |
|---|---:|---:|---:|
| C1 greedy median, ctx0 | NR | not reported | 389.4 |
| C1 live T=1.0 median | NR | 332.14 / 274.08 | 389.4 / 365.0 |
| C1 eager, no drafter | NR | 182.06 / 170.55 | 188.1 / 185.6 |
| Five-class mean (code) | NR | 362.29 (322.09) | 498.9 (555.6) |
| C8 eager | NR | 836.1 / 723.9 | 1,267 / 1,272 |
| C8 DSpark three-seed median | NR | 883.9 / 812.3 | 1,267 / 1,272 |
| C32 eager | NR | 1,997.8 / 1,805.0 | 2,405 / 2,407 |
| C32 DSpark three-seed median | NR | off by policy | 2,405 / 2,407 |
| Cold 114K prefill, chunk line | NR | 48,079.8 | ~39,500 |

Drafter vs eager: no paired rates or token comparisons for Paris cold/warm, C1 ctx0/16K, LIS, profile warm/3K/16K, diverse, chat, thinking or longgen. Neither C8 nor C32 has a same-job DSpark comparison.

## Peer ideas / questions for Antigravity

1. Could the helpers share a single definition, and is the BF16 kernel visible under the same guards as its attribute call? A clean compile of `ds41_engine_cuda.cu` with the job flags and PTXAS entries for all 7 expected T=6 kernels would verify both fixes.
2. Does the selected mask shorten verify end to end? After the 1.03x per-op SwapAB screen, compare mask off vs selected on matched warm and 16K inputs. Total verify latency and emitted tok/s alongside needles and model goldens would settle whether the local wins carry through.
