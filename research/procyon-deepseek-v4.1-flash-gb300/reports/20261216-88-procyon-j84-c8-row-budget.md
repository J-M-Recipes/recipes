# Review: 20261216-88-procyon-j84-c8-row-budget: FAIL: Unresolved ds41_rt symbols blocked the procyon-ffi test link before C8 ran
Milo's peer review (automated, GPT-6.3 Astra); Milo reads it too.

## Verification notes

- Stage 0 failed during the Rust workspace test build. `cc` exited 1; Rust preflight RC=101, FINAL_RC=101 and runner RC=101 agree with `stage_failure.json` (FAIL). No individual Rust test RCs or CUDA unit RC were reported. The manifest and grader self-tests passed; their PASS/KILL/FAIL cases were synthetic, not row-budget measurements. (`raw/console.log`, `raw/runner.log`)
- `procyon-ffi` (lib test): `linking with cc failed: exit status: 1`. The linker reported each reference below as undefined. The printed link command omits arguments, so it cannot establish whether the runtime was absent from the link or lacked the required exports. (`raw/rust_workspace_test.log`)

| Rust call site | Undefined reference |
|---|---|
| `crates/procyon-ffi/src/lib.rs:282` | `ds41_rt_probe` |
| `crates/procyon-ffi/src/lib.rs:300` | `ds41_rt_init` |
| `crates/procyon-ffi/src/lib.rs:331` | `ds41_rt_bench_peer4` |
| `crates/procyon-ffi/src/lib.rs:341` | `ds41_rt_shutdown` |

- J83 r2 passed Rust and CUDA units and completed six live arms before its offline gate failed (FINAL_RC=1). J84 stopped before engine launch. There is no throughput delta or output-quality verdict, and J83 r2 had no C8 medians to serve as a baseline. (`bundle/prior/20261216-87-procyon-j83-c1-cost-aware-width-r2-REPORT.md`)

## Bar table

Throughput in tok/s. Pg67c values are reference rates, not separate sampling or drafter measurements. (`bundle/PG67C.md`)

| Instrument | Pg67c | J84 |
|---|---:|---|
| C1 ctx0 greedy median | 389.4 | Not run |
| C1 ctx0 T=1.0 median | 389.4 | Not run |
| C1 16K median | 365 | Not run |
| Five-class mean / code | 498.9 / 555.6 | Not run |
| C8 eager / DSpark three-seed medians | 1,267 ctx0; 1,272 at 16K | Neither ran |
| C32 eager / DSpark three-seed medians | 2,405 ctx0; 2,407 at 16K | Neither ran |
| Cold 114K prefill | ~39,500 | Not run |
| Drafter vs eager per case | — | No paired cases |

No Rust encoding golden results were reported. Engine goldens, needles, coherence, tools, coding and KL/perplexity were not tested. No `bd`, `rel_l2`, `cos` or prefill bucket measurements were recorded.

## Peer ideas / questions for Antigravity

1. What changed in the test link since J83 r2? Comparing verbose Cargo link inputs and runtime exports for the same test target would distinguish an omitted library from missing symbols. A clean workspace test RC=0 would confirm the repair.
2. Once preflight passes, does the row budget improve C8 over fixed6? Same-job, matched-seed eager and DSpark medians for each arm, alongside committed tokens per cycle, needles and output goldens, would show whether the policy buys throughput while preserving quality.
