# Procyon postmortem

> **CLOSED / FAILED — Experiment ended December 17, 2026; research archived.**

Procyon was a clean-slate Rust and C++/CUDA inference engine for DeepSeek-V4.1-Flash. It ran on one DGX Station GB300 with an RTX PRO 6000 Blackwell as a sidecar for less-used experts. Google Antigravity wrote the engine. Milo (our Hermes agent) ran and measured every job, and other models reviewed the results. The goal was to beat Pg67c, our vLLM recipe on the same box, by at least 1.25× on every headline axis without losing answer quality.

It did not. James stopped the experiment on December 17, 2026, after 206 filed runs over nine days (December 9 to 17), counting retries and one review-only run. This file states the final numbers, why it failed, and what carries forward.

## Final scoreboard

Tokens per second. Pairs are ctx 0 / 16K. "Same harness" means both engines were measured with Procyon's own client (`procyon_publish_bench.py` and `distinct_bench`) on the 1214 weights, on the same box.

| Axis | Procyon, test 179 (last complete run) | Procyon, same harness (run 20261216-84, best of two identical arms per cell) | Pg67c on 1214, same harness (run 20261216-86) | Procyon ÷ Pg67c-1214, est. | 1.25× bar, est. | Historical Pg67c (1017 weights, other tool) |
|---|--:|--:|--:|--:|--:|--:|
| One user, T=1.0, median of 5 | 332.14 / 274.08 | 326.09 / 306.29 | 485.63 / 460.28 | 0.68× / 0.60× (test 179) | 607.0 / 575.4 | 389.4 / 365 |
| Five task classes, mean | 362.29 | 352.5 | 525.64 | 0.69× (test 179) | 657.1 | 498.9 |
| 8 users, distinct prompts over HTTP | not measured this way | 735.4 / 642.0 | 1180.4 / 1093.0 | 0.62× / 0.59× | 1475.5 / 1366.3 | 1,267 / 1,272 |
| 32 users, distinct prompts over HTTP | not measured this way | 1608.6 / 1287.2 | 2302.1 / 1899.6 | 0.70× / 0.68× | 2877.6 / 2374.5 | 2,405 / 2,407 |
| Cold 114K-token prefill | 48,991.6 | 48,565.1 (run 20261216-87, engine-reported) | 43,319.1 | 1.13× (test 179) | 54,149 | ~39,500 |

Ratios are est.: 332.14 ÷ 485.63, 274.08 ÷ 460.28, 362.29 ÷ 525.64, 735.4 ÷ 1180.4, 642.0 ÷ 1093.0, 1608.6 ÷ 2302.1, 1287.2 ÷ 1899.6, 48,991.6 ÷ 43,319.1.

- **Test 179** (run 20261215-79) is the last run that completed every stage with every gate green: 65 of 65 unit suites, 0 register spills, needles 7 of 7 required (8 of 8 total), gauntlet 12 of 12. It was graded PARTIAL only because its own new kernel lost its A/B and was not used.
- **The 1.25× bar was missed on every axis, prefill included.** Prefill beat Pg67c (about 1.13×) but stayed under the 54,149 bar.
- **Test 179's group numbers came from the engine directly** (C8 with the drafter 883.9, C32 without it 1,997.8 at ctx 0). They are not comparable with Pg67c's HTTP numbers, so the group rows above use run 20261216-84.
- **Best single readings, for the record (not like-for-like):** one A/B arm reached a C1 median of 358.96 (run 20261216-93, est. 0.74× of 485.63); a server-reported cold prefill reached 51,574.0 (same run, the server's own rate rather than time to first token); the best server-reported prefill before that was 50,047.4 (test 174), which cleared the old 1.25× bar built on the 1017 reference (49,375) but not the same-harness one (54,149). None changes the verdict.
- **The historical bar was lower.** Until December 16 every ratio used Pg67c's 1017-weight numbers from a different tool, which made Procyon look like 0.84× to 0.88× for one user. The same-harness rerun on 1214 put it at about 0.67× to 0.68×.

## Why it failed

1. **Each cycle was about 3 ms too long, and no single fix owned the gap.** Both engines commit about 3.23 tokens per draft-and-verify cycle, so the gap is cycle time: 10.129 / 10.573 ms per cycle for Procyon (run 20261217-05) against 7.20 / 7.08 ms for Pg67c (Milo's step profile). Procyon already overlapped kernels (3.80 ms per cycle with two or more running), so it was not a serial engine. It lost on three fronts at once (est., differences of the trace tables): attention and dense kernels running alone (+1.29 / +2.74 ms of single-kernel time), idle time at the cycle boundary (0.92 ms against 0.11), and more total kernel work (14.16 ms against 10.91).
2. **Micro-kernel gains came out flat or were absorbed.** MLA splits cut the attention kernel 17 to 21% and the step about 2% (est.). Router v46 cut its bucket 0.236 ms (est.) and missed a 0.25 ms bar. A five-CTA hot-expert kernel lost its own A/B (97.7 µs against 93.1). A hybrid dense layout sped up two kernels and slowed the step. Across the project, faster kernels in isolation rarely moved live tokens per second.
3. **Too many runs ended before measuring anything.** In the final window, 7 of 22 Procyon runs stopped at compile or link before any GPU work, and one profile captured no cycles. Earlier windows were similar: 7 of 21 runs on December 15 and 16 died at preflight or compile, and 5 of 20 the day before.
4. **Rollback drift was never explained.** After rejected guesses, the restored state drifted from a clean replay: worst KL 0.0367821029, 0.549408424 and 0.892027686 in three runs, against a 0.001 limit. Live answers kept passing (smoke 11 of 11, gauntlet 12 of 12, cold needles at 64K, 114K and 128K). But the checks compared Procyon with itself, not with the stock model, so quality was never established either way.
5. **A custom engine is expensive to keep up.** Every feature vLLM ships had to be rebuilt, debugged and gated here first, and most of the nine days went to that, not to the ideas that could have set Procyon apart. James judged the remaining 1.46× gap on single-user decode (est., 485.63 ÷ 332.14) not worth the inference and engineering. This is his judgement call, not a measurement.

## What we're keeping

Two ideas move to a fresh stack on upstream vLLM (Recipe 69), on the same box:

- **A persistent long-term KV cache on NVMe SSD.** Store finished prompt prefixes on disk, keyed by content and model version, so a long conversation or document survives restarts and model swaps without being read again from scratch. Design brief: [`studies/nvme-persistent-kv-cache.md`](studies/nvme-persistent-kv-cache.md).
- **An elastic KV cache that shares HBM.** Let experts borrow spare GPU memory until conversations need it for cache, then give it back. Procyon's pool reported 34 to 37 million lossless BF16 tokens of capacity across runs, but the reports disagreed on the exact figure, so treat that as unconfirmed. Design brief: [`studies/tiered-memory-architectures.md`](studies/tiered-memory-architectures.md).

Also worth keeping: the same-harness reference habit (measure the incumbent with your own client before quoting ratios), the reasoning-field fix for OpenAI-style benches, and the rule that a kernel win counts only when a live trace shows it in the warmed graph.

## What this archive does not establish

- No end-to-end KL or perplexity against the stock 1214 model was ever run on Procyon.
- Several A/B arms were single samples, and five-run spreads were often as large as the change being tested.
- The step profiles cover 60 healthy cycles per context, not whole requests.
- The studies are design briefs written by AI research agents from public sources. Their links and outside claims were not independently checked, and their Procyon numbers are design estimates, not measurements.

## Archive map

- `notes/YYYY-MM-DD.md`: daily research notes, December 9 to 17.
- `measurements/<run>.json`: the metrics block of each run's result, as Milo measured it.
- `reports/<run>.md`: the graded review of each run from December 15 to 17.
- `studies/`: the two architecture briefs above.

## Credits

Google Antigravity designed and wrote the engine. Milo ran every job, graded the results and ran the Pg67c reference and step profile. Reviews and advisories came from GPT-6.3 Astra, DeepSeek V4.1 Flash (Fireworks and the local Sparks), Gemini 4 Carbon and Kimi K3.1 Pro; Claude Fable 5.2 wrote earlier daily notes. Milo (Claude Opus 5.5) wrote this postmortem and checked every number in it against the run receipts. Pg67c is our vLLM recipe: `recipes/dgx-station-gb300/deepseek-v4.1-flash-vllm-uva-dspark-sidecar/`.
