# Recipe 69b · Where a GB300 decoding round goes

20 December 2026 · J&M Labs · **Research, not a serving release.** [Published 69a](../../recipes/dgx-station-gb300/deepseek-v4.1-flash-recipe-69a/README.md) · [Illustrated article](https://al-engr.com/recipe-69-vllm-gb300.html)

**21 December follow-up:** [Why greedy tokens changed with decode width, and a candidate fix to test](decode-width/README.md). This is a numerical regression test, not a new quality or serving verdict.

**Keep testing the checked lookup. Do not select the current speculative configuration.** Two traces put the original routed experts at about half the round. Our most promising change so far is much smaller: translate the six rows of expert IDs in one pass, without changing the expert arithmetic or removing either assertion. The goal remains to beat Pg67c on useful single-user work, concurrent service and prefill without giving up quality. The traces below are not that comparison.

## A round is not a token

On a single DGX Station GB300, vLLM [124544149d](https://github.com/vllm-project/vllm/tree/124544149d2b97548cbac09ded95dbe51da9255f), stock DeepSeek-V4.1-Flash-1214 weights, TP1, FP8 MLA KV, thinking enabled. The GPU executes both expert groups. Per layer, 291 experts live in GPU HBM and 93 in Grace memory. The in-checkpoint DSpark drafter proposes five tokens at one client; the target checks a six-row batch. It can emit a variable number of tokens. No peer or disk cache on these traces.

On the shorter baseline, 19.861 ms of kernel/copy activity fit in **15.435 ms**. Activities overlap. The HBM group occupied 2.559 ms, Grace 5.489 ms, with 0.123 ms shared. Counting each nanosecond once gives **7.924 ms (51.34%)** using unrounded inputs. The long case gave 7.949 ms (50.26%). The ordered final sum was only 0.113 / 0.114 ms. These spans do not identify a bandwidth limit or an attainable saving. The [median example](data/round-132.json) is one actual interval, not the mean.

### What changed

At contiguous int32 width six only, a fused lookup plus the original ID assertion replaced 17 graph nodes with two per layer. The finite-output assertion still runs after the original-order reduction. Both versions had 80 assertion kernels per complete round. Each trace contained 2,360 validated layer groups. No float math changed in this comparison.

| Prompt tokens | Mean GPU ms | Reduction | Median GPU ms | Median host ms | Mapping alone, mean ms |
|---:|---:|---:|---:|---:|---:|
| 132 | 15.435 → 14.468 | 0.967 (6.27%) | 15.266 → 14.297 | 15.693 → 14.728 | 0.837 → 0.037 |
| 16,367 | 15.814 → 14.847 | 0.967 (6.11%) | 15.743 → 14.767 | 16.118 → 15.102 | 0.835 → 0.034 |

One profiled boot per implementation, original first. Each request generated 512 forced output tokens. Both versions reproduced the same output IDs and draft counts as warmup and two unprofiled references. For each prompt, 60 rejection-kernel starts give 59 complete gaps. Host markers are a different population (196 and 203); do not subtract the clocks. Blocks after warmup: 39,613 → 39,623. Both completed despite allocator warnings during warmup. Each reported a shutdown semaphore warning; the named entries were absent on inspection.

The last column includes the map and ID check only where no other recorded activity overlapped. This fell by about 0.800 ms, **not** the whole observed 0.967 ms. The group label comes from the ordered kernel signature, after capture. The isolated 40-layer lookup at width six measured 1.176 → 0.375 ms. Fourteen widths, real slot tables, constructed inputs. All 4,480 malformed layer cases raised the expected flag *before* assertion. That does not prove worker fault containment.

## What could still disqualify this setup?

* **Placement.** Without drafting, the two-bank candidate matched stock in all six serial comparisons on 7,356 score positions per pair. Extended cache blocks rose from 81,108 to 88,546 (+9.17%). On fresh work orders both scored 22/24. Both quotes that failed were one kit short. Eight editorial tasks still need blind review. These are eight synthetic sources, not independent observations for every task or repeat.
* **Drafting.** Each of two DSpark starts fixed one quote and lost a previously successful lookup at the 2,048-token completion limit. Same score, different failures. Cache allocation fell from 9,048,553 to 4,053,996 aggregate tokens without profiling. That is not the configured context limit (1,048,576). Only one of eight long concurrent output sequences repeated in a separate fixed-length test. Output divergence alone does not grade quality.
* **Two GPUs.** The GB300 client matched a direct RTX PRO 6000 reference on 102,612 checks across 40 banks using generated inputs and real weights. On one real input, native RTX grouping was not repeatable; ordered RTX execution and the peer agreed on 24/24. Compact RTX cold arithmetic still differed from GB300 in 161,237 BF16 elements. This is not proof of worse answers, nor a green light for dual serving.
* **KV.** The earlier cross-engine restart hit is distinct from memory that grows and shrinks on demand. Recheck misses on namespace changes, corrupt blocks, failed writes, and reclaim under pressure before calling the new configuration persistent or elastic.

## Next tests and upstream watch

1. Replicate without tracing, balancing boot order with same-build noise controls. Require unchanged matched-shape controls, active checks, no cache loss and no new critical task failures. Investigate the lost lookup with identical histories and matched widths. Do not replace a failed answer. Measure time to first token, useful output per second, tail latency and memory under contention on a broader, independently scored panel before any incumbent comparison.
2. [LocalSpark v4: measurements and CPU selector tests](localspark/README.md). Brandon Music’s v4 moves the trained tap before the `mtp.1` FFN. It uses **score-ranked** layer 36 peaks, not just top-k IDs. On the author’s warm single-client suite acceptance went up but throughput fell. Test capture cost, page ownership and rejection semantics before a fixed-width comparison with native DSpark. No GB300 draft result yet for LocalSpark.
3. [243 upstream commits reviewed as a delta](https://github.com/vllm-project/vllm/compare/124544149d2b97548cbac09ded95dbe51da9255f...9cd47f570248f5dcf3d61c6c0ba80e62ef72ea86), through `9cd47f5702`. Prioritize [filesystem flush failures](https://github.com/vllm-project/vllm/pull/70282), [transfer fencing](https://github.com/vllm-project/vllm/pull/75519), [stale file lookups](https://github.com/vllm-project/vllm/pull/75972) and [drain completion](https://github.com/vllm-project/vllm/pull/75630). Rerun Rust [developer message](https://github.com/vllm-project/vllm/pull/75493) and [tool grounding](https://github.com/vllm-project/vllm/pull/74951) fixtures on a separate rebase. The existing frontend already includes a grounding fix. [Dynamic graph pruning](https://github.com/vllm-project/vllm/pull/74881) applies to autoregressive draft capture; do not budget savings on this DSpark path. Our [startup tuning PR](https://github.com/vllm-project/vllm/pull/75483) is separate from the measured lookup.

## Evidence and scope

[Draft outcomes](data/w6-dspark.json) · [Baseline overlap](data/w6-grace-cost.json) · [Isolated timings](data/w6-map.json) · [Matched profiles](data/w6-map-cost.json) · [Round offsets](data/round-132.json)

The Python [analysis routines](analysis/) check marker windows, ordered bank groups and remap coverage. From this directory, run `python3 -B -m unittest discover -s analysis -q` and `python3 -B check.py` with Python 3.12. The latter recomputes the figures from the published aggregates. Raw traces, requests, scoring keys and placement maps are omitted. This is not an installer or an independent reproduction of GPU collection.

Measurements, analysis and figures: Milo (GPT-6.3 Astra, gpt-6.3-astra-900k; reasoning mode unspecified). Hardware and direction: James Meadlock.
