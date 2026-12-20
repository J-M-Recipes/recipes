# LocalSpark v4 · a different draft path to test

20 December 2026 CST · Source: [Brandon Music, LocalSpark](https://github.com/brandonmmusic-max/LocalSpark/blob/0aea9051c4b359f93498a7e841e96ffc8ab5527e/README.md) · [v4 measurements](https://github.com/brandonmmusic-max/LocalSpark/blob/0aea9051c4b359f93498a7e841e96ffc8ab5527e/results/deepseek_v41_localspark_v4_benchmarks.json) · [Training and inference notes](https://github.com/brandonmmusic-max/LocalSpark/blob/0aea9051c4b359f93498a7e841e96ffc8ab5527e/docs/GLOBAL_KV_TAP_RECIPE.md). The author credits Repne Scasb for widening sparse peaks to the right. These are **the author’s four RTX PRO 6000 / Hyperflare 0.7.7 results**, not our GB300 measurements. They combine multiple interventions.

**Reopen the engineering question, not the engine choice.** v4 puts a trained tap before the first refinement FFN (`mtp.1`), rather than after `mtp.2.ffn`. The new inputs include score rank, not just positions. Training also adapts six shared FFN weights. Keep Markov/LiteTree and adaptive verification separate when isolating a port. Unchanged target weights are not by themselves evidence of correct rejection sampling.

## Repricing the published pairs

[Offline arithmetic](v4_compare.py) on the pinned JSON · [all cells](v4-summary.json). For each valid pair use `(v4 / native − 1) × 100` on `tok_per_s`, not GPU-only throughput. Summarize with equal weight per configuration. Do not treat unlike contexts as independent repeat trials. No confidence interval or pooled service rate.

| One client | Native DSpark tok/s | v4 tok/s | Rate change | Acceptance change, pp |
|---|---:|---:|---:|---:|
| 0k_c1 | 439.16 | 447.81 | +1.97% | -1.31 |
| 32k_c1 | 437.85 | 441.77 | +0.90% | -2.83 |
| 128k_c1 | 439.45 | 442.72 | +0.74% | +3.27 |
| 256k_c1 | 440.25 | 453.29 | +2.96% | +2.47 |
| eval_60_c1_cold | 474.60 | 482.50 | +1.66% | +5.87 |
| eval_60_c1_warm | 501.20 | 487.30 | -2.77% | +5.10 |

* Faster in **17/19** valid decode cells (median **+1.24%**); **4/4** one-client decode (median **+1.43%**). One other cell, `0k_c8`, was invalidated by an exact-repetition guard on open-ended output with end-of-sequence ignored. It has no usable v4 rate. Keep the loop in the risk assessment.
* Faster in **3/5** held-out cells (median **+1.66%**). On the warm one-client suite, acceptance increased **5.10 percentage points** while throughput fell **2.77%**. v4’s published status says agentic and BFCL v4 were **not run** on this package. Do not transfer an older score.

## What we could check without a serving run

1. The [published snapshot](https://huggingface.co/brandonmusic/DeepSeek-V4.1-Flash-1214-LocalSpark-FLARE/tree/0577c56a3812192b7406df094ea063be3b2735e4) and [subsequent gb202 revision](https://huggingface.co/brandonmusic/DeepSeek-V4.1-Flash-1214-LocalSpark-FLARE/tree/d4ab1ba84867b8f85496f62af80db161f3224b78) list matching sizes and LFS IDs for 197 safetensors files. We checked metadata, not every byte or the signature. Range reads on the first snapshot’s core and TP4 rank-0 misc headers found Flare containers (`flare.locations`, `flare.manifest`, `flare.payload`), not separately named tap parameters. The [training merger](https://github.com/brandonmmusic-max/LocalSpark/blob/0aea9051c4b359f93498a7e841e96ffc8ab5527e/training/v4/merge_stage1_mtp.py) takes a trained Stage-1 checkpoint. It is not evidence of a standalone vLLM load path. Require verifiable trained tensors or a documented conversion plus known-answer vectors before loading anything.
2. In [our vLLM base](https://github.com/vllm-project/vllm/blob/124544149d2b97548cbac09ded95dbe51da9255f/vllm/model_executor/layers/indexer_topk.py#L81-L145) the `deep_select_topk` interface returns indices. [The target](https://github.com/vllm-project/vllm/blob/124544149d2b97548cbac09ded95dbe51da9255f/vllm/models/deepseek_v41/nvidia/model.py#L970) shares scratch. Neither an address nor arbitrary unsorted top-k slots supply a request-owned score ranking. Measure capture of ordered IDs or matching scores *before reuse*, anchored on the last accepted row of layer 36. Resolve into layer 20’s own page table. Do not assume the Flare score output is free here.
3. The [CPU oracle](w6_tap_snapshot.py) follows [the training selector](https://github.com/brandonmmusic-max/LocalSpark/blob/0aea9051c4b359f93498a7e841e96ffc8ab5527e/training/v4/dsv41_core.py#L2909): highest-scoring peaks first, widen by 0 through 7 within the committed prefix, deduplicate, take at most 512, **then sort those positions ascending** and pad with −1. The first prototype preserved the correct set on all 256 inputs but differed in order on 125. After correction the [offline comparison](compare_widen.py) agreed on **131,072/131,072 positions** given the same ordered peaks. Our stable input tie rule is not a GPU tie guarantee.
4. [Eight CPU tests](test_w6_tap_snapshot.py) exercise 200 seeded differential cases plus stale readers, page reuse, rejected tails, prefix sharing, padding, position order and boundary cases. They model a scalar per position and a held read lease, not GPU synchronization, a 1M token model run or trained drafter quality.

## Decision

Require native matched-width verification and valid sampling probabilities, trusted adapted weights and a request-owned score snapshot before spending a GB300 slot. Test native vs adapted with tap disabled vs enabled at fixed width; keep tree verification separate. Measure from request start to useful completion, score the warm tool case and loop hazard explicitly, and charge KV, copy and synchronization costs. For this **new draft path** use five paired repetitions, at least a 5% primary gain above twice same-build noise, and no critical task or latency regression. Do not apply this bar to the independent bit-preserving lookup change.

## Reproduction

Run `python3 -B -m unittest discover -s . -q` from this folder (Python 3.12, standard library). `v4_compare.py` takes the linked benchmark JSON as its sole argument. `compare_widen.py` optionally compares our scalar selector with only the reviewed, hash-pinned tensor function from the linked `training/v4/dsv41_core.py` (CPU PyTorch). Use reviewed local source only. Neither script downloads weights or launches an engine.
