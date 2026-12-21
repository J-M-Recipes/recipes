# Same prompt, different greedy tokens: DeepSeek V4.1 and vLLM decode width

[Read the illustrated investigation: Did the scores match, or just the words?](https://al-engr.com/recipe-69-vllm-gb300.html#check) · [Recipe 69b](../README.md)

**Candidate fix for testing, not a serving release.** On one GB300, our DeepSeek-V4.1-Flash-1214 runs at temperature zero were repeatable, yet the answers could change when the target verified five guesses together. Evaluating a few projections one row at a time restored the reference token choices in a four-prompt test. It also took longer. We changed neither the weights nor the acceptance rule.

**What changed since the article:** the three index layers in the article were enough for those short tests. A fresh 2,802-token prompt broke that version. This directory covers the follow-up through the G88 timing repeat. It includes a [CPU replay](replay.py), [measurement summary](evidence.json) and [opt-in reference implementation](width_ops.py). The GPU measurements are from our lab builds, **not** a GPU test of this cleaned-up export.

## Where the answers parted company

W1 scores the next token without drafting. With DSpark, the target can process the last confirmed token plus five proposals in a single pass (W6). The same input row can then land in a different matrix kernel. A tiny score change can alter which earlier passages get attention or which token wins. Repeating the same width need not reveal that difference.

* **Router.** The pinned [low-latency BF16 dispatcher](https://github.com/vllm-project/vllm/blob/124544149d2b97548cbac09ded95dbe51da9255f/vllm/model_executor/kernels/linear/cute_dsl/ll_bf16.py#L115-L133) has a default boundary after four rows. In a separate six-row suffix test, evaluating the router one row at a time removed all three short token splits. The vocabulary scores still differed on all 92 decode rows. A text comparison would have missed that.
* **Sparse attention.** On a 2,762-token prompt we isolated a change at position 2772, layer 8. This test used a two-row suffix verifier (W2), not DSpark. The query, visible compressed records, sliding window and index keys/scales matched W1. One raw BF16 [index weight](https://github.com/vllm-project/vllm/blob/124544149d2b97548cbac09ded95dbe51da9255f/vllm/models/deepseek_v41/attention.py#L1092-L1097), head 3, was −0.59765625 instead of −0.59375. Of 1,386 candidate scores, 531 differed. Three records left the selected 512 and three entered; 264 slots differed in order. Keeping W2 but feeding the results of two one-row calls to that same projection restored all scores and the ordered selection. The output IDs already agreed in this short test.
* **Final scoring.** The candidate also computes vocabulary logits one gathered row at a time, before the normal sampler. Restoring the same token is a weaker test than restoring its scores.

These observations support width sensitivity on this configuration. They do **not** establish a particular faulty kernel, a broken top-k implementation, future-token leakage, or a violation of a default vLLM reproducibility guarantee. W1 is our operational reference, not a claim of higher mathematical accuracy.

## Replay one measured boundary without a GPU

Run here with Python 3.12, no packages required:

```sh
python3 replay.py
python3 -m unittest -v test_replay
```

[scores.csv](scores.csv) groups candidates by their paired BF16 scores and membership bits (`1` means selected), with a multiplicity. Columns are W1 (G38), native W2 (G39) and W2 with just the layer-8 weight projection changed (G40). No positions within the ranked list, prompts, generated tokens or weights are needed. The replay checks size, finite values, selection validity and restoration. It cannot reconstruct rank order or rerun inference.

| Boundary | Score at rank 512 | Strictly higher | Selected at cutoff / tied |
|---|---:|---:|---:|
| W1 | −1.3671875 | 509 | 3 / 5 |
| W2 | −1.375 | 510 | 2 / 14 |

Each selection is valid for **its own** scores; neither observed set is valid under the other scores (`cross_valid` is false twice). Ties alone on one fixed score vector do not explain the observed exchange. The corrected W2 scores and membership match W1. The ordered result is a separate lab observation.

## DSpark: the counterexample and the retest

Four prompts, 121 returned tokens each, fresh cache salts, zero prefix hits, forward and reverse. The second order is a repeat, not four more independent prompts. The 2,762-token case is a familiar control. Positions below are zero-based.

* **Three index sources (2, 8, 20), G82.** On the 2,802-token case the hidden-state and logit fingerprints and top-five logprob map first differed at output 35. The first token split was at 54 in both orders. W1 had an exact tie; W6 favored the other token by 0.125. This was not just a different tie rule.
* **Eight sources (2, 8, 14, 20, 24, 28, 32, 36).** G83 produced no rows: our hook incorrectly assumed all eight index sources owned keys. Only the first four do. G84 matched the delivered decisions but failed its predeclared end-of-run draft audit. We do not count it as a pass. In a separately specified replay without synchronous tensor readback (G85), **968/968 returned IDs and top-five logprob maps** matched W1 (G81). That test did not measure hidden-state equality. It delivered 646 accepted drafts in 324 verification passes. This was a regression test on the same prompts, not a new holdout.

### Cost of the reference approach

One streaming client. Both native controls and the candidate used the same separated auxiliary readout and expert placement. “Native” here means the three projection paths, **not** an unmodified vLLM installation.

| Run | First differing ID index vs W1, by prompt length 2804 / 2762 / 2805 / 2802 | FULL passes | Client ms per ID after the first |
|---|---|---:|---:|
| G86 native | 4 / 14 / 17 / 20 | 326 | 5.274 |
| G87 one-row projections | none in either order | 324 | 5.713 |
| G88 native repeat | 4 / 14 / 17 / 20 | 326 | 5.299 |

The timed runs recorded IDs, not logits or top-five maps. The candidate took longer on all eight streams. Since histories and pass counts differed, this is **not** an isolated kernel cost. In `evidence.json`, `prompt` is input length, `first_id` is the first differing output index (null if none), and times are client measurements. Hashes identify private measurement records, not public downloads.

This does not qualify long-form answers, tool use, multi-request batching or other hardware. The article’s 84,446-token lookup was a different, earlier experiment. It did not test this full fix.

## Inspect and test the candidate

The [renderer](render.py) checks five source files against [vLLM 124544149d2b97548cbac09ded95dbe51da9255f](https://github.com/vllm-project/vllm/tree/124544149d2b97548cbac09ded95dbe51da9255f) and writes three files to a **new directory**. It does not change the checkout, install anything or launch a server. Use a pristine checkout, not a live installation.

```sh
# From this directory. Set VLLM_SRC to the root of the pinned vLLM checkout.
export VLLM_SRC=/path/to/vllm
work=$(mktemp -d)
python3 render.py "$VLLM_SRC" "$work/overlay"
python3 -m unittest -v test_render
# The wrapper tests also need PyTorch (CPU is sufficient).
python3 -m unittest -v test_width
```

Review the generated files against that checkout. To test, layer the three files at their matching paths in a **disposable** copy used by the V2 runner. Rebuild or reimport from that copy in a fresh process. Do not overwrite an existing local runner patch: merge the two hook sites manually if it already changes `model_runner.py`. Discard the copy and restart from the clean tree to roll back.

1. `mhc.py` lets the target choose the Mega path independently of the auxiliary readout, then computes the requested auxiliary mean separately. This is the common change for both timing arms.
2. `model_runner.py` installs the target-only hooks before the drafter loads and routes the gathered sample rows through `jm_width.py` (the exported `width_ops.py`). This replaces six-row calls at 40 gates and eight index-weight projections with one-row calls and does the same for vocabulary scores. Other gate/index widths fall through. This is shape-based: a six-row prefill can trigger it too.
3. The export copies each projected row immediately, including gates and index weights where the measured build concatenated results. It omits the lab placement code and instrumentation. CPU tests check dispatch, layout, reuse and source guards, **not** CUDA graph behavior. Rerun on hardware before relying on it.

**Lab envelope:** SM103, TP1/PP1, V2, no LoRA or batch-invariance mode, `fp8_ds_mla`, `VLLM_USE_FUSED_MQA_TOPK=0`, 291 experts in HBM and 93 in Grace memory per layer. One active request, scheduler limits 32 sequences / 8,192 batched tokens, 39,000 KV blocks, configured context 1,048,576. These are configuration values, not a tested context claim. DSpark configuration:

```json
{"method":"dspark","num_speculative_tokens":5,"num_speculative_tokens_per_batch_size":[[1,16,5],[17,32,3]]}
```

**Retest protocol:** freeze tokenized prompts and sampling settings. Run W1 without drafts, W6 with the separated readout alone, W6 with all changes, then repeat the control. Use fresh cold orders. Require FULL verification with six real rows and no padding, all 40 gates and eight index sites reached, and no request failures. Compare IDs and top-five maps up to and including the first split; inspect hidden and full-score fingerprints separately. Reject incomplete traces. Test new prompts and natural stops, rejected tails and tool arguments before considering deployment. The private prompt set is not included; the CPU replay is the reproducible part of this report.

## Credit

Thanks to **Christopher Owen** for documenting [batch-dependent DeepSeek router scores on DGX Spark](https://github.com/christopherowen/spark-ds41f/blob/1f9ef290be5eb2bc2dbfba2d3af1628ef17c4dde/experiments/2026-09-29-determinism/README.md#L332-L343) and [fixing GEMV capacity selection](https://github.com/christopherowen/spark-ds41f/commit/6cce43918abe8106ff99c8db59362102befc6d4d). His work prompted the same-row comparison here. We measured the GB300 index projection separately. We did not port his Spark patch or establish that the underlying defect is the same.
