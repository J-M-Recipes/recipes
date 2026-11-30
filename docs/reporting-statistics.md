# Reporting statistics on a card or recipe

A reader of a card should be able to tell three things about any number on it: how many independent prompts or
documents were tested, where the middle is, and how badly it breaks. These rules come from Daniel Lougen's
[note on honest statistics in model cards](https://x.com/DJLougen/status/2127510532223848451). They apply to
`card.yaml` fidelity and harness lines, README results, results-bundle READMEs and anything quoted from them.

## Rules

1. **n is the count of independent units**: prompts, documents, tasks, boots. Token positions inside one document
   are correlated. They are the measurement volume, not the sample size. Print both, units first:
   `39 docs / 79,544 positions`. Repeats of the same task are not extra tasks.
2. **No interval or p-value on fewer than 20 independent units.** List the individual values or the min–max. An exact
   binomial bound on a pass/fail count (Clopper-Pearson) is valid at any n; say that it is exact and print the count.
   Never put a t- or normal interval on a handful of skewed values.
3. **Name a test only when it is that test, and say what was paired.** Paired means two scores for the same item
   (candidate and control on the same item id, McNemar on the discordant items). A per-item distance such as
   |Δlogprob| or KL is already one list of numbers: write `median over 39 docs`. When unsure, use plain words.
4. **Skewed, non-negative metrics get a median and a tail.** For |Δlogprob|, KL, inter-chunk gaps and TTFT, print the
   median, p95 or p99, and the max. A mean may sit beside them, never alone.
5. **Put the worst case beside the centre.** Print the max or the worst 5% of positions and the worst single
   document. For task suites, list the losses by item id. Per-position percentiles are descriptive and always
   allowed; rule 2 limits intervals, not tails.
6. **Name every filter and print the unfiltered number beside it.** Filters include top-N truncation
   (`prompt_logprobs=20`), positions dropped because the reference token fell outside the top N, masked spans,
   finished-answers-only scoring and an excluded runaway. A KL computed from top-20 logprobs is
   `top-20 truncated KL`. Both numbers together look like `149/198 (149/154 on finished answers)`.
7. **Check the arithmetic before rendering**: k/n against the printed percent, discordant pairs against the totals.
8. **Third-party numbers keep their own label.** Mark them "not our measurement" and give their n and scope. If the
   source states neither, write `n not stated` and `scope not stated`.

Line shape for a teacher-forced comparison:

```
<what> vs <reference>: <docs> docs / <positions> positions · median <x> · p99 <y> · max <z> · top-1 flips <k>/<n>
· control floor <f> · top-20 truncated, <d> positions dropped
```

## What the checker enforces

`scripts/check_recipe.py` runs `scripts/card_stats.py` on every `fidelity:` line of every `card*.yaml`. It enforces
the four parts of the rules that a pattern can decide. Each is a test in `tests/test_card_stats.py`.

| Check | Fails | Passes |
|---|---|---|
| `mean-needs-tail` | `mean \|Δlogprob\| 0.057` | `median 0.004 · p99 0.41 · max 2.7 · mean 0.057` |
| `kl-needs-scope` | `KLD vs BF16 0.0511` | `top-20 truncated KL vs BF16 …`, `full-vocab KL …`, `KLD …, scope not stated` |
| `positions-need-units` | `79,505 forced positions: 1.66 % flips` | `39 docs / 79,505 forced positions: 1.66 % flips` |
| `interval-needs-units` | `75.3 % ± 6.0 pp` with no count; a CI on `2 chunks` | `149/198 = 75.3 % ± 6.0 pp`; `12/12, exact Clopper-Pearson …` |

Rules 3, 5, 6 (beyond KL scope) and 7 are not checked by the script. Reviewers check them.

A tolerance band is not an interval: `within ±0.5 ms`, `inside ±1` and `bar ±2 pts` do not trip the check.

## When a line cannot meet a check

Add a waiver with a written reason to that one line. The reason is published with the card source.

```yaml
fidelity:
  - status: measured
    text: "Teacher-forced vs reference: 39 docs / 79,544 positions · mean |Δlogprob| 0.030"
    stats_waiver: "raw per-position file was not kept; median and tail not recorded"
```

A waiver is for a real gap in the data, or for a line the pattern misreads. It is not for a number that could be
recomputed from the results bundle.

## Lines published before the checker

`scripts/card_stats_baseline.json` lists the lines that were already published when the checker was added, by recipe,
check and the SHA-256 of the line text. Those lines pass as they are, including when a card is copied forward to a new
version file unchanged. Editing the text of a listed line makes the checks apply to it.

The list only shrinks. When a listed line is fixed or removed, the checker fails until its entry is deleted, and
nothing is ever added to the list. `python scripts/card_stats.py --no-baseline` prints every line that still owes a
fix.
