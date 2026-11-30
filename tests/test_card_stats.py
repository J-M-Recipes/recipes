"""Tests for scripts/card_stats.py — each test is one rule of docs/reporting-statistics.md that the checker enforces
on card.yaml fidelity lines, plus the waiver and the grandfather list."""
import hashlib
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from card_stats import BASELINE_REL, check_cards, lint_line  # noqa: E402
from check_recipe import check_recipe  # noqa: E402

from test_check_recipe import base_recipe, write_recipe  # noqa: E402


def rules(text: str) -> set[str]:
    return {rule for rule, _ in lint_line(text)}


# --- rule: a mean never stands alone -------------------------------------------------------------------------------

def test_mean_without_tail_is_rejected():
    assert "mean-needs-tail" in rules("Teacher-forced vs reference, 39 docs / 79,544 positions: mean |Δlogprob| 0.057")


def test_mean_with_median_and_tail_passes():
    assert rules(
        "Teacher-forced vs reference: 39 docs / 79,544 positions · median 0.004 · p99 0.41 · max 2.7 · mean 0.057"
    ) == set()


def test_average_counts_as_a_mean():
    assert "mean-needs-tail" in rules("Average log-prob distance to control 0.0119 over 45 prompts")


# --- rule: a KL says how much of the vocabulary it covers ----------------------------------------------------------

def test_bare_kl_is_rejected():
    assert "kl-needs-scope" in rules("KLD vs BF16 0.0511 over 200 prompts, median 0.03, max 0.9")


def test_truncated_or_full_vocab_kl_passes():
    assert rules("top-20 truncated KL vs BF16: 200 prompts · median 0.03 · p99 0.4 · max 0.9") == set()
    assert rules("Full-vocab KL vs BF16: 200 prompts · median 0.03 · p99 0.4 · max 0.9") == set()


def test_third_party_kl_may_say_scope_not_stated():
    assert rules("Third-party stored-weight KLD 0.0511 vs BF16, vocab scope not stated, n not stated") == set()


# --- rule: token positions are not the sample size -----------------------------------------------------------------

def test_positions_without_document_count_is_rejected():
    assert "positions-need-units" in rules("79,505 forced positions: 1.664 % top-1 flips, control floor 1.6 %")


def test_positions_with_document_count_passes():
    assert rules("39 docs / 79,505 forced positions: 1.664 % top-1 flips, control floor 1.6 %") == set()
    assert rules("8 lab prompts, 1,476 positions: 55 top-1 flips, max abs Δlogprob 2.68") == set()


def test_a_bound_on_sequence_length_is_not_a_sample_count():
    assert rules("Long context: receipts exercise ≤ 310 positions; the 32K arm was not run") == set()


# --- rule: no interval or p-value without enough independent units -------------------------------------------------

def test_interval_without_any_unit_count_is_rejected():
    assert "interval-needs-units" in rules("Accuracy 75.3 % ± 6.0 pp at T=0")
    assert "interval-needs-units" in rules("Accuracy unchanged vs control (p 0.30)")


def test_interval_on_two_chunks_is_rejected():
    # the case the rule was written for: a "95% confidence interval" computed on 2 text chunks
    got = rules("8K code eval, 2 chunks: top-20 truncated KL 0.008 [0.004, 0.013], 95% confidence interval, max 0.02")
    assert "interval-needs-units" in got


def test_interval_with_enough_units_passes():
    assert rules("GPQA-Diamond run by us: 149/198 = 75.3 % ± 6.0 pp (149/154 on finished answers)") == set()
    assert rules("GSM8K: 1284 vs 1279 of 1,319 items, paired McNemar p 0.30") == set()
    assert rules("BFCL dev 563 vs 561 /600, paired p 0.62") == set()


def test_exact_binomial_bound_is_allowed_on_a_small_count():
    assert rules("Tool calls 12/12 passed; exact Clopper-Pearson 95% CI lower bound 0.78") == set()


def test_tolerance_band_is_not_an_interval():
    assert rules("Captured cells within ±0.5 ms on both cards; determinism probe 8/8 identical") == set()
    assert rules("qeval 71/75 on every arm (one arm 70, inside ±1)") == set()
    assert rules("Same-window A/B vs no speculation: 2 fixed, 1 broken — bar ±2 pts") == set()


# --- card files, waiver, grandfather list --------------------------------------------------------------------------

BAD = "79,505 forced positions — 0.0574 mean |Δlogprob| / 1.664 % top-1 flips"
GOOD = "39 docs / 79,505 forced positions · median 0.004 · p99 0.41 · max 2.7 · top-1 flips 1.664 %"


def card(*items: dict) -> str:
    return yaml.safe_dump({"title": "t", "fidelity": list(items)}, allow_unicode=True, sort_keys=False)


def write_baseline(tmp_path: Path, entries: list[dict]) -> None:
    p = tmp_path / BASELINE_REL
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"entries": entries}))


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def test_check_recipe_reports_card_stats_errors(tmp_path):
    p = write_recipe(tmp_path, base_recipe(), files={"card.yaml": card({"status": "measured", "text": BAD})})
    errs = check_recipe(p, root=tmp_path)
    assert any("card.yaml" in e and "mean-needs-tail" in e for e in errs)
    assert any("card.yaml" in e and "positions-need-units" in e for e in errs)


def test_check_recipe_passes_a_clean_card_and_a_recipe_without_card(tmp_path):
    p = write_recipe(tmp_path, base_recipe(), files={"card.yaml": card({"status": "measured", "text": GOOD})})
    assert check_recipe(p, root=tmp_path) == []
    r2 = base_recipe()
    r2["id"] = "test-hw/no-card"
    assert check_recipe(write_recipe(tmp_path, r2), root=tmp_path) == []


def test_every_versioned_card_file_is_checked(tmp_path):
    p = write_recipe(tmp_path, base_recipe(), files={
        "card.yaml": card({"status": "measured", "text": GOOD}),
        "card-v2.yaml": card({"status": "measured", "text": BAD}),
    })
    errs = check_recipe(p, root=tmp_path)
    assert errs and all("card-v2.yaml" in e for e in errs)


def test_waiver_with_reason_skips_a_line_and_empty_waiver_is_rejected(tmp_path):
    ok = {"status": "measured", "text": BAD, "stats_waiver": "raw per-position file not kept; median and tail not recorded"}
    p = write_recipe(tmp_path, base_recipe(), files={"card.yaml": card(ok)})
    assert check_recipe(p, root=tmp_path) == []
    r2 = base_recipe()
    r2["id"] = "test-hw/empty-waiver"
    p2 = write_recipe(tmp_path, r2, files={"card.yaml": card({"status": "measured", "text": BAD, "stats_waiver": "ok"})})
    assert any("stats_waiver" in e for e in check_recipe(p2, root=tmp_path))


def test_grandfathered_line_passes_until_its_text_changes(tmp_path):
    rid = base_recipe()["id"]
    write_baseline(tmp_path, [
        {"recipe": rid, "rule": "mean-needs-tail", "sha256": sha(BAD)},
        {"recipe": rid, "rule": "positions-need-units", "sha256": sha(BAD)},
    ])
    p = write_recipe(tmp_path, base_recipe(), files={"card.yaml": card({"status": "measured", "text": BAD})})
    assert check_recipe(p, root=tmp_path) == []
    # the same line carried into a new versioned card stays grandfathered; an edited line does not
    (p.parent / "card-v2.yaml").write_text(card({"status": "measured", "text": BAD}))
    assert check_recipe(p, root=tmp_path) == []
    (p.parent / "card-v2.yaml").write_text(card({"status": "measured", "text": "Pg61 — " + BAD}))
    assert any("mean-needs-tail" in e for e in check_recipe(p, root=tmp_path))


def test_grandfather_entry_is_per_recipe(tmp_path):
    write_baseline(tmp_path, [{"recipe": "other-hw/other", "rule": "mean-needs-tail", "sha256": sha(BAD)}])
    p = write_recipe(tmp_path, base_recipe(), files={"card.yaml": card({"status": "measured", "text": BAD})})
    assert any("mean-needs-tail" in e for e in check_recipe(p, root=tmp_path))


def test_stale_grandfather_entry_is_an_error_so_the_list_only_shrinks(tmp_path):
    rid = base_recipe()["id"]
    write_baseline(tmp_path, [{"recipe": rid, "rule": "mean-needs-tail", "sha256": sha(BAD)}])
    p = write_recipe(tmp_path, base_recipe(), files={"card.yaml": card({"status": "measured", "text": GOOD})})
    errs = check_recipe(p, root=tmp_path)
    assert len(errs) == 1 and "stale" in errs[0] and BASELINE_REL in errs[0]


# --- the published tree ---------------------------------------------------------------------------------------------

def test_published_cards_pass_only_because_of_the_grandfather_list():
    """The lint bites on this repo: with the list removed, every listed entry comes back as an error, and nothing else."""
    entries = json.loads((ROOT / BASELINE_REL).read_text())["entries"]
    assert entries, "grandfather list is empty: delete this test and the list together"
    with_list, without_list = [], []
    for recipe_yaml in sorted(ROOT.glob("recipes/*/*/recipe.yaml")):
        with_list += check_cards(recipe_yaml.parent, ROOT)
        without_list += check_cards(recipe_yaml.parent, ROOT, baseline=[])
    assert with_list == []
    assert len({(e["recipe"], e["rule"], e["sha256"]) for e in entries}) == len(entries)
    assert without_list, "no violations without the list"
    listed = {(e["recipe"], e["rule"], e["sha256"][:12]) for e in entries}
    seen = set()
    for err in without_list:
        recipe = err.split(": ", 1)[0]
        rule = next(r for r in ("mean-needs-tail", "kl-needs-scope", "positions-need-units", "interval-needs-units") if r in err)
        seen.add((recipe, rule, err.rsplit("sha256 ", 1)[1][:12]))
    assert seen == listed
