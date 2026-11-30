#!/usr/bin/env python3
"""card_stats.py — statistics-reporting lint for card*.yaml fidelity lines (docs/reporting-statistics.md).

Called by check_recipe.py for every recipe. Four rules, each one a test in tests/test_card_stats.py:

  mean-needs-tail        a line that prints a mean or average also prints a median, percentile, max or range
  kl-needs-scope         a KL figure says whether it is truncated (top-N) or full-vocab
  positions-need-units   a count of token positions comes with a count of docs/prompts (the independent units)
  interval-needs-units   a ± interval, CI or p-value comes with a count of independent units, and that count is
                         at least 20 unless the bound is an exact binomial one

A fidelity item may carry `stats_waiver: "<written reason>"` to skip the lint for that one line.
Lines published before the lint existed are listed in scripts/card_stats_baseline.json. That list only shrinks:
an entry whose line was fixed or removed is itself an error until the entry is deleted.

Usage (stand-alone listing, same output check_recipe.py prints):
    python3 scripts/card_stats.py            # every recipe
    python3 scripts/card_stats.py --no-baseline
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import yaml

BASELINE_REL = "scripts/card_stats_baseline.json"
MIN_UNITS_FOR_INTERVAL = 20
MIN_WAIVER_CHARS = 15

_UNIT_WORDS = (
    r"(?:docs?|documents?|prompts?|tasks?|items?|questions?|problems?|cases?|chunks?|segments?|texts?|sessions?"
    r"|conversations?|requests?)"
)
# "39 docs", "8 lab prompts", "1,319 held-out items"
_UNIT_COUNT = re.compile(rf"(\d[\d,]*)\s+(?:[A-Za-z][\w-]*\s+){{0,2}}{_UNIT_WORDS}\b", re.I)
_N_EQUALS = re.compile(r"\bn\s*=\s*(\d[\d,]*)", re.I)
_FRACTION = re.compile(r"(?<![\d.,])\d[\d,]*\s?/\s?(\d[\d,]*)(?![\d.]*\d)")  # 149/198, 561 /600 -> denominator
_OF_N = re.compile(r"\bof\s+(\d[\d,]*)\b", re.I)

_MEAN = re.compile(r"\bmean\b|\baverage\b|\bavg\b", re.I)
_TAIL = re.compile(r"median|\bp50\b|\bp9\d|\bmax(?:imum)?\b|\bmin(?:imum)?\b|worst|\brange\b|\bIQR\b|percentile", re.I)

_KL = re.compile(r"(?<![A-Za-z])KLD?(?![A-Za-z0-9₀-₉])|KL[- ]divergence")
_KL_SCOPE = re.compile(r"truncat|top-?\s?\d+|full[- ]vocab|scope not stated", re.I)

# a counted number of positions ("79,505 forced positions"), not a bound on sequence length ("≤ 310 positions")
_POSITIONS = re.compile(r"(?<![\d,.])(?<![≤<≥>~])(?<![≤<≥>~] )\d[\d,]*\s+(?:[A-Za-z-]+\s+){0,2}positions\b", re.I)

_INTERVAL = re.compile(
    r"\bCI\b|confidence|\binterval\b|\bp-value"
    r"|(?<![-_\w])p\s*[<=≤]\s*0?\.\d"       # p < 0.05, p = .3 (not top_p = 0.95)
    r"|(?<![-_\w])p\s+0?\.\d"                # p 0.30
    r"|(?<!within )(?<!inside )(?<!both )(?<!bar )(?<!band )±\s*\d",  # x ± y, not a tolerance band ("within ±0.5 ms")
    re.I,
)
_EXACT = re.compile(r"exact|clopper|binomial", re.I)

RULES = ("mean-needs-tail", "kl-needs-scope", "positions-need-units", "interval-needs-units")


def _ints(pattern: re.Pattern, text: str) -> list[int]:
    return [int(m.group(1).replace(",", "")) for m in pattern.finditer(text) if m.group(1).replace(",", "")]


def lint_line(text: str) -> list[tuple[str, str]]:
    """Return (rule, message) for every rule one fidelity line breaks."""
    out: list[tuple[str, str]] = []
    units = _ints(_UNIT_COUNT, text)

    if _MEAN.search(text) and not _TAIL.search(text):
        out.append(("mean-needs-tail", "mean with no median, percentile, max or range beside it"))

    if _KL.search(text) and not _KL_SCOPE.search(text):
        out.append(("kl-needs-scope", "KL with no scope (top-N truncated, full-vocab, or 'scope not stated')"))

    if _POSITIONS.search(text) and not units:
        out.append(("positions-need-units", "token positions with no count of docs/prompts"))

    if _INTERVAL.search(text):
        counts = units + _ints(_N_EQUALS, text) + _ints(_FRACTION, text) + _ints(_OF_N, text)
        if not counts:
            out.append(("interval-needs-units", "interval or p-value with no count of independent units"))
        elif max(counts) < MIN_UNITS_FOR_INTERVAL and not _EXACT.search(text):
            out.append((
                "interval-needs-units",
                f"interval or p-value on fewer than {MIN_UNITS_FOR_INTERVAL} independent units "
                "(list the values or the range; an exact binomial bound must say so)",
            ))
    return out


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def recipe_id(rdir: Path) -> str:
    return "/".join(Path(rdir).parts[-2:])


def load_baseline(root: Path) -> list[dict]:
    p = Path(root) / BASELINE_REL
    if not p.exists():
        return []
    return list(json.loads(p.read_text()).get("entries") or [])


def violations(rdir: Path) -> tuple[list[dict], list[str]]:
    """Every rule broken by every card*.yaml fidelity line in one recipe dir, before the grandfather list is applied.

    Returns (violations, other_errors). other_errors are card problems that are not rule hits (bad YAML, bad waiver)."""
    found: list[dict] = []
    other: list[str] = []
    for card in sorted(Path(rdir).glob("card*.yaml")):
        try:
            data = yaml.safe_load(card.read_text()) or {}
        except Exception as e:  # noqa: BLE001
            other.append(f"{card.name}: YAML parse error: {e}")
            continue
        items = data.get("fidelity") if isinstance(data, dict) else None
        for i, item in enumerate(items or []):
            if not isinstance(item, dict) or not isinstance(item.get("text"), str):
                continue
            if "stats_waiver" in item:
                if len(str(item["stats_waiver"] or "").strip()) < MIN_WAIVER_CHARS:
                    other.append(f"{card.name} fidelity[{i}]: stats_waiver needs a written reason")
                continue
            text = item["text"]
            for rule, msg in lint_line(text):
                found.append({
                    "recipe": recipe_id(rdir), "card": card.name, "index": i, "rule": rule, "message": msg,
                    "sha256": _sha(text), "text": text,
                })
    return found, other


def check_cards(rdir: Path, root: Path, baseline: list[dict] | None = None, pre: str | None = None) -> list[str]:
    """Error strings for one recipe dir (empty list = pass). `baseline=[]` disables the grandfather list."""
    rdir = Path(rdir)
    rid = recipe_id(rdir)
    pre = f"{rid}: " if pre is None else pre
    entries = load_baseline(root) if baseline is None else baseline
    mine = {(e.get("rule"), e.get("sha256")) for e in entries if e.get("recipe") == rid}
    found, other = violations(rdir)

    errs = [pre + o for o in other]
    used: set[tuple[str, str]] = set()
    for v in found:
        key = (v["rule"], v["sha256"])
        if key in mine:
            used.add(key)
            continue
        head = v["text"] if len(v["text"]) <= 72 else v["text"][:72] + "…"
        errs.append(
            f"{pre}{v['card']} fidelity[{v['index']}] {v['rule']}: {v['message']} — \"{head}\" "
            f"(sha256 {v['sha256'][:12]})"
        )
    for rule, sha in sorted(mine - used):
        errs.append(
            f"{pre}stale entry in {BASELINE_REL} ({rule}, sha256 {str(sha)[:12]}): "
            "the line was fixed or removed, so delete the entry"
        )
    return errs


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-baseline", action="store_true", help="list every violation, grandfathered or not")
    a = ap.parse_args(argv)
    root = Path(__file__).resolve().parents[1]
    total = 0
    for recipe_yaml in sorted(root.glob("recipes/*/*/recipe.yaml")):
        errs = check_cards(recipe_yaml.parent, root, baseline=[] if a.no_baseline else None)
        total += len(errs)
        for e in errs:
            print(e)
    print(f"{total} card statistics error(s)")
    return 1 if total else 0


if __name__ == "__main__":
    sys.exit(main())
