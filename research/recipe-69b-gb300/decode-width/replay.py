"""Check the measured Layer 8 top-512 boundary, not a simulation of the GPU."""
import csv
import json
from math import isfinite
from pathlib import Path


def read_rows():
    rows = []
    with Path(__file__).with_name("scores.csv").open(newline="") as stream:
        reader = csv.reader(stream)
        if next(reader) != "w1 in1 w2 in2 w2_fixed in_fixed count".split():
            raise ValueError("unexpected header")
        for x, a, y, b, z, c, count in reader:
            n = int(count)
            if not 0 < n <= 1386 - len(rows):
                raise ValueError("invalid count")
            rows.extend([(float(x), int(a), float(y), int(b), float(z), int(c))] * n)
    return rows


def analyze(rows):
    if len(rows) != 1386:
        raise ValueError("incomplete candidate tape")
    for x, a, y, b, z, c in rows:
        if not (isfinite(x) and isfinite(y) and a in (0, 1) and b in (0, 1)):
            raise ValueError("expected finite scores and binary flags")
        if (x, a) != (z, c):
            raise ValueError("fixed W2 differs from W1")
    xs, left, ys, right, _, _ = zip(*rows)

    def valid(scores, flags):
        if sum(flags) != 512:
            return False
        # A cutoff tie may be resolved either way.
        return min(s for s, f in zip(scores, flags) if f) >= max(
            s for s, f in zip(scores, flags) if not f
        )

    def boundary(scores, flags):
        if not valid(scores, flags):
            raise ValueError("selection violates own scores")
        cut = sorted(scores, reverse=True)[511]
        above = sum(s > cut for s in scores)
        return cut, above, 512 - above, scores.count(cut)

    return {
        "candidates": len(rows),
        "changed": sum(x != y for x, y in zip(xs, ys)),
        "replacements": sum(a and not b for a, b in zip(left, right)),
        "w1": boundary(xs, left),
        "w2": boundary(ys, right),
        "cross_valid": (valid(xs, right), valid(ys, left)),
        "fixed_matches_w1_scores_and_membership": True,
    }


if __name__ == "__main__":
    print(json.dumps(analyze(read_rows()), indent=2))
