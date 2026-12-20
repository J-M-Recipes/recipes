"""Offline arithmetic on Brandon Music's pinned LocalSpark v4 benchmark JSON."""

import hashlib
import json
import math
from pathlib import Path
from statistics import median
import sys

SOURCE = "228735a2a9bf28f5ecdf9498293390242b6f612eb519991bb11c543a68e5dda6"


def check(x, why):
    if not x:
        raise ValueError(why)


def compare(blob):
    check(hashlib.sha256(blob).hexdigest() == SOURCE, "wrong JSON or revision")
    data = json.loads(blob)
    check(
        data["release_version"] == "LocalSpark v4"
        and data["model"] == "DeepSeek-V4.1-Flash-1214",
        "scope",
    )
    raw = {
        k + "_" + c: r for k, d in data["decode_scaling"].items() for c, r in d.items()
    }
    valid = {}
    held = {}
    excluded = {}
    for suite, items, results in [
        ("decode", raw, valid),
        ("heldout", data["heldout_suites"], held),
    ]:
        for name, row in items.items():
            v = row["localspark_v4"]
            n = row["native_dspark"]
            if suite == "decode" and not row["valid_for_comparison"]:
                check(
                    v["tok_per_s"] is None and v["loop_detected"],
                    "unexpected exclusion",
                )
                excluded[name] = dict(
                    reason=v["aggregate_source"], errors=v["num_errors"]
                )
                continue
            for cell in [v, n]:
                if suite == "decode":
                    check(
                        not cell["loop_detected"] and not cell["num_errors"],
                        "invalid decode",
                    )
                else:
                    check(
                        not cell["loops"]
                        and not cell["errors"]
                        and cell["ok"] == cell["total"],
                        "invalid heldout",
                    )
                check(
                    math.isfinite(cell["tok_per_s"]) and cell["tok_per_s"] > 0, "rate"
                )
            results[name] = dict(
                v4=v["tok_per_s"],
                native=n["tok_per_s"],
                pct=100 * (v["tok_per_s"] / n["tok_per_s"] - 1),
                accept_pp=v["raw_acceptance_pct"] - n["raw_acceptance_pct"],
            )
    check(
        len(valid) == 19 and set(excluded) == {"0k_c8"} and len(held) == 5, "coverage"
    )

    def summary(rows):
        return dict(
            count=len(rows),
            faster=sum(v["pct"] > 0 for v in rows),
            median_pct=median(v["pct"] for v in rows),
            higher_accept_slower=sum(v["accept_pp"] > 0 and v["pct"] < 0 for v in rows),
        )

    return dict(
        source=SOURCE,
        scope="Author TP4 Flare data; not GB300. Equal weight per valid paired cell.",
        decode=summary(list(valid.values())),
        heldout=summary(list(held.values())),
        decode_c1=summary([v for n, v in valid.items() if n.endswith("_c1")]),
        excluded=excluded,
        rows={**valid, **held},
    )


if __name__ == "__main__":
    print(
        json.dumps(
            compare(Path(sys.argv[1]).read_bytes()),
            allow_nan=False,
            indent=2,
            sort_keys=True,
        )
    )
