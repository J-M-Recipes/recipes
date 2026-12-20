"""Recompute the article's time accounting from the aggregate receipts (Python 3.12)."""

import json
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"


def read(name):
    return json.loads((DATA / name).read_bytes())


def main():
    if not __debug__:
        raise SystemExit("Run without -O")
    profiles = read("w6-map-cost.json")
    base = read("w6-grace-cost.json")
    example = read("round-132.json")
    assert base["pin"] == profiles["baseline"]["pin"]
    assert example["duration_ns"] == profiles["baseline"]["cases"][0]["median_ns"]
    assert len(example["groups"]) == 40
    for layer in example["groups"]:
        assert len(layer) == 7
        assert all(0 <= s < e <= example["duration_ns"] for s, e in layer)
    assert profiles["six_row"]["blocks"] >= profiles["baseline"]["blocks"]
    for n, a, b, original in zip(
        [132, 16367],
        profiles["baseline"]["cases"],
        profiles["six_row"]["cases"],
        base["cases"],
        strict=True,
    ):
        assert a["prompt"] == b["prompt"] == original["prompt_tokens"] == n
        assert a["rounds"] == b["rounds"] == original["draft_rounds"]
        assert a["generated"] == b["generated"] == 512
        assert a["intervals"] == b["intervals"] == original["intervals"] == 59
        denominator = a["intervals"] * 1_000_000
        group = original["group_accounting"]
        assert (
            sum(group["partition_ns"].values())
            == group["duration_ns"]
            == a["duration_ns"]
        )
        u = group["union_ns"]
        both = u["first"] + u["second"] - u["routed"]
        assert both == group["partition_ns"]["first+second"]
        print(f"{n:,} prompt tokens | ms per interval")
        print(
            "HBM, Grace, overlap, union, sum, gross, uncovered:",
            *(
                round(x / denominator, 5)
                for x in [
                    u["first"],
                    u["second"],
                    both,
                    u["routed"],
                    u["sum6"],
                    a["activity_ns"],
                    a["idle_ns"],
                ]
            ),
        )
        print(f"Routed share {100 * u['routed'] / a['duration_ns']:.2f}%")
        for label, case, nodes, controls in [
            ("original", a, 17, 3),
            ("six-row", b, 2, 4),
        ]:
            assert case["controls"] == [True] * controls
            m = case["remap"]
            groups = case["intervals"] * 40
            assert m["groups"] == groups == case["counts"]["_sum6"]
            assert case["counts"]["_assert_async_cuda_kernel"] == 2 * groups
            assert case["counts"]["_map_small"] == (groups if nodes == 2 else 0)
            assert m["launches"] == nodes * groups
            assert m["covered_ns"] == m["alone_ns"] + m["other_overlap_ns"]
            print(
                label,
                "mean, median, host median, mapping alone:",
                round(case["duration_ns"] / denominator, 5),
                case["median_ns"] / 1e6,
                case["host"]["median_ms"],
                round(m["alone_ns"] / denominator, 5),
            )
        delta = a["duration_ns"] - b["duration_ns"]
        print(
            f"Reduction {delta / denominator:.5f} ms ({100 * delta / a['duration_ns']:.2f}%)"
        )


if __name__ == "__main__":
    main()
