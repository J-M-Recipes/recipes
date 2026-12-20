"""Narrow post-hoc classifier for the pinned W6.43 graph, not a general profiler.

Use only with an independently verified ordered two-bank wrapper. A stream
identifier alone does NOT imply serialization. Include all memory operations
from the same single-device export as gate0.trace_budget.load. Labels for
adjacent work do not attribute every generic elementwise op in the trace.
"""

from bisect import bisect_right
from collections import Counter

MARKER = "_rejection_kernel"
ASSERT = "_assert_async_cuda_kernel"
ROUTE = "routingIndicesDynBlockKernel"
VEC = "vectorized_elementwise_kernel"
PREFIX = ["reduce_kernel", ASSERT, VEC, VEC, "elementwise_kernel"]
SUFFIX = ["_sum6", *([VEC] * 4), "reduce_kernel", ASSERT]
LABELS = [
    "adjacent",
    "checks",
    *(["adjacent"] * 3),
    *(["first"] * 3),
    *(["second"] * 3),
    "sum6",
    *(["adjacent"] * 5),
    "checks",
]
SETS = {key: {key} for key in LABELS}
SETS["routed"] = {"first", "second"}
SETS["observed_group"] = set(LABELS)


def _label(rows, bounds, layers):
    labels = {}
    count = Counter()
    for index, (s, e, name, stream, device) in enumerate(rows):
        if not bounds[0] <= s < bounds[-1] or name != "_sum6":
            continue
        gap = bisect_right(bounds, s) - 1
        lo, hi = index - 11, index + 7
        if lo < 0 or hi > len(rows):
            raise ValueError("partial bank group")
        group = rows[lo:hi]
        if any(
            row[3:] != (stream, device)
            or not bounds[gap] <= row[0] < row[1] <= bounds[gap + 1]
            for row in group
        ):
            raise ValueError("cross-stream or cross-round group")
        if any(
            rows[i][0] >= rows[i + 1][0]
            for i in range(max(0, lo - 1), min(hi, len(rows) - 1))
        ):
            raise ValueError("ambiguous launch order")
        names = [row[2] for row in group]
        a, b = names[6:8]
        if not (
            a.startswith("bmm_MxE4m3_MxE2m1MxE4m3_Fp32_")
            and b.startswith("bmm_Bf16_MxE2m1MxE4m3_Fp32_")
            and names == PREFIX + [ROUTE, a, b] * 2 + SUFFIX
        ):
            raise ValueError("unexpected kernel sequence")
        count[gap] += 1
        for i, label in zip(range(lo, hi), LABELS, strict=True):
            if i in labels:
                raise ValueError("ambiguous group")
            labels[i] = label
    if any(count[i] != layers for i in range(len(bounds) - 1)):
        raise ValueError("wrong depth")
    if any(
        bounds[0] <= s < bounds[-1] and name == ASSERT and i not in labels
        for i, (s, _, name, *_) in enumerate(rows)
    ):
        raise ValueError("extra checks")
    return labels, sum(count.values())


def attribute(kernels, copies, *, markers=60, layers=40):
    """Kernel tuples: (start, end, short name, stream, device); copies: (start,end,kind)."""
    rows = sorted(kernels)
    if len({r[4] for r in rows}) != 1 or type(layers) is not int or layers < 1:
        raise ValueError("need one device and positive depth")
    bounds = [s for s, _, n, _, _ in rows if n == MARKER]
    if (
        type(markers) is not int
        or markers < 2
        or len(bounds) != markers
        or len(set(bounds)) != markers
    ):
        raise ValueError("bad boundaries")
    labels, groups = _label(rows, bounds, layers)
    events = []

    def add(s, e, key):
        if type(s) is not int or type(e) is not int or s > e:
            raise ValueError("bad timestamp")
        s, e = max(s, bounds[0]), min(e, bounds[-1])
        if s < e:
            events.extend([(s, 1, key), (e, -1, key)])

    for i, (s, e, *_) in enumerate(rows):
        add(s, e, labels.get(i, "other"))
    for s, e, kind in copies:
        if kind not in {"MEMCPY", "MEMSET", "MEMCPY2"}:
            raise ValueError("unexpected memory event")
        add(s, e, "other")
    parts = Counter()
    active = Counter()
    prev = bounds[0]
    overlap = 0
    gross = 0
    for t, step, key in sorted(events):
        if t > prev:
            depth = sum(active.values())
            parts[frozenset(active)] += t - prev
            if depth > 1:
                overlap += t - prev
            gross += depth * (t - prev)
        active[key] += step
        if not active[key]:
            del active[key]
        prev = t
    parts[frozenset()] += bounds[-1] - prev
    if active or sum(parts.values()) != bounds[-1] - bounds[0]:
        raise ValueError("coverage")
    return dict(
        groups=groups,
        duration_ns=bounds[-1] - bounds[0],
        overlap_ns=overlap,
        activity_ns=gross,
        open_ns=parts[frozenset()],
        union_ns={
            k: sum(t for mask, t in parts.items() if mask & v) for k, v in SETS.items()
        },
        only_ns={
            k: sum(t for mask, t in parts.items() if mask and mask <= v)
            for k, v in SETS.items()
        },
        partition_ns={"+".join(sorted(mask)) or "open": v for mask, v in parts.items()},
    )
