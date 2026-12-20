"""One observed device: exclusive and overlapping activity between rejection markers.

Time without recorded activities is not necessarily idle hardware. A kernel
name identifies where work was recorded, not attainable speedup. Pass kernel
AND copy/memset activity from gate0.trace_budget.load on a verified trace.
"""

from collections import Counter
from statistics import median


def window(rows, *, markers=60):
    spans = list(rows)
    for start, end, name in spans:
        if not (
            type(start) is type(end) is int
            and start <= end
            and type(name) is str
            and name
        ):
            raise ValueError("invalid activity")
    boundaries = sorted(s for s, e, name in spans if name == "_rejection_kernel")
    if (
        type(markers) is not int
        or markers < 2
        or len(boundaries) != markers
        or len(set(boundaries)) != markers
    ):
        raise ValueError("unexpected rejection markers")
    first, last = boundaries[0], boundaries[-1]
    delta = []
    activity = 0
    counts = Counter()
    for s, e, name in spans:
        if first <= s < last:
            counts[name] += 1
        a, b = max(first, s), min(last, e)
        if a < b:
            delta.extend([(a, 1, name), (b, -1, name)])
            activity += b - a
    depth = Counter()
    alone = Counter()
    active = Counter()
    prev = first
    for stamp, step, name in sorted(delta):
        dt = stamp - prev
        if dt:
            n = sum(active.values())
            depth[n] += dt
            if n == 1:
                alone[next(iter(active))] += dt
        active[name] += step
        if active[name] < 0:
            raise ValueError("unpaired end")
        if not active[name]:
            del active[name]
        prev = stamp
    depth[0] += last - prev
    if (
        active
        or sum(depth.values()) != last - first
        or sum(n * t for n, t in depth.items()) != activity
        or sum(alone.values()) != depth[1]
    ):
        raise ValueError("overlap accounting")
    gaps = [b - a for a, b in zip(boundaries, boundaries[1:])]
    return dict(
        intervals=len(gaps),
        duration_ns=last - first,
        activity_ns=activity,
        alone_ns=dict(alone),
        counts=dict(counts),
        overlap_ns=sum(dt for n, dt in depth.items() if n > 1),
        idle_ns=depth[0],
        median_ns=median(gaps),
        min_ns=min(gaps),
        max_ns=max(gaps),
    )
