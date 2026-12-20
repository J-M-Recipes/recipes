"""Post-hoc overlap audit of the integer remap on a verified single-device trace.

Use the pinned two-bank graphs only. Count tagged time once even if launches
from that group overlap. External overlap includes other streams and copies.
This is *measured exposure*, not a simulation of the step without remapping.
"""

from bisect import bisect_right
from collections import Counter, defaultdict
from w6_profile_window import window

MARKER = "_rejection_kernel"
FUSED = ("_map_small", "_assert_async_cuda_kernel")
ORIGINAL = (
    "compare_scalar_kernel<int>",
    "compare_scalar_kernel<int>",
    "BitwiseAndFunctor<bool>",
    "launch_clamp_scalar",
    "direct_copy_kernel_cuda",
    "index_kernel_impl",
    "compare_scalar_kernel<int>",
    "compare_scalar_kernel<int>",
    "BitwiseAndFunctor<bool>",
    "BitwiseAndFunctor<bool>",
    "CompareEqFunctor<int>",
    "BitwiseOrFunctor<bool>",
    "and_kernel_cuda",
    "_assert_async_cuda_kernel<bool>",
    "BitwiseAndFunctor<bool>",
    "FillFunctor<int>",
    "where_kernel_impl",
)
BANK = ("routingIndicesDynBlockKernel", "bmm_MxE4m3_", "bmm_Bf16_")


def cost(kernels, copies, *, fused, markers=60, layers=40):
    """Kernels: (start,end,shortName,streamId,demangledName); copies: (start,end,kind)."""
    rows = sorted(kernels)
    memory = list(copies)
    if any(n not in {"MEMCPY", "MEMCPY2", "MEMSET"} for s, e, n in memory):
        raise ValueError("memory records")
    all_events = [r[:3] for r in rows] + memory
    complete = window(all_events, markers=markers)
    bounds = [r[0] for r in rows if r[2] == MARKER]
    suffix = FUSED if fused else ORIGINAL
    by_stream = defaultdict(list)
    marked = set()
    depths = Counter()
    for i, (s, e, n, stream, _) in enumerate(rows):
        order = by_stream[stream]
        if n == "_sum6" and bounds[0] <= s < bounds[-1]:
            step = bisect_right(bounds, s) - 1
            idx = order[-6 - len(suffix) :]
            if len(idx) != 6 + len(suffix):
                raise ValueError("incomplete group")
            tag = idx[:-6]
            if any(
                key not in rows[j][4] for j, key in zip(tag, suffix, strict=True)
            ) or any(
                not rows[j][2].startswith(key)
                for j, key in zip(idx[-6:], BANK * 2, strict=True)
            ):
                raise ValueError("kernel sequence")
            if fused and tuple(rows[j][2] for j in tag) != FUSED:
                raise ValueError("wrong fused pair")
            if (
                any(
                    not bounds[step] < rows[j][0] < rows[j][1] <= bounds[step + 1]
                    for j in idx
                )
                or any(rows[j][0] >= rows[k][0] for j, k in zip(idx, idx[1:] + [i]))
                or marked.intersection(tag)
            ):
                raise ValueError("ambiguous group")
            depths[step] += 1
            marked.update(tag)
        order.append(i)
    if (
        type(layers) is not int
        or layers < 1
        or any(depths[i] != layers for i in range(markers - 1))
        or any(
            n == "_map_small" and bounds[0] <= s < bounds[-1] and i not in marked
            for i, (s, _, n, *_) in enumerate(rows)
        )
    ):
        raise ValueError("depth or extra remap")
    rest = [r[:3] for i, r in enumerate(rows) if i not in marked] + memory
    alone = window(rest, markers=markers)["idle_ns"] - complete["idle_ns"]
    end = bounds[0]
    covered = 0
    for i in sorted(marked):
        s, e = rows[i][:2]
        covered += max(0, e - max(s, end))
        end = max(end, e)
    if not 0 <= alone <= covered <= complete["duration_ns"]:
        raise ValueError("coverage")
    return dict(
        groups=sum(depths.values()),
        launches=len(marked),
        covered_ns=covered,
        alone_ns=alone,
        other_overlap_ns=covered - alone,
    )
