"""CPU specification for a LocalSpark v4 experiment, not a serving path.

Only temporal ratio one. One scalar stands in for each layer-20 latent.
The caller must hold page leases through the last read, and advance step on
rollback/replay. This oracle tests selection and ownership, not synchronization.
See Brandon Music's LocalSpark docs/GLOBAL_KV_TAP_RECIPE.md section 3.2.
"""

from dataclasses import dataclass
from math import isfinite

BUDGET = 512
WINDOW = 8


@dataclass(frozen=True)
class View:
    request: str
    generation: int
    step: int
    committed: int
    width: int
    table: tuple[
        tuple[int, int], ...
    ]  # layer 20, logical block -> frame and lease epoch


@dataclass(frozen=True)
class Page:
    epoch: int
    logical: int
    readers: frozenset[tuple[str, int]]
    data: tuple[float, ...]


@dataclass(frozen=True)
class Snapshot:
    view: View
    slots: tuple[int, ...]


def require(ok, why):
    if not ok:
        raise ValueError(why)


def natural(n):
    return type(n) is int and n >= 0


def validate(view):
    require(
        type(view.request) is str
        and bool(view.request)
        and natural(view.step)
        and natural(view.generation),
        "identity",
    )
    require(
        natural(view.committed)
        and view.committed > 0
        and natural(view.width)
        and view.width > 0,
        "prefix",
    )
    require(
        type(view.table) is tuple
        and len(view.table) == (view.committed - 1) // view.width + 1,
        "committed blocks only",
    )
    frames = set()
    for row in view.table:
        require(
            type(row) is tuple and len(row) == 2 and all(natural(x) for x in row),
            "frame and epoch",
        )
        require(row[0] not in frames, "aliased page")
        frames.add(row[0])


def capture(view, row, indices, scores):
    """Snapshot layer 36 at the accepted row. Tie rule here: stable input rank."""
    validate(view)
    require(natural(row) and row == view.committed - 1, "not last committed row")
    require(len(indices) == len(scores) <= BUDGET, "unaligned or oversized peaks")
    peaks = []
    for slot, score in zip(indices, scores, strict=True):
        require(type(slot) is int and slot >= -1, "bad index")
        if slot == -1 or slot >= view.committed:
            continue
        require(type(score) in (int, float) and isfinite(score), "nonfinite score")
        peaks.append((slot, score))
    peaks.sort(key=lambda pair: pair[1], reverse=True)
    slots = []
    seen = set()
    for peak, _ in peaks:
        for slot in range(peak, min(view.committed, peak + WINDOW)):
            if slot in seen:
                continue
            seen.add(slot)
            slots.append(slot)
            if len(slots) == BUDGET:
                return Snapshot(view, tuple(sorted(slots)))
    # Score order decides membership. The donor gather is by ascending position.
    return Snapshot(view, tuple(sorted(slots)) + (-1,) * (BUDGET - len(slots)))


def gather(snapshot, view, pages):
    """Resolve logical positions using only the donor's fresh lease table."""
    validate(view)
    require(snapshot.view == view and len(snapshot.slots) == BUDGET, "stale snapshot")
    result = []
    previous = -1
    padded = False
    for slot in snapshot.slots:
        require(type(slot) is int, "slot")
        if slot == -1:
            result.append(0.0)
            padded = True
            continue
        require(
            not padded and previous < slot < view.committed,
            "invalid logical selection",
        )
        previous = slot
        block, offset = divmod(slot, view.width)
        frame, epoch = view.table[block]
        page = pages.get(frame)
        if not isinstance(page, Page):
            raise ValueError("missing page")
        require(
            natural(page.epoch)
            and page.epoch == epoch
            and natural(page.logical)
            and page.logical == block,
            "lease mismatch",
        )
        require(
            (view.request, view.generation) in page.readers
            and type(page.data) is tuple
            and len(page.data) == view.width,
            "access or length",
        )
        value = page.data[offset]
        require(isfinite(value), "nonfinite donor")
        result.append(value)
    return tuple(result)
