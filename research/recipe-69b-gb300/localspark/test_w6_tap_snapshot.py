"""CPU contracts for a possible LocalSpark v4 port. No target or external code."""

import math
import random
import unittest
from dataclasses import replace
import w6_tap_snapshot as t


class SnapshotTest(unittest.TestCase):
    def setUp(self):
        self.req = t.View("R", 4, 12, 10, 4, ((7, 2), (9, 3), (1, 6)))
        self.pages = {
            7: t.Page(2, 0, frozenset({("R", 4), ("S", 4)}), (1.0, 2.0, 3.0, 4.0)),
            9: t.Page(3, 1, frozenset({("R", 4)}), (5.0, 6.0, 7.0, 8.0)),
            1: t.Page(6, 2, frozenset({("R", 4)}), (9.0, 10.0, math.nan, math.nan)),
        }
        self.peaks = [8, 1, 3, -1]
        self.scores = [0.9, 1.0, 0.7, math.nan]
        self.snap = t.capture(self.req, 9, self.peaks, self.scores)

    def test_bounds_priority_and_copy(self):
        self.peaks[:] = [99] * 4
        self.scores[:] = [2.0] * 4
        self.assertEqual(self.snap.slots[:9], tuple(range(1, 10)))
        self.assertEqual(self.snap.slots[9:], (-1,) * 503)
        self.assertEqual(
            t.gather(self.snap, self.req, self.pages),
            tuple(float(i) for i in range(2, 11)) + (0.0,) * 503,
        )

    def test_rejected_row_empty_and_pad(self):
        for row in [8, 10, 11, True]:
            with self.assertRaises(ValueError):
                t.capture(self.req, row, self.peaks, self.scores)
        for slots, values in [([], []), ([-1, 10, 12], [1.0, 2.0, 3.0])]:
            self.assertEqual(
                t.gather(t.capture(self.req, 9, slots, values), self.req, {}),
                (0.0,) * 512,
            )
        empty = replace(self.req, committed=0, table=())
        with self.assertRaises(ValueError):
            t.capture(empty, -1, [0], [1.0])

    def test_bad_scores_indices_and_aliases(self):
        for idx, scores in [
            ([1], [math.nan]),
            ([2], [math.inf]),
            ([1], []),
            ([True], [1.0]),
            ([-2], [1.0]),
            ([0] * 513, [1.0] * 513),
        ]:
            with self.assertRaises(ValueError):
                t.capture(self.req, 9, idx, scores)
        with self.assertRaises(ValueError):
            t.capture(replace(self.req, table=((7, 2), (7, 2), (1, 6))), 9, [1], [0.5])

    def test_prefix_sharing_not_tail_sharing(self):
        second = replace(self.req, request="S", table=((7, 2), (11, 9), (12, 4)))
        copied = t.capture(second, 9, [0], [1.0])
        pages = dict(self.pages)
        pages[11] = t.Page(9, 1, frozenset({("S", 4)}), (15.0, 16.0, 17.0, 18.0))
        self.assertEqual(
            t.gather(copied, second, pages)[:8],
            (1.0, 2.0, 3.0, 4.0, 15.0, 16.0, 17.0, 18.0),
        )
        pages[11] = replace(pages[11], readers=frozenset({("R", 4)}))
        with self.assertRaises(ValueError):
            t.gather(copied, second, pages)

    def test_replay_rollback_and_slot_reassignment(self):
        for view in [
            replace(self.req, request="S"),
            replace(self.req, generation=5),
            replace(self.req, step=13),
            replace(self.req, committed=8),
            replace(self.req, table=((7, 2), (9, 3), (1, 7))),
        ]:
            with self.assertRaises(ValueError):
                t.gather(self.snap, view, self.pages)
        for page in [
            None,
            replace(self.pages[1], epoch=7),
            replace(self.pages[1], logical=1),
            replace(self.pages[1], data=(7.0,)),
            replace(self.pages[1], data=(math.nan, 1.0, 2.0, 3.0)),
        ]:
            with self.assertRaises(ValueError):
                t.gather(self.snap, self.req, {**self.pages, 1: page})

    def test_disordered_positions_and_reused_request(self):
        wrong = replace(self.snap, slots=(2, 1) + self.snap.slots[2:])
        with self.assertRaises(ValueError):
            t.gather(wrong, self.req, self.pages)
        reused = replace(self.req, generation=5)
        proposal = t.capture(reused, 9, [0], [1.0])
        with self.assertRaises(ValueError):
            t.gather(proposal, reused, self.pages)

    def test_priority_truncation_and_ties(self):
        req = replace(
            self.req, committed=1024, width=16, table=tuple((i, 1) for i in range(64))
        )
        x = t.capture(req, 1023, [900, 600, 2], [10.0, 10.0, 12.0])
        self.assertEqual(
            x.slots[:24],
            tuple(range(2, 10)) + tuple(range(600, 608)) + tuple(range(900, 908)),
        )
        x = t.capture(req, 1023, list(range(0, 1024, 8)), list(range(128)))
        self.assertEqual(len(set(x.slots)), 512)
        self.assertEqual(min(x.slots), 512)
        self.assertEqual(max(x.slots), 1023)

    def test_differential(self):
        rng = random.Random(20261220)
        for _ in range(200):
            n = rng.randint(1, 5000)
            pages = tuple((i, 1) for i in range((n + 63) // 64))
            req = replace(self.req, committed=n, width=64, table=pages)
            peaks = [rng.randrange(-1, n + 20) for i in range(512)]
            scores = [rng.randrange(32) for i in peaks]
            want = dict.fromkeys(
                pos
                for s, p in sorted(zip(scores, peaks), key=lambda x: -x[0])
                if 0 <= p < n
                for pos in range(p, min(p + 8, n))
            )
            self.assertEqual(
                t.capture(req, n - 1, peaks, scores).slots,
                (tuple(sorted(list(want)[:512])) + (-1,) * 512)[:512],
            )
