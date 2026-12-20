"""Audit exact marker gaps and lossless GPU time accounting."""

import unittest
import w6_profile_window as w


class Trace(unittest.TestCase):
    def test_no_double_counting(self):
        r = [
            (0, 15, "_rejection_kernel"),
            (10, 30, "A"),
            (20, 40, "B"),
            (70, 80, "A"),
            (100, 125, "_rejection_kernel"),
            (140, 160, "C"),
            (190, 230, "D"),
            (200, 245, "_rejection_kernel"),
        ]
        d = w.window(r, markers=3)
        self.assertEqual(d["intervals"], 2)
        self.assertEqual(d["duration_ns"], 200)
        self.assertEqual(
            d["alone_ns"], dict(_rejection_kernel=35, A=15, B=10, C=20, D=10)
        )
        self.assertEqual(d["overlap_ns"], 15)
        self.assertEqual(d["idle_ns"], 95)
        self.assertEqual(d["activity_ns"], 120)
        self.assertEqual(d["counts"], dict(_rejection_kernel=2, A=2, B=1, C=1, D=1))
        self.assertEqual(w.window(r[::-1], markers=3), d)

    def test_reject_duplicate_or_omitted(self):
        r = [(i * 100, i * 100 + 2, "_rejection_kernel") for i in range(60)]
        self.assertEqual(w.window(r)["intervals"], 59)
        for bad in [
            r[:-1],
            r[:-1] + r[:1],
            r + [(3, 2, "x")],
            r + [(True, 2, "x")],
            r + [(1, 3, "")],
        ]:
            with self.assertRaises(ValueError):
                w.window(bad)

    def test_masked_overlap_never_becomes_additive(self):
        r = [
            (0, 2, "_rejection_kernel"),
            (20, 23, "_rejection_kernel"),
            (-1, 10, "A"),
            (2, 10, "A"),
        ]
        d = w.window(r, markers=2)
        self.assertEqual(d["overlap_ns"], 10)
        self.assertEqual(d["alone_ns"], {})
        self.assertEqual(d["idle_ns"], 10)
