import unittest

import replay


class Replay(unittest.TestCase):
    def test_measured_boundary(self):
        stats = replay.analyze(replay.read_rows())
        self.assertEqual(stats["changed"], 531)
        self.assertEqual(stats["replacements"], 3)
        self.assertEqual(stats["w1"], (-1.3671875, 509, 3, 5))
        self.assertEqual(stats["w2"], (-1.375, 510, 2, 14))
        self.assertEqual(stats["cross_valid"], (False, False))

    def test_rejects_unfaithful_repair_and_truncation(self):
        rows = replay.read_rows()
        with self.assertRaises(ValueError):
            replay.analyze(rows[:-1])
        rows[0] = (*rows[0][:4], 9.0, rows[0][5])
        with self.assertRaises(ValueError):
            replay.analyze(rows)

    def test_rejects_wrong_top_k_even_at_right_size(self):
        rows = replay.read_rows()
        for i in (0, -1):
            x, a, y, b, z, c = rows[i]
            rows[i] = (x, a, y, 1 - b, z, c)
        with self.assertRaises(ValueError):
            replay.analyze(rows)
