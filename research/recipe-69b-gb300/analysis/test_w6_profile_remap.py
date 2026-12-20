"""The counted component can be partly hidden under unrelated GPU activity."""

import unittest
import w6_profile_remap as r


def probe():
    bank = ["routingIndicesDynBlockKernel", "bmm_MxE4m3_any", "bmm_Bf16_any"]
    sequence = ["_map_small", "_assert_async_cuda_kernel", *bank, *bank, "_sum6"]
    rows = [(10 * i, 10 * i + 12, n, 7, n) for i, n in enumerate(sequence, 1)]
    return [
        (0, 2, "_rejection_kernel", 9, "R"),
        *rows,
        (110, 112, "_rejection_kernel", 9, "R"),
    ]


def run(x, copies=(), variant=True):
    return r.cost(x, copies, fused=variant, layers=1, markers=2)


class Cost(unittest.TestCase):
    def test_partition(self):
        rows = probe() + [(14, 18, "misc", 8, "misc")]
        ans = run(rows[::-1], [(17, 20, "MEMCPY")])
        self.assertEqual(ans["groups"], 1)
        self.assertEqual(ans["launches"], 2)
        self.assertEqual(ans["covered_ns"], 22)
        self.assertEqual(ans["alone_ns"], 14)
        self.assertEqual(ans["other_overlap_ns"], 8)

    def test_wrong_sequence(self):
        x = probe()
        for i, k, val in [
            (1, 3, 8),
            (2, 2, "kernel"),
            (1, 4, "no"),
            (1, 0, 20),
            (7, 2, "wrong"),
            (1, 1, 115),
        ]:
            y = x.copy()
            z = list(y[i])
            z[k] = val
            y[i] = tuple(z)
            with self.subTest(i=i), self.assertRaises(ValueError):
                run(y)
        for y in (
            x[:1] + x[2:],
            x[:-1],
            x + [(103, 108, "_map_small", 4, "_map_small")],
        ):
            with self.assertRaises(ValueError):
                run(y)
        with self.assertRaises(ValueError):
            run(x, variant=False)

    def test_original_signature(self):
        x = probe()
        rows = [(10 + i, 11 + i, "torch", 7, name) for i, name in enumerate(r.ORIGINAL)]
        self.assertEqual(len(rows), 17)
        y = x[:1] + rows + x[3:]
        s = run(y, variant=False)
        self.assertEqual((s["launches"], s["alone_ns"]), (17, 17))
        y[1], y[5] = (*y[1][:4], y[5][-1]), (*y[5][:4], y[1][-1])
        with self.assertRaises(ValueError):
            run(y, variant=False)
