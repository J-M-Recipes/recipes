"""Negative and overlap controls for the narrow two-bank trace decoder."""

import unittest

import w6_profile_banks as b


def fixture():
    v = "vectorized_elementwise_kernel"
    r = "reduce_kernel"
    a = "_assert_async_cuda_kernel"
    group = [
        "routingIndicesDynBlockKernel",
        "bmm_MxE4m3_MxE2m1MxE4m3_Fp32_test",
        "bmm_Bf16_MxE2m1MxE4m3_Fp32_test",
    ]
    names = [
        r,
        a,
        v,
        v,
        "elementwise_kernel",
        *group,
        *group,
        "_sum6",
        v,
        v,
        v,
        v,
        r,
        a,
    ]
    return [
        (0, 1, "_rejection_kernel", 9, 0),
        *[(10 * i, 10 * i + 15, n, 7, 0) for i, n in enumerate(names, 1)],
        (200, 201, "_rejection_kernel", 9, 0),
    ]


def read(rows, copies=()):
    return b.attribute(rows, copies, markers=2, layers=1)


class Groups(unittest.TestCase):
    def test_joins_and_overlap(self):
        report = read(fixture()[::-1], [(66, 68, "MEMCPY")])
        self.assertEqual(report["groups"], 1)
        self.assertEqual(report["duration_ns"], 200)
        self.assertEqual(report["union_ns"]["first"], 35)
        self.assertEqual(report["union_ns"]["second"], 35)
        self.assertEqual(report["union_ns"]["routed"], 65)
        self.assertEqual(report["union_ns"]["checks"], 30)
        self.assertEqual(report["only_ns"]["routed"], 53)
        self.assertEqual(report["only_ns"]["first"], 23)
        self.assertEqual(report["only_ns"]["second"], 25)
        self.assertEqual(report["open_ns"], 14)
        self.assertEqual(sum(report["partition_ns"].values()), 200)
        self.assertEqual(report["partition_ns"]["first+second"], 5)

    def test_fail_closed_on_wrong_group(self):
        x = fixture()
        for i, k, v in [
            (6, 2, "unknown"),
            (9, 3, 1),
            (17, 4, 1),
            (7, 0, 60),
            (8, 2, "bmm_Bf16_other"),
            (2, 2, "reduce_kernel"),
            (14, 2, "kernel"),
            (18, 1, 201),
        ]:
            rows = list(x)
            row = list(rows[i])
            row[k] = v
            rows[i] = tuple(row)
            with self.subTest(i=i), self.assertRaises(ValueError):
                read(rows)
        for rows in (
            x[1:],
            x[:-1],
            x[:6] + x[7:],
            x[:1] + x[-1:],
            [*x, (198, 199, "_assert_async_cuda_kernel", 7, 0)],
        ):
            with self.assertRaises(ValueError):
                read(rows)

    def test_count_per_interval_and_copy_scope(self):
        x = fixture()
        with self.assertRaises(ValueError):
            b.attribute(x, [], markers=2, layers=2)
        with self.assertRaises(ValueError):
            b.attribute(
                [*x, (201, 202, "_rejection_kernel", 9, 0)], [], markers=3, layers=1
            )
        for bad in [(1, 0, "MEMCPY"), (1, 2, "unknown"), (1, 3, "_sum6")]:
            with self.assertRaises(ValueError):
                read(x, [bad])
