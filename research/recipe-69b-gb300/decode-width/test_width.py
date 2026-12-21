"""CPU controls for the standalone row adapter; no model or network needed."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from width_ops import _index, _router, project_rows, sample_logits


class Rows(unittest.TestCase):
    def test_changes_width_not_values_or_row_order(self):
        x = torch.arange(6 * 5120, dtype=torch.float32).reshape(6, 5120).bfloat16()
        calls = []

        def sensitive(batch):
            calls.append(len(batch))
            return batch[:, :32].clone() + (0 if len(batch) == 1 else 256)

        got = project_rows(sensitive, x, 32, torch.bfloat16)
        self.assertEqual(calls, [1] * 6)
        self.assertTrue(torch.equal(got, x[:, :32]))
        self.assertFalse(torch.equal(got, sensitive(x)))

    def test_scratch_is_consumed_before_reuse(self):
        x = torch.zeros(6, 5120, dtype=torch.bfloat16)
        x[:, 0] = torch.arange(6)
        scratch = torch.empty(1, 32, dtype=x.dtype)

        def reusable(batch):
            return scratch.copy_(batch[:, :32])

        got = project_rows(reusable, x, 32, x.dtype)
        self.assertTrue(torch.equal(got, x[:, :32]))

    def test_rejects_bad_contracts(self):
        x = torch.zeros(6, 5120, dtype=torch.bfloat16)
        for bad in (x[:5], x.T, x.float()):
            with self.assertRaises(ValueError):
                project_rows(lambda y: y[:, :32], bad, 32, x.dtype)
        for wrong in (x[:1, :31], x[:1, :32].float(), x[:1, :32]):
            with self.assertRaises(ValueError):
                project_rows(lambda _: wrong, x, 32, x.dtype)

    def test_target_gates_and_index_dispatch(self):
        x = torch.arange(6 * 5120, dtype=torch.float32).reshape(6, 5120).bfloat16()
        calls = []

        def native(batch):
            calls.append(len(batch))
            return batch[:, :32].clone(), None

        indexed = _index(SimpleNamespace(forward=native))
        result, bias = indexed(x)
        self.assertTrue(torch.equal(result, x[:, :32]))
        self.assertIsNone(bias)
        indexed(x[:2])
        self.assertEqual(calls, [1] * 6 + [2])
        calls.clear()
        gate = SimpleNamespace(forward=native, weight=torch.zeros(1),
                               _return=lambda scores: (scores, None))

        def gemm(batch, weight):
            self.assertIs(weight, gate.weight)
            calls.append(len(batch))
            return batch[:, :384].float()

        router = _router(gate, gemm)
        self.assertTrue(torch.equal(router(x)[0], x[:, :384].float()))
        router(x[:3])
        self.assertEqual(calls, [1] * 6 + [3])
        gate.weight = gate.weight.clone()
        with self.assertRaises(ValueError):
            router(x)

    @patch("torch.cuda.is_current_stream_capturing", return_value=False)
    def test_logits_after_gather(self, capturing):
        calls = []

        def vocab(batch):
            calls.append(len(batch))
            return batch[:, :1].expand(-1, 129280).clone()

        engine = SimpleNamespace(_jm_width_installed=True, batch_sharder=None,
                                 model_state=SimpleNamespace(compute_sample_logits=vocab))
        batch = SimpleNamespace(num_draft_tokens=5, num_reqs=1, num_tokens=6,
                                num_tokens_after_padding=6)
        x = torch.zeros(6, 5120, dtype=torch.bfloat16)
        x[:, 0] = torch.arange(6)
        out = sample_logits(engine, batch, x)
        self.assertEqual(out.shape, (6, 129280))
        self.assertTrue(torch.equal(out[:, -1], x[:, 0]))
        self.assertEqual(calls, [1] * 6)
        for key, value in (("num_reqs", 2), ("num_draft_tokens", 4),
                           ("num_tokens", 5), ("num_tokens_after_padding", 8)):
            bad = SimpleNamespace(**{**vars(batch), key: value})
            with self.assertRaises(ValueError):
                sample_logits(engine, bad, x)
        capturing.return_value = True
        with self.assertRaises(ValueError):
            sample_logits(engine, batch, x)
        batch.num_draft_tokens = 0
        sample_logits(engine, batch, x[:1])
        self.assertEqual(calls, [1] * 7)
