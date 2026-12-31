"""Offline tests that need neither model downloads nor benchmark images."""

import unittest

import torch

from s2lmem.analytical import MemoryBank
from s2lmem.checkpoints import MODELS, class_order, tensor_fingerprint


class InferenceTests(unittest.TestCase):
    def test_saved_class_orders(self):
        for name, spec in MODELS.items():
            with self.subTest(run=name):
                self.assertEqual(len(class_order(spec)), spec["classes"])

    def test_retrieval_against_exhaustive_search(self):
        torch.manual_seed(1993)
        bank = MemoryBank(width=8)
        torch.nn.init.normal_(bank.keys)
        tokens = torch.randn(4, 8)
        scores, ids = bank.addresses(tokens)
        row, col = bank.shared_query_proj(tokens).chunk(2, dim=-1)
        grid = (row @ bank.keys[:64].T).unsqueeze(2) + (col @ bank.keys[64:].T).unsqueeze(1)
        expected, indices = grid.flatten(1).topk(32)
        self.assertTrue(torch.equal(ids, indices))
        torch.testing.assert_close(scores, expected.softmax(-1))

    def test_fingerprint_includes_shape_and_content(self):
        x = torch.arange(4)
        baseline = tensor_fingerprint({"x": x})
        self.assertNotEqual(baseline, tensor_fingerprint({"x": x.view(2, 2)}))
        self.assertNotEqual(baseline, tensor_fingerprint({"x": x + 1}))


if __name__ == "__main__":
    unittest.main()
